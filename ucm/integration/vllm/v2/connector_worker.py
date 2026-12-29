"""Worker KV registration, transfer construction and IO lifecycle."""

from __future__ import annotations

import logging
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from itertools import chain, product
from typing import TYPE_CHECKING, Any

import numpy as np

from ucm.integration.vllm.device import create_device
from ucm.logger import init_logger

from .engine_compat import resolve_layer_index
from .kv_cache_layout import UCMKVCacheLayout
from .protocol import (
    JobResult,
    RequestMetadata,
    UCMConnectorMetadata,
    UCMDispatchPlan,
    UCMWorkerMetadata,
)
from .runtime import ParallelRank, UCMStorageHandshake
from .store_client import (
    PreparedJob,
    StoreWorkerClient,
    TransferBatch,
    TransferTask,
    log_store_failure,
)

if TYPE_CHECKING:
    import torch
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .runtime import UCMRuntimeContext
    from .store_metrics import StoreMetrics

logger = init_logger(__name__)


@dataclass
class AsyncDump:
    tasks: list[TransferTask] = field(default_factory=list)
    failed: bool = False


def _group_transfer_batches(
    transfer_batches: tuple[TransferBatch, ...],
) -> tuple[tuple[TransferBatch, ...], ...]:
    """Combine targets only when they share the exact same ordered keys."""
    if len(transfer_batches) <= 1:
        return (transfer_batches,) if transfer_batches else ()
    grouped: dict[tuple[bytes, ...], list[TransferBatch]] = {}
    for batch in transfer_batches:
        grouped.setdefault(batch.ucm_keys, []).append(batch)
    return tuple(tuple(group) for group in grouped.values())


class UCMConnectorWorker:
    """Own local KV registration and all per-step transfer lifetimes."""

    _metrics: StoreMetrics | None = None
    _load_bytes: int | None = None
    _save_bytes: int | None = None
    _load_start: float | None = None
    _load_end: float | None = None
    _wait_s = 0.0
    _track_span = False
    _track_wait = False

    def __init__(
        self,
        context: "UCMRuntimeContext",
        kv_cache_config: KVCacheConfig,
        *,
        num_hidden_layers: int,
        metrics: StoreMetrics | None = None,
    ) -> None:
        self._metrics = metrics
        self._bytes_per_key: dict[tuple[int, int | None], int] = {}
        self.context = context
        self.spec = context.spec
        self.parallel_topology = context.parallel_topology
        self.use_layerwise = context.use_layerwise
        self._kv_cache_config = kv_cache_config
        self._num_hidden_layers = num_hidden_layers
        if context.rank is None:
            raise ValueError("Worker context requires parallel rank coordinates")
        self._parallel_rank = context.rank
        self._store_worker: StoreWorkerClient | None = None
        self._device = create_device()
        # None groups all bulk transfers for the pre-forward wait.
        self._layer_load_tasks: dict[
            int | None, list[tuple[RequestMetadata, TransferTask]]
        ] = {}
        # Dump tasks submitted during the current step move to _async_dumps in
        # wait_for_save so a defer_finalize poll cannot close a partial job.
        self._step_dumps: dict[int, AsyncDump] = {}
        self._async_dumps: dict[int, AsyncDump] = {}
        # Prefetch and offload own Store memory and can outlive the step.
        self._prefetch_offload_tasks: dict[int, TransferTask] = {}
        self._dump_submitted_layer_ids: set[int] = set()
        self._failed_dump_jobs: set[int] = set()
        self.layout: UCMKVCacheLayout
        self._completion_metadata = UCMWorkerMetadata()
        self._step_failed_load_request_ids: set[str] = set()
        self._sync_loads_finished = False
        self._callback_layer_ids: dict[str, int | None] = {}
        self._invalid_vllm_block_ids: set[int] = set()

    def _shared_transfer_event(self) -> AbstractContextManager[None]:
        return (
            self._device.shared_event_scope()
            if self._device is not None
            else nullcontext()
        )

    def _acquire_transfer_event(self) -> int:
        return self._device.acquire_event_handle() if self._device is not None else 0

    def _release_event_handle(self, event_handle: int) -> None:
        if event_handle and self._device is not None:
            self._device.release_event_handle(event_handle)

    def _release_transfer_event(self, task: TransferTask) -> None:
        if task.prerequisite_handle:
            event_handle = task.prerequisite_handle
            task.prerequisite_handle = 0
            self._release_event_handle(event_handle)

    def _wait_transfer(self, task: TransferTask) -> None:
        try:
            self._store_worker.wait(task)
        finally:
            self._release_transfer_event(task)

    def _step_failed_loads(self) -> set[str]:
        """Track synchronous load failures for the current step even after metadata drains."""
        return self.__dict__.setdefault("_step_failed_load_request_ids", set())

    def _drain_device_tasks(self) -> None:
        device_tasks = (
            [task for tasks in self._layer_load_tasks.values() for _, task in tasks]
            + [task for dump in self._step_dumps.values() for task in dump.tasks]
            + [task for dump in self._async_dumps.values() for task in dump.tasks]
        )
        for task in device_tasks:
            try:
                self._wait_transfer(task)
            except Exception as exc:
                log_store_failure(
                    logger,
                    exc,
                    "UCM task drain failed for job %d, io_job %d",
                    task.job_id,
                    task.io_job_id,
                    client=self._store_worker,
                )

    def unregister_kv_caches(self) -> None:
        """Drain in-flight device DMA before physical KV pages are unmapped."""
        self._drain_device_tasks()

    def shutdown(self) -> None:
        self._drain_device_tasks()
        try:
            if self._store_worker is not None:
                self._store_worker.close()
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM store worker close failed during shutdown",
                client=self._store_worker,
            )
        finally:
            self._layer_load_tasks.clear()
            self._step_dumps.clear()
            self._async_dumps.clear()
            self._prefetch_offload_tasks.clear()
            if self._device is not None:
                self._device.destroy_event_handles()

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]) -> None:
        self._bytes_per_key = {}
        self.layout = UCMKVCacheLayout(
            self.spec,
            kv_caches,
            kv_cache_config=self._kv_cache_config,
            num_hidden_layers=self._num_hidden_layers,
            shared_layer_names=getattr(self.context, "shared_kv_cache_layers", ()),
        )
        self._callback_layer_ids = {}
        requested_chunk_size = self.context.launch_config.get("chunk_size")
        self.layout.build_store_layouts(
            self.parallel_topology,
            self._parallel_rank,
            chunk_size=(
                int(requested_chunk_size) if requested_chunk_size is not None else None
            ),
            state_shard_ranks=self.context.state_shard_ranks,
        )
        self.spec = self.layout.spec
        if self._store_worker is None:
            from ucm.integration.vllm.device import get_current_device_id

            self._cache_block_size = self.layout.cache_block_size
            if self._parallel_rank == ParallelRank():
                self.layout.log_store_layout(self._cache_block_size)
            device_id = get_current_device_id() if self._device is not None else 0
            self._store_worker = StoreWorkerClient(
                self.context.launch_config,
                self.context.store_runtime(self._cache_block_size, device_id=device_id),
            )
            store_cfg = self.context.launch_config.get(
                "store_config", self.context.launch_config
            )
            logger.info(
                "UCM worker store initialized: rank=%s, device_id=%d, "
                "cache_block_size=%d, store_pipeline=%s",
                self._parallel_rank,
                device_id,
                self._cache_block_size,
                store_cfg.get("store_pipeline"),
            )

    def get_handshake_metadata(self) -> UCMStorageHandshake | None:
        # PCP ranks share a stage's policies. Report one representative per TP rank
        # so CUDA's (pp_rank, tp_rank) handshake keys remain unique.
        if self._parallel_rank.pcp_rank != 0:
            return None
        return UCMStorageHandshake(
            rank=self._parallel_rank,
            cache_block_size=self._cache_block_size,
            spec=self.spec if self.parallel_topology.pp_size > 1 else None,
            shards_by_group=tuple(sorted(self.layout.shards_by_group.items())),
        )

    def _mark_load_failed(self, request_metadata: RequestMetadata) -> None:
        request_id = request_metadata.request_id
        self._completion_metadata.failed_load_request_ids.add(request_id)
        self._step_failed_loads().add(request_id)
        self._invalid_vllm_block_ids.update(
            int(block_id)
            for load_plan in request_metadata.load_plans
            for group_block_ids in chain(
                load_plan.vllm_block_ids_by_group,
                load_plan.state_checkpoint_block_ids_by_group,
            )
            for block_id in group_block_ids
            if block_id != 0
        )

    def begin_step(self, connector_metadata: UCMConnectorMetadata) -> None:
        # Binding always precedes forward; start_load_kv may run afterwards
        # when this step has no synchronous loads.
        self._dump_submitted_layer_ids.clear()
        self._failed_dump_jobs.clear()
        self._step_failed_loads().clear()
        self._sync_loads_finished = False
        self._load_start = None
        self._load_end = None
        self._wait_s = 0.0
        enabled = self._metrics.enabled if self._metrics is not None else ()
        self._load_bytes = 0 if "load_bytes_total" in enabled else None
        self._save_bytes = 0 if "save_bytes_total" in enabled else None
        self._track_span = (
            self.use_layerwise and "layerwise_batch_load_span_ms" in enabled
        )
        self._track_wait = (
            self.use_layerwise
            and "layerwise_batch_load_wait_duration_sum_ms" in enabled
        )
        for request_metadata in connector_metadata.requests.values():
            if request_metadata.prepare_load_failed:
                self._mark_load_failed(request_metadata)

    def _report_job_result(self, job_id: int, success: bool) -> None:
        self._completion_metadata.job_results.add(
            JobResult(job_id, self._parallel_rank, success)
        )

    def _execute_prefetch(self, prefetch_job: PreparedJob) -> None:
        # Every worker in the DP replica participates; CacheWorker rotates
        # ownership across workers so lower-tier reads run in parallel.
        try:
            self._prefetch_offload_tasks[prefetch_job.job_id] = (
                self._store_worker.prefetch(prefetch_job)
            )
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM prefetch submission failed for job %d; falling back for this request",
                prefetch_job.job_id,
                client=self._store_worker,
                level=logging.WARNING,
            )
            self._report_job_result(prefetch_job.job_id, False)

    def _execute_offload(self, job: PreparedJob) -> None:
        try:
            self._prefetch_offload_tasks[job.job_id] = self._store_worker.offload(job)
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM offload submission failed for job %d",
                job.job_id,
                client=self._store_worker,
            )
            self._report_job_result(job.job_id, False)

    def _submit_load(
        self,
        request_metadata: RequestMetadata,
        load_plan: UCMDispatchPlan,
        layer_id: int | None = None,
    ) -> None:
        transfer_batches = self._build_transfer_batches(
            load_plan, is_dump=False, layer_id=layer_id
        )
        if not transfer_batches:
            return
        load_job = load_plan.prepared_job
        if load_job is None:
            raise RuntimeError("Load plan is missing its prepared Load job")
        # MRV2 may still be zeroing blocks or copying Mamba state on the
        # compute stream. Load must wait before writing those device ranges.
        batch_groups = _group_transfer_batches(transfer_batches)
        use_sub_job = layer_id is not None or len(batch_groups) > 1
        for group_batches in batch_groups:
            event_handle = self._acquire_transfer_event()
            started = (
                time.perf_counter()
                if self._track_span and self._load_start is None
                else None
            )
            try:
                load_task = self._store_worker.load(
                    load_job,
                    group_batches,
                    is_layerwise=use_sub_job,
                    prerequisite_handle=event_handle,
                )
            except Exception:
                # A rejected submission starts no IO and has no event consumer.
                self._release_event_handle(event_handle)
                raise
            self._layer_load_tasks.setdefault(layer_id, []).append(
                (request_metadata, load_task)
            )
            if started is not None:
                # Rejected submissions do not start a batch.
                self._load_start = started
            if self._load_bytes is not None:
                load_task.load_bytes = sum(
                    batch.payload_bytes for batch in group_batches
                )

    def start_load_kv(
        self,
        connector_metadata: UCMConnectorMetadata,
        forward_context: "ForwardContext",
        **kwargs: Any,
    ) -> None:
        for job in connector_metadata.offload_jobs:
            self._execute_offload(job)
        failed_loads = self._step_failed_loads()
        with self._shared_transfer_event():
            for request_metadata in connector_metadata.requests.values():
                if request_metadata.prefetch_job is not None:
                    self._execute_prefetch(request_metadata.prefetch_job)
                if not request_metadata.load_plans:
                    continue
                if request_metadata.request_id in failed_loads:
                    continue
                layer_ids = self.layout.layer_ids if self.use_layerwise else (None,)
                for load_plan, layer_id in product(
                    request_metadata.load_plans, layer_ids
                ):
                    try:
                        self._submit_load(request_metadata, load_plan, layer_id)
                    except Exception as exc:
                        if self._metrics is not None:
                            self._metrics.record("connector_load_submit_errors_total")
                        job_id = (
                            load_plan.prepared_job.job_id
                            if load_plan.prepared_job is not None
                            else None
                        )
                        log_store_failure(
                            logger,
                            exc,
                            "UCM load submission failed for request %s, job %s, layer %s",
                            request_metadata.request_id,
                            job_id,
                            layer_id,
                            client=self._store_worker,
                        )
                        self._mark_load_failed(request_metadata)
                        break

        if not self.use_layerwise:
            self._wait_layer_load(None)

    def _wait_layer_load(self, layer_id: int | None) -> None:
        tasks = self._layer_load_tasks.pop(layer_id, ())
        if not tasks:
            return
        if self._track_wait:
            wait_start = time.perf_counter()
        for request_metadata, task in tasks:
            try:
                self._wait_transfer(task)
            except Exception as exc:
                if self._metrics is not None:
                    self._metrics.record("connector_load_wait_errors_total")
                request_id = request_metadata.request_id
                if request_id not in self._step_failed_loads():
                    log_store_failure(
                        logger,
                        exc,
                        "UCM load wait failed for request %s, job %d, io_job %d, layer %s",
                        request_id,
                        task.job_id,
                        task.io_job_id,
                        layer_id,
                        client=self._store_worker,
                    )
                    self._mark_load_failed(request_metadata)
            else:
                if self._load_bytes is not None:
                    self._load_bytes += task.load_bytes
        if not self._track_wait and (
            self._layer_load_tasks or self._load_start is None
        ):
            return
        end = time.perf_counter()
        if self._track_wait:
            self._wait_s += end - wait_start
        # A layer-at-a-time worker can empty the queue between submissions.
        # Keep the last actual wait timestamp, excluding subsequent compute.
        if not self._layer_load_tasks:
            self._load_end = end

    @property
    def has_layer_loads(self) -> bool:
        return self.use_layerwise and bool(self._layer_load_tasks)

    def _resolve_callback_layer_id(self, layer_name: str) -> int | None:
        if not layer_name:
            return None
        layer_id = self.layout.layer_id_by_name.get(layer_name)
        if layer_id is not None:
            return layer_id
        callback_cache = self.__dict__.setdefault("_callback_layer_ids", {})
        if layer_name in callback_cache:
            return callback_cache[layer_name]
        shared_layers = getattr(
            getattr(self, "context", None), "shared_kv_cache_layers", ()
        )
        if layer_name in shared_layers:
            callback_cache[layer_name] = None
            return None
        registered_ids = getattr(self.layout, "layer_ids", None)
        spec = getattr(self, "spec", None)
        num_hidden_layers = getattr(self, "_num_hidden_layers", None)
        if registered_ids is None or spec is None or num_hidden_layers is None:
            return None
        try:
            candidate = resolve_layer_index(
                layer_name,
                spec.device_type,
                num_hidden_layers,
                spec.num_attn_module,
            )
        except (AssertionError, ValueError, IndexError):
            candidate = None
        resolved = candidate if candidate in registered_ids else None
        callback_cache[layer_name] = resolved
        return resolved

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self.use_layerwise:
            return
        layer_id = self._resolve_callback_layer_id(layer_name)
        if layer_id is not None:
            # An attention hook also waits for indexer caches of the same layer.
            self._wait_layer_load(layer_id)

    def finish_forward(self, connector_metadata: UCMConnectorMetadata) -> None:
        """Complete remaining synchronous loads before post_forward and drafting."""
        if getattr(self, "_sync_loads_finished", False):
            return
        self._drain_load_tasks()
        if self._load_end is not None:
            if self._load_start is not None:
                self._metrics.record_duration(
                    "layerwise_batch_load_span_ms", self._load_end - self._load_start
                )
            if self._track_wait:
                self._metrics.record_duration(
                    "layerwise_batch_load_wait_duration_sum_ms", self._wait_s
                )
        if self._load_bytes:
            self._metrics.record("load_bytes_total", self._load_bytes)
            self._load_bytes = 0
        failed_loads = self._step_failed_loads()
        for request_metadata in connector_metadata.requests.values():
            load_succeeded = request_metadata.request_id not in failed_loads
            for plan in request_metadata.load_plans:
                if plan.prepared_job is not None:
                    self._report_job_result(plan.prepared_job.job_id, load_succeeded)
        self._sync_loads_finished = True

    def _dump_layer(
        self, connector_metadata: UCMConnectorMetadata, layer_id: int
    ) -> None:
        # MTP/speculative decoding can revisit a layer in this step. Only
        # the first visit submits the Scheduler's dump plans for that layer.
        if layer_id in self._dump_submitted_layer_ids:
            return
        with self._shared_transfer_event():
            for request_metadata in connector_metadata.requests.values():
                self._submit_request_dumps(request_metadata, layer_id)
        self._dump_submitted_layer_ids.add(layer_id)

    def _submit_request_dumps(
        self, request_metadata: RequestMetadata, layer_id: int | None = None
    ) -> None:
        failed_loads = self._step_failed_loads()
        if request_metadata.request_id in failed_loads:
            return
        for dump_plan in request_metadata.dump_plans:
            dump_job = dump_plan.prepared_job
            if dump_job is None or dump_job.job_id in self._failed_dump_jobs:
                continue
            transfer_batches = self._build_transfer_batches(
                dump_plan,
                is_dump=True,
                layer_id=layer_id,
            )
            if not transfer_batches:
                continue
            batch_groups = _group_transfer_batches(transfer_batches)
            use_sub_job = layer_id is not None or len(batch_groups) > 1
            try:
                for group_batches in batch_groups:
                    self._submit_dump(dump_job, group_batches, is_layerwise=use_sub_job)
            except Exception as exc:
                if self._metrics is not None:
                    self._metrics.record("connector_dump_submit_errors_total")
                self._failed_dump_jobs.add(dump_job.job_id)
                if layer_id is not None:
                    log_store_failure(
                        logger,
                        exc,
                        "UCM dump submission failed for request %s, job %d, layer %d",
                        request_metadata.request_id,
                        dump_job.job_id,
                        layer_id,
                        client=self._store_worker,
                    )
                else:
                    log_store_failure(
                        logger,
                        exc,
                        "UCM dump submission failed for request %s, job %d",
                        request_metadata.request_id,
                        dump_job.job_id,
                        client=self._store_worker,
                    )

    def _submit_dump(
        self,
        dump_job: PreparedJob,
        transfer_batches: tuple[TransferBatch, ...],
        *,
        is_layerwise: bool,
    ) -> None:
        # Record after the compute stream has submitted the KV/state writes.
        # Store waits for this event before reading the dump source.
        event_handle = self._acquire_transfer_event()
        try:
            dump_task = self._store_worker.dump(
                dump_job,
                transfer_batches,
                is_layerwise=is_layerwise,
                prerequisite_handle=event_handle,
            )
        except Exception:
            self._release_event_handle(event_handle)
            raise
        self._step_dumps.setdefault(dump_job.job_id, AsyncDump()).tasks.append(
            dump_task
        )
        if self._save_bytes is not None:
            self._save_bytes += sum(batch.payload_bytes for batch in transfer_batches)

    def save_kv_layer(
        self,
        connector_metadata: UCMConnectorMetadata,
        layer_name: str,
        kv_layer: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        # Write path is independent of use_layerwise (which only governs loads):
        # skip layerwise dumps for block-first layouts; otherwise submit hooked
        # layers immediately and catch up unhooked layers in wait_for_save.
        if getattr(self.layout, "block_first_layout", False):
            return
        layer_id = self._resolve_callback_layer_id(layer_name)
        if layer_id is not None:
            self._dump_layer(connector_metadata, layer_id)

    def wait_for_save(self, connector_metadata: UCMConnectorMetadata) -> None:
        self.finish_forward(connector_metadata)
        with self._shared_transfer_event():
            if self._dump_submitted_layer_ids:
                for layer_id in self.layout.layer_ids:
                    self._dump_layer(connector_metadata, layer_id)
            else:
                for request_metadata in connector_metadata.requests.values():
                    self._submit_request_dumps(request_metadata)
        if self._save_bytes:
            self._metrics.record("save_bytes_total", self._save_bytes)
            self._save_bytes = 0
        failed_loads = self._step_failed_loads()
        for request_metadata in connector_metadata.requests.values():
            load_succeeded = request_metadata.request_id not in failed_loads
            for plan in request_metadata.dump_plans:
                prepared_job = plan.prepared_job
                if prepared_job is None:
                    continue
                job_id = prepared_job.job_id
                async_dump = self._step_dumps.pop(job_id, None)
                succeeded = load_succeeded and job_id not in self._failed_dump_jobs
                if async_dump is None or not async_dump.tasks:
                    # Empty ranks or jobs with no accepted IO acknowledge now.
                    self._report_job_result(job_id, succeeded)
                    continue
                if not succeeded:
                    async_dump.failed = True
                self._async_dumps[job_id] = async_dump

    def _drain_load_tasks(self) -> None:
        for layer_id in tuple(self._layer_load_tasks):
            self._wait_layer_load(layer_id)

    def poll_finished(self) -> None:
        # wait() and get_finished() consume the same native completion queue.
        # StoreWorkerClient caches consumed terminal status, so a later layer wait
        # never waits for a second notification of that job.
        self._store_worker.poll_finished()
        for job_id, dump in tuple(self._async_dumps.items()):
            if any(task.success is None for task in dump.tasks):
                continue
            failed_task = None
            for task in dump.tasks:
                self._release_transfer_event(task)
                if task.success is False:
                    failed_task = task
                    if self._metrics is not None:
                        self._metrics.record("connector_dump_wait_errors_total")
            if failed_task is not None:
                logger.error(
                    "UCM async dump failed for job %d, io_job %d, rank %s",
                    job_id,
                    failed_task.io_job_id,
                    self._parallel_rank,
                )
            self._report_job_result(job_id, not dump.failed and failed_task is None)
            del self._async_dumps[job_id]
        for job_id, task in tuple(self._prefetch_offload_tasks.items()):
            if task.success is not None:
                self._report_job_result(job_id, task.success)
                del self._prefetch_offload_tasks[job_id]

    def build_connector_worker_meta(self) -> UCMWorkerMetadata | None:
        if (
            not self._completion_metadata.failed_load_request_ids
            and not self._completion_metadata.job_results
        ):
            return None
        worker_metadata = self._completion_metadata
        self._completion_metadata = UCMWorkerMetadata()
        return worker_metadata

    def get_block_ids_with_load_errors(self) -> set[int]:
        invalid_vllm_block_ids = self._invalid_vllm_block_ids
        self._invalid_vllm_block_ids = set()
        return invalid_vllm_block_ids

    def _build_transfer_batches(
        self,
        dispatch_plan: UCMDispatchPlan,
        *,
        is_dump: bool,
        layer_id: int | None = None,
    ) -> tuple[TransferBatch, ...]:
        """Resolve one prepared plan into this rank's device-to-store ranges."""
        shards = {
            (p.group_id, p.head_shard, p.dcp_shard): p
            for p in dispatch_plan.shard_plans
        }
        transfer_batches = []
        count_bytes = (self._save_bytes if is_dump else self._load_bytes) is not None
        # A State plan restores the same source ranges to running and checkpoint
        # targets in one Submit. Both targets stay under this plan's single job.
        for group_id, group_block_ids in chain(
            zip(dispatch_plan.group_ids, dispatch_plan.vllm_block_ids_by_group),
            zip(
                dispatch_plan.group_ids,
                dispatch_plan.state_checkpoint_block_ids_by_group,
            ),
        ):
            # PP stages may have no layers in a participating native group.
            store_layout = self.layout.store_layouts.get(group_id)
            if store_layout is None:
                continue
            shard = store_layout.shard
            plan = shards.get((group_id, shard.head_shard, shard.dcp_shard))
            if plan is None or not plan.ucm_keys:
                continue
            segment_mask = store_layout.group_layout.segment_mask(layer_id)
            if segment_mask is not None and not segment_mask.any():
                continue
            batch_keys = plan.ucm_keys
            indices = plan.chunk_indices
            batch_token_starts = dispatch_plan.token_starts
            if indices is not None:
                batch_token_starts = batch_token_starts[indices]
            if is_dump:
                mask = store_layout.dump_chunk_mask(batch_token_starts)
                if mask is not None:
                    if not mask.any():
                        continue
                    batch_keys = tuple(
                        key for key, keep in zip(batch_keys, mask, strict=True) if keep
                    )
                    indices = mask if indices is None else indices[mask]
                    batch_token_starts = batch_token_starts[mask]
            batch_block_ids = group_block_ids
            if indices is not None:
                batch_block_ids = (
                    np.asarray(group_block_ids, dtype=np.uint64)
                    .reshape(
                        len(dispatch_plan.token_starts),
                        self.spec.blocks_per_chunk[group_id],
                    )[indices]
                    .reshape(-1)
                )
            store_offsets, device_ptrs, byte_sizes = (
                store_layout.resolve_transfer_ranges(
                    batch_block_ids,
                    batch_token_starts,
                    segment_mask=segment_mask,
                )
            )
            payload_bytes = 0
            if count_bytes and len(byte_sizes):
                # Each key uses the same segment sizes for a registered group
                # and layer. Only the number of selected keys varies by request.
                layout_key = (group_id, layer_id)
                per_key = self._bytes_per_key.get(layout_key)
                if per_key is None:
                    per_key = int(byte_sizes[0].sum())
                    self._bytes_per_key[layout_key] = per_key
                payload_bytes = per_key * len(byte_sizes)
            transfer_batches.append(
                TransferBatch(
                    ucm_keys=batch_keys,
                    device_ptrs=device_ptrs,
                    byte_sizes=byte_sizes,
                    payload_bytes=payload_bytes,
                    store_offsets=store_offsets,
                )
            )
        return tuple(transfer_batches)
