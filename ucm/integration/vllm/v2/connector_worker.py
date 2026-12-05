"""Worker KV registration, transfer construction and IO lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any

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
    StoreIOError,
    StoreWorkerClient,
    TransferBatch,
    TransferTask,
)

if TYPE_CHECKING:
    import torch
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .runtime import UCMRuntimeContext

logger = init_logger(__name__)


@dataclass
class AsyncLoad:
    metadata: RequestMetadata
    tasks: list[TransferTask] = field(default_factory=list)
    failed: bool = False


class UCMConnectorWorker:
    """Own local KV registration and all per-step transfer lifetimes."""

    def __init__(
        self,
        context: "UCMRuntimeContext",
        kv_cache_config: KVCacheConfig,
        *,
        num_hidden_layers: int,
    ) -> None:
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
        self._layer_load_tasks: dict[
            int | None, list[tuple[RequestMetadata, TransferTask]]
        ] = {}
        self._async_loads: dict[str, AsyncLoad] = {}
        self._finished_loads: dict[str, bool] = {}
        self._dump_tasks: list[TransferTask] = []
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
        self._event_refcounts: dict[int, int] = {}
        self._sharing_transfer_event = False
        self._active_transfer_event: int | None = None

    def _record_transfer_event(self) -> int:
        if self._device is None:
            return 0
        event_handle = self._device.get_event_handle()
        if not event_handle:
            # A failed event recording must not drop the stream dependency.
            self._device.synchronize()
        return event_handle

    @contextmanager
    def _shared_transfer_event(self) -> Iterator[None]:
        """Share one lazily recorded stream event across all submissions in a scope."""
        if getattr(self, "_sharing_transfer_event", False):
            yield
            return
        self._sharing_transfer_event = True
        self._active_transfer_event = None
        try:
            yield
        finally:
            event_handle = self._active_transfer_event
            self._sharing_transfer_event = False
            self._active_transfer_event = None
            if event_handle:
                self._release_event_handle(event_handle)

    def _acquire_transfer_event(self) -> int:
        """Return the active scope's shared event, recording it lazily on first use."""
        active = getattr(self, "_active_transfer_event", None)
        if active is not None:
            if active:
                refcounts = self.__dict__.setdefault("_event_refcounts", {})
                refcounts[active] = refcounts.get(active, 0) + 1
            return active
        event_handle = self._record_transfer_event()
        sharing = getattr(self, "_sharing_transfer_event", False)
        if sharing:
            self._active_transfer_event = event_handle
        if event_handle:
            refcounts = self.__dict__.setdefault("_event_refcounts", {})
            # Hold one extra ref for the active scope so an early failed submit
            # cannot recycle the handle while later submits still use it.
            refcounts[event_handle] = refcounts.get(event_handle, 0) + (
                2 if sharing else 1
            )
        return event_handle

    def _release_event_handle(self, event_handle: int) -> None:
        if not event_handle:
            return
        refcounts = self.__dict__.get("_event_refcounts")
        if refcounts is not None and event_handle in refcounts:
            remaining = refcounts[event_handle] - 1
            if remaining > 0:
                refcounts[event_handle] = remaining
                return
            del refcounts[event_handle]
        if self._device is not None:
            self._device.destroy_event_handle(event_handle)

    def _release_transfer_event(self, task: TransferTask) -> None:
        if task.success is not None and task.prerequisite_handle:
            event_handle = task.prerequisite_handle
            task.prerequisite_handle = 0
            self._release_event_handle(event_handle)

    def _wait_transfer(self, task: TransferTask) -> None:
        try:
            self._store_worker.wait(task)
        finally:
            # Unknown IO state still owns the event, even if wait raised.
            self._release_transfer_event(task)

    def _step_failed_loads(self) -> set[str]:
        """Track synchronous load failures for the current step even after metadata drains."""
        return self.__dict__.setdefault("_step_failed_load_request_ids", set())

    def _drain_device_tasks(
        self, *, ignore_store_io_error: bool = False
    ) -> tuple[list[TransferTask], Exception | None]:
        device_tasks = (
            [task for tasks in self._layer_load_tasks.values() for _, task in tasks]
            + self._dump_tasks
            + [task for load in self._async_loads.values() for task in load.tasks]
        )
        first_error = None
        for task in device_tasks:
            try:
                self._wait_transfer(task)
            except StoreIOError as exc:
                if not ignore_store_io_error:
                    first_error = first_error or exc
            except Exception as exc:
                first_error = first_error or exc
        return device_tasks, first_error

    def unregister_kv_caches(self) -> None:
        """Drain in-flight device DMA before physical KV pages are unmapped."""
        _, first_fatal_error = self._drain_device_tasks(ignore_store_io_error=True)
        if first_fatal_error is not None:
            raise first_fatal_error

    def shutdown(self) -> None:
        device_tasks, first_error = self._drain_device_tasks()
        try:
            if self._store_worker is not None:
                self._store_worker.close()
        except Exception as exc:
            first_error = first_error or exc
        else:
            self._layer_load_tasks.clear()
            self._async_loads.clear()
            self._dump_tasks.clear()
            self._prefetch_offload_tasks.clear()
        finally:
            for task in device_tasks:
                self._release_transfer_event(task)
            if self._device is not None and not getattr(
                self, "_event_refcounts", None
            ):
                self._device.destroy_event_handles()
        if first_error is not None:
            raise first_error

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]) -> None:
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

            self._cache_block_size = max(
                self.layout.store_sizes_by_policy.values(), default=0
            )
            device_id = get_current_device_id() if self._device is not None else 0
            self._store_worker = StoreWorkerClient(
                self.context.launch_config,
                self.context.store_runtime(self._cache_block_size, device_id=device_id),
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
        )

    def _mark_load_failed(self, request_metadata: RequestMetadata) -> None:
        request_id = request_metadata.request_id
        self._completion_metadata.failed_load_request_ids.add(request_id)
        if request_metadata.load_async:
            return
        self._step_failed_loads().add(request_id)
        # Match the existing load_failure_patch's group 0 block table.
        self._invalid_vllm_block_ids.update(
            int(block_id)
            for load_plan in request_metadata.load_plans
            for group_id, group_block_ids in chain(
                zip(load_plan.group_ids, load_plan.vllm_block_ids_by_group),
                zip(load_plan.group_ids, load_plan.state_checkpoint_block_ids_by_group),
            )
            if group_id == 0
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
        for request_metadata in connector_metadata.requests.values():
            if request_metadata.prepare_get_failed and not request_metadata.load_async:
                self._mark_load_failed(request_metadata)

    def _report_job_result(self, job_id: int, success: bool) -> None:
        self._completion_metadata.job_results.add(
            JobResult(job_id, self._parallel_rank, success)
        )

    def _execute_prefetch(self, prefetch_job: PreparedJob) -> None:
        # All workers in this DP replica share shm, so rank (0, 0, 0) alone
        # submits the prefetch. Other ranks acknowledge the no-op so the
        # scheduler can collect a result from every rank for this job.
        if self._parallel_rank == ParallelRank(tp_rank=0, pp_rank=0, pcp_rank=0):
            try:
                prefetch_task = self._store_worker.submit_prefetch(prefetch_job)
                self._prefetch_offload_tasks[prefetch_job.job_id] = prefetch_task
            except StoreIOError:
                logger.warning(
                    "UCM prefetch failed; recomputing this request", exc_info=True
                )
                self._report_job_result(prefetch_job.job_id, False)
        else:
            self._report_job_result(prefetch_job.job_id, True)

    def _execute_offload(self, job: PreparedJob) -> None:
        try:
            self._prefetch_offload_tasks[job.job_id] = (
                self._store_worker.submit_offload(job)
            )
        except StoreIOError:
            logger.warning("UCM offload submission failed", exc_info=True)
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
            raise RuntimeError("Load plan is missing its prepared Get job")
        # MRV2 may still be zeroing blocks or copying Mamba state on the
        # compute stream. Get must wait before writing those device ranges.
        event_handle = self._acquire_transfer_event()
        try:
            load_task = self._store_worker.submit_get(
                load_job,
                transfer_batches,
                is_layerwise=layer_id is not None,
                prerequisite_handle=event_handle,
            )
        except Exception:
            # A rejected submission starts no IO and has no event consumer.
            self._release_event_handle(event_handle)
            raise
        if request_metadata.load_async:
            self._async_loads[request_metadata.request_id].tasks.append(load_task)
        else:
            self._layer_load_tasks.setdefault(layer_id, []).append(
                (request_metadata, load_task)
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
                if request_metadata.load_async:
                    self._async_loads[request_metadata.request_id] = AsyncLoad(
                        request_metadata, failed=request_metadata.prepare_get_failed
                    )
                    if request_metadata.prepare_get_failed:
                        continue
                if request_metadata.request_id in failed_loads:
                    continue
                try:
                    for load_plan in request_metadata.load_plans:
                        if self.use_layerwise:
                            for layer_id in self.layout.layer_ids:
                                self._submit_load(
                                    request_metadata, load_plan, layer_id
                                )
                        else:
                            self._submit_load(request_metadata, load_plan)
                except StoreIOError:
                    if request_metadata.load_async:
                        self._async_loads[request_metadata.request_id].failed = True
                    else:
                        self._mark_load_failed(request_metadata)
        if self.use_layerwise:
            for layer_id in self._state_layer_ids():
                self._wait_layer_load(layer_id)
        elif None in self._layer_load_tasks:
            self._wait_layer_load(None)

    def _state_layer_ids(self) -> set[int]:
        return {
            layer_spec.layer_index
            for state_group in self.spec.state_groups
            if state_group.group_id in self.layout.group_layouts
            for layer_spec in self.layout.group_layouts[
                state_group.group_id
            ].layer_specs
        }

    def _wait_layer_load(self, layer_id: int | None) -> None:
        unfinished_tasks = []
        fatal_error = None
        for request_metadata, task in self._layer_load_tasks.get(layer_id, ()):
            try:
                self._wait_transfer(task)
            except StoreIOError:
                self._mark_load_failed(request_metadata)
            except Exception as exc:
                # Unknown completion state: retain the task/descriptors and fail.
                unfinished_tasks.append((request_metadata, task))
                fatal_error = fatal_error or exc
        if unfinished_tasks:
            self._layer_load_tasks[layer_id] = unfinished_tasks
        else:
            self._layer_load_tasks.pop(layer_id, None)
        if fatal_error is not None:
            raise fatal_error

    def _drain_dump_tasks(self) -> None:
        unfinished_tasks = []
        fatal_error = None
        for task in self._dump_tasks:
            try:
                self._wait_transfer(task)
            except StoreIOError:
                self._failed_dump_jobs.add(task.job_id)
            except Exception as exc:
                unfinished_tasks.append(task)
                fatal_error = fatal_error or exc
        self._dump_tasks = unfinished_tasks
        if fatal_error is not None:
            raise fatal_error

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
        failed_loads = self._step_failed_loads()
        for request_metadata in connector_metadata.requests.values():
            if request_metadata.load_async:
                continue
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
            try:
                self._submit_dump(
                    dump_job, transfer_batches, is_layerwise=layer_id is not None
                )
            except StoreIOError:
                self._failed_dump_jobs.add(dump_job.job_id)
                logger.warning(
                    "UCM dump submission failed for request %s, job %d",
                    request_metadata.request_id,
                    dump_job.job_id,
                    exc_info=True,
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
            dump_task = self._store_worker.submit_put(
                dump_job,
                transfer_batches,
                is_layerwise=is_layerwise,
                prerequisite_handle=event_handle,
            )
        except Exception:
            self._release_event_handle(event_handle)
            raise
        self._dump_tasks.append(dump_task)

    def save_kv_layer(
        self,
        connector_metadata: UCMConnectorMetadata,
        layer_name: str,
        kv_layer: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        if not self.use_layerwise:
            return
        layer_id = self._resolve_callback_layer_id(layer_name)
        if layer_id is not None:
            self._dump_layer(connector_metadata, layer_id)

    def wait_for_save(self, connector_metadata: UCMConnectorMetadata) -> None:
        self.finish_forward(connector_metadata)
        if self.use_layerwise:
            try:
                with self._shared_transfer_event():
                    for layer_id in self.layout.layer_ids:
                        self._dump_layer(connector_metadata, layer_id)
            finally:
                self._drain_dump_tasks()
        else:
            try:
                with self._shared_transfer_event():
                    for request_metadata in connector_metadata.requests.values():
                        self._submit_request_dumps(request_metadata)
            finally:
                self._drain_dump_tasks()
        failed_loads = self._step_failed_loads()
        for request_metadata in connector_metadata.requests.values():
            if request_metadata.load_async:
                continue
            load_succeeded = request_metadata.request_id not in failed_loads
            # Empty ranks acknowledge each prepared dump job after local IO drains.
            for plan in request_metadata.dump_plans:
                prepared_job = plan.prepared_job
                if prepared_job is None:
                    continue
                self._report_job_result(
                    prepared_job.job_id,
                    load_succeeded
                    and prepared_job.job_id not in self._failed_dump_jobs,
                )

    def _drain_load_tasks(self) -> None:
        for layer_id in tuple(self._layer_load_tasks):
            self._wait_layer_load(layer_id)

    def poll_finished(self) -> None:
        # wait() and get_finished() consume the same native completion queue.
        # StoreWorkerClient caches consumed terminal status, so a later layer wait
        # never waits for a second notification of that job.
        self._store_worker.poll_finished()
        for request_id, load in tuple(self._async_loads.items()):
            if any(task.success is None for task in load.tasks):
                continue
            success = not load.failed and all(task.success for task in load.tasks)
            for task in load.tasks:
                self._release_transfer_event(task)
            if not success:
                self._mark_load_failed(load.metadata)
            for plan in load.metadata.load_plans:
                if plan.prepared_job is not None:
                    self._report_job_result(plan.prepared_job.job_id, success)
            self._finished_loads[request_id] = success
            del self._async_loads[request_id]
        for job_id, task in tuple(self._prefetch_offload_tasks.items()):
            if task.success is not None:
                self._report_job_result(job_id, task.success)
                del self._prefetch_offload_tasks[job_id]

    def take_finished_loads(self) -> dict[str, bool]:
        finished = self._finished_loads
        self._finished_loads = {}
        return finished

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
        ucm_keys = dispatch_plan.ucm_keys
        transfer_batches = []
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
            # The first replica writes every key of this shard.
            if is_dump and not store_layout.is_dump_writer:
                continue
            segment_mask = store_layout.group_layout.segment_mask(layer_id)
            if segment_mask is not None and not segment_mask.any():
                continue
            store_offsets, device_ptrs, byte_sizes = (
                store_layout.resolve_transfer_ranges(
                    group_block_ids,
                    dispatch_plan.token_starts,
                    segment_mask=segment_mask,
                )
            )
            transfer_batches.append(
                TransferBatch(
                    ucm_keys=ucm_keys,
                    device_ptrs=device_ptrs,
                    byte_sizes=byte_sizes,
                    store_offsets=store_offsets,
                )
            )
        return tuple(transfer_batches)
