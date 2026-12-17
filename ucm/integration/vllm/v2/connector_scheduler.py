"""Scheduler request state, lookup, dispatch planning and save publication."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import count
from typing import TYPE_CHECKING

import numpy as np

from ucm.integration.vllm.request_hasher import RequestHasher
from ucm.logger import init_logger

from .dispatch_planner import build_dispatch_plans as _build_dispatch_plans
from .dispatch_planner import build_state_dump_plans as _build_state_dump_plans
from .kv_cache_spec import RestorePolicy, groups_by_restore_policy
from .protocol import RequestMetadata, UCMConnectorMetadata, UCMDispatchPlan
from .runtime import (
    ParallelRank,
    UCMStorageHandshake,
    make_common_ucm_chunk_ids,
    make_ucm_chunk_ids,
)
from .store_client import (
    JOB_ID_STRIDE,
    PreparedJob,
    StoreSchedulerClient,
    log_store_failure,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    from .runtime import UCMRuntimeContext

logger = init_logger(__name__)


class JobOperation(Enum):
    """Store operation tracked until every participating worker finishes."""

    LOAD = "Load"
    DUMP = "Dump"
    PREFETCH = "Prefetch"
    OFFLOAD = "Offload"


@dataclass
class PendingJob:
    """One Prepare: all ranks report its parent job before Complete."""

    request_id: str | None
    operation: JobOperation
    prepared_job: PreparedJob
    completed_ranks: set[ParallelRank] = field(default_factory=set)
    failed: bool = False
    pinned_block_ids: tuple[int, ...] = ()


def _dump_plan_block_ids(plan: UCMDispatchPlan) -> tuple[int, ...]:
    """Collect unique non-null physical GPU block IDs read by one dump plan."""
    seen: dict[int, None] = {}
    for group_block_ids in plan.vllm_block_ids_by_group:
        block_ids = (
            group_block_ids.tolist()
            if hasattr(group_block_ids, "tolist")
            else group_block_ids
        )
        for block_id in block_ids:
            if block_id > 0:
                seen.setdefault(block_id, None)
    return tuple(seen)


def _filter_dump_plan(plan: UCMDispatchPlan, keep_mask: np.ndarray) -> UCMDispatchPlan:
    """Narrow a dump plan to the chunks accepted by Store PrepareDump."""
    chunk_count = len(plan.ucm_keys)
    return replace(
        plan,
        ucm_keys=tuple(
            key for key, keep in zip(plan.ucm_keys, keep_mask, strict=True) if keep
        ),
        token_starts=plan.token_starts[keep_mask],
        vllm_block_ids_by_group=tuple(
            np.asarray(group_block_ids, dtype=np.uint64)
            .reshape(chunk_count, -1)[keep_mask]
            .reshape(-1)
            for group_block_ids in plan.vllm_block_ids_by_group
        ),
    )


@dataclass
class RequestState:
    """Mutable cross-step state, owned exclusively by ConnectorScheduler."""

    request: Request
    # The preemption count of the Store lookup snapshot, once initialized.
    num_preemptions: int | None = None
    finished: bool = False
    prefetch_job_id: int | None = None
    prefetch_failed: bool = False
    pending_job_count: int = 0
    hbm_hit_tokens: int = 0
    external_hit_tokens: int = 0
    num_tokens: int = 0
    common_chunk_hashes: tuple[bytes, ...] = ()
    # Cleared after the first scheduled step builds its initial Get plans.
    # JobResult records actual IO completion and success independently.
    needs_load: bool = False
    logged_hit: bool = False
    # Allocation can enqueue a load before this request enters a forward batch.
    async_load: RequestMetadata | None = None


class UCMConnectorScheduler:
    _gpu_block_pool: BlockPool | None = None

    def __init__(
        self, context: UCMRuntimeContext, *, recompute_tokens: int = 1
    ) -> None:
        self.context = context
        self.spec = context.spec
        self.parallel_topology = context.parallel_topology
        # CacheStore joins the worker-led domain after receiving its slot size.
        self._store_scheduler: StoreSchedulerClient | None = None
        self.groups_by_policy = groups_by_restore_policy(self.spec)
        self._recompute_tokens = recompute_tokens
        self._chunk_hasher = RequestHasher(
            context.fingerprint
        ).make_request_block_hasher(
            self.spec.chunk_size,
            num_hash_lookahead_tokens=context.num_hash_lookahead_tokens,
        )
        self.load_threshold_tokens = max(
            int(context.launch_config.get("load_tokens_threshold", 0)), 0
        )
        self._request_states: dict[str, RequestState] = {}
        self._expected_worker_ranks = {
            ParallelRank(tp_rank, pp_rank, pcp_rank)
            for pp_rank in range(self.parallel_topology.pp_size)
            for pcp_rank in range(self.parallel_topology.pcp_size)
            for tp_rank in range(self.parallel_topology.tp_size)
        }
        # Odd main IDs leave even native IDs available for Worker-local subjobs.
        self._job_ids = count(1, JOB_ID_STRIDE)
        self._pending_jobs: dict[int, PendingJob] = {}
        self._undispatched_prefetch_jobs: dict[int, PendingJob] = {}
        self._has_unscheduled_offload = False
        self._gpu_block_pool: BlockPool | None = None

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def _unpin_dump_blocks(self, block_ids: tuple[int, ...]) -> None:
        if not block_ids:
            return
        # Free tail-first so shared prefix blocks reach the eviction queue last.
        self._gpu_block_pool.free_blocks(
            self._gpu_block_pool.blocks[block_id] for block_id in reversed(block_ids)
        )

    def has_pending_block_frees(self) -> bool:
        pin_counts: dict[int, int] = {}
        for pending_job in self._pending_jobs.values():
            for block_id in pending_job.pinned_block_ids:
                pin_counts[block_id] = pin_counts.get(block_id, 0) + 1
        return any(
            self._gpu_block_pool.blocks[block_id].ref_cnt <= count
            for block_id, count in pin_counts.items()
        )

    def set_xfer_handshake_metadata(
        self, metadata: Mapping[int | tuple[int, ...], UCMStorageHandshake]
    ) -> None:
        if self._store_scheduler is None:
            block_size = max(worker.cache_block_size for worker in metadata.values())
            shared_spec = next(iter(metadata.values())).spec
            if shared_spec is not None:
                self.spec = shared_spec
                self.groups_by_policy = groups_by_restore_policy(self.spec)
                self._chunk_hasher = RequestHasher(
                    self.context.fingerprint
                ).make_request_block_hasher(
                    self.spec.chunk_size,
                    num_hash_lookahead_tokens=self.context.num_hash_lookahead_tokens,
                )
            self._store_scheduler = StoreSchedulerClient(
                self.context.launch_config,
                self.context.store_runtime(block_size),
            )
            store_cfg = self.context.launch_config.get(
                "store_config", self.context.launch_config
            )
            logger.info(
                "UCM scheduler store initialized: workers=%d, cache_block_size=%d, "
                "chunk_size=%d, store_pipeline=%s",
                len(metadata),
                block_size,
                self.spec.chunk_size,
                store_cfg.get("store_pipeline"),
            )

    def on_new_request(self, request: Request) -> None:
        if self._store_scheduler is None:
            raise RuntimeError(
                "UCM v2 CacheStore has not received the worker handshake"
            )
        request_id = str(request.request_id)
        self._request_states[request_id] = RequestState(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Return external hit tokens and their platform's HBM load mode."""
        request_id = str(request.request_id)
        request_state = self._request_states[request_id]
        if request_state.prefetch_job_id is not None:
            return None, False
        # Rebuild the local snapshot on resume. Open windows outlive
        # preemption and complete through worker receipts.
        if request_state.num_preemptions != request.num_preemptions:
            request_state.external_hit_tokens = 0
            request_state.needs_load = False
            request_state.logged_hit = False
            request_state.prefetch_failed = False
            request_state.num_tokens = len(request.all_token_ids)
            request_state.common_chunk_hashes = make_common_ucm_chunk_ids(
                self._chunk_hasher(request)
            )
            request_state.num_preemptions = request.num_preemptions
            if request.num_preemptions > 0:
                logger.info(
                    "UCM request %s resumed after preemption #%d (tokens=%d)",
                    request_id,
                    request.num_preemptions,
                    request_state.num_tokens,
                )
        request_state.hbm_hit_tokens = num_computed_tokens
        if request.skip_reading_external_kv or request_state.prefetch_failed:
            return 0, False
        hit_tokens, prefetch_keys = self._lookup_hit_tokens(
            request_state.common_chunk_hashes,
            request_state.num_tokens,
            num_computed_tokens,
        )
        external_hit_tokens = (
            hit_tokens if hit_tokens > self.load_threshold_tokens else 0
        )
        if external_hit_tokens > 0 and prefetch_keys:
            try:
                accepted_keys = self._store_scheduler.prepare_prefetch(prefetch_keys)
            except Exception as exc:
                log_store_failure(
                    logger,
                    exc,
                    "UCM PreparePrefetch failed for request %s; using demand load",
                    request_id,
                    client=self._store_scheduler,
                    level=logging.WARNING,
                )
            else:
                if accepted_keys:
                    job_id = self._allocate_job_id()
                    self._track_prepared_job(
                        job_id, JobOperation.PREFETCH, request_id, accepted_keys
                    )
                    request_state.prefetch_job_id = job_id
                    logger.info(
                        "UCM request %s prefetch scheduled: job=%d, chunks=%d, "
                        "external_hit_tokens=%d",
                        request_id,
                        job_id,
                        len(accepted_keys),
                        external_hit_tokens,
                    )
                    return None, False
        return (
            external_hit_tokens,
            external_hit_tokens > 0 and not self.context.use_layerwise,
        )

    def update_state_after_alloc(
        self,
        request: Request,
        num_external_tokens: int,
        block_tables: Sequence[Sequence[int]] = (),
    ) -> None:
        request_state = self._request_states[str(request.request_id)]
        if request_state.num_preemptions is not None and not request_state.logged_hit:
            request_state.logged_hit = True
            async_load = not self.context.use_layerwise and num_external_tokens > 0
            preemption_suffix = (
                f", preemptions={request_state.num_preemptions}"
                if request_state.num_preemptions
                else ""
            )
            logger.info(
                "UCM request %s matched: total_tokens=%d, hbm_hit_tokens=%d, "
                "external_hit_tokens=%d, async_load=%s%s",
                request.request_id,
                request_state.num_tokens,
                request_state.hbm_hit_tokens,
                num_external_tokens,
                async_load,
                preemption_suffix,
            )
        # Async requests receive a second allocation callback after loading.
        # Keep the adopted hit boundary for subsequent Dump planning.
        if not self.context.use_layerwise and num_external_tokens == 0:
            return
        if request_state.num_preemptions is not None:
            request_state.external_hit_tokens = num_external_tokens
            request_state.needs_load = num_external_tokens > 0
            if not self.context.use_layerwise and request_state.needs_load:
                request_state.async_load = self._build_request_plan(
                    str(request.request_id), request_state, block_tables, 0
                )
                request_state.needs_load = False

    def _lookup_key_groups(
        self,
        common_chunk_hashes: Sequence[bytes],
    ) -> dict[RestorePolicy, tuple[bytes, ...]]:
        return {
            policy: make_ucm_chunk_ids(common_chunk_hashes, policy)
            for policy in self.groups_by_policy
        }

    def _lookup_hit_tokens(
        self,
        common_chunk_hashes: Sequence[bytes],
        num_tokens: int,
        hbm_hit_tokens: int,
    ) -> tuple[int, tuple[bytes, ...]]:
        """Find the combined hit boundary across tiers and keys needing prefetch.

        Store v2 LookupOnPrefix / LookupOnReverse report the combined hit across
        hot and lower tiers; their boolean flag indicates whether any block in
        that hit came from a lower tier and should be prefetched before loading.
        """
        chunk_size = self.spec.chunk_size
        first_chunk_index = hbm_hit_tokens // chunk_size
        max_end = min(
            max(num_tokens - self._recompute_tokens, 0) // chunk_size,
            len(common_chunk_hashes),
        )
        if not self.groups_by_policy or max_end <= first_chunk_index:
            return 0, ()
        key_groups = self._lookup_key_groups(
            common_chunk_hashes[first_chunk_index:max_end]
        )
        fa_keys = key_groups.get(RestorePolicy.FA, ())
        boundary_groups = tuple(
            (policy, keys)
            for policy, keys in key_groups.items()
            if policy is not RestorePolicy.FA
        )
        end = max_end - first_chunk_index
        fa_end = 0
        fa_from_lower = False
        boundary_from_lower: dict[RestorePolicy, bool] = {}
        boundary_ends: dict[str, int] = {}
        try:
            if fa_keys:
                index, fa_from_lower = self._store_scheduler.lookup_on_prefix(fa_keys)
                end = index + 1
                if self.context.drop_eagle_block and end > 0:
                    end -= 1
                fa_end = end
            while end and boundary_groups:
                previous_end = end
                for policy, keys in boundary_groups:
                    index, from_lower = self._store_scheduler.lookup_on_reverse(
                        keys[:end]
                    )
                    boundary_from_lower[policy] = from_lower
                    end = index + 1
                    boundary_ends[policy.value] = end
                    if end == 0:
                        break
                # If a later policy moved the boundary, earlier policies
                # must also hit at the new position.
                if end == previous_end or len(boundary_groups) == 1:
                    break
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM lookup failed; recomputing this request",
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return 0, ()
        if end <= 0:
            if fa_end and boundary_ends:
                logger.debug(
                    "UCM lookup zeroed by boundary policy: first_chunk=%d "
                    "fa_chunks=%d boundary_chunks=%s",
                    first_chunk_index,
                    fa_end,
                    boundary_ends,
                )
            return 0, ()
        prefetch_keys: list[bytes] = []
        if fa_keys and fa_from_lower:
            prefetch_keys.extend(fa_keys[:end])
        for policy, keys in boundary_groups:
            if boundary_from_lower.get(policy, False):
                prefetch_keys.append(keys[end - 1])
        hit_tokens = (first_chunk_index + end) * chunk_size - hbm_hit_tokens
        return hit_tokens, tuple(prefetch_keys)

    def _allocate_job_id(self) -> int:
        return next(self._job_ids)

    def _track_prepared_job(
        self,
        job_id: int,
        operation: JobOperation,
        request_id: str | None,
        ucm_keys: tuple[bytes, ...],
        *,
        pinned_block_ids: tuple[int, ...] = (),
    ) -> PreparedJob:
        prepared_job = PreparedJob(job_id=job_id, ucm_keys=ucm_keys)
        pending_job = PendingJob(
            request_id,
            operation,
            prepared_job,
            pinned_block_ids=pinned_block_ids,
        )
        self._pending_jobs[prepared_job.job_id] = pending_job
        if request_id is not None:
            self._request_states[request_id].pending_job_count += 1
        if operation is JobOperation.PREFETCH:
            self._undispatched_prefetch_jobs[prepared_job.job_id] = pending_job
        return prepared_job

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        job_id = self._allocate_job_id()
        try:
            self._store_scheduler.prepare_load(plan.ucm_keys)
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM PrepareLoad failed for request %s, job %d, policy %s",
                request_id,
                job_id,
                plan.restore_policy.value,
                client=self._store_scheduler,
            )
            return replace(plan, prepared_job=None)
        prepared_job = self._track_prepared_job(
            job_id, JobOperation.LOAD, request_id, plan.ucm_keys
        )
        return replace(plan, prepared_job=prepared_job)

    def _prepare_dump_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan | None:
        pinned_block_ids = _dump_plan_block_ids(plan)
        if pinned_block_ids and self._gpu_block_pool is None:
            raise RuntimeError(
                "GPU block pool must be bound before scheduling async dump jobs"
            )
        job_id = self._allocate_job_id()
        try:
            accept_mask = self._store_scheduler.prepare_dump(plan.ucm_keys)
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM PrepareDump failed for request %s, job %d, policy %s",
                request_id,
                job_id,
                plan.restore_policy.value,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return None
        keep_mask = np.frombuffer(accept_mask, dtype=np.uint8) != 0
        if not keep_mask.any():
            return None
        if not keep_mask.all():
            plan = _filter_dump_plan(plan, keep_mask)
            pinned_block_ids = _dump_plan_block_ids(plan)
        if pinned_block_ids:
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[block_id] for block_id in pinned_block_ids]
            )
        prepared_job = self._track_prepared_job(
            job_id,
            JobOperation.DUMP,
            request_id,
            plan.ucm_keys,
            pinned_block_ids=pinned_block_ids,
        )
        return replace(plan, prepared_job=prepared_job)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        block_state = scheduler_output.kv_connector_block_state
        if block_state is None:
            raise RuntimeError("SchedulerOutput is missing kv_connector_block_state")
        metadata = UCMConnectorMetadata()
        try:
            offload_keys = self._store_scheduler.prepare_offload()
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM PrepareOffload failed; will retry later",
                client=self._store_scheduler,
                level=logging.WARNING,
            )
        else:
            if offload_keys:
                job = self._track_prepared_job(
                    self._allocate_job_id(),
                    JobOperation.OFFLOAD,
                    None,
                    offload_keys,
                )
                metadata.offload_jobs = (job,)
        self._has_unscheduled_offload = False
        for request_id in block_state.req_ids:
            request_state = self._request_states.get(request_id)
            if (
                request_state is None
                or request_state.num_preemptions
                != request_state.request.num_preemptions
                or request_state.finished
                or request_state.async_load is not None
            ):
                continue
            block_tables = block_state.get_block_ids(request_id)
            scheduled_tokens = scheduler_output.num_scheduled_tokens.get(request_id, 0)
            metadata.requests[request_id] = self._build_request_plan(
                request_id,
                request_state,
                block_tables,
                scheduled_tokens,
                block_state.boundary_state_offloads.get(request_id, ()),
            )
            if scheduled_tokens > 0:
                request_state.needs_load = False
        for request_id, request_state in tuple(self._request_states.items()):
            if request_state.async_load is not None:
                metadata.requests[request_id] = request_state.async_load
                request_state.async_load = None
                self._close_finished_request(request_id, request_state)
        for pending_job in self._undispatched_prefetch_jobs.values():
            request_id = pending_job.request_id
            metadata.requests[request_id] = replace(
                metadata.requests.get(request_id, RequestMetadata(request_id)),
                prefetch_job=pending_job.prepared_job,
            )
        self._undispatched_prefetch_jobs.clear()
        return metadata

    def request_finished(self, request_id: str) -> None:
        request_id = str(request_id)
        request_state = self._request_states.get(request_id)
        if request_state is None:
            return
        job_id = request_state.prefetch_job_id
        if (
            job_id is not None
            and self._undispatched_prefetch_jobs.pop(job_id, None) is not None
        ):
            pending_job = self._pending_jobs.pop(job_id)
            request_state.pending_job_count -= 1
            self._store_scheduler.finish_prefetch(
                pending_job.prepared_job.ucm_keys, False
            )
            request_state.prefetch_job_id = None
        request_state.finished = True
        self._close_finished_request(request_id, request_state)

    def _complete_ready_jobs(self) -> None:
        """Close each prepared window after its own ranks reach terminal IO."""
        for job_id, pending_job in tuple(self._pending_jobs.items()):
            if pending_job.completed_ranks != self._expected_worker_ranks:
                continue
            request_id = pending_job.request_id
            operation = pending_job.operation
            prepared_job = pending_job.prepared_job
            success = not pending_job.failed
            if operation is JobOperation.LOAD:
                self._store_scheduler.finish_load(prepared_job.ucm_keys, success)
            elif operation is JobOperation.DUMP:
                pinned_block_ids = pending_job.pinned_block_ids
                pending_job.pinned_block_ids = ()
                try:
                    self._store_scheduler.finish_dump(prepared_job.ucm_keys, success)
                finally:
                    self._unpin_dump_blocks(pinned_block_ids)
                if success:
                    self._has_unscheduled_offload = True
            elif operation is JobOperation.PREFETCH:
                self._store_scheduler.finish_prefetch(prepared_job.ucm_keys, success)
                request_state = self._request_states[request_id]
                request_state.prefetch_job_id = None
                if not success:
                    request_state.prefetch_failed = True
            else:
                # Every worker claims its subset of this broadcast plan. The
                # shared source pins stay held until all workers reach terminal IO.
                self._store_scheduler.finish_offload(prepared_job.ucm_keys, success)
                if not success:
                    logger.error("UCM offload job %d failed", job_id)
            del self._pending_jobs[job_id]
            if request_id is not None:
                request_state = self._request_states[request_id]
                request_state.pending_job_count -= 1
                self._close_finished_request(request_id, request_state)

    def _close_finished_request(self, request_id: str, state: RequestState) -> None:
        if state.finished and state.async_load is None and state.pending_job_count == 0:
            del self._request_states[request_id]

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        metadata = connector_output.kv_connector_worker_meta
        if metadata is None:
            return
        for request_id in metadata.failed_load_request_ids:
            request_state = self._request_states.get(request_id)
            if request_state is not None:
                # vLLM handles invalid blocks before delivering connector output.
                # Keep the request so subsequent recomputation can still dump KV.
                request_state.hbm_hit_tokens = request_state.request.num_computed_tokens
                request_state.external_hit_tokens = 0
                request_state.needs_load = False
                logger.warning(
                    "UCM request %s load failed; rolling back to hbm_hit_tokens=%d",
                    request_id,
                    request_state.hbm_hit_tokens,
                )
        for job_result in metadata.job_results:
            pending_job = self._pending_jobs.get(job_result.job_id)
            if pending_job is None:
                continue
            pending_job.completed_ranks.add(job_result.rank)
            pending_job.failed |= not job_result.success
            # KV derived from a failed load must not be published. Scope this
            # to the saves reported in this step, including other ranks' saves.
            if (
                pending_job.operation is JobOperation.DUMP
                and pending_job.request_id in metadata.failed_load_request_ids
            ):
                pending_job.failed = True
        self._complete_ready_jobs()

    def has_pending_push_work(self) -> bool:
        return bool(
            self._has_unscheduled_offload
            or self._pending_jobs
            or any(
                state.async_load is not None for state in self._request_states.values()
            )
        )

    def shutdown(self) -> None:
        # An unacknowledged parent can still have Worker subjobs in flight.
        # Leave such reservations to backend recovery, never release them early.
        for request_id, state in tuple(self._request_states.items()):
            self._close_finished_request(request_id, state)

    def _state_dump_plans(
        self, request_state: RequestState, offloads: Sequence[tuple[int, int, int]]
    ) -> tuple[UCMDispatchPlan, ...]:
        """Build one dump plan per complete State checkpoint boundary."""
        hashable_tokens = max(
            request_state.num_tokens - self.context.num_hash_lookahead_tokens, 0
        )
        return _build_state_dump_plans(
            self.spec,
            self.groups_by_policy,
            request_state.common_chunk_hashes,
            num_tokens=hashable_tokens,
            matched_prefix_tokens=(
                request_state.hbm_hit_tokens + request_state.external_hit_tokens
            ),
            offloads=offloads,
        )

    def _build_request_plan(
        self,
        request_id: str,
        request_state: RequestState,
        block_tables: Sequence[Sequence[int]],
        scheduled_tokens: int,
        state_offloads: Sequence[tuple[int, int, int]] = (),
    ) -> RequestMetadata:
        """Build this step's load and save plans."""
        # With the recompute failure policy, vLLM rolls back this valid prefix.
        # num_tokens bounds the request range hashed at the last lookup.
        step_start_token = min(
            request_state.request.num_computed_tokens, request_state.num_tokens
        )
        step_end_token = min(
            step_start_token + scheduled_tokens,
            request_state.num_tokens,
        )
        should_load = request_state.needs_load and (
            scheduled_tokens > 0 or not self.context.use_layerwise
        )
        load_end_token = (
            request_state.hbm_hit_tokens + request_state.external_hit_tokens
        )
        load_start_token = (
            request_state.hbm_hit_tokens if should_load else load_end_token
        )
        # A bounded prefix replay rewinds the scheduler's compute cursor into
        # already cached KV. Forward rebuilds scratch windows there without
        # producing new persistent KV, so never dump the replayed prefix again.
        dump_start_token = max(step_start_token, load_end_token)
        dump_end_token = min(
            step_end_token,
            max(request_state.num_tokens - self.context.num_hash_lookahead_tokens, 0),
        )
        load_plans = self.build_dispatch_plans(
            request_state,
            block_tables,
            load_start_token,
            load_end_token,
            is_load=True,
            scheduled_tokens=scheduled_tokens,
        )
        load_plans = tuple(
            self._prepare_load_plan(request_id, plan) for plan in load_plans
        )
        if any(plan.prepared_job is None for plan in load_plans):
            # Report the missing KV and acknowledge any loads already prepared.
            return RequestMetadata(
                request_id,
                load_plans=load_plans,
                prepare_load_failed=True,
            )
        if not self.context.use_layerwise and should_load:
            return RequestMetadata(request_id, load_plans=load_plans)
        dump_plans = self.build_dispatch_plans(
            request_state, block_tables, dump_start_token, dump_end_token, is_load=False
        ) + self._state_dump_plans(request_state, state_offloads)
        dump_plans = tuple(
            prepared_plan
            for plan in dump_plans
            if (prepared_plan := self._prepare_dump_plan(request_id, plan)) is not None
        )
        return RequestMetadata(request_id, load_plans, dump_plans)

    def build_dispatch_plans(
        self,
        request_state: RequestState,
        block_tables: Sequence[Sequence[int]],
        token_start: int,
        token_end: int,
        *,
        is_load: bool,
        scheduled_tokens: int = 0,
    ) -> tuple[UCMDispatchPlan, ...]:
        """Build FA/WA plans and State load plans for one request step."""
        return _build_dispatch_plans(
            self.spec,
            self.groups_by_policy,
            request_state.common_chunk_hashes,
            block_tables,
            token_start,
            token_end,
            is_load=is_load,
            scheduled_tokens=scheduled_tokens,
        )
