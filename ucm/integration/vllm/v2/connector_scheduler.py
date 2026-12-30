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
    from .store_metrics import StoreMetrics

logger = init_logger(__name__)
BOUNDARY_LOOKUP_WINDOW = 8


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


def _dump_plan_block_ids(
    plan: UCMDispatchPlan, blocks_per_chunk: Sequence[int]
) -> tuple[int, ...]:
    """Pin the union of accepted chunk rows per group, in block table order."""
    seen: dict[int, None] = {}
    for group_id, ids in zip(plan.group_ids, plan.vllm_block_ids_by_group, strict=True):
        selections = [
            s.chunk_indices for s in plan.shard_plans if s.group_id == group_id
        ]
        if not selections:
            continue
        if all(selection is not None for selection in selections):
            rows = np.unique(np.concatenate(selections))
            ids = (
                np.asarray(ids)
                .reshape(len(plan.token_starts), blocks_per_chunk[group_id])[rows]
                .reshape(-1)
            )
        for block_id in ids:
            if block_id > 0:
                seen.setdefault(int(block_id), None)
    return tuple(seen)


def _filter_dump_plan(plan: UCMDispatchPlan, keep_mask: np.ndarray) -> UCMDispatchPlan:
    """PrepareDump returns shard-major verdicts. Keep parent block tables intact."""
    accepted = []
    start = 0
    for shard in plan.shard_plans:
        end = start + len(shard.ucm_keys)
        mask = keep_mask[start:end]
        start = end
        if mask.all():
            accepted.append(shard)
        elif mask.any():
            rows = np.flatnonzero(mask)
            accepted.append(
                replace(
                    shard,
                    chunk_indices=rows,
                    ucm_keys=tuple(shard.ucm_keys[i] for i in rows),
                )
            )
    return replace(plan, shard_plans=tuple(accepted))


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
    chunk_hashes: tuple[bytes, ...] = ()
    # Cleared after the first scheduled step builds its initial Get plans.
    # JobResult records actual IO completion and success independently.
    needs_load: bool = False
    logged_hit: bool = False


class UCMConnectorScheduler:
    _gpu_block_pool: BlockPool | None = None
    _metrics: StoreMetrics | None = None

    def __init__(
        self,
        context: UCMRuntimeContext,
        *,
        recompute_tokens: int = 1,
        metrics: StoreMetrics | None = None,
    ) -> None:
        self._metrics = metrics
        self.context = context
        self.spec = context.spec
        self.parallel_topology = context.parallel_topology
        # CacheStore joins the worker-led domain after receiving its slot size.
        self._store_scheduler: StoreSchedulerClient | None = None
        self.groups_by_policy = groups_by_restore_policy(self.spec)
        self.shards_by_group: dict[int, tuple[tuple[int, int], ...]] = {}
        self.shards_by_policy: dict[RestorePolicy, tuple[tuple[int, int, int], ...]] = (
            {}
        )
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
        self.wa_dump_block_wise = bool(
            context.launch_config.get("wa_dump_block_wise", True)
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
        if self._store_scheduler is not None:
            return

        first = next(iter(metadata.values()))
        block_size = first.cache_block_size
        for worker in metadata.values():
            if (
                worker.shards_by_group != first.shards_by_group
                or worker.cache_block_size != block_size
            ):
                raise ValueError("Workers disagree on shard keys or cache block size")

        spec = first.spec if first.spec is not None else self.spec
        shards_by_group = dict(first.shards_by_group)
        groups_by_policy = groups_by_restore_policy(spec)
        shards_by_policy = {}
        for policy, groups in groups_by_policy.items():
            shards = []
            for group in groups:
                group_id = group.group_id
                group_shards = shards_by_group.get(group_id)
                if not group_shards:
                    raise ValueError(f"Missing shards for KV group {group_id}")
                for head, dcp in group_shards:
                    shard = (group_id, head, dcp)
                    if not all(0 <= coord <= 255 for coord in shard):
                        raise ValueError(
                            f"Shard coordinates (group, head, dcp) must fit one byte each: {shard}"
                        )
                    shards.append(shard)
            shards_by_policy[policy] = tuple(shards)

        chunk_hasher = self._chunk_hasher
        if spec.chunk_size != self.spec.chunk_size:
            chunk_hasher = RequestHasher(
                self.context.fingerprint
            ).make_request_block_hasher(
                spec.chunk_size,
                num_hash_lookahead_tokens=self.context.num_hash_lookahead_tokens,
            )
        store_scheduler = StoreSchedulerClient(
            self.context.launch_config,
            self.context.store_runtime(block_size),
        )

        self.spec = spec
        self.groups_by_policy = groups_by_policy
        self._chunk_hasher = chunk_hasher
        self.shards_by_group = shards_by_group
        self.shards_by_policy = shards_by_policy
        self._store_scheduler = store_scheduler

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
        """Defer scheduling during prefetch, then load hits synchronously."""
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
            request_state.chunk_hashes = tuple(self._chunk_hasher(request))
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
            request_state.chunk_hashes,
            request_state.num_tokens,
            num_computed_tokens,
        )
        self._touch_hit_keys(
            request_state.chunk_hashes, num_computed_tokens + hit_tokens
        )
        external_hit_tokens = (
            hit_tokens if hit_tokens > self.load_threshold_tokens else 0
        )
        if self.context.use_prefetch and external_hit_tokens > 0 and prefetch_keys:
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
                        "UCM request %s prefetch scheduled: job=%d, keys=%d, "
                        "external_hit_tokens=%d",
                        request_id,
                        job_id,
                        len(accepted_keys),
                        external_hit_tokens,
                    )
                    return None, False
                logger.info(
                    "UCM request %s prefetch accepted no keys, using demand load "
                    "(requested_keys=%d, external_hit_tokens=%d)",
                    request_id,
                    len(prefetch_keys),
                    external_hit_tokens,
                )
        return external_hit_tokens, False

    def update_state_after_alloc(
        self,
        request: Request,
        num_external_tokens: int,
    ) -> None:
        request_state = self._request_states[str(request.request_id)]
        if request_state.num_preemptions is not None and not request_state.logged_hit:
            request_state.logged_hit = True
            # A prefetched request may be looked up repeatedly. Count only the
            # adopted prefix at first allocation and once again after preemption.
            if self._metrics is not None and not request.skip_reading_external_kv:
                self._metrics.record_prefix(
                    request_state.num_tokens,
                    request_state.hbm_hit_tokens,
                    num_external_tokens,
                    self.context.hash_block_size,
                )
            preemption_suffix = (
                f", preemptions={request_state.num_preemptions}"
                if request_state.num_preemptions
                else ""
            )
            logger.info(
                "UCM request %s matched: total_tokens=%d, hbm_hit_tokens=%d, "
                "external_hit_tokens=%d%s",
                request.request_id,
                request_state.num_tokens,
                request_state.hbm_hit_tokens,
                num_external_tokens,
                preemption_suffix,
            )
        if request_state.num_preemptions is not None:
            request_state.external_hit_tokens = num_external_tokens
            request_state.needs_load = num_external_tokens > 0

    def _lookup_keys(
        self, hashes: Sequence[bytes], policy: RestorePolicy
    ) -> tuple[bytes, ...]:
        """Transpose shard-major key columns so each chunk occupies adjacent slots."""
        columns = [
            make_ucm_chunk_ids(hashes, group_id=group, head_shard=head, dcp_shard=dcp)
            for group, head, dcp in self.shards_by_policy[policy]
        ]
        return tuple(key for row in zip(*columns) for key in row)

    def _touch_hit_keys(
        self, chunk_hashes: Sequence[bytes], total_hit_tokens: int
    ) -> None:
        if not total_hit_tokens or not chunk_hashes:
            return
        hashes = chunk_hashes[: total_hit_tokens // self.spec.chunk_size]
        if not hashes:
            return
        keys: list[bytes] = []
        for policy in self.shards_by_policy:
            keys.extend(self._lookup_keys(hashes, policy))
        if not keys:
            return
        try:
            self._store_scheduler.touch(tuple(keys))
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM hit key hotness update failed",
                client=self._store_scheduler,
                level=logging.WARNING,
            )

    def _lookup_boundary_end(
        self, hashes: Sequence[bytes], policy: RestorePolicy, end: int
    ) -> tuple[int, bool]:
        width = len(self.shards_by_policy[policy])
        if width == 1:
            index, lower = self._store_scheduler.lookup_on_reverse(
                self._lookup_keys(hashes[:end], policy)
            )
            return index + 1, lower
        while end:
            start = max(0, end - BOUNDARY_LOOKUP_WINDOW)
            keys = self._lookup_keys(hashes[start:end], policy)
            hits, lower = self._store_scheduler.lookup(keys)
            rows = np.frombuffer(hits, dtype=np.uint8).reshape(end - start, width)
            complete = np.flatnonzero(rows.all(axis=1))
            if complete.size:
                return start + int(complete[-1]) + 1, lower
            end = start
        return 0, False

    def _lookup_hit_tokens(
        self,
        chunk_hashes: Sequence[bytes],
        num_tokens: int,
        hbm_hit_tokens: int,
    ) -> tuple[int, tuple[bytes, ...]]:
        """Find the combined hit boundary across tiers and keys needing prefetch.

        Lookup returns a lower-tier flag for the whole batch. PreparePrefetch
        skips already resident keys in the final prefix and boundary.
        """
        chunk_size = self.spec.chunk_size
        first_chunk_index = hbm_hit_tokens // chunk_size
        max_end = min(
            max(num_tokens - self._recompute_tokens, 0) // chunk_size,
            len(chunk_hashes),
        )
        if not self.groups_by_policy or max_end <= first_chunk_index:
            return 0, ()
        hashes = chunk_hashes[first_chunk_index:max_end]
        fa_width = len(self.shards_by_policy.get(RestorePolicy.FA, ()))
        fa_keys = self._lookup_keys(hashes, RestorePolicy.FA) if fa_width else ()
        boundary_groups = tuple(
            policy for policy in self.shards_by_policy if policy is not RestorePolicy.FA
        )
        end = max_end - first_chunk_index
        fa_end = 0
        fa_from_lower = False
        boundary_from_lower: dict[RestorePolicy, bool] = {}
        boundary_ends: dict[str, int] = {}
        try:
            if fa_keys:
                index, fa_from_lower = self._store_scheduler.lookup_on_prefix(fa_keys)
                end = (index + 1) // fa_width
                if self.context.drop_eagle_block and end > 0:
                    end -= 1
                fa_end = end
            while end and boundary_groups:
                previous_end = end
                for policy in boundary_groups:
                    end, from_lower = self._lookup_boundary_end(hashes, policy, end)
                    boundary_from_lower[policy] = from_lower
                    boundary_ends[policy.value] = end
                    if end == 0:
                        break
                # If a later policy moved the boundary, earlier policies
                # must also hit at the new position.
                if end == previous_end or len(boundary_groups) == 1:
                    break
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.record("connector_lookup_errors_total")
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
            prefetch_keys.extend(fa_keys[: end * fa_width])
        for policy in boundary_groups:
            if boundary_from_lower.get(policy, False):
                prefetch_keys.extend(self._lookup_keys(hashes[end - 1 : end], policy))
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
            keys = plan.all_ucm_keys
            self._store_scheduler.prepare_load(keys)
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.record("connector_load_submit_errors_total")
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
            job_id, JobOperation.LOAD, request_id, keys
        )
        return replace(plan, prepared_job=prepared_job)

    def _prepare_dump_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan | None:
        if self._gpu_block_pool is None and _dump_plan_block_ids(
            plan, self.spec.blocks_per_chunk
        ):
            raise RuntimeError(
                "GPU block pool must be bound before scheduling async dump jobs"
            )
        job_id = self._allocate_job_id()
        try:
            keys = plan.all_ucm_keys
            accept_mask = self._store_scheduler.prepare_dump(keys)
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.record("connector_dump_submit_errors_total")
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
            keys = plan.all_ucm_keys
        pinned_block_ids = _dump_plan_block_ids(plan, self.spec.blocks_per_chunk)
        if pinned_block_ids:
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[block_id] for block_id in pinned_block_ids]
            )
        prepared_job = self._track_prepared_job(
            job_id,
            JobOperation.DUMP,
            request_id,
            keys,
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
                "UCM PrepareOffload failed, skipping this step",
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
            del self._pending_jobs[job_id]
            if request_id is not None:
                request_state = self._request_states[request_id]
                request_state.pending_job_count -= 1
                self._close_finished_request(request_id, request_state)

    def _close_finished_request(self, request_id: str, state: RequestState) -> None:
        if state.finished and state.pending_job_count == 0:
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
            if not job_result.success and not pending_job.failed:
                pending_job.failed = True
                if pending_job.operation is JobOperation.PREFETCH:
                    logger.warning(
                        "UCM prefetch failed for request %s, job %d, rank %s, keys=%d",
                        pending_job.request_id,
                        job_result.job_id,
                        job_result.rank,
                        len(pending_job.prepared_job.ucm_keys),
                    )
                elif pending_job.operation is JobOperation.OFFLOAD:
                    logger.error(
                        "UCM offload failed for job %d, rank %s, keys=%d",
                        job_result.job_id,
                        job_result.rank,
                        len(pending_job.prepared_job.ucm_keys),
                    )
            # KV derived from a failed load must not be published. Scope this
            # to the saves reported in this step, including other ranks' saves.
            if (
                pending_job.operation is JobOperation.DUMP
                and pending_job.request_id in metadata.failed_load_request_ids
            ):
                pending_job.failed = True
        self._complete_ready_jobs()

    def has_pending_push_work(self) -> bool:
        return bool(self._has_unscheduled_offload or self._pending_jobs)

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
            request_state.chunk_hashes,
            shards_by_group=self.shards_by_group,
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
        should_load = request_state.needs_load and scheduled_tokens > 0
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
            request_state.chunk_hashes,
            block_tables,
            token_start,
            token_end,
            shards_by_group=self.shards_by_group,
            is_load=is_load,
            scheduled_tokens=scheduled_tokens,
            wa_dump_block_wise=self.wa_dump_block_wise,
        )
