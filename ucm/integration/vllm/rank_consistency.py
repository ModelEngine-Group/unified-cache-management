# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from typing import Any

from ucm.logger import init_logger
from ucm.store.pipeline.errors import StoreNotFoundError, StoreUnhealthyError
from ucm.store.ucmstore_v1 import UcmKVStoreBaseV1

logger = init_logger(__name__)


class RankConsistencyTracker:
    """Scheduler-side set of rank0 block ids whose data is missing on some rank.

    Marked blocks are excluded from external lookups: prefix lookups stop at the
    first marked block, while exact lookups mask only marked keys. A reported rank0 dump success clears the mark (clear_dumped),
    unless some rank reported that block's dump as failed.

    The tracker is a performance guard, not a correctness mechanism: a spurious
    clear costs at most one extra "hit -> load NotFound -> re-mark" round. The
    only ordering contract is that callers apply clear_dumped() before
    mark_missing() for metadata from the same scheduler step, so a fresh mark
    survives a stale dump success reported together with it.
    """

    _MAX_INCONSISTENT_BLOCKS = 2_000_000

    def __init__(self) -> None:
        self._inconsistent: set[bytes] = set()

    def mark_missing(self, rank0_block_ids: set[bytes]) -> int:
        added = 0
        evicted = 0
        for block_id in rank0_block_ids:
            if block_id in self._inconsistent:
                continue
            if len(self._inconsistent) >= self._MAX_INCONSISTENT_BLOCKS:
                self._inconsistent.pop()
                evicted += 1
            self._inconsistent.add(block_id)
            added += 1
        if evicted:
            logger.warning_limit(
                "Rank consistency tracker reached its %d-block limit; "
                "evicted %d inconsistent block records",
                self._MAX_INCONSISTENT_BLOCKS,
                evicted,
            )
        return added

    def clear_dumped(self, rank0_block_ids: set[bytes]) -> int:
        before = len(self._inconsistent)
        self._inconsistent -= rank0_block_ids
        return before - len(self._inconsistent)

    def __len__(self) -> int:
        return len(self._inconsistent)

    def __contains__(self, block_id: bytes) -> bool:
        return block_id in self._inconsistent


class BadDumpTracker:
    """Scheduler-side keys whose latest known dump followed a failed load.

    Every step that dispatches dumps gets a generation. When a request fails to
    load, all of its dumps still in flight are bad, so their keys stay hidden
    until the latest rewrite of that key succeeds. A hidden key keeps one
    repair candidate, the generation of its newest in-flight rewrite. Keys are
    scoped by Store kind because the FA and WA Stores share lookup hashes.
    """

    _MAX_BLOCKED_KEYS = 2_000_000

    def __init__(self) -> None:
        self._generation = 0
        # generation -> request -> keys, for steps not yet reported by workers.
        self._inflight: dict[int, dict[str, set[tuple[str, bytes]]]] = {}
        # Hidden key -> newest generation known to have written bad data.
        self._blocked: dict[tuple[str, bytes], int] = {}
        # Hidden key -> generation of the one rewrite allowed to restore it.
        self._repair_candidates: dict[tuple[str, bytes], int] = {}

    def __len__(self) -> int:
        return len(self._blocked)

    def __contains__(self, key: tuple[str, bytes]) -> bool:
        return key in self._blocked

    def record_dispatch(
        self, keys_by_request: dict[str, set[tuple[str, bytes]]]
    ) -> int:
        """Remember one step's dumps and return its generation, or 0 if none."""
        keys_by_request = {rid: keys for rid, keys in keys_by_request.items() if keys}
        if not keys_by_request:
            return 0
        self._generation += 1
        self._inflight[self._generation] = keys_by_request
        for keys in keys_by_request.values():
            for key in keys:
                if key in self._blocked:
                    # Only the newest rewrite of a hidden key may restore it.
                    self._repair_candidates[key] = self._generation
        return self._generation

    def mark_load_failed(self, request_ids: set[str]) -> int:
        """Hide every in-flight dump of requests whose load failed."""
        before = len(self._blocked)
        touched: set[tuple[str, bytes]] = set()
        # Generations ascend, so the newest bad write of a key wins.
        for generation, keys_by_request in self._inflight.items():
            for request_id in request_ids & keys_by_request.keys():
                for key in keys_by_request[request_id]:
                    self._blocked[key] = max(generation, self._blocked.get(key, 0))
                    touched.add(key)
        for key in touched:
            self._repair_candidates.pop(key, None)
            blocked = self._blocked[key]
            candidate = 0
            for generation, keys_by_request in self._inflight.items():
                if generation <= blocked:
                    continue
                if any(key in keys for keys in keys_by_request.values()):
                    candidate = generation
            if candidate:
                self._repair_candidates[key] = candidate
        added = len(self._blocked) - before
        evicted = len(self._blocked) - self._MAX_BLOCKED_KEYS
        if evicted > 0:
            for key in list(self._blocked)[:evicted]:
                del self._blocked[key]
                self._repair_candidates.pop(key, None)
            logger.warning_limit(
                "Bad dump tracker reached its %d-key limit; evicted %d keys",
                self._MAX_BLOCKED_KEYS,
                evicted,
            )
        return added

    def acknowledge(self, generation: int) -> None:
        """Drop steps whose load results have been reported."""
        for done in [step for step in self._inflight if step <= generation]:
            del self._inflight[done]

    def clear_rewritten(self, reports: set[tuple[str, bytes, int]]) -> int:
        """Restore a hidden key when its current repair candidate succeeds."""
        cleared = 0
        for store_kind, block_id, generation in reports:
            key = (store_kind, block_id)
            candidate = self._repair_candidates.get(key)
            if (
                key in self._blocked
                and candidate is not None
                and generation == candidate
                and generation > self._blocked[key]
            ):
                del self._blocked[key]
                del self._repair_candidates[key]
                cleared += 1
        return cleared


class RankConsistencyManager:
    """Adds cross-rank consistency handling around Store operations.

    Dump results are ``(store kind, block id, generation)`` records. Ranks that
    write the same lookup key must all succeed. Ranks that write different
    keys are merged by writer, and a reported failure removes that key. See
    ``UCMWorkerMetadata.aggregate``.
    """

    def __init__(
        self,
        *,
        is_scheduler: bool,
        use_consistency_manager: bool = True,
        track_bad_dumps: bool = True,
    ) -> None:
        """Configure scheduler filtering and worker-side dump accounting.

        ``track_bad_dumps`` is independent of ``use_consistency_manager``. Turn
        it off only when the engine cannot deliver worker metadata.
        """
        self.enabled = use_consistency_manager
        self._track_dumps = use_consistency_manager or track_bad_dumps
        self._bad_dumps = BadDumpTracker() if is_scheduler and track_bad_dumps else None
        # Worker side: generation of the bound step, and the one still to report.
        self._step_generation = 0
        self._unreported_generation = 0
        self._tracker = (
            RankConsistencyTracker() if is_scheduler and self.enabled else None
        )
        self._missing_reqs: set[str] = set()
        self._missing_blocks: set[bytes] = set()
        self._dump_succeeded_blocks: set[tuple[str, bytes, int]] = set()
        self._dump_failed_blocks: set[tuple[str, bytes, int]] = set()
        self._load_task_contexts: dict[
            int, tuple[UcmKVStoreBaseV1, dict[str, list[bytes]]]
        ] = {}
        self._dump_task_contexts: dict[
            int, tuple[UcmKVStoreBaseV1, dict[str, set[tuple[str, bytes, int]]]]
        ] = {}
        self._dump_blocks_by_request: dict[str, set[tuple[str, bytes, int]]] = {}
        self._dump_failed_blocks_by_request: dict[str, set[tuple[str, bytes, int]]] = {}

    def _is_hidden(self, block_id: bytes, store_kind: str) -> bool:
        return (self._tracker is not None and block_id in self._tracker) or (
            self._bad_dumps is not None and (store_kind, block_id) in self._bad_dumps
        )

    def visible_prefix(
        self, block_ids: list[bytes], store_kind: str = "FA"
    ) -> list[bytes]:
        """Return the leading blocks that lookup is allowed to hit."""
        if not self._tracker and not self._bad_dumps:
            return block_ids
        for index, block_id in enumerate(block_ids):
            if self._is_hidden(block_id, store_kind):
                return block_ids[:index]
        return block_ids

    def lookup_on_prefix(
        self, store: UcmKVStoreBaseV1, block_ids: list[bytes], store_kind: str = "FA"
    ) -> int:
        """Exclude hidden blocks before forwarding a prefix lookup."""
        block_ids = self.visible_prefix(block_ids, store_kind)
        if not block_ids:
            return -1
        return store.lookup_on_prefix(block_ids)

    def lookup_on_reverse(
        self, store: UcmKVStoreBaseV1, block_ids: list[bytes], store_kind: str = "FA"
    ) -> int:
        """Exclude hidden blocks from a reverse lookup.

        A hidden block is treated as a miss so the reverse scan continues to
        the left.  At most one re-query per hidden hit is issued; in practice
        the hidden set is small.
        """
        result = store.lookup_on_reverse(block_ids)
        while result >= 0 and self._is_hidden(block_ids[result], store_kind):
            if result == 0:
                return -1
            result = store.lookup_on_reverse(block_ids[:result])
        return result

    def lookup_all(
        self, store: UcmKVStoreBaseV1, block_ids: list[bytes], store_kind: str = "FA"
    ) -> list[bool]:
        """Mask hidden blocks after forwarding an exact lookup."""
        results = store.lookup(block_ids)
        if not self._tracker and not self._bad_dumps:
            return results
        return [
            False if self._is_hidden(block_id, store_kind) else result
            for block_id, result in zip(block_ids, results)
        ]

    def record_dump_dispatch(
        self, keys_by_request: dict[str, set[tuple[str, bytes]]]
    ) -> int:
        """Scheduler: register one step's dumps and return its generation."""
        if self._bad_dumps is None:
            return 0
        return self._bad_dumps.record_dispatch(keys_by_request)

    def bind_step(self, generation: int) -> None:
        """Worker: attribute the following dumps to the scheduler's step."""
        self._step_generation = generation
        self._unreported_generation = generation

    @property
    def has_dump_report(self) -> bool:
        """Whether the scheduler is waiting for this worker's step or dumps."""
        return bool(
            self._unreported_generation
            or self._dump_succeeded_blocks
            or self._dump_failed_blocks
        )

    def submit_load(
        self,
        store: UcmKVStoreBaseV1,
        block_ids_by_request: dict[str, list[bytes]],
        block_ids: list[bytes],
        shard_indices: list[int],
        ptrs: Any,
        *,
        distribute_backend_load: bool = False,
        event_handle: int = 0,
    ) -> Any:
        """Retain request block IDs and classify immediate NotFound errors."""
        request_context = (
            {
                request_id: list(request_block_ids)
                for request_id, request_block_ids in block_ids_by_request.items()
            }
            if self.enabled
            else {}
        )
        load_options: dict[str, Any] = {}
        if getattr(store, "supports_distributed_backend_load", False):
            load_options["distribute_backend_load"] = distribute_backend_load
        if event_handle:
            load_options["prerequisite_handle"] = event_handle
        try:
            task = store.load_data(
                block_ids,
                shard_indices,
                ptrs,
                **load_options,
            )
        except Exception as error:
            if self.enabled and isinstance(error, StoreNotFoundError):
                self._mark_load_context_missing(request_context)
            raise
        self._load_task_contexts[id(task)] = (store, request_context)
        return task

    def wait_load(self, task: Any) -> None:
        """Wait for the Store task and consume its load context."""
        task_key = id(task)
        if task_key not in self._load_task_contexts:
            raise RuntimeError("Load task was not submitted through submit_load().")
        store, request_context = self._load_task_contexts.pop(task_key)
        try:
            store.wait(task)
        except Exception as error:
            if self.enabled and isinstance(error, StoreNotFoundError):
                self._mark_load_context_missing(request_context)
            raise

    def check_load(self, task: Any) -> bool:
        """Poll a load task without blocking and retain its wait context.

        A successful poll does not remove the context. The caller must invoke
        wait_load() once after completion so the Store can surface deferred
        errors and release task resources.
        """
        task_key = id(task)
        if task_key not in self._load_task_contexts:
            raise RuntimeError("Load task was not submitted through submit_load().")
        store, request_context = self._load_task_contexts[task_key]
        try:
            return store.check(task)
        except Exception as error:
            self._load_task_contexts.pop(task_key, None)
            if self.enabled and isinstance(error, StoreNotFoundError):
                self._mark_load_context_missing(request_context)
            raise

    def submit_dump(
        self,
        store: UcmKVStoreBaseV1,
        block_ids_by_request: dict[str, set[bytes]],
        block_ids: list[bytes],
        shard_indices: list[int],
        ptrs: Any,
        event_handle: int,
        store_kind: str = "FA",
    ) -> Any:
        """Track submitted blocks and the Store used by each dump task."""
        request_context = self._dump_records(block_ids_by_request, store_kind)
        for request_id, request_block_ids in request_context.items():
            self._dump_blocks_by_request.setdefault(request_id, set()).update(
                request_block_ids
            )
        try:
            task = store.dump_data(block_ids, shard_indices, ptrs, event_handle)
        except Exception:
            self._record_dump_failure(request_context)
            raise
        self._dump_task_contexts[id(task)] = (store, request_context)
        return task

    def fail_dump(
        self, block_ids_by_request: dict[str, set[bytes]], store_kind: str = "FA"
    ) -> None:
        """Record blocks whose dump failed before reaching the Store."""
        self._record_dump_failure(self._dump_records(block_ids_by_request, store_kind))

    def _dump_records(
        self, block_ids_by_request: dict[str, set[bytes]], store_kind: str
    ) -> dict[str, set[tuple[str, bytes, int]]]:
        if not self._track_dumps:
            return {}
        return {
            request_id: {
                (store_kind, block_id, self._step_generation) for block_id in block_ids
            }
            for request_id, block_ids in block_ids_by_request.items()
        }

    def wait_dump(self, task: Any) -> None:
        """Wait through the task's Store and record blocks affected by failure."""
        task_key = id(task)
        if task_key not in self._dump_task_contexts:
            raise RuntimeError("Dump task was not submitted through submit_dump().")
        store, request_context = self._dump_task_contexts.pop(task_key)
        try:
            store.wait(task)
        except StoreUnhealthyError:
            self._record_dump_failure(request_context)
            return
        except Exception:
            self._record_dump_failure(request_context)
            raise

    def finish_dump(self, request_ids: set[str]) -> None:
        """Queue dump results for reporting to scheduler.

        Successes and failures of a request are reported together. A failure
        sent ahead of another rank's success could not cancel it.
        """
        pending_request_ids = {
            request_id
            for _, request_context in self._dump_task_contexts.values()
            for request_id in request_context
        }
        unfinished = request_ids & pending_request_ids
        if unfinished:
            raise RuntimeError(
                f"Dump tasks are still pending for requests: {sorted(unfinished)}"
            )
        for request_id in request_ids:
            block_ids = self._dump_blocks_by_request.pop(request_id, set())
            failed_block_ids = self._dump_failed_blocks_by_request.pop(
                request_id, set()
            )
            self._dump_succeeded_blocks.update(block_ids - failed_block_ids)
            self._dump_failed_blocks.update(failed_block_ids)

    def has_pending_updates(self) -> bool:
        """Return whether this worker has consistency events waiting for the scheduler."""
        return self.enabled and bool(
            self._missing_reqs or self._missing_blocks or self._dump_succeeded_blocks
        )

    def update_worker_meta(self, worker_meta: Any) -> None:
        """Move worker events into metadata that will be sent to scheduler."""
        worker_meta.dump_generation = self._unreported_generation
        worker_meta.missing_reqs.update(self._missing_reqs)
        worker_meta.missing_blocks.update(self._missing_blocks)
        worker_meta.dump_succeeded_blocks.update(self._dump_succeeded_blocks)
        worker_meta.dump_failed_blocks.update(self._dump_failed_blocks)
        self._unreported_generation = 0
        self._missing_reqs.clear()
        self._missing_blocks.clear()
        self._dump_succeeded_blocks.clear()
        self._dump_failed_blocks.clear()

    def apply_worker_meta(self, worker_meta: Any) -> None:
        """Apply reported dump results, load failures and load misses."""
        succeeded = worker_meta.dump_succeeded_blocks
        failed = worker_meta.dump_failed_blocks
        if self._bad_dumps is not None:
            hidden = self._bad_dumps.mark_load_failed(worker_meta.load_failed_reqs)
            self._bad_dumps.acknowledge(worker_meta.dump_generation)
            restored = self._bad_dumps.clear_rewritten(succeeded - failed)
            if hidden or restored:
                logger.warning_limit(
                    "Keys dumped after a failed load changed: hidden=%d, "
                    "restored=%d, total=%d",
                    hidden,
                    restored,
                    len(self._bad_dumps),
                )
        if self._tracker is None:
            return
        total_before = len(self._tracker)
        cleared = self._tracker.clear_dumped(
            {block_id for _, block_id, _ in succeeded}
            - {block_id for _, block_id, _ in failed}
        )
        added = self._tracker.mark_missing(worker_meta.missing_blocks)
        total_after = len(self._tracker)
        if added or cleared:
            logger.warning_limit(
                "Rank consistency invalid block set changed after worker metadata "
                "aggregation: added=%d, cleared=%d, total_before=%d, total_after=%d",
                added,
                cleared,
                total_before,
                total_after,
            )

    def _mark_load_context_missing(
        self, block_ids_by_request: dict[str, list[bytes]]
    ) -> None:
        """Queue NotFound rank-0 block IDs for reporting to scheduler."""
        for request_id, block_ids in block_ids_by_request.items():
            self._missing_reqs.add(request_id)
            self._missing_blocks.update(block_ids)

    def _record_dump_failure(
        self, block_ids_by_request: dict[str, set[tuple[str, bytes, int]]]
    ) -> None:
        """Accumulate blocks covered by a failed dump task."""
        for request_id, request_block_ids in block_ids_by_request.items():
            self._dump_failed_blocks_by_request.setdefault(request_id, set()).update(
                request_block_ids
            )
