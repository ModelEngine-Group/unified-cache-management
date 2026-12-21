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
DumpKey = tuple[str, str, bytes]  # Store kind, request ID, lookup hash.
DumpReport = tuple[str, str, bytes, int]  # DumpKey plus dispatch generation.


class RankConsistencyTracker:
    """Scheduler-side set of rank0 block ids whose data is missing on some rank.

    Marked blocks are excluded from external lookups: valid_prefix truncates
    prefix lookups, while membership checks let exact lookups mask only marked
    keys. A reported rank0 dump success clears the mark (clear_dumped),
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

    def valid_prefix(self, block_ids: list[bytes]) -> list[bytes]:
        for index, block_id in enumerate(block_ids):
            if block_id in self._inconsistent:
                return block_ids[:index]
        return block_ids


class BadDumpTracker:
    """Scheduler-side keys dumped after a load failure.

    These keys stay invisible to lookup until a later successful rewrite.
    A rewrite restores lookup only when its dump generation is newer than
    the generation recorded for the bad write.
    """

    _MAX_BAD_DUMP_BLOCKS = 2_000_000

    def __init__(self) -> None:
        self._bad: set[tuple[str, bytes]] = set()
        self._blocked_generation: dict[tuple[str, bytes], int] = {}
        # Latest rewrite dispatched for a hidden (store, key). At most one.
        self._repair_candidates: dict[tuple[str, bytes], tuple[DumpKey, int]] = {}

    def _drop_block(self, block_id: tuple[str, bytes]) -> None:
        self._bad.discard(block_id)
        self._blocked_generation.pop(block_id, None)
        self._repair_candidates.pop(block_id, None)

    def note_repair_dispatch(self, writes: set[DumpKey], generation: int) -> None:
        """Keep only the latest rewrite candidate for each already hidden key."""
        for dump_key in writes:
            store_kind, _, key = dump_key
            block_id = (store_kind, key)
            if block_id in self._bad:
                self._repair_candidates[block_id] = (dump_key, generation)

    def candidate_generation(self, dump_key: DumpKey) -> int | None:
        store_kind, _, key = dump_key
        candidate = self._repair_candidates.get((store_kind, key))
        if candidate is None or candidate[0] != dump_key:
            return None
        return candidate[1]

    def mark(
        self,
        writes: set[DumpKey],
        generations: dict[DumpKey, int],
        fallback_generation: int | None = None,
    ) -> int:
        added = 0
        evicted = 0
        for dump_key in writes:
            store_kind, _, key = dump_key
            block_id = (store_kind, key)
            generation = generations.get(dump_key)
            if generation is None:
                generation = fallback_generation
            if block_id not in self._bad:
                if len(self._bad) >= self._MAX_BAD_DUMP_BLOCKS:
                    evicted_id = self._bad.pop()
                    self._drop_block(evicted_id)
                    evicted += 1
                self._bad.add(block_id)
                added += 1
            # A newer bad write invalidates any in-flight repair candidate.
            self._repair_candidates.pop(block_id, None)
            if generation is None:
                continue
            previous = self._blocked_generation.get(block_id)
            if previous is None or generation > previous:
                self._blocked_generation[block_id] = generation
        if evicted:
            logger.warning_limit(
                "Bad dump tracker reached its %d-block limit; "
                "evicted %d bad dump records",
                self._MAX_BAD_DUMP_BLOCKS,
                evicted,
            )
        return added

    def clear_rewritten(
        self, writes: set[DumpKey], generations: dict[DumpKey, int]
    ) -> int:
        cleared = 0
        for dump_key in writes:
            store_kind, _, key = dump_key
            block_id = (store_kind, key)
            if block_id not in self._bad:
                continue
            candidate = self._repair_candidates.get(block_id)
            if candidate is None or candidate[0] != dump_key:
                continue
            generation = generations.get(dump_key, candidate[1])
            blocked = self._blocked_generation.get(block_id)
            if blocked is None or generation <= blocked:
                continue
            self._drop_block(block_id)
            cleared += 1
        return cleared

    def __len__(self) -> int:
        return len(self._bad)

    def __contains__(self, block_id: tuple[str, bytes]) -> bool:
        return block_id in self._bad

    def valid_prefix(self, block_ids: list[bytes]) -> list[bytes]:
        for index, block_id in enumerate(block_ids):
            if ("FA", block_id) in self._bad:
                return block_ids[:index]
        return block_ids


class RankConsistencyManager:
    """Adds cross-rank consistency handling around Store operations."""

    _HASH_SAMPLE_LIMIT = 4

    def __init__(
        self,
        *,
        is_scheduler: bool,
        use_consistency_manager: bool = True,
        dp_rank: int = 0,
    ) -> None:
        """Configure scheduler filtering and worker-side dump accounting."""
        self.enabled = use_consistency_manager
        self.dp_rank = dp_rank
        self._tracker = (
            RankConsistencyTracker() if is_scheduler and self.enabled else None
        )
        # Load-failure dump isolation is independent of the optional missing-block
        # consistency guard, including MLA/CP paths that leave that guard off.
        self._bad_dumps = BadDumpTracker() if is_scheduler else None
        self._dump_generation = 0
        self._missing_reqs: set[str] = set()
        self._missing_blocks: set[bytes] = set()
        self._dump_succeeded_blocks: set[DumpReport] = set()
        self._dump_failed_blocks: set[DumpReport] = set()
        self._dump_keys_since_meta: dict[str, set[DumpReport]] = {}
        self._load_task_contexts: dict[
            int, tuple[UcmKVStoreBaseV1, dict[str, list[bytes]]]
        ] = {}
        self._dump_task_contexts: dict[
            int, tuple[UcmKVStoreBaseV1, dict[str, set[DumpReport]]]
        ] = {}
        self._dump_blocks_by_request: dict[str, set[DumpReport]] = {}
        self._dump_failed_blocks_by_request: dict[str, set[DumpReport]] = {}

    def _filter_lookup_prefix(self, block_ids: list[bytes]) -> list[bytes]:
        if self._bad_dumps is not None:
            block_ids = self._bad_dumps.valid_prefix(block_ids)
        if self._tracker is not None:
            block_ids = self._tracker.valid_prefix(block_ids)
        return block_ids

    def _is_hidden_lookup_key(self, block_id: bytes, store_kind: str = "FA") -> bool:
        if self._bad_dumps is not None and (store_kind, block_id) in self._bad_dumps:
            return True
        return self._tracker is not None and block_id in self._tracker

    def can_skip_lookup_prefix(self, block_ids: list[bytes]) -> bool:
        """Return whether every key in a skipped lookup prefix is still visible."""
        return self._filter_lookup_prefix(block_ids) == block_ids

    def lookup_on_prefix(self, store: UcmKVStoreBaseV1, block_ids: list[bytes]) -> int:
        """Exclude known-missing and bad-dump blocks before a prefix lookup."""
        block_ids = self._filter_lookup_prefix(block_ids)
        if not block_ids:
            return -1
        return store.lookup_on_prefix(block_ids)

    def lookup_on_reverse(
        self, store: UcmKVStoreBaseV1, block_ids: list[bytes], store_kind: str = "FA"
    ) -> int:
        """Exclude known-missing and bad-dump blocks before a reverse lookup.

        A hidden block is treated as a miss so the reverse scan continues to
        the left. At most one re-query per hidden hit is issued.
        """
        if not block_ids:
            return store.lookup_on_reverse(block_ids)
        result = store.lookup_on_reverse(block_ids)
        if self._tracker is None and self._bad_dumps is None:
            return result
        while result >= 0 and self._is_hidden_lookup_key(block_ids[result], store_kind):
            if result == 0:
                return -1
            result = store.lookup_on_reverse(block_ids[:result])
        return result

    def lookup_all(self, store: UcmKVStoreBaseV1, block_ids: list[bytes]) -> list[bool]:
        """Mask known-missing and bad-dump blocks after an exact lookup."""
        results = store.lookup(block_ids)
        if self._tracker is None and self._bad_dumps is None:
            return results
        return [
            False if self._is_hidden_lookup_key(block_id) else result
            for block_id, result in zip(block_ids, results)
        ]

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
        dump_generation: int = 0,
        generations_by_request: dict[str, int] | None = None,
    ) -> Any:
        """Track submitted blocks and the Store used by each dump task."""
        request_context = {
            request_id: {
                (
                    store_kind,
                    request_id,
                    key,
                    (
                        generations_by_request.get(request_id, dump_generation)
                        if generations_by_request is not None
                        else dump_generation
                    ),
                )
                for key in request_block_ids
            }
            for request_id, request_block_ids in block_ids_by_request.items()
        }
        for request_id, request_block_ids in request_context.items():
            self._dump_blocks_by_request.setdefault(request_id, set()).update(
                request_block_ids
            )
            self._dump_keys_since_meta.setdefault(request_id, set()).update(
                request_block_ids
            )
        try:
            task = store.dump_data(block_ids, shard_indices, ptrs, event_handle)
        except Exception:
            self._record_dump_failure(request_context)
            raise
        self._dump_task_contexts[id(task)] = (store, request_context)
        return task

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
        """Queue terminal dump results for reporting to the scheduler."""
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

    def failed_load_dump_blocks(self, failed_reqs: set[str]) -> set[DumpReport]:
        """Return dump keys submitted for requests whose load failed."""
        block_ids: set[DumpReport] = set()
        for request_id in failed_reqs:
            block_ids.update(self._dump_keys_since_meta.get(request_id, ()))
        return block_ids

    def update_worker_meta(self, worker_meta: Any) -> None:
        """Move worker events into metadata that will be sent to scheduler."""
        if self.enabled:
            worker_meta.missing_reqs.update(self._missing_reqs)
            worker_meta.missing_blocks.update(self._missing_blocks)
            self._missing_reqs.clear()
            self._missing_blocks.clear()
        worker_meta.dump_succeeded_blocks.update(self._dump_succeeded_blocks)
        worker_meta.dump_failed_blocks.update(self._dump_failed_blocks)
        failed_reqs = set(getattr(worker_meta, "load_failed_reqs", ()) or ())
        if failed_reqs:
            worker_meta.load_failed_dump_blocks.update(
                self.failed_load_dump_blocks(failed_reqs)
            )
        self._dump_succeeded_blocks.clear()
        self._dump_failed_blocks.clear()
        self._dump_keys_since_meta.clear()

    def remember_dump_keys(self, writes: set[DumpKey]) -> int:
        """Assign one dump generation and record repair candidates for hidden keys."""
        if self._bad_dumps is None or not writes:
            return self._dump_generation
        self._dump_generation += 1
        generation = self._dump_generation
        self._bad_dumps.note_repair_dispatch(writes, generation)
        return generation

    @staticmethod
    def _dump_identity(record: tuple) -> DumpKey:
        return record[0], record[1], record[2]

    def _generations_from_reports(self, records: set) -> dict[DumpKey, int]:
        """Prefer the generation carried by the dump task over the latest dispatch."""
        generations: dict[DumpKey, int] = {}
        for record in records:
            identity = self._dump_identity(record)
            if len(record) > 3:
                generation = record[3]
            else:
                generation = (
                    None
                    if self._bad_dumps is None
                    else self._bad_dumps.candidate_generation(identity)
                )
                if generation is None:
                    continue
            previous = generations.get(identity)
            if previous is None or generation > previous:
                generations[identity] = generation
        return generations

    def apply_worker_meta(self, worker_meta: Any) -> None:
        """Apply reported dump successes, load misses, and bad dumps."""
        succeeded = set(getattr(worker_meta, "dump_succeeded_blocks", ()) or ())
        failed = set(getattr(worker_meta, "dump_failed_blocks", ()) or ())
        newly_bad = set(getattr(worker_meta, "load_failed_dump_blocks", ()) or ())
        succeeded_ids = {self._dump_identity(record) for record in succeeded}
        failed_ids = {self._dump_identity(record) for record in failed}
        newly_bad_ids = {self._dump_identity(record) for record in newly_bad}
        failed_keys = {(store, key) for store, _, key in failed_ids}
        if self._bad_dumps is not None and (newly_bad or self._bad_dumps):
            added_bad = self._bad_dumps.mark(
                newly_bad_ids,
                self._generations_from_reports(newly_bad),
                fallback_generation=self._dump_generation or None,
            )
            cleared_bad = self._bad_dumps.clear_rewritten(
                {
                    write
                    for write in succeeded_ids
                    if (write[0], write[2]) not in failed_keys
                },
                self._generations_from_reports(succeeded),
            )
            if added_bad or cleared_bad:
                logger.warning(
                    "Bad dump lookup filter changed after worker metadata "
                    "aggregation: dp_rank=%d, added=%d, cleared=%d, total=%d, "
                    "samples=%s",
                    self.dp_rank,
                    added_bad,
                    cleared_bad,
                    len(self._bad_dumps),
                    self._hash_samples(sorted({key for _, _, key in newly_bad_ids})),
                )
        if self._tracker is None:
            return
        total_before = len(self._tracker)
        cleared = self._tracker.clear_dumped(
            {key for _, _, key in succeeded_ids} - {key for _, key in failed_keys}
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

    @staticmethod
    def _hash_samples(block_ids: Any) -> list[str]:
        samples: list[str] = []
        for block_id in block_ids:
            if len(samples) >= RankConsistencyManager._HASH_SAMPLE_LIMIT:
                break
            if isinstance(block_id, (bytes, bytearray)):
                samples.append(block_id.hex()[:16])
            else:
                samples.append(str(block_id)[:16])
        return samples

    def _mark_load_context_missing(
        self, block_ids_by_request: dict[str, list[bytes]]
    ) -> None:
        """Queue NotFound rank-0 block IDs for reporting to scheduler."""
        for request_id, block_ids in block_ids_by_request.items():
            self._missing_reqs.add(request_id)
            self._missing_blocks.update(block_ids)

    def _record_dump_failure(
        self, block_ids_by_request: dict[str, set[DumpReport]]
    ) -> None:
        """Accumulate blocks covered by a failed dump task."""
        for request_id, request_block_ids in block_ids_by_request.items():
            self._dump_failed_blocks_by_request.setdefault(request_id, set()).update(
                request_block_ids
            )
