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

# Scheduler dispatch record: store, request, lookup key, generation.
DumpDispatch = tuple[str, str, bytes, int]
# Worker report: writer, store, request, lookup key, generation.
DumpReport = tuple[int, str, str, bytes, int]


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

    Lookup hides ``(store, key)`` until a strictly later dump generation has
    been rewritten by every writer that claimed that key. Completions are
    tracked per generation so a bad write's own success, or an older rewrite,
    cannot restore lookup.
    """

    _MAX_BAD_DUMP_BLOCKS = 2_000_000

    def __init__(self) -> None:
        self._bad: dict[tuple[str, bytes], int] = {}
        self._dispatch_by_request: dict[str, set[DumpDispatch]] = {}
        self._owned: dict[tuple[str, bytes, int], set[int]] = {}
        self._succeeded: dict[tuple[str, bytes, int], set[int]] = {}
        self._failed: dict[tuple[str, bytes, int], set[int]] = {}
        # Keep request identity so finished dumps can be released later.
        self._owned_by_request: dict[str, set[tuple[int, str, bytes, int]]] = {}
        self._succeeded_by_request: dict[str, set[tuple[int, str, bytes, int]]] = {}
        self._failed_by_request: dict[str, set[tuple[int, str, bytes, int]]] = {}

    def remember(self, records: set[DumpDispatch]) -> None:
        for store_kind, request_id, key, generation in records:
            self._dispatch_by_request.setdefault(request_id, set()).add(
                (store_kind, request_id, key, generation)
            )

    def dispatches_for(self, request_ids: set[str]) -> set[DumpDispatch]:
        records: set[DumpDispatch] = set()
        for request_id in request_ids:
            records.update(self._dispatch_by_request.get(request_id, ()))
        return records

    def mark(self, records: set[DumpDispatch]) -> int:
        added = 0
        evicted = 0
        for store_kind, _request_id, key, generation in records:
            block_id = (store_kind, key)
            previous = self._bad.get(block_id)
            if previous is None:
                if len(self._bad) >= self._MAX_BAD_DUMP_BLOCKS:
                    self._bad.pop(next(iter(self._bad)))
                    evicted += 1
                self._bad[block_id] = generation
                added += 1
            elif generation > previous:
                self._bad[block_id] = generation
        if evicted:
            logger.warning_limit(
                "Bad dump tracker reached its %d-block limit; "
                "evicted %d bad dump records",
                self._MAX_BAD_DUMP_BLOCKS,
                evicted,
            )
        return added

    def _claim(
        self,
        by_request: dict[str, set[tuple[int, str, bytes, int]]],
        writer: int,
        store_kind: str,
        request_id: str,
        key: bytes,
        generation: int,
    ) -> None:
        by_request.setdefault(request_id, set()).add(
            (writer, store_kind, key, generation)
        )

    def note_owned(self, reports: set[DumpReport]) -> None:
        for writer, store_kind, request_id, key, generation in reports:
            self._owned.setdefault((store_kind, key, generation), set()).add(writer)
            self._claim(
                self._owned_by_request,
                writer,
                store_kind,
                request_id,
                key,
                generation,
            )

    def note_success(self, reports: set[DumpReport]) -> None:
        for writer, store_kind, request_id, key, generation in reports:
            block = (store_kind, key, generation)
            self._owned.setdefault(block, set()).add(writer)
            self._succeeded.setdefault(block, set()).add(writer)
            self._claim(
                self._owned_by_request,
                writer,
                store_kind,
                request_id,
                key,
                generation,
            )
            self._claim(
                self._succeeded_by_request,
                writer,
                store_kind,
                request_id,
                key,
                generation,
            )

    def note_failure(self, reports: set[DumpReport]) -> None:
        for writer, store_kind, request_id, key, generation in reports:
            block = (store_kind, key, generation)
            self._owned.setdefault(block, set()).add(writer)
            self._failed.setdefault(block, set()).add(writer)
            self._claim(
                self._owned_by_request,
                writer,
                store_kind,
                request_id,
                key,
                generation,
            )
            self._claim(
                self._failed_by_request,
                writer,
                store_kind,
                request_id,
                key,
                generation,
            )

    def restore_completed(self) -> int:
        restored = 0
        for block_id, blocked in list(self._bad.items()):
            store_kind, key = block_id
            generations = {
                generation
                for store, item_key, generation in self._owned
                if store == store_kind and item_key == key and generation > blocked
            }
            for generation in sorted(generations):
                owned = self._owned.get((store_kind, key, generation), set())
                succeeded = self._succeeded.get((store_kind, key, generation), set())
                failed = self._failed.get((store_kind, key, generation), set())
                if owned and owned <= succeeded and not (owned & failed):
                    del self._bad[block_id]
                    restored += 1
                    break
        return restored

    def forget_request(self, request_id: str) -> None:
        self._dispatch_by_request.pop(request_id, None)

    def release_requests(self, request_ids: set[str]) -> None:
        """Drop dump completions after a request's final reports are applied."""
        released = False
        for request_id in request_ids:
            owned = self._owned_by_request.pop(request_id, None)
            succeeded = self._succeeded_by_request.pop(request_id, None)
            failed = self._failed_by_request.pop(request_id, None)
            if owned is not None or succeeded is not None or failed is not None:
                released = True
        if released:
            self._rebuild_completions()

    def _rebuild_completions(self) -> None:
        self._owned = {}
        self._succeeded = {}
        self._failed = {}
        for reports in self._owned_by_request.values():
            for writer, store_kind, key, generation in reports:
                self._owned.setdefault((store_kind, key, generation), set()).add(
                    writer
                )
        for reports in self._succeeded_by_request.values():
            for writer, store_kind, key, generation in reports:
                self._succeeded.setdefault((store_kind, key, generation), set()).add(
                    writer
                )
        for reports in self._failed_by_request.values():
            for writer, store_kind, key, generation in reports:
                self._failed.setdefault((store_kind, key, generation), set()).add(
                    writer
                )

    def __len__(self) -> int:
        return len(self._bad)

    def __contains__(self, block_id: tuple[str, bytes]) -> bool:
        return block_id in self._bad

    def valid_prefix(self, block_ids: list[bytes], store_kind: str = "FA") -> list[bytes]:
        for index, block_id in enumerate(block_ids):
            if (store_kind, block_id) in self._bad:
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
    ) -> None:
        """Configure scheduler filtering and worker-side dump accounting."""
        self.enabled = use_consistency_manager
        self._tracker = (
            RankConsistencyTracker() if is_scheduler and self.enabled else None
        )
        # Load-failure dump isolation is independent of the optional missing-block
        # consistency guard, including MLA/CP paths that leave that guard off.
        self._bad_dumps = BadDumpTracker() if is_scheduler else None
        self._missing_reqs: set[str] = set()
        self._missing_blocks: set[bytes] = set()
        self._dump_succeeded_blocks: set[bytes] = set()
        self._dump_failed_blocks: set[bytes] = set()
        self._dump_owned_records: set[DumpReport] = set()
        self._dump_success_records: set[DumpReport] = set()
        self._dump_failure_records: set[DumpReport] = set()
        self._dump_records_since_meta: dict[str, set[DumpDispatch]] = {}
        self._load_task_contexts: dict[
            int, tuple[UcmKVStoreBaseV1, dict[str, list[bytes]]]
        ] = {}
        self._dump_task_contexts: dict[
            int,
            tuple[UcmKVStoreBaseV1, dict[str, set[DumpDispatch]], int],
        ] = {}
        self._dump_records_by_request: dict[str, set[DumpDispatch]] = {}
        self._dump_failed_records_by_request: dict[str, set[DumpDispatch]] = {}
        # Compatibility aliases used by existing dump-state tests.
        self._dump_blocks_by_request = self._dump_records_by_request
        self._dump_failed_blocks_by_request = self._dump_failed_records_by_request
        self._dump_generation = 0
        self.dump_writer_id = 0

    def bind_dump_generation(self, generation: int) -> None:
        self._dump_generation = int(generation or 0)

    def set_dump_writer_id(self, writer_id: int) -> None:
        self.dump_writer_id = int(writer_id)

    def remember_dump_keys(self, records: set[DumpDispatch]) -> None:
        if self._bad_dumps is not None and records:
            self._bad_dumps.remember(records)

    def forget_dump_request(self, request_id: str) -> None:
        if self._bad_dumps is not None:
            self._bad_dumps.forget_request(request_id)

    def release_dump_requests(self, request_ids: set[str]) -> None:
        if self._bad_dumps is not None and request_ids:
            self._bad_dumps.release_requests(set(request_ids))

    def hidden_lookup_keys(
        self, block_ids: list[bytes], store_kind: str = "FA"
    ) -> bool:
        if self._bad_dumps is None:
            return False
        return any((store_kind, block_id) in self._bad_dumps for block_id in block_ids)

    def _filter_lookup_prefix(
        self, block_ids: list[bytes], store_kind: str = "FA"
    ) -> list[bytes]:
        if self._bad_dumps is not None:
            block_ids = self._bad_dumps.valid_prefix(block_ids, store_kind)
        if self._tracker is not None:
            block_ids = self._tracker.valid_prefix(block_ids)
        return block_ids

    def _is_hidden_lookup_key(self, block_id: bytes, store_kind: str = "FA") -> bool:
        if self._bad_dumps is not None and (store_kind, block_id) in self._bad_dumps:
            return True
        return self._tracker is not None and block_id in self._tracker

    def lookup_on_prefix(
        self,
        store: UcmKVStoreBaseV1,
        block_ids: list[bytes],
        store_kind: str = "FA",
    ) -> int:
        """Exclude known-missing and bad-dump blocks before a prefix lookup."""
        block_ids = self._filter_lookup_prefix(block_ids, store_kind)
        if not block_ids:
            return -1
        return store.lookup_on_prefix(block_ids)

    def lookup_on_reverse(
        self,
        store: UcmKVStoreBaseV1,
        block_ids: list[bytes],
        store_kind: str = "FA",
    ) -> int:
        """Exclude known-missing and bad-dump blocks before a reverse lookup.

        A hidden block is treated as a miss so the reverse scan continues to
        the left. At most one re-query per hidden hit is issued. ``store_kind``
        selects the bad-dump records for this Store; WA reverse lookup passes
        ``"WA"`` so an FA rewrite of the same hash cannot restore the boundary.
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

    def lookup_all(
        self,
        store: UcmKVStoreBaseV1,
        block_ids: list[bytes],
        store_kind: str = "FA",
    ) -> list[bool]:
        """Mask known-missing and bad-dump blocks after an exact lookup."""
        results = store.lookup(block_ids)
        if self._tracker is None and self._bad_dumps is None:
            return results
        return [
            False if self._is_hidden_lookup_key(block_id, store_kind) else result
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
    ) -> Any:
        """Track submitted blocks and the Store used by each dump task."""
        generation = self._dump_generation
        request_context = {
            request_id: {
                (store_kind, request_id, key, generation)
                for key in request_block_ids
            }
            for request_id, request_block_ids in block_ids_by_request.items()
        }
        for request_id, request_records in request_context.items():
            self._dump_records_by_request.setdefault(request_id, set()).update(
                request_records
            )
            self._dump_records_since_meta.setdefault(request_id, set()).update(
                request_records
            )
            self._dump_owned_records.update(
                (self.dump_writer_id, *record) for record in request_records
            )
        try:
            task = store.dump_data(block_ids, shard_indices, ptrs, event_handle)
        except Exception:
            self._record_dump_failure(request_context)
            raise
        self._dump_task_contexts[id(task)] = (store, request_context, generation)
        return task

    def wait_dump(self, task: Any) -> None:
        """Wait through the task's Store and record blocks affected by failure."""
        task_key = id(task)
        if task_key not in self._dump_task_contexts:
            raise RuntimeError("Dump task was not submitted through submit_dump().")
        store, request_context, _generation = self._dump_task_contexts.pop(task_key)
        try:
            store.wait(task)
        except StoreUnhealthyError:
            self._record_dump_failure(request_context)
            return
        except Exception:
            self._record_dump_failure(request_context)
            raise

    def finish_dump(self, request_ids: set[str]) -> None:
        """Queue successful blocks for reporting to scheduler."""
        pending_request_ids = {
            request_id
            for _, request_context, _generation in self._dump_task_contexts.values()
            for request_id in request_context
        }
        unfinished = request_ids & pending_request_ids
        if unfinished:
            raise RuntimeError(
                f"Dump tasks are still pending for requests: {sorted(unfinished)}"
            )
        for request_id in request_ids:
            records = self._dump_records_by_request.pop(request_id, set())
            failed_records = self._dump_failed_records_by_request.pop(
                request_id, set()
            )
            succeeded = records - failed_records
            self._dump_success_records.update(
                (self.dump_writer_id, *record) for record in succeeded
            )
            if self.enabled:
                succeeded_keys = {
                    key for _store, _request, key, _generation in succeeded
                }
                self._dump_succeeded_blocks.update(succeeded_keys)

    def has_pending_updates(self) -> bool:
        """Return whether this worker has consistency events waiting for the scheduler."""
        consistency_pending = self.enabled and bool(
            self._missing_reqs or self._missing_blocks or self._dump_succeeded_blocks
        )
        dump_pending = bool(
            self._dump_owned_records
            or self._dump_success_records
            or self._dump_failure_records
            or self._dump_records_since_meta
        )
        return consistency_pending or dump_pending

    def failed_load_dump_blocks(self, failed_reqs: set[str]) -> set[DumpReport]:
        """Return dump records submitted for requests whose load failed."""
        reports: set[DumpReport] = set()
        for request_id in failed_reqs:
            for record in self._dump_records_since_meta.get(request_id, ()):
                reports.add((self.dump_writer_id, *record))
        return reports

    def update_worker_meta(self, worker_meta: Any) -> None:
        """Move worker events into metadata that will be sent to scheduler."""
        if self.enabled:
            worker_meta.missing_reqs.update(self._missing_reqs)
            worker_meta.missing_blocks.update(self._missing_blocks)
            worker_meta.dump_succeeded_blocks.update(self._dump_succeeded_blocks)
            worker_meta.dump_failed_blocks.update(self._dump_failed_blocks)
            self._missing_reqs.clear()
            self._missing_blocks.clear()
            self._dump_succeeded_blocks.clear()
            self._dump_failed_blocks.clear()
        if hasattr(worker_meta, "dump_owned_records"):
            worker_meta.dump_owned_records.update(self._dump_owned_records)
        if hasattr(worker_meta, "dump_success_records"):
            worker_meta.dump_success_records.update(self._dump_success_records)
        if hasattr(worker_meta, "dump_failure_records"):
            worker_meta.dump_failure_records.update(self._dump_failure_records)
        failed_reqs = set(getattr(worker_meta, "load_failed_reqs", ()) or ())
        if failed_reqs and hasattr(worker_meta, "load_failed_dump_blocks"):
            worker_meta.load_failed_dump_blocks.update(
                self.failed_load_dump_blocks(failed_reqs)
            )
        self._dump_owned_records.clear()
        self._dump_success_records.clear()
        self._dump_failure_records.clear()
        self._dump_records_since_meta.clear()

    def apply_worker_meta(self, worker_meta: Any) -> None:
        """Apply reported dump successes, load misses, and bad dumps."""
        if self._bad_dumps is not None:
            failed_reqs = set(getattr(worker_meta, "load_failed_reqs", ()) or ())
            newly_bad = set(self._bad_dumps.dispatches_for(failed_reqs))
            for report in getattr(worker_meta, "load_failed_dump_blocks", ()) or ():
                newly_bad.add(report[1:])
            added_bad = self._bad_dumps.mark(newly_bad)
            self._bad_dumps.note_owned(
                set(getattr(worker_meta, "dump_owned_records", ()) or ())
            )
            self._bad_dumps.note_failure(
                set(getattr(worker_meta, "dump_failure_records", ()) or ())
            )
            self._bad_dumps.note_success(
                set(getattr(worker_meta, "dump_success_records", ()) or ())
            )
            cleared_bad = self._bad_dumps.restore_completed()
            if added_bad or cleared_bad:
                logger.warning(
                    "Bad dump lookup filter changed after worker metadata "
                    "aggregation: added=%d, cleared=%d, total=%d, samples=%s",
                    added_bad,
                    cleared_bad,
                    len(self._bad_dumps),
                    self._hash_samples(
                        sorted({record[2] for record in newly_bad})
                    ),
                )
        if self._tracker is None:
            return
        total_before = len(self._tracker)
        cleared = self._tracker.clear_dumped(
            worker_meta.dump_succeeded_blocks - worker_meta.dump_failed_blocks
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
            if isinstance(block_id, tuple) and block_id:
                block_id = block_id[-1]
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
        self, block_ids_by_request: dict[str, set[DumpDispatch]]
    ) -> None:
        """Accumulate blocks covered by a failed dump task."""
        for request_id, request_records in block_ids_by_request.items():
            self._dump_failed_records_by_request.setdefault(request_id, set()).update(
                request_records
            )
            self._dump_failure_records.update(
                (self.dump_writer_id, *record) for record in request_records
            )
            if self.enabled:
                failed_keys = {
                    key for _store, _request, key, _generation in request_records
                }
                self._dump_failed_blocks.update(failed_keys)
