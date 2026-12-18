# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SchedulerDump:
    request_id: str
    keys: tuple[bytes, ...]
    deadline: float
    quarantine_epochs: dict[bytes, int]
    votes: dict[int, bool] = field(default_factory=dict)
    finished: dict[int, bool] = field(default_factory=dict)
    decision: bool | None = None
    load_blocks: frozenset[int] = field(default_factory=frozenset)


class DumpPublications:
    """Own the lookup fence until every worker has finished the same write."""

    def __init__(self, ranks: int, timeout: float):
        self.ranks = ranks
        self.timeout = timeout
        self.jobs: dict[int, SchedulerDump] = {}
        self.inflight: set[bytes] = set()
        self.quarantined: dict[bytes, int] = {}
        self.quarantine_epoch = 0
        self.loading: dict[str, int] = {}
        # A worker can report that its staged files have been discarded before
        # it reports the load result. Keep that dependency independently.
        self.load_jobs: dict[int, SchedulerDump] = {}

    def can_reserve_keys(self, keys: list[bytes]) -> bool:
        return len(self.jobs) < 128 and self.inflight.isdisjoint(keys)

    def reserve(
        self,
        request_id: str,
        keys: list[bytes],
        loading: bool,
        recoverable=None,
        *,
        load_blocks=(),
    ) -> int | None:
        if request_id in self.loading or (keys and not self.can_reserve_keys(keys)):
            return None
        generation = int.from_bytes(uuid.uuid4().bytes[:8], "big") or 1
        self.jobs[generation] = SchedulerDump(
            request_id,
            tuple(keys),
            time.monotonic() + self.timeout,
            {
                key: self.quarantined[key]
                for key in (keys if recoverable is None else recoverable)
                if key in self.quarantined
            },
            load_blocks=frozenset(load_blocks),
        )
        self.inflight.update(keys)
        if loading:
            self.loading[request_id] = generation
            self.load_jobs[generation] = self.jobs[generation]
        return generation

    def _release_load(self, request_id: str, generation: int) -> None:
        if self.loading.get(request_id) != generation:
            return
        self.loading.pop(request_id, None)
        self.load_jobs.pop(generation, None)

    def reset_load(self, request_id: str) -> None:
        generation = self.loading.get(request_id)
        if generation is None:
            return
        self._release_load(request_id, generation)
        if job := self.jobs.get(generation):
            job.decision = False

    def failed_load(self, request_id, votes) -> bool:
        generation = self.loading.get(request_id)
        job = self.load_jobs.get(generation)
        return job is not None and False in votes.get(generation, {}).values()

    def prefix(self, keys: list[bytes]) -> list[bytes]:
        for index, key in enumerate(keys):
            if key in self.inflight or key in self.quarantined:
                return keys[:index]
        return keys

    def quarantine(self, keys) -> None:
        if keys:
            self.quarantine_epoch += 1
            self.quarantined.update(dict.fromkeys(keys, self.quarantine_epoch))

    def update(self, votes, finished):
        for generation, by_rank in votes.items():
            load_job = self.load_jobs.get(generation)
            if job := load_job or self.jobs.get(generation):
                for rank, success in by_rank.items():
                    job.votes[rank] = job.votes.get(rank, True) and success
                if (
                    load_job and len(job.votes) == self.ranks and all(job.votes.values())
                ):
                    self.loading.pop(job.request_id)
                    del self.load_jobs[generation]
        for generation, by_rank in finished.items():
            job = self.jobs.get(generation)
            if job is None:
                continue
            job.finished.update(by_rank)
            if len(job.finished) < self.ranks:
                continue
            if job.decision is True and all(job.finished.values()):
                for key, epoch in job.quarantine_epochs.items():
                    if self.quarantined.get(key) == epoch:
                        del self.quarantined[key]
            self.inflight.difference_update(job.keys)
            del self.jobs[generation]

    def decisions(self, preempted=(), finished=()) -> dict[int, bool]:
        for request_id in set(finished).union(preempted):
            self.reset_load(request_id)
        now = time.monotonic()
        for generation, job in self.jobs.items():
            if job.decision is not None:
                continue
            if (
                job.request_id in preempted
                or now >= job.deadline
                or False in job.votes.values()
            ):
                # The request can open another generation. This generation's
                # keys stay inflight until its receipts arrive.
                job.decision = False
                self._release_load(job.request_id, generation)
            elif len(job.votes) == self.ranks:
                job.decision = True
        return {
            generation: job.decision
            for generation, job in self.jobs.items()
            if job.decision is not None
        }

    def needs_control_step(self) -> bool:
        # Stop polling a missing worker forever. Keep its key fenced until
        # the worker actually reports that the generation has drained.
        now = time.monotonic()
        return any(now < job.deadline + self.timeout for job in self.jobs.values())


@dataclass
class WorkerDump:
    generation: int
    keys: list[bytes]
    expected_shards: int
    deadline: float
    outstanding: int = 0
    shards: set[int] = field(default_factory=set)
    rows_by_key: dict[bytes, set[int]] = field(default_factory=dict)
    tickets: dict[int, Any] = field(default_factory=dict)
    failed: bool = False
    vote_sent: bool = False
    sealed: bool = False
    decision: bool | None = None
    finalizing: Future | None = None
    layer_ptrs: Any = None
    additional_stores: dict[Any, "WorkerDump"] = field(default_factory=dict)

    def _parts(self, store):
        yield store, self
        yield from self.additional_stores.items()

    def record_submission(self, keys, indices, ticket):
        self.shards.update(indices)
        for key, shard in zip(keys, indices):
            self.rows_by_key.setdefault(key, set()).add(shard)
        self.outstanding += 1
        if ticket is not None:
            self.tickets[(min(indices), len(self.tickets))] = ticket

    def finish(self, store, force_abort: bool = False) -> bool:
        parts = tuple(self._parts(store))
        commit = (
            not force_abort
            and self.decision is True
            and all(
                not part.failed
                and len(part.shards) == part.expected_shards
                and (
                    not part.rows_by_key
                    or all(
                        len(part.rows_by_key.get(key, ())) == part.expected_shards
                        for key in part.keys
                    )
                )
                and all(ticket.result() == 1 for ticket in part.tickets.values())
                for _, part in parts
            )
        )
        published = False
        error = None
        try:
            all_finalized = True
            for part_store, part in parts:
                if part.keys:
                    try:
                        finalized = part_store.finish_staged_files(
                            part.keys, self.generation, commit
                        )
                        all_finalized = all_finalized and finalized
                    except Exception as failure:
                        error = failure
                        all_finalized = False
            published = commit and all_finalized
        finally:
            try:
                if commit and not published:
                    for part_store, part in parts:
                        if part.keys:
                            try:
                                part_store.finish_staged_files(part.keys, self.generation, False)
                            except Exception as failure:
                                error = error or failure
            finally:
                for _, part in parts:
                    # Publish the first shard last, because Cache lookup probes it.
                    for shard in sorted(part.tickets, reverse=True):
                        part.tickets[shard].finish(published)
        if error is not None:
            raise error
        return published

    def advance(self, store, executor: ThreadPoolExecutor):
        expired = time.monotonic() >= self.deadline
        if expired or self.decision is False:
            self.sealed = True
        if (
            self.finalizing is not None
            or not self.sealed
            or any(
                part.outstanding or any(ticket.result() == 0 for ticket in part.tickets.values())
                for _, part in self._parts(store)
            )
            or (self.decision is None and not expired)
        ):
            return
        self.finalizing = executor.submit(
            self.finish,
            store,
            self.decision is None or expired,
        )

    def close(self, store) -> None:
        if self.finalizing is not None:
            self.finalizing.result()
            return
        # At shutdown the caller has already waited for the GPU transfers.
        # A Cache task can finish its D2H before its Posix I/O releases the slot.
        for _, part in self._parts(store):
            for ticket in part.tickets.values():
                ticket.wait()
        self.finish(store, force_abort=True)
