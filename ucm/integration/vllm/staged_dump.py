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

    def can_reserve_keys(self, keys: list[bytes]) -> bool:
        return len(self.jobs) < 128 and self.inflight.isdisjoint(keys)

    def reserve(self, request_id: str, keys: list[bytes], loading: bool) -> int | None:
        if request_id in self.loading or (keys and not self.can_reserve_keys(keys)):
            return None
        generation = int.from_bytes(uuid.uuid4().bytes[:8], "big") or 1
        self.jobs[generation] = SchedulerDump(
            request_id,
            tuple(keys),
            time.monotonic() + self.timeout,
            {key: self.quarantined[key] for key in keys if key in self.quarantined},
        )
        self.inflight.update(keys)
        if loading:
            self.loading[request_id] = generation
        return generation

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
            if job := self.jobs.get(generation):
                for rank, success in by_rank.items():
                    job.votes[rank] = job.votes.get(rank, True) and success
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
            if self.loading.get(job.request_id) == generation:
                self.loading.pop(job.request_id)
            del self.jobs[generation]

    def decisions(self, preempted=()) -> dict[int, bool]:
        now = time.monotonic()
        for generation, job in self.jobs.items():
            if job.decision is not None:
                continue
            if (
                job.request_id in preempted
                or now >= job.deadline
                or False in job.votes.values()
            ):
                job.decision = False
            elif len(job.votes) == self.ranks:
                job.decision = True
            if job.decision is not None and self.loading.get(job.request_id) == generation:
                self.loading.pop(job.request_id)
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
    tickets: dict[int, Any] = field(default_factory=dict)
    failed: bool = False
    loaded_shards: set[int] = field(default_factory=set)
    vote_sent: bool = False
    sealed: bool = False
    decision: bool | None = None
    finalizing: Future | None = None
    layer_ptrs: Any = None

    def finish(self, store, force_abort: bool = False) -> bool:
        commit = (
            not force_abort
            and self.decision is True
            and not self.failed
            and len(self.shards) == self.expected_shards
            and all(ticket.result() == 1 for ticket in self.tickets.values())
        )
        published = False
        try:
            published = not self.keys or store.finish_staged_files(
                self.keys, self.generation, commit
            )
            if commit and not published:
                store.finish_staged_files(self.keys, self.generation, False)
        finally:
            # Publish the first shard last, because Cache lookup probes it.
            for shard in sorted(self.tickets, reverse=True):
                self.tickets[shard].finish(commit and published)
        return commit and published

    def advance(self, store, executor: ThreadPoolExecutor):
        expired = time.monotonic() >= self.deadline
        if expired or self.decision is False:
            self.sealed = True
        if (
            self.finalizing is not None
            or not self.sealed
            or self.outstanding
            or any(ticket.result() == 0 for ticket in self.tickets.values())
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
        for ticket in self.tickets.values():
            ticket.wait()
        self.finish(store, force_abort=True)
