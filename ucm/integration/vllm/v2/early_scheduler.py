"""Optional synchronous READY scheduling for Connector V2.

EarlyScheduler owns vLLM queue transitions. ReadyConnectorScheduler owns
the storage windows and decides when a request can enter that queue.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from heapq import nsmallest
from itertools import chain, count, islice
from typing import TYPE_CHECKING

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from .connector_scheduler import JobOperation
from .early_prefetch import _MAX_RETRIES_PER_STEP, EarlyConnectorScheduler
from .kv_cache_spec import RestorePolicy

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .connector_scheduler import PendingJob, RequestState
    from .early_prefetch import _Offer
    from .protocol import UCMDispatchPlan

logger = logging.getLogger(__name__)


class EarlyScheduler(Scheduler):
    """Admit only ready requests and minimize estimated TTFT on insertion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        connector = getattr(self.connector, "connector_scheduler", None)
        if not isinstance(connector, ReadyConnectorScheduler):
            raise TypeError("EarlyScheduler requires the early_adapter V2 connector")
        if (
            self.policy != SchedulingPolicy.FCFS
            or not isinstance(self.waiting, FCFSRequestQueue)
            or self.scheduler_config.async_scheduling
            or self.vllm_config.speculative_config is not None
            or self.is_encoder_decoder
            or self.is_mm_encoder_only
            or self.need_mamba_block_aligned_split
            or self.prefix_replay_tokens
            or self.aux_output_connector is not None
            or self.cache_aware_window
            or self.kv_cache_manager.coordinator.enable_partial_hash_hits
            or self.use_pp
        ):
            raise ValueError(
                "READY admission requires synchronous FCFS and full prefix hits"
            )
        self._early = connector
        self._model_advanced = False
        connector.bind_queues(self._local_prefix, self._enqueue_ready)

    def _enqueue_ready(self, request: Request) -> None:
        queue = self.waiting
        assert isinstance(queue, FCFSRequestQueue)
        # Only current running work is observable. The engine retains
        # responsibility for actual placement, preemption and future decode.
        budget = BatchBudget(
            self.max_num_scheduled_tokens,
            self.max_num_running_reqs,
            tuple(max(1, r.num_tokens - r.num_computed_tokens) for r in self.running),
            self.scheduler_config.enable_chunked_prefill,
        )
        self._early.insert_ready(request, queue, budget=budget)
        if not self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.discard(request)

    def add_request(self, request: Request) -> None:
        if request.resumable or request.has_encoder_inputs:
            raise ValueError("READY admission requires a fixed decoder prompt")
        super().add_request(request)

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._holds_kv_blocks(request):
            super()._enqueue_waiting_request(request)
            return
        self._early.park(request)
        self.deferred_waiting.add(request)

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        super()._preempt_request(request, timestamp, drop_stale_output)
        # vLLM prepends directly on preemption, bypassing the enqueue hook.
        # Its old local match expired when it released the HBM blocks.
        if self.waiting.peek_request() is not request:
            raise RuntimeError("Unexpected preemption queue order")
        self.waiting.pop_request()
        self._early.park(request)
        self.deferred_waiting.add(request)

    def get_request_counts(self) -> tuple[int, int]:
        running, waiting = super().get_request_counts()
        return running, waiting + len(self._early.preparing)

    def _local_prefix(self, request: Request) -> int:
        _, tokens, _, _ = self._get_local_prefix_cache_hit(request)
        return tokens - tokens % self.block_size

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._pause_state == PauseState.UNPAUSED:
            idle = not (self.running or self.waiting or self.kv_holding_waiting)
            self._early.advance(idle=idle, model_advanced=self._model_advanced)
        output = super().schedule(throttle_prefills=throttle_prefills)
        # Only now has vLLM restored the skipped requests to its FCFS queue.
        self._model_advanced = bool(output.num_scheduled_tokens)
        self._early.repark_expired(self.waiting.remove_request)
        return output


@dataclass(frozen=True)
class BatchBudget:
    """Token and sequence constraints visible to the synchronous scheduler."""

    tokens: int
    sequences: int
    running: tuple[int, ...]
    chunked: bool

    def _append(self, state: tuple[int, int, int], cost: int) -> tuple[int, int, int]:
        step, used, count = state
        if (
            count == self.sequences
            or used == self.tokens
            or (not self.chunked and used and used + cost > self.tokens)
        ):
            step, used, count = step + 1, 0, 0
        # Existing requests have FCFS priority. Full intermediate chunks
        # occupy one sequence by themselves, regardless of prompt length.
        extra, offset = divmod(used + cost - 1, self.tokens)
        return step + extra, offset + 1, 1 if extra else count + 1

    def position(self, waiting: list[int], incoming: int, first_gap: int) -> int:
        """Minimize the sum of predicted completion steps for a legal insertion.

        Args:
            waiting: Frozen prefill costs of existing READY requests.
            incoming: Prefill tokens of the incoming request.
            first_gap: Earliest legal insertion after bypass barriers.

        Returns:
            Latest gap minimizing the sum. Running work is constant across
            candidates. Unknown future decoding and allocation failures are
            excluded, leaving final admission entirely to the engine.
        """
        state = (1, 0, 0)
        for cost in self.running:
            state = self._append(state, cost)
        best = None
        position = len(waiting)
        # Prefix state is shared between adjacent gaps. O(n²) in the READY
        # length with no loop over token count, model steps or Store keys.
        prefix = 0
        for gap in range(len(waiting) + 1):
            if gap >= first_gap:
                probe = self._append(state, incoming)
                score = prefix + probe[0]
                for j in range(gap, len(waiting)):
                    probe = self._append(probe, waiting[j])
                    score += probe[0]
                if best is None or score <= best:
                    best, position = score, gap
            if gap < len(waiting):
                state = self._append(state, waiting[gap])
                prefix += state[0]
        return position


def _minimum_mean_ttft_position(waiting: Iterable[int | None], incoming: int) -> int:
    """Minimize estimated mean TTFT with one stable insertion.

    Args:
        waiting: Estimated service costs in READY order, with None marking
            a request whose bypass budget is exhausted.
        incoming: Estimated service cost of the newly eligible request.

    Returns:
        The minimum-cost insertion index closest to the tail.
    """
    # Elapsed waits and the common divisor cancel. With serial service,
    # crossing one request delays the newcomer by its cost and saves that
    # request the newcomer's cost. Prefix sums cover all gaps in one pass.
    delta = best_delta = position = 0
    for index, cost in enumerate(waiting, start=1):
        if cost is None:
            # All earlier gaps are illegal. The prefix contributes the same
            # cost to every remaining gap, so restart at this boundary.
            delta = best_delta = 0
            position = index
            continue
        delta += cost - incoming
        if delta <= best_delta:
            best_delta = delta
            position = index
    return position


def prefix_length(keys: tuple[bytes, ...], width: int, capacity: int) -> int:
    """Count contiguous complete chunks fitting the unique-block budget.

    Args:
        keys: Chunk-major lookup keys, including every shard.
        width: Number of keys required for a complete chunk.
        capacity: Maximum protected unique blocks.

    Returns:
        Number of usable chunks, excluding any partial final chunk.
    """
    if len(keys) <= capacity:
        return len(keys) // width
    seen = set()
    for index, block in enumerate(keys):
        seen.add(block)
        if len(seen) > capacity:
            return index // width
    return len(keys) // width


def completion_safe(
    capacity: int,
    bounds: Mapping[str, frozenset[bytes]],
    held: Mapping[str, set[bytes]],
) -> bool:
    """Check whether all partial holders can finish in some order.

    Args:
        capacity: Early logical window, after reserving demand space.
        bounds: Maximum prefix dependencies for each preparing request.
        held: Unique references by partial holder after a proposed grant.

    Returns:
        True if a sequence of completions exists. Already runnable requests
        and final LOADs can release independently and do not enter this
        simulation. Actual availability is checked against all live credits.
    """
    owners = Counter(block for blocks in held.values() for block in blocks)
    free = capacity - len(owners)
    if free < 0:
        return False
    pending = list(held)
    live = set(owners)
    while pending:
        blocked = []
        for key in pending:
            if len(bounds[key] - live) > free:
                blocked.append(key)
                continue
            # Only the last reference frees a slot. Removing one live key
            # increases both free and any dependent's missing count by one.
            for block in held[key]:
                owners[block] -= 1
                if not owners[block]:
                    live.remove(block)
                    free += 1
        if len(blocked) == len(pending):
            return False
        pending = blocked
    return True


@dataclass(frozen=True)
class _ReadyPrefix:
    """A snapshot of the local prefix followed by protected L1 chunks."""

    attempt: int
    local: int
    end: int
    remaining_tokens: int
    # Tickets never retain a request or its KV. A new attempt must not
    # refund a committed bypass from a previous use of the same request ID.
    ticket: object = field(default_factory=object, repr=False, compare=False)
    bypasses: set[object] = field(default_factory=set, repr=False, compare=False)


class ReadyConnectorScheduler(EarlyConnectorScheduler):
    """Keep storage admission on the scheduler thread and out of demand probes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_bypasses = self.context.launch_config.get(
            "early_ready_max_bypasses", 8
        )
        if type(self.max_bypasses) is not int or self.max_bypasses < 1:
            raise ValueError("early_ready_max_bypasses must be a positive integer")
        self.preparing: dict[str, Request] = {}
        self._ready: dict[str, _ReadyPrefix] = {}
        self._expired: dict[str, Request] = {}
        self._refreshing: dict[str, _ReadyPrefix] = {}
        self._entered: dict[str, float] = {}
        self._hbm_probes: OrderedDict[str, None] = OrderedDict()
        self._after_io: set[str] = set()
        self._probes_left = 0
        self._bounds: dict[str, frozenset[bytes]] = {}
        self._enqueue: Callable[[Request], None] | None = None
        self._completed: set[str] = set()
        self._sequence = count()
        self._turn: dict[str, int] = {}
        self._local_prefix: Callable[[Request], int] | None = None

    def bind_queues(
        self, local_prefix: Callable[[Request], int], enqueue: Callable[[Request], None]
    ) -> None:
        """Bind the two native FCFS hooks on the scheduler thread."""
        self._local_prefix = local_prefix
        self._enqueue = enqueue

    def park(self, request: Request) -> None:
        """Register a new or preempted attempt without touching the Store."""
        key = str(request.request_id)
        if key in self.preparing or key in self._ready:
            raise RuntimeError("Duplicate waiting request")
        self.preparing[key] = request
        self._entered[key] = self._arrivals.setdefault(key, time.monotonic())
        if self._request_states[key].prefetch_job_id is not None:
            # A previous allocation could bypass an unfinished SSD job.
            # Its preemption cannot overwrite the outstanding job marker.
            self._after_io.add(key)
            self._arrivals.pop(key)

    def _preparation_prefix(self, state: RequestState) -> int:
        assert self._local_prefix is not None
        # Once an unpinned HBM prediction has expired, protect the prefix
        # from the start. Another eviction cannot force a second round.
        key = str(state.request.request_id)
        if key in self._bounds:
            return state.hbm_hit_tokens
        if key in self._refreshing:
            return 0
        return self._local_prefix(state.request)

    def _prepare_for_dispatch(self) -> None:
        # Decisions must be visible before vLLM admits requests. Metadata
        # construction only dispatches the jobs already granted by advance().
        pass

    def _resume_expired(self, key: str) -> None:
        # A temporary HBM bypass must not turn an interrupted partial grant
        # into a fresh HRRN arrival. Preemption starts a distinct attempt.
        if key in self._turn:
            self._continuations[key] = self._entered[key]
            self._completed.add(key)
        else:
            self._arrivals[key] = self._entered[key]

    def _repin_prefetch(self, job: PendingJob) -> None:
        key = job.request_id
        state = self._request_states.get(key)
        if key in self._after_io:
            if state is not None and state.prefetch_job_id is None:
                self._after_io.remove(key)
                self._resume_expired(key)
            return
        if key in self._arrivals or (
            key in self._refreshing
            and key in self._completed
            and key not in self._bounds
        ):
            # Other parts of a retired plan can close in this same callback.
            # No new protection until the fresh contiguous lookup.
            return
        super()._repin_prefetch(job)
        # The parent has closed the Store windows and retired all parts of
        # this callback. Multiple ranks/parts must cause just one recheck.
        if (
            state is None
            or state.finished
            or key not in self.preparing
            or state.prefetch_job_id is not None
        ):
            return
        end = self._prefetch_ends.get(key)
        if state.prefetch_failed:
            self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
        elif (
            end is not None
            and state.num_preemptions == state.request.num_preemptions
            and self._covered(state, end)
        ):
            self._stop_waiting(key)
            self._publish(key, state.hbm_hit_tokens, end)
        else:
            self._completed.add(key)

    def _take_retries(self) -> set[str]:
        if not self._retry_available():
            return set()
        # Deferral moves a waiter to the back of the notification map, but
        # never changes its original turn. Apply the cap after selection.
        eligible = (
            key
            for key, waiter in self._capacity_waiters.items()
            if self._can_retry(key, waiter)
        )
        return set(
            nsmallest(_MAX_RETRIES_PER_STEP, eligible, key=self._turn.__getitem__)
        )

    def _resume_turns(self, retries: set[str]) -> tuple[tuple[str, float], ...]:
        # Readiness changes are sparse. Revisit only the signalled turns in
        # frozen HRRN order, without walking every outstanding producer.
        changed = self._completed | retries
        self._completed.clear()
        return tuple(
            (key, self._continuations[key])
            for key in sorted(changed, key=self._turn.__getitem__)
            if key in self._continuations
        )

    def _publish(
        self, key: str, local: int, end: int, *, hbm_only: bool = False
    ) -> None:
        state = self._request_states[key]
        independent = hbm_only and local == end and local > 0
        if state.finished or (state.prefetch_job_id is not None and not independent):
            raise RuntimeError("Cannot publish an unfinished or retired prefetch")
        assert self._enqueue is not None
        request = self.preparing.pop(key)
        self._hbm_probes.pop(key, None)
        self._bounds.pop(key, None)
        # A common per-token time scale cancels in the comparison. Freeze
        # the estimate here so insertion never reprobes HBM or the Store.
        self._ready[key] = _ReadyPrefix(
            request.num_preemptions, local, end, max(1, state.num_tokens - end)
        )
        previous = self._refreshing.pop(key, None)
        if previous is not None:
            self._ready[key].bypasses.update(previous.bypasses)
        self._enqueue(request)
        if not hbm_only:
            self._turn.pop(key, None)
        self._completed.discard(key)

    def ready_position(
        self,
        request: Request,
        waiting: Iterable[Request],
        *,
        budget: BatchBudget | None = None,
    ) -> int:
        """Choose the latest optimal gap without reordering existing requests."""
        entries = [self._ready[str(queued.request_id)] for queued in waiting]
        incoming = self._ready[str(request.request_id)].remaining_tokens
        if budget is None:
            costs = (
                (
                    entry.remaining_tokens
                    if len(entry.bypasses) < self.max_bypasses
                    else None
                )
                for entry in entries
            )
            return _minimum_mean_ttft_position(costs, incoming)
        first_gap = max(
            (
                i
                for i, entry in enumerate(entries, 1)
                if len(entry.bypasses) >= self.max_bypasses
            ),
            default=0,
        )
        return budget.position(
            [entry.remaining_tokens for entry in entries], incoming, first_gap
        )

    def insert_ready(
        self,
        request: Request,
        waiting: deque[Request],
        *,
        budget: BatchBudget | None = None,
    ) -> None:
        """Insert at the best legal gap and reserve each actual crossing."""
        position = self.ready_position(request, waiting, budget=budget)
        crossed = len(waiting) - position
        ticket = self._ready[str(request.request_id)].ticket
        waiting.insert(position, request)
        # Several completions can arrive before the next allocation. Reserve
        # immediately so they cannot all spend the last bypass of one request.
        for queued in islice(reversed(waiting), crossed):
            self._ready[str(queued.request_id)].bypasses.add(ticket)

    def _covered(self, state: RequestState, end: int) -> bool:
        chunk = self.spec.chunk_size
        hashes = state.chunk_hashes[state.hbm_hit_tokens // chunk : end // chunk]
        required = self._lookup_keys(hashes, RestorePolicy.FA)
        held = self._resident_windows.get(str(state.request.request_id), ())
        return bool(required) and set(required).issubset(held)

    def _hold_resident(self, key: str, tokens: int) -> None:
        super()._hold_resident(key, tokens)
        state = self._request_states[key]
        local = state.hbm_hit_tokens
        if self._covered(state, local + tokens):
            self._publish(key, local, local + tokens)
        elif key not in self._capacity_waiters:
            self._defer(key, self._resident_since[key], refused=True)

    def _offer(self, key: str, entered: float, *, rank: bool = False) -> _Offer | None:
        state = self._request_states[key]
        if state.request.skip_reading_external_kv:
            self._refresh_attempt(state)
            self._publish(key, 0, 0)
            return None
        if key not in self._refreshing:
            self._hbm_probes[key] = None
        offer = super()._offer(key, entered, rank=rank)
        if offer is None and key not in self._ready:
            if key in self._capacity_waiters:
                self._turn.setdefault(key, next(self._sequence))
            else:
                # No external hit: computation needs no storage dependency.
                self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
        return offer

    @property
    def _completion_limit(self) -> int:
        if self._early_pin_ceiling is None:
            return self._prefetch_budget
        return min(self._prefetch_budget, self._early_pin_ceiling)

    def _match_preparation(self, state: RequestState) -> tuple[int, tuple[bytes, ...]]:
        local = self._preparation_prefix(state)
        tokens, lower = self._match(state, local)
        if not tokens:
            return 0, ()
        key = str(state.request.request_id)
        chunk = self.spec.chunk_size
        start = local // chunk
        hashes = state.chunk_hashes[start : (local + tokens) // chunk]
        keys = lower or self._lookup_keys(hashes, RestorePolicy.FA)
        width = len(self.shards_by_policy[RestorePolicy.FA])
        # A changing cache may extend a lookup. Growing a claim after a
        # partial grant would invalidate the proof used by other holders.
        maximum = self._bounds.get(key)
        limit = self._completion_limit
        size = prefix_length(keys, width, limit)
        if maximum is not None:
            for index, block in enumerate(keys[: size * width]):
                if block not in maximum:
                    size = index // width
                    break
        tokens = (start + size) * chunk - local
        if tokens <= self.load_threshold_tokens:
            return 0, ()
        self._bounds[key] = frozenset(keys[: size * width])
        return tokens, lower[: size * width]

    def _affordable_prefix(self, keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        available = self._completion_limit - self._protected_count
        if available >= len(keys):
            return keys
        fresh = set()
        for index, block in enumerate(keys):
            if block not in self._protection_counts:
                fresh.add(block)
                if len(fresh) > available:
                    return keys[:index]
        return keys

    def _protect_resident_hits(self, offer: _Offer) -> None:
        if offer.lower_keys == offer.keys:
            return
        # The maximum claim spans future releases. Until then, a resident
        # suffix must leave room for the earlier holes in this same prefix.
        prefix = self._affordable_prefix(offer.keys)
        if prefix:
            if len(prefix) < len(offer.keys):
                offer = replace(offer, keys=prefix)
            super()._protect_resident_hits(offer)

    def _safe_prefix(self, key: str, keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        capacity = self._completion_limit
        available = capacity - self._protected_count
        keys = self._affordable_prefix(keys)
        if not keys or all(
            len(bound) <= available - len(keys) for bound in self._bounds.values()
        ):
            return keys

        held = {
            owner: set(self._resident_windows[owner])
            for owner in self._bounds
            if self._resident_windows.get(owner)
        }
        for job in self._pending_jobs.values():
            if (
                job.operation == JobOperation.PREFETCH
                and job.request_id in self._bounds
            ):
                held.setdefault(job.request_id, set()).update(job.prepared_job.ucm_keys)
        current = held.get(key, set())

        def safe(size: int) -> bool:
            held[key] = current.union(keys[:size])
            return completion_safe(capacity, self._bounds, held)

        if safe(len(keys)):
            return keys
        # An extra pin can only preserve or reduce completion choices. A
        # native partial grant is also safe because it is a subset.
        lo, hi = 0, len(keys)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if safe(mid):
                lo = mid
            else:
                hi = mid
        return keys[:lo]

    def _pin_ready(self, key: str, keys: tuple[bytes, ...]) -> None:
        super()._pin_ready(key, self._safe_prefix(key, keys))

    def _candidate_windows(
        self, request_id: str, keys: tuple[bytes, ...]
    ) -> Iterator[tuple[bytes, ...]]:
        for proposal in self._prefetch_windows(keys):
            # Each yield may open a new native job. Count the actual grant
            # before considering any subsequent candidates.
            allowed = self._safe_prefix(request_id, proposal)
            if allowed:
                yield allowed
            if len(allowed) != len(proposal):
                return

    def _admit_offer(self, offer: _Offer, *, retry: bool = False) -> None:
        key = offer.request_id
        self._turn.setdefault(key, next(self._sequence))
        super()._admit_offer(offer, retry=retry)
        if (
            self._request_states[key].prefetch_job_id is None
            and key not in self._capacity_waiters
        ):
            # Prepare failed before any grant. Preserve V2's recompute path.
            self._release_resident(key)
            local = self._request_states[key].hbm_hit_tokens
            self._publish(key, local, local)

    def _probe_hbm(self) -> None:
        # Rotate only a bounded sample of existing attempts. Probes do not
        # consume retry turns or change the pinned prefix of a live SSD job.
        assert self._local_prefix is not None
        count = min(len(self._hbm_probes), _MAX_RETRIES_PER_STEP, self._probes_left)
        self._probes_left -= count
        for _ in range(count):
            key = next(iter(self._hbm_probes))
            self._hbm_probes.move_to_end(key)
            state = self._request_states[key]
            request = state.request
            if (
                state.finished
                or state.prefetch_failed
                or state.num_preemptions != request.num_preemptions
                or request.skip_reading_external_kv
            ):
                continue
            local = self._local_prefix(request)
            before = state.hbm_hit_tokens
            if local <= before:
                continue
            try:
                if not self._covered_by_hbm(request, local):
                    continue
            finally:
                state.hbm_hit_tokens = before
            self._stop_waiting(key)
            # Keep existing references through allocation. No additional
            # pins are required when the independent SSD receipt arrives.
            self._resident_since.pop(key, None)
            self._publish(key, local, local, hbm_only=True)

    def advance(self, *, idle: bool, model_advanced: bool = False) -> None:
        """Publish only complete protected ranges or explicit recompute plans.

        Args:
            idle: No other request can release capacity through computation.
            model_advanced: The previous model step could have extended HBM hits.
        """
        if not self.preparing:
            return
        if not self._cache_windows or not self._prefetch_budget:
            raise ValueError(
                "READY scheduling requires Cache and Posix with a prefetch window"
            )
        if model_advanced:
            self._probes_left = len(self._hbm_probes)
        if self._hbm_probes and self._probes_left:
            self._probe_hbm()
        if self._arrivals or self._completed or self._retry_available():
            self.prepare_waiting(retry_capacity=True)

        if (
            idle
            and not self._ready
            and self._capacity_waiters
            and not self._pending_jobs
            and not self._arrivals
            and not self._retry_available()
        ):
            # An oversized prefix or mutually pinned partial grants can fill
            # the window with no producer left. Never demand-read missing SSD
            # slots on the compute path. Consume the longest pinned prefix.
            key = min(self._capacity_waiters, key=self._turn.__getitem__)
            state = self._request_states[key]
            local = self._preparation_prefix(state)
            chunk = self.spec.chunk_size
            limit = max(0, state.num_tokens - self._recompute_tokens) // chunk
            # A local hit may end inside the first external chunk.
            end = local // chunk * chunk
            held = set(self._resident_windows.get(key, ()))
            for block in state.chunk_hashes[local // chunk : limit]:
                if not held.issuperset(self._lookup_keys((block,), RestorePolicy.FA)):
                    break
                end += chunk
            end = max(local, end)
            self._stop_waiting(key)
            logger.warning("READY capacity stall: recompute beyond %d tokens", end)
            self._publish(key, local, end)

    def _withdraw(self, key: str) -> _ReadyPrefix:
        prefix = self._ready.pop(key)
        # A withdrawn insertion never reached allocation. Preserve crossings
        # already charged to this attempt, but refund its own unused ticket.
        for entry in chain(self._ready.values(), self._refreshing.values()):
            entry.bypasses.discard(prefix.ticket)
        return prefix

    def repark_expired(self, remove: Callable[[Request], None]) -> None:
        """Return deferred requests with stale HBM predictions to preparation.

        Args:
            remove: Remove one request from the restored FCFS waiting queue.
        """
        for key, request in self._expired.items():
            remove(request)
            self._refreshing[key] = self._withdraw(key)
            # There was no allocation or LOAD. Holding the unusable suffix
            # could exhaust the window before the gap can be filled.
            self._release_resident(key)
            self.preparing[key] = request
            if self._request_states[key].prefetch_job_id is not None:
                self._after_io.add(key)
            else:
                self._resume_expired(key)
        self._expired.clear()

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        key = str(request.request_id)
        prefix = self._ready[key]
        if prefix.attempt != request.num_preemptions:
            raise RuntimeError("Stale READY prefix")
        state = self._request_states[key]
        state.hbm_hit_tokens = num_computed_tokens
        if request.skip_reading_external_kv or state.prefetch_failed:
            return 0, False
        if num_computed_tokens < prefix.local:
            # A shorter local match leaves a hole before the protected
            # suffix. Defer without doing Store IO inside the demand probe.
            self._expired[key] = request
            logger.info(
                "READY request %s rechecking HBM prefix at allocation (%d -> %d)",
                key,
                prefix.local,
                num_computed_tokens,
            )
            return None, False
        tokens = prefix.end - num_computed_tokens
        return (tokens if tokens > self.load_threshold_tokens else 0), False

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        # A change in the HBM prefix can shorten but never extend the grant.
        held = self._resident_windows.get(request_id, ())
        if not set(plan.all_ucm_keys).issubset(held):
            raise RuntimeError("READY load exceeds its protected prefix")
        return super()._prepare_load_plan(request_id, plan)

    def update_state_after_alloc(
        self, request: Request, num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, num_external_tokens)
        key = str(request.request_id)
        self._ready.pop(key, None)
        self._turn.pop(key, None)
        self._entered.pop(key, None)

    def request_finished(self, request_id: str) -> None:
        key = str(request_id)
        self.preparing.pop(key, None)
        self._expired.pop(key, None)
        self._hbm_probes.pop(key, None)
        self._after_io.discard(key)
        self._refreshing.pop(key, None)
        self._entered.pop(key, None)
        self._bounds.pop(key, None)
        if key in self._ready:
            self._withdraw(key)
        self._completed.discard(key)
        self._turn.pop(key, None)
        super().request_finished(key)

    def shutdown(self) -> None:
        self._local_prefix = None
        self._enqueue = None
        self._ready.clear()
        self._expired.clear()
        self._hbm_probes.clear()
        self._after_io.clear()
        self._refreshing.clear()
        self._entered.clear()
        self._bounds.clear()
        self.preparing.clear()
        self._turn.clear()
        self._completed.clear()
        super().shutdown()
