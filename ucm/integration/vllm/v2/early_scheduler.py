"""Optional synchronous READY scheduling for Connector V2.

EarlyScheduler owns vLLM queue transitions. EarlyConnectorScheduler owns
the storage windows and decides when a request can enter that queue.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from heapq import nsmallest
from itertools import chain, count, islice
from typing import TYPE_CHECKING

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from ucm.logger import init_logger

from .connector_scheduler import JobOperation, UCMConnectorScheduler
from .dispatch_planner import _build_shard_plans
from .early_prefetch import (
    PrefetchGroup,
    PrefixObserver,
    _CapacityWaiter,
    _Offer,
    scoring_keys,
)
from .kv_cache_spec import RestorePolicy
from .store_client import PreparedJob, StoreIOError, log_store_failure

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .connector_scheduler import PendingJob, RequestState
    from .protocol import UCMConnectorMetadata, UCMDispatchPlan
    from .runtime import UCMRuntimeContext, UCMStorageHandshake

logger = init_logger(__name__)

_MAX_RETRIES_PER_STEP = 8


class EarlyScheduler(Scheduler):
    """Admit only ready requests and minimize estimated TTFT on insertion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        connector = getattr(self.connector, "connector_scheduler", None)
        if not isinstance(connector, EarlyConnectorScheduler):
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
        # Prefix state is shared between adjacent gaps. O(n簡) in the READY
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


class EarlyConnectorScheduler(UCMConnectorScheduler):
    """Prepare protected prefixes and admit requests to the READY queue."""

    def __init__(self, context: UCMRuntimeContext, *, recompute_tokens: int = 1):
        super().__init__(context, recompute_tokens=recompute_tokens)
        self._arrivals: dict[str, float] = {}
        # Keep the original arrival time while a frozen turn waits for capacity.
        self._continuations: dict[str, float] = {}
        self._capacity_waiters: OrderedDict[str, _CapacityWaiter] = OrderedDict()
        self._capacity_generation = 0
        self._shared_retries: set[str] = set()
        self._store_retries: set[str] = set()
        self._retry_enabled = self.context.use_prefetch
        self._deferrals = 0
        self._retry_attempts = 0
        self._retry_grants = 0
        self._resident_since: dict[str, float] = {}
        self._resident_windows: dict[str, tuple[bytes, ...]] = {}
        self._prefetch_ends: dict[str, int] = {}
        self._cache_windows = False
        self._prefetch_budget = 0
        self._early_pin_ceiling: int | None = None
        # A committed LOAD can outlive its request.
        # Count logical owners per key, independently of native Store references.
        self._load_credits: dict[int, tuple[bytes, ...]] = {}
        self._protection_counts: Counter[bytes] = Counter()
        self._reserved_prefetch: set[bytes] = set()
        self._prefetch_parts: dict[str, dict[int, PreparedJob]] = {}
        self._observer: PrefixObserver | None = None
        self._ranked_offers = 0
        self._partial_offers = 0
        self._observation_misses = 0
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

    def set_xfer_handshake_metadata(
        self, metadata: Mapping[int | tuple[int, ...], UCMStorageHandshake]
    ) -> None:
        if self._store_scheduler is not None:
            return
        super().set_xfer_handshake_metadata(metadata)
        config = self.context.launch_config
        cfg = config.get("store_config", config)
        pipeline = str(cfg.get("store_pipeline", ""))
        stores = [store.strip().lower() for store in pipeline.split("|")]
        observed = stores == ["cache", "lookupobserver", "posix"]
        self._retry_enabled = False
        if not observed and stores != ["cache", "posix"]:
            return
        if set(self.groups_by_policy) != {RestorePolicy.FA}:
            return
        if observed:
            self._observer = PrefixObserver(self._store_scheduler._proxy.__file__)
        self._cache_windows = True
        block_size = next(iter(metadata.values())).cache_block_size
        # V2 Pipeline::Create aligns slots even when the model's negotiated
        # transfer size is smaller. Raw payload bytes overstate L1 capacity.
        alignment = 4096
        slot_bytes = ((block_size + alignment - 1) // alignment) * alignment
        slots = (int(cfg.get("cache_buffer_capacity_gb", 128)) << 30) // slot_bytes
        ratio = float(cfg.get("cache_prefetch_window_ratio", 0.25))
        self._prefetch_budget = math.ceil(slots * ratio)
        self._retry_enabled = self.context.use_prefetch and self._prefetch_budget > 0

        # PreparePrefetch already checks live headroom. Only early pins use
        # PrepareLoad, which can take references without that check.
        exclusive = int(cfg.get("cache_load_exclusive_buffer_number", 1024))
        self._early_pin_ceiling = slots - min(exclusive, slots // 2)

    def bind_queues(
        self, local_prefix: Callable[[Request], int], enqueue: Callable[[Request], None]
    ) -> None:
        """Bind the two native FCFS hooks on the scheduler thread."""
        self._local_prefix = local_prefix
        self._enqueue = enqueue

    def on_new_request(self, request: Request) -> None:
        key = str(request.request_id)
        if key in self._request_states:
            raise RuntimeError("Cannot reuse a request ID with outstanding V2 windows")
        super().on_new_request(request)
        if self.context.use_prefetch and not request.skip_reading_external_kv:
            self._arrivals[key] = time.monotonic()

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
            self._prepare_waiting()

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

    def _prepare_waiting(self) -> None:
        """Resume eligible turns before admitting a fresh HRRN round."""
        retries = self._take_retries()
        # Finish each eligible handoff before a new lookup can pin that room.
        for key, entered in self._resume_turns(retries):
            waiter = self._capacity_waiters.get(key)
            if waiter is not None:
                if key not in retries or not self._can_retry(key, waiter):
                    continue
                self._remove_waiter(key)
                state = self._request_states.get(key)
                if (
                    state is None
                    or state.finished
                    or state.prefetch_failed
                    or state.prefetch_job_id is not None
                    or state.request.num_preemptions != waiter.preemptions
                    or state.request.skip_reading_external_kv
                ):
                    self._continuations.pop(key, None)
                    self._release_resident(key)
                    continue
            if self._request_states[key].prefetch_job_id is not None:
                continue
            offer = self._offer(key, entered)
            if offer is not None:
                self._admit_offer(offer, retry=key in retries)
            elif key not in self._capacity_waiters:
                del self._continuations[key]

        if not self._arrivals or self._retry_available():
            return
        now = time.monotonic()
        arrivals = (self._offer(k, t) for k, t in self._arrivals.items())
        ordered = self._order_new_offers([offer for offer in arrivals if offer], now)
        self._arrivals.clear()
        for offer in ordered:
            self._admit_offer(offer)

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

    def _refresh_attempt(self, request_state: RequestState) -> None:
        request = request_state.request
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
                    request.request_id,
                    request.num_preemptions,
                    request_state.num_tokens,
                )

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

    def _match(
        self, request_state: RequestState, num_computed_tokens: int
    ) -> tuple[int, tuple[bytes, ...]]:
        request_state.hbm_hit_tokens = num_computed_tokens
        if (
            request_state.request.skip_reading_external_kv
            or request_state.prefetch_failed
        ):
            return 0, ()
        hit_tokens, prefetch_keys = self._lookup_hit_tokens(
            request_state.chunk_hashes,
            request_state.num_tokens,
            num_computed_tokens,
        )
        return (
            (hit_tokens, prefetch_keys)
            if hit_tokens > self.load_threshold_tokens
            else (0, ())
        )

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

    def _lookup_offer(self, key: str, entered: float) -> _Offer | None:
        state = self._request_states[key]
        if state.finished:
            self._release_resident(key)
            return None
        if state.num_preemptions != state.request.num_preemptions:
            self._release_resident(key)
        self._refresh_attempt(state)
        observer = self._observer
        active = observer is not None and observer.begin()
        lower = None
        try:
            tokens, keys = self._match_preparation(state)
        finally:
            if active:
                lower = observer.end()
        if not keys:
            if tokens:
                self._resident_windows.setdefault(key, ())
                self._resident_since[key] = entered
                self._hold_resident(key, tokens)
            else:
                self._release_resident(key)
            return None
        # A score is a snapshot. Keep the full prefix for revalidation at
        # admission because earlier grants may evict an unprotected key.
        work = scoring_keys(keys, lower) if observer is not None else None
        return _Offer(key, entered, tokens, keys, work)

    def _offer(self, key: str, entered: float) -> _Offer | None:
        state = self._request_states[key]
        if state.request.skip_reading_external_kv:
            self._refresh_attempt(state)
            self._publish(key, 0, 0)
            return None
        if key not in self._refreshing:
            self._hbm_probes[key] = None
        offer = self._lookup_offer(key, entered)
        if offer is None and key not in self._ready:
            if key in self._capacity_waiters:
                self._turn.setdefault(key, next(self._sequence))
            else:
                # No external hit: computation needs no storage dependency.
                self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
        return offer

    def _order_new_offers(self, offers: list[_Offer], now: float) -> list[_Offer]:
        if len(offers) < 2:
            return offers

        if self._observer is not None:
            self._ranked_offers += len(offers)
            for offer in offers:
                if offer.lower_keys is None:
                    self._observation_misses += 1
                elif len(offer.lower_keys) < len(offer.keys):
                    self._partial_offers += 1

        # A new round observes newly published blocks during lookup. Never
        # rescore a partially admitted request while it waits for capacity.
        return sorted(offers, key=lambda offer: offer.priority(now))

    def _admit_offer(self, offer: _Offer, *, retry: bool = False) -> None:
        key = offer.request_id
        self._turn.setdefault(key, next(self._sequence))
        self._protect_resident_hits(offer)
        if retry:
            self._retry_attempts += 1
        if self._prepare_prefetch(key, offer.keys, offer.tokens, offer.entered):
            if retry:
                self._retry_grants += 1
        elif key not in self._capacity_waiters:
            self._continuations.pop(key, None)
        if (
            self._request_states[key].prefetch_job_id is None
            and key not in self._capacity_waiters
        ):
            # Prepare failed before any grant. Preserve V2's recompute path.
            self._release_resident(key)
            local = self._request_states[key].hbm_hit_tokens
            self._publish(key, local, local)

    @property
    def _protected_count(self) -> int:
        return len(self._protection_counts)

    @property
    def _completion_limit(self) -> int:
        if self._early_pin_ceiling is None:
            return self._prefetch_budget
        return min(self._prefetch_budget, self._early_pin_ceiling)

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

    def _window_keys(self, keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        """Select resident keys within the early pin and joint limits."""
        room = max(0, self._completion_limit - self._protected_count)
        selected = []
        for block in dict.fromkeys(keys):
            if block in self._reserved_prefetch:
                continue
            if block in self._protection_counts:
                # A second reader needs its own reference even at a full budget.
                selected.append(block)
            elif room > 0:
                selected.append(block)
                room -= 1
        return tuple(selected)

    def _prefetch_windows(self, keys: tuple[bytes, ...]) -> Iterator[tuple[bytes, ...]]:
        """Yield fresh candidates after charging each preceding Store grant."""
        if not self._cache_windows:
            yield keys
            return
        if self._protected_count >= self._prefetch_budget:
            return

        # A demand fill may be invisible to early. An empty native grant can
        # mean that every offered key is present, even with free slots left.
        fresh = (k for k in dict.fromkeys(keys) if k not in self._protection_counts)
        while (room := self._prefetch_budget - self._protected_count) > 0:
            batch = tuple(islice(fresh, room))
            if not batch:
                return
            yield batch
            if len(batch) < room:
                return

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

    def _prepare_prefetch(
        self,
        request_id: str,
        prefetch_keys: tuple[bytes, ...],
        external_hit_tokens: int,
        entered: float,
    ) -> bool:
        jobs = []
        attempted = False
        for candidates in self._candidate_windows(request_id, prefetch_keys):
            attempted = True
            try:
                accepted = self._store_scheduler.prepare_prefetch(candidates)
            except Exception as exc:
                log_store_failure(
                    logger,
                    exc,
                    "UCM PreparePrefetch failed for request %s after %d grants",
                    request_id,
                    len(jobs),
                    client=self._store_scheduler,
                    level=logging.WARNING,
                )
                # Keep earlier grants paired. An error without a grant falls
                # back to recomputation and must not be treated as capacity pressure.
                if not jobs:
                    return False
                break
            if not accepted:
                continue
            if self._cache_windows:
                self._reserved_prefetch.update(accepted)
                self._protection_counts.update(accepted)
            job = self._track_prepared_job(
                self._allocate_job_id(), JobOperation.PREFETCH, request_id, accepted
            )
            jobs.append(job)

        if not jobs:
            if self._retry_enabled:
                self._defer(request_id, entered, prefetch_keys, refused=attempted)
            return False

        self._request_states[request_id].prefetch_job_id = jobs[0].job_id
        if len(jobs) > 1:
            self._prefetch_parts[request_id] = {job.job_id: job for job in jobs}
        self._continuations.setdefault(request_id, entered)
        for job in jobs:
            logger.info(
                "UCM request %s prefetch scheduled: job=%d, chunks=%d, "
                "external_hit_tokens=%d",
                request_id,
                job.job_id,
                len(job.ucm_keys),
                external_hit_tokens,
            )
        # Partial acceptance only proves which keys are in flight. The end
        # of the matched prefix can lie beyond the last accepted key.
        state = self._request_states[request_id]
        self._prefetch_ends[request_id] = state.hbm_hit_tokens + external_hit_tokens
        return True

    def _hold_resident(self, key: str, tokens: int) -> None:
        state = self._request_states[key]
        chunk = self.spec.chunk_size
        start = state.hbm_hit_tokens // chunk
        end = (state.hbm_hit_tokens + tokens) // chunk
        # The same scheduler owns lookup and eviction. No intervening Store
        # allocation may invalidate the resident-only observation before pinning.
        shards = _build_shard_plans(
            self.groups_by_policy[RestorePolicy.FA],
            state.chunk_hashes[start:end],
            self.shards_by_group,
        )
        keys = tuple(k for shard in shards for k in shard.ucm_keys)
        selected = self._window_keys(keys)
        self._pin_ready(key, selected)
        if len(selected) < len(set(keys)):
            self._defer(key, self._resident_since[key])
        current = self._resident_windows.get(key, ())
        if current != keys and len(current) == len(keys) and set(current) == set(keys):
            # Partial grants arrive in IO order. V2 dispatch is shard-major.
            self._resident_windows[key] = keys
        local = state.hbm_hit_tokens
        if self._covered(state, local + tokens):
            self._publish(key, local, local + tokens)
        elif key not in self._capacity_waiters:
            self._defer(key, self._resident_since[key], refused=True)

    def _protect_resident_hits(self, offer: _Offer) -> None:
        if offer.lower_keys == offer.keys:
            return
        # The maximum claim spans future releases. Until then, a resident
        # suffix must leave room for the earlier holes in this same prefix.
        prefix = self._affordable_prefix(offer.keys)
        if not prefix:
            return
        if offer.lower_keys is None:
            # Without per-key tier information, a joined fill must stay unpinned.
            for block in prefix:
                self._pin_confirmed(offer.request_id, offer.entered, (block,))
            return
        lower = set(offer.lower_keys)
        resident = tuple(block for block in prefix if block not in lower)
        self._pin_confirmed(offer.request_id, offer.entered, resident)

    def _pin_confirmed(self, key: str, entered: float, keys: tuple[bytes, ...]) -> None:
        # Taking another PrepareLoad on a pending reservation would prevent its
        # last holder from publishing it. Only acquire published L1 slots.
        keys = self._window_keys(keys)
        if not keys:
            return
        try:
            end, lower = self._store_scheduler.lookup_on_prefix(keys)
        except (StoreIOError, self._store_scheduler._proxy.UcmError) as exc:
            log_store_failure(
                logger,
                exc,
                "Cannot verify resident keys for %s",
                key,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return
        if lower or end + 1 != len(keys):
            # A single joined fill must not discard the other published pins.
            if len(keys) > 1:
                middle = len(keys) // 2
                self._pin_confirmed(key, entered, keys[:middle])
                self._pin_confirmed(key, entered, keys[middle:])
            return
        self._pin_ready(key, keys)
        if self._resident_windows.get(key):
            self._resident_since[key] = entered

    def _pin_ready(self, key: str, keys: tuple[bytes, ...]) -> None:
        keys = self._safe_prefix(key, keys)
        current = self._resident_windows.get(key, ())
        pinned = set(current)
        fresh = tuple(k for k in dict.fromkeys(keys) if k not in pinned)
        if not fresh:
            return
        try:
            self._store_scheduler.prepare_load(fresh)
        except (StoreIOError, self._store_scheduler._proxy.UcmError) as exc:
            log_store_failure(
                logger,
                exc,
                "Resident window unavailable for request %s; retrying before admission",
                key,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return
        self._resident_windows[key] = current + fresh
        self._protection_counts.update(fresh)

    def _release_resident(self, key: str) -> None:
        self._resident_since.pop(key, None)
        keys = self._resident_windows.pop(key, ())
        if keys:
            self._store_scheduler.finish_load(keys, False)
            before = self._protected_count
            self._drop_protection(keys)
            if self._protected_count < before:
                self._capacity_generation += 1

    def _drop_protection(self, keys: tuple[bytes, ...]) -> None:
        for block in keys:
            count = self._protection_counts[block]
            if count == 1:
                del self._protection_counts[block]
            elif count > 1:
                self._protection_counts[block] = count - 1
            else:
                raise RuntimeError("Early protection released twice")

    def _stop_waiting(self, key: str) -> None:
        self._arrivals.pop(key, None)
        self._continuations.pop(key, None)
        self._remove_waiter(key)

    def _remove_waiter(self, key: str) -> None:
        self._capacity_waiters.pop(key, None)
        self._shared_retries.discard(key)
        self._store_retries.discard(key)

    def _defer(
        self,
        key: str,
        entered: float,
        keys: tuple[bytes, ...] = (),
        *,
        refused: bool = False,
    ) -> None:
        self._deferrals += 1
        self._continuations.setdefault(key, entered)
        self._remove_waiter(key)
        self._capacity_waiters[key] = _CapacityWaiter(
            self._capacity_generation,
            self._request_states[key].request.num_preemptions,
            tuple(k for k in keys if k in self._reserved_prefetch),
            self._observed_pins() if refused and self._cache_windows else None,
        )

    def _has_credit(self) -> bool:
        return not self._cache_windows or self._protected_count < self._prefetch_budget

    def _observed_pins(self) -> int:
        """Count visible slot owners for retry hints, never for admission."""
        # The Store counts a joined slot once. LOAD may also carry a logical
        # credit. Only inspect these windows on a native refusal or release.
        extra = {
            block
            for job in self._pending_jobs.values()
            if job.operation is not JobOperation.PREFETCH
            for block in job.prepared_job.ucm_keys
            if block not in self._protection_counts
        }
        return self._protected_count + len(extra)

    def _store_released(self) -> None:
        if not self._cache_windows:
            self._capacity_generation += 1
            return
        if not self._has_credit():
            return
        pins = None
        for key, waiter in self._capacity_waiters.items():
            if waiter.store_pins is None:
                continue
            if pins is None:
                pins = self._observed_pins()
            if pins < waiter.store_pins:
                self._store_retries.add(key)

    def _can_retry(self, key: str, waiter: _CapacityWaiter) -> bool:
        if key in self._shared_retries:
            return True
        if not self._has_credit():
            return False
        if waiter.generation != self._capacity_generation:
            return True
        if key in self._store_retries:
            # Earlier turns can have spent the released slot in this same pass.
            if (
                waiter.store_pins is not None
                and self._observed_pins() < waiter.store_pins
            ):
                return True
            self._store_retries.discard(key)
        return False

    def _retry_available(self) -> bool:
        oldest = next(iter(self._capacity_waiters.values()), None)
        return bool(self._shared_retries) or (
            self._has_credit()
            and (
                bool(self._store_retries)
                or (
                    oldest is not None
                    and oldest.generation != self._capacity_generation
                )
            )
        )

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

    def _covered(self, state: RequestState, end: int) -> bool:
        chunk = self.spec.chunk_size
        hashes = state.chunk_hashes[state.hbm_hit_tokens // chunk : end // chunk]
        required = self._lookup_keys(hashes, RestorePolicy.FA)
        held = self._resident_windows.get(str(state.request.request_id), ())
        return bool(required) and set(required).issubset(held)

    def _covered_by_hbm(self, request: Request, local: int) -> bool:
        # The final recompute suffix and an unaligned tail cannot extend the
        # external hit. An HBM prefix ending before that boundary still can.
        chunk = self.spec.chunk_size
        end = max(len(request.all_token_ids) - self._recompute_tokens, 0)
        if local <= 0:
            return False
        if local // chunk >= end // chunk:
            return True
        key = str(request.request_id)
        state = self._request_states[key]
        matched = self._prefetch_ends.get(key)
        if (
            state.prefetch_job_id is None
            or state.num_preemptions != request.num_preemptions
            or matched is None
            or local < matched
        ):
            return False
        # Another writer could have extended the prefix since the offer.
        hits, _ = self._match(state, local)
        return not hits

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

    def _resume_expired(self, key: str) -> None:
        # A temporary HBM bypass must not turn an interrupted partial grant
        # into a fresh HRRN arrival. Preemption starts a distinct attempt.
        if key in self._turn:
            self._continuations[key] = self._entered[key]
            self._completed.add(key)
        else:
            self._arrivals[key] = self._entered[key]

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

    def update_state_after_alloc(
        self, request: Request, num_external_tokens: int
    ) -> None:
        # A probe may be followed by a failed HBM allocation. Only a committed
        # demand path supersedes the speculative opportunity.
        super().update_state_after_alloc(request, num_external_tokens)
        key = str(request.request_id)
        self._stop_waiting(key)
        if not num_external_tokens:
            self._release_resident(key)
        self._ready.pop(key, None)
        self._turn.pop(key, None)
        self._entered.pop(key, None)

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        # A change in the HBM prefix can shorten but never extend the grant.
        held = self._resident_windows.get(request_id, ())
        if not set(plan.all_ucm_keys).issubset(held):
            raise RuntimeError("READY load exceeds its protected prefix")
        if held and plan.all_ucm_keys == held:
            # Transfer ownership to the normal job. Only its all-rank receipt
            # can now finish this window, even if the request gets cancelled.
            job = self._track_prepared_job(
                self._allocate_job_id(), JobOperation.LOAD, request_id, held
            )
            del self._resident_windows[request_id]
            self._resident_since.pop(request_id, None)
            self._load_credits[job.job_id] = held
            return replace(plan, prepared_job=job)
        try:
            prepared = super()._prepare_load_plan(request_id, plan)
        except Exception:
            self._release_resident(request_id)
            raise
        if prepared.prepared_job is None:
            self._release_resident(request_id)
        else:
            self._handoff_load_credit(request_id, prepared.prepared_job)
        return prepared

    def _handoff_load_credit(self, key: str, job: PreparedJob) -> None:
        """Carry only this request's early keys into a separate demand window."""
        held = self._resident_windows.get(key, ())
        if held:
            # HBM can remove part of the prefix, and demand can add a suffix.
            # Take the overlap before closing the old window to avoid a gap.
            overlap = set(held).intersection(job.ucm_keys)
            if overlap:
                self._load_credits[job.job_id] = tuple(overlap)
                self._protection_counts.update(overlap)
        self._release_resident(key)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        order = dict.fromkeys(
            job.request_id for job in self._undispatched_prefetch_jobs.values()
        )
        metadata = super().build_connector_meta(scheduler_output)
        # vLLM's scheduled IDs are a set. Preserve the frozen prefetch order
        # independently of how the base connector inserted those IDs.
        if order:
            jobs = {}
            for key in order:
                request = metadata.requests.pop(key)
                parts = self._prefetch_parts.get(key)
                if parts is not None:
                    # The base connector has one metadata slot per request.
                    # Only bundle for transport, never merge native windows.
                    grants = tuple(parts.values())
                    keys = tuple(k for grant in grants for k in grant.ucm_keys)
                    group = PrefetchGroup(grants[0].job_id, keys, grants)
                    request = replace(request, prefetch_job=group)
                jobs[key] = request
            # Worker submission follows insertion order. Start async prefetch
            # before unrelated first-layer DMA setup, without moving Store
            # calls off the scheduler or worker thread that owns them.
            jobs.update(metadata.requests)
            metadata.requests = jobs
        return metadata

    def has_pending_push_work(self) -> bool:
        # An empty compute step can still carry newly prepared prefetch jobs.
        # Waiting for credit alone cannot make progress on empty model steps.
        return (
            bool(self._arrivals)
            or len(self._continuations) > len(self._capacity_waiters)
            or super().has_pending_push_work()
        )

    def _complete_ready_jobs(self) -> None:
        # V2 closes windows only after all expected ranks report. A callback
        # alone (including a duplicate receipt) does not imply available space.
        completed = [
            job
            for job in self._pending_jobs.values()
            if job.completed_ranks == self._expected_worker_ranks
        ]
        if not completed:
            return
        before = self._protected_count
        try:
            super()._complete_ready_jobs()
        finally:
            # A later Finish may throw. Only retire parents already removed by
            # V2 and keep the rest charged until their own Finish succeeds.
            closed = [
                job
                for job in completed
                if job.prepared_job.job_id not in self._pending_jobs
            ]
            for job in closed:
                job_id = job.prepared_job.job_id
                if job.operation is JobOperation.PREFETCH:
                    self._forget_prefetch(job.prepared_job.ucm_keys)
                    self._retire_part(job.request_id, job_id)
                elif job_id in self._load_credits:
                    self._drop_protection(self._load_credits.pop(job_id))
            try:
                for job in closed:
                    if job.operation is JobOperation.PREFETCH:
                        self._repin_prefetch(job)
            finally:
                # A completed prefetch normally becomes a resident reference.
                # There is no reusable credit during that ownership transfer.
                if self._protected_count < before:
                    self._capacity_generation += 1
                elif closed and (
                    not self._cache_windows
                    or any(job.operation is not JobOperation.PREFETCH for job in closed)
                ):
                    self._store_released()

    def _forget_prefetch(self, keys: tuple[bytes, ...]) -> None:
        if self._cache_windows:
            self._reserved_prefetch.difference_update(keys)
            self._drop_protection(keys)

    def _retire_part(self, key: str, job_id: int) -> None:
        parts = self._prefetch_parts.get(key)
        if parts is None:
            return
        del parts[job_id]
        if not parts:
            del self._prefetch_parts[key]
        # V2 may close several jobs in one callback. Derive the marker from
        # the survivors even for the last part, or demand can wait forever.
        state = self._request_states.get(key)
        if state is not None:
            state.prefetch_job_id = next(iter(parts), None)

    def _pin_published_grant(self, job: PendingJob) -> None:
        key = job.request_id
        state = self._request_states.get(key)
        if job.failed or (state is not None and state.prefetch_failed):
            self._stop_waiting(key)
            self._release_resident(key)
            return
        if not self._cache_windows or not self._prefetch_budget:
            return
        entered = self._continuations.get(key, self._resident_since.get(key))
        if (
            entered is not None
            and state is not None
            and not state.finished
            and state.num_preemptions == state.request.num_preemptions
            and not state.request.skip_reading_external_kv
        ):
            start = len(self._resident_windows.get(key, ()))
            self._pin_confirmed(key, entered, job.prepared_job.ucm_keys)
            if self._capacity_waiters:
                published = set(self._resident_windows.get(key, ())[start:])
                if published:
                    self._shared_retries.update(
                        other
                        for other, waiter in self._capacity_waiters.items()
                        if not published.isdisjoint(waiter.producer_keys)
                    )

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
        self._pin_published_grant(job)
        # V2 has closed the Store windows and retired all parts of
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
        self._release_resident(key)
        self._prefetch_ends.pop(key, None)
        self._stop_waiting(key)
        state = self._request_states.get(key)
        if (
            state is None
            or state.prefetch_job_id not in self._undispatched_prefetch_jobs
        ):
            super().request_finished(key)
            return
        # Before dispatch each V2 cancellation closes one Prepare. Sent
        # windows must instead stay on the all-rank completion path.
        before = self._protected_count
        while state.prefetch_job_id in self._undispatched_prefetch_jobs:
            job_id = state.prefetch_job_id
            job = self._undispatched_prefetch_jobs[job_id]
            super().request_finished(key)
            self._forget_prefetch(job.prepared_job.ucm_keys)
            self._retire_part(key, job_id)
        if not self._cache_windows or self._protected_count < before:
            self._capacity_generation += 1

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
        self._shared_retries.clear()
        self._store_retries.clear()
        self._capacity_waiters.clear()
        self._continuations.clear()
        self._arrivals.clear()
        logger.info(
            "Early capacity retries: deferred=%d attempted=%d granted=%d",
            self._deferrals,
            self._retry_attempts,
            self._retry_grants,
        )
        for key in tuple(self._resident_windows):
            self._release_resident(key)
        if self._observer is not None:
            logger.info(
                "Early HRRN lookup summary: ranked=%d partial=%d fallback=%d",
                self._ranked_offers,
                self._partial_offers,
                self._observation_misses,
            )
        super().shutdown()
