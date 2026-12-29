"""Optional synchronous READY scheduling for Connector V2.

EarlyScheduler owns the vLLM queue, placement costs and bypass accounting.
EarlyConnectorScheduler reports which KV prefixes have been protected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from .early_prefetch import EarlyConnectorScheduler

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Iterable

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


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
        self._ready_order = _ReadyOrder(
            connector.context.launch_config.get("early_ready_max_bypasses", 8)
        )
        connector.bind_scheduler(
            self._local_prefix,
            self._enqueue_ready,
            allocated=self._ready_order.allocated,
            cancelled=self._ready_order.cancelled,
        )

    def _enqueue_ready(self, request: Request, prefix_end: int) -> None:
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
        self._ready_order.publish(request, prefix_end)
        self._ready_order.insert_ready(request, queue, budget=budget)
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
        return running, waiting + self._early.num_preparing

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
        for request in self._early.repark_expired():
            self.waiting.remove_request(request)
            self._ready_order.expired(str(request.request_id))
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


@dataclass(frozen=True)
class _ReadyEntry:
    """Per-attempt scheduling state, independent of the KV reservation."""

    remaining_tokens: int
    # Tickets never retain a request or its KV. A new attempt must not
    # refund a committed bypass from a previous use of the same request ID.
    ticket: object = field(default_factory=object, repr=False, compare=False)
    bypasses: set[object] = field(default_factory=set, repr=False, compare=False)


class _ReadyOrder:
    """Placement policy owned by the vLLM scheduler."""

    def __init__(self, max_bypasses: int) -> None:
        if type(max_bypasses) is not int or max_bypasses < 1:
            raise ValueError("early_ready_max_bypasses must be a positive integer")
        self.max_bypasses = max_bypasses
        self._entries: dict[str, _ReadyEntry] = {}

    def publish(self, request: Request, prefix_end: int) -> None:
        # Freeze the cost once. A refreshed prefix gets a new ticket while
        # retaining crossings already charged to this scheduling attempt.
        key = str(request.request_id)
        previous = self._entries.get(key)
        entry = _ReadyEntry(max(1, request.num_tokens - prefix_end))
        if previous is not None:
            entry.bypasses.update(previous.bypasses)
        self._entries[key] = entry

    def allocated(self, key: str) -> None:
        # Allocation commits this request's overtakes, even if it later aborts.
        self._entries.pop(key)

    def expired(self, key: str) -> None:
        # Refund this insertion, including to other requests being refreshed.
        ticket = self._entries[key].ticket
        for entry in self._entries.values():
            entry.bypasses.discard(ticket)

    def cancelled(self, key: str) -> None:
        self.expired(key)
        del self._entries[key]

    def ready_position(
        self,
        request: Request,
        waiting: Iterable[Request],
        *,
        budget: BatchBudget | None = None,
    ) -> int:
        """Choose the latest optimal gap without reordering existing requests."""
        entries = [self._entries[str(queued.request_id)] for queued in waiting]
        incoming = self._entries[str(request.request_id)].remaining_tokens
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
        ticket = self._entries[str(request.request_id)].ticket
        waiting.insert(position, request)
        # Several completions can arrive before the next allocation. Reserve
        # immediately so they cannot all spend the last bypass of one request.
        for queued in islice(reversed(waiting), crossed):
            self._entries[str(queued.request_id)].bypasses.add(ticket)
