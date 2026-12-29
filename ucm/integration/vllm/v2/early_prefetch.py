"""Prepare and protect KV prefixes before vLLM admits waiting requests."""

from __future__ import annotations

import ctypes
import logging
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from heapq import nsmallest
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from ucm.logger import init_logger

from .connector_scheduler import (
    JobOperation,
    PendingJob,
    RequestState,
    UCMConnectorScheduler,
)
from .dispatch_planner import _build_shard_plans
from .kv_cache_spec import RestorePolicy
from .ready_prefix import ReadyPrefixes, completion_safe, prefix_length
from .store_client import PreparedJob, StoreIOError, log_store_failure

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata, UCMDispatchPlan
    from .runtime import UCMRuntimeContext, UCMStorageHandshake
    from .store_metrics import StoreMetrics


logger = init_logger(__name__)

_MAX_RETRIES_PER_STEP = 8
_KEY_BYTES = 16


class PrefixObserver:
    """Read the hits that Posix returned for Cache's missing subsequence."""

    def __init__(self, proxy_file: str) -> None:
        # Use the very same plugin object as the Store pipeline. The GIL may
        # be released in LookupOnPrefix; the native thread is preserved.
        library = Path(proxy_file).with_name("libucm_store_lookupobserver.so")
        self._plugin = ctypes.CDLL(str(library))
        self._begin = self._plugin.UCBeginPrefixObservation
        self._begin.argtypes = []
        self._begin.restype = ctypes.c_bool
        self._end = self._plugin.UCEndPrefixObservation
        self._end.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._end.restype = ctypes.c_int64

    def begin(self) -> bool:
        return self._begin()

    def end(self) -> bytes | None:
        data = ctypes.c_void_p()
        count = self._end(ctypes.byref(data))
        if count < 0:
            return None
        return ctypes.string_at(data, count * _KEY_BYTES)


def scoring_keys(
    matched: tuple[bytes, ...], lower: bytes | None
) -> tuple[bytes, ...] | None:
    """Restrict a lower verdict to the connector's final external prefix.

    Args:
        matched: Post-truncation keys, including any ready L1 slots.
        lower: Packed lower hit subsequence from this lookup.

    Returns:
        Keys contributing to work, or None for a missing or ambiguous verdict.
    """
    if not lower or len(lower) % _KEY_BYTES:
        return None
    if len(lower) == len(matched) * _KEY_BYTES and lower == b"".join(matched):
        return matched
    # A final partial shard group or the EAGLE suffix may have been dropped.
    # Only a prefix of the lower hits can therefore appear in matched.
    pos = 0
    work = []
    for key in matched:
        if lower.startswith(key, pos) and len(key) == _KEY_BYTES:
            work.append(key)
            pos += _KEY_BYTES
            if pos == len(lower):
                break
    return tuple(work) if work else None


@dataclass(frozen=True)
class _Offer:
    request_id: str
    entered: float
    tokens: int
    keys: tuple[bytes, ...]
    lower_keys: tuple[bytes, ...] | None = None

    def priority(self, now: float) -> tuple[float, float, str]:
        # Lookup excludes published L1 hits. An open window prevents duplicate
        # reads but its producer may still be filling the block. Without a
        # reliable observation, charge the entire matched prefix.
        work = len(self.keys if self.lower_keys is None else self.lower_keys)
        ratio = 1 + (now - self.entered) / max(1, work)
        return -ratio, self.entered, self.request_id


@dataclass(frozen=True)
class _CapacityWaiter:
    generation: int
    preemptions: int
    producer_keys: tuple[bytes, ...]
    store_pins: int | None


@dataclass(frozen=True)
class PrefetchGroup(PreparedJob):
    """One request's metadata slot carrying independently paired V2 jobs."""

    parts: tuple[PreparedJob, ...]


class EarlyConnectorScheduler(UCMConnectorScheduler):
    """Prepare waiting requests even when the engine's compute budget is full.

    Only the scheduler thread may negotiate windows. Worker IO, including
    prefetches spanning multiple model steps, stays on the V2 completion path.
    """

    def __init__(
        self,
        context: UCMRuntimeContext,
        *,
        recompute_tokens: int = 1,
        metrics: StoreMetrics | None = None,
    ) -> None:
        super().__init__(context, recompute_tokens=recompute_tokens, metrics=metrics)
        self._ready = ReadyPrefixes()
        # None means the request has not been probed yet. Native vLLM can
        # supply an SSD candidate before the single HRRN pass at dispatch.
        self._arrivals: dict[str, _Offer | None] = {}
        # Insertion order freezes each HRRN round. A blocked turn keeps its
        # place here while the separate retry queue rotates release probes.
        self._continuations: dict[str, float] = {}
        self._capacity_waiters: OrderedDict[str, _CapacityWaiter] = OrderedDict()
        self._capacity_generation = 0
        self._shared_retries: set[str] = set()
        self._store_retries: set[str] = set()
        self._deferrals = 0
        self._retry_attempts = 0
        self._retry_grants = 0
        self._resident_since: dict[str, float] = {}
        # Empty values mark a resident lookup that could not take a window.
        self._resident_windows: dict[str, tuple[bytes, ...]] = {}
        self._prefetch_ends: dict[str, int] = {}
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

    @property
    def _native_scheduler(self) -> bool:
        """Only EarlyScheduler subscribes to readiness and drives admission."""
        return self._ready.on_ready is None

    def bind_scheduler(
        self,
        local_prefix: Callable[[Request], int],
        on_ready: Callable[[Request, int], None],
        *,
        allocated: Callable[[str], None],
        cancelled: Callable[[str], None],
    ) -> None:
        """Let the vLLM scheduler drive preparation before each admission pass."""
        if not self._native_scheduler or self._request_states:
            raise RuntimeError("Bind EarlyScheduler once, before receiving requests")
        self._ready = ReadyPrefixes(local_prefix, on_ready, allocated, cancelled)

    @property
    def num_preparing(self) -> int:
        return len(self._ready.preparing)

    def park(self, request: Request) -> None:
        """Register a new or preempted attempt without touching the Store."""
        ready = self._ready
        key = str(request.request_id)
        if key in ready.preparing or key in ready.prefixes:
            raise RuntimeError("Duplicate waiting request")
        ready.preparing[key] = request
        ready.entered[key] = time.monotonic()
        if self._request_states[key].prefetch_job_id is not None:
            # A previous allocation could bypass an unfinished SSD job.
            # Its preemption cannot overwrite the outstanding job marker.
            ready.after_io.add(key)
        else:
            self._arrivals[key] = None

    def set_xfer_handshake_metadata(
        self, metadata: Mapping[int | tuple[int, ...], UCMStorageHandshake]
    ) -> None:
        if self._store_scheduler is not None:
            return
        config = self.context.launch_config
        cfg = config.get("store_config", config)
        pipeline = str(cfg.get("store_pipeline", ""))
        stores = [store.strip().lower() for store in pipeline.split("|")]
        observed = stores == ["cache", "lookupobserver", "posix"]
        if not observed and stores != ["cache", "posix"]:
            raise ValueError("Early prefetch requires the Cache and Posix pipeline")
        block_size = next(iter(metadata.values())).cache_block_size
        # V2 Pipeline::Create aligns slots even when the model's negotiated
        # transfer size is smaller. Raw payload bytes overstate L1 capacity.
        alignment = 4096
        slot_bytes = ((block_size + alignment - 1) // alignment) * alignment
        slots = (int(cfg.get("cache_buffer_capacity_gb", 128)) << 30) // slot_bytes
        ratio = float(cfg.get("cache_prefetch_window_ratio", 0.25))
        self._prefetch_budget = math.ceil(slots * ratio)
        if self._prefetch_budget <= 0:
            raise ValueError("Early prefetch requires a positive prefetch window")

        # PreparePrefetch already checks live headroom. Only early pins use
        # PrepareLoad, which can take references without that check.
        exclusive = int(cfg.get("cache_load_exclusive_buffer_number", 1024))
        self._early_pin_ceiling = slots - min(exclusive, slots // 2)
        super().set_xfer_handshake_metadata(metadata)
        if observed:
            self._observer = PrefixObserver(self._store_scheduler._proxy.__file__)

    @property
    def _protected_count(self) -> int:
        return len(self._protection_counts)

    def _prefetch_windows(self, keys: tuple[bytes, ...]) -> Iterator[tuple[bytes, ...]]:
        """Yield fresh candidates after charging each preceding Store grant."""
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

    def _window_keys(self, keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        """Select resident keys within the early pin and joint limits."""
        limit = self._prefetch_budget
        if self._early_pin_ceiling is not None:
            limit = min(limit, self._early_pin_ceiling)

        room = max(0, limit - self._protected_count)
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

    def _drop_protection(self, keys: tuple[bytes, ...]) -> None:
        for block in keys:
            count = self._protection_counts[block]
            if count == 1:
                del self._protection_counts[block]
            elif count > 1:
                self._protection_counts[block] = count - 1
            else:
                raise RuntimeError("Early protection released twice")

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
                "Will retry resident window for request %s",
                key,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return
        self._resident_windows[key] = current + fresh
        self._protection_counts.update(fresh)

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

    def _protect_resident_hits(self, offer: _Offer) -> None:
        if offer.lower_keys == offer.keys:
            return
        # A resident suffix must leave room for the earlier holes in the prefix.
        prefix = self._affordable_prefix(offer.keys)
        if not prefix:
            return
        if len(prefix) < len(offer.keys):
            offer = replace(offer, keys=prefix)
        if offer.lower_keys is None:
            # Cache without the observer exposes one tier bit per lookup.
            # Never infer residency from a missing or ambiguous observation.
            for block in offer.keys:
                self._pin_confirmed(offer.request_id, offer.entered, (block,))
            return
        lower = set(offer.lower_keys)
        resident = tuple(block for block in offer.keys if block not in lower)
        self._pin_confirmed(offer.request_id, offer.entered, resident)

    def _has_credit(self) -> bool:
        return self._protected_count < self._prefetch_budget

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

    def _release_resident(self, key: str) -> None:
        self._resident_since.pop(key, None)
        keys = self._resident_windows.pop(key, ())
        if keys:
            self._store_scheduler.finish_load(keys, False)
            before = self._protected_count
            self._drop_protection(keys)
            if self._protected_count < before:
                self._capacity_generation += 1

    def _handoff_load_credit(self, key: str, job: PreparedJob) -> None:
        """Carry only this request's early keys into a separate demand window."""
        held = self._resident_windows.get(key, ())
        if held:
            # A larger HBM hit can shorten the protected prefix.
            # Take the overlap before closing the old window to avoid a gap.
            overlap = set(held).intersection(job.ucm_keys)
            if overlap:
                self._load_credits[job.job_id] = tuple(overlap)
                self._protection_counts.update(overlap)
        self._release_resident(key)

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        keys = self._resident_windows.get(request_id)
        # A refreshed HBM hit may shorten but cannot extend a protected grant.
        if not set(plan.all_ucm_keys).issubset(keys or ()):
            raise RuntimeError("READY load exceeds its protected prefix")
        if keys and plan.all_ucm_keys == keys:
            # Transfer ownership to the normal job. Only its all-rank receipt
            # can now finish this window, even if the request gets cancelled.
            job = self._track_prepared_job(
                self._allocate_job_id(), JobOperation.LOAD, request_id, keys
            )
            del self._resident_windows[request_id]
            self._resident_since.pop(request_id, None)
            self._load_credits[job.job_id] = keys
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

    def on_new_request(self, request: Request) -> None:
        key = str(request.request_id)
        if key in self._request_states:
            raise RuntimeError("Cannot reuse a request ID with outstanding V2 windows")
        super().on_new_request(request)
        if self._native_scheduler:
            # Native vLLM owns its queue. Register IO here, even if the next
            # scheduling pass runs out of tokens before probing this request.
            self.park(request)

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

    def _preparation_prefix(self, state: RequestState) -> int:
        ready = self._ready
        # Once an unpinned HBM prediction has expired, protect the prefix
        # from the start. Another eviction cannot force a second round.
        key = str(state.request.request_id)
        if key in ready.bounds:
            return state.hbm_hit_tokens
        if key in ready.refreshing:
            return 0
        if ready.local_prefix is None:
            # Native vLLM supplies the actual match at the demand probe only.
            return state.hbm_hit_tokens
        return ready.local_prefix(state.request)

    def _match_preparation(self, state: RequestState) -> tuple[int, tuple[bytes, ...]]:
        ready = self._ready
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
        maximum = ready.bounds.get(key)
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
        ready.bounds[key] = frozenset(keys[: size * width])
        return tokens, lower[: size * width]

    def _offer(self, key: str, entered: float) -> _Offer | None:
        state = self._request_states[key]
        ready = self._ready
        if state.finished:
            self._release_resident(key)
            return None
        if state.request.skip_reading_external_kv:
            self._refresh_attempt(state)
            self._publish(key, 0, 0)
            return None
        if ready.local_prefix is not None and key not in ready.refreshing:
            ready.hbm_probes[key] = None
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
            if key not in ready.prefixes:
                if key in self._capacity_waiters:
                    ready.turn.setdefault(key, next(ready.sequence))
                else:
                    # No external hit: computation needs no storage dependency.
                    self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
            return None
        # A score is a snapshot. Keep the full prefix for revalidation at
        # admission because earlier grants may evict an unprotected key.
        work = scoring_keys(keys, lower) if observer is not None else None
        return _Offer(key, entered, tokens, keys, work)

    def _arrival_offer(self, key: str, local: int | None = None) -> _Offer | None:
        """Reuse a demand probe's SSD candidate until the prefix changes."""
        state = self._request_states[key]
        cached = self._arrivals[key]
        if cached is not None:
            if (
                (local is None or local == state.hbm_hit_tokens)
                and state.num_preemptions == state.request.num_preemptions
                and not state.request.skip_reading_external_kv
            ):
                return cached
            # No grant has been made for this arrival. A new lookup may
            # need a different range, including a previously local prefix.
            self._ready.bounds.pop(key, None)
        if local is not None:
            state.hbm_hit_tokens = local
        return self._offer(key, self._ready.entered[key])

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
                elif any(job.operation is not JobOperation.PREFETCH for job in closed):
                    self._store_released()

    def _repin_prefetch(self, job: PendingJob) -> None:
        ready = self._ready
        key = job.request_id
        state = self._request_states.get(key)
        if key in ready.after_io:
            if state is not None and state.prefetch_job_id is None:
                ready.after_io.remove(key)
                self._resume_expired(key)
            return
        if key in self._arrivals or (
            key in ready.refreshing
            and key in ready.completed
            and key not in ready.bounds
        ):
            # Other parts of a retired plan can close in this same callback.
            # No new protection until the fresh contiguous lookup.
            return
        self._pin_prefetched_job(job)
        # V2 has closed the Store windows and retired all parts of
        # this callback. Multiple ranks/parts must cause just one recheck.
        if (
            state is None
            or state.finished
            or key not in ready.preparing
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
            ready.completed.add(key)

    def _pin_prefetched_job(self, job: PendingJob) -> None:
        key = job.request_id
        state = self._request_states.get(key)
        if job.failed or (state is not None and state.prefetch_failed):
            self._stop_waiting(key)
            self._release_resident(key)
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

    def _forget_prefetch(self, keys: tuple[bytes, ...]) -> None:
        self._reserved_prefetch.difference_update(keys)
        self._drop_protection(keys)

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
            self._observed_pins() if refused else None,
        )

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

    def _take_retries(self) -> set[str]:
        if not self._retry_available():
            return set()
        # Capacity notifications must preserve frozen turns in READY mode.
        eligible = (
            key
            for key, waiter in self._capacity_waiters.items()
            if self._can_retry(key, waiter)
        )
        return set(
            nsmallest(_MAX_RETRIES_PER_STEP, eligible, key=self._ready.turn.__getitem__)
        )

    def _admit_offer(self, offer: _Offer, *, retry: bool = False) -> None:
        key = offer.request_id
        self._ready.turn.setdefault(key, next(self._ready.sequence))
        self._protect_resident_hits(offer)
        if retry:
            self._retry_attempts += 1
        # The lookup's lower-tier flag can refer only to a suffix trimmed by
        # the window limit. A fully pinned prefix needs no producer or retry.
        state = self._request_states[key]
        local = state.hbm_hit_tokens
        if (
            self._resident_windows.get(key)
            and state.prefetch_job_id is None
            and self._covered(state, local + offer.tokens)
        ):
            self._stop_waiting(key)
            self._publish(key, local, local + offer.tokens)
            return
        if self._prepare_prefetch(key, offer.keys, offer.tokens, offer.entered):
            if retry:
                self._retry_grants += 1
        elif key not in self._capacity_waiters:
            self._continuations.pop(key, None)
            if state.prefetch_job_id is None:
                # Prepare failed before any grant. Preserve V2's recompute path.
                self._release_resident(key)
                self._publish(key, local, local)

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

    def _resume_turns(self, retries: set[str]) -> tuple[tuple[str, float], ...]:
        ready = self._ready
        # Readiness changes are sparse. Revisit only the signalled turns in
        # frozen HRRN order, without walking every outstanding producer.
        changed = ready.completed | retries
        ready.completed.clear()
        return tuple(
            (key, self._continuations[key])
            for key in sorted(changed, key=ready.turn.__getitem__)
            if key in self._continuations
        )

    def prepare_waiting(self) -> None:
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
        arrivals = (self._arrival_offer(key) for key in self._arrivals)
        ordered = self._order_new_offers([offer for offer in arrivals if offer], now)
        self._arrivals.clear()
        for offer in ordered:
            self._admit_offer(offer)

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
                # back to recomputation and does not indicate capacity pressure.
                if not jobs:
                    return False
                break
            if not accepted:
                continue
            self._reserved_prefetch.update(accepted)
            self._protection_counts.update(accepted)
            job = self._track_prepared_job(
                self._allocate_job_id(), JobOperation.PREFETCH, request_id, accepted
            )
            jobs.append(job)

        if not jobs:
            self._defer(request_id, entered, prefetch_keys, refused=attempted)
            return False

        self._request_states[request_id].prefetch_job_id = jobs[0].job_id
        if len(jobs) > 1:
            self._prefetch_parts[request_id] = {job.job_id: job for job in jobs}
        self._continuations.setdefault(request_id, entered)
        for job in jobs:
            logger.info(
                "UCM request %s prefetch scheduled: job=%d, keys=%d, "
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

    def _probe_native_request(self, request: Request, local: int) -> None:
        """Use the native scheduler's HBM observation without changing its queue."""
        key = str(request.request_id)
        ready = self._ready
        state = self._request_states[key]
        if key not in ready.entered:
            # After allocation native vLLM can preempt and requeue the request
            # without another on_new_request. The previous IO may still be live.
            self.park(request)
        if key not in ready.preparing or key in ready.refreshing:
            return
        if key in ready.after_io:
            # A preempted request can still be waiting for the old receipt.
            # Keep the new match for the lookup that follows that receipt.
            state.hbm_hit_tokens = local
        elif key in self._arrivals:
            # Resolve misses and resident hits now. Only metadata construction
            # ranks SSD candidates and negotiates prefetch grants.
            offer = self._arrival_offer(key, local)
            if offer is None:
                del self._arrivals[key]
            else:
                self._arrivals[key] = offer
        elif local > state.hbm_hit_tokens and not request.skip_reading_external_kv:
            self._try_hbm_bypass(state, local)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        ready = self._ready
        key = str(request.request_id)
        if self._native_scheduler:
            self._probe_native_request(request, num_computed_tokens)
            if key not in ready.prefixes:
                return None, False
        prefix = ready.prefixes[key]
        if prefix.attempt != request.num_preemptions:
            raise RuntimeError("Stale READY prefix")
        state = self._request_states[key]
        state.hbm_hit_tokens = num_computed_tokens
        if request.skip_reading_external_kv or state.prefetch_failed:
            return 0, False
        if num_computed_tokens < prefix.local:
            # A shorter local match leaves a hole before the protected
            # suffix. Defer without doing Store IO inside the demand probe.
            ready.expired[key] = request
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
        # Only the first allocation consumes a published prefix. Speculative
        # probes and retries must not inflate the Store's reuse counts.
        if key in self._ready.prefixes and not request.skip_reading_external_kv:
            state = self._request_states[key]
            self._touch_hit_keys(
                state.chunk_hashes, state.hbm_hit_tokens + num_external_tokens
            )
        self._stop_waiting(key)
        if not num_external_tokens:
            self._release_resident(key)
        self._ready.release(key, allocated=True)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        # Native vLLM submits all SSD candidates here, including requests it
        # never probed. EarlyScheduler already ran this pass before admission.
        if self._native_scheduler:
            if self._ready.expired:
                self.repark_expired()
            self.advance(idle=not scheduler_output.num_scheduled_tokens)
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
        if not self._native_scheduler:
            # EarlyScheduler counts preparing requests separately. Reporting them
            # here prevents idle during a pause, when advance() cannot run.
            return super().has_pending_push_work()

        # An empty compute step can still carry newly prepared prefetch jobs.
        # Waiting for credit alone cannot make progress on empty model steps.
        return (
            bool(self._arrivals)
            or len(self._continuations) > len(self._capacity_waiters)
            or super().has_pending_push_work()
        )

    def request_finished(self, request_id: str) -> None:
        self._ready.release(str(request_id), allocated=False)
        self._release_resident(str(request_id))
        self._prefetch_ends.pop(str(request_id), None)
        self._stop_waiting(str(request_id))
        state = self._request_states.get(str(request_id))
        if (
            state is None
            or state.prefetch_job_id not in self._undispatched_prefetch_jobs
        ):
            super().request_finished(request_id)
            return
        # Before dispatch each V2 cancellation closes one Prepare. Sent
        # windows must instead stay on the all-rank completion path.
        before = self._protected_count
        while state.prefetch_job_id in self._undispatched_prefetch_jobs:
            job_id = state.prefetch_job_id
            job = self._undispatched_prefetch_jobs[job_id]
            super().request_finished(request_id)
            self._forget_prefetch(job.prepared_job.ucm_keys)
            self._retire_part(str(request_id), job_id)
        if self._protected_count < before:
            self._capacity_generation += 1

    def shutdown(self) -> None:
        self._ready = ReadyPrefixes()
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

    # Prefix preparation shared by native vLLM and EarlyScheduler.

    def _resume_expired(self, key: str) -> None:
        # A temporary HBM bypass must not turn an interrupted partial grant
        # into a fresh HRRN arrival. Preemption starts a distinct attempt.
        ready = self._ready
        if key in ready.turn:
            self._continuations[key] = ready.entered[key]
            ready.completed.add(key)
        else:
            self._arrivals[key] = None

    def _publish(
        self, key: str, local: int, end: int, *, hbm_only: bool = False
    ) -> None:
        state = self._request_states[key]
        independent = hbm_only and local == end and local > 0
        if state.finished or (state.prefetch_job_id is not None and not independent):
            raise RuntimeError("Cannot publish an unfinished or retired prefetch")
        self._ready.publish(key, local, end, hbm_only=hbm_only)

    def _covered(self, state: RequestState, end: int) -> bool:
        chunk = self.spec.chunk_size
        hashes = state.chunk_hashes[state.hbm_hit_tokens // chunk : end // chunk]
        required = self._lookup_keys(hashes, RestorePolicy.FA)
        held = self._resident_windows.get(str(state.request.request_id), ())
        return bool(required) and set(required).issubset(held)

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
        ready = self._ready
        capacity = self._completion_limit
        available = capacity - self._protected_count
        keys = self._affordable_prefix(keys)
        if not keys or all(
            len(bound) <= available - len(keys) for bound in ready.bounds.values()
        ):
            return keys

        held = {
            owner: set(self._resident_windows[owner])
            for owner in ready.bounds
            if self._resident_windows.get(owner)
        }
        for job in self._pending_jobs.values():
            if (
                job.operation == JobOperation.PREFETCH
                and job.request_id in ready.bounds
            ):
                held.setdefault(job.request_id, set()).update(job.prepared_job.ucm_keys)
        current = held.get(key, set())

        def safe(size: int) -> bool:
            held[key] = current.union(keys[:size])
            return completion_safe(capacity, ready.bounds, held)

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

    def _try_hbm_bypass(self, state: RequestState, local: int) -> None:
        # The probe can update the local match. Keep the original snapshot
        # until allocation so outstanding reads retain their own boundaries.
        before = state.hbm_hit_tokens
        try:
            if not self._covered_by_hbm(state.request, local):
                return
        finally:
            state.hbm_hit_tokens = before
        key = str(state.request.request_id)
        self._stop_waiting(key)
        self._resident_since.pop(key, None)
        self._publish(key, local, local, hbm_only=True)

    def _probe_hbm(self) -> None:
        # Rotate only a bounded sample of existing attempts. Probes do not
        # consume retry turns or change the pinned prefix of a live SSD job.
        ready = self._ready
        assert ready.local_prefix is not None
        count = min(len(ready.hbm_probes), _MAX_RETRIES_PER_STEP, ready.probes_left)
        ready.probes_left -= count
        for _ in range(count):
            key = next(iter(ready.hbm_probes))
            ready.hbm_probes.move_to_end(key)
            state = self._request_states[key]
            request = state.request
            if (
                state.finished
                or state.prefetch_failed
                or state.num_preemptions != request.num_preemptions
                or request.skip_reading_external_kv
            ):
                continue
            local = ready.local_prefix(request)
            if local > state.hbm_hit_tokens:
                self._try_hbm_bypass(state, local)

    def advance(self, *, idle: bool, model_advanced: bool = False) -> None:
        """Publish only complete protected ranges or explicit recompute plans.

        Args:
            idle: No other request can release capacity through computation.
            model_advanced: The previous model step could have extended HBM hits.
        """
        ready = self._ready
        if not ready.preparing:
            return
        if not self._prefetch_budget:
            raise ValueError(
                "Early prefetch requires Cache and Posix with a prefetch window"
            )
        if model_advanced:
            ready.probes_left = len(ready.hbm_probes)
        if ready.hbm_probes and ready.probes_left:
            self._probe_hbm()
        if self._arrivals or ready.completed or self._retry_available():
            self.prepare_waiting()

        if (
            idle
            and not ready.prefixes
            and self._capacity_waiters
            and not self._pending_jobs
            and not self._arrivals
            and not self._retry_available()
        ):
            # An oversized prefix or mutually pinned partial grants can fill
            # the window with no producer left. Never demand-read missing SSD
            # slots on the compute path. Consume the longest pinned prefix.
            key = min(self._capacity_waiters, key=ready.turn.__getitem__)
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

    def repark_expired(self) -> tuple[Request, ...]:
        """Refresh stale prefixes and let EarlyScheduler remove them from its queue."""
        ready = self._ready
        expired = tuple(ready.expired.values())
        for key, request in ready.expired.items():
            del ready.prefixes[key]
            ready.refreshing.add(key)
            # There was no allocation or LOAD. Holding the unusable suffix
            # could exhaust the window before the gap can be filled.
            self._release_resident(key)
            ready.preparing[key] = request
            if self._request_states[key].prefetch_job_id is not None:
                ready.after_io.add(key)
            else:
                self._resume_expired(key)
        ready.expired.clear()
        return expired
