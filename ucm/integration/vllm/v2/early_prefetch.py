"""Request-level early scheduling over the V2 store's prepare/finish windows."""

from __future__ import annotations

import ctypes
import logging
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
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
from .store_client import PreparedJob, StoreIOError, log_store_failure

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata, UCMDispatchPlan
    from .runtime import UCMRuntimeContext, UCMStorageHandshake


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

    def __init__(self, context: UCMRuntimeContext, *, recompute_tokens: int = 1):
        super().__init__(context, recompute_tokens=recompute_tokens)
        self._arrivals: dict[str, float] = {}
        # Insertion order freezes each HRRN round. A blocked turn keeps its
        # place here while the separate retry queue rotates release probes.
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
        # Empty values mark a resident lookup that could not take a window.
        # It still needs V2's lower-tier check at demand time.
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

    @property
    def _protected_count(self) -> int:
        return len(self._protection_counts)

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

    def _pin_ready(self, key: str, keys: tuple[bytes, ...]) -> None:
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
                "Resident window unavailable for request %s; rechecking at demand",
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
        if not self._cache_windows or not self._prefetch_budget:
            return
        if offer.lower_keys is None:
            # Cache without the observer exposes one tier bit per lookup.
            # Never infer residency from a missing or ambiguous observation.
            for block in offer.keys:
                self._pin_confirmed(offer.request_id, offer.entered, (block,))
            return
        if offer.keys == offer.lower_keys:
            return
        lower = set(offer.lower_keys)
        resident = tuple(block for block in offer.keys if block not in lower)
        self._pin_confirmed(offer.request_id, offer.entered, resident)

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
            # HBM can remove part of the prefix, and demand can add a suffix.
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
        if self.context.use_prefetch and not request.skip_reading_external_kv:
            self._arrivals[key] = time.monotonic()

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
        return state.request.num_computed_tokens

    def _match_preparation(self, state: RequestState) -> tuple[int, tuple[bytes, ...]]:
        return self._match(state, self._preparation_prefix(state))

    def _offer(self, key: str, entered: float, *, rank: bool = False) -> _Offer | None:
        state = self._request_states[key]
        if state.finished or state.request.skip_reading_external_kv:
            self._release_resident(key)
            return None
        if state.num_preemptions != state.request.num_preemptions:
            self._release_resident(key)
        self._refresh_attempt(state)
        observer = self._observer if rank or self._prefetch_budget else None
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
                if self._prefetch_budget:
                    self._hold_resident(key, tokens)
            else:
                self._release_resident(key)
            return None
        # A score is a snapshot. Keep the full prefix for revalidation at
        # admission because earlier grants may evict an unprotected key.
        work = scoring_keys(keys, lower) if observer is not None else None
        return _Offer(key, entered, tokens, keys, work)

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
                elif closed and (
                    not self._cache_windows
                    or any(job.operation is not JobOperation.PREFETCH for job in closed)
                ):
                    self._store_released()

    def _repin_prefetch(self, job: PendingJob) -> None:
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
        if self._cache_windows:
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
            self._observed_pins() if refused and self._cache_windows else None,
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
        # A key-specific publication may bypass a sleeping queue head.
        eligible = (
            key
            for key, waiter in self._capacity_waiters.items()
            if key in self._shared_retries
            or (
                self._has_credit()
                and (
                    key in self._store_retries
                    or waiter.generation != self._capacity_generation
                )
            )
        )
        return set(islice(eligible, _MAX_RETRIES_PER_STEP))

    def _admit_offer(self, offer: _Offer, *, retry: bool = False) -> None:
        key = offer.request_id
        self._protect_resident_hits(offer)
        if retry:
            self._retry_attempts += 1
        if self._prepare_prefetch(key, offer.keys, offer.tokens, offer.entered):
            if retry:
                self._retry_grants += 1
        elif key not in self._capacity_waiters:
            self._continuations.pop(key, None)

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

    def _has_resumable_turn(self) -> bool:
        return self._retry_available() or any(
            key not in self._capacity_waiters
            and self._request_states[key].prefetch_job_id is None
            for key in self._continuations
        )

    def _resume_turns(self, retries: set[str]) -> tuple[tuple[str, float], ...]:
        return tuple(self._continuations.items())

    def prepare_waiting(self, *, retry_capacity: bool = False) -> None:
        """Resume eligible turns before admitting a fresh HRRN round."""
        if not retry_capacity and self._retry_available():
            # Probe-time admission must not spend a released slot ahead of a
            # frozen turn. Retry after the engine has had its demand pass.
            return
        retries = self._take_retries() if retry_capacity else set()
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
        rank = len(self._arrivals) > 1
        arrivals = (self._offer(k, t, rank=rank) for k, t in self._arrivals.items())
        ordered = self._order_new_offers([offer for offer in arrivals if offer], now)
        self._arrivals.clear()
        for offer in ordered:
            self._admit_offer(offer)

    def _candidate_windows(
        self, request_id: str, keys: tuple[bytes, ...]
    ) -> Iterator[tuple[bytes, ...]]:
        return self._prefetch_windows(keys)

    def _prepare_prefetch(
        self,
        request_id: str,
        prefetch_keys: tuple[bytes, ...],
        external_hit_tokens: int,
        entered: float | None = None,
    ) -> bool:
        if not self.context.use_prefetch:
            return False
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
                # back to demand and must not be treated as capacity pressure.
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
            if self._retry_enabled and entered is not None:
                self._defer(request_id, entered, prefetch_keys, refused=attempted)
            return False

        self._request_states[request_id].prefetch_job_id = jobs[0].job_id
        if len(jobs) > 1:
            self._prefetch_parts[request_id] = {job.job_id: job for job in jobs}
        if entered is not None:
            # A stale L1 hit can also start a partial grant at demand time.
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

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        key = str(request.request_id)
        state = self._request_states[key]
        if self._covered_by_hbm(request, num_computed_tokens) and (
            state.prefetch_job_id is None
            or state.num_preemptions == request.num_preemptions
        ):
            # The demand is independent of this prefetch. Keep its native
            # parent alive until all ranks acknowledge it, even after finish.
            self._stop_waiting(key)
            self._release_resident(key)
            self._refresh_attempt(state)
            state.hbm_hit_tokens = num_computed_tokens
            return 0, False
        # A demand probe must not turn an eligible continuation into a fresh
        # wait for speculative IO. Resume it after scheduling if HBM was denied.
        if self._arrivals and not self._has_resumable_turn():
            self.prepare_waiting()
        if state.prefetch_job_id is not None:
            return None, False
        if (
            state.num_preemptions is not None
            and state.num_preemptions != request.num_preemptions
        ):
            self._stop_waiting(key)
            self._release_resident(key)
        self._refresh_attempt(state)
        # Only the demand probe knows the engine's actual HBM prefix. A
        # speculative L1 hit may have been evicted while waiting for a slot.
        hits, lower = self._match(state, num_computed_tokens)
        if key in self._resident_windows:
            if lower and key not in self._continuations:
                entered = self._resident_since[key]
                if self._has_resumable_turn():
                    # A newly discovered suffix must not jump the queue. A
                    # successful demand allocation will withdraw this turn.
                    self._continuations[key] = entered
                    return hits, False
                if self._prepare_prefetch(key, lower, hits, entered):
                    return None, False
                if key not in self._capacity_waiters:
                    self._release_resident(key)
            elif not hits:
                self._release_resident(key)
        return hits, False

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

    def _prepare_for_dispatch(self) -> None:
        # Retry after normal scheduling so quota recovery cannot turn this
        # step's demand hit into a wait for speculative IO.
        self.prepare_waiting(retry_capacity=bool(self._capacity_waiters))

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        self._prepare_for_dispatch()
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

    def request_finished(self, request_id: str) -> None:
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
        if not self._cache_windows or self._protected_count < before:
            self._capacity_generation += 1

    def shutdown(self) -> None:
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
