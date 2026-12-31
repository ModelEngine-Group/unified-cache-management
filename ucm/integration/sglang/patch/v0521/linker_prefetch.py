"""Backport the external linker prefetch lifecycle from SGLang #45600."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import wraps
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)

logger = logging.getLogger(__name__)


@dataclass
class _ExternalPrefetch:
    key: RadixKey
    anchor: object
    anchor_lock: object
    prefix: torch.Tensor
    component_transfers: list[tuple[TreeComponent, PoolTransfer]] = field(
        default_factory=list
    )
    timeout_s: float = 0.0
    wait_started: float | None = None
    future: Future[bool] | None = None
    discard: bool = False


def _min(cache, values):
    verdict = torch.tensor(values, dtype=torch.int, device="cpu")
    cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
    return verdict.tolist()


def _is_virtual_node(node) -> bool:
    if node is None:
        return False
    try:
        from sglang.srt.session import streaming_session
    except ImportError:
        return type(node).__name__ == "_VirtualNode"
    check = getattr(streaming_session, "is_virtual_node", None)
    if callable(check):
        return bool(check(node))
    virtual_type = getattr(streaming_session, "_VirtualNode", None)
    return virtual_type is not None and isinstance(node, virtual_type)


def _prefetch(wrapper, req):
    """Return the number of tokens accepted on every rank."""
    cache = wrapper.cache
    if cache.disable or req.positional_embed_overrides is not None:
        return 0
    request = req.cache_request_handle
    for previous in wrapper._ucm_prefetches:
        if previous.rid == request.rid and previous != request:
            _cancel_prefetch(wrapper, previous)
    if request in wrapper._ucm_prefetches:
        return 0

    page_size = cache.page_size
    req.init_next_round_input(cache, cow_mamba=False)
    token_ids = req.full_untruncated_fill_ids
    max_prefix_len = req._compute_max_prefix_len(len(token_ids))
    if wrapper._skip_swa:
        max_prefix_len = min(
            max_prefix_len, max(0, len(token_ids) - cache.swa_reprefill_tail_tokens())
        )
    key = RadixKey(
        token_ids,
        req.extra_key,
        is_bigram=cache.tree_core.is_eagle,
        cache_salt=req.cache_salt,
        limit=max_prefix_len,
    ).page_aligned(page_size)
    prefix = req.prefix_indices
    start = len(prefix)
    anchor = req.last_node
    if _is_virtual_node(anchor) or start >= len(key):
        return 0
    hashes = wrapper._tail_hashes(key, SimpleNamespace(last_device_node=anchor), start)
    if not hashes:
        return 0
    lookups = [
        component.build_external_linker_transfer(
            LinkerTransferPhase.LOOKUP, None, hashes
        )
        for component in wrapper._components
    ]
    if any(transfer is None for transfer in lookups):
        return 0
    try:
        hits = wrapper.cache_linker.lookup(req.rid, lookups, track_progress=False)
    except Exception:
        logger.exception("UCM linker prefetch lookup failed for %s", req.rid)
        hits = []

    pages = wrapper._sync_restorable_prefix(
        hits, num_pages=len(hashes), device_hit_pages=0
    )
    if not pages:
        return 0

    anchor_lock = cache.inc_lock_ref(anchor).to_dec_params()
    state = _ExternalPrefetch(
        key[: start + pages * page_size], anchor, anchor_lock, prefix
    )
    state.timeout_s = (
        cache.prefetch_timeout_base + len(hashes) * cache.prefetch_timeout_per_page
    )
    try:
        for component in wrapper._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, hashes[:pages]
            )
            if transfer is None:
                break
            state.component_transfers.append((component, transfer))
        else:
            state.future = wrapper.cache_linker.prefetch(
                [t for _, t in state.component_transfers]
            )
    except Exception:
        logger.exception("UCM linker prefetch submission failed for %s", req.rid)
    wrapper._ucm_prefetches[request] = state
    (accepted,) = _min(cache, [state.future is not None])
    if not accepted:
        _cancel_prefetch(wrapper, request)
        _check_prefetch_events(wrapper)
        return 0
    return pages * page_size


def _check_prefetch_progress(wrapper, request):
    """Keep requests out of admission while private slots are in flight."""
    state = wrapper._ucm_prefetches.get(request)
    if state is None:
        return True
    cache = wrapper.cache
    if state.discard:
        return True
    policy = cache.prefetch_stop_policy
    if policy == "wait_complete":
        return False
    if policy == "timeout":
        now = time.perf_counter()
        if state.wait_started is None:
            state.wait_started = now
        # Stop waiting on every rank as soon as any rank expires.
        (waiting,) = _min(cache, [now - state.wait_started <= state.timeout_s])
        if waiting:
            return False
    _check_prefetch_events(wrapper)
    _cancel_prefetch(wrapper, request)
    return True


def _check_prefetch_events(wrapper, *, synchronize=True):
    pending = list(wrapper._ucm_prefetches.items())
    if not pending:
        return
    verdicts = []
    for request, state in pending:
        future = state.future
        done = future is None or future.done()
        landed = False
        if done and future is not None and not future.cancelled():
            try:
                landed = future.result() is True
            except Exception:
                logger.exception("UCM linker prefetch failed for %s", request)
        verdicts.append([done, landed and not state.discard])
    if synchronize:
        verdicts = _min(wrapper.cache, verdicts)
    for (request, _), (done, publish) in zip(pending, verdicts, strict=True):
        if done:
            wrapper._finish_prefetch(request, publish=publish)


def _publish(wrapper, state):
    cache = wrapper.cache
    transfers = state.component_transfers
    full = transfers[0][1].device_indices
    end = len(state.key)
    start = len(state.prefix)
    # 0.5.21 PREPARE records window bounds on req.kv. Keep them private
    # until insert, as the waiting request can be cancelled or rematched.
    staging = SimpleNamespace(kv=None)
    swa = ComponentType.SWA in cache.components
    try:
        value = torch.cat([state.prefix, full])
        evicted = {}
        if swa:
            if wrapper._skip_swa:
                evicted[ComponentType.SWA] = end
            else:
                wrapper._update_load(
                    ExternalLinkerLoadPhase.PREPARE, staging, transfers, end
                )
                evicted = staging.kv.component_evicted_seqlens
    except Exception:
        wrapper._update_load(ExternalLinkerLoadPhase.ABORT, None, transfers, end)
        raise

    # Insertion takes ownership of the slots, including racing duplicates.
    inserted = cache.insert(
        InsertParams(
            key=state.key,
            value=value,
            prev_prefix_len=start,
            chunked=True,
            component_evicted_seqlens=evicted,
            track_adopted_ranges=swa,
        )
    )
    node = inserted.last_device_node
    if swa and not wrapper._skip_swa:
        canonical = cache.tree_core.collect_full_device_indices(node, state.anchor)
        wrapper._update_load(
            ExternalLinkerLoadPhase.COMMIT,
            staging,
            transfers,
            end,
            insert_result=inserted,
            canonical_full=canonical,
        )
    cache.tree_core.mark_external_cache_stored_path(node, state.anchor)
    return node


def _finish_prefetch(wrapper, request, *, publish):
    state = wrapper._ucm_prefetches.pop(request)
    cache = wrapper.cache
    try:
        if not publish:
            wrapper._update_load(
                ExternalLinkerLoadPhase.ABORT,
                None,
                state.component_transfers,
                len(state.key),
            )
        else:
            _publish(wrapper, state)
            start = len(state.prefix)
            cache.prefetch_loaded_tokens_by_reqid[request] = len(state.key) - start
            cache.prefetch_loaded_storage_start_by_reqid[request] = start
    finally:
        cache.dec_lock_ref(state.anchor, state.anchor_lock)


def _cancel_prefetch(wrapper, request):
    state = wrapper._ucm_prefetches.get(request)
    if state is None:
        return
    state.discard = True
    if state.future is not None:
        state.future.cancel()


def _prefetch_size(wrapper, pool):
    return sum(
        len(transfer.device_indices)
        for state in wrapper._ucm_prefetches.values()
        for _, transfer in state.component_transfers
        if transfer.name == pool and transfer.device_indices is not None
    )


def apply():
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    wrapper = UnifiedCacheLinkerWrapper
    if getattr(wrapper, "_ucm_prefetch_backport", False):
        return

    original_init = wrapper.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._ucm_prefetches = {}
        if getattr(self.cache, "_ucm_prefill_prefetch", False) is True:
            # A miss or failed read falls back to normal prompt computation.
            self.match = lambda key, req, result: result

    def after_io_stops(original, *, resetting):
        @wraps(original)
        def finish(self):
            for request in tuple(self._ucm_prefetches):
                _cancel_prefetch(self, request)
            original(self)
            # Closing a single worker must not enter attention collectives.
            self.check_prefetch_events(synchronize=resetting)
            if resetting and self._ucm_prefetches:
                raise RuntimeError("Cannot reset UCM with active prefetch I/O")

        return finish

    # v0.5.21 loses attempt_id when it forwards an abort to release_request(rid).
    # Cancel while the full handle is available and leave ordinary loads alone.
    original_abort = UnifiedRadixCache.release_aborted_request

    @wraps(original_abort)
    def release_aborted_request(cache, request):
        if isinstance(cache.linker, wrapper):
            cache.linker.cancel_prefetch(request)
        return original_abort(cache, request)

    original_claim = UnifiedRadixCache.claim_kv_row

    @wraps(original_claim)
    def claim_kv_row(cache, req):
        if isinstance(cache.linker, wrapper) and req.finished():
            cache.linker.cancel_prefetch(req.cache_request_handle)
        return original_claim(cache, req)

    original_events = UnifiedRadixCache.check_hicache_events

    @wraps(original_events)
    def check_hicache_events(cache):
        result = original_events(cache)
        if isinstance(cache.linker, wrapper):
            cache.linker.check_prefetch_events()
        return result

    original_progress = UnifiedRadixCache.check_prefetch_progress

    @wraps(original_progress)
    def check_prefetch_progress(cache, request):
        if (
            isinstance(cache.linker, wrapper)
            and request in cache.linker._ucm_prefetches
        ):
            return cache.linker.check_prefetch_progress(request)
        return original_progress(cache, request)

    def count_pending(original, pool=PoolName.KV):
        @wraps(original)
        def protected_size(cache):
            size = original(cache)
            if isinstance(cache.linker, wrapper):
                size += cache.linker.prefetch_size(pool)
            return size

        return protected_size

    wrapper.__init__ = init
    wrapper.prefetch = _prefetch
    wrapper.check_prefetch_progress = _check_prefetch_progress
    wrapper.check_prefetch_events = _check_prefetch_events
    wrapper._finish_prefetch = _finish_prefetch
    wrapper.prefetch_size = _prefetch_size
    wrapper.cancel_prefetch = _cancel_prefetch
    UnifiedRadixCache.release_aborted_request = release_aborted_request
    UnifiedRadixCache.claim_kv_row = claim_kv_row
    wrapper.reset = after_io_stops(wrapper.reset, resetting=True)
    wrapper.close = after_io_stops(wrapper.close, resetting=False)
    UnifiedRadixCache.check_hicache_events = check_hicache_events
    UnifiedRadixCache.check_prefetch_progress = check_prefetch_progress
    UnifiedRadixCache.protected_size = count_pending(UnifiedRadixCache.protected_size)
    UnifiedRadixCache.full_protected_size = count_pending(
        UnifiedRadixCache.full_protected_size
    )
    UnifiedRadixCache.swa_protected_size = count_pending(
        UnifiedRadixCache.swa_protected_size, PoolName.SWA
    )
    wrapper._ucm_prefetch_backport = True
