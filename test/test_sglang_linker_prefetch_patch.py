import ast
import inspect
import sys
import textwrap
import unittest
from collections import namedtuple
from concurrent.futures import Future
from functools import partial, update_wrapper
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from common.sglang_utils import load_source

LINKER_MODULE = "sglang.srt.mem_cache.unified_cache.unified_cache_linker"
RADIX_MODULE = "sglang.srt.mem_cache.unified_radix_cache"


def load_patch(name, **dependencies):
    module = load_source(
        f"ucm/integration/sglang/patch/v0521/{name}.py", **dependencies
    )
    module.__package__ = "ucm.integration.sglang.patch.v0521"
    return module


def reject_on_peer(values, op):
    if values.shape == (1,):
        values[0] = 0


class RadixKey(tuple):
    def __new__(cls, tokens, extra_key, *, is_bigram, cache_salt, limit):
        return super().__new__(cls, tokens[:limit])

    def page_aligned(self, page_size):
        return self[: len(self) // page_size * page_size]


def prompt_fields():
    return dict(
        rid="req",
        origin_input_ids=list(range(12)),
        extra_key=None,
        cache_salt=None,
        positional_embed_overrides=None,
        _compute_max_prefix_len=lambda n: n - 1,
    )


def setup_full_cache(cache, wrapper, future):
    def insert(params):
        assert params.chunked
        return NS(last_device_node=2)

    wrapper.cache = cache
    wrapper._tail_hashes.return_value = [4]
    wrapper.cache_linker.lookup.return_value = [1]
    wrapper.cache_linker.prefetch.return_value = future
    wrapper._finish_prefetch.side_effect = partial(
        linker_patch._finish_prefetch, wrapper
    )
    cache.disable = False
    cache.page_size = 4
    cache.tree_core.is_eagle = False

    def update(phase, staging, transfers, end, **kwargs):
        if phase == "abort":
            for component, transfer in reversed(transfers):
                component.free(transfer.device_indices)
        elif phase == "prepare":
            staging.kv = NS(component_evicted_seqlens={"swa": end - 4})

    wrapper._update_load.side_effect = update
    wrapper._skip_swa = False
    cache.prefetch_stop_policy = "wait_complete"
    cache.prefetch_timeout_base = 1.0
    cache.prefetch_timeout_per_page = 0.25

    cache.insert.side_effect = insert
    full = Mock(free=cache.token_to_kv_pool_allocator.free)
    wrapper._components = [full]
    cache.components = {"full": full}
    # Insertion can deduplicate pages and change ownership of the slots.
    cache.tree_core.collect_full_device_indices.return_value = np.arange(104, 108)
    load = Mock(return_value=NS(name="kv", device_indices=np.arange(4, 8)))
    full.build_external_linker_transfer.side_effect = lambda phase, node, keys: (
        NS(name="kv", keys=keys) if phase == "lookup" else load(phase, node, keys)
    )
    return load


pool = NS(KV="kv", SWA="swa")
linker_patch = load_patch(
    "linker_prefetch_patch",
    torch=NS(
        tensor=lambda values, **_: np.array(values, dtype=int),
        int=int,
        cat=np.concatenate,
        distributed=NS(ReduceOp=NS(MIN="min")),
    ),
    RadixKey=RadixKey,
    ComponentType=NS(FULL="full", SWA="swa"),
    LinkerTransferPhase=NS(LOAD="load", LOOKUP="lookup"),
    ExternalLinkerLoadPhase=NS(PREPARE="prepare", COMMIT="commit", ABORT="abort"),
    InsertParams=NS,
    SimpleNamespace=NS,
    PoolName=pool,
    PoolTransfer=lambda name, **kwargs: NS(name=name, **kwargs),
)


prefill_patch = load_patch(
    "prefill_linker_prefetch_patch",
    ast=ast,
    inspect=inspect,
    textwrap=textwrap,
    update_wrapper=update_wrapper,
)


class PrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        class Scheduler:
            enable_hicache_storage = enable_lmcache = False
            _engine_paused = False
            _record_scheduler_state_for_paused_engine = Mock()

            def flush_cache(self, empty_cache=True):
                return self.is_fully_idle(ignore_waiting=self._engine_paused)

            _prefetch_kvcache = Mock(_ucm_prefill_prefetch=False)

            def _get_new_batch_prefill_raw(self):
                admitted = []
                for req in self.waiting_queue:
                    if self.enable_hicache_storage or self.enable_lmcache:
                        done = self.tree_cache.check_prefetch_progress(req)
                        if not done:
                            continue
                    admitted.append(req)
                return admitted

            def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
                return True

        prefill_patch._install_hooks(Scheduler)
        prefill_patch._install_hooks(Scheduler)
        self.scheduler = Scheduler()
        self.scheduler.disagg_prefill_bootstrap_queue = NS(max_total_num_tokens=4)
        self.cache = self.scheduler.tree_cache = Mock(_ucm_prefill_prefetch=True)
        self.scheduler.waiting_queue = ["pending", "ready"]
        self.cache.check_prefetch_progress.side_effect = lambda r: r == "ready"

    def test_pp_guard_and_timeout_defaults(self):
        class DirectLinker:
            load_mode = "prefetch"
            prefetch_policy = "timeout"

        registry = load_patch("registry_patch")
        registry.__package__ = "_test_prefill"
        common = Mock()
        defaults = ({}, 256, 1, 0.25, False)
        controller = NS(parse_storage_backend_extra_config=Mock(return_value=defaults))
        modules = {
            "_test_prefill": NS(
                prefill_linker_prefetch_patch=prefill_patch,
                linker_prefetch_patch=common,
            ),
            "sglang.srt.managers.scheduler": NS(Scheduler=type(self.scheduler)),
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller": NS(
                HybridCacheController=controller
            ),
            "ucm.integration.sglang.ucm_direct_linker": NS(
                UcmDirectLinker=DirectLinker
            ),
        }
        cache = NS(pp_size=2, page_size=128)
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "PP=1"):
                registry._install_prefetch(cache, DirectLinker(), "prefill")
            common.apply.assert_not_called()
            cache.pp_size = 1
            registry._install_prefetch(cache, DirectLinker(), "prefill")
        common.apply.assert_called_once_with()
        self.assertTrue(cache._ucm_prefill_prefetch)
        self.assertEqual(cache.prefetch_stop_policy, "timeout")
        self.assertEqual(cache.prefetch_timeout_per_page, 0.25 / 8)

    def test_pending_skipped_without_mutating_queue(self):
        self.assertEqual(self.scheduler._get_new_batch_prefill_raw(), ["ready"])
        self.assertEqual(self.scheduler.waiting_queue, ["pending", "ready"])
        self.cache._ucm_prefill_prefetch = False
        self.assertEqual(
            self.scheduler._get_new_batch_prefill_raw(), ["pending", "ready"]
        )
        self.scheduler.enable_hicache_storage = True
        self.assertEqual(self.scheduler._get_new_batch_prefill_raw(), ["ready"])

    def test_bootstrap_rejection_and_instance_isolation(self):
        req = NS(origin_input_ids=list(range(5)))
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_not_called()
        req.origin_input_ids.pop()
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_called_once_with(req)
        self.scheduler.disagg_prefill_bootstrap_queue = None
        self.scheduler._prefetch_kvcache(req)
        self.assertEqual(self.cache.linker.prefetch.call_count, 2)
        self.cache.linker._ucm_prefetches = {"pending": object()}
        self.assertFalse(self.scheduler.is_fully_idle())
        self.assertTrue(self.scheduler.is_fully_idle(for_health_check=True))
        self.cache._ucm_prefill_prefetch = False
        self.assertTrue(self.scheduler.is_fully_idle())
        self.scheduler._prefetch_kvcache(req)
        self.scheduler._prefetch_kvcache.__wrapped__.assert_called_once_with(
            self.scheduler, req, None
        )

    def test_paused_requeue_skips_prefetch_until_resume(self):
        req = NS(origin_input_ids=[1])
        self.scheduler._engine_paused = True
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_not_called()
        self.scheduler._engine_paused = False
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_called_once_with(req)

    def test_paused_flush_waits_for_peer_before_releasing_slots(self):
        scheduler = self.scheduler
        scheduler._engine_paused = True
        wrapper = self.cache.linker
        future = Future()
        setup_full_cache(self.cache, wrapper, future)
        slots = np.arange(4)
        state = NS(
            future=future,
            discard=False,
            key=slots,
            anchor=1,
            anchor_lock=2,
            component_transfers=[(wrapper._components[0], NS(device_indices=slots))],
        )
        wrapper._ucm_prefetches = {"pending": state}
        wrapper.cancel_prefetch.side_effect = partial(
            linker_patch._cancel_prefetch, wrapper
        )
        wrapper.check_prefetch_events.side_effect = partial(
            linker_patch._check_prefetch_events, wrapper
        )
        future.set_result(True)
        reduce = self.cache._all_reduce_attn_groups
        reduce.side_effect = lambda values, op: values.fill(0)
        self.assertFalse(scheduler.flush_cache())
        self.assertTrue(state.discard)
        self.cache.dec_lock_ref.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()

        reduce.side_effect = None
        scheduler._record_scheduler_state_for_paused_engine()
        self.assertFalse(wrapper._ucm_prefetches)
        self.assertTrue(scheduler.flush_cache())
        self.cache.insert.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once_with(1, 2)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)

    def test_changed_scheduler_fails_at_install(self):
        with self.assertRaisesRegex(RuntimeError, "admission loop"):
            prefill_patch._patch_admission(
                type(self.scheduler).is_fully_idle.__wrapped__
            )


class WrapperPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.match = NS(prefix_indices=np.arange(4), last_device_node=1)
        self.request = NS(
            **prompt_fields(),
            cache_request_handle="attempt",
            prefix_indices=self.match.prefix_indices,
            last_node=self.match.last_device_node,
        )
        self.cache = Mock()
        self.cache.evictable_size.return_value = 0
        self.allocator = self.cache.token_to_kv_pool_allocator
        self.allocator.available_size.return_value = 4
        self.future = Future()
        self.wrapper = Mock(_ucm_prefetches={})
        self.linker = self.wrapper.cache_linker
        self.build_transfer = setup_full_cache(self.cache, self.wrapper, self.future)
        self.wrapper._sync_restorable_prefix.side_effect = (
            lambda hits, num_pages, device_hit_pages: max(
                (hit for hit in hits if hit <= num_pages), default=0
            )
        )

    def start(self):
        return linker_patch._prefetch(self.wrapper, self.request)

    def progress(self):
        return linker_patch._check_prefetch_progress(self.wrapper, "attempt")

    def poll(self, result=None):
        if result is not None:
            self.future.set_result(result)
        linker_patch._check_prefetch_events(self.wrapper)

    def test_virtual_node_anchor_skips_prefetch(self):
        class _VirtualNode:
            pass

        session = "sglang.srt.session.streaming_session"
        with patch.dict(sys.modules, {session: NS(_VirtualNode=_VirtualNode)}):
            self.cache._ucm_prefill_prefetch = True
            self.request.full_untruncated_fill_ids = self.request.origin_input_ids
            self.request.last_node = None

            def assign_virtual(cache, *, cow_mamba=False):
                self.request.last_node = _VirtualNode()

            self.request.init_next_round_input = Mock(side_effect=assign_virtual)
            self.assertEqual(self.start(), 0)
            self.request.init_next_round_input.assert_called_once_with(
                self.cache, cow_mamba=False
            )
            self.wrapper._tail_hashes.assert_not_called()
            self.linker.lookup.assert_not_called()
            self.cache.inc_lock_ref.assert_not_called()

    def start_prefill(self):
        self.cache._ucm_prefill_prefetch = True
        self.cache.prefetch_loaded_tokens_by_reqid = {}
        self.cache.prefetch_loaded_storage_start_by_reqid = {}
        self.request.init_next_round_input = Mock()
        self.request.full_untruncated_fill_ids = self.request.origin_input_ids
        return self.start()

    def enable_swa(self, *, skip=False):
        cache = self.cache
        swa = cache.components["swa"] = Mock()
        self.wrapper._skip_swa = skip
        if not skip:
            self.wrapper._components.append(swa)
        swa.build_external_linker_transfer.return_value = NS(
            name="swa", keys=[4], device_indices=np.arange(40, 44)
        )
        return swa

    def test_prefill_swa_publishes_with_native_component_hooks(self):
        swa = self.enable_swa()
        self.assertEqual(self.start_prefill(), 4)
        for name in (pool.KV, pool.SWA):
            self.assertEqual(linker_patch._prefetch_size(self.wrapper, name), 4)
        self.assertEqual(
            [c.args[0] for c in swa.build_external_linker_transfer.call_args_list],
            ["lookup", "load"],
        )
        lookup = self.linker.lookup.call_args.args[1]
        read = self.linker.prefetch.call_args.args[0]
        for transfers in (lookup, read):
            self.assertEqual([t.name for t in transfers], ["kv", "swa"])
        self.poll(True)
        params = self.cache.insert.call_args.args[0]
        self.assertEqual(params.component_evicted_seqlens, {"swa": 4})
        self.assertTrue(params.track_adopted_ranges)
        prepare, commit = self.wrapper._update_load.call_args_list
        self.assertEqual((prepare.args[0], commit.args[0]), ("prepare", "commit"))
        np.testing.assert_array_equal(
            commit.kwargs["canonical_full"], np.arange(104, 108)
        )
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.SWA), 0)

    def test_partial_component_allocation_rolls_back_full(self):
        swa = self.enable_swa()
        swa.build_external_linker_transfer.side_effect = [NS(name="swa"), None]
        self.assertEqual(self.start_prefill(), 0)
        self.linker.prefetch.assert_not_called()
        self.allocator.free.assert_called_once()
        swa.free.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_ring_reprefills_window_without_allocating_swa(self):
        swa = self.enable_swa(skip=True)
        self.cache.swa_reprefill_tail_tokens.return_value = 4
        self.assertEqual(self.start_prefill(), 4)
        self.poll(True)
        swa.build_external_linker_transfer.assert_not_called()
        self.assertEqual(
            self.cache.insert.call_args.args[0].component_evicted_seqlens, {"swa": 8}
        )

    def test_timeout_releases_admission_but_not_inflight_slots(self):
        swa = self.enable_swa()
        self.cache.prefetch_stop_policy = "timeout"
        self.future.set_running_or_notify_cancel()
        self.assertEqual(self.start_prefill(), 4)
        with patch.object(linker_patch.time, "perf_counter", side_effect=[10, 11, 12]):
            for expected in (False, False, True):
                self.assertEqual(self.progress(), expected)
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.SWA), 4)
        swa.free.assert_not_called()
        self.poll(True)
        self.cache.insert.assert_not_called()
        swa.free.assert_called_once()
        self.allocator.free.assert_called_once()

    def test_peer_timeout_stops_local_wait(self):
        self.cache.prefetch_stop_policy = "timeout"
        self.start_prefill()

        self.cache._all_reduce_attn_groups.side_effect = reject_on_peer
        self.assertTrue(self.progress())
        self.assertTrue(self.future.cancelled())
        self.poll()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_best_effort_consumes_ready_read(self):
        self.cache.prefetch_stop_policy = "best_effort"
        self.start_prefill()
        self.future.set_result(True)
        self.assertTrue(self.progress())
        self.cache.insert.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_best_effort_discards_pending_read(self):
        self.cache.prefetch_stop_policy = "best_effort"
        self.start_prefill()
        self.assertTrue(self.progress())
        self.assertTrue(self.future.cancelled())
        self.poll()
        self.cache.insert.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_disabled_cache_skips_prefetch(self):
        self.cache.disable = True
        self.assertEqual(self.start_prefill(), 0)
        self.request.init_next_round_input.assert_not_called()

    def test_prefill_publishes_without_decode_lock(self):
        self.assertEqual(self.start_prefill(), 4)
        self.assertFalse(self.progress())
        self.poll(True)
        self.assertTrue(self.progress())
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.cache.insert.assert_called_once()
        self.cache.inc_lock_ref.assert_called_once_with(1)
        self.cache.dec_lock_ref.assert_called_once()
        self.cache.tree_core.collect_full_device_indices.assert_not_called()
        self.assertEqual(self.cache.prefetch_loaded_tokens_by_reqid, {"attempt": 4})
        self.assertEqual(
            self.cache.prefetch_loaded_storage_start_by_reqid, {"attempt": 4}
        )

    def test_prefill_failure_releases_slots_for_recomputation(self):
        self.assertEqual(self.start_prefill(), 4)
        self.poll(False)
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.allocator.free.assert_called_once()
        self.cache.insert.assert_not_called()
        self.assertEqual(self.cache.prefetch_loaded_tokens_by_reqid, {})

    def check_cancel_running(self, start):
        self.future.set_running_or_notify_cancel()
        self.assertEqual(start(), 4)
        linker_patch._cancel_prefetch(self.wrapper, "attempt")
        self.poll()
        self.allocator.free.assert_not_called()
        self.poll(True)
        self.allocator.free.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_prefill_abort_waits_for_io(self):
        self.check_cancel_running(self.start_prefill)
        self.cache.insert.assert_not_called()

    def test_warm_cache_delegates_eviction_and_allocation_to_full(self):
        self.allocator.available_size.return_value = 0
        self.cache.evictable_size.return_value = 4
        self.assertEqual(self.start_prefill(), 4)
        self.build_transfer.assert_called_once_with("load", None, [4])
        self.linker.prefetch.assert_called_once_with([self.build_transfer.return_value])
        self.allocator.alloc.assert_not_called()
        self.cache.evict_for_alloc.assert_not_called()

    def test_sparse_hits_use_full_lookup_mask_without_capacity_collectives(self):
        self.request.origin_input_ids = list(range(20))
        self.wrapper._tail_hashes.return_value = [4, 8, 12]
        self.linker.lookup.return_value = [1, 3]
        self.assertEqual(self.start_prefill(), 12)
        self.wrapper._sync_restorable_prefix.assert_called_once_with(
            [1, 3], num_pages=3, device_hit_pages=0
        )
        self.build_transfer.assert_called_once_with("load", None, [4, 8, 12])
        self.cache._all_reduce_attn_groups.assert_called_once()

    def test_load_declined_releases_anchor_without_submitting(self):
        self.build_transfer.return_value = None
        self.assertEqual(self.start_prefill(), 0)
        self.linker.prefetch.assert_not_called()
        self.allocator.free.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_submission_declined_releases_component_slots(self):
        self.linker.prefetch.return_value = None
        self.assertEqual(self.start_prefill(), 0)
        self.allocator.free.assert_called_once_with(
            self.build_transfer.return_value.device_indices
        )
        self.assertFalse(self.wrapper._ucm_prefetches)
        self.cache.inc_lock_ref.assert_called_once_with(self.match.last_device_node)
        self.cache.dec_lock_ref.assert_called_once_with(
            self.match.last_device_node,
            self.cache.inc_lock_ref.return_value.to_dec_params.return_value,
        )
        self.linker.prefetch.return_value = self.future
        self.assertEqual(self.start_prefill(), 4)

    def test_peer_submission_rejection_keeps_slots_until_io_stops(self):
        self.future.set_running_or_notify_cancel()

        def reject_after_submit(values, op):
            if self.linker.prefetch.called:
                reject_on_peer(values, op)

        self.cache._all_reduce_attn_groups.side_effect = reject_after_submit
        self.assertEqual(self.start_prefill(), 0)
        self.poll()
        self.allocator.free.assert_not_called()
        self.poll(True)
        self.allocator.free.assert_called_once()
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.linker.prefetch.assert_called_once()

    def test_duplicate_submission_keeps_existing_read(self):
        self.request.cache_request_handle = namedtuple("Handle", "rid attempt_id")(
            "r", 1
        )
        self.assertEqual(self.start_prefill(), 4)
        self.assertEqual(self.start_prefill(), 0)
        self.linker.prefetch.assert_called_once()

    def test_close_reaps_local_prefetch_without_attention_collective(self):
        class BaseLinker:
            pass

        class Wrapper:
            def __init__(self, cache, cache_linker):
                self.cache, self.cache_linker = cache, cache_linker

            _update_load = Mock()
            reset = Mock()
            close = Mock()
            release_request = Mock()

        class Cache:
            check_hicache_events = Mock()
            check_prefetch_progress = Mock()
            protected_size = Mock()
            full_protected_size = Mock()
            swa_protected_size = Mock()
            release_aborted_request = Mock()
            claim_kv_row = Mock()

        modules = {
            LINKER_MODULE: NS(
                UnifiedCacheLinker=BaseLinker, UnifiedCacheLinkerWrapper=Wrapper
            ),
            RADIX_MODULE: NS(UnifiedRadixCache=Cache),
        }
        with patch.dict(sys.modules, modules):
            linker_patch.apply()
            linker_patch.apply()
        wrapper = Wrapper(self.cache, BaseLinker())
        prefill = Wrapper(NS(_ucm_prefill_prefetch=True), BaseLinker())
        self.assertIs(prefill.match(None, self.request, self.match), self.match)
        self.assertNotIn("match", vars(wrapper))

        Handle = namedtuple("Handle", "rid attempt_id")
        old, current = Handle("r", 0), Handle("r", 1)
        cache = Cache()
        cache.linker = prefill
        for handle in (old, current):
            prefill._ucm_prefetches[handle] = NS(
                done=False, discard=False, future=Future()
            )
        cache.release_aborted_request(old)
        self.assertTrue(prefill._ucm_prefetches[old].discard)
        req = NS(cache_request_handle=current, finished=Mock(return_value=False))
        cache.claim_kv_row(req)
        self.assertFalse(prefill._ucm_prefetches[current].discard)
        req.finished.return_value = True
        cache.claim_kv_row(req)
        self.assertTrue(prefill._ucm_prefetches[current].discard)
        self.assertFalse(hasattr(wrapper.cache_linker, "prefetch"))
        self.assertEqual(self.start_prefill(), 4)
        wrapper._update_load = self.wrapper._update_load
        wrapper._ucm_prefetches.update(self.wrapper._ucm_prefetches)
        self.cache._all_reduce_attn_groups.reset_mock()
        wrapper.close()
        self.cache._all_reduce_attn_groups.assert_not_called()
        self.allocator.free.assert_called_once()
        self.assertEqual(wrapper.prefetch_size(pool.KV), 0)
