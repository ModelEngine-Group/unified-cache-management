# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unit tests for OffloadWriteTracker and commit_completed_offloads tail patch."""

import collections
import queue
import threading
import types
import unittest
from concurrent.futures import Future
from dataclasses import dataclass
from functools import wraps
from typing import Any, NamedTuple, Sequence
from unittest.mock import patch

from common.sglang_utils import linker_module, load_source


@dataclass
class _StubPoolTransfer:
    name: Any
    keys: Any = ()
    indices: Any = None


class _PendingNode(NamedTuple):
    lock_node_id: int
    lock_params: str
    publish_node_ids: list[int]


pool_name = types.SimpleNamespace(KV="kv", INDEXER="indexer", SWA="swa")
tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    deque=collections.deque,
    Future=Future,
    Sequence=Sequence,
    wraps=wraps,
    PoolName=pool_name,
    PoolTransfer=_StubPoolTransfer,
)
tail_patch = load_source(
    "ucm/integration/sglang/patch/v0521/tail_offload_patch.py",
    Sequence=Sequence,
    wraps=wraps,
)


def _make_wrapper_cls():
    class _FakeWrapper:
        def __init__(self, cache, cache_linker):
            self.cache = cache
            self.cache_linker = cache_linker
            self.pending_loads = {}
            self.pending_offloads = []

        def offload_node(self, node_id, transfers):
            lock_params = f"lock-{node_id}"
            queued = self.cache_linker.offload(transfers)
            if queued:
                self.pending_offloads.append(
                    _PendingNode(node_id, lock_params, [node_id])
                )
            return queued

        def take_completed_offloads(self, count):
            return [self.cache_linker.pop_completed_offload() for _ in range(count)]

        def commit_completed_offloads(self, successes):
            assert len(successes) <= len(self.pending_offloads)
            for success in successes:
                pending = self.pending_offloads.pop(0)
                self.cache.tree_core.finish_external_linker_offload(
                    pending.publish_node_ids, pending.lock_node_id, success
                )
                self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

        def replace_pending_offload_node(self, ack_id, old_node_id, new_node_ids):
            for index, pending in enumerate(self.pending_offloads):
                if pending.lock_node_id != ack_id:
                    continue
                updated = []
                for nid in pending.publish_node_ids:
                    updated.extend(new_node_ids if nid == old_node_id else [nid])
                self.pending_offloads[index] = pending._replace(
                    publish_node_ids=updated
                )
                return

        def _release_pending_locks(self):
            for node_id, lock_params in self.pending_loads.values():
                self.cache.dec_lock_ref(node_id, lock_params)
            self.pending_loads.clear()
            for pending in self.pending_offloads:
                self.cache.tree_core.finish_external_linker_offload(
                    pending.publish_node_ids, pending.lock_node_id, False
                )
                self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
            self.pending_offloads.clear()

        def reset(self):
            self.cache_linker.reset()
            self._release_pending_locks()

    tail_patch.install_tail_offload_patch(_FakeWrapper)
    return _FakeWrapper


class OffloadWriteTrackerTest(unittest.TestCase):
    def setUp(self):
        for name, value in (
            ("Empty", queue.Empty),
            ("Future", Future),
            ("PoolName", pool_name),
            ("PoolTransfer", _StubPoolTransfer),
            ("deque", collections.deque),
            ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
        ):
            p = patch.object(linker_module, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)

    def _make_linker(self):
        submitted = []
        waited = []
        looked_up = []
        ready_tasks = set()
        wait_fail = set()

        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._closed = False
        obj._gc_frozen = True
        obj._layer_split_enabled = False
        obj._metrics_enabled = False
        obj._metrics_logger = None
        obj._tp_rank = 0
        obj._dp_rank = 0
        obj._attn_dp_rank = 0
        obj._dump_ranks = (0,)
        obj._lookup_queue = queue.Queue()
        obj._lookup_thread = None
        obj._lookup_progress = collections.OrderedDict()
        obj._pending_loads = {}
        obj._load_results = {}
        obj._load_queue = queue.Queue()
        obj._completed_loads = queue.Queue()
        obj._offload_queue = queue.Queue()
        obj._offload_results = queue.Queue()
        obj.layer_done_counter = types.SimpleNamespace(reset=lambda: None)

        def submit_offload(transfers, prerequisite_handle=0):
            key = transfers[0].keys[0]
            submitted.append((key, prerequisite_handle))
            return [key]

        def check(task):
            return task in ready_tasks

        def wait(tasks):
            waited.extend(tasks)
            for key in tasks:
                if key in wait_fail:
                    raise RuntimeError("wait failed")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=True,
            lookup=lambda probes, keys: (
                looked_up.append(list(keys))
                or ([0] if "missing" in keys else [len(keys)])
            ),
            submit_offload=submit_offload,
            check=check,
            wait=wait,
            close=lambda: None,
        )
        obj._expand = lambda transfers, **kwargs: list(transfers)
        obj._partition_offload = lambda expanded: list(expanded)
        obj._page_transfers = lambda transfers, for_io=False: list(transfers)
        obj._record_transfer_events = lambda: [
            types.SimpleNamespace(cuda_event=99, synchronize=lambda: None)
        ]
        obj._wait_transfer_events = lambda events: events[0].cuda_event
        obj._stop_workers = lambda: (
            obj._offload_queue.put(None),
            obj._offload_thread.join(),
        )

        obj._offload_thread = threading.Thread(target=obj._offload_worker, daemon=True)
        obj._offload_thread.start()
        self.addCleanup(obj.close)

        return obj, submitted, waited, looked_up, ready_tasks, wait_fail

    def _make_fake_cache(self):
        tree_finished = []
        tree_unlocked = []
        fake_cache = types.SimpleNamespace(
            tree_core=types.SimpleNamespace(
                finish_external_linker_offload=lambda pub, lock_id, ok: (
                    tree_finished.append((list(pub), lock_id, ok))
                )
            ),
            dec_lock_ref=lambda lock_id, params: tree_unlocked.append(
                (lock_id, params)
            ),
        )
        return fake_cache, tree_finished, tree_unlocked

    def test_attach_tracks_fifo_concurrent_writers_and_committed_lookup(self):
        linker, _, _, looked_up, ready_tasks, wait_fail = self._make_linker()
        fake_cache, _, _ = self._make_fake_cache()
        wrapper = _make_wrapper_cls()(fake_cache, linker)
        tracker = tracker_module.OffloadWriteTracker(wrapper).attach()

        # Keys with no local in-flight writes resolve immediately without lookup RPC.
        self.assertIs(tracker.wait_keys(["present"]).result(timeout=2), True)
        self.assertEqual(looked_up, [])

        # Two concurrent writers for key "A" + one failing write for key "B".
        wait_fail.add("B")
        self.assertTrue(
            wrapper.offload_node(1, [_StubPoolTransfer(pool_name.KV, keys=["A"])])
        )
        self.assertTrue(
            wrapper.offload_node(2, [_StubPoolTransfer(pool_name.KV, keys=["A"])])
        )
        self.assertTrue(
            wrapper.offload_node(3, [_StubPoolTransfer(pool_name.KV, keys=["B"])])
        )

        wait_a = tracker.wait_keys(["present", "A"])
        wait_b = tracker.wait_keys(["B"])
        self.assertFalse(wait_a.done())
        self.assertFalse(wait_b.done())

        ready_tasks.update({"A", "B"})
        linker._offload_queue.join()

        first = wrapper.take_completed_offloads(1)
        self.assertEqual(first, [True])
        wrapper.commit_completed_offloads(first)
        self.assertFalse(wait_a.done())

        second = wrapper.take_completed_offloads(1)
        self.assertEqual(second, [True])
        wrapper.commit_completed_offloads(second)
        self.assertIs(wait_a.result(timeout=2), True)

        third = wrapper.take_completed_offloads(1)
        self.assertEqual(third, [False])
        wrapper.commit_completed_offloads(third)
        self.assertIs(wait_b.result(timeout=2), False)
        self.assertEqual(looked_up, [])

        # Reset fails any uncommitted in-flight receipts.
        ready_tasks.add("C")
        self.assertTrue(
            wrapper.offload_node(4, [_StubPoolTransfer(pool_name.KV, keys=["C"])])
        )
        wait_c = tracker.wait_keys(["C"])
        wrapper.reset()
        self.assertIs(wait_c.result(timeout=2), False)

    def test_commit_completed_offloads_skips_tree_release_for_tail_and_preserves_fifo(
        self,
    ):
        linker, submitted, waited, _, ready_tasks, wait_fail = self._make_linker()
        fake_cache, tree_finished, tree_unlocked = self._make_fake_cache()
        wrapper = _make_wrapper_cls()(fake_cache, linker)
        tracker = tracker_module.OffloadWriteTracker(wrapper).attach()

        # Enqueue: PC node 10 -> PD tail -> PC node 20 in the same FIFO.
        self.assertTrue(
            wrapper.offload_node(10, [_StubPoolTransfer(pool_name.KV, keys=["full1"])])
        )
        tail_future = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["pd_tmp_1_tail"])]
        )
        self.assertIsNotNone(tail_future)
        # Enqueued tail cannot be prematurely cancelled while in the cross-rank FIFO.
        self.assertFalse(tail_future.cancel())
        self.assertFalse(tail_future.done())

        self.assertTrue(
            wrapper.offload_node(20, [_StubPoolTransfer(pool_name.KV, keys=["full2"])])
        )

        # Node split while a tail entry precedes node 20 must skip the tail entry cleanly.
        wrapper.replace_pending_offload_node(20, 20, [20, 21])

        wait_full1 = tracker.wait_keys(["full1"])
        wait_tail = tracker.wait_keys(["pd_tmp_1_tail"])
        wait_full2 = tracker.wait_keys(["full2"])
        self.assertFalse(wait_full1.done())
        self.assertFalse(wait_tail.done())
        self.assertFalse(wait_full2.done())

        wait_fail.add("full2")
        ready_tasks.update({"full1", "pd_tmp_1_tail", "full2"})
        linker._offload_queue.join()

        verdicts = wrapper.take_completed_offloads(3)
        self.assertEqual(verdicts, [True, True, False])
        wrapper.commit_completed_offloads(verdicts)

        # Tail future and wait_keys resolve cleanly, while tree finish/unlock ran
        # ONLY for PC nodes 10 and 20 (never for the tail placeholder).
        self.assertIs(tail_future.result(timeout=2), True)
        self.assertIs(wait_full1.result(timeout=2), True)
        self.assertIs(wait_tail.result(timeout=2), True)
        self.assertIs(wait_full2.result(timeout=2), False)
        self.assertEqual(
            tree_finished,
            [([10], 10, True), ([20, 21], 20, False)],
        )
        self.assertEqual(
            tree_unlocked,
            [(10, "lock-10"), (20, "lock-20")],
        )
        self.assertEqual(
            submitted,
            [("full1", 99), ("pd_tmp_1_tail", 99), ("full2", 99)],
        )
        self.assertEqual(waited, ["full1", "pd_tmp_1_tail", "full2"])

        # Reset settles any pending tail future to False without calling tree unlock.
        ready_tasks.add("tail_reset")
        reset_tail = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["tail_reset"])]
        )
        wrapper.reset()
        self.assertIs(reset_tail.result(timeout=2), False)
        self.assertEqual(len(tree_finished), 2)
        self.assertEqual(len(tree_unlocked), 2)

    def test_tracks_non_kv_pools_independently_by_pool_name(self):
        linker, _, _, _, ready_tasks, _ = self._make_linker()
        fake_cache, _, _ = self._make_fake_cache()
        wrapper = _make_wrapper_cls()(fake_cache, linker)
        tracker = tracker_module.OffloadWriteTracker(wrapper).attach()

        self.assertTrue(
            wrapper.offload_node(1, [_StubPoolTransfer(pool_name.SWA, keys=["S1"])])
        )
        swa_tail = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.SWA, keys=["S_tail"])]
        )
        self.assertIsNotNone(swa_tail)

        # Default PoolName.KV wait does not block on SWA-only in-flight writes.
        self.assertIs(tracker.wait_keys(["S1"]).result(timeout=2), True)
        wait_swa = tracker.wait_keys(["S1"], pool=pool_name.SWA)
        wait_swa_tail = tracker.wait_keys(["S_tail"], pool=pool_name.SWA)
        self.assertFalse(wait_swa.done())
        self.assertFalse(wait_swa_tail.done())

        ready_tasks.update({"S1", "S_tail"})
        linker._offload_queue.join()
        verdicts = wrapper.take_completed_offloads(2)
        self.assertEqual(verdicts, [True, True])
        wrapper.commit_completed_offloads(verdicts)

        self.assertIs(wait_swa.result(timeout=2), True)
        self.assertIs(wait_swa_tail.result(timeout=2), True)
        self.assertIs(swa_tail.result(timeout=2), True)


if __name__ == "__main__":
    unittest.main()
