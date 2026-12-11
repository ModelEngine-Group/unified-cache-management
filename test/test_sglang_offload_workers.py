"""Single-worker dump polling, ordered publication and shutdown tests."""

import collections
import queue
import threading
import time
import types
import unittest
from concurrent.futures import Future

from common.sglang_utils import linker_module

linker_module.deque = collections.deque
linker_module.Empty = queue.Empty
linker_module.time = time


class OffloadWorkerTest(unittest.TestCase):
    def setUp(self):
        self.complete_all = False
        self.complete = {key: threading.Event() for key in ("A", "B", "C")}
        self.submitted = {key: threading.Event() for key in self.complete}
        self.waited = {key: threading.Event() for key in self.complete}
        self.submit_fail, self.check_fail, self.wait_fail = set(), set(), set()
        self.reaped, self.checked_after_wait = set(), []
        self.events = {}
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._tp_rank, obj._closed = 0, False
        obj._offload_queue, obj._offload_results = queue.Queue(), queue.Queue()
        obj._pc_lock, obj._inflight_pc_keys = threading.Lock(), {}
        obj._load_queue, obj._completed_loads = queue.Queue(), queue.Queue()
        obj._load_results, obj._lookup_progress, obj._pending_loads = {}, {}, {}
        obj.layer_done_counter = types.SimpleNamespace(reset=lambda: None)
        obj._page_transfers = lambda transfers, **kwargs: transfers

        def submit(transfers, prerequisite_handle=0, *, require_quiescence=False):
            key = transfers[0]
            if key in self.submit_fail:
                raise RuntimeError("test submit failure")
            self.events[key] = prerequisite_handle
            self.submitted[key].set()
            return [key]

        def check(key):
            if key in self.reaped:
                self.checked_after_wait.append(key)
                raise RuntimeError("task already reaped")
            if key in self.check_fail:
                raise RuntimeError("test check failure")
            return self.complete_all or self.complete[key].is_set()

        def wait(tasks):
            for key in tasks:
                self.reaped.add(key)
                self.waited[key].set()
                if key in self.wait_fail:
                    raise RuntimeError("test wait failure")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=True,
            submit_offload=submit,
            check=check,
            wait=wait,
            close=lambda: None,
        )
        obj._load_thread = threading.Thread(target=obj._load_worker, daemon=True)
        obj._offload_thread = threading.Thread(target=obj._offload_worker, daemon=True)
        self.obj = obj
        self.addCleanup(self.stop)
        obj._load_thread.start()
        obj._offload_thread.start()

    def stop(self):
        self.complete_all = True
        closer = threading.Thread(target=self.obj.close, daemon=True)
        closer.start()
        closer.join(3)
        self.assertFalse(closer.is_alive(), "close() did not drain dump tasks")
        self.assertFalse(self.obj._offload_thread.is_alive())
        self.assertFalse(self.obj._load_thread.is_alive())
        self.assertEqual(self.obj._offload_queue.unfinished_tasks, 0)
        self.assertEqual(self.checked_after_wait, [])

    def enqueue(self, key):
        index_event = types.SimpleNamespace(synchronize=lambda: None)
        kv_event = types.SimpleNamespace(
            cuda_event=77,
            synchronize=lambda: self.fail("KV event should be forwarded to Store"),
        )
        self.obj._offload_queue.put(
            linker_module._OffloadWork([key], [index_event, kv_event])
        )

    def test_tail_result_does_not_enter_pc_completion_queue(self):
        tail = Future()
        self.obj._offload_queue.put(
            linker_module._OffloadWork(
                ["A"], [types.SimpleNamespace(synchronize=lambda: None)], tail
            )
        )
        self.complete["A"].set()
        self.assertTrue(tail.result(timeout=2))
        self.assertTrue(self.obj._offload_results.empty())

    def test_tail_check_failure_uses_wait_to_determine_quiescence(self):
        self.check_fail.update(("A", "B"))
        self.wait_fail.add("B")
        index_event = types.SimpleNamespace(synchronize=lambda: None)
        first, second = Future(), Future()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.obj._offload_queue.put(
                linker_module._OffloadWork(["A"], [index_event], first)
            )
            self.obj._offload_queue.put(
                linker_module._OffloadWork(["B"], [index_event], second)
            )
            self.assertIs(first.result(timeout=2), False)
            with self.assertRaises(linker_module.UnquiescedTransferError):
                second.result(timeout=2)
        self.assertTrue(self.waited["A"].is_set())
        self.assertTrue(self.waited["B"].is_set())
        self.assertTrue(self.obj._offload_results.empty())

    def test_cancelled_tail_is_never_submitted(self):
        tail = Future()
        tail.cancel()
        self.obj._offload_queue.put(linker_module._OffloadWork(["A"], [], tail))
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        self.assertFalse(self.submitted["A"].is_set())
        self.assertTrue(self.obj._offload_results.empty())

    def test_complete_page_waits_for_its_pc_write_receipt(self):
        receipt = Future()
        self.obj._inflight_pc_keys["A"] = {receipt}
        waiting = self.obj.wait_pc_keys(["A"])
        self.assertFalse(waiting.done())
        self.obj._offload_queue.put(
            linker_module._OffloadWork(
                ["A"],
                [types.SimpleNamespace(synchronize=lambda: None)],
                pc_keys=("A",),
                pc_receipt=receipt,
            )
        )
        self.complete["A"].set()
        self.assertTrue(waiting.result(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_prefill_pc_deterministic_wait_error_degrades_gracefully(self):
        self.obj.configure_pd_role(is_prefill=True)
        receipt = Future()
        self.obj._inflight_pc_keys["A"] = {receipt}
        waiting = self.obj.wait_pc_keys(["A"])
        self.wait_fail.add("A")
        self.complete["A"].set()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.obj._offload_queue.put(
                linker_module._OffloadWork(
                    ["A"],
                    [types.SimpleNamespace(synchronize=lambda: None)],
                    pc_keys=("A",),
                    pc_receipt=receipt,
                )
            )
            self.assertIs(waiting.result(timeout=2), False)
        self.obj._offload_queue.join()
        self.assertIs(self.obj.pop_completed_offload(), False)

    def test_prefill_pc_wait_error_propagates_before_radix_unlock(self):
        self.obj.configure_pd_role(is_prefill=True)
        receipt = Future()
        self.obj._inflight_pc_keys["A"] = {receipt}
        waiting = self.obj.wait_pc_keys(["A"])
        self.check_fail.add("A")
        self.wait_fail.add("A")
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.obj._offload_queue.put(
                linker_module._OffloadWork(
                    ["A"],
                    [types.SimpleNamespace(synchronize=lambda: None)],
                    pc_keys=("A",),
                    pc_receipt=receipt,
                )
            )
            with self.assertRaises(linker_module.UnquiescedTransferError):
                waiting.result(timeout=2)
        self.obj._offload_queue.join()
        with self.assertRaises(linker_module.UnquiescedTransferError):
            self.obj.pop_completed_offload()

    def test_wait_pc_keys_probes_committed_keys_and_concurrent_writers(self):
        probe_hits = {"C": [1], "D": [0]}
        self.obj._expand = lambda transfers: transfers
        self.obj.adapter.lookup = lambda probes, committed: probe_hits.get(
            committed[0], []
        )

        # Committed hit only -> True without queuing; committed miss -> False.
        self.assertTrue(self.obj.wait_pc_keys(["C"]).result(timeout=2))
        self.assertFalse(self.obj.wait_pc_keys(["D"]).result(timeout=2))

        # Two concurrent writers for the same key "A": wait_pc_keys waits for both.
        first, second = Future(), Future()
        self.obj._inflight_pc_keys["A"] = {first, second}
        mixed = self.obj.wait_pc_keys(["C", "A"])
        self.assertFalse(mixed.done())
        self.obj._offload_queue.put(
            linker_module._OffloadWork(
                ["A"],
                [types.SimpleNamespace(synchronize=lambda: None)],
                pc_keys=("A",),
                pc_receipt=first,
            )
        )
        self.obj._offload_queue.put(
            linker_module._OffloadWork(
                ["B"],
                [types.SimpleNamespace(synchronize=lambda: None)],
                pc_keys=("A",),
                pc_receipt=second,
            )
        )
        self.complete["A"].set()
        self.assertTrue(first.result(timeout=2))
        self.assertFalse(mixed.done())
        self.complete["B"].set()
        self.assertTrue(mixed.result(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_wait_pc_keys_committed_miss_still_waits_for_inflight_receipts(self):
        self.obj._expand = lambda transfers: transfers
        self.obj.adapter.lookup = lambda probes, committed: [0]

        # Normal in-flight completion with committed miss -> waits for A, then returns False.
        receipt = Future()
        self.obj._inflight_pc_keys["A"] = {receipt}
        waiting = self.obj.wait_pc_keys(["D", "A"])
        self.assertFalse(waiting.done())
        receipt.set_result(True)
        self.assertIs(waiting.result(timeout=2), False)

        # In-flight receipt fails with UnquiescedTransferError -> exception still propagates.
        unquiesced_receipt = Future()
        self.obj._inflight_pc_keys["A"] = {unquiesced_receipt}
        waiting_err = self.obj.wait_pc_keys(["D", "A"])
        self.assertFalse(waiting_err.done())
        unquiesced_receipt.set_exception(
            linker_module.UnquiescedTransferError("still active")
        )
        with self.assertRaises(linker_module.UnquiescedTransferError):
            waiting_err.result(timeout=2)

    def test_wait_until_quiescent_bounds_poll_and_reaps_completed_tasks(self):
        from common.sglang_utils import adapter_module

        # Stuck task: bounded poll times out with UnquiescedTransferError without calling wait.
        stuck_adapter = object.__new__(adapter_module.UcmDirectStoreAdapter)
        checks, waits = [], []
        stuck_adapter.check = lambda task: (checks.append(task), False)[1]
        stuck_adapter.wait = lambda tasks: waits.extend(tasks)
        with self.assertRaises(adapter_module.UnquiescedTransferError):
            stuck_adapter.wait_until_quiescent(["stuck"], timeout_s=0.005)
        self.assertGreaterEqual(len(checks), 1)
        self.assertEqual(waits, [])

        # Already-ready task: check() returns True immediately and wait() reaps it.
        ready_adapter = object.__new__(adapter_module.UcmDirectStoreAdapter)
        ready_checks, ready_waits = [], []
        ready_adapter.check = lambda task: (ready_checks.append(task), True)[1]
        ready_adapter.wait = lambda tasks: ready_waits.extend(tasks)
        ready_adapter.wait_until_quiescent(["ok"])
        self.assertEqual(ready_checks, ["ok"])
        self.assertEqual(ready_waits, ["ok"])

        # Deterministic wait failure after check() confirmed completion: re-raises raw error.
        det_adapter = object.__new__(adapter_module.UcmDirectStoreAdapter)
        det_adapter.check = lambda task: True
        det_adapter.wait = lambda tasks: (_ for _ in ()).throw(RuntimeError("eio"))
        with self.assertRaises(RuntimeError) as ctx:
            det_adapter.wait_until_quiescent(["failed"])
        self.assertNotIsInstance(ctx.exception, adapter_module.UnquiescedTransferError)

        # check() failure followed by wait() failure: state is unknown -> UnquiescedTransferError.
        uncertain_adapter = object.__new__(adapter_module.UcmDirectStoreAdapter)
        uncertain_adapter.check = lambda task: (_ for _ in ()).throw(
            RuntimeError("check err")
        )
        uncertain_adapter.wait = lambda tasks: (_ for _ in ()).throw(
            RuntimeError("wait err")
        )
        with self.assertLogs(adapter_module.logger, level="ERROR"):
            with self.assertRaises(adapter_module.UnquiescedTransferError):
                uncertain_adapter.wait_until_quiescent(["unknown"])

    def test_pending_tasks_do_not_block_new_submissions(self):
        self.enqueue("A")
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        self.assertFalse(self.waited["A"].is_set())
        self.assertFalse(self.waited["B"].is_set())
        self.assertEqual(self.events, {"A": 77, "B": 77})

    def test_reap_out_of_order_but_publish_in_submission_order(self):
        self.enqueue("A")
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.waited["B"].wait(2))
        self.assertTrue(self.obj._offload_results.empty())
        self.assertEqual(self.obj._offload_queue.unfinished_tasks, 2)
        # Different statuses make the publication order observable.
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.check_fail.add("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.waited["A"].is_set())

    def test_submit_failure_does_not_block_following_node(self):
        self.submit_fail.add("A")
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_wait_failure_is_published_and_next_node_completes(self):
        self.wait_fail.add("A")
        self.complete["A"].set()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_empty_rank_result_does_not_overtake_owned_node(self):
        self.enqueue("A")
        self.obj._offload_queue.put(linker_module._OffloadWork([], []))
        self.enqueue("C")
        self.complete["C"].set()
        self.assertTrue(self.waited["C"].wait(2))
        self.assertTrue(self.obj._offload_results.empty())
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.wait_fail.add("A")
            self.complete["A"].set()
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_shutdown_drains_pending_nodes(self):
        self.enqueue("A")
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        # Cleanup completes the tasks, calls reset/close and checks both joins.


if __name__ == "__main__":
    unittest.main()
