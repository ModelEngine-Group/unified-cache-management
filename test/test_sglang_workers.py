"""SGLang load and offload submission, completion ordering, and failure draining."""

import collections
import queue
import threading
import time
import types
import unittest
from concurrent.futures import Future
from functools import wraps
from unittest.mock import Mock, patch

from common.sglang_utils import linker_module, load_source, metrics_module


class LoadWorkerTest(unittest.TestCase):
    def run_worker(
        self,
        *,
        fail_submit=None,
        fail_wait=None,
        fail_check=None,
        forward_event=False,
        supports_prerequisite=False,
        handle=42,
        prefetch=False,
        cancelled=False,
        owned_layers=None,
        metrics=False,
    ):
        events = []
        submitted = []
        reaped = set()
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._metrics_enabled = metrics
        obj.num_layers = 4
        obj._layer_split_enabled = owned_layers is not None
        obj._owned_layers = owned_layers
        obj._dp_rank = obj._attn_dp_rank = obj._tp_rank = 0
        obj._requires_load_finish = True
        obj._load_queue = queue.Queue()
        obj._load_results = {
            0: types.SimpleNamespace(
                set_result=lambda ok: events.append(("result", ok))
            )
        }
        obj._page_transfers = lambda transfers, **kwargs: transfers
        obj.layer_done_counter = types.SimpleNamespace(
            complete=lambda batch, layer: events.append(("complete", layer)),
            fail=lambda batch, error: events.append(("fail", str(error))),
        )

        def submit(prepared, layer, prerequisite_handle=0):
            self.assertIn(("indices_ready", None), events)
            if forward_event:
                if supports_prerequisite and handle:
                    self.assertNotIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, handle)
                else:
                    self.assertIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, 0)
            events.append(("submit", layer))
            if layer == fail_submit:
                raise RuntimeError("submit failed")
            submitted.append(layer)
            return [layer]

        def check(layer):
            self.assertIsNone(owned_layers, "split GET must use Wait without Check")
            self.assertNotIn(layer, reaped)
            if layer == fail_check:
                raise RuntimeError("check failed")
            # First layer finishes while later layers are still being submitted.
            return layer == 0 and len(submitted) >= 2

        def wait(tasks):
            for layer in tasks:
                self.assertNotIn(layer, reaped)
                reaped.add(layer)
                events.append(("wait", layer))
                if layer == fail_wait:
                    raise RuntimeError("wait failed")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=supports_prerequisite,
            prepare_load=lambda transfers: transfers,
            submit_prepared_load_layer=submit,
            check=check,
            wait=wait,
        )
        ready_events = [
            types.SimpleNamespace(
                synchronize=lambda: events.append(("indices_ready", None))
            )
        ]
        if forward_event:
            ready_events.append(
                types.SimpleNamespace(
                    cuda_event=handle,
                    synchronize=lambda: events.append(("forward_done", None)),
                )
            )
        if prefetch:
            future = Future()
            future.add_done_callback(
                lambda f: events.append(
                    ("result", "cancelled" if f.cancelled() else f.result())
                )
            )
            if cancelled:
                future.cancel()
            obj._load_queue.put(
                linker_module._PrefetchLoad(
                    [object()],
                    ready_events,
                    future,
                    metrics_module.LinkerOperation.begin(metrics, "prefetch"),
                )
            )
        else:
            obj._load_queue.put((0, {"req": [object()]}, ready_events, None))
        obj._load_queue.put(None)
        obj._load_worker()
        self.assertEqual(obj._load_queue.unfinished_tasks, 0)
        self.assertEqual(reaped, set(submitted))
        return events

    def test_prefetch_completes_after_all_layers_without_layer_notifications(self):
        with (
            patch.object(linker_module, "Future", Future, create=True),
            patch.object(metrics_module, "record_metrics") as record,
            patch.object(linker_module, "record_metrics"),
        ):
            events = self.run_worker(prefetch=True, metrics=True)
        self.assertEqual(events[-1], ("result", True))
        self.assertEqual(len([e for e in events if e[0] == "wait"]), 4)
        self.assertFalse(any(e[0] in ("complete", "fail") for e in events))
        keys = {key for call in record.call_args_list for key in call.args[0]}
        self.assertIn("linker_prefetch_queue_duration_ms", keys)
        self.assertIn("linker_prefetch_prepare_duration_ms", keys)
        self.assertIn("linker_load_indices_sync_duration_ms", keys)
        self.assertNotIn("linker_load_prepare_duration_ms", keys)

    def test_prefetch_failures_drain_before_future_completion(self):
        for failure in (
            {"fail_submit": 2},
            {"fail_wait": 1},
            {"fail_wait": 0},
            {"fail_check": 0},
        ):
            with self.subTest(**failure):
                events = self.run_worker(prefetch=True, **failure)
                self.assertEqual(events[-1], ("result", False))
                self.assertFalse(any(e[0] in ("complete", "fail") for e in events))

    def test_cancelled_prefetch_never_touches_device(self):
        events = self.run_worker(prefetch=True, cancelled=True)
        self.assertEqual(events, [("result", "cancelled")])

    def test_prefetch_entry_records_dependencies_and_rejects_unavailable_worker(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._closed = False
        obj._metrics_enabled = False
        obj._load_thread = types.SimpleNamespace(is_alive=lambda: True)
        obj._load_queue = queue.Queue()
        obj._expand = lambda transfers, **kwargs: transfers
        obj._freeze_gc_once = lambda: None
        ready = [object()]
        obj._record_transfer_events = lambda: ready
        transfers = [object()]
        with patch.object(linker_module, "Future", Future, create=True):
            future = obj.prefetch(transfers)
            task = obj._load_queue.get_nowait()
            self.assertIs(task.future, future)
            self.assertIs(task.ready_events, ready)
            self.assertIs(task.transfers, transfers)
            self.assertFalse(future.done())
            self.assertIsNone(obj.prefetch([]))
            obj._closed = True
            self.assertIsNone(obj.prefetch(transfers))
            obj._closed = False
            obj._load_thread = types.SimpleNamespace(is_alive=lambda: False)
            self.assertIsNone(obj.prefetch(transfers))
        self.assertTrue(obj._load_queue.empty())

    def run_worker_with_layer_metrics(self, expected_samples, **kwargs):
        samples = []
        with (
            patch.object(metrics_module, "record_metrics", samples.append),
            patch.object(linker_module, "record_metrics"),
        ):
            events = self.run_worker(metrics=True, **kwargs)
        self.assertEqual(
            sum("linker_load_layer_duration_ms" in sample for sample in samples),
            expected_samples,
        )
        return events

    def test_submission_continues_and_ready_layers_publish_early(self):
        events = self.run_worker_with_layer_metrics(4)
        self.assertLess(events.index(("submit", 1)), events.index(("wait", 0)))
        self.assertLess(events.index(("complete", 0)), events.index(("submit", 2)))
        self.assertLess(events.index(("submit", 3)), events.index(("wait", 1)))
        self.assertEqual([e[1] for e in events if e[0] == "complete"], list(range(4)))
        self.assertEqual(events[-1], ("result", True))

    def test_failures_drain_submitted_layers(self):
        # A wait that fails inside the submission loop (fail_wait=0) still
        # records a duration for every submitted layer, including the failed one.
        for kwargs, expected_samples in (
            ({"fail_submit": 2}, 3),
            ({"fail_wait": 1}, 4),
            ({"fail_wait": 0}, 2),
            ({"fail_check": 0}, 1),
        ):
            with self.subTest(**kwargs):
                events = self.run_worker_with_layer_metrics(expected_samples, **kwargs)
                self.assertEqual(events[-1], ("result", False))
                failure = next(i for i, e in enumerate(events) if e[0] == "fail")
                self.assertTrue(
                    all(i < failure for i, e in enumerate(events) if e[0] == "wait")
                )

    def test_split_get_submits_only_owned_layers_before_waiting(self):
        events = self.run_worker(owned_layers=(2, 3))
        self.assertEqual(
            events,
            [
                ("indices_ready", None),
                ("submit", 2),
                ("submit", 3),
                ("wait", 2),
                ("complete", 2),
                ("wait", 3),
                ("complete", 3),
                ("result", True),
            ],
        )

    def test_split_failure_drains_before_reporting_load_result(self):
        for failure, message, drain_layer in (
            ({"fail_submit": 3}, "submit failed", 2),
            ({"fail_wait": 2}, "wait failed", 3),
        ):
            with self.subTest(failure=message):
                events = self.run_worker(owned_layers=(2, 3), **failure)
                self.assertEqual(
                    events[-3:],
                    [("wait", drain_layer), ("fail", message), ("result", False)],
                )

                events = self.run_worker(owned_layers=(2, 3), prefetch=True, **failure)
                self.assertNotIn(("fail", message), events)
                self.assertEqual(
                    events[-2:], [("wait", drain_layer), ("result", False)]
                )

    def test_split_pool_excludes_placeholders_and_preserves_global_layers(self):
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            PoolName=types.SimpleNamespace(KV="kv", INDEXER="indexer"),
            LayerWiseLoadCounter=object,
        )
        placeholder = types.SimpleNamespace(shape=(0,))
        buffer = types.SimpleNamespace(shape=(128,))
        pool = types.SimpleNamespace(
            layer_num=5,
            start_layer=0,
            page_size=64,
            kv_buffer=[placeholder] * 3 + [buffer] * 2,
            index_k_with_scale_buffer=[placeholder] * 3 + [buffer] * 2,
        )
        group = Mock()
        assembler = types.SimpleNamespace(
            DevicePoolEntry=types.SimpleNamespace, DevicePoolGroup=group
        )
        with patch.dict(
            "sys.modules",
            {"sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler": assembler},
        ):
            split.build_device_pool_group(pool, 64, (3, 4))
            entries, layers, page_size = group.call_args.args
            self.assertEqual((layers, page_size), (5, 64))
            self.assertEqual([entry.name for entry in entries], ["kv", "indexer"])
            for entry in entries:
                self.assertEqual(entry.components, [[buffer, buffer]])
                self.assertEqual(entry.layer_mapping, {3: 0, 4: 1})
            self.assertFalse(entries[0].rows_are_pages)
            self.assertTrue(entries[1].rows_are_pages)

    def test_split_counter_delegates_wait_to_native_counter(self):
        class NativeCounter:
            def __init__(self, num_layers):
                self.num_layers = num_layers

            def wait_until(self, threshold):
                wait(threshold)

        wait = Mock()
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            wraps=wraps,
            LayerWiseLoadCounter=NativeCounter,
        )
        pool = types.SimpleNamespace(start_layer=0, prefetch_kv_buffer=Mock())
        counter = split.DsaLayerSplitLoadCounter(pool, (2, 3))
        self.addCleanup(counter.close)
        counter.wait_until(1)
        counter.wait_until(3)
        wait.assert_called_once_with(1)

    def test_split_legacy_counter_reclaims_batch_after_last_owned_layer(self):
        counters = load_source(
            "ucm/integration/sglang/patch/v0520/layerwise_load_counter.py",
            Future=Future,
        )
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            wraps=wraps,
            LayerWiseLoadCounter=counters.LayerWiseLoadCounter,
        )
        broadcast = Mock()

        def prefetch(layer_id, layer_transfer_counter=None, layer_transfer_idx=None):
            if layer_transfer_counter is not None and layer_transfer_idx is not None:
                layer_transfer_counter.wait_until(layer_transfer_idx)
            broadcast("kv", layer_id)

        pool = types.SimpleNamespace(
            layer_num=5,
            start_layer=0,
            prefetch_kv_buffer=prefetch,
        )
        counter = split.DsaLayerSplitLoadCounter(pool, (2, 3))
        batch = counter.update_producer()
        counter.set_consumer(batch)
        futures = counter.futures[batch]
        self.assertEqual(len(futures), 2)
        with patch.object(
            Future, "result", side_effect=AssertionError("unexpected wait")
        ):
            pool.prefetch_kv_buffer(1)
        broadcast.assert_called_once_with("kv", 1)
        broadcast.reset_mock()
        counter.complete(batch, 2)
        self.assertTrue(futures[0].done())
        self.assertFalse(futures[1].done())
        pool.prefetch_kv_buffer(2)
        broadcast.assert_called_once_with("kv", 2)
        self.assertIn(batch, counter.futures)
        counter.complete(batch, 3)
        self.assertIn(batch, counter.futures)
        pool.prefetch_kv_buffer(3)
        broadcast.assert_called_with("kv", 3)
        self.assertNotIn(batch, counter.futures)
        self.assertTrue(counter.finish(batch))

        # The v0.5.21 counter propagates GET failures during the forward.
        broadcast.reset_mock()
        failed_batch = counter.update_producer()
        counter.set_consumer(failed_batch)
        counter.fail(failed_batch, RuntimeError("GET failed"))
        with self.assertRaisesRegex(RuntimeError, "GET failed"):
            pool.prefetch_kv_buffer(2)
        broadcast.assert_not_called()
        self.assertFalse(counter.finish(failed_batch))
        counter.close()
        self.assertIs(pool.prefetch_kv_buffer, prefetch)

    def test_split_prefetch_passes_counter_and_pool_index_without_waiting(self):
        counters = load_source(
            "ucm/integration/sglang/patch/v0520/layerwise_load_counter.py",
            Future=Future,
        )
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            wraps=wraps,
            LayerWiseLoadCounter=counters.LayerWiseLoadCounter,
        )
        prefetch = Mock()
        pool = types.SimpleNamespace(start_layer=4, prefetch_kv_buffer=prefetch)
        counter = split.DsaLayerSplitLoadCounter(pool, (6, 7))
        self.addCleanup(counter.close)
        with patch.object(counter, "wait_until") as wait:
            pool.prefetch_kv_buffer(6)
            prefetch.assert_called_once_with(
                6, layer_transfer_counter=counter, layer_transfer_idx=2
            )
            wait.assert_not_called()

    def test_forward_event_is_passed_to_every_layer(self):
        events = self.run_worker(forward_event=True, supports_prerequisite=True)
        self.assertEqual(events[-1], ("result", True))

    def test_forward_event_falls_back_to_cpu_wait(self):
        for supports, handle in ((False, 42), (True, 0)):
            with self.subTest(supports=supports, handle=handle):
                events = self.run_worker(
                    forward_event=True,
                    supports_prerequisite=supports,
                    handle=handle,
                )
                self.assertLess(
                    events.index(("indices_ready", None)),
                    events.index(("forward_done", None)),
                )
                self.assertEqual(events[-1], ("result", True))

    def test_start_records_indices_and_forward_on_their_streams(self):
        records = []
        forward_stream = object()

        def event():
            index = len(records)
            records.append(None)
            return types.SimpleNamespace(
                record=lambda stream=None: records.__setitem__(index, stream)
            )

        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._metrics_enabled = False
        obj._pending_loads = {"req": [object()]}
        obj.forward_stream = forward_stream
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=event)
        ):
            self.assertEqual(obj.start_layer_wise_loading(), 0)
        self.assertEqual(records, [None, forward_stream])
        self.assertEqual(len(obj._load_queue.get()[2]), 2)

    def test_native_transfer_ready_is_reused_for_load_and_dump(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._metrics_enabled = False
        ready_events = [object(), object()]
        obj.forward_stream = object()
        obj._pending_loads = {"req": [object()]}
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        obj._offload_queue = queue.Queue()
        obj._dump_ranks = (0,)
        obj._dp_rank = obj._attn_dp_rank = obj._tp_rank = 0
        obj._expand = lambda transfers, **kwargs: transfers
        streams = []

        def record_ready(linker):
            streams.append(linker.forward_stream)
            return types.SimpleNamespace(events=ready_events)

        with patch.object(
            linker_module.UcmDirectLinker,
            "record_transfer_ready",
            record_ready,
            create=True,
        ):
            obj.start_layer_wise_loading()
            self.assertTrue(obj.offload([types.SimpleNamespace(keys=("a",))]))
        self.assertIs(obj._load_queue.get()[2], ready_events)
        self.assertIs(obj._offload_queue.get()[1], ready_events)
        self.assertEqual(streams, [obj.forward_stream, obj.forward_stream])

    def test_legacy_transfer_ready_without_forward_stream(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._metrics_enabled = False
        obj.forward_stream = None
        recorded = []
        event = types.SimpleNamespace(record=lambda: recorded.append(True))
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=lambda: event)
        ):
            self.assertEqual(obj._record_transfer_events(), [event])
        self.assertEqual(recorded, [True])


class OffloadWorkerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(linker_module, "deque", collections.deque, create=True)
        )
        self.enterContext(
            patch.object(linker_module, "Empty", queue.Empty, create=True)
        )
        self.enterContext(patch.object(linker_module, "time", time, create=True))
        self.complete_all = False
        self.complete = {key: threading.Event() for key in ("A", "B", "C")}
        self.submitted = {key: threading.Event() for key in self.complete}
        self.waited = {key: threading.Event() for key in self.complete}
        self.submit_fail, self.check_fail, self.wait_fail = set(), set(), set()
        self.reaped, self.checked_after_wait = set(), []
        self.events = {}
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._tp_rank, obj._closed = 0, False
        obj._lookup_queue, obj._lookup_thread = queue.Queue(), None
        obj._metrics_enabled, obj._metrics_logger = False, None
        obj._offload_queue, obj._offload_results = queue.Queue(), queue.Queue()
        obj._load_queue, obj._completed_loads = queue.Queue(), queue.Queue()
        obj._load_results, obj._lookup_progress, obj._pending_loads = {}, {}, {}
        obj.layer_done_counter = types.SimpleNamespace(reset=lambda: None)
        obj._page_transfers = lambda transfers, **kwargs: transfers

        def submit(transfers, prerequisite_handle=0):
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
        observation = metrics_module.LinkerOperation.begin(
            self.obj._metrics_enabled, "offload"
        )
        self.obj._offload_queue.put(([key], [index_event, kv_event], observation))

    def test_metrics_complete_at_reap_before_ordered_publication(self):
        samples = []
        completed = threading.Event()

        def record(values):
            samples.append(values)
            if values.get("linker_offload_completed_total"):
                completed.set()

        self.enterContext(patch.object(metrics_module, "record_metrics", record))
        self.enterContext(patch.object(linker_module, "record_metrics", samples.append))
        self.obj._metrics_enabled = True
        self.enqueue("A")
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.waited["B"].wait(2))
        # A blocks ordered publication, while B must already be observed.
        self.assertTrue(completed.wait(2))
        self.assertTrue(self.obj._offload_results.empty())
        self.assertEqual(
            sum(s.get("linker_offload_completed_total", 0) for s in samples), 1
        )
        self.assertEqual(sum("linker_offload_io_duration_ms" in s for s in samples), 1)
        self.complete["A"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertEqual(
            sum(s.get("linker_offload_completed_total", 0) for s in samples), 2
        )
        self.assertEqual(
            sum(s.get("linker_offload_operations_total", 0) for s in samples), 2
        )
        self.assertEqual(
            sum(s.get("linker_offload_errors_total", 0) for s in samples), 0
        )

    def test_prepare_failure_does_not_emit_io_duration(self):
        samples = []
        self.enterContext(
            patch.object(metrics_module, "record_metrics", samples.append)
        )
        self.enterContext(patch.object(linker_module, "record_metrics", samples.append))
        self.obj._metrics_enabled = True

        def fail(*args, **kwargs):
            raise RuntimeError("prepare failed")

        self.obj._page_transfers = fail
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.assertEqual(
            sum("linker_offload_prepare_duration_ms" in s for s in samples), 1
        )
        self.assertFalse(any("linker_offload_io_duration_ms" in s for s in samples))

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

    def assert_failure_does_not_block_following_node(self, failed_tasks):
        samples = []
        self.enterContext(
            patch.object(metrics_module, "record_metrics", samples.append)
        )
        self.enterContext(patch.object(linker_module, "record_metrics", samples.append))
        self.obj._metrics_enabled = True
        failed_tasks.add("A")
        self.complete["A"].set()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        for name in (
            "linker_offload_prepare_duration_ms",
            "linker_offload_io_duration_ms",
        ):
            values = [sample[name] for sample in samples if name in sample]
            self.assertEqual(len(values), 1)
            self.assertGreaterEqual(values[0], 0)
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_submit_failure_does_not_block_following_node(self):
        self.assert_failure_does_not_block_following_node(self.submit_fail)

    def test_wait_failure_is_published_and_next_node_completes(self):
        self.assert_failure_does_not_block_following_node(self.wait_fail)

    def test_empty_rank_result_does_not_overtake_owned_node(self):
        self.enqueue("A")
        self.obj._offload_queue.put(([], [], None))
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
