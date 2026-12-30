"""CPU-only tests of actual adapter/worker paths with deterministic metric clocks."""

import collections
import json
import os
import queue
import runpy
import subprocess
import sys
import textwrap
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

import test_sglang_direct_preparation as preparation
import yaml
from common.sglang_utils import (
    adapter_module,
    linker_module,
    metrics_module,
)

ROOT = Path(__file__).resolve().parents[1]


class LinkerMetricsTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.samples = []
        for module in (metrics_module, adapter_module, linker_module):
            self.enterContext(
                patch.object(module, "record_metrics", self.samples.append)
            )
        self.enterContext(
            patch.object(
                metrics_module,
                "time",
                types.SimpleNamespace(perf_counter=lambda: self.now),
            )
        )
        self.enterContext(
            patch.object(
                linker_module,
                "time",
                types.SimpleNamespace(perf_counter=lambda: self.now),
                create=True,
            )
        )
        self.fixture = preparation.LayoutPreparationTest()
        self.adapter = self.fixture.adapter()
        self.adapter.metrics_enabled = True
        self.store = types.SimpleNamespace(
            load_data=Mock(side_effect=[1, 2, 3, 4]),
            dump_data=Mock(side_effect=[1, 2, 3, 4]),
            wait=Mock(),
            check=Mock(return_value=True),
        )
        self.adapter._ensure_store_schema = lambda *a, **kw: self.store

    def test_interface_timer_measures_call_not_async_lifetime(self):
        def submit(*args, **kwargs):
            self.now += 0.25
            return 42

        self.store.load_data.side_effect = submit
        prepared = self.adapter.prepare_load([self.fixture.transfer()])
        tasks = self.adapter.submit_prepared_load_layer(prepared, 0)
        self.assertEqual(
            self.total(
                "linker_adapter_interface_submit_prepared_load_layer_duration_ms"
            ),
            250,
        )
        self.now += 10
        self.adapter.wait(tasks)
        self.assertEqual(self.total("linker_adapter_interface_wait_duration_ms"), 0)
        self.assertFalse(
            any(
                key.startswith("linker_load_layer_duration_ms_")
                for sample in self.samples
                for key in sample
            )
        )

    def test_interface_failure_is_timed_and_disabled_calls_do_not_read_clock(self):
        def fail(*args):
            self.now += 0.5
            raise RuntimeError("check")

        task = self.adapter.submit_offload([self.fixture.transfer()])[0]
        timed_wait = metrics_module._record_interface_duration(type(self.adapter).wait)
        self.store.wait.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "check"):
            timed_wait(self.adapter, [task])
        self.assertEqual(self.total("linker_adapter_interface_wait_duration_ms"), 500)
        self.store.wait.side_effect = None
        self.adapter.metrics_enabled = False
        with patch.object(
            metrics_module,
            "time",
            types.SimpleNamespace(
                perf_counter=Mock(side_effect=AssertionError("clock"))
            ),
        ):
            timed_wait(self.adapter, [task])

    def total(self, name):
        return sum(sample.get(name, 0) for sample in self.samples)

    def test_distributed_load_options_preserve_completion_metrics(self):
        self.store.supports_distributed_backend_load = True
        for replicated in (False, True):
            for event in (0, 43):
                with self.subTest(replicated=replicated, event=event):
                    self.samples.clear()
                    self.adapter._identity["rank_replicated"] = replicated
                    prepared = self.adapter.prepare_load([self.fixture.transfer()])
                    tasks = self.adapter.submit_prepared_load_layer(
                        prepared, 0, prerequisite_handle=event
                    )
                    expected = {"distribute_backend_load": replicated}
                    if event:
                        expected["prerequisite_handle"] = event
                    self.assertEqual(self.store.load_data.call_args.kwargs, expected)
                    self.adapter.wait(tasks)
                    self.assertEqual(
                        self.total("linker_adapter_load_requests_total"), 1
                    )
                    self.assertEqual(self.total("linker_adapter_load_bytes_total"), 16)

    def test_distributed_load_submit_failure_drains_and_records_metrics(self):
        self.store.supports_distributed_backend_load = True
        self.adapter._identity["rank_replicated"] = True
        self.store.load_data.side_effect = [1, RuntimeError("submit")]
        prepared = self.adapter.prepare_load(
            [self.fixture.transfer(), self.fixture.transfer()]
        )
        with self.assertLogs(adapter_module.logger, "ERROR"):
            with self.assertRaisesRegex(RuntimeError, "submit"):
                self.adapter.submit_prepared_load_layer(
                    prepared, 0, prerequisite_handle=43
                )
        for call in self.store.load_data.call_args_list:
            self.assertEqual(
                call.kwargs,
                {"prerequisite_handle": 43, "distribute_backend_load": True},
            )
        self.store.wait.assert_called_once_with(1)
        self.assertEqual(self.total("linker_adapter_load_requests_total"), 2)
        self.assertEqual(self.total("linker_adapter_load_submit_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_load_bytes_total"), 16)

    def test_dump_pages_match_load_pages_while_bytes_cover_every_layer(self):
        transfer = self.fixture.transfer()
        prepared = self.adapter.prepare_load([transfer])
        self.adapter.wait(self.adapter.submit_prepared_load_layer(prepared, 0))
        self.assertEqual(self.total("linker_adapter_load_pages"), 2)
        self.assertEqual(self.total("linker_adapter_load_bytes_total"), 16)

        # Dumping both layers of the same two pages stays two pages, not four.
        self.samples.clear()
        self.adapter.wait(self.adapter.submit_offload([transfer]))
        self.assertEqual(self.total("linker_adapter_dump_pages"), 2)
        self.assertEqual(self.total("linker_adapter_dump_bytes_total"), 32)

    def test_partial_submit_failure_drains_success_and_records_failed_attempt(self):
        self.store.dump_data.side_effect = [1, RuntimeError("submit")]
        with self.assertLogs(adapter_module.logger, "ERROR"):
            with self.assertRaisesRegex(RuntimeError, "submit"):
                self.adapter.submit_offload(
                    [self.fixture.transfer(), self.fixture.transfer()]
                )
        self.store.wait.assert_called_once_with(1)
        self.assertEqual(self.total("linker_adapter_dump_requests_total"), 2)
        self.assertEqual(self.total("linker_adapter_dump_submit_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_dump_bytes_total"), 32)

    def test_wait_failure_does_not_skip_remaining_tasks(self):
        tasks = self.adapter.submit_offload(
            [self.fixture.transfer(), self.fixture.transfer()]
        )
        self.store.wait.side_effect = [RuntimeError("wait"), None]
        with self.assertRaisesRegex(RuntimeError, "wait"):
            self.adapter.wait(tasks)
        self.assertEqual(self.store.wait.call_count, 2)
        self.assertEqual(self.total("linker_adapter_dump_wait_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_dump_bytes_total"), 32)

    def test_check_failure_is_not_overwritten_by_successful_cleanup(self):
        tasks = self.adapter.submit_offload(
            [self.fixture.transfer(), self.fixture.transfer()]
        )
        self.store.check.side_effect = RuntimeError("check")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "check"):
                self.adapter.check(tasks[0])
        self.assertEqual(self.total("linker_dump_check_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_dump_requests_total"), 0)
        self.adapter.wait(tasks)
        self.assertEqual(self.total("linker_adapter_dump_wait_errors_total"), 0)
        self.assertEqual(self.total("linker_adapter_dump_bytes_total"), 32)

    def test_check_and_wait_failures_are_counted_separately(self):
        tasks = self.adapter.submit_offload([self.fixture.transfer()])
        self.store.check.side_effect = RuntimeError("check")
        with self.assertRaisesRegex(RuntimeError, "check"):
            self.adapter.check(tasks[0])
        self.store.wait.side_effect = RuntimeError("wait")
        with self.assertRaisesRegex(RuntimeError, "wait"):
            self.adapter.wait(tasks)
        self.assertEqual(self.total("linker_dump_check_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_dump_wait_errors_total"), 1)
        self.assertEqual(self.total("linker_adapter_dump_bytes_total"), 0)

    def test_operation_queue_and_completion_have_separate_boundaries(self):
        obs = metrics_module.LinkerOperation.begin(True, "offload")
        self.now = 12
        obs.start()
        self.assertEqual(self.total("linker_offload_completed_total"), 0)
        self.now = 17
        obs.finish(False)
        obs.finish(True)
        self.assertEqual(self.total("linker_offload_queue_duration_ms"), 2000)
        self.assertEqual(self.total("linker_offload_duration_ms"), 7000)
        self.assertEqual(self.total("linker_offload_errors_total"), 1)
        self.assertEqual(self.total("linker_offload_completed_total"), 1)

    def lookup_linker(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._dp_rank = obj._attn_dp_rank = obj._tp_rank = 0
        obj.page_size = 4
        obj._metrics_enabled = True
        obj._lookup_owner = True
        obj._lookup_progress = collections.OrderedDict()
        obj._expand = lambda transfers, **kw: transfers
        obj._page_transfers = lambda transfers, **kw: [
            self.fixture.transfer(addresses=None)
        ]
        obj.adapter = types.SimpleNamespace(lookup=Mock(return_value=[2, 4]))
        self.enterContext(
            patch.object(
                linker_module, "PoolName", types.SimpleNamespace(KV="kv"), create=True
            )
        )
        return obj, [types.SimpleNamespace(name="kv", keys=["a", "b", "c", "d"])]

    def test_lookup_sparse_boundaries_resume_and_non_owner(self):
        obj, transfers = self.lookup_linker()
        self.assertEqual(obj.lookup("r", transfers), [2, 4])
        obj.lookup("r", transfers)
        self.assertEqual(self.total("linker_lookup_query_pages_total"), 8)
        self.assertEqual(self.total("linker_lookup_hit_pages_total"), 8)
        self.assertEqual(self.total("linker_lookup_resumed_total"), 1)
        obj._lookup_owner = False
        self.assertEqual(obj.lookup("r", transfers), [1, 2, 3, 4])
        self.assertEqual(self.total("linker_lookup_hit_pages_total"), 8)
        self.assertEqual(obj.adapter.lookup.call_count, 2)
        self.assertEqual(self.total("linker_lookup_skipped_total"), 1)

    def test_lookup_error_records_no_successful_query_or_hit_pages(self):
        obj, transfers = self.lookup_linker()
        obj.adapter.lookup.side_effect = RuntimeError("lookup")
        with self.assertRaisesRegex(RuntimeError, "lookup"):
            obj.lookup("r", transfers)
        self.assertEqual(self.total("linker_lookup_errors_total"), 1)
        self.assertEqual(self.total("linker_lookup_requests_total"), 1)
        self.assertEqual(self.total("linker_lookup_query_pages_total"), 0)
        self.assertNotIn("r", obj._lookup_progress)

    def test_lookup_records_one_batch_and_interface_duration(self):
        obj, transfers = self.lookup_linker()

        def lookup(*args, **kwargs):
            self.now += 0.25
            return [2, 4]

        def record(values):
            self.samples.append(values)
            self.now += 1

        obj.adapter.lookup.side_effect = lookup
        with patch.object(linker_module, "record_metrics", record):
            self.assertEqual(obj.lookup("r", transfers), [2, 4])
        self.assertEqual(self.total("linker_interface_lookup_duration_ms"), 1250)
        self.assertEqual(self.total("linker_lookup_query_pages_total"), 4)
        self.assertEqual(self.total("linker_lookup_hit_pages_total"), 4)
        self.assertEqual(obj._lookup_progress["r"].hit_pages, 4)

    def test_async_lookup_times_execution_without_queue_wait_or_progress(self):
        obj, transfers = self.lookup_linker()
        obj._closed = False
        obj._lookup_thread = Mock(is_alive=lambda: True)
        obj._lookup_queue = queue.Queue()

        def lookup(*args, **kwargs):
            self.now += 0.25
            return [2, 4]

        obj.adapter.lookup.side_effect = lookup
        with patch.object(linker_module, "Future", Future, create=True):
            future = obj.submit_lookup("r", transfers)
        self.now += 10
        obj._lookup_queue.put(None)
        obj._lookup_worker()

        self.assertEqual(future.result(timeout=0), [2, 4])
        self.assertEqual(self.total("linker_interface_lookup_duration_ms"), 250)
        self.assertNotIn("r", obj._lookup_progress)

    def test_disabled_lookup_preserves_result_without_clock_or_samples(self):
        obj, transfers = self.lookup_linker()
        obj._metrics_enabled = False
        with patch.object(
            linker_module.time, "perf_counter", side_effect=AssertionError("clock")
        ):
            self.assertEqual(obj.lookup("r", transfers), [2, 4])
            obj.adapter.lookup.side_effect = RuntimeError("lookup")
            with self.assertRaisesRegex(RuntimeError, "lookup"):
                obj.lookup("failed", transfers)
        self.assertNotIn("failed", obj._lookup_progress)

    def test_resume_fallback_records_actual_probe(self):
        self.store.lookup_on_prefix = Mock(side_effect=[-1, 1])
        result = self.adapter.lookup(
            [self.fixture.transfer(addresses=None)],
            ["a", "b", "c"],
            resume_from_pages=3,
        )
        self.assertEqual(result, [1, 2])
        self.assertEqual(self.total("linker_lookup_fallback_total"), 1)

    def test_load_worker_counts_failure_and_drains_prefetched_tasks(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._dp_rank = obj._attn_dp_rank = obj._tp_rank = 0
        obj.page_size = 4
        obj._metrics_enabled, obj._tp_rank = True, 0
        obj._requires_load_finish = False
        obj._load_queue, obj._completed_loads = queue.Queue(), queue.Queue()
        obj._page_transfers = lambda *a, **kw: [self.fixture.transfer()]
        obj.num_layers = 3
        self.store.check.return_value = False
        obj.layer_done_counter = types.SimpleNamespace(complete=Mock(), fail=Mock())
        obj.adapter = self.adapter
        self.store.wait.side_effect = [RuntimeError("load"), None]
        observation = metrics_module.LinkerOperation.begin(True, "load")
        obj._load_queue.put(
            (
                1,
                {"rid": []},
                [types.SimpleNamespace(synchronize=lambda: None)],
                observation,
            )
        )
        obj._load_queue.put(None)
        with self.assertLogs(linker_module.logger, "ERROR"):
            obj._load_worker()
        self.assertEqual(self.store.wait.call_count, 2)
        self.assertEqual(self.total("linker_load_errors_total"), 1)
        self.assertEqual(self.total("linker_load_completed_total"), 1)
        self.assertEqual(obj._load_queue.unfinished_tasks, 0)

    def test_config_overrides_and_disabled_default_adapter(self):
        document = {
            "enable_metrics": True,
            "metrics_config_path": "old.yaml",
            "ucm_connectors": [
                {
                    "ucm_connector_name": "test",
                    "ucm_connector_config": {},
                }
            ],
        }
        self.enterContext(patch.object(adapter_module, "yaml", yaml, create=True))
        self.enterContext(
            patch.object(
                Path,
                "open",
                unittest.mock.mock_open(read_data=yaml.safe_dump(document)),
            )
        )
        adapter = adapter_module.UcmDirectStoreAdapter.from_config(
            {
                "UCM_CONFIG_FILE": "config.yaml",
                "enable_metrics": False,
                "metrics_config_path": "new.yaml",
            },
            {},
        )
        self.assertEqual(
            adapter.launch_config,
            {"enable_metrics": False, "metrics_config_path": "new.yaml"},
        )
        self.assertFalse(adapter.metrics_enabled)
        self.assertNotIn("enable_metrics", adapter._store_config)

    def test_linker_logger_identity_config_and_disable(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.page_size = 4
        obj._dp_rank, obj._attn_dp_rank, obj._tp_rank = 5, 3, 1
        obj.adapter = types.SimpleNamespace(
            launch_config={"metrics_config_path": "file.yaml"}
        )
        params = types.SimpleNamespace(enable_metrics=True, pp_rank=2, attn_cp_rank=0)
        parallel = types.SimpleNamespace(
            enable_dp_attention=True,
            attn_dp_rank=3,
            attn_tp_rank=0,
            tp_rank=1,
            pp_rank=0,
        )
        self.enterContext(
            patch.object(
                linker_module,
                "get_model",
                lambda: types.SimpleNamespace(model_path="model"),
                create=True,
            )
        )
        self.enterContext(
            patch.object(linker_module, "get_parallel", lambda: parallel, create=True)
        )
        factory = self.enterContext(
            patch.object(
                linker_module,
                "create_metrics_logger",
                return_value=types.SimpleNamespace(config={"counter": []}),
            )
        )
        # Without attention DP every worker keeps its own rank instead of 0.
        for attention, dp_rank in ((True, 3), (False, 5)):
            with self.subTest(enable_dp_attention=attention):
                parallel.enable_dp_attention = attention
                obj._init_metrics(params, {"metrics_config_path": "override.yaml"})
                self.assertEqual(
                    factory.call_args.kwargs["rank_labels"]["dp_rank"], dp_rank
                )
        self.assertTrue(obj.adapter.metrics_enabled)
        self.assertEqual(
            factory.call_args.kwargs["launch_config"]["metrics_config_path"],
            "override.yaml",
        )
        factory.return_value = None
        params.enable_metrics = False
        obj._init_metrics(params, {})
        self.assertFalse(obj.adapter.metrics_enabled)

    def test_shutdown_stops_poller_before_final_export(self):
        events = []
        dispatcher = types.SimpleNamespace(
            drain_to_consumers=lambda: events.append("drain"),
            get_stats_and_clear=lambda name: ({"last": 1}, {}, {}),
        )
        logger = types.SimpleNamespace(
            shutdown=lambda: events.append("stop"),
            metrics_dispatcher=dispatcher,
            update_stats=lambda *stats: events.append(stats[0]),
        )
        metrics_module.shutdown_metrics_logger(logger)
        self.assertEqual(events, ["stop", "drain", {"last": 1}])

    def test_registration_precedes_store_setup_and_failure_closes_logger(self):
        events = []
        group = types.SimpleNamespace(entry_map={}, num_layers=0, rank_replicated=False)
        parallel = types.SimpleNamespace(
            tp_size=1, dp_rank=0, attn_dp_rank=0, tp_rank=0, pp_rank=0
        )
        params = types.SimpleNamespace(
            page_size=4,
            token_to_kv_pool_allocator=types.SimpleNamespace(
                get_kvcache=lambda: object()
            ),
            attn_tp_cache_group=None,
            tp_cache_group=None,
            attn_cp_size=1,
            attn_cp_rank=0,
            pp_rank=0,
            enable_metrics=True,
        )
        logger = types.SimpleNamespace(config={"counter": []})

        def create(**kwargs):
            events.append("logger")
            return logger

        def register(pools):
            events.append("store")
            raise RuntimeError("Store setup failed")

        adapter = types.SimpleNamespace(
            launch_config={},
            register_device_pools=register,
            close=lambda: events.append("store.close"),
        )
        for name, value in {
            "get_parallel": lambda: parallel,
            "get_model": lambda: types.SimpleNamespace(model_path="model"),
            "resolve_hybrid_device_pool_group": lambda **kwargs: group,
            "torch": types.SimpleNamespace(
                distributed=types.SimpleNamespace(is_available=lambda: False)
            ),
            "Queue": queue.Queue,
            "OrderedDict": collections.OrderedDict,
            "create_metrics_logger": create,
            "shutdown_metrics_logger": lambda instance: events.append("logger.close"),
        }.items():
            self.enterContext(patch.object(linker_module, name, value, create=True))
        cls = linker_module.UcmDirectLinker
        self.enterContext(patch.object(cls, "_build_pool_bundles", return_value=()))
        self.enterContext(
            patch.object(cls, "_build_layer_pointer_layouts", return_value={})
        )
        self.enterContext(patch.object(cls, "_log_pool_topology"))
        with self.assertLogs(linker_module.logger, "ERROR"):
            with self.assertRaisesRegex(RuntimeError, "Store setup failed"):
                cls(None, params, components=[], adapter=adapter)
        self.assertEqual(events, ["logger", "store", "store.close", "logger.close"])

    def test_non_owner_offload_and_pending_cancel_never_create_io_samples(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._dp_rank = obj._attn_dp_rank = obj._tp_rank = 0
        obj.page_size = 4
        obj._metrics_enabled = True
        obj._partition_offload = lambda transfers: []
        obj._offload_queue = queue.Queue()
        obj._offload_results = queue.Queue()
        obj._expand = lambda transfers, **kwargs: transfers
        obj._freeze_gc_once = lambda: None
        obj._pending_loads, obj._lookup_progress = {}, {}
        self.assertTrue(obj.offload([object()]))
        self.assertEqual(obj._offload_queue.get_nowait(), ([], [], None))
        self.assertEqual(obj.num_completed_offloads(), 0)
        self.assertTrue(obj.load("request", [object()]))
        self.assertTrue(obj.cancel_queued_load("request"))
        self.assertFalse(obj.cancel_queued_load("request"))
        self.assertEqual(self.total("linker_offload_skipped_total"), 1)
        self.assertEqual(self.total("linker_load_cancelled_requests_total"), 1)
        self.assertFalse(
            any(
                key.startswith("linker_adapter_")
                for sample in self.samples
                for key in sample
            )
        )


class HiCacheMetricsTest(unittest.TestCase):
    """HiCache Store I/O samples from measure_io() and the prefetch wait hook."""

    def setUp(self):
        self.now = 10.0
        self.samples = []
        self.enterContext(
            patch.object(
                metrics_module,
                "time",
                types.SimpleNamespace(perf_counter=lambda: self.now),
            )
        )
        shared = types.ModuleType("ucm.shared.metrics")
        shared.ucmmetrics = types.SimpleNamespace(update_stats=self.samples.append)
        self.enterContext(patch.dict(sys.modules, {"ucm.shared.metrics": shared}))

    def measure_io(self, **changes):
        options = {
            "enabled": True,
            "is_set": False,
            "pages": 2,
            "byte_count": lambda: 1024,
        }
        return metrics_module.measure_io(**{**options, **changes})

    def test_measure_io_records_one_successful_transfer(self):
        for is_set, prefix in ((False, "hicache_load"), (True, "hicache_dump")):
            with self.subTest(is_set=is_set):
                self.samples.clear()
                with self.measure_io(is_set=is_set) as io:
                    self.now += 0.5
                    io.submitted = True
                self.assertEqual(
                    self.samples,
                    [
                        {
                            f"{prefix}_requests_total": 1,
                            f"{prefix}_duration_ms": 500,
                            f"{prefix}_bytes_total": 1024,
                            f"{prefix}_pages": 2,
                            f"{prefix}_bandwidth_gbps": 2.048e-06,
                        }
                    ],
                )

    def test_measure_io_counts_failures_without_successful_bytes(self):
        for submitted in (False, True):
            with self.subTest(submitted=submitted):
                self.samples.clear()
                with self.assertRaisesRegex(RuntimeError, "Store failed"):
                    with self.measure_io() as io:
                        self.now += 0.25
                        io.submitted = submitted
                        raise RuntimeError("Store failed")
                phase = "wait" if submitted else "submit"
                self.assertEqual(
                    self.samples,
                    [
                        {
                            "hicache_load_requests_total": 1,
                            "hicache_load_duration_ms": 250,
                            f"hicache_load_{phase}_errors_total": 1,
                        }
                    ],
                )
        # batch_get_v1() catches wait errors itself and only flags the observation.
        self.samples.clear()
        with self.measure_io() as io:
            io.submitted = True
            io.failed = True
        self.assertEqual(
            self.samples,
            [
                {
                    "hicache_load_requests_total": 1,
                    "hicache_load_duration_ms": 0,
                    "hicache_load_wait_errors_total": 1,
                }
            ],
        )

    def test_disabled_measure_io_reads_no_clock_and_records_nothing(self):
        clock = types.SimpleNamespace(
            perf_counter=Mock(side_effect=AssertionError("clock"))
        )
        with patch.object(metrics_module, "time", clock):
            for enabled, pages in ((False, 2), (True, 0)):
                with self.subTest(enabled=enabled, pages=pages):
                    with self.measure_io(enabled=enabled, pages=pages) as io:
                        io.submitted = True
                    with self.assertRaisesRegex(RuntimeError, "Store failed"):
                        with self.measure_io(enabled=enabled, pages=pages):
                            raise RuntimeError("Store failed")
        self.assertEqual(self.samples, [])

    def test_measure_io_keeps_store_result_when_byte_count_is_unusable(self):
        for byte_count in (Mock(side_effect=ValueError("size")), lambda: -1):
            with self.subTest(byte_count=byte_count):
                self.samples.clear()
                with self.assertLogs(metrics_module.logger, "WARNING") as logs:
                    with self.measure_io(byte_count=byte_count) as io:
                        io.submitted = True
                self.assertEqual(self.samples, [])
                self.assertIn(
                    "Failed to record HiCache Store I/O metrics", logs.output[0]
                )

    def prefetch_stats_class(self):
        class SchedulerReqTimeStats:
            """Stand-in for SGLang's per-request scheduler timing record."""

            def __init__(self):
                self.forward_entry_time = 0.0
                self.storage_prefetch_wait_s = 0.0
                self._storage_prefetch_wait = types.SimpleNamespace(running=False)

            def set_forward_entry_time(self):
                self.forward_entry_time = 7.0

        names = ("sglang", "sglang.srt", "sglang.srt.observability")
        modules = {name: types.ModuleType(name) for name in names}
        stats = types.ModuleType("sglang.srt.observability.req_time_stats")
        stats.SchedulerReqTimeStats = SchedulerReqTimeStats
        modules[stats.__name__] = stats
        self.enterContext(patch.dict(sys.modules, modules))
        return SchedulerReqTimeStats

    def test_prefetch_wait_is_recorded_once_on_the_first_forward(self):
        stats_class = self.prefetch_stats_class()
        logger = types.SimpleNamespace()
        self.enterContext(
            patch.object(metrics_module, "_active_metrics_logger", logger)
        )
        for _ in range(2):
            metrics_module.enable_hicache_prefetch_wait_metrics(logger)
        for wait, running, expected in (
            (0.25, False, 1),
            (0.0, False, 0),
            (None, False, 0),
            (0.25, True, 0),
        ):
            with self.subTest(wait=wait, running=running):
                self.samples.clear()
                stats = stats_class()
                stats.storage_prefetch_wait_s = wait
                stats._storage_prefetch_wait.running = running
                stats.set_forward_entry_time()
                # A later forward of the same request is not its first.
                stats.set_forward_entry_time()
                sample = {"hicache_storage_prefetch_wait_seconds": 0.25}
                self.assertEqual(self.samples, [sample] * expected)
                self.assertEqual(stats.forward_entry_time, 7.0)
        # Nothing is sampled once the logger is gone, for example after close().
        self.samples.clear()
        with patch.object(metrics_module, "_active_metrics_logger", None):
            stats = stats_class()
            stats.storage_prefetch_wait_s = 0.25
            stats.set_forward_entry_time()
        self.assertEqual(self.samples, [])

    def test_prefetch_wait_hook_is_skipped_without_sglang_timing(self):
        name = "sglang.srt.observability.req_time_stats"
        without_class = types.ModuleType(name)
        for module in (None, without_class):
            with self.subTest(module=module):
                logger = types.SimpleNamespace()
                with patch.dict(sys.modules, {name: module}):
                    with self.assertLogs(metrics_module.logger, "DEBUG") as logs:
                        metrics_module.enable_hicache_prefetch_wait_metrics(logger)
                self.assertFalse(hasattr(logger, "hicache_prefetch_wait_enabled"))
                self.assertIn("prefetch timing unavailable", logs.output[0])


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        definitions = runpy.run_path(str(ROOT / "ucm/default_metrics_config.py"))
        get_config = definitions["get_default_sglang_metrics_config"]
        cls.configs = {name: get_config(name) for name in ("linker", "hicache")}

    def test_dashboard_metric_names_and_panel_ids(self):
        root = ROOT / "examples/metrics"
        config = self.configs["linker"]
        names = {
            item["name"]
            for kind in ("counter", "gauge", "histogram")
            for item in config[kind]
        }
        for item in config["histogram"]:
            names.update(
                item["name"] + suffix for suffix in ("_sum", "_count", "_bucket")
            )
        board = json.loads((root / "grafana_linker.json").read_text(encoding="utf-8"))
        variables = {item["name"]: item for item in board["templating"]["list"]}
        for name in ("job", "model_name", "instance"):
            variable = variables[name]
            self.assertEqual(variable["query"]["query"], variable["definition"])
        view = variables["perWorker"]
        self.assertEqual(view["current"]["text"], "Aggregated")
        self.assertEqual(
            view["options"][1]["value"], "instance, dp_rank, pp_rank, tp_rank"
        )
        ids = [panel["id"] for panel in board["panels"]]
        self.assertEqual(len(ids), len(set(ids)))
        import re

        queried = set()
        for panel in board["panels"]:
            for target in panel.get("targets", []):
                expr = target["expr"]
                if panel["id"] != 24:
                    self.assertNotIn("or vector(0)", expr)
                if not panel["title"].startswith("Failure"):
                    self.assertIn("${perWorker:raw}", expr)
                for name in re.findall(r'ucm:(\w+)(?=[{|"])', expr):
                    self.assertIn(name, names)
                    queried.add(name)
                self.assertNotIn("${ucm_prefix}", expr)
        self.assertIn("linker_adapter_load_bytes_total", queried)
        self.assertIn("linker_adapter_dump_bytes_total", queried)
        self.assertIn("linker_load_layer_duration_ms_bucket", queried)
        self.assertIn("linker_load_duration_ms_bucket", queried)
        self.assertIn("linker_offload_duration_ms_bucket", queried)
        self.assertFalse(list(root.glob("sglang*.json")))

    def test_failure_panels_label_each_counter_before_combining(self):
        import re

        root = ROOT / "examples/metrics"
        for dashboard, config in self.configs.items():
            errors = sorted(
                item["name"]
                for item in config["counter"]
                if item["name"].startswith(f"{dashboard}_")
                and item["name"].endswith("_errors_total")
            )
            board = json.loads(
                (root / f"grafana_{dashboard}.json").read_text(encoding="utf-8")
            )
            panels = {panel["title"]: panel for panel in board["panels"]}
            trend_title = (
                "Failure Count Over Time"
                if dashboard == "hicache"
                else "Failure Events Over Time"
            )
            titles = ("Failure Counts by Type", "Failure Ratio by Type", trend_title)
            for title in titles:
                with self.subTest(dashboard=dashboard, panel=title):
                    panel = panels[title]
                    expr = panel["targets"][0]["expr"]
                    if title == trend_title:
                        window = "$__rate_interval"
                        prefix, suffix = "sum(\n  ", "\n) or vector(0)"
                    else:
                        window = "$__range"
                        prefix, suffix = "sort_desc(\n  ", "\n)"
                    self.assertTrue(expr.startswith(prefix) and expr.endswith(suffix))
                    branches = expr[len(prefix) : -len(suffix)].split(" or\n  ")
                    counters = []
                    for branch in branches:
                        match = re.fullmatch(
                            r"label_replace\(sum\(increase\(ucm:(\w+)\{([^}]+)\}"
                            r'\[([^\]]+)\]\)\), "failure_type", "\1", "failure_type", "\^\$"\)',
                            branch,
                        )
                        self.assertIsNotNone(match, branch)
                        counter, filters, actual_window = match.groups()
                        counters.append(counter)
                        self.assertEqual(actual_window, window)
                        labels = ("job", "instance", "model_name")
                        for label in labels:
                            self.assertIn(f'{label}=~"${label}"', filters.split(","))
                    self.assertEqual(sorted(counters), errors)


# Prometheus selects its storage mode at import time, so export in a fresh child.
BOOTSTRAP = r"""
import logging, os, sys, time, types
from pathlib import Path
import yaml

def module(name, **attrs):
    result = types.ModuleType(name)
    result.__dict__.update(attrs)
    sys.modules[name] = result

module("ucm", __path__=[str(Path.cwd() / "ucm")])
module("ucm.shared", __path__=[str(Path.cwd() / "ucm/shared")])
module("ucm.logger", init_logger=logging.getLogger)
snapshot = ({}, {}, {})
registered, events = [], []
drains = 0
def drain():
    global snapshot, drains
    result, snapshot = snapshot, ({}, {}, {})
    drains += 1
    return result
module("ucm.shared.metrics", ucmmetrics=types.SimpleNamespace(
    set_up=lambda: None, create_stats=lambda *a: registered.append(a),
    get_all_stats_and_clear=drain))
module("torch")
for name in ("sglang", "sglang.srt", "sglang.srt.distributed"):
    module(name, __path__=[])
module("sglang.srt.distributed.parallel_state",
       get_tensor_model_parallel_rank=lambda: 0,
       get_world_group=lambda: types.SimpleNamespace(local_rank=0))
class Store:
    def close(self):
        events.append("store.close")
def create(*args):
    events.append("store.create")
    return Store()
module("ucm.store.factory_v1", UcmConnectorFactoryV1=types.SimpleNamespace(create_connector=create))

config = {"log_interval": 0.02,
    "consumers": {"multiproc": True, "vllm_connector": False},
    "counter": [{"name": "posix_s2h_bytes_total"}],
    "gauge": [{"name": "posix_store_used_bytes", "multiprocess_mode": "livemostrecent"}],
    "histogram": [{"name": "posix_load_task_duration_ms", "buckets": [1, 10]}]}
config_path = Path(sys.argv[1]) / "metrics.yaml"
def write_config():
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
write_config()
launch = {"metrics_config_path": str(config_path), "ucm_connector_name": "FakeStore",
          "ucm_connector_config": {"storage_backends": "/tmp/fake-store"}}
def scrape():
    from prometheus_client import CollectorRegistry, generate_latest, multiprocess
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    return generate_latest(registry).decode()
def value(name, **labels):
    from prometheus_client.parser import text_string_to_metric_families
    matches = [s.value for f in text_string_to_metric_families(scrape()) for s in f.samples
               if s.name == name and all(s.labels.get(k) == v for k, v in labels.items())]
    assert len(matches) == 1, (name, labels, matches)
    return matches[0]
"""


def run_export_child(tmp_path, code, *, multiprocess=True):
    env = os.environ.copy()
    env.pop("prometheus_multiproc_dir", None)
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    if multiprocess:
        env["PROMETHEUS_MULTIPROC_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", BOOTSTRAP + "\n" + textwrap.dedent(code), str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


IO_BOOTSTRAP = r"""
import bisect, threading
from ucm.integration.sglang import metrics as io_metrics
from ucm.shared.metrics import ucmmetrics

from ucm.default_metrics_config import get_default_sglang_metrics_config

config = get_default_sglang_metrics_config("linker")
assert config["consumers"] == {"multiproc": True, "vllm_connector": False}
config["log_interval"] = 0.01
write_config()
lock = threading.Lock()
observations = []
defs = {m["name"]: (typ, m) for typ in ("counter", "gauge", "histogram") for m in config[typ]}
def update(values):
    with lock:
        observations.append(dict(values))
        for name, v in values.items():
            typ, definition = defs[name]
            if typ == "counter":
                snapshot[0][name] = snapshot[0].get(name, 0) + v
            elif typ == "histogram":
                bounds = definition["buckets"] + [float("inf")]
                counts, total = snapshot[2].get(name, ([0] * len(bounds), 0))
                counts[bisect.bisect_left(bounds, v)] += 1
                snapshot[2][name] = (counts, total + v)
def io_drain():
    with lock:
        return drain()
ucmmetrics.update_stats = update
ucmmetrics.get_all_stats_and_clear = io_drain

class IoStore(Store):
    phase = None
    def load_data(self, *args):
        if self.phase == "submit":
            raise RuntimeError("submit failed")
        return object()
    dump_data = load_data
    def wait(self, task):
        if self.phase == "wait":
            raise RuntimeError("wait failed")
store = IoStore()
"""


def test_linker_async_adapter_exports_through_shared_multiprocess_registry(tmp_path):
    run_export_child(
        tmp_path,
        IO_BOOTSTRAP
        + r"""
import numpy as np
module("ucm.store.ucmstore_v1", Task=object, UcmKVStoreBaseV1=object)
from ucm.integration.sglang.ucm_direct_store_adapter import UcmDirectStoreAdapter, UcmLayerTransfer

metrics_logger = io_metrics.create_metrics_logger(
    enabled=True, model_name="linker-model",
    rank_labels={"dp_rank": 1, "tp_rank": 2, "pp_rank": 3},
    launch_config=launch)
adapter = UcmDirectStoreAdapter(connector_name="test", module_path=None, store_config={}, identity={})
adapter.metrics_enabled = True
adapter._ensure_store_schema = lambda *a, **kw: store
transfer = UcmLayerTransfer(
    store_group="kv", source_pool="kv", pools=("kv",), layers=(0, 1),
    shard_size=8, tensor_size_list=(8,), page_keys=("a", "b"),
    addresses=np.array([[[100],[108]],[[200],[208]]], dtype=np.uint64),
    fragments=((8,0),(8,0)))
operation = io_metrics.LinkerOperation.begin(True, "offload")
operation.start()
tasks = adapter.submit_offload([transfer])
adapter.wait(tasks)
operation.finish(True)
io_metrics.record_metrics({"linker_load_layer_duration_ms": 12.5})
io_metrics.shutdown_metrics_logger(metrics_logger)
assert not metrics_logger.thread.is_alive()
labels = {"model_name": "linker-model", "dp_rank": "1", "tp_rank": "2", "pp_rank": "3"}
assert value("ucm:linker_adapter_dump_requests_total", **labels) == 1
assert value("ucm:linker_adapter_dump_bytes_total", **labels) == 32
assert value("ucm:linker_adapter_dump_pages_sum", **labels) == 2
assert value("ucm:linker_offload_completed_total", **labels) == 1
assert value("ucm:linker_offload_duration_ms_count", **labels) == 1
assert value("ucm:linker_adapter_interface_submit_offload_duration_ms_count", **labels) == 1
assert "ucm:linker_adapter_interface_wait_duration_ms_count" not in scrape()
assert value("ucm:linker_load_layer_duration_ms_sum", **labels) == 12.5
assert "worker_id=" not in scrape()
assert "sglang:prefetch_pgs" not in scrape()
""",
    )


if __name__ == "__main__":
    unittest.main()
