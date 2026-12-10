"""Exercise the real linker executors with a controllable Store, without GPUs."""

import hashlib
import importlib.util
import logging
import sys
import types
import unittest
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock
from unittest.mock import Mock, patch


def load_linker(*, mamba=False):
    names = [
        "torch",
        "torch.distributed",
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.hybrid_cache",
        "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler",
        "sglang.srt.mem_cache.unified_cache",
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker",
        "sglang.srt.runtime_context",
        "v2_offload_test",
        "v2_offload_test.device_layout",
        "v2_offload_test.store",
        "sglang.srt.utils",
        "sglang.srt.mem_cache.hicache_storage",
    ]
    modules = {name: types.ModuleType(name) for name in names}
    modules["ucm.logger"] = types.SimpleNamespace(init_logger=logging.getLogger)
    modules["torch"].distributed = modules["torch.distributed"]
    modules["torch.distributed"].is_initialized = lambda: False
    modules["torch.distributed"].barrier = Mock()
    device_module = Mock()
    modules["sglang.srt.utils"].get_device_module = lambda: device_module
    group = types.SimpleNamespace(rank_replicated=False)
    modules[names[6]].resolve_hybrid_device_pool_group = lambda **kwargs: group
    class Counter(Mock):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.consumer_index = 2

        def wait_until(self, threshold):
            pass

        def reset(self):
            pass

        def finish(self, index):
            return True

    modules[names[8]].LayerWiseLoadCounter = Counter
    modules[names[8]].UnifiedCacheLinker = object
    modules[names[9]].get_model = lambda: types.SimpleNamespace(model_path="test")
    modules[names[9]].get_parallel = lambda: types.SimpleNamespace(
        dp_rank=None, attn_dp_rank=0
    )
    layout = Mock(
        num_layers=1,
        identity="test-layout",
        section_sizes={"FA": 8192},
        device_id=3,
        has_shared_shards=False,
    )
    modules[names[-1]].PoolName = types.SimpleNamespace(MAMBA="mamba")
    layout.entries = (types.SimpleNamespace(name="mamba"),) if mamba else ()
    layout.expand.side_effect = lambda transfers, **kwargs: (
        [(layout, transfers)] if transfers else []
    )
    layout.block_ids.return_value = (b"x" * 16,)
    layout.prepare.return_value = types.SimpleNamespace(
        keys=("page",), payloads=lambda: [object()]
    )
    modules["v2_offload_test.device_layout"].DeviceLayout = (
        lambda *args, **kwargs: layout
    )
    modules["v2_offload_test.device_layout"].fingerprint = lambda _: "a" * 64
    modules["ucm.integration.sglang.patch.offload_commit"] = types.SimpleNamespace(
        install_put_commit_hook=lambda linker_type: None
    )
    modules["v2_offload_test.store"].create_store = (
        lambda config, **kwargs: (config["store"], config["store"])
    )
    modules["v2_offload_test.store"].pack_load_arrays = lambda arrays: (arrays,)
    modules["v2_offload_test.store"].pack_dump_payloads = lambda payloads: (payloads,)
    modules["v2_offload_test.store"].IoContext = (
        lambda: types.SimpleNamespace(prerequisite_handle=0)
    )
    path = Path(__file__).resolve().parents[1] / "ucm/integration/sglang/v2/linker.py"
    spec = importlib.util.spec_from_file_location("v2_offload_test.linker", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class Store:
    def __init__(self):
        self.submissions = Queue()
        self.completions = Queue()
        self.receipts = Queue()
        self.lock = Lock()
        self.batches = deque()
        self.commits = []
        self.put_tokens = []
        self.active = set()
        self.rejected = set()
        self.prepare_error = False
        self.receipt_error = False
        self.auto_finish = False

    def close(self):
        pass

    def lookup(self, keys):
        return [True], False

    def lookup_on_prefix(self, keys):
        return 0, False

    def call(self, method, *args):
        return getattr(self, method)(*args)

    def prepare_load(self, keys):
        pass

    def finish_load(self, keys, success):
        pass

    def prepare_dump(self, keys, batch_id):
        self.put_tokens.extend(
            (keys[i : i + 16], batch_id) for i in range(0, len(keys), 16)
        )

    def finish_dump(self, keys, success, batch_id):
        for i in range(0, len(keys), 16):
            self.put_tokens.remove((keys[i : i + 16], batch_id))
        self.commits.append(((keys, batch_id), success))

    def dump(self, job_id, keys, payloads, *, prerequisite_handle):
        self._submit("put", job_id, None)

    def load(self, job_id, keys, arrays, *, prerequisite_handle=0):
        self._submit("get", job_id, None)

    def add_plan(self, plan):
        with self.lock:
            self.batches.append(plan)

    def prepare_offload(self):
        if self.prepare_error:
            raise RuntimeError("prepare failed")
        with self.lock:
            return self.batches.popleft() if self.batches else b""

    def offload(self, job_id, plan):
        if plan in self.rejected:
            raise RuntimeError("not accepted")
        self._submit("disk", job_id, plan)

    def _submit(self, kind, job_id, plan):
        with self.lock:
            self.active.add(job_id)
        self.submissions.put((kind, job_id, plan))

    def finish(self, job_id, success=True):
        self.completions.put((job_id, success))

    def get_finished(self):
        results = []
        with self.lock:
            if self.auto_finish:
                results = [
                    (job_id, True)
                    for job_id in self.active
                ]
                self.active.clear()
                return results
            while True:
                try:
                    result = self.completions.get_nowait()
                except Empty:
                    break
                self.active.remove(result[0])
                results.append(result)
        return results

    def finish_offload(self, plan, success):
        if self.receipt_error:
            raise RuntimeError("receipt failed")
        self.receipts.put(plan)


@dataclass
class PartitionTransfer:
    name: str
    keys: list
    host_indices: object
    hit_policy: str = "all_pages"


class PartitionIndices:
    """Minimal list-like stand-in for a flattened device index tensor."""

    def __init__(self, values):
        self.values = list(values)

    def reshape(self, *shape):
        del shape
        return self

    def __getitem__(self, item):
        return self.values[item]


class OffloadTest(unittest.TestCase):
    def setUp(self):
        self.module = load_linker()
        self.store = Store()
        params = types.SimpleNamespace(
            page_size=1,
            token_to_kv_pool_allocator=Mock(),
            attn_tp_cache_group=None,
            tp_cache_group=None,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            req_to_token_pool=Mock(),
        )
        self.params = params
        self.linker = self.module.UcmDirectLinker(
            None, params, components=(), extra_config={"store": self.store}
        )
        self.linker.record_transfer_ready = lambda: types.SimpleNamespace(
            events=[types.SimpleNamespace(synchronize=lambda: None)]
        )
        self.addCleanup(self.cleanup)

    def test_counter_aggregates_short_waits_once_per_batch(self):
        counter = self.module._MeasuredLayerWiseLoadCounter(3)
        with (
            patch.object(self.module, "perf_counter", side_effect=[1, 1.01, 2, 2.01, 3, 3.01]),
            patch.object(self.module.LayerWiseLoadCounter, "wait_until") as wait,
            patch.object(self.module.logger, "info") as info,
        ):
            counter.wait_until(0)
            counter.wait_until(1)
            info.assert_not_called()
            counter.wait_until(2)
            counter.finish(2)
        self.assertEqual(wait.call_count, 3)
        info.assert_called_once()
        self.assertEqual(info.call_args.args[1:3], (2, 3))
        self.assertAlmostEqual(info.call_args.args[3], 30.0)
        self.assertAlmostEqual(info.call_args.args[4], 10.0)

    def test_counter_does_not_log_fast_wait(self):
        with (
            patch.object(self.module, "perf_counter", side_effect=[1.0, 1.001]),
            patch.object(self.module.logger, "info") as info,
        ):
            self.linker.layer_done_counter.wait_until(0)
        info.assert_not_called()

    def test_load_summary_separates_queue_and_event_time(self):
        clock = [100, 100, 100.005, 100.005, 100.006,
                 100.006, 100.006, 100.006, 100.010, 100.010]
        event = types.SimpleNamespace(synchronize=lambda: None)
        with (
            patch.object(self.module, "perf_counter", side_effect=clock),
            patch.object(self.module.logger, "info") as info,
            patch.object(self.linker, "_load_layers"),
        ):
            self.assertTrue(self.linker._load_worker(0, {}, [event], queued_at=99))
        values = info.call_args.args
        self.assertAlmostEqual(values[3], 1010.0)
        self.assertAlmostEqual(values[4], 1000.0)
        self.assertAlmostEqual(values[5], 5.0)

    def test_load_metrics_count_bytes_and_publish_only_after_completion(self):
        metrics = dict(payload_ms=0.0, payload_cpu_ms=0.0,
                       addr_ms=0.0, blob_pack_ms=0.0, worker_submit_ms=0.0, native_timed_jobs=0,
                       io_queue_ms=0.0, submit_ms=0.0,
                       job_latency_sum_ms=0.0, publish_lag_ms=0.0,
                       bytes=0, segments=0, jobs=0)
        pages = types.SimpleNamespace(
            payload_arrays=lambda layer, timings=None: ([[1, 2], [3, 4]], [16, 32], [0, 16])
        )
        self.linker.layer_done_counter.complete = Mock()
        with ThreadPoolExecutor(max_workers=1) as executor:
            loading = executor.submit(self.linker._load_layers, 0,
                                      [(pages, b"x" * 16)], self.module.IoContext(), metrics)
            job_id, _ = self.next_job("get")
            self.linker.layer_done_counter.complete.assert_not_called()
            self.store.finish(job_id)
            loading.result(timeout=2)
        self.linker.layer_done_counter.complete.assert_called_once_with(0, 0)
        self.assertEqual(metrics["bytes"], 96)
        self.assertEqual(metrics["segments"], 4)
        self.assertEqual(metrics["jobs"], 1)
        self.assertGreaterEqual(metrics["job_latency_sum_ms"], metrics["submit_ms"])
        self.assertGreaterEqual(metrics["publish_lag_ms"], 0)

    def test_load_completion_measurement_uses_observed_time(self):
        result = Future()
        result.load_metrics = {"job_latency_sum_ms": 0.0}
        result.submitted_at = 10.0
        with patch.object(self.module, "perf_counter", return_value=10.025):
            self.linker._measure_load_completion(result)
        self.assertAlmostEqual(result.load_metrics["job_latency_sum_ms"], 25.0)
        self.assertFalse(result.done())

    def test_load_arrays_bypass_objects_and_wait_for_completion(self):
        metrics = dict(payload_ms=0.0, payload_cpu_ms=0.0,
                       addr_ms=0.0, blob_pack_ms=0.0, worker_submit_ms=0.0, native_timed_jobs=0,
                       io_queue_ms=0.0, submit_ms=0.0,
                       job_latency_sum_ms=0.0, publish_lag_ms=0.0,
                       bytes=0, segments=0, jobs=0)
        arrays = ([[100, 200], [300, 400]], [16, 32], [0, 64])
        pages = types.SimpleNamespace(
            payload_arrays=Mock(return_value=arrays),
            payloads=Mock(side_effect=AssertionError("object path used")),
        )
        self.store.load = Mock(side_effect=self.store.load)
        token, context = b"x" * 16, self.module.IoContext()
        context.prerequisite_handle = 123
        self.linker.layer_done_counter.complete = Mock()
        with ThreadPoolExecutor(max_workers=1) as executor:
            loading = executor.submit(self.linker._load_layers, 0,
                                      [(pages, token)], context, metrics)
            job_id, _ = self.next_job("get")
            self.linker.layer_done_counter.complete.assert_not_called()
            self.store.finish(job_id)
            self.assertIsNone(loading.result(timeout=2))
        self.store.load.assert_called_once_with(job_id, token, arrays, prerequisite_handle=123)
        pages.payloads.assert_not_called()
        self.linker.layer_done_counter.complete.assert_called_once_with(0, 0)
        self.assertEqual(metrics["bytes"], 96)
        self.assertEqual(metrics["segments"], 4)

    def test_mamba_pool_uses_the_linkers_layer_counter(self):
        self.params.req_to_token_pool.register_layer_transfer_counter.assert_not_called()
        module = load_linker(mamba=True)
        linker = module.UcmDirectLinker(
            None, self.params, components=(), extra_config={"store": self.store}
        )
        self.addCleanup(linker.close)
        self.params.req_to_token_pool.register_layer_transfer_counter.assert_called_once_with(
            linker.layer_done_counter
        )

    def test_tp_ranks_share_the_same_domain_within_a_dp_replica(self):
        domains = []
        workers = []
        group = object()

        def create_store(config, *, unique_id, worker_index, worker_number, **kwargs):
            domains.append(unique_id)
            workers.append((worker_index, worker_number))
            return config["store"], config["store"]

        with (
            patch.object(self.module, "create_store", side_effect=create_store),
            patch.object(
                self.module,
                "fingerprint",
                side_effect=lambda value: hashlib.sha256(
                    repr(value).encode()
                ).hexdigest(),
            ),
            patch.object(self.module, "get_parallel") as get_parallel,
            patch.object(self.module, "dist") as dist,
            patch.object(self.module.UcmDirectLinker, "_require_single_host"),
        ):
            self.params.tp_cache_group = group
            dist.is_initialized.return_value = True
            dist.get_world_size.return_value = 2
            for dp_rank, attn_dp_rank, tp_rank in (
                (None, 0, 0),
                (0, 0, 1),
                (1, 0, 0),
                (None, 1, 0),
            ):
                dist.get_rank.return_value = tp_rank
                get_parallel.return_value = types.SimpleNamespace(
                    dp_rank=dp_rank, attn_dp_rank=attn_dp_rank, tp_rank=tp_rank
                )
                linker = self.module.UcmDirectLinker(
                    None, self.params, components=(), extra_config={"store": Store()}
                )
                self.addCleanup(linker.close)

        self.assertEqual(domains[0], domains[1])
        self.assertEqual(len(set(domains)), 3)
        self.assertEqual(workers, [(0, 2), (1, 2), (0, 2), (0, 2)])

    def test_single_host_guard_checks_replica_groups(self):
        params = types.SimpleNamespace(
            tp_cache_group="tp",
            attn_tp_cache_group="tp",
            attn_cp_cache_group="cp",
            pp_cache_group="pp",
        )
        for affected_group in (None, "tp", "cp", "pp"):
            for peer_host in ("other-host", None):
                with self.subTest(group=affected_group, peer_host=peer_host):
                    visited = []

                    def gather(output, local_hosts, *, group):
                        visited.append(group)
                        peer = peer_host if group == affected_group else "local-host"
                        output[:] = [local_hosts, {peer}]

                    distributed = Mock()
                    distributed.is_initialized.return_value = True
                    distributed.get_world_size.return_value = 2
                    distributed.all_gather_object.side_effect = gather
                    with (
                        patch.object(self.module, "dist", distributed),
                        patch("builtins.open", return_value=StringIO("local-host")),
                    ):
                        if affected_group is None:
                            self.linker._require_single_host(params)
                        else:
                            with self.assertRaisesRegex(ValueError, "each DP replica"):
                                self.linker._require_single_host(params)
                    self.assertEqual(visited, ["tp", "cp", "pp"])

    def cleanup(self):
        self.store.prepare_error = False
        self.store.receipt_error = False
        self.store.auto_finish = True
        self.linker.close()

    def next_job(self, kind):
        actual, job_id, plan = self.store.submissions.get(timeout=2)
        self.assertEqual(actual, kind)
        return job_id, plan

    def put(self):
        self.assertTrue(self.linker.offload((types.SimpleNamespace(keys=("page",)),)))
        job_id, _ = self.next_job("put")
        node = self.linker._offload_results[-1]
        return job_id, node

    def test_sharded_put_waits_for_group_verdict(self):
        self.linker._coordinated_puts = True
        for group_success in (True, False):
            job_id, node = self.put()
            self.store.completions.put(
                (job_id, True)
            )
            self.assertTrue(node.result(timeout=2))
            self.assertTrue(self.linker.pop_completed_offload())
            self.assertEqual(len(self.store.commits), int(not group_success))
            self.assertEqual(
                self.linker.commit_completed_puts([group_success]), [group_success]
            )
            self.assertEqual(self.store.commits[-1][1], group_success)

    def test_group_dump_owner_prepares_peer_blocks_and_commits_once(self):
        group = object()
        self.linker._coordinated_puts = True
        self.linker._cache_group = group
        keys = b"x" * 16
        peer_keys = b"y" * 16
        transfers = (types.SimpleNamespace(keys=("page",)),)

        def gather(output, local, *, group):
            output[:] = [local, [(1, peer_keys, False)]]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(self.store, "prepare_dump", wraps=self.store.prepare_dump) as prepare,
        ):
            dist.get_world_size.return_value = 2
            dist.get_global_rank.return_value = 3
            dist.all_gather_object.side_effect = gather
            self.assertTrue(self.linker.offload(transfers))
            prepare.assert_not_called()
            self.linker.num_completed_offloads()
            prepare.assert_called_once_with(keys + peer_keys, 1)
            dist.broadcast_object_list.assert_called_once_with([[None]], src=3, group=group)
            job_id, _ = self.next_job("put")
            self.store.finish(job_id)
            self.assertTrue(self.linker.pop_completed_offload())
            self.assertEqual(self.store.commits, [])
            self.assertEqual(self.linker.commit_group_puts([False]), [False])
            self.assertEqual(self.store.commits, [((keys + peer_keys, 1), False)])
        self.linker._cache_group = None

    def test_group_dump_empty_peer_joins_without_preparing_or_submitting(self):
        group = object()
        self.linker._coordinated_puts = True
        self.linker._cache_group = group
        self.linker._owns_scheduler = False
        transfers = (types.SimpleNamespace(keys=("page",)),)

        def gather(output, local, *, group):
            self.assertEqual(local, [(1, b"", False)])
            output[:] = [[(1, b"x" * 16, False)], local]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(self.linker, "_partition_offload", return_value=()),
            patch.object(self.store, "prepare_dump") as prepare,
        ):
            dist.get_world_size.return_value = 2
            dist.get_global_rank.return_value = 3
            dist.all_gather_object.side_effect = gather
            dist.broadcast_object_list.side_effect = (
                lambda values, **kwargs: values.__setitem__(0, [None])
            )
            self.assertTrue(self.linker.offload(transfers))
            self.assertEqual(self.linker.num_completed_offloads(), 1)
            self.assertTrue(self.linker.pop_completed_offload())
            prepare.assert_not_called()
            self.assertTrue(self.store.submissions.empty())
            dist.broadcast_object_list.side_effect = (
                lambda values, **kwargs: values.__setitem__(0, [True])
            )
            self.assertEqual(self.linker.commit_group_puts([True]), [True])
            self.assertEqual(self.store.commits, [])
        self.linker._cache_group = None

    def test_sharded_put_reset_aborts_without_group_verdict(self):
        self.linker._coordinated_puts = True
        job_id, node = self.put()
        self.store.completions.put((job_id, True))
        self.assertTrue(node.result(timeout=2))
        self.linker.reset()
        self.assertEqual([success for _, success in self.store.commits], [False])

    def test_lookup_only_probes_store_on_cache_group_owner(self):
        transfers = (types.SimpleNamespace(keys=("a", "b", "c"), hit_policy="all_pages"),)
        with patch.object(self.store, "lookup_on_prefix", return_value=(0, False)) as query:
            self.assertEqual(self.linker.lookup("request", transfers), [1])
            query.assert_called_once_with(b"x" * 16)
            query.reset_mock()

            self.linker._owns_scheduler = False
            self.assertEqual(self.linker.lookup("request", transfers), [1, 2, 3])
            query.assert_not_called()

    def test_empty_group_load_owner_prepares_and_finishes_peer_blocks(self):
        keys = b"p" * 16
        group = object()
        self.linker._cache_group = group

        def gather(output, local, *, group):
            if isinstance(local, tuple):
                self.assertEqual(local, (False, b""))
                output[:] = [local, (True, keys)]
            else:
                output[:] = [local, False]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(self.linker, "_load_worker") as load_worker,
            patch.object(self.store, "prepare_load") as prepare,
            patch.object(self.store, "finish_load") as finish,
        ):
            dist.get_world_size.return_value = 2
            dist.get_global_rank.return_value = 3
            dist.all_gather_object.side_effect = gather
            self.linker.layer_done_counter.update_producer.return_value = 0
            index = self.linker.start_layer_wise_loading()
            self.assertEqual(index, 0)
            load_worker.assert_not_called()
            prepare.assert_called_once_with(keys)
            finish.assert_not_called()
            self.assertFalse(self.linker.finish_layer_wise_loading(index))
            finish.assert_called_once_with(keys, False)
        self.linker._cache_group = None

    def test_load_can_queue_and_cancel_without_request_registration(self):
        transfers = (types.SimpleNamespace(keys=("page",)),)
        with (
            patch.object(self.store, "prepare_load") as prepare,
            patch.object(self.store, "finish_load") as finish,
        ):
            self.assertTrue(self.linker.load("r", transfers))
            prepare.assert_called_once_with(b"x" * 16)
            finish.assert_not_called()
            self.assertTrue(self.linker.cancel_queued_load("r"))
            finish.assert_called_once_with(b"x" * 16, False)
        self.assertFalse(self.linker.cancel_queued_load("r"))
        self.assertEqual(self.linker.start_layer_wise_loading(), -1)

    def test_failed_dump_event_aborts_prepared_window(self):
        from threading import get_ident

        caller = get_ident()
        prepare = self.store.prepare_dump

        def prepare_on_caller(keys, batch_id):
            self.assertEqual(get_ident(), caller)
            prepare(keys, batch_id)

        event = Mock()
        event.synchronize.side_effect = RuntimeError("event failed")
        self.linker._record_transfer_events = lambda: [event]
        with (
            patch.object(self.store, "prepare_dump", side_effect=prepare_on_caller) as call,
            self.assertLogs(self.module.logger, level="ERROR"),
        ):
            transfers = (types.SimpleNamespace(keys=("page",)),)
            self.assertTrue(self.linker.offload(transfers))
            call.assert_called_once_with(b"x" * 16, None)
            self.assertFalse(self.linker._offload_results[-1].result(timeout=2))

        self.assertEqual(self.store.commits, [((b"x" * 16, None), False)])
        self.assertTrue(self.store.submissions.empty())

    def test_dump_writes_each_block_once_without_a_request(self):
        pages = Mock(keys=("page", "page"), payloads=Mock(return_value=[object(), object()]))
        key = b"x" * 16
        section = Mock(prepare=Mock(return_value=pages), block_ids=Mock(return_value=(key, key)))
        result = self.module._OffloadResult()
        transfers = (types.SimpleNamespace(keys=pages.keys),)
        prepared = self.linker._plan_dumps([(section, transfers)], result.batch_id)
        self.linker._prepare_dumps(prepared, result.batch_id)
        self.linker._submit_offloads(prepared, [Mock()], result)
        job_id, _ = self.next_job("put")
        self.store.finish(job_id)
        self.assertTrue(result.result(timeout=2))
        self.assertEqual(len(self.store.commits), 1)
        token, success = self.store.commits[0]
        self.assertTrue(success)
        self.assertEqual(token[0], key)

    def test_dump_submits_separate_jobs_for_sections_with_different_geometry(self):
        first_payload = types.SimpleNamespace(pointers=[10])
        second_payload = types.SimpleNamespace(pointers=[20, 30])
        sections = []
        for name, key, payload in (
            ("FA", b"x" * 16, first_payload),
            ("MAMBA", b"y" * 16, second_payload),
        ):
            pages = Mock(keys=("page",), payloads=Mock(return_value=[payload]))
            section = types.SimpleNamespace(
                name=name, prepare=Mock(return_value=pages), block_ids=Mock(return_value=(key,))
            )
            sections.append((section, (types.SimpleNamespace(keys=pages.keys),)))
        result = self.module._OffloadResult()
        event = Mock()
        with patch.object(self.store, "dump", wraps=self.store.dump) as dump:
            prepared = self.linker._plan_dumps(sections, result.batch_id)
            self.linker._prepare_dumps(prepared, result.batch_id)
            self.linker._submit_offloads(prepared, [event], result)
            first_id, _ = self.next_job("put")
            second_id, _ = self.next_job("put")
            self.assertEqual([item.args[2] for item in dump.call_args_list],
                             [[first_payload], [second_payload]])
            self.store.finish(first_id)
            self.store.finish(second_id)
            self.assertTrue(result.result(timeout=2))
        self.assertEqual(len(self.store.commits), 2)

    def test_failed_layer_load_concludes_the_open_window_with_failure(self):
        section = Mock(
            prepare=Mock(return_value=Mock(keys=("page",))),
            block_ids=Mock(return_value=(b"x" * 16,)),
        )
        event = Mock()
        self.linker.layer_done_counter.fail = Mock()
        with (
            patch.object(self.store, "finish_load") as finish,
            patch.object(self.linker, "_load_layers", side_effect=RuntimeError("load failed")),
            self.assertLogs(self.module.logger, level="ERROR"),
        ):
            pending = {"r": [(section, (), b"x" * 16)]}
            self.assertFalse(self.linker._load_worker(0, pending, [event]))
        finish.assert_called_once_with(b"x" * 16, False)

    def test_slow_foreign_plan_does_not_delay_or_fail_nodes(self):
        self.store.add_plan("other-node/other-branch")
        put_id, first = self.put()
        self.store.finish(put_id)
        self.assertTrue(first.result(timeout=2))
        disk_id, plan = self.next_job("disk")
        put_id, second = self.put()
        self.store.finish(put_id)
        self.assertTrue(second.result(timeout=2))
        self.assertEqual(self.linker.num_completed_offloads(), 2)
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertTrue(self.store.receipts.empty())
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.store.finish(disk_id, False)
            self.assertEqual(self.store.receipts.get(timeout=2), plan)
            self.linker._io_executor.submit(lambda: None).result(timeout=2)
        self.assertTrue(first.result())
        self.assertTrue(second.result())

    def test_scheduler_tick_drains_without_node_put_and_bounds_batches(self):
        self.store.add_plan("first")
        self.store.add_plan("second")
        self.assertEqual(self.linker.num_completed_offloads(), 0)
        first, _ = self.next_job("disk")
        self.linker.num_completed_offloads()
        self.linker._io_executor.submit(lambda: None).result(timeout=2)
        self.assertTrue(self.store.submissions.empty())
        self.store.finish(first)
        self.assertEqual(self.store.receipts.get(timeout=2), "first")
        second, _ = self.next_job("disk")
        self.store.finish(second)
        self.assertEqual(self.store.receipts.get(timeout=2), "second")

    def test_rejected_plan_is_receipted_without_replay(self):
        self.store.rejected.add("rejected")
        self.store.add_plan("rejected")
        self.store.add_plan("accepted")
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.linker.num_completed_offloads()
            self.assertEqual(self.store.receipts.get(timeout=2), "rejected")
            self.linker.num_completed_offloads()
            job_id, _ = self.next_job("disk")
        self.store.finish(job_id)
        self.assertEqual(self.store.receipts.get(timeout=2), "accepted")
        self.linker.reset()
        self.assertTrue(self.store.submissions.empty())
        self.assertTrue(self.store.receipts.empty())

    def test_prepare_failure_does_not_change_put_result(self):
        self.store.prepare_error = True
        job_id, node = self.put()
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.store.finish(job_id)
            self.assertTrue(node.result(timeout=2))
            self.linker.num_completed_offloads()
            self.linker._control_executor.submit(lambda: None).result(timeout=2)

    def test_slow_put_commit_does_not_block_get_completion(self):
        entered = Event()
        release = Event()
        finish_dump = self.store.finish_dump

        def slow_commit(keys, success, batch_id):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release Put commit")
            finish_dump(keys, success, batch_id)

        self.store.finish_dump = slow_commit
        put_id, node = self.put()
        self.store.finish(put_id)
        try:
            self.assertTrue(entered.wait(timeout=2))
            get_result = Future()
            self.linker._io_executor.submit(
                self.linker._submit_job,
                self.store.load,
                get_result,
                b"x" * 16,
                [],
            ).result(timeout=2)
            get_id, _ = self.next_job("get")
            self.store.finish(get_id)
            self.assertTrue(get_result.result(timeout=2))
            self.assertFalse(node.done())
        finally:
            release.set()
        self.assertTrue(node.result(timeout=2))

    def test_put_failure_is_not_reported_as_success(self):
        job_id, node = self.put()
        self.store.finish(job_id, False)
        self.assertFalse(node.result(timeout=2))
        self.assertFalse(self.linker.pop_completed_offload())
        self.assertFalse(self.store.commits[-1][1])

    def test_out_of_order_puts_keep_node_publication_order(self):
        first_id, first = self.put()
        second_id, second = self.put()
        self.store.finish(second_id)
        self.assertTrue(second.result(timeout=2))
        self.assertFalse(first.done())
        self.assertEqual(self.linker.num_completed_offloads(), 0)
        self.store.finish(first_id)
        self.assertTrue(first.result(timeout=2))
        self.assertEqual(self.linker.num_completed_offloads(), 2)

    def test_get_and_store_offload_share_completion_stream_without_crosstalk(self):
        self.store.add_plan("disk")
        self.linker.num_completed_offloads()
        disk_id, _ = self.next_job("disk")
        get_result = Future()
        self.linker._io_executor.submit(
            self.linker._submit_job,
            self.store.load,
            get_result,
            b"x" * 16,
            [],
        ).result(timeout=2)
        get_id, _ = self.next_job("get")
        self.assertNotEqual(get_id, disk_id)
        self.store.finish(get_id, False)
        self.assertFalse(get_result.result(timeout=2))
        self.assertTrue(self.store.receipts.empty())
        self.store.finish(disk_id)
        self.assertEqual(self.store.receipts.get(timeout=2), "disk")

    def test_close_waits_for_independent_disk_job_and_receipt(self):
        self.store.add_plan("disk")
        self.linker.num_completed_offloads()
        job_id, _ = self.next_job("disk")
        entered = Event()
        original = self.linker._flush_store_offloads

        def flush():
            entered.set()
            original()

        self.linker._flush_store_offloads = flush
        with ThreadPoolExecutor(max_workers=1) as executor:
            closing = executor.submit(self.linker.close)
            try:
                self.assertTrue(entered.wait(timeout=2))
                self.assertFalse(closing.done())
                self.assertTrue(self.store.receipts.empty())
                with self.assertRaisesRegex(RuntimeError, "closing"):
                    self.linker.offload((object(),))
            finally:
                self.store.finish(job_id)
            closing.result(timeout=2)
        self.assertEqual(self.store.receipts.get(timeout=2), "disk")
        self.assertTrue(self.linker._closed)

    def test_reset_drains_pending_plans_without_scheduler_ticks(self):
        self.store.add_plan("pending")
        with ThreadPoolExecutor(max_workers=1) as executor:
            resetting = executor.submit(self.linker.reset)
            job_id, _ = self.next_job("disk")
            self.assertFalse(resetting.done())
            self.store.finish(job_id)
            resetting.result(timeout=2)
        self.assertEqual(self.store.receipts.get(timeout=2), "pending")
        self.assertFalse(self.linker._closing)

    def test_close_stops_after_a_failed_offload_batch(self):
        self.store.add_plan("rejected")
        self.store.add_plan("next-batch")
        self.store.rejected.add("rejected")
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.linker.close()
        self.assertEqual(self.store.receipts.get_nowait(), "rejected")
        self.assertTrue(self.store.submissions.empty())

    def test_failed_receipt_prevents_successful_close(self):
        self.store.add_plan("unreleased")
        self.store.rejected.add("unreleased")
        self.store.receipt_error = True
        with self.assertLogs(self.module.logger, level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "receipt failed"):
                self.linker.close()
        self.assertFalse(self.linker._closed)
        self.assertTrue(self.store.receipts.empty())
        # Explicitly model operator recovery of the failed receipt for cleanup.
        self.store.receipt_error = False
        self.store.finish_offload("unreleased", False)
        self.linker._store_offload_error = None

    def _fa_section(self, pages):
        entries = [
            types.SimpleNamespace(page_size=2),
            types.SimpleNamespace(page_size=2),
        ]
        indices = PartitionIndices(range(pages * 2))
        transfers = tuple(
            PartitionTransfer(
                name=name,
                keys=[f"page-{i}" for i in range(pages)],
                host_indices=indices,
            )
            for name in ("kv", "indexer")
        )
        return types.SimpleNamespace(name="FA", entries=entries), transfers

    def _swa_section(self, pages=2):
        return (
            types.SimpleNamespace(
                name="SWA", entries=[types.SimpleNamespace(page_size=2)]
            ),
            (
                PartitionTransfer(
                    name="swa",
                    keys=[f"tail-{i}" for i in range(pages)],
                    host_indices=PartitionIndices(range(pages * 2)),
                    hit_policy="trailing_pages",
                ),
            ),
        )

    def test_tail_owner_keeps_trailing_window_whole_and_agrees_across_ranks(self):
        fa_section, fa_transfers = self._fa_section(8)
        swa_section, swa_transfers = self._swa_section()
        sections = [(fa_section, fa_transfers), (swa_section, swa_transfers)]
        owners = []
        for rank in range(4):
            self.linker._dump_rank = rank
            self.linker._dump_size = 4
            owner = self.linker._tail_owner(sections)
            owners.append(owner)
            selected = self.linker._partition_offload(swa_section, swa_transfers, owner)
            if rank == owner:
                self.assertIs(selected, swa_transfers)
            else:
                self.assertEqual(selected, ())
        self.assertEqual(len(set(owners)), 1)
        # Prefers the FA tail key, so the owner is the hash of "page-7".
        expected = int.from_bytes(hashlib.sha256(b"page-7").digest()[:8], "little") % 4
        self.assertEqual(owners[0], expected)

    def test_fa_pages_partitioned_disjoint_complete_and_balanced(self):
        for pages in (1, 2, 3, 5, 8, 11):
            all_keys = []
            slice_lengths = []
            for rank in range(4):
                self.linker._dump_rank = rank
                self.linker._dump_size = 4
                fa_section, fa_transfers = self._fa_section(pages)
                selected = self.linker._partition_offload(fa_section, fa_transfers, 0)
                start = pages * rank // 4
                end = pages * (rank + 1) // 4
                if start == end:
                    self.assertEqual(selected, ())
                    slice_lengths.append(0)
                    continue
                expected_keys = [f"page-{i}" for i in range(start, end)]
                self.assertEqual([t.keys for t in selected], [expected_keys] * 2)
                self.assertIs(selected[0].host_indices, selected[1].host_indices)
                slice_lengths.append(end - start)
                all_keys.extend(selected[0].keys)
            self.assertEqual(all_keys, [f"page-{i}" for i in range(pages)])
            self.assertLessEqual(max(slice_lengths) - min(slice_lengths), 1)

    def test_single_rank_partition_keeps_transfers_unchanged(self):
        fa_section, fa_transfers = self._fa_section(5)
        swa_section, swa_transfers = self._swa_section()
        self.linker._dump_rank = 0
        self.linker._dump_size = 1
        self.assertIs(
            self.linker._partition_offload(fa_section, fa_transfers, 0), fa_transfers
        )
        self.assertIs(
            self.linker._partition_offload(swa_section, swa_transfers, 0),
            swa_transfers,
        )


if __name__ == "__main__":
    unittest.main()
