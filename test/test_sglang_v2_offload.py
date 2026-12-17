"""Exercise the real linker executors with a controllable Store, without GPUs."""

import hashlib
import importlib
import importlib.util
import logging
import sys
import types
import unittest
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock
from unittest.mock import Mock, call, patch

import numpy as np


class VoteTensor(list):
    def item(self):
        (value,) = self
        return value

    def tolist(self):
        return list(self)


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
        "sglang.srt.utils",
        "sglang.srt.mem_cache.hicache_storage",
    ]
    modules = {name: types.ModuleType(name) for name in names}
    modules["ucm.logger"] = types.SimpleNamespace(init_logger=logging.getLogger)
    modules["torch"].distributed = modules["torch.distributed"]
    modules["torch"].int = object()
    modules["torch"].int64 = object()
    modules["torch"].tensor = lambda values, **kwargs: VoteTensor(values)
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
        shared_shards=False,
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
    path = (
        Path(__file__).resolve().parents[1]
        / "ucm/integration/sglang/v2/ucm_direct_linker.py"
    )
    modules["v2_offload_test"].__path__ = [str(path.parent)]
    spec = importlib.util.spec_from_file_location("v2_offload_test.linker", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        device_layout = importlib.import_module("v2_offload_test.device_layout")
        device_layout.DeviceLayout = lambda *args, **kwargs: layout
        device_layout.fingerprint = lambda _: "a" * 64
        store_api = importlib.import_module("v2_offload_test.ucm_direct_store_adapter")
        store_api.create_store = lambda config, **kwargs: (
            config["store"],
            config["store"],
        )
        store_api.pack_load_arrays = lambda arrays: (arrays,)
        store_api.pack_dump_payloads = lambda payloads: (payloads,)
        spec.loader.exec_module(module)
    module.store_api = store_api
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

    @contextmanager
    def locked(self):
        """Test double for SchedulerOwner.locked(); single-threaded here."""
        yield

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

    def prepare_dump(self, keys):
        mask = bytearray()
        for i in range(0, len(keys), 16):
            key = keys[i : i + 16]
            mask.append(key not in self.put_tokens)
            if mask[-1]:
                self.put_tokens.append(key)
        return bytes(mask)

    def finish_dump(self, keys, success):
        for i in range(0, len(keys), 16):
            self.put_tokens.remove(keys[i : i + 16])
        self.commits.append((keys, success))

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
                results = [(job_id, True) for job_id in self.active]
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
        self.linker = self.make_linker()
        self.addCleanup(self.cleanup)

    def make_linker(self):
        linker = self.module.UcmDirectLinker(
            None, self.params, components=(), extra_config={"store": self.store}
        )
        linker.record_transfer_ready = lambda: types.SimpleNamespace(
            indices_ready=types.SimpleNamespace(synchronize=lambda: None),
            forward_done=None,
        )
        return linker

    def test_load_arrays_bypass_objects_and_wait_for_completion(self):
        arrays = ([[100, 200], [300, 400]], [16, 32], [0, 64])
        pages = types.SimpleNamespace(
            payload_arrays=Mock(return_value=arrays),
            payloads=Mock(side_effect=AssertionError("object path used")),
        )
        self.store.load = Mock(side_effect=self.store.load)
        token, prerequisite_handle = b"x" * 16, 123
        self.linker.layer_done_counter.complete = Mock()
        with ThreadPoolExecutor(max_workers=1) as executor:
            loading = executor.submit(
                self.linker._load_layers, 0, [(pages, token)], prerequisite_handle
            )
            job_id, _ = self.next_job("get")
            self.linker.layer_done_counter.complete.assert_not_called()
            self.store.finish(job_id)
            self.assertIsNone(loading.result(timeout=2))
        self.store.load.assert_called_once_with(
            job_id, token, arrays, prerequisite_handle=123
        )
        pages.payloads.assert_not_called()
        self.linker.layer_done_counter.complete.assert_called_once_with(0, 0)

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
            patch.object(
                self.module.store_api, "create_store", side_effect=create_store
            ),
            patch.object(
                self.module,
                "fingerprint",
                side_effect=lambda value: hashlib.sha256(
                    repr(value).encode()
                ).hexdigest(),
            ),
            patch.object(self.module, "get_parallel") as get_parallel,
            patch.object(self.module, "dist") as dist,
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

    def test_single_rank_coordinated_put_finishes_on_pop(self):
        self.linker._coordinated_puts = True
        for success in (True, False):
            with self.subTest(success=success):
                job_id, node = self.put()
                self.store.finish(job_id, success)
                self.assertEqual(node.result(timeout=2), success)
                commit_count = len(self.store.commits)
                self.assertEqual(self.linker.pop_completed_offload(), success)
                self.assertEqual(
                    self.store.commits[commit_count:],
                    [(b"x" * 16, success)],
                )

    def test_group_dump_owner_prepares_peer_blocks_and_commits_once(self):
        group = object()
        self.linker._coordinated_puts = True
        self.linker._cache_group = group
        self.linker._tp_only = False
        keys = b"x" * 16
        peer_keys = b"y" * 16
        transfers = (types.SimpleNamespace(keys=("page",)),)

        def gather(output, local, *, group):
            output[:] = [local, [peer_keys]]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(
                self.store, "prepare_dump", wraps=self.store.prepare_dump
            ) as prepare,
        ):
            dist.get_world_size.return_value = 2
            dist.get_global_rank.return_value = 3
            dist.all_gather_object.side_effect = gather
            self.assertTrue(self.linker.offload(transfers))
            prepare.assert_not_called()
            self.linker.num_completed_offloads()
            prepare.assert_called_once_with(keys + peer_keys)
            dist.broadcast_object_list.assert_called_once_with(
                [[(None, None)]], src=3, group=group
            )
            job_id, _ = self.next_job("put")
            self.store.finish(job_id)
            self.assertTrue(self.linker._offload_results[0].result(timeout=2))
            self.assertEqual(self.store.commits, [])
            self.assertEqual(self.linker.num_completed_offloads(), 1)

            def reduce_to_owner(verdict, *, dst, op, group):
                self.assertEqual(self.store.commits, [])
                self.assertEqual(verdict, [True])
                verdict[0] = False

            dist.reduce.side_effect = reduce_to_owner
            self.assertFalse(self.linker.pop_completed_offload())
            dist.reduce.assert_called_once()
            dist.broadcast_object_list.assert_called_once()
            self.assertEqual(self.store.commits, [(keys + peer_keys, False)])
        self.linker._cache_group = None

    def test_group_dump_empty_peer_joins_without_preparing_or_submitting(self):
        group = object()
        self.linker._coordinated_puts = True
        self.linker._cache_group = group
        self.linker._tp_only = False
        self.linker._owns_scheduler = False
        transfers = (types.SimpleNamespace(keys=("page",)),)

        def gather(output, local, *, group):
            self.assertEqual(local, [b""])
            output[:] = [[b"x" * 16], local]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(self.store, "prepare_dump") as prepare,
        ):
            dist.get_world_size.return_value = 2
            dist.get_global_rank.return_value = 3
            dist.all_gather_object.side_effect = gather
            dist.broadcast_object_list.side_effect = (
                lambda values, **kwargs: values.__setitem__(0, [(None, None)])
            )
            self.assertTrue(self.linker.offload(transfers))
            self.assertEqual(self.linker.num_completed_offloads(), 1)
            self.assertTrue(self.linker.pop_completed_offload())
            prepare.assert_not_called()
            self.assertTrue(self.store.submissions.empty())
            dist.reduce.assert_called_once_with(
                [True], dst=3, op=dist.ReduceOp.MIN, group=group
            )
            dist.broadcast_object_list.assert_called_once()
            self.assertEqual(self.store.commits, [])
        self.linker._cache_group = None

    def test_sharded_put_reset_aborts_without_group_verdict(self):
        self.linker._coordinated_puts = True
        job_id, node = self.put()
        self.store.completions.put((job_id, True))
        self.assertTrue(node.result(timeout=2))
        self.linker.reset()
        self.assertEqual([success for _, success in self.store.commits], [False])

    def test_group_dump_reset_drains_before_abort_without_result_reduce(self):
        group = self.make_tp_linker(rank=0, shared_shards=True)
        transfers = (types.SimpleNamespace(keys=("page",)),)
        with patch.object(self.module, "dist") as dist:
            self.assertTrue(self.linker.offload(transfers))
            self.linker.num_completed_offloads()
            job_id, _ = self.next_job("put")
            self.store.finish(job_id)
            self.linker.reset()
            self.assertEqual(self.store.commits, [(b"x" * 16, False)])
            self.assertEqual(dist.barrier.call_args_list, [call(group=group)] * 2)
            dist.reduce.assert_not_called()

    def test_cp_failure_reaches_tp_owner_before_dump_commit(self):
        group = self.make_tp_linker(rank=0, shared_shards=True)
        cp_group = object()
        self.linker._dump_cp_group = cp_group
        key = b"x" * 16
        result = self.module._DumpResult(1)
        result.reserved_keys = key
        self.store.prepare_dump(key)
        result.set_result(True)
        self.linker._offload_results.append(result)

        def reduce_across_cp(verdict, *, op, group):
            self.assertEqual(verdict, [True])
            self.assertIs(group, cp_group)
            verdict[0] = False

        with patch.object(self.module, "dist") as dist:
            dist.get_global_rank.return_value = 3
            dist.all_reduce.side_effect = reduce_across_cp
            self.assertFalse(self.linker.pop_completed_offload())
            dist.reduce.assert_called_once_with(
                [False], dst=3, op=dist.ReduceOp.MIN, group=group
            )
            self.assertEqual(self.store.commits, [(key, False)])

    def make_tp_linker(self, *, rank, shared_shards):
        group = object()
        self.linker.close()
        self.linker.layout.has_shared_shards = shared_shards
        self.params.tp_cache_group = group
        with (
            patch.object(self.module, "dist") as dist,
            patch.object(
                self.module,
                "resolve_hybrid_device_pool_group",
                return_value=types.SimpleNamespace(rank_replicated=True),
            ),
        ):
            dist.is_initialized.return_value = True
            dist.get_rank.return_value = rank
            dist.get_world_size.return_value = 2
            self.linker = self.make_linker()
        return group

    def test_replicated_tp_dump_reports_only_the_local_final_result(self):
        keys = b"x" * 16 + b"y" * 16
        transfers = (types.SimpleNamespace(keys=("page",)),)
        for case in ("owner", "peer", "empty owner", "prepare failed", "write failed"):
            peer = case == "peer"
            self.make_tp_linker(rank=int(peer), shared_shards=False)
            layout = self.linker.layout
            snapshot = Mock(shared_shards=False)
            snapshot.block_ids.return_value = (b"y" * 16,)
            snapshot.prepare.return_value = layout.prepare.return_value
            layout.expand.side_effect = lambda transfers, **kwargs: (
                [(layout, transfers), (snapshot, transfers)] if transfers else []
            )
            self.store.commits.clear()
            with (
                self.subTest(case=case),
                patch.object(self.module, "dist") as dist,
                patch.object(
                    self.store, "prepare_dump", wraps=self.store.prepare_dump
                ) as prepare,
            ):
                if case == "prepare failed":
                    prepare.side_effect = RuntimeError("could not open window")
                local_transfers = () if case == "empty owner" else transfers
                self.assertTrue(self.linker.offload(local_transfers))
                result = self.linker._offload_results[-1]
                if case in ("owner", "write failed"):
                    prepare.assert_called_once_with(keys)
                    first_job, _ = self.next_job("put")
                    second_job, _ = self.next_job("put")
                    self.assertEqual(self.linker.num_completed_offloads(), 0)
                    self.store.completions.put((first_job, case == "owner"))
                    self.assertFalse(result.done())
                    self.store.finish(second_job)
                elif case == "prepare failed":
                    prepare.assert_called_once_with(keys)
                    self.assertTrue(self.store.submissions.empty())
                else:
                    prepare.assert_not_called()
                    self.assertTrue(self.store.submissions.empty())
                success = case in ("owner", "peer")
                self.assertEqual(result.result(timeout=2), success)
                self.assertEqual(self.linker.num_completed_offloads(), 1)
                self.assertEqual(self.linker.pop_completed_offload(), success)
                self.assertFalse(self.store.put_tokens)
                expected = (
                    [(keys, success)] if case in ("owner", "write failed") else []
                )
                self.assertEqual(self.store.commits, expected)
                self.assertEqual(dist.mock_calls, [])

    def test_tp_partial_dump_mask_selects_matching_payload_on_each_rank(self):
        self.make_tp_linker(rank=0, shared_shards=True)
        layout = self.linker.layout
        layout.shared_shards = True
        first, second = b"a" * 16, b"b" * 16
        layout.block_ids.return_value = (first, second)
        pages = types.SimpleNamespace(keys=("a", "b"), payloads=lambda: ["A", "B"])
        layout.prepare.return_value = pages
        self.store.put_tokens.append(first)
        for owner in (True, False):
            self.linker._owns_scheduler = owner
            with (
                self.subTest(owner=owner),
                patch.object(self.module, "dist") as dist,
                patch.object(self.store, "dump", wraps=self.store.dump) as dump,
            ):
                self.assertTrue(self.linker.offload((pages,)))
                plan = self.linker._pending_group_dumps[0]
                message = [
                    (
                        (plan.result.batch_id, plan.signature),
                        hashlib.sha256(first + second).digest(),
                        (None, b"\x00\x01"),
                    )
                ]
                if not owner:
                    dist.broadcast_object_list.side_effect = (
                        lambda values, **kwargs: values.__setitem__(0, message)
                    )
                self.linker.num_completed_offloads()
                if owner:
                    self.assertEqual(
                        dist.broadcast_object_list.call_args.args[0], [message]
                    )
                job_id, _ = self.next_job("put")
                self.assertEqual(dump.call_args.args[1:], (second, ["B"]))
                self.store.finish(job_id)
                self.assertTrue(plan.result.result(timeout=2))
                self.assertTrue(self.linker.pop_completed_offload())
                self.assertEqual(self.store.commits, [(second, True)])
                self.assertEqual(self.store.put_tokens, [first])

    def test_overlapping_dump_skips_reserved_block_and_preserves_fifo(self):
        first_id, first = self.put()
        self.assertTrue(self.linker.offload((types.SimpleNamespace(keys=("page",)),)))
        self.assertTrue(self.linker._offload_results[-1].result(timeout=2))
        self.assertEqual(self.linker.num_completed_offloads(), 0)
        self.assertTrue(self.store.submissions.empty())
        self.store.finish(first_id)
        self.assertTrue(first.result(timeout=2))
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertEqual(self.store.commits, [(b"x" * 16, True)])

    def test_tp_group_dump_opens_on_owner_and_validates_broadcast(self):
        group = self.make_tp_linker(rank=0, shared_shards=True)
        self.linker.layout.name = "FA"
        self.linker.layout.block_ids.side_effect = lambda keys: tuple(
            key.encode() * 16 for key in keys
        )
        self.linker.layout.prepare.return_value = types.SimpleNamespace(
            keys=("a", "b"), payloads=lambda: [object(), object()]
        )
        keys = b"a" * 16 + b"b" * 16
        transfers = (types.SimpleNamespace(keys=("a", "b")),)
        finish_dump = self.store.finish_dump
        for case in (
            "owner replica",
            "peer replica",
            "owner shard",
            "peer shard",
            "owner sees peer failure",
            "owner commit failed",
            "prepare failed",
            "peer sees prepare failure",
            "peer different blocks",
            "peer different node",
            "peer plan failed",
        ):
            peer = case.startswith("peer ")
            writes = case in (
                "owner replica",
                "owner shard",
                "owner sees peer failure",
                "owner commit failed",
                "peer shard",
            )
            success = writes or case == "peer replica"
            group_success = success and case != "owner sees peer failure"
            self.linker._owns_scheduler = not peer
            self.linker.layout.shared_shards = case not in (
                "owner replica",
                "peer replica",
            )
            with (
                self.subTest(case=case),
                patch.object(self.module, "dist") as dist,
                patch.object(
                    self.store, "prepare_dump", wraps=self.store.prepare_dump
                ) as prepare,
                patch.object(self.store, "dump", wraps=self.store.dump) as dump,
            ):
                dist.get_global_rank.return_value = 3
                if case == "prepare failed":
                    prepare.side_effect = RuntimeError("could not open window")
                self.assertEqual(self.linker.num_completed_offloads(), 0)
                self.assertEqual(dist.mock_calls, [])
                with patch.object(
                    self.linker,
                    "_record_transfer_events",
                    wraps=self.linker._record_transfer_events,
                ) as record:
                    if case == "peer plan failed":
                        record.side_effect = RuntimeError(
                            "failed to record dump events"
                        )
                    self.assertTrue(self.linker.offload(transfers))
                node = self.linker._offload_results[-1]
                plan = self.linker._pending_group_dumps[0]
                batch = (node.batch_id, plan.signature)
                digest = hashlib.sha256(keys).digest()
                if peer:
                    owner_batch = (
                        (node.batch_id, hashlib.sha256(b"other node").digest())
                        if case == "peer different node"
                        else batch
                    )
                    owner_digest = (
                        hashlib.sha256(b"other blocks").digest()
                        if case == "peer different blocks"
                        else digest
                    )
                    error = (
                        "could not open window"
                        if case == "peer sees prepare failure"
                        else None
                    )

                    def receive_owner_plan(values, *, src, group):
                        self.assertEqual(values, [None])
                        self.assertEqual(src, 3)
                        values[0] = [(owner_batch, owner_digest, (error, None))]

                    dist.broadcast_object_list.side_effect = receive_owner_plan
                prepare.assert_not_called()
                self.linker.num_completed_offloads()

                if peer:
                    prepare.assert_not_called()
                    dist.broadcast_object_list.assert_called_once()
                else:
                    prepare.assert_called_once_with(keys)
                    error = (
                        "could not open window" if case == "prepare failed" else None
                    )
                    dist.broadcast_object_list.assert_called_once_with(
                        [[(batch, digest, (error, None))]], src=3, group=group
                    )
                if writes:
                    job_id, _ = self.next_job("put")
                    dump.assert_called_once()
                    self.assertEqual(dump.call_args.args[1], keys)
                    self.assertEqual(self.linker.num_completed_offloads(), 0)
                    dist.broadcast_object_list.assert_called_once()
                    self.store.finish(job_id)
                else:
                    self.assertTrue(self.store.submissions.empty())
                    dump.assert_not_called()
                self.assertEqual(node.result(timeout=2), success)

                commit_count = len(self.store.commits)

                def reduce_to_owner(verdict, *, dst, op, group):
                    self.assertEqual(len(self.store.commits), commit_count)
                    self.assertEqual(verdict, [success])
                    if not peer:
                        verdict[0] = group_success

                def reject_commit(keys, success):
                    self.assertTrue(success)
                    finish_dump(keys, False)
                    raise RuntimeError("could not commit window")

                dist.reduce.side_effect = reduce_to_owner
                with patch.object(
                    self.store,
                    "finish_dump",
                    side_effect=(
                        reject_commit if case == "owner commit failed" else finish_dump
                    ),
                ):
                    expected = (
                        success
                        if peer
                        else group_success and case != "owner commit failed"
                    )
                    self.assertEqual(self.linker.pop_completed_offload(), expected)
                if writes and not peer:
                    self.assertEqual(
                        self.store.commits[commit_count:], [(keys, expected)]
                    )
                self.assertEqual(
                    node.reserved_keys, keys if success and not peer else b""
                )
                self.assertFalse(self.store.put_tokens)
                dist.reduce.assert_called_once()
                self.assertEqual(
                    dist.reduce.call_args.kwargs,
                    {"dst": 3, "op": dist.ReduceOp.MIN, "group": group},
                )
                dist.broadcast_object_list.assert_called_once()
                dist.all_reduce.assert_not_called()
                dist.all_gather_object.assert_not_called()
        self.linker._cache_group = None

    def test_lookup_only_probes_store_on_cache_group_owner(self):
        transfers = (
            types.SimpleNamespace(keys=("a", "b", "c"), hit_policy="all_pages"),
        )
        blocks = (b"a" * 16, b"b" * 16, b"c" * 16)
        self.linker.layout.name = "FA"
        self.linker.layout.block_ids.return_value = blocks
        for prefix, lower_hit in ((1, True), (0, False), (-1, False)):
            expected = list(range(1, prefix + 2))
            rid = f"request-{prefix}"
            with (
                self.subTest(prefix=prefix, lower_hit=lower_hit),
                patch.object(
                    self.store, "lookup_on_prefix", return_value=(prefix, lower_hit)
                ) as query,
                self.assertLogs(self.module.store_api.logger, level="INFO") as logs,
            ):
                self.linker._owns_scheduler = True
                self.assertEqual(self.linker.lookup(rid, transfers), expected)
                query.assert_called_once_with(b"".join(blocks))
                self.linker._owns_scheduler = False
                self.assertEqual(self.linker.lookup(rid, transfers), [1, 2, 3])
                query.assert_called_once()

            self.assertEqual(len(logs.records), 2 if expected else 1)
            if expected:
                hit_ids = ",".join(block.hex() for block in blocks[: prefix + 1])
                self.assertIn(
                    f"hit_from_lower={lower_hit} hit_block_ids={hit_ids}",
                    logs.records[0].getMessage(),
                )
            self.assertIn(f"hit_pages={len(expected)}", logs.records[-1].getMessage())

    def test_lookup_resumes_only_matching_requests_and_rechecks_previous_boundary(self):
        def transfers(keys):
            return (types.SimpleNamespace(keys=tuple(keys), hit_policy="all_pages"),)

        def block_ids(keys):
            return tuple(key.encode() * 16 for key in keys)

        self.linker.layout.block_ids.side_effect = block_ids
        for case, second, results, queries, expected in (
            ("extension", "abcd", [2], ["bcd"], [1, 2, 3, 4]),
            ("evicted boundary", "abcd", [-1, 0], ["bcd", "abcd"], [1]),
            ("changed prefix", "axcd", [0], ["axcd"], [1]),
            ("shorter prefix", "a", [0], ["a"], [1]),
            ("after load", "abcd", [0], ["abcd"], [1]),
            ("after reset", "abcd", [0], ["abcd"], [1]),
        ):
            with (
                self.subTest(case=case),
                patch.object(self.store, "lookup_on_prefix") as query,
            ):
                query.side_effect = [(index, False) for index in [1, *results]]
                self.assertEqual(self.linker.lookup(case, transfers("ab")), [1, 2])
                if case == "after load":
                    self.assertTrue(self.linker.load(case, transfers("ab")))
                    self.linker.cancel_queued_load(case)
                elif case == "after reset":
                    self.linker.reset()
                with self.assertLogs(
                    self.module.store_api.logger, level="INFO"
                ) as logs:
                    self.assertEqual(
                        self.linker.lookup(case, transfers(second)), expected
                    )
                resume = 2 if case in ("extension", "evicted boundary") else 0
                self.assertIn(
                    f"resume_from_pages={resume} restarted_sections={int(case == 'evicted boundary')}",
                    logs.records[-1].getMessage(),
                )
                self.assertEqual(
                    query.call_args_list,
                    [call(b"".join(block_ids(keys))) for keys in ["ab", *queries]],
                )

    def test_lookup_rechecks_sparse_snapshot_boundaries_after_prefix_resume(self):
        layout = self.linker.layout
        snapshot = Mock(name="snapshot")
        for section, label in ((layout, "FA"), (snapshot, "MAMBA")):
            section.name = label
            section.identity = label
            section.block_ids.side_effect = lambda keys: tuple(
                key.encode() * 16 for key in keys
            )
        state = types.SimpleNamespace(keys=("b",), hit_policy="trailing_pages")
        layout.expand.side_effect = lambda transfers: [
            (layout, transfers),
            (snapshot, (state,)),
        ]
        initial = (types.SimpleNamespace(keys=("a", "b"), hit_policy="all_pages"),)
        extended = (
            types.SimpleNamespace(keys=("a", "b", "c"), hit_policy="all_pages"),
        )
        with (
            patch.object(
                self.store, "lookup_on_prefix", side_effect=[(1, False), (1, False)]
            ) as prefix,
            patch.object(
                self.store,
                "lookup_on_reverse",
                create=True,
                side_effect=[(1, False), (-1, False), (2, False), (0, False)],
            ) as reverse,
        ):
            self.assertEqual(self.linker.lookup("request", initial), [2])
            self.assertEqual(self.linker.lookup("request", extended), [1, 3])
        self.assertEqual(
            prefix.call_args_list,
            [call(b"a" * 16 + b"b" * 16), call(b"b" * 16 + b"c" * 16)],
        )
        self.assertEqual(
            reverse.call_args_list[-2:],
            [call(b"a" * 16 + b"b" * 16 + b"c" * 16), call(b"a" * 16 + b"b" * 16)],
        )

    def test_empty_group_load_owner_prepares_and_finishes_peer_blocks(self):
        keys = b"p" * 16
        group = object()
        self.linker._cache_group = group
        self.linker._tp_only = False

        def gather(output, local, *, group):
            self.assertEqual(local, (False, b""))
            output[:] = [local, (True, keys)]

        with (
            patch.object(self.module, "dist") as dist,
            patch.object(self.linker, "_run_load_batch") as load_worker,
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
            dist.all_reduce.side_effect = lambda verdict, **kw: verdict.__setitem__(
                0, 0
            )
            self.assertFalse(self.linker.finish_layer_wise_loading(index))
            finish.assert_called_once_with(keys, False)
            dist.all_gather_object.assert_called_once()
            dist.all_reduce.assert_called_once()
            self.assertIs(dist.all_reduce.call_args.kwargs["group"], group)
            dist.broadcast.assert_not_called()
        self.linker._cache_group = None

    def test_tp_load_reuses_matching_keys_and_gathers_only_on_mismatch(self):
        class VoteTensor(list):
            def tolist(self):
                return list(self)

        group = object()
        self.linker._cache_group = group
        key_a, key_b = b"a" * 16, b"b" * 16
        for active, keys, peer_keys, expected, gather in (
            (True, key_b + key_a + key_b, key_a + key_b, key_a + key_b, False),
            (False, b"", b"", None, False),
            (False, b"", key_b, key_b, True),
        ):
            with (
                self.subTest(active=active, peer_keys=peer_keys),
                patch.object(self.module, "torch") as torch,
                patch.object(self.module, "dist") as dist,
            ):
                peer = [
                    int(not peer_keys),
                    *self.module._plan_digest_vote(
                        bytes([bool(peer_keys)]) + peer_keys
                    ),
                ]
                torch.tensor.side_effect = lambda values, **kwargs: VoteTensor(values)
                dist.all_reduce.side_effect = lambda votes, **kwargs: votes.__setitem__(
                    slice(None), [min(a, b) for a, b in zip(votes, peer)]
                )
                dist.get_world_size.return_value = 2
                dist.all_gather_object.side_effect = (
                    lambda plans, local, **kwargs: plans.__setitem__(
                        slice(None), [local, (bool(peer_keys), peer_keys)]
                    )
                )
                self.assertEqual(self.linker._group_load_keys(active, keys), expected)
                dist.all_reduce.assert_called_once()
                self.assertIs(dist.all_reduce.call_args.kwargs["group"], group)
                self.assertEqual(dist.all_gather_object.call_count, int(gather))
        self.linker._cache_group = None

    def test_successful_group_read_shares_owner_close_status(self):
        group = object()
        self.linker._cache_group = group
        for close_error in (None, RuntimeError("finish failed")):
            with (
                self.subTest(close_error=close_error),
                patch.object(self.module, "dist") as dist,
                patch.object(self.module, "torch") as torch,
                patch.object(
                    self.store, "finish_load", side_effect=close_error
                ) as finish,
            ):
                self.linker._group_load_windows[7] = b"k" * 16
                dist.get_global_rank.return_value = 3
                torch.tensor.side_effect = (
                    lambda values, **kwargs: types.SimpleNamespace(
                        item=lambda: int(values[0])
                    )
                )
                self.linker._load_batches[7] = Future()
                self.linker._load_batches[7].set_result(True)
                success = self.linker.finish_layer_wise_loading(7)
                dist.all_reduce.assert_called_once()
                self.assertEqual(success, close_error is None)
                self.assertNotIn(7, self.linker._group_load_windows)
                finish.assert_called_once_with(b"k" * 16, True)
                dist.broadcast.assert_called_once()
                self.assertEqual(
                    dist.broadcast.call_args.kwargs, {"src": 3, "group": group}
                )
                dist.all_gather_object.assert_not_called()
        self.linker._cache_group = None

    def test_other_parallel_axes_skip_idle_dump_plan_gather(self):
        group = object()
        for axis in (
            "pp_size",
            "attn_cp_size",
            "attn_dcp_size",
            "dp_size",
            "attn_dp_size",
        ):
            with (
                self.subTest(axis=axis),
                patch.object(self.module, "get_parallel") as parallel,
            ):
                params = types.SimpleNamespace(**vars(self.params))
                config = types.SimpleNamespace()
                setattr(
                    params if axis in ("pp_size", "attn_cp_size") else config, axis, 2
                )
                parallel.return_value = config
                linker = self.module.UcmDirectLinker(
                    None, params, components=(), extra_config={"store": self.store}
                )
                self.addCleanup(linker.close)
                linker._cache_group = group
                linker._coordinated_puts = True
                try:
                    self.assertFalse(linker._tp_only)
                    with patch.object(self.module, "dist") as dist:
                        self.assertEqual(linker.num_completed_offloads(), 0)
                        dist.all_reduce.assert_called_once()
                        dist.all_gather_object.assert_not_called()
                finally:
                    linker._cache_group = None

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

        def prepare_on_caller(keys):
            self.assertEqual(get_ident(), caller)
            return prepare(keys)

        event = Mock()
        event.synchronize.side_effect = RuntimeError("event failed")
        self.linker.record_transfer_ready = lambda: types.SimpleNamespace(
            events=[event]
        )
        with (
            patch.object(
                self.store, "prepare_dump", side_effect=prepare_on_caller
            ) as call,
            self.assertLogs(self.module.logger, level="ERROR"),
        ):
            transfers = (types.SimpleNamespace(keys=("page",)),)
            self.assertTrue(self.linker.offload(transfers))
            call.assert_called_once_with(b"x" * 16)
            self.assertFalse(self.linker._offload_results[-1].result(timeout=2))

        self.linker.reset()
        self.assertEqual(self.store.commits, [(b"x" * 16, False)])
        self.assertTrue(self.store.submissions.empty())

    def test_dump_writes_each_block_once_without_a_request(self):
        pages = Mock(
            keys=("page", "page"), payloads=Mock(return_value=[object(), object()])
        )
        key = b"x" * 16
        section = Mock(
            prepare=Mock(return_value=pages), block_ids=Mock(return_value=(key, key))
        )
        transfers = (types.SimpleNamespace(keys=pages.keys),)
        with patch.object(
            self.linker.layout, "expand", return_value=[(section, transfers)]
        ):
            self.assertTrue(self.linker.offload(transfers))
        result = self.linker._offload_results[-1]
        job_id, _ = self.next_job("put")
        self.store.finish(job_id)
        self.assertTrue(result.result(timeout=2))
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertEqual(len(self.store.commits), 1)
        token, success = self.store.commits[0]
        self.assertTrue(success)
        self.assertEqual(token, key)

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
                name=name,
                prepare=Mock(return_value=pages),
                block_ids=Mock(return_value=(key,)),
            )
            sections.append((section, (types.SimpleNamespace(keys=pages.keys),)))
        transfers = tuple(group[0] for _, group in sections)
        ready = Mock()
        ready.forward_done.cuda_event = 42
        self.linker.record_transfer_ready = lambda: types.SimpleNamespace(
            indices_ready=ready.indices_ready, forward_done=ready.forward_done
        )
        with (
            patch.object(self.linker.layout, "expand", return_value=sections),
            patch.object(self.store, "dump", wraps=self.store.dump) as dump,
        ):
            self.assertTrue(self.linker.offload(transfers))
            result = self.linker._offload_results[-1]
            first_id, _ = self.next_job("put")
            second_id, _ = self.next_job("put")
            self.assertEqual(
                ready.mock_calls,
                [call.indices_ready.synchronize()],
            )
            self.assertEqual(
                [item.kwargs["prerequisite_handle"] for item in dump.call_args_list],
                [42, 42],
            )
            self.assertEqual(
                [item.args[2] for item in dump.call_args_list],
                [[first_payload], [second_payload]],
            )
            self.store.finish(first_id)
            self.store.finish(second_id, False)
            self.assertFalse(result.result(timeout=2))
            self.assertFalse(self.linker.pop_completed_offload())
        self.assertCountEqual(
            self.store.commits, [(b"x" * 16, True), (b"y" * 16, False)]
        )

    def test_load_merges_disjoint_requests_and_keeps_conflicting_destinations(self):
        section, other = Mock(), Mock()
        pending = {}
        for rid, layout, key, row in (
            ("a", section, b"x", 1),
            ("b", section, b"x", 2),
            ("c", section, b"y", 3),
            ("d", other, b"z", 4),
        ):
            pages = self.module.PreparedPages(
                layout, (key,), {"kv": np.array([row])}, (rid,)
            )
            pending[rid] = [(layout, pages, key * 16)]
            layout.prepare.side_effect = lambda value: value

        groups = self.linker._prepare_load_batch(pending)
        self.assertEqual(
            [
                (keys, pages.locations["kv"].tolist(), pages.transfers)
                for pages, keys in groups
            ],
            [
                (b"x" * 16 + b"y" * 16, [1, 3], ("a", "c")),
                (b"x" * 16, [2], ("b",)),
                (b"z" * 16, [4], ("d",)),
            ],
        )

    def test_failed_layer_load_concludes_the_open_window_with_failure(self):
        section = Mock(
            prepare=Mock(return_value=Mock(keys=("page",))),
            block_ids=Mock(return_value=(b"x" * 16,)),
        )
        event = Mock()
        self.linker.layer_done_counter.fail = Mock()
        with (
            patch.object(self.store, "finish_load") as finish,
            patch.object(
                self.linker, "_load_layers", side_effect=RuntimeError("load failed")
            ),
            self.assertLogs(self.module.logger, level="ERROR"),
        ):
            pending = {"r": [(section, (), b"x" * 16)]}
            self.assertFalse(self.linker._run_load_batch(0, pending, [event]))
        finish.assert_called_once_with(b"x" * 16, False)

    def test_slow_foreign_plan_does_not_delay_or_fail_nodes(self):
        self.store.add_plan("other-node/other-branch")
        put_id, first = self.put()
        self.store.finish(put_id)
        self.assertTrue(first.result(timeout=2))
        self.assertEqual(self.linker.num_completed_offloads(), 1)
        self.assertTrue(self.linker.pop_completed_offload())
        disk_id, plan = self.next_job("disk")
        put_id, second = self.put()
        self.store.finish(put_id)
        self.assertTrue(second.result(timeout=2))
        self.assertEqual(self.linker.num_completed_offloads(), 1)
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertTrue(self.store.receipts.empty())
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.store.finish(disk_id, False)
            self.assertEqual(self.store.receipts.get(timeout=2), plan)
            self.linker.adapter._io_executor.submit(lambda: None).result(timeout=2)
        self.assertTrue(first.result())
        self.assertTrue(second.result())

    def test_scheduler_tick_drains_without_node_put_and_bounds_batches(self):
        self.store.add_plan("first")
        self.store.add_plan("second")
        self.assertEqual(self.linker.num_completed_offloads(), 0)
        first, _ = self.next_job("disk")
        self.linker.num_completed_offloads()
        self.linker.adapter._io_executor.submit(lambda: None).result(timeout=2)
        self.assertTrue(self.store.submissions.empty())
        self.store.finish(first)
        self.assertEqual(self.store.receipts.get(timeout=2), "first")
        second, _ = self.next_job("disk")
        self.store.finish(second)
        self.assertEqual(self.store.receipts.get(timeout=2), "second")

    def test_last_dump_drains_two_batches_without_further_polls(self):
        put_id, node = self.put()
        self.store.finish(put_id)
        self.assertTrue(node.result(timeout=2))
        self.store.add_plan("first")
        self.store.add_plan("second")
        self.assertTrue(self.linker.pop_completed_offload())
        self.assertFalse(self.linker._offload_results)

        for expected in ("first", "second"):
            disk_id, plan = self.next_job("disk")
            self.assertEqual(plan, expected)
            self.store.finish(disk_id)
            self.assertEqual(self.store.receipts.get(timeout=2), expected)

    def test_slow_offload_receipt_does_not_block_load_completion(self):
        entered = Event()
        release = Event()
        finish = self.store.finish_offload

        def slow_receipt(plan, success):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release Store receipt")
            finish(plan, success)

        self.store.finish_offload = slow_receipt
        self.store.add_plan("disk")
        self.linker.num_completed_offloads()
        disk_id, _ = self.next_job("disk")
        self.store.finish(disk_id)
        try:
            self.assertTrue(entered.wait(timeout=2))
            jobs = []
            self.linker.adapter.submit_load_layer([([], b"x" * 16)], 0, jobs)
            get_id, _ = self.next_job("get")
            self.store.finish(get_id)
            self.assertTrue(jobs[0].result(timeout=2))
            self.assertTrue(self.store.receipts.empty())
        finally:
            release.set()
        self.assertEqual(self.store.receipts.get(timeout=2), "disk")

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
            self.assertEqual(self.linker.num_completed_offloads(), 1)
            self.assertTrue(self.linker.pop_completed_offload())
            with self.assertRaisesRegex(RuntimeError, "prepare failed"):
                self.linker._flush_store_offloads()

    def test_slow_put_commit_does_not_block_get_completion(self):
        entered = Event()
        release = Event()
        finish_dump = self.store.finish_dump

        def slow_commit(keys, success):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release Put commit")
            finish_dump(keys, success)

        self.store.finish_dump = slow_commit
        put_id, node = self.put()
        self.store.finish(put_id)
        self.assertTrue(node.result(timeout=2))
        self.assertFalse(entered.is_set())
        with ThreadPoolExecutor(max_workers=1) as executor:
            published = executor.submit(self.linker.pop_completed_offload)
            try:
                self.assertTrue(entered.wait(timeout=2))
                jobs = []
                self.linker.adapter.submit_load_layer([([], b"x" * 16)], 0, jobs)
                (get_result,) = jobs
                get_id, _ = self.next_job("get")
                self.store.finish(get_id)
                self.assertTrue(get_result.result(timeout=2))
                self.assertFalse(published.done())
            finally:
                release.set()
            self.assertTrue(published.result(timeout=2))

    def test_put_failure_is_not_reported_as_success(self):
        job_id, node = self.put()
        self.store.finish(job_id, False)
        self.assertFalse(node.result(timeout=2))
        self.assertFalse(self.linker.pop_completed_offload())
        self.assertFalse(self.store.commits[-1][1])

    def test_out_of_order_puts_keep_node_publication_order(self):
        first_id, first = self.put()
        self.linker.layout.block_ids.return_value = (b"y" * 16,)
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
        jobs = []
        self.linker.adapter.submit_load_layer([([], b"x" * 16)], 0, jobs)
        (get_result,) = jobs
        get_id, _ = self.next_job("get")
        self.assertNotEqual(get_id, disk_id)
        self.store.finish(get_id, False)
        self.assertFalse(get_result.result(timeout=2))
        self.assertTrue(self.store.receipts.empty())
        self.store.finish(disk_id)
        self.assertEqual(self.store.receipts.get(timeout=2), "disk")

    def test_reset_and_close_wait_for_the_last_offload_receipt(self):
        finish = self.store.finish_offload
        for operation in ("reset", "close"):
            with self.subTest(operation=operation):
                entered = Event()
                release = Event()

                def last_receipt(plan, success):
                    if plan == "last":
                        entered.set()
                        if not release.wait(timeout=5):
                            raise TimeoutError("test did not release the last receipt")
                    finish(plan, success)

                self.store.finish_offload = last_receipt
                self.store.add_plan("first")
                self.store.add_plan("last")
                # Close joins a background drain. Reset starts one itself.
                if operation == "close":
                    self.linker.num_completed_offloads()
                with ThreadPoolExecutor(max_workers=1) as executor:
                    draining = executor.submit(getattr(self.linker, operation))
                    try:
                        for expected in ("first", "last"):
                            job_id, plan = self.next_job("disk")
                            self.assertEqual(plan, expected)
                            self.assertFalse(draining.done())
                            self.store.finish(job_id)
                        self.assertTrue(entered.wait(timeout=2))
                        with self.assertRaises(TimeoutError):
                            draining.result(timeout=0.05)
                        self.assertEqual(self.store.receipts.get_nowait(), "first")
                        self.assertTrue(self.store.receipts.empty())
                        if operation == "close":
                            with self.assertRaisesRegex(RuntimeError, "closing"):
                                self.linker.offload((object(),))
                    finally:
                        release.set()
                    draining.result(timeout=2)
                self.assertEqual(self.store.receipts.get_nowait(), "last")
                self.assertEqual(self.linker._closed, operation == "close")
                self.assertEqual(self.linker._closing, operation == "close")

    def test_non_owner_can_reset_and_close_without_a_store_scheduler(self):
        with patch.object(
            self.module.store_api, "create_store", return_value=(None, self.store)
        ):
            self.make_tp_linker(rank=1, shared_shards=False)

        self.linker.reset()
        self.linker.close()
        self.assertTrue(self.linker._closed)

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


if __name__ == "__main__":
    unittest.main()
