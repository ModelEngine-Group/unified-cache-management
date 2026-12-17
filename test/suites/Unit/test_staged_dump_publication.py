# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast
import importlib.util
import sys
import tempfile
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

_SOURCE = Path(__file__).resolve().parents[3] / "ucm/integration/vllm/staged_dump.py"
_SPEC = importlib.util.spec_from_file_location("ucm_staged_dump_test", _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
DumpPublications = _MODULE.DumpPublications
WorkerDump = _MODULE.WorkerDump


def connector_methods(filename, class_name, methods, **symbols):
    source = _SOURCE.with_name(filename)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", "") == class_name)
    module = ast.parse("from __future__ import annotations")
    module.body.extend(
        node for node in tree.body
        if getattr(node, "name", "") == "_full_graph_without_layer_hooks"
    )
    module.body.extend(node for node in cls.body if getattr(node, "name", "") in methods)
    namespace = {"time": _MODULE.time, "logger": Mock(), "ucmmetrics": Mock(), **symbols}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


class Files:
    def __init__(self, root):
        self.root = root
        self.archived = root / "block"
        self.dram = None

    def staged(self, generation):
        return self.root / f"block.tmp.{generation}"

    def finish_staged_files(self, keys, generation, commit):
        assert keys == [b"block"]
        staged = self.staged(generation)
        if commit:
            if not staged.exists():
                return False
            staged.replace(self.archived)
        else:
            staged.unlink(missing_ok=True)
        return True

    def load(self):
        return self.dram if self.dram is not None else self.archived.read_bytes()


class Ticket:
    def __init__(self, files):
        self.files = files
        self.io_result = 1

    def result(self):
        return self.io_result

    def finish(self, commit):
        if commit:
            self.files.dram = self.files.archived.read_bytes()


class StagedDumpPublicationTest(unittest.TestCase):
    def test_connector_direct_and_layerwise_preserve_rank_keys_and_shard_indices(self):
        source = _SOURCE.with_name("ucm_connector.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        direct = next(node for node in tree.body if getattr(node, "name", "") == "UCMDirectConnector")
        names = {
            "_bind_staged_dumps",
            "_rank_store_block_ids",
            "_staged_dump_geometry",
            "_submit_staged_dumps",
            "_submit_staged_rows",
        }
        namespace = {
            "WorkerDump": WorkerDump,
            "PendingDumpTask": lambda *args, **kwargs: (args, kwargs),
            "UCMConnectorMetadata": object,
            "time": _MODULE.time,
            "np": np,
        }
        for node in direct.body:
            if getattr(node, "name", "") in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        for layerwise in (False, True):
            for mla in (False, True):
                submitted = []

                def submit(keys, shards, pointers, event, generation):
                    submitted.append((keys.copy(), shards, pointers.copy(), generation))
                    return object(), None

                def extract(blocks, layer_first=False):
                    return np.array([[[101]], [[102]]] if layer_first else [[101, 102]])

                connector = SimpleNamespace(
                    use_layerwise=layerwise,
                    layer_ids=[4, 5],
                    first_layer_id=4,
                    _is_pp=True,
                    is_mla=mla,
                    tp_rank=1,
                    tp_size=2,
                    request_hasher=lambda key: key + b".tp1",
                    _staged_worker_dumps={},
                    _staged_dump_timeout=10,
                    _pending_dump_tasks=[],
                    kv_cache_layout=SimpleNamespace(extract_block_addrs=extract),
                    store=SimpleNamespace(dump_staged_data=submit),
                    _get_event_handle=lambda: 0,
                    _get_rank_dump_blocks=lambda request: ([b"block"], [2]),
                )
                connector._rank_store_block_ids = lambda keys: namespace[
                    "_rank_store_block_ids"
                ](connector, keys)
                connector._staged_dump_geometry = lambda request: namespace[
                    "_staged_dump_geometry"
                ](connector, request)
                connector._submit_staged_rows = lambda *args: namespace[
                    "_submit_staged_rows"
                ](connector, *args)
                meta = SimpleNamespace(
                    dump_decisions={}, staged_dumps={"request": 42}, request_meta={"request": None}
                )
                namespace["_bind_staged_dumps"](connector, meta)
                for layer in ([4, 5, 5] if layerwise else [None]):
                    namespace["_submit_staged_dumps"](connector, meta, layer)
                store_key = b"block" if mla else b"block.tp1"
                self.assertEqual([item[0] for item in submitted], [[store_key]] * len(submitted))
                self.assertEqual([item[1] for item in submitted], [[0], [1]] if layerwise else [[0]])
                self.assertEqual({item[3] for item in submitted}, {42})

    def test_nonwriter_failure_prevents_archive_and_does_not_unmask_old_bad_copy(self):
        scheduler = DumpPublications(2, 10)
        scheduler.quarantine([b"block"])
        gen = scheduler.reserve("request", [b"block"], True)
        scheduler.update({gen: {0: True}}, {})
        self.assertEqual(scheduler.decisions(), {})
        with tempfile.TemporaryDirectory() as root:
            files = Files(Path(root))
            files.archived.write_bytes(b"old")
            files.staged(gen).write_bytes(b"bad")
            scheduler.update({gen: {1: False}}, {})
            stage = WorkerDump(gen, [b"block"], 2, 0, shards={0}, sealed=True)
            stage.decision = scheduler.decisions()[gen]
            self.assertFalse(stage.finish(files))
            self.assertFalse(files.staged(gen).exists())
            self.assertEqual(files.archived.read_bytes(), b"old")
            scheduler.update({}, {gen: {0: False, 1: False}})
            self.assertEqual(scheduler.prefix([b"block"]), [])

    def test_restored_copy_is_readable_after_dram_eviction(self):
        scheduler = DumpPublications(2, 10)
        scheduler.quarantine([b"block"])
        gen = scheduler.reserve("restored", [b"block"], False)
        scheduler.update({gen: {0: True, 1: True}}, {})
        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(1) as executor:
            files = Files(Path(root))
            files.archived.write_bytes(b"old")
            ticket = Ticket(files)
            ticket.io_result = 0
            stage = WorkerDump(
                gen, [b"block"], 1, _MODULE.time.monotonic() + 10, sealed=True, tickets={0: ticket}
            )
            stage.decision = scheduler.decisions()[gen]
            stage.advance(files, executor)
            self.assertIsNone(stage.finalizing)
            files.staged(gen).write_bytes(b"fixed")
            stage.shards.add(0)
            ticket.io_result = 1
            stage.advance(files, executor)
            self.assertTrue(stage.finalizing.result(timeout=2))
            scheduler.update({}, {gen: {0: True}})
            self.assertEqual(scheduler.prefix([b"block"]), [])
            scheduler.update({}, {gen: {1: True}})
            self.assertEqual(scheduler.prefix([b"block"]), [b"block"])
            self.assertEqual(files.load(), b"fixed")
            files.dram = None
            self.assertEqual(files.load(), b"fixed")

    def test_missing_archive_does_not_clear_quarantine(self):
        scheduler = DumpPublications(1, 10)
        scheduler.quarantine([b"block"])
        gen = scheduler.reserve("request", [b"block"], False)
        scheduler.update({gen: {0: True}}, {})
        with tempfile.TemporaryDirectory() as root:
            files = Files(Path(root))
            files.archived.write_bytes(b"old")
            stage = WorkerDump(gen, [b"block"], 1, 0, shards={0}, sealed=True)
            stage.decision = scheduler.decisions()[gen]
            self.assertFalse(stage.finish(files))
            scheduler.update({}, {gen: {0: False}})
            self.assertEqual(scheduler.prefix([b"block"]), [])

    def test_late_read_failure_and_duplicate_writer_keep_fence(self):
        scheduler = DumpPublications(1, 10)
        scheduler.quarantine([b"block"])
        gen = scheduler.reserve("restored", [b"block"], False)
        self.assertIsNone(scheduler.reserve("duplicate", [b"block"], False))
        scheduler.update({gen: {0: True}}, {})
        self.assertTrue(scheduler.decisions()[gen])
        scheduler.quarantine([b"block"])
        scheduler.update({}, {gen: {0: True}})
        self.assertEqual(scheduler.prefix([b"block"]), [])
        self.assertIsNotNone(scheduler.reserve("next", [b"block"], False))

    def test_control_only_step_drops_staging_without_wait_for_save(self):
        scheduler = DumpPublications(2, 10)
        gen = scheduler.reserve("last_request", [b"block"], True)
        scheduler.update({gen: {0: True, 1: False}}, {})
        self.assertTrue(scheduler.needs_control_step())
        decision = scheduler.decisions()[gen]
        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(1) as executor:
            files = Files(Path(root))
            files.staged(gen).write_bytes(b"bad")
            # No wait_for_save call happened on the control-only step.
            stage = WorkerDump(gen, [b"block"], 1, _MODULE.time.monotonic() + 10)
            stage.decision = decision
            stage.advance(files, executor)
            self.assertFalse(stage.finalizing.result(timeout=2))
            self.assertFalse(files.staged(gen).exists())
            self.assertFalse(files.archived.exists())
            scheduler.update({}, {gen: {0: False}})
            self.assertTrue(scheduler.needs_control_step())
            scheduler.update({}, {gen: {1: False}})
            self.assertFalse(scheduler.needs_control_step())

    def test_stalled_control_expires_without_releasing_the_key(self):
        scheduler = DumpPublications(2, 10)
        gen = scheduler.reserve("stalled", [b"block"], True)
        scheduler.jobs[gen].deadline -= 30
        self.assertFalse(scheduler.needs_control_step())
        self.assertFalse(scheduler.decisions()[gen])
        self.assertEqual(scheduler.prefix([b"block"]), [])
        scheduler.update({}, {gen: {0: False, 1: False}})
        self.assertEqual(scheduler.prefix([b"block"]), [b"block"])
        self.assertIsNone(scheduler.reserve("stalled", [b"later"], False))
        self.assertIsNotNone(scheduler.reserve("recomputed", [b"later"], False))

    def test_late_load_success_reopens_request_after_staging_was_discarded(self):
        scheduler = DumpPublications(2, 10)
        old = scheduler.reserve("r", [b"C"], True)
        scheduler.update({old: {0: True}}, {})
        scheduler.jobs[old].deadline -= 20
        self.assertFalse(scheduler.decisions()[old])
        scheduler.update({}, {old: {0: False, 1: False}})
        self.assertNotIn(old, scheduler.jobs)
        self.assertIsNone(scheduler.reserve("r", [b"E"], False))
        methods = connector_methods(
            "ucm_connector.py", "UCMDirectConnector", {"_vote_staged_dump"},
            get_world_group=lambda: SimpleNamespace(rank=1),
        )
        worker = SimpleNamespace(
            _staged_worker_dumps={}, _connector_worker_meta=SimpleNamespace(dump_votes={})
        )
        methods["_vote_staged_dump"](worker, old, True)
        scheduler.update(worker._connector_worker_meta.dump_votes, {})
        self.assertIsNotNone(scheduler.reserve("r", [b"E"], False))
        self.assertNotIn(old, scheduler.decisions())

    def test_recompute_reuses_request_with_new_generation_and_preserves_old_fence(self):
        names = {
            "update_connector_output", "_generate_dispatch_meta",
            "_prepare_dump_publications", "_publication_plan",
            "_publication_recovery_keys", "_clear_publication_plan",
            "_defer_publication_plan", "_take_deferred_dump_range",
        }
        methods = connector_methods(
            "ucm_connector.py", "UCMDirectConnector", names,
            UCMWorkerMetadata=SimpleNamespace,
            RequestDispatchMeta=lambda load, dump, **kw: SimpleNamespace(
                load_block_ids=load, dump_block_ids=dump, **kw
            ),
        )
        scheduler = DumpPublications(2, 10)
        # vLLM's invalid-block handler has rewound to B, while UCM still
        # has the token cursor from the failed forward and the old table.
        request = SimpleNamespace(
            engine_request=SimpleNamespace(num_computed_tokens=2),
            ucm_block_ids=[b"A", b"B", b"C", b"D", b"E", b"F"],
            vllm_block_ids=[11, 12, 13, 14],
            hbm_hit_block_num=0, total_hit_block_num=2,
            token_processed=8, num_token_ids=12,
            recompute_pending=False, deferred_dump_blocks=set(),
        )
        connector = SimpleNamespace(
            requests_meta={"r": request}, _dump_publications=scheduler,
            block_size=2, cp_world_size=1, _bypassed_layers=set(),
            _vllm_config=SimpleNamespace(kv_transfer_config=SimpleNamespace(
                kv_load_failure_policy="recompute"
            )),
        )
        for name in names:
            setattr(connector, name, methods[name].__get__(connector))
        old = scheduler.reserve("r", [b"C", b"D"], True, load_blocks=[11, 12])
        scheduler.jobs[old].deadline -= 20
        self.assertFalse(scheduler.decisions()[old])

        def report(votes):
            connector.update_connector_output(SimpleNamespace(
                invalid_block_ids={12},
                kv_connector_worker_meta=SimpleNamespace(
                    unhealthy_layers=set(), missing_blocks={b"B"},
                    dump_votes=votes, dump_publications={}, load_failed_reqs={"r"},
                ),
            ))

        report({old + 1: {0: False}})
        self.assertFalse(request.recompute_pending)
        report({old: {0: False}})
        self.assertIs(connector.requests_meta["r"], request)
        self.assertEqual(request.token_processed, 2)
        retry = connector._generate_dispatch_meta(
            request, 6, [21, 22, 23, 24], full_block_table=True, computed_tokens=2
        )
        self.assertEqual(retry.load_block_ids, ([], []))
        self.assertEqual(retry.dump_block_ids, ([b"B", b"C", b"D"], [22, 23, 24]))
        connector._prepare_dump_publications({"r": retry}, (), ())
        self.assertEqual(request.deferred_dump_blocks, {1, 2, 3})

        # C/D are still fenced by the old generation. After B's new attempt,
        # a later step can register E/F independently of the old drain.
        fix = connector._generate_dispatch_meta(request, 2, [25], need_load=False)
        repairs, _ = connector._prepare_dump_publications({"r": fix}, (), ())
        self.assertEqual(fix.dump_block_ids, ([b"B"], [22]))
        self.assertNotEqual(repairs["r"], old)
        report({old: {1: True}})
        self.assertFalse(request.recompute_pending)
        tail = connector._generate_dispatch_meta(request, 2, [26], need_load=False)
        newer, decisions = connector._prepare_dump_publications({"r": tail}, (), ())
        self.assertEqual(tail.dump_block_ids, ([b"E", b"F"], [25, 26]))
        self.assertNotEqual(newer["r"], old)
        self.assertFalse(decisions[old])
        self.assertEqual(scheduler.prefix([b"C"]), [])

    def test_layerwise_full_graph_loads_before_replay_and_backfills_saves(self):
        names = {"start_load_kv", "wait_for_layer_load", "wait_for_save"}
        methods = connector_methods("ucm_connector.py", "UCMLayerWiseConnector", names)
        request = SimpleNamespace(load_block_ids=([b"A", b"B"], [11, 12]),
                                  dump_block_ids=([b"C", b"D"], [13, 14]))
        meta = SimpleNamespace(request_meta={"r": request}, staged_dumps={"r": 7})
        for mode in ("mrv1_full", "mrv2_full", "piecewise"):
            with self.subTest(mode=mode):
                dump = WorkerDump(7, [b"C", b"D"], 3, _MODULE.time.monotonic() + 10)
                connector = SimpleNamespace(
                    need_load=False, request_data=[], is_mla=True, tp_rank=0, tp_size=1,
                    first_layer_id=4, layer_ids=[4, 5, 6],
                    layer_name_to_id={"first": 4, "second": 5, "third": 6},
                    load_tasks=defaultdict(dict), _failure_req_ids=set(),
                    _get_connector_metadata=lambda: meta, _connector_metadata=meta,
                    kv_cache_layout=SimpleNamespace(
                        extract_block_addrs=Mock(), shard_size=16
                    ),
                    _rank_consistency=SimpleNamespace(wait_load=Mock()),
                    _connector_worker_meta=SimpleNamespace(mark_failed=Mock()),
                    _use_staged_dump=True, _staged_worker_dumps={7: dump},
                    _layerwise_load_bytes=0, _layerwise_layer_load_wait_duration_sum_ms=0,
                    _non_negative_ms=lambda duration: duration,
                    _record_layerwise_load_duration=lambda *args: False,
                    _layerwise_save_bytes=0, _pending_dump_tasks=[],
                    _poll_pending_dump_tasks=Mock(), _submit_staged_dumps=Mock(),
                    _seal_staged_dumps=Mock(), _async_dump_req_ids=set(),
                )
                for name in names:
                    setattr(connector, name, methods[name].__get__(connector))

                def submit(layer_id, *_):
                    connector.load_tasks[layer_id]["r"] = layer_id

                connector._submit_request_load_tasks_for_layer = submit
                context = SimpleNamespace(
                    cudagraph_runtime_mode=SimpleNamespace(
                        name="FULL" if mode == "mrv1_full" else "PIECEWISE"
                    ),
                    attn_metadata=None if mode == "mrv2_full" else {},
                )
                kwargs = {"attn_metadata": {}} if mode == "mrv2_full" else {}
                connector.start_load_kv(context, **kwargs)
                if mode == "piecewise":
                    self.assertEqual(dump.loaded_shards, set())
                    connector.wait_for_layer_load("first")
                    self.assertEqual(dump.loaded_shards, {4})
                else:
                    self.assertEqual(dump.loaded_shards, {4, 5, 6})
                connector.wait_for_save()
                if mode == "piecewise":
                    # The second task completed in the drain, after forward.
                    self.assertEqual(dump.loaded_shards, {4})
                    connector._submit_staged_dumps.assert_not_called()
                else:
                    self.assertEqual(
                        [call.args[1] for call in connector._submit_staged_dumps.call_args_list],
                        [4, 5, 6],
                    )
                connector._seal_staged_dumps.assert_called_once_with(meta)

    def test_hla_full_graph_waits_each_pair_once_and_late_drain_cannot_vote_ready(self):
        graph = connector_methods("ucm_connector.py", "UCMLayerWiseConnector", set())
        names = {
            "start_load_kv", "wait_for_layer_load", "_wait_layer_load_pair",
            "_wait_ple_on_same_layer", "_drain_unwaited_loads",
        }
        methods = connector_methods(
            "hla_connector.py", "UCMHybridLinearAttentionLayerWiseConnector", names,
            UCMConnectorMetadata=SimpleNamespace, HybridLinearAttentionLayout=SimpleNamespace,
            _full_graph_without_layer_hooks=graph["_full_graph_without_layer_hooks"],
        )
        for full in (False, True):
            with self.subTest(full=full):
                dump = WorkerDump(7, [], 0, _MODULE.time.monotonic() + 10)
                meta = SimpleNamespace(staged_dumps={"r": 7})
                connector = SimpleNamespace(
                    _get_connector_metadata=lambda: meta, _connector_metadata=meta,
                    _reset_transfer_state=Mock(), _prepare_load_plan=Mock(), need_load=True,
                    layer_order=["first", "shared", "ple"],
                    layer_pos={"first": 0, "shared": 1, "ple": 2},
                    layer_to_group={"first": 0, "shared": 0, "ple": 1},
                    layer_to_slot={"first": 0, "shared": 0, "ple": 0},
                    layer_name_to_id={"first": 4, "shared": 4, "ple": 4},
                    kv_cache_layout=SimpleNamespace(
                        ple_layer_name="ple", unpack_ple_blocks=Mock()
                    ),
                    device=SimpleNamespace(synchronize=Mock()),
                    _record_load_bytes=Mock(), _waited_layers=set(),
                    _waited_group_slots=set(), _use_staged_dump=True,
                    load_tasks={}, _load_bytes_by_pair={}, _load_bytes_total=0,
                    _ple_load_ids=defaultdict(dict), _staged_worker_dumps={7: dump},
                    _rank_consistency=SimpleNamespace(wait_load=Mock()),
                )
                for name in names:
                    setattr(connector, name, methods[name].__get__(connector))
                submitted = set()

                def submit(pos):
                    if pos >= len(connector.layer_order):
                        return
                    pair = (int(pos == 2), 0)
                    if pair not in submitted:
                        submitted.add(pair)
                        connector.load_tasks[pair] = {"r": pair}
                        if pos == 2:
                            connector._ple_load_ids[pair]["r"] = [12]

                connector._submit_layer_load = submit
                context = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(
                    name="FULL" if full else "PIECEWISE"
                ))
                connector.start_load_kv(context)
                if full:
                    self.assertEqual(dump.loaded_shards, {(0, 0), (1, 0)})
                    self.assertEqual(connector._rank_consistency.wait_load.call_count, 2)
                    connector.kv_cache_layout.unpack_ple_blocks.assert_called_once_with([12])
                else:
                    connector._drain_unwaited_loads()
                    connector._rank_consistency.wait_load.assert_called_once_with((0, 0))
                    self.assertEqual(dump.loaded_shards, set())

    def test_shutdown_waits_for_backend_to_release_staging(self):
        waiting = Event()
        completed = Event()

        class PendingTicket(Ticket):
            def wait(self):
                waiting.set()
                if not completed.wait(2):
                    raise TimeoutError("test did not release pending I/O")

        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(1) as executor:
            files = Files(Path(root))
            files.staged(7).write_bytes(b"staged")
            ticket = PendingTicket(files)
            stage = WorkerDump(7, [b"block"], 1, 0, tickets={0: ticket})
            closing = executor.submit(stage.close, files)
            try:
                self.assertTrue(waiting.wait(2))
                self.assertTrue(files.staged(7).exists())
            finally:
                completed.set()
            closing.result(timeout=2)
            self.assertFalse(files.staged(7).exists())
            self.assertFalse(files.archived.exists())

    def test_two_store_publication_keeps_fence_when_wa_archive_fails(self):
        scheduler = DumpPublications(1, 10)
        scheduler.quarantine([b"block"])
        generation = scheduler.reserve("fawa", [b"block"], True)
        scheduler.update({generation: {0: True}}, {})
        with tempfile.TemporaryDirectory() as root:
            fa_path, wa_path = Path(root) / "fa", Path(root) / "wa"
            fa_path.mkdir()
            wa_path.mkdir()
            fa, wa = Files(fa_path), Files(wa_path)
            fa.staged(generation).write_bytes(b"valid fa")
            dump = WorkerDump(
                generation, [], 0, 0, decision=scheduler.decisions()[generation]
            )
            for store in (fa, wa):
                part = WorkerDump(generation, [b"block"], 1, 0)
                part.record_submission([b"block"], [0], Ticket(store))
                dump.additional_stores[store] = part
            self.assertFalse(dump.finish(fa))
            self.assertIsNone(fa.dram)
            self.assertIsNone(wa.dram)
            scheduler.update({}, {generation: {0: False}})
            self.assertEqual(scheduler.prefix([b"block"]), [])

    def test_sparse_window_boundary_only_clears_recoverable_key(self):
        scheduler = DumpPublications(1, 10)
        scheduler.quarantine([b"interior", b"boundary"])
        generation = scheduler.reserve(
            "fawa", [b"interior", b"boundary"], False, recoverable=[b"boundary"]
        )
        scheduler.update({generation: {0: True}}, {})
        self.assertTrue(scheduler.decisions()[generation])
        scheduler.update({}, {generation: {0: True}})
        self.assertEqual(scheduler.prefix([b"interior"]), [])
        self.assertEqual(scheduler.prefix([b"boundary"]), [b"boundary"])

    def test_hla_requires_each_keys_own_shards(self):
        calls = []
        store = SimpleNamespace(
            finish_staged_files=lambda keys, generation, commit: calls.append(commit) or True
        )
        dump = WorkerDump(7, [b"attention", b"state"], 2, 0, decision=True)
        dump.record_submission([b"attention", b"state"], [0, 1], None)
        self.assertFalse(dump.finish(store))
        self.assertEqual(calls, [False])

    def test_unsupported_store_skips_dependent_dumps_across_steps(self):
        source = _SOURCE.with_name("ucm_connector.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        direct = next(node for node in tree.body if getattr(node, "name", "") == "UCMDirectConnector")
        method = next(node for node in direct.body if getattr(node, "name", "") == "_skip_unprotected_dumps")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        connector = SimpleNamespace(
            _unprotected_load_requests=set(),
            _publication_plan=lambda plan: (plan.dumps, plan.loading),
            _clear_publication_plan=lambda plan: plan.dumps.clear(),
        )
        for loading in (True, False):
            dependent = SimpleNamespace(loading=loading, dumps=[b"computed"])
            independent = SimpleNamespace(loading=False, dumps=[b"recomputed"])
            namespace["_skip_unprotected_dumps"](
                connector, {"failed": dependent, "fresh": independent}, ()
            )
            self.assertEqual(dependent.dumps, [])
            self.assertEqual(independent.dumps, [b"recomputed"])
        namespace["_skip_unprotected_dumps"](connector, {}, {"failed"})
        self.assertEqual(connector._unprotected_load_requests, set())

    def test_compressed_pipeline_keeps_its_existing_dump_policy(self):
        source = _SOURCE.with_name("ucm_connector.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        direct = next(node for node in tree.body if getattr(node, "name", "") == "UCMDirectConnector")
        guard = next(
            node
            for node in direct.body
            if getattr(node, "name", "") == "_allows_unstaged_load_guard"
        )
        namespace = {}
        exec(compile(ast.Module(body=[guard], type_ignores=[]), str(source), "exec"), namespace)
        config = {"store_pipeline": "Cache|Compress|Posix"}
        connector = SimpleNamespace(
            connector_configs=[{"ucm_connector_config": config}]
        )
        self.assertFalse(namespace["_allows_unstaged_load_guard"](connector))
        config["store_pipeline"] = "Mooncake"
        self.assertTrue(namespace["_allows_unstaged_load_guard"](connector))

    def test_cp_keeps_all_dcp_partitions_fenced_until_each_writer_reports(self):
        source = _SOURCE.with_name("ucm_connector.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        node = next(node for node in tree.body if getattr(node, "name", "") == "CPTopology")
        namespace = {"dataclass": dataclass}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        topology = namespace["CPTopology"](4, 1, 2, True)
        shards = [b"rank0", b"rank1"]
        for partition in range(2):
            key = topology.local_keys(shards, partition, [1])[0]
            owners = [
                rank for rank in range(partition, 4, 2)
                if topology.owns_dump_key(key, rank, 0)
            ]
            self.assertEqual(len(owners), 1)
        scheduler = DumpPublications(4, 10)
        scheduler.quarantine(shards)
        generation = scheduler.reserve("cp", shards, False)
        scheduler.update({generation: {rank: True for rank in range(4)}}, {})
        self.assertTrue(scheduler.decisions()[generation])
        scheduler.update({}, {generation: {rank: True for rank in range(3)}})
        self.assertEqual(scheduler.prefix(shards), [])
        scheduler.update({}, {generation: {3: False}})
        self.assertEqual(scheduler.prefix(shards), [])


if __name__ == "__main__":
    unittest.main()
