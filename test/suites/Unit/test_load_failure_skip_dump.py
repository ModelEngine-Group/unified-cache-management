"""CPU regressions for skipping dumps on load failure and releasing pinned HBM."""

import ast
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
UCM_SOURCE = REPO_ROOT / "ucm/integration/vllm/ucm_connector.py"
HMA_SOURCE = REPO_ROOT / "ucm/integration/vllm/hma_connector.py"
HLA_SOURCE = REPO_ROOT / "ucm/integration/vllm/hla_connector.py"


@dataclass
class _PendingDumpTask:
    task: object
    request_ids: set[str]
    event_handle: int = 0
    wait_for_save_start_ms: float = 0.0


@dataclass
class _DumpBatch:
    request_ids: tuple[str, ...]
    tasks: list
    dump_batch_id: int | None = None
    has_unpinned_recyclable_blocks: bool = True


@dataclass
class _UCMConnectorMetadata:
    request_meta: dict
    preempted_req_ids: set[str] = field(default_factory=set)
    dump_batch_id: int | None = None


@dataclass
class _UCMFAWAConnectorMetadata:
    request_meta: dict
    preempted_req_ids: set[str] = field(default_factory=set)
    dump_batch_id: int | None = None


def _load_class_methods(
    source: Path,
    class_name: str,
    method_names: set[str],
    extra_defs: set[str] = frozenset(),
    globals_ns: dict | None = None,
):
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    body: list[ast.stmt] = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
    ]
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in extra_defs
        ):
            body.append(node)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in method_names
    ]
    cls.bases = []
    cls.decorator_list = []
    body.append(cls)
    module = ast.Module(body=body, type_ignores=[])
    ns = {
        "logger": Mock(),
        "time": time,
        "math": math,
        "np": np,
        "defaultdict": defaultdict,
        "ucmmetrics": Mock(),
        "PendingDumpTask": _PendingDumpTask,
        "DumpBatch": _DumpBatch,
        "DumpBatchTask": NS,
        "UCMConnectorMetadata": _UCMConnectorMetadata,
    }
    if globals_ns:
        ns.update(globals_ns)
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), ns)
    return ns[class_name], ns


def _make_direct_worker():
    cls, ns = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {
            "start_load_kv",
            "_submit_dump_requests",
            "_flush_finished_req_dumps",
            "wait_for_save",
            "get_finished",
            "_poll_pending_dump_tasks",
            "_wait_pending_dump_task",
            "_release_dump_event_handle",
            "_register_dump_batch",
            "_reap_dump_batches",
            "_collect_finished_dump_reqs",
            "_get_rank_dump_blocks",
            "_rank_store_block_ids",
            "_non_negative_ms",
            "_record_load_error",
            "_record_counter",
            "update_connector_output",
            "_mask_failed_dump_keys",
            "_step_dump_key_maps_for_mask",
            "_retire_step_dump_keys",
        },
        extra_defs={"_drop_null_vllm_blocks"},
    )
    obj = cls()
    obj._failure_req_ids = set()
    obj._invalid_block_ids = set()
    obj._async_dump_req_ids = set()
    obj._flushed_final_dump_req_ids = set()
    obj._pending_dump_tasks = []
    obj._pending_load_tasks = {}
    obj._finished_async_load_req_ids = set()
    obj._dump_batches = []
    obj._finished_dumping_req_ids = set()
    obj._skip_null_vllm_blocks = False
    obj._kv_cache_config = None
    obj.is_mla = True
    obj.cp_world_size = 1
    obj.tp_rank = 0
    obj.tp_size = 1
    obj.block_data_size = 16
    obj.enable_event_sync = False
    obj.device = None
    obj.store = Mock()
    obj.store.check.return_value = True
    obj._connector_worker_meta = NS(
        load_failed_reqs=set(),
        completed_dump_batches={},
        mark_failed=lambda req_id: obj._connector_worker_meta.load_failed_reqs.add(
            req_id
        ),
    )
    obj._rank_consistency = Mock()
    obj._rank_consistency.submit_load.return_value = "load_task"
    obj._rank_consistency.submit_dump.return_value = "dump_task"
    obj.kv_cache_layout = Mock()
    obj.kv_cache_layout.extract_block_addrs.side_effect = lambda blocks, **kw: np.zeros(
        (len(blocks), 1), dtype=np.uint64
    )
    obj._get_event_handle = Mock(return_value=0)
    obj._poll_pending_load_tasks = Mock(return_value=set())
    obj._select_mla_dump_blocks = lambda keys, blocks, start=0: (keys, blocks)
    return obj, ns


def _make_fawa_worker():
    direct_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {
            "_register_dump_batch",
            "_reap_dump_batches",
            "_collect_finished_dump_reqs",
            "_release_dump_event_handle",
            "_record_load_error",
            "_record_counter",
        },
    )
    fawa_cls, ns = _load_class_methods(
        HMA_SOURCE,
        "UCMFAWAConnector",
        {
            "_handle_load_err",
            "_submit_fawa_dump_plans",
            "wait_for_save",
            "_get_request_all_block_ids",
        },
        globals_ns={"UCMFAWAConnectorMetadata": _UCMFAWAConnectorMetadata},
    )
    for name in (
        "_register_dump_batch",
        "_reap_dump_batches",
        "_collect_finished_dump_reqs",
        "_release_dump_event_handle",
        "_record_load_error",
        "_record_counter",
    ):
        setattr(fawa_cls, name, getattr(direct_cls, name))

    obj = fawa_cls()
    obj.device = None
    obj.fa_store = Mock()
    obj.wa_store = Mock()
    obj.fa_group_ids = [0]
    obj.window_group_ids = [1]
    obj.dump_owner_size = 1
    obj.dump_owner_rank = 0
    obj.wa_dump_block_wise = False
    obj.file_size = {"FA": 16, "WA": 16}
    obj._failure_req_ids = set()
    obj._invalid_block_ids = set()
    obj._async_dump_req_ids = set()
    obj._flushed_final_dump_req_ids = set()
    obj._dump_batches = []
    obj._finished_dumping_req_ids = set()
    obj._rank_consistency = Mock()
    obj._connector_worker_meta = NS(
        load_failed_reqs=set(),
        completed_dump_batches={},
        mark_failed=lambda req_id: obj._connector_worker_meta.load_failed_reqs.add(
            req_id
        ),
    )
    obj._extract_fa_ptr = Mock(return_value=np.zeros((1, 1), dtype=np.uint64))
    obj._extract_wa_ptr = Mock(return_value=np.zeros((1, 1), dtype=np.uint64))
    obj._get_event_handle = Mock(return_value=0)
    obj._submit_dump_task = Mock(
        side_effect=lambda label, store, keys, *_args: NS(
            label=label,
            store=store,
            task=f"{label}_task",
            key_count=len(keys),
            event_handle=0,
        )
    )
    return obj, ns


def _make_hla_connector(layerwise: bool):
    direct_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {
            "_register_dump_batch",
            "_reap_dump_batches",
            "_collect_finished_dump_reqs",
            "_release_dump_event_handle",
            "_record_counter",
        },
    )
    hla_direct_cls, ns = _load_class_methods(
        HLA_SOURCE,
        "UCMHybridLinearAttentionConnector",
        {
            "_mark_load_failed",
            "_ensure_dump_plan",
            "_submit_direct_dump_plan",
            "wait_for_save",
        },
        globals_ns={"HybridLinearAttentionLayout": object},
    )
    if layerwise:
        hla_lw_cls, _ = _load_class_methods(
            HLA_SOURCE,
            "UCMHybridLinearAttentionLayerWiseConnector",
            {"_submit_layer_dump", "wait_for_save"},
            globals_ns={"HybridLinearAttentionLayout": object},
        )
        cls = type(
            "HLALayerWiseStub",
            (hla_lw_cls, hla_direct_cls, direct_cls),
            {},
        )
    else:
        cls = type("HLADirectStub", (hla_direct_cls, direct_cls), {})

    obj = cls()
    obj._failure_req_ids = set()
    obj._invalid_block_ids = set()
    obj._async_dump_req_ids = set()
    obj._flushed_final_dump_req_ids = set()
    obj._dump_batches = []
    obj._finished_dumping_req_ids = set()
    obj._dump_plan = None
    obj._dump_tasks = []
    obj._step_dumped_req_ids = set()
    obj._step_dumped_state = False
    obj._dumped_layers = set()
    obj._dumped_group_slots = set()
    obj._submitted_group_slots = set()
    obj._waited_group_slots = set()
    obj._deferred_dump_layers = set()
    obj._state_group_ids = {1}
    obj.is_save = False
    obj._save_bytes_total = 0
    obj.need_load = False
    obj.device = None
    obj.store = Mock()
    obj.store.check.return_value = False
    obj._rank_consistency = Mock()
    obj._rank_consistency.submit_dump.return_value = "hla_dump_task"
    obj._connector_worker_meta = NS(
        load_failed_reqs=set(),
        completed_dump_batches={},
        mark_failed=lambda req_id: obj._connector_worker_meta.load_failed_reqs.add(
            req_id
        ),
    )
    obj._scope_blocks = lambda ucm, vllm, gids, _n, is_dump: (
        list(ucm),
        list(ucm),
        list(vllm),
        list(gids),
    )
    obj._keep_owned = lambda c, s, v, g: (c, s, v, g)
    obj._get_event_handle = Mock(return_value=0)
    obj._acquire_dump_event_handle = Mock(return_value=(0, False))
    obj._track_dump_event_ref = Mock()
    obj._record_load_bytes = Mock()
    obj.kv_cache_layout = NS(
        direct_group_bytes={0: 16, 1: 16},
        layer_column_bytes={"l0": 16, "l1": 16},
        extract_block_addrs=lambda blocks, _gids: np.zeros(
            (len(blocks), 1), dtype=np.uint64
        ),
        extract_layer_addrs=lambda _layer, blocks: np.zeros(
            (len(blocks), 1), dtype=np.uint64
        ),
    )
    return obj, ns


@pytest.mark.parametrize("fail_phase", ["submit", "wait"])
def test_direct_load_failure_skips_dump_and_still_releases_delay_free(fail_phase):
    worker, ns = _make_direct_worker()
    if fail_phase == "submit":

        def submit_load(_store, by_req, *_args, **_kwargs):
            if "bad" in by_req:
                raise RuntimeError("store submit failed")
            return "ok_load"

        worker._rank_consistency.submit_load.side_effect = submit_load
    else:

        def submit_load(_store, by_req, *_args, **_kwargs):
            return "bad_load" if "bad" in by_req else "ok_load"

        def wait_load(task):
            if task == "bad_load":
                raise RuntimeError("store wait failed")

        worker._rank_consistency.submit_load.side_effect = submit_load
        worker._rank_consistency.wait_load.side_effect = wait_load

    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_async=False,
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_block_start=0,
            ),
            "good": NS(
                load_async=False,
                load_block_ids=([b"lg"], [3]),
                dump_block_ids=([b"dg"], [4]),
                dump_block_start=0,
            ),
        }
    )
    worker._get_connector_metadata = lambda: meta

    worker.start_load_kv(None)
    assert "bad" in worker._failure_req_ids
    assert "bad" in worker._connector_worker_meta.load_failed_reqs

    worker.wait_for_save()
    worker._rank_consistency.submit_dump.assert_called_once()
    submitted_by_req = worker._rank_consistency.submit_dump.call_args.args[1]
    assert set(submitted_by_req) == {"good"}
    assert "bad" not in submitted_by_req

    # Even though "bad" skipped dump, vLLM may have set delay_free_blocks=True
    # in request_finished() before update_connector_output(); get_finished() must
    # still report finished_sending={"bad"} without waiting on "good"'s dump.
    worker.store.check.return_value = False
    finished_sending, finished_recving = worker.get_finished({"bad"})
    assert finished_sending == {"bad"}
    assert finished_recving is None
    assert len(worker._pending_dump_tasks) == 1
    assert worker._pending_dump_tasks[0].request_ids == {"good"}


def test_register_dump_batch_reports_empty_pinned_batch_immediately():
    worker, _ = _make_direct_worker()
    worker._register_dump_batch((), [], dump_batch_id=7)
    assert worker._dump_batches == []
    assert worker._connector_worker_meta.completed_dump_batches == {7: 1}


def test_layerwise_load_failure_registers_async_dump_req_for_hbm_release():
    direct_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {
            "get_finished",
            "_track_async_dump_requests",
            "_wait_pending_dump_task",
            "_release_dump_event_handle",
            "_poll_pending_dump_tasks",
            "_non_negative_ms",
        },
    )
    lw_cls, ns = _load_class_methods(
        UCM_SOURCE,
        "UCMLayerWiseConnector",
        {
            "_flush_undumped_layers",
            "_flush_finished_req_dumps",
            "wait_for_save",
            "_get_step_dump_plan",
            "_dspark_draft_layers",
            "save_kv_layer",
            "_submit_layerwise_dump_task",
        },
    )
    cls = type("LWStub", (lw_cls, direct_cls), {})
    obj = cls()
    obj.use_decode_offload = False
    obj._vllm_config = NS(speculative_config=None)
    obj.is_mla = True
    obj.tp_rank = 0
    obj.tp_size = 1
    obj._is_pp = False
    obj.first_layer_id = 0
    obj.layer_name_to_id = {"l0": 0, "l1": 1}
    obj.kv_cache_layout = NS(
        shard_size=8,
        extract_block_addrs=lambda blocks, **_kw: np.zeros(
            (2, len(blocks), 1), dtype=np.uint64
        ),
    )
    obj._get_rank_dump_blocks = lambda req: req.dump_block_ids
    obj._get_event_handle = Mock(return_value=0)
    obj._poll_pending_load_tasks = Mock(return_value=set())
    obj.device = None
    obj.store = Mock()
    obj.store.check.return_value = False
    obj._rank_consistency = Mock()
    obj._rank_consistency.submit_dump.return_value = "lw_l0_task"
    obj._pending_dump_tasks = []
    obj._layerwise_save_bytes = 0
    obj.dump_total_ptrs = None
    obj._dumped_layer_ids = set()
    obj._failure_req_ids = set()
    obj._async_dump_req_ids = set()
    obj._flushed_final_dump_req_ids = set()
    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_block_start=0,
            ),
        }
    )
    obj._connector_metadata = meta
    obj._get_connector_metadata = lambda: meta

    # Layer 0 succeeds and submits shard 0; layer 1 fails load -> skips shard 1.
    obj.save_kv_layer("l0", None, None)
    assert obj._rank_consistency.submit_dump.call_count == 1
    obj._failure_req_ids.add("bad")
    obj.save_kv_layer("l1", None, None)
    assert obj._rank_consistency.submit_dump.call_count == 1

    obj.wait_for_save()
    assert "bad" in obj._async_dump_req_ids
    # get_finished() must wait layer 0's pending DMA task and then return finished_sending.
    sending, recving = obj.get_finished({"bad"})
    assert sending == {"bad"}
    assert recving is None
    obj._rank_consistency.wait_dump.assert_called_once_with("lw_l0_task")


def test_fawa_all_failed_skips_dump_and_unpins_batch_same_step():
    worker, ns = _make_fawa_worker()
    meta = ns["UCMFAWAConnectorMetadata"](
        {
            "bad": NS(
                load_keys=[b"lk"],
                load_vllm_block_ids=([1], [2]),
                dump_keys=[b"dk"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([3], [4]),
                dump_fa=True,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
        },
        dump_batch_id=11,
    )
    worker._get_connector_metadata = lambda: meta

    worker._handle_load_err("bad")
    assert "bad" in worker._failure_req_ids

    worker.wait_for_save()
    worker._submit_dump_task.assert_not_called()
    assert worker._connector_worker_meta.completed_dump_batches == {11: 1}
    assert "bad" in worker._async_dump_req_ids
    assert worker._collect_finished_dump_reqs({"bad"}) == {"bad"}


def test_fawa_mixed_batch_skips_failed_and_dumps_healthy():
    worker, ns = _make_fawa_worker()
    meta = ns["UCMFAWAConnectorMetadata"](
        {
            "bad": NS(
                load_keys=[b"lb"],
                load_vllm_block_ids=([1], [2]),
                dump_keys=[b"db"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([3], [4]),
                dump_fa=True,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
            "good": NS(
                load_keys=[b"lg"],
                load_vllm_block_ids=([5], [6]),
                dump_keys=[b"dg"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([7], [8]),
                dump_fa=True,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
        },
        dump_batch_id=12,
    )
    worker._get_connector_metadata = lambda: meta

    worker._handle_load_err("bad")
    worker.wait_for_save()

    assert worker._submit_dump_task.call_count == 2
    for call in worker._submit_dump_task.call_args_list:
        assert call.args[2] == [b"dg"]
    assert worker._connector_worker_meta.completed_dump_batches == {}
    assert len(worker._dump_batches) == 1
    assert worker._dump_batches[0].request_ids == ("good",)
    # "bad" is not blocked on "good"'s in-flight dump batch.
    worker.fa_store.check.return_value = False
    worker.wa_store.check.return_value = False
    assert worker._collect_finished_dump_reqs({"bad"}) == {"bad"}


def test_hla_direct_load_failure_skips_dump_and_unpins_state_batch():
    worker, ns = _make_hla_connector(layerwise=False)
    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_group_ids=[1],
                dump_full_attn_count=0,
            ),
        },
        dump_batch_id=21,
    )
    worker._connector_metadata = meta
    worker._get_connector_metadata = lambda: meta

    worker._mark_load_failed(meta, "bad")
    worker.wait_for_save()

    worker._rank_consistency.submit_dump.assert_not_called()
    assert worker._connector_worker_meta.completed_dump_batches == {21: 1}
    assert "bad" in worker._async_dump_req_ids
    assert worker._collect_finished_dump_reqs({"bad"}) == {"bad"}


def test_hla_layerwise_mid_layer_failure_rebuilds_plan_and_drains_submitted_dma():
    worker, ns = _make_hla_connector(layerwise=True)
    worker.layer_order = ["l0", "l1"]
    worker.layer_to_group = {"l0": 0, "l1": 0}
    worker.layer_to_slot = {"l0": 0, "l1": 1}
    worker._submit_unowned_slot_dumps = Mock()
    worker._submit_commit_dump = Mock()

    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
            "good": NS(
                load_block_ids=([b"lg"], [3]),
                dump_block_ids=([b"dg"], [4]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
        },
        dump_batch_id=22,
    )
    worker._connector_metadata = meta
    worker._get_connector_metadata = lambda: meta

    # Layer 0 succeeds and dumps both "bad" and "good".
    worker._submit_layer_dump("l0")
    assert worker._rank_consistency.submit_dump.call_args.args[2] == [b"db", b"dg"]

    # Layer 1 fails load for "bad" -> invalidates cached _dump_plan.
    worker._mark_load_failed(meta, "bad")
    assert worker._dump_plan is None

    # wait_for_save catches up l1 + commit for "good" only, while keeping "bad"
    # in the batch's request_ids so l0's DMA drains before freeing "bad"'s HBM.
    worker.wait_for_save()
    l1_keys = worker._rank_consistency.submit_dump.call_args.args[2]
    assert l1_keys == [b"dg"]
    worker._submit_commit_dump.assert_called_once()
    assert len(worker._dump_batches) == 1
    assert set(worker._dump_batches[0].request_ids) == {"bad", "good"}
    assert {"bad", "good"} <= worker._async_dump_req_ids
    # While l0 DMA is still running, "bad" must not be freed early.
    assert worker._collect_finished_dump_reqs({"bad"}) == set()
    # Once DMA finishes, both "bad" and the pinned batch release cleanly.
    worker.store.check.return_value = True
    assert worker._collect_finished_dump_reqs(set()) == {"bad"}
    assert worker._connector_worker_meta.completed_dump_batches == {22: 1}


def test_hla_layerwise_layer0_failure_all_failed_skips_commit_and_unpins_immediately():
    worker, ns = _make_hla_connector(layerwise=True)
    worker.layer_order = ["l0", "l1"]
    worker.layer_to_group = {"l0": 0, "l1": 0}
    worker.layer_to_slot = {"l0": 0, "l1": 1}
    worker._submit_unowned_slot_dumps = Mock()
    worker._submit_commit_dump = Mock()

    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_group_ids=[1],
                dump_full_attn_count=0,
            ),
        },
        dump_batch_id=23,
    )
    worker._connector_metadata = meta
    worker._get_connector_metadata = lambda: meta

    worker._mark_load_failed(meta, "bad")
    worker.wait_for_save()

    worker._rank_consistency.submit_dump.assert_not_called()
    worker._submit_unowned_slot_dumps.assert_not_called()
    worker._submit_commit_dump.assert_not_called()
    assert worker._connector_worker_meta.completed_dump_batches == {23: 1}
    assert "bad" in worker._async_dump_req_ids
    assert worker._collect_finished_dump_reqs({"bad"}) == {"bad"}


def test_partial_rank_load_failure_unpins_only_after_all_ranks_and_acks_sending():
    # Rank 0 fails load and skips dump; Rank 1 succeeds and submits async dump.
    rank0, ns = _make_fawa_worker()
    rank1, _ = _make_fawa_worker()
    meta = ns["UCMFAWAConnectorMetadata"](
        {
            "req": NS(
                load_keys=[b"lk"],
                load_vllm_block_ids=([1], [2]),
                dump_keys=[b"dk"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([3], [4]),
                dump_fa=True,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
        },
        dump_batch_id=31,
    )
    rank0._get_connector_metadata = lambda: meta
    rank1._get_connector_metadata = lambda: meta

    # Scheduler pinned WA block for 2 workers.
    sched, _ = _make_direct_worker()
    sched.use_layerwise = False
    sched.supports_failed_recving = False
    sched._bypassed_layers = set()
    sched._load_failed_req_ids = set()
    sched.requests_meta = {"req": NS()}
    sched._pending_async_load_dispatches = {}
    sched._async_load_req_ids = set()
    sched._delay_free_req_ids = {"req"}
    pinned_block = NS(block_id=4, is_null=False)
    sched._gpu_block_pool = Mock()
    sched._pinned_dump_batches = {31: ([pinned_block], 2)}

    # Step T: rank0 fails and immediately reports batch 31; rank1's DMA is still running.
    rank0._handle_load_err("req")
    rank0.wait_for_save()
    rank1.wait_for_save()
    assert rank0._connector_worker_meta.completed_dump_batches == {31: 1}
    assert rank1._connector_worker_meta.completed_dump_batches == {}

    # Aggregated step T worker meta: only 1 of 2 workers reported -> MUST NOT unpin yet.
    step_t_meta = NS(
        load_failed_reqs={"req"},
        missing_reqs=set(),
        completed_dump_batches={31: 1},
        unhealthy_layers=None,
    )
    sched_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {
            "update_connector_output",
            "_mask_failed_dump_keys",
            "_step_dump_key_maps_for_mask",
            "_retire_step_dump_keys",
        },
        globals_ns={"UCMWorkerMetadata": type(step_t_meta)},
    )
    sched_cls.update_connector_output(
        sched,
        NS(
            finished_sending=set(),
            failed_recving=set(),
            kv_connector_worker_meta=step_t_meta,
        ),
    )
    sched._gpu_block_pool.free_blocks.assert_not_called()
    assert 31 in sched._pinned_dump_batches

    # Step T+1: rank0 already acks finished_sending; rank1 finishes DMA and reports both.
    rank1.fa_store.check.return_value = False
    rank1.wa_store.check.return_value = False
    assert rank0._collect_finished_dump_reqs({"req"}) == {"req"}
    assert rank1._collect_finished_dump_reqs({"req"}) == set()

    rank1.fa_store.check.return_value = True
    rank1.wa_store.check.return_value = True
    assert rank1._collect_finished_dump_reqs(set()) == {"req"}
    assert rank1._connector_worker_meta.completed_dump_batches == {31: 1}

    step_t1_meta = NS(
        load_failed_reqs=set(),
        missing_reqs=set(),
        completed_dump_batches={31: 1},
        unhealthy_layers=None,
    )
    sched_cls.update_connector_output(
        sched,
        NS(
            finished_sending={"req"},
            failed_recving=set(),
            kv_connector_worker_meta=step_t1_meta,
        ),
    )
    sched._gpu_block_pool.free_blocks.assert_called_once_with([pinned_block])
    assert 31 not in sched._pinned_dump_batches
    assert "req" not in sched._delay_free_req_ids


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_fawa_partial_rank_failure_preserves_wa_ring_idx(failing_rank):
    rank0, ns = _make_fawa_worker()
    rank1, _ = _make_fawa_worker()
    for rank_idx, worker in enumerate((rank0, rank1)):
        worker.dump_owner_size = 2
        worker.dump_owner_rank = rank_idx
        worker._get_mla_dump_slice = lambda _start: slice(None)

    meta = ns["UCMFAWAConnectorMetadata"](
        {
            "bad": NS(
                load_keys=[b"lb"],
                load_vllm_block_ids=([1], [2]),
                dump_keys=[b"db"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([3], [4]),
                dump_fa=False,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
            "good": NS(
                load_keys=[b"lg"],
                load_vllm_block_ids=([5], [6]),
                dump_keys=[b"dg"],
                dump_hash_start=0,
                dump_hash_end=1,
                dump_vllm_block_ids=([7], [8]),
                dump_fa=False,
                dump_wa=True,
                dump_wa_tail_only=True,
            ),
        },
        dump_batch_id=41,
    )
    rank0._get_connector_metadata = lambda: meta
    rank1._get_connector_metadata = lambda: meta

    failing_worker = rank0 if failing_rank == 0 else rank1
    failing_worker._handle_load_err("bad")
    rank0.wait_for_save()
    rank1.wait_for_save()

    rank0_wa_keys = [c.args[2] for c in rank0._submit_dump_task.call_args_list]
    rank1_wa_keys = [c.args[2] for c in rank1._submit_dump_task.call_args_list]
    if failing_rank == 1:
        assert rank0_wa_keys == [[b"db"]]
        assert rank1_wa_keys == [[b"dg"]]
    else:
        assert rank0_wa_keys == []
        assert rank1_wa_keys == [[b"dg"]]


def test_hla_layerwise_mid_layer_failure_preserves_unpinned_state_flag():
    worker, ns = _make_hla_connector(layerwise=True)
    worker.layer_order = ["l0", "l1"]
    worker.layer_to_group = {"l0": 1, "l1": 0}
    worker.layer_to_slot = {"l0": 0, "l1": 1}
    worker._submit_unowned_slot_dumps = Mock()
    worker._submit_commit_dump = Mock()

    meta = ns["UCMConnectorMetadata"](
        {
            "bad": NS(
                load_block_ids=([b"lb"], [1]),
                dump_block_ids=([b"db"], [2]),
                dump_group_ids=[1],
                dump_full_attn_count=0,
            ),
        },
        dump_batch_id=None,
    )
    worker._connector_metadata = meta
    worker._get_connector_metadata = lambda: meta

    worker._submit_layer_dump("l0")
    assert worker._step_dumped_state is True

    worker._mark_load_failed(meta, "bad")
    assert worker._dump_plan is None

    worker.wait_for_save()
    assert len(worker._dump_batches) == 1
    assert worker._dump_batches[0].request_ids == ("bad",)
    assert worker._dump_batches[0].has_unpinned_recyclable_blocks is True
    assert worker._step_dumped_state is False


def test_consistency_manager_enabled_by_default_for_mla():
    direct_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMDirectConnector",
        {"_consistency_manager_enabled"},
    )
    cp_cls, _ = _load_class_methods(
        UCM_SOURCE,
        "UCMCPConnector",
        {"_consistency_manager_enabled"},
    )
    assert direct_cls._consistency_manager_enabled({}, is_mla=True) is True
    assert direct_cls._consistency_manager_enabled({}, is_mla=False) is True
    disabled = {"use_consistency_manager": False}
    assert direct_cls._consistency_manager_enabled(disabled, is_mla=True) is False
    assert cp_cls._consistency_manager_enabled({}, is_mla=True) is False
