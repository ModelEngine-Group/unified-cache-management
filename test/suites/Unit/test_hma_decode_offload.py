"""CPU unit tests for decode-stage KV offload in UCMFAWAConnector (HMA)."""

import ast
import runpy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
HMA_PATH = ROOT / "ucm/integration/vllm/hma_connector.py"


@pytest.fixture
def hma():
    method_names = {
        "_supports_decode_offload",
        "_slice_group_block_ids",
        "_generate_dispatch_meta",
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "build_connector_meta",
        "request_finished_all_groups",
        "get_finished",
    }
    connector_tree = ast.parse(
        (ROOT / "ucm/integration/vllm/ucm_connector.py").read_text(encoding="utf-8-sig")
    )
    direct_class = next(
        node
        for node in connector_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMDirectConnector"
    )
    direct_methods = {
        "_skip_failed_load",
        "_clear_load_failure",
        "has_pending_push_work",
        "has_pending_block_frees",
        "_pin_dump_blocks",
        "_reap_dump_batches",
        "_collect_finished_dump_reqs",
        "update_connector_output",
    }
    base_nodes = [
        node
        for node in connector_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name
        in {"_finished_decode_offload_tokens", "DumpBatch", "UCMWorkerMetadata"}
    ]
    for node in base_nodes:
        if getattr(node, "name", None) == "UCMWorkerMetadata":
            node.bases = []
    base_nodes.extend(
        node
        for node in direct_class.body
        if getattr(node, "name", None) in direct_methods
    )
    tree = ast.parse(HMA_PATH.read_text(encoding="utf-8-sig"))
    nodes = list(base_nodes)
    for node in tree.body:
        if getattr(node, "name", None) in {
            "KVCacheGroupMeta",
            "FAWARequestMeta",
            "FAWARequestDispatchMeta",
            "UCMFAWAConnectorMetadata",
        }:
            if getattr(node, "name", None) == "UCMFAWAConnectorMetadata":
                node.bases = []
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "UCMFAWAConnector":
            node.bases = []
            node.body = [
                item
                for item in node.body
                if getattr(item, "name", None) in method_names
            ]
            nodes.append(node)

    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    pd_compat_ns = runpy.run_path(str(ROOT / "ucm/integration/vllm/pd_compat.py"))
    seed_hashes_from_pd_prompt_handoff = pd_compat_ns[
        "seed_hashes_from_pd_prompt_handoff"
    ]

    namespace = {
        "__name__": __name__,
        "dataclass": dataclass,
        "field": field,
        "Any": Any,
        "Iterable": Iterable,
        "Optional": Optional,
        "np": np,
        "logger": MagicMock(),
        "ucmmetrics": MagicMock(),
        "seed_hashes_from_pd_prompt_handoff": seed_hashes_from_pd_prompt_handoff,
        "RequestStatus": SimpleNamespace(
            PREEMPTED="PREEMPTED", FINISHED_ABORTED="FINISHED_ABORTED"
        ),
        "KVConnectorTransferResults": None,
    }
    exec(compile(module, str(HMA_PATH), "exec"), namespace)
    for name in direct_methods:
        setattr(namespace["UCMFAWAConnector"], name, namespace[name])
    return SimpleNamespace(**namespace)


def _make_fawa_connector(hma, *, use_decode_offload: bool, with_window: bool = True):
    connector = hma.UCMFAWAConnector.__new__(hma.UCMFAWAConnector)
    connector.use_decode_offload = use_decode_offload
    connector.hash_block_size = 16
    connector.persist_token_threshold = 0
    connector.load_tokens_threshold = 16
    connector.is_v41_layout = False
    if with_window:
        connector.group_metas = {
            0: hma.KVCacheGroupMeta(
                group_id=0, token_block_size=16, tail_blocks=1, tail_tokens=16
            ),
            1: hma.KVCacheGroupMeta(
                group_id=1, token_block_size=16, tail_blocks=2, tail_tokens=32
            ),
        }
        connector.fa_group_ids = [0]
        connector.window_group_ids = [1]
    else:
        connector.group_metas = {
            0: hma.KVCacheGroupMeta(
                group_id=0, token_block_size=16, tail_blocks=1, tail_tokens=16
            ),
        }
        connector.fa_group_ids = [0]
        connector.window_group_ids = []
    connector.transient_group_ids = set()
    connector.wa_dump_block_wise = False
    connector.prefix_replay_tokens = 0
    connector.requests_meta = {}
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._async_dump_req_ids = set()
    connector._gpu_block_pool = None
    connector._pinned_dump_batches = {}
    connector._next_dump_batch_id = 0
    connector._num_workers = 1
    connector._prefetch_hit_key_hotness = MagicMock()
    connector._lookup_external_hit_blocks = MagicMock(return_value=0)
    hasher_cls = runpy.run_path(str(ROOT / "ucm/integration/vllm/request_hasher.py"))[
        "RequestHasher"
    ]
    hasher = hasher_cls("test-fawa-model")
    connector.request_block_hasher = hasher.make_request_block_hasher(16)
    return connector


def test_fawa_decode_offload_capability(hma):
    assert hma.UCMFAWAConnector._supports_decode_offload() is True
    other = type("OtherFAWAConnector", (hma.UCMFAWAConnector,), {})
    assert other._supports_decode_offload() is False


@pytest.mark.parametrize("use_decode_offload", [True, False])
def test_fawa_decode_offload_dumps_fa_and_wa_blocks_filled_by_output_tokens(
    hma, use_decode_offload
):
    connector = _make_fawa_connector(hma, use_decode_offload=use_decode_offload)
    request = SimpleNamespace(
        request_id="req", status=None, all_token_ids=list(range(24)), num_tokens=24
    )
    expected_hashes = connector.request_block_hasher(
        SimpleNamespace(all_token_ids=list(range(34)))
    )
    assert len(expected_hashes) == 2

    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    prefill = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="req", block_ids=([10, 11], [20, 21]))
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], resumed_from_preemption=[]
            ),
            num_scheduled_tokens={"req": 24},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req"]
    assert prefill.dump_keys == [expected_hashes[0]]
    assert prefill.dump_vllm_block_ids == ([10], [20, 20])
    connector._async_dump_req_ids.clear()

    decode_dumps = []
    # Async scheduling appends each sampled token after build_connector_meta,
    # so block 1 (tokens 16..31) is computed on step 7 and hashed on step 8.
    for step in range(10):
        new_blocks = ([12], [22]) if step == 8 else None
        dispatch = connector.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req"],
                    new_block_ids=[new_blocks],
                    resumed_from_preemption=[False],
                ),
                num_scheduled_tokens={"req": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        ).request_meta.get("req")
        decode_dumps.append(
            ([], ())
            if dispatch is None
            else (dispatch.dump_keys, dispatch.dump_vllm_block_ids)
        )
        request.all_token_ids.append(24 + step)

    expected = [([], ())] * 10
    if use_decode_offload:
        # Default decode_dump_state_on_finish_only=True defers WA to finish.
        expected[8] = ([expected_hashes[1]], ([11], []))
        assert "req" in connector._async_dump_req_ids
    else:
        assert "req" not in connector._async_dump_req_ids
    assert decode_dumps == expected

    if use_decode_offload:
        # On request finish, the single final WA snapshot is flushed with dump_fa=False.
        delay_free, _ = connector.request_finished_all_groups(
            request, ([10, 11, 12], [20, 21, 22])
        )
        assert delay_free is True
        assert connector.has_pending_block_frees() is True
        final_meta = connector.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[], new_block_ids=[], resumed_from_preemption=[]
                ),
                num_scheduled_tokens={},
                finished_req_ids={"req"},
                preempted_req_ids=None,
            )
        )
        final_dispatch = final_meta.request_meta["req"]
        assert final_dispatch.dump_fa is False
        assert final_dispatch.dump_wa is True
        assert final_dispatch.dump_wa_tail_only is True
        assert final_dispatch.dump_keys == [expected_hashes[1]]
        assert final_dispatch.dump_vllm_block_ids == ([], [20, 21])
        connector.update_connector_output(
            SimpleNamespace(kv_connector_worker_meta=None, finished_sending={"req"})
        )
        assert connector.has_pending_block_frees() is False


def test_fawa_decode_offload_tracks_short_prompt_and_resets_on_rejected_alloc(hma):
    connector = _make_fawa_connector(hma, use_decode_offload=True, with_window=False)

    # Prompt shorter than one hash block still registers RequestMeta for decode dump.
    short_req = SimpleNamespace(
        request_id="short", status=None, all_token_ids=list(range(10)), num_tokens=10
    )
    assert connector.get_num_new_matched_tokens(short_req, 4) == (0, False)
    assert connector.requests_meta["short"].token_processed == 4

    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="short", block_ids=([10],))],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], resumed_from_preemption=[]
            ),
            num_scheduled_tokens={"short": 6},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    short_req.all_token_ids.extend(range(10, 17))
    expected_block0 = connector.request_block_hasher(short_req)[0]
    dumps = []
    for step in range(7):
        dispatch = connector.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["short"],
                    new_block_ids=[([11],) if step == 6 else None],
                    resumed_from_preemption=[False],
                ),
                num_scheduled_tokens={"short": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        ).request_meta.get("short")
        dumps.append(
            ([], ())
            if dispatch is None
            else (dispatch.dump_keys, dispatch.dump_vllm_block_ids)
        )
    assert dumps == [([], ())] * 5 + [([expected_block0], ([10],))] + [([], ())]

    # Rejected external load resets next_dump_block back to hbm_hit_block_num.
    rejected_meta = hma.FAWARequestMeta(
        ucm_block_ids=[b"f0", b"f1"],
        hbm_hit_block_num=1,
        total_hit_block_num=2,
        num_token_ids=32,
        token_processed=32,
        request=SimpleNamespace(request_id="rej", all_token_ids=list(range(32))),
        next_dump_block=2,
    )
    connector.requests_meta["rej"] = rejected_meta
    connector.update_state_after_alloc(
        SimpleNamespace(request_id="rej"),
        SimpleNamespace(get_block_ids=lambda: ([10, 11],)),
        num_external_tokens=0,
    )
    assert rejected_meta.next_dump_block == 1
    assert rejected_meta.token_processed == 16


def test_fawa_decode_offload_syncs_computed_tokens_after_mtp_rejection(hma):
    connector = _make_fawa_connector(hma, use_decode_offload=True, with_window=False)
    request = SimpleNamespace(
        request_id="req",
        status=None,
        all_token_ids=list(range(12)),
        num_tokens=12,
        num_computed_tokens=0,
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)

    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="req", block_ids=([10],), num_computed_tokens=0)
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={"req": 12},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert connector.requests_meta["req"].token_processed == 12

    # MTP schedules 3 tokens (12..14), rejects 2 -> rolls num_computed_tokens back to 13.
    request.all_token_ids.append(12)
    request.num_computed_tokens = 12
    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[None],
                resumed_from_preemption=[False],
                num_computed_tokens=[12],
            ),
            num_scheduled_tokens={"req": 3},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert connector.requests_meta["req"].token_processed == 15

    # Next step starts at rolled-back 13 with 2 tokens -> ends at 15 (< 16), no dump.
    request.all_token_ids.extend([13, 14, 15])
    request.num_computed_tokens = 13
    step2 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[None],
                resumed_from_preemption=[False],
                num_computed_tokens=[13],
            ),
            num_scheduled_tokens={"req": 2},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert "req" not in step2.request_meta
    assert connector.requests_meta["req"].token_processed == 15

    # Step starting at 15 with 3 tokens computes token 15 -> dumps block 0.
    expected_block0 = connector.request_block_hasher(request)[0]
    request.num_computed_tokens = 15
    step3 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[([11],)],
                resumed_from_preemption=[False],
                num_computed_tokens=[15],
            ),
            num_scheduled_tokens={"req": 3},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req"]
    assert step3.dump_keys == [expected_block0]
    assert step3.dump_vllm_block_ids == ([10],)
    assert connector.requests_meta["req"].token_processed == 18


def test_fawa_decode_offload_dumps_final_block_on_request_finished_and_clamps_eos(hma):
    connector = _make_fawa_connector(hma, use_decode_offload=True, with_window=True)

    # Async finish after computing slot 15 and sampling EOS at 16 (committed=16).
    req_ok = SimpleNamespace(
        request_id="req-ok",
        status=None,
        all_token_ids=list(range(17)),
        num_prompt_tokens=10,
        num_computed_tokens=17,
        num_output_placeholders=1,
    )
    connector.requests_meta["req-ok"] = hma.FAWARequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=([10, 11], [20, 21]),
        request=req_ok,
        next_dump_block=0,
    )
    assert connector.request_finished_all_groups(req_ok, ([10, 11], [20, 21])) == (
        True,
        None,
    )

    # EOS at token 15 without computing slot 15 (or rejected MTP draft at 15).
    req_eos = SimpleNamespace(
        request_id="req-eos",
        status=None,
        all_token_ids=list(range(16)),
        num_prompt_tokens=10,
        num_computed_tokens=15,
        num_output_placeholders=0,
    )
    connector.requests_meta["req-eos"] = hma.FAWARequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=([30], [40]),
        request=req_eos,
        next_dump_block=0,
    )
    assert connector.request_finished_all_groups(req_eos, ([30], [40])) == (
        False,
        None,
    )

    expected_block0 = connector.request_block_hasher(
        SimpleNamespace(all_token_ids=list(range(16)))
    )
    meta = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={},
            finished_req_ids={"req-ok", "req-eos"},
            preempted_req_ids=None,
        )
    )
    assert list(meta.request_meta) == ["req-ok"]
    assert meta.request_meta["req-ok"].dump_keys == expected_block0
    assert meta.request_meta["req-ok"].dump_vllm_block_ids == ([10], [20, 20])
    assert not connector._async_dump_req_ids

    # Worker get_finished flushes wait_for_save on a no-forward step.
    worker = hma.UCMFAWAConnector.__new__(hma.UCMFAWAConnector)
    worker.use_decode_offload = True
    worker._wait_for_save_called = False
    worker._connector_metadata = meta
    worker._get_connector_metadata = lambda: meta
    worker._pending_fawa_loads = {}
    worker._failed_fawa_loads = set()
    worker._async_dump_req_ids = set()
    worker._dump_batches = []
    worker._finished_dumping_req_ids = set()
    worker._poll_pending_fawa_loads = lambda: set()
    worker._rank_consistency = MagicMock()
    worker.wait_for_save = MagicMock(
        side_effect=lambda: (
            setattr(worker, "_wait_for_save_called", True),
            worker._async_dump_req_ids.add("req-ok"),
        )
    )
    sending, recving = worker.get_finished({"req-ok", "req-eos"})
    assert worker.wait_for_save.call_count == 1
    assert sending == {"req-ok"}
    assert recving is None


def test_fawa_final_decode_dump_pins_window_blocks_and_preserves_already_async(hma):
    class _FakeBlock:
        def __init__(self, block_id: int):
            self.block_id = block_id
            self.is_null = block_id == 0

    class _FakePool:
        def __init__(self):
            self.blocks = [_FakeBlock(i) for i in range(32)]
            self.touch_calls = []

        def touch(self, blocks):
            self.touch_calls.append([b.block_id for b in blocks])

    connector = _make_fawa_connector(hma, use_decode_offload=True, with_window=True)
    pool = _FakePool()
    connector._gpu_block_pool = pool
    connector._async_dump_req_ids.add("req-prev")

    req_prev = SimpleNamespace(
        request_id="req-prev",
        status=None,
        all_token_ids=list(range(10)),
        num_prompt_tokens=10,
        num_computed_tokens=10,
        num_output_placeholders=0,
    )
    assert connector.request_finished_all_groups(req_prev, ([5], [6])) == (True, None)
    assert "req-prev" not in connector._async_dump_req_ids

    req_final = SimpleNamespace(
        request_id="req-final",
        status=None,
        all_token_ids=list(range(17)),
        num_prompt_tokens=10,
        num_computed_tokens=17,
        num_output_placeholders=1,
    )
    connector.requests_meta["req-final"] = hma.FAWARequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=([10, 11], [20, 21]),
        request=req_final,
        next_dump_block=0,
    )
    assert connector.request_finished_all_groups(req_final, ([10, 11], [20, 21])) == (
        True,
        None,
    )

    meta = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={},
            finished_req_ids={"req-final"},
            preempted_req_ids=None,
        )
    )
    assert meta.dump_batch_id == 0
    assert pool.touch_calls == [[20]]
    assert not connector._async_dump_req_ids


@pytest.mark.parametrize(
    ("is_v41_layout", "with_window"),
    [(True, False), (False, True)],
    ids=["v41-fa-only", "v4-fa-wa"],
)
def test_fawa_kv_consumer_skips_lookup_and_offloads_post_prompt_decode_blocks(
    hma, is_v41_layout, with_window
):
    d_conn = _make_fawa_connector(hma, use_decode_offload=True, with_window=with_window)
    d_conn.is_v41_layout = is_v41_layout
    d_conn._is_kv_consumer = True

    # 24 prompt tokens (hash_block_size=16) -> block 0 already dumped by P;
    # block 1 (tokens 16..31) will be completed on D during decode.
    req = SimpleNamespace(
        request_id="req-v41-pd",
        status=None,
        all_token_ids=list(range(24)),
        num_tokens=24,
        num_prompt_tokens=24,
        num_computed_tokens=24,
    )
    expected_hashes = d_conn.request_block_hasher(
        SimpleNamespace(all_token_ids=list(range(34)))
    )
    assert len(expected_hashes) == 2

    assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
    d_conn._lookup_external_hit_blocks.assert_not_called()
    d_conn._prefetch_hit_key_hotness.assert_not_called()
    meta = d_conn.requests_meta["req-v41-pd"]
    assert meta.next_dump_block == 1
    assert meta.hbm_hit_block_num == 0
    assert meta.total_hit_block_num == 0

    # MultiConnector calls update_state_after_alloc(..., num_external_tokens=0)
    # when Mooncake owns the external recv; must not reset next_dump_block.
    d_conn.update_state_after_alloc(
        req,
        SimpleNamespace(
            get_block_ids=lambda: ([10, 11], [20, 21]) if with_window else ([10, 11],)
        ),
        num_external_tokens=0,
    )
    assert meta.next_dump_block == 1

    # First decode step enters scheduled_new_reqs with prompt blocks; must neither
    # load nor re-dump prompt block 0.
    prompt_blocks = ([10, 11], [20, 21]) if with_window else ([10, 11],)
    step0 = d_conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req-v41-pd",
                    block_ids=prompt_blocks,
                    num_computed_tokens=24,
                )
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={"req-v41-pd": 1},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert "req-v41-pd" not in step0.request_meta

    # Decode 8 more tokens (total 32 tokens) to complete block 1.
    req.all_token_ids.extend(range(24, 33))
    req.num_tokens = len(req.all_token_ids)
    req.num_computed_tokens = 31
    new_blk = ([12], [22]) if with_window else ([12],)
    step_dump = d_conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req-v41-pd"],
                new_block_ids=[new_blk],
                resumed_from_preemption=[False],
                num_computed_tokens=[31],
            ),
            num_scheduled_tokens={"req-v41-pd": 1},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req-v41-pd"]
    assert step_dump.load_keys == []
    assert step_dump.dump_keys == [expected_hashes[1]]
    assert step_dump.dump_hash_start == 1
    assert step_dump.dump_hash_end == 2
    assert step_dump.dump_vllm_block_ids == (([11], []) if with_window else ([11],))
    assert step_dump.dump_wa is False

    if with_window:
        req.num_computed_tokens = 32
        delay_free, _ = d_conn.request_finished_all_groups(
            req, ([10, 11, 12], [20, 21, 22])
        )
        assert delay_free is True
        fin = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={},
                finished_req_ids={"req-v41-pd"},
                preempted_req_ids=None,
            )
        ).request_meta["req-v41-pd"]
        assert fin.dump_fa is False
        assert fin.dump_wa is True
        assert fin.dump_wa_tail_only is True
        assert fin.dump_keys == [expected_hashes[1]]
        assert fin.dump_vllm_block_ids == ([], [20, 21])

    # kv_consumer with use_decode_offload=False is a clean no-op.
    d_noop = _make_fawa_connector(
        hma, use_decode_offload=False, with_window=with_window
    )
    d_noop.is_v41_layout = is_v41_layout
    d_noop._is_kv_consumer = True
    assert d_noop.get_num_new_matched_tokens(req, 0) == (0, False)
    assert "req-v41-pd" not in d_noop.requests_meta
    d_noop._lookup_external_hit_blocks.assert_not_called()


def test_fawa_kv_consumer_preemption_preserves_next_dump_block_and_never_loads(hma):
    d_conn = _make_fawa_connector(hma, use_decode_offload=True, with_window=False)
    d_conn.is_v41_layout = True
    d_conn._is_kv_consumer = True

    req = SimpleNamespace(
        request_id="req-preempt",
        status=None,
        all_token_ids=list(range(34)),
        num_tokens=34,
        num_prompt_tokens=20,
        num_computed_tokens=20,
    )
    assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
    d_conn.requests_meta["req-preempt"].next_dump_block = 2
    d_conn.requests_meta["req-preempt"].vllm_block_ids = ([10, 11, 12],)

    # Preempt and re-admit: next_dump_block=2 must survive and need_load stays False.
    req.status = hma.RequestStatus.PREEMPTED
    assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
    assert d_conn.requests_meta["req-preempt"].next_dump_block == 2

    # Resume with fresh block table and advance to 48 tokens -> only block 2 dumps.
    req.all_token_ids = list(range(49))
    req.num_tokens = 49
    expected_hashes = d_conn.request_block_hasher(req)
    resumed = d_conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req-preempt"],
                new_block_ids=[([50, 51, 52, 53],)],
                resumed_from_preemption=[True],
                num_computed_tokens=[47],
            ),
            num_scheduled_tokens={"req-preempt": 1},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req-preempt"]
    assert resumed.load_keys == []
    assert resumed.dump_keys == [expected_hashes[2]]
    assert resumed.dump_vllm_block_ids == ([52],)
    assert d_conn.requests_meta["req-preempt"].vllm_block_ids == ([50, 51, 52, 53],)
