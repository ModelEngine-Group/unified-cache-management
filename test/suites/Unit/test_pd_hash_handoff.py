"""Unit tests for PD prompt hash handoff, auto ucm_dump_wa, and rolling WA pin."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HASHER_PATH = (
    Path(__file__).resolve().parents[3]
    / "ucm"
    / "integration"
    / "vllm"
    / "request_hasher.py"
)


def _load_hasher_module():
    namespace = {"__name__": "test_request_hasher_mod", "__file__": str(HASHER_PATH)}
    source = HASHER_PATH.read_text(encoding="utf-8")
    exec(compile(source, str(HASHER_PATH), "exec"), namespace)
    return namespace


def _make_request(token_ids, **extra):
    attrs = {
        "request_id": extra.pop("request_id", "req-1"),
        "all_token_ids": token_ids,
        "num_prompt_tokens": len(token_ids),
        "num_tokens": len(token_ids),
        "num_computed_tokens": len(token_ids),
        "mm_features": None,
        "lora_request": None,
        "cache_salt": None,
        "prompt_embeds": None,
        "kv_transfer_params": None,
    }
    attrs.update(extra)
    return SimpleNamespace(**attrs)


def test_pd_prompt_hash_handoff_continues_exact_decode_chain():
    mod = _load_hasher_module()
    cls = mod["RequestHasher"]
    cls.configure(0)
    hasher = cls("meta:pd-handoff")
    block_hasher = hasher.make_request_block_hasher(4)
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]

    prompt_tokens = list(range(100, 114))  # 14 tokens -> 3 full blocks
    decode_tokens = list(range(200, 210))  # +10 decode tokens -> 24 total -> 6 blocks
    full_tokens = prompt_tokens + decode_tokens

    p_req = _make_request(
        prompt_tokens,
        num_prompt_tokens=len(prompt_tokens),
        num_tokens=len(prompt_tokens),
        kv_transfer_params={"do_remote_decode": True},
    )
    p_hashes = block_hasher(p_req)
    assert len(p_hashes) == 3

    txfer = build_params(p_req, p_hashes, 4, hasher)
    assert txfer == {
        "ucm_prompt_last_hash": p_hashes[2].hex(),
        "ucm_prompt_num_blocks": 3,
        "ucm_hash_block_size": 4,
        "ucm_hash_algo": None,
    }

    d_req = _make_request(
        full_tokens,
        num_prompt_tokens=len(prompt_tokens),
        num_tokens=len(full_tokens),
        kv_transfer_params=dict(txfer),
    )
    restored = restore_hashes(d_req, 4, hasher)
    assert restored == [b"", b"", p_hashes[2]]
    restored.extend(block_hasher(d_req, restored))

    expected_full = block_hasher(_make_request(full_tokens))
    assert len(restored) == len(expected_full) == 6
    assert restored[2:] == expected_full[2:]


def test_pd_prompt_hash_handoff_guards():
    mod = _load_hasher_module()
    cls = mod["RequestHasher"]
    cls.configure(0)
    hasher = cls("meta:pd-guards")
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]

    hashes = [b"\xaa" * 16, b"\xbb" * 16]
    local_req = _make_request(
        list(range(8)), num_prompt_tokens=8, num_tokens=8, kv_transfer_params=None
    )
    assert build_params(local_req, hashes, 4, hasher) is None

    good_txfer = {
        "ucm_prompt_last_hash": hashes[1].hex(),
        "ucm_prompt_num_blocks": 2,
        "ucm_hash_block_size": 4,
        "ucm_hash_algo": None,
    }
    d_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params=good_txfer,
    )
    assert restore_hashes(d_req, 4, hasher) == [b"", hashes[1]]
    assert restore_hashes(d_req, 8, hasher) is None

    cls.configure(1)
    lookahead_hasher = cls("meta:pd-guards")
    assert restore_hashes(d_req, 4, lookahead_hasher) is None
    cls.configure(0)


class _FakeBlock:
    def __init__(self, block_id: int, is_null: bool = False):
        self.block_id = block_id
        self.is_null = is_null
        self.ref_cnt = 0 if is_null else 1


class _FakeBlockPool:
    def __init__(self, num_blocks: int = 128):
        self.blocks = [_FakeBlock(0, is_null=True)] + [
            _FakeBlock(i) for i in range(1, num_blocks)
        ]

    def touch(self, blocks):
        for b in blocks:
            b.ref_cnt += 1

    def free_blocks(self, blocks):
        for b in blocks:
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0, f"double-free on block {b.block_id}"


def _build_fawa_stub(gpu_pool=None, window_group_ids=(1,), is_kv_consumer=False):
    import ast
    import types

    from test_ucm_v41_compat import HMA_PATH, UCM_PATH

    hma_tree = ast.parse(HMA_PATH.read_text(encoding="utf-8"))
    ucm_tree = ast.parse(UCM_PATH.read_text(encoding="utf-8-sig"))
    hasher_mod = _load_hasher_module()

    cls = next(
        n for n in hma_tree.body if getattr(n, "name", None) == "UCMFAWAConnector"
    )
    hma_method_names = {
        "_release_pinned_wa_tail",
        "_wa_tail_is_live",
        "_roll_pinned_wa_tail",
        "_slice_group_block_ids",
        "_generate_dispatch_meta",
        "build_connector_meta",
        "request_finished_all_groups",
        "get_num_new_matched_tokens",
    }
    hma_nodes = [n for n in cls.body if getattr(n, "name", None) in hma_method_names]
    hma_classes = [
        n
        for n in hma_tree.body
        if getattr(n, "name", None)
        in ("FAWARequestMeta", "FAWARequestDispatchMeta", "UCMFAWAConnectorMetadata")
    ]
    ucm_helpers = [
        n
        for n in ucm_tree.body
        if getattr(n, "name", None)
        in ("_iter_cached_reqs", "_finished_decode_offload_tokens")
    ]
    ucm_cls = next(
        n for n in ucm_tree.body if getattr(n, "name", None) == "UCMDirectConnector"
    )
    ucm_method_names = {
        "_pin_dump_blocks",
        "_clear_load_failure",
        "_record_meta_preemptions",
        "_retire_finished_req_id",
        "_queue_final_dump_dispatch",
        "_should_defer_decode_dump",
        "_update_decode_dump_cooldown",
    }
    ucm_nodes = [
        n for n in ucm_cls.body if getattr(n, "name", None) in ucm_method_names
    ]

    ns = {
        "np": np,
        "Optional": object,
        "Any": object,
        "Iterable": object,
        "KVConnectorMetadata": object,
        "RequestStatus": SimpleNamespace(PREEMPTED="PREEMPTED", RUNNING="RUNNING"),
        "logger": SimpleNamespace(
            info=lambda *a, **k: None,
            info_once=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
        "ucmmetrics": SimpleNamespace(update_stats=lambda *a, **k: None),
        "build_prompt_hash_transfer_params": hasher_mod[
            "build_prompt_hash_transfer_params"
        ],
        "restore_prompt_hashes_from_transfer_params": hasher_mod[
            "restore_prompt_hashes_from_transfer_params"
        ],
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
    }
    mod = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *ucm_helpers,
            *hma_classes,
            *hma_nodes,
            *ucm_nodes,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(HMA_PATH), "exec"), ns)

    hasher_cls = hasher_mod["RequestHasher"]
    hasher_cls.configure(0)
    req_hasher = hasher_cls("meta:fawa-stub")

    stub = SimpleNamespace(
        _is_kv_consumer=is_kv_consumer,
        use_decode_offload=True,
        decode_dump_state_on_finish_only=True,
        decode_dump_step_interval=1,
        wa_dump_block_wise=True,
        persist_token_threshold=0,
        hash_block_size=4,
        prefix_replay_tokens=0,
        fa_group_ids=[0],
        window_group_ids=list(window_group_ids),
        transient_group_ids=set(),
        group_metas={
            0: SimpleNamespace(
                group_id=0, token_block_size=4, tail_blocks=1, tail_tokens=4
            ),
            1: SimpleNamespace(
                group_id=1, token_block_size=4, tail_blocks=2, tail_tokens=8
            ),
        },
        requests_meta={},
        _pending_async_load_dispatches={},
        _async_load_req_ids=set(),
        _async_dump_req_ids=set(),
        _pinned_dump_batches={},
        _next_dump_batch_id=1,
        _num_workers=1,
        _gpu_block_pool=gpu_pool,
        request_hasher=req_hasher,
        request_block_hasher=req_hasher.make_request_block_hasher(4),
    )
    for name in hma_method_names | ucm_method_names:
        setattr(stub, name, types.MethodType(ns[name], stub))
    return stub, ns


def test_rolling_wa_pin_survives_sliding_window_eviction_and_frees_cleanly():
    pool = _FakeBlockPool(64)
    stub, ns = _build_fawa_stub(gpu_pool=pool, window_group_ids=(1,))
    # Prompt = 12 tokens (3 blocks), decode advances to 16 tokens (4 blocks) then
    # finishes at 19 computed tokens (k*4 + 3) where SlidingWindowManager zeroes
    # oldest tail block of dump_end=4 (block index 2 -> physical block 12).
    tokens = list(range(20))
    req = _make_request(
        tokens,
        request_id="req-swa",
        num_prompt_tokens=12,
        num_tokens=20,
        num_computed_tokens=19,
        status="RUNNING",
    )
    meta = ns["FAWARequestMeta"](
        ucm_block_ids=stub.request_block_hasher(req),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=12,
        vllm_block_ids=([1, 2, 3, 4], [10, 11, 12, 13]),
        token_processed=12,
        request=req,
        next_dump_block=3,
        dump_wa=True,
        last_wa_dump_block=3,
    )
    stub.requests_meta["req-swa"] = meta

    # Decode step completes block 4 (computed_end_token=16 < 4*4 + 4 - 1 = 19):
    # WA is deferred to finish, so step_dump_wa is False, but blocks [12, 13] are pinned.
    dispatch = stub._generate_dispatch_meta(
        meta,
        new_tokens=4,
        new_vllm_block_ids=([], []),
        need_load=False,
        computed_tokens=12,
    )
    assert dispatch.dump_wa is False
    assert dispatch.dump_hash_end == 4
    assert meta.pinned_wa_block_end == 4
    assert meta.pinned_wa_slices == {1: [12, 13]}
    assert pool.blocks[12].ref_cnt == 2
    assert pool.blocks[13].ref_cnt == 2

    # SlidingWindowManager evicts block 12 at token 19 (ref_cnt 2 -> 1, block stays live)
    # and zeroes slot 2 in fin_blocks.
    pool.free_blocks([pool.blocks[12]])
    assert pool.blocks[12].ref_cnt == 1
    meta.token_processed = 19
    delay_free, _ = stub.request_finished_all_groups(
        req, ([1, 2, 3, 4, 5], [0, 0, 0, 13, 14])
    )
    assert delay_free is True
    assert meta.last_wa_dump_block == 4
    assert meta.pinned_wa_blocks == []

    # Next build_connector_meta adopts pre_pinned_blocks without touching them twice.
    out_meta = stub.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            finished_req_ids={"req-swa"},
            preempted_req_ids=set(),
            num_scheduled_tokens={},
        )
    )
    assert out_meta.dump_batch_id is not None
    final_dispatch = out_meta.request_meta["req-swa"]
    assert final_dispatch.dump_wa is True
    assert final_dispatch.dump_wa_tail_only is True
    assert final_dispatch.dump_vllm_block_ids[1] == [12, 13]
    assert pool.blocks[12].ref_cnt == 1  # adopted without double touch
    assert pool.blocks[13].ref_cnt == 2  # vllm(1) + adopted(1)

    # Worker finishes dump -> release batch frees pinned blocks cleanly.
    pinned_blocks, _ = stub._pinned_dump_batches.pop(out_meta.dump_batch_id)
    pool.free_blocks(pinned_blocks)
    assert pool.blocks[12].ref_cnt == 0
    assert pool.blocks[13].ref_cnt == 1


def test_auto_ucm_dump_wa_handoff_from_p_to_d():
    # P with bounded replay (window_group_ids=[]) sends ucm_dump_wa=False.
    p_stub, p_ns = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(), is_kv_consumer=False
    )
    tokens = list(range(12))
    p_req = _make_request(
        tokens,
        request_id="req-pd",
        kv_transfer_params={"do_remote_decode": True},
        status="RUNNING",
    )
    p_hashes = p_stub.request_block_hasher(p_req)
    p_stub.requests_meta["req-pd"] = p_ns["FAWARequestMeta"](
        ucm_block_ids=p_hashes,
        hbm_hit_block_num=0,
        total_hit_block_num=0,
        num_token_ids=12,
        token_processed=12,
        request=None,
    )
    _, txfer = p_stub.request_finished_all_groups(p_req, ([1, 2, 3],))
    assert txfer is not None
    assert txfer["ucm_dump_wa"] is False
    assert txfer["ucm_prompt_last_hash"] == p_hashes[-1].hex()

    # D has window_group_ids=[1], receives txfer -> automatically sets dump_wa=False
    # AND restores prompt hash without calling request_block_hasher.
    d_stub, _ = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(1,), is_kv_consumer=True
    )
    called = []
    d_stub.request_block_hasher = lambda *a, **k: called.append(a) or []
    d_req = _make_request(
        tokens,
        request_id="req-pd",
        kv_transfer_params=dict(txfer),
        status="RUNNING",
    )
    d_stub.get_num_new_matched_tokens(d_req, 0)
    assert called == []
    assert d_stub.requests_meta["req-pd"].dump_wa is False
    assert d_stub.requests_meta["req-pd"].ucm_block_ids == [b"", b"", p_hashes[-1]]

    # When P does NOT use replay (ucm_dump_wa=True), D automatically enables dump_wa=True.
    d_req2 = _make_request(
        tokens,
        request_id="req-pd-2",
        kv_transfer_params={**txfer, "ucm_dump_wa": True},
        status="RUNNING",
    )
    d_stub.get_num_new_matched_tokens(d_req2, 0)
    assert d_stub.requests_meta["req-pd-2"].dump_wa is True
