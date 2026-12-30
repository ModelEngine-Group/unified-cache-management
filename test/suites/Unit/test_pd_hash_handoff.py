"""Unit tests for PD prompt hash handoff, auto ucm_dump_wa, and decode WA liveness."""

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


def _record_warnings(mod):
    warnings = []
    mod["logger"] = SimpleNamespace(
        warning_limit=lambda msg, *args: warnings.append(msg % args if args else msg),
        warning=lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    return warnings


def test_pd_prompt_hash_handoff_continues_exact_decode_chain():
    mod = _load_hasher_module()
    warnings = _record_warnings(mod)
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
        "ucm_hash_seed": hasher.seed.hex(),
    }

    d_req = _make_request(
        full_tokens,
        num_prompt_tokens=len(prompt_tokens),
        num_tokens=len(full_tokens),
        kv_transfer_params=dict(txfer),
    )
    restored = restore_hashes(d_req, 4, hasher)
    assert restored == [b"", b"", p_hashes[2]]
    assert warnings == []
    restored.extend(block_hasher(d_req, restored))

    expected_full = block_hasher(_make_request(full_tokens))
    assert len(restored) == len(expected_full) == 6
    assert restored[2:] == expected_full[2:]


def test_pd_prompt_hash_handoff_guards():
    mod = _load_hasher_module()
    warnings = _record_warnings(mod)
    cls = mod["RequestHasher"]
    cls.configure(0)
    hasher = cls("meta:pd-guards")
    other_hasher = cls("meta:other-ns")
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]

    hashes = [b"\xaa" * 16, b"\xbb" * 16]
    local_req = _make_request(
        list(range(8)), num_prompt_tokens=8, num_tokens=8, kv_transfer_params=None
    )
    assert build_params(local_req, hashes, 4, hasher) is None
    remote_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params={"do_remote_decode": True},
    )
    assert build_params(remote_req, hashes, 4, None) is None

    good_txfer = {
        "ucm_prompt_last_hash": hashes[1].hex(),
        "ucm_prompt_num_blocks": 2,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": hasher.seed.hex(),
    }
    d_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params=good_txfer,
    )
    assert restore_hashes(d_req, 4, hasher) == [b"", hashes[1]]
    assert warnings == []

    # Short prompt (< 1 full block) falls back silently without warning.
    short_req = _make_request(
        list(range(3)),
        num_prompt_tokens=3,
        num_tokens=3,
        kv_transfer_params=None,
    )
    assert restore_hashes(short_req, 4, hasher) is None
    assert warnings == []

    # Mismatched P/D RequestHasher namespace seed.
    assert restore_hashes(d_req, 4, other_hasher) is None
    assert "ucm_hash_seed mismatch" in warnings[-1]

    # Missing ucm_hash_seed.
    missing_seed_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params={
            k: v for k, v in good_txfer.items() if k != "ucm_hash_seed"
        },
    )
    assert restore_hashes(missing_seed_req, 4, hasher) is None
    assert "ucm_hash_seed mismatch" in warnings[-1]

    # Missing handoff fields (e.g. proxy dropped custom kv_transfer_params).
    missing_handoff_req = _make_request(
        list(range(8)),
        num_prompt_tokens=8,
        num_tokens=8,
        kv_transfer_params={},
    )
    assert restore_hashes(missing_handoff_req, 4, hasher) is None
    assert "missing ucm_prompt_last_hash" in warnings[-1]

    # Missing local request_hasher.
    assert restore_hashes(d_req, 4, None) is None
    assert "unavailable" in warnings[-1]

    # Block size mismatch.
    assert restore_hashes(d_req, 8, hasher) is None
    assert "ucm_hash_block_size mismatch" in warnings[-1]

    # Non-zero lookahead tokens.
    cls.configure(1)
    lookahead_hasher = cls("meta:pd-guards")
    assert restore_hashes(d_req, 4, lookahead_hasher) is None
    assert "num_hash_lookahead_tokens" in warnings[-1]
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


def _build_fawa_stub(
    gpu_pool=None,
    window_group_ids=(1,),
    is_kv_consumer=False,
    group_metas=None,
    decode_dump_step_interval=1,
    hash_block_size=4,
    use_decode_offload=True,
    load_tokens_threshold=2048,
    is_v41_layout=True,
):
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
        "_prepare_step_dump_keys",
        "_commit_step_dump_keys",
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
        "resolve_peer_prompt_dump_blocks": hasher_mod[
            "resolve_peer_prompt_dump_blocks"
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

    if group_metas is None:
        group_metas = {
            0: SimpleNamespace(
                group_id=0,
                token_block_size=hash_block_size,
                tail_blocks=1,
                tail_tokens=hash_block_size,
            ),
            1: SimpleNamespace(
                group_id=1,
                token_block_size=hash_block_size,
                tail_blocks=2,
                tail_tokens=hash_block_size * 2,
            ),
        }

    stub = SimpleNamespace(
        _is_kv_consumer=is_kv_consumer,
        use_decode_offload=use_decode_offload,
        decode_dump_state_on_finish_only=True,
        decode_dump_step_interval=decode_dump_step_interval,
        _decode_dump_cooldown=0,
        wa_dump_block_wise=True,
        persist_token_threshold=0,
        load_tokens_threshold=load_tokens_threshold,
        is_v41_layout=is_v41_layout,
        use_prefetch=False,
        hash_block_size=hash_block_size,
        prefix_replay_tokens=0,
        fa_group_ids=[0],
        window_group_ids=list(window_group_ids),
        transient_group_ids=set(),
        group_metas=group_metas,
        requests_meta={},
        _pending_async_load_dispatches={},
        _async_load_req_ids=set(),
        _async_dump_req_ids=set(),
        _pinned_dump_batches={},
        _next_dump_batch_id=1,
        _num_workers=1,
        _gpu_block_pool=gpu_pool,
        request_hasher=req_hasher,
        request_block_hasher=req_hasher.make_request_block_hasher(hash_block_size),
        _skip_failed_load=lambda _rid: False,
        _prefetch_hit_key_hotness=lambda *a, **k: None,
        _lookup_external_hit_blocks=lambda _keys: 0,
        _record_counter=lambda *a, **k: None,
        _begin_step_dump_keys=lambda: 1,
        _prepare_step_dump_keys=lambda: None,
        _commit_step_dump_keys=lambda: 1,
        _should_record_step_dump_keys=lambda *_args, **_kwargs: True,
        _record_step_dump_keys=lambda *_args, **_kwargs: None,
    )
    for name in hma_method_names | ucm_method_names:
        setattr(stub, name, types.MethodType(ns[name], stub))
    return stub, ns


def test_swa_decode_dumps_tail_wa_using_resolve_block_ids():
    pool = _FakeBlockPool(num_blocks=400)
    # Mirror DS V4 Ascend bs=32 C4 state cache geometry (small block_size=2):
    # under async scheduling + MTP/DSpark, computed_end easily exceeds B + 1,
    # while SlidingWindowManager still keeps the blocks live in resolve_block_ids.
    group_metas = {
        0: SimpleNamespace(
            group_id=0, token_block_size=128, tail_blocks=1, tail_tokens=128
        ),
        1: SimpleNamespace(
            group_id=1, token_block_size=2, tail_blocks=2, tail_tokens=4
        ),
    }
    stub, ns = _build_fawa_stub(
        gpu_pool=pool,
        window_group_ids=(1,),
        group_metas=group_metas,
        hash_block_size=128,
    )
    tokens = list(range(520))
    req = _make_request(
        tokens,
        request_id="req-swa",
        num_prompt_tokens=384,
        num_tokens=520,
        num_computed_tokens=513,
        status="RUNNING",
    )
    fa_stale = [1, 2, 3, 4, 5]
    wa_stale = list(range(10, 270))
    wa_live = [0] * 250 + [300 + i for i in range(20)]
    meta = ns["FAWARequestMeta"](
        ucm_block_ids=stub.request_block_hasher(req),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=384,
        vllm_block_ids=(fa_stale, wa_stale),
        token_processed=513,
        request=req,
        next_dump_block=3,
        dump_wa=True,
        last_wa_dump_block=3,
    )
    stub.requests_meta["req-swa"] = meta
    resolved_calls = []

    def resolve_block_ids(rid):
        resolved_calls.append(rid)
        return (fa_stale, wa_live)

    output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-swa"],
            new_block_ids=[None],
            resumed_req_ids=set(),
            num_computed_tokens=[513],
        ),
        num_scheduled_tokens={"req-swa": 5},
        finished_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(resolve_block_ids=resolve_block_ids),
    )
    conn_meta = stub.build_connector_meta(output)
    dispatch = conn_meta.request_meta["req-swa"]
    assert resolved_calls == ["req-swa"]
    assert dispatch.dump_wa is True
    assert dispatch.dump_wa_tail_only is True
    assert dispatch.dump_hash_end == 4
    # Token 511 -> block index 255; tail_blocks=2 -> indices [254, 255].
    expected_wa = wa_live[254:256]
    assert dispatch.dump_vllm_block_ids[1] == expected_wa
    assert conn_meta.dump_batch_id is not None
    assert [
        b.block_id for b in stub._pinned_dump_batches[conn_meta.dump_batch_id][0]
    ] == expected_wa
    assert all(pool.blocks[bid].ref_cnt == 2 for bid in expected_wa)
    assert meta.last_wa_dump_block == 4

    # When request finishes later with those WA blocks evicted to 0, block 4's WA
    # was already dumped so request_finished_all_groups does not queue a
    # duplicate final dump (delay_free is True only for the in-flight async dump).
    meta.token_processed = 520
    delay_free, _ = stub.request_finished_all_groups(
        req, (fa_stale, [0] * len(wa_live))
    )
    assert delay_free is True
    assert not getattr(stub, "_pending_final_dump_dispatches", None)


def test_swa_decode_skips_evicted_or_unresolved_wa_blocks():
    pool = _FakeBlockPool()
    stub, ns = _build_fawa_stub(gpu_pool=pool, window_group_ids=(1,))
    tokens = list(range(20))
    req = _make_request(
        tokens,
        request_id="req-evicted",
        num_prompt_tokens=12,
        num_tokens=20,
        num_computed_tokens=16,
        status="RUNNING",
    )
    meta = ns["FAWARequestMeta"](
        ucm_block_ids=stub.request_block_hasher(req),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=12,
        vllm_block_ids=([1, 2, 3, 4], [10, 11, 12, 13]),
        token_processed=16,
        request=req,
        next_dump_block=3,
        dump_wa=True,
        last_wa_dump_block=3,
    )
    stub.requests_meta["req-evicted"] = meta
    evicted_output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-evicted"],
            new_block_ids=[None],
            resumed_req_ids=set(),
            num_computed_tokens=[16],
        ),
        num_scheduled_tokens={"req-evicted": 1},
        finished_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            resolve_block_ids=lambda _rid: ([1, 2, 3, 4], [0, 0, 0, 13])
        ),
    )
    evicted_meta = stub.build_connector_meta(evicted_output)
    dispatch = evicted_meta.request_meta["req-evicted"]
    assert dispatch.dump_keys == [meta.ucm_block_ids[3]]
    assert dispatch.dump_wa is False
    assert dispatch.dump_vllm_block_ids[1] == []
    assert evicted_meta.dump_batch_id is None
    assert meta.last_wa_dump_block == 3

    # Missing resolve_block_ids must fail closed instead of reading stale req_meta ids.
    meta.next_dump_block = 3
    meta.token_processed = 16
    no_state_output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-evicted"],
            new_block_ids=[None],
            resumed_req_ids=set(),
            num_computed_tokens=[16],
        ),
        num_scheduled_tokens={"req-evicted": 1},
        finished_req_ids=set(),
        kv_connector_block_state=None,
    )
    no_state_meta = stub.build_connector_meta(no_state_output)
    dispatch_no_state = no_state_meta.request_meta["req-evicted"]
    assert dispatch_no_state.dump_wa is False
    assert dispatch_no_state.dump_vllm_block_ids[1] == []
    assert no_state_meta.dump_batch_id is None
    assert meta.last_wa_dump_block == 3


def test_swa_decode_wa_not_deferred_by_cooldown():
    pool = _FakeBlockPool()
    stub, ns = _build_fawa_stub(
        gpu_pool=pool, window_group_ids=(1,), decode_dump_step_interval=8
    )
    stub._decode_dump_cooldown = 5
    tokens = list(range(20))
    req_wa = _make_request(
        tokens,
        request_id="req-wa",
        num_prompt_tokens=12,
        num_tokens=20,
        num_computed_tokens=16,
        status="RUNNING",
    )
    req_fa_only = _make_request(
        tokens,
        request_id="req-fa",
        num_prompt_tokens=12,
        num_tokens=20,
        num_computed_tokens=16,
        status="RUNNING",
    )
    hashes = stub.request_block_hasher(req_wa)
    stub.requests_meta["req-wa"] = ns["FAWARequestMeta"](
        ucm_block_ids=list(hashes),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=12,
        vllm_block_ids=([1, 2, 3, 4], [10, 11, 12, 13]),
        token_processed=16,
        request=req_wa,
        next_dump_block=3,
        dump_wa=True,
        last_wa_dump_block=3,
    )
    stub.requests_meta["req-fa"] = ns["FAWARequestMeta"](
        ucm_block_ids=list(hashes),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=12,
        vllm_block_ids=([21, 22, 23, 24], [30, 31, 32, 33]),
        token_processed=16,
        request=req_fa_only,
        next_dump_block=3,
        dump_wa=False,
        last_wa_dump_block=3,
    )
    output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-wa", "req-fa"],
            new_block_ids=[None, None],
            resumed_req_ids=set(),
            num_computed_tokens=[16, 16],
        ),
        num_scheduled_tokens={"req-wa": 1, "req-fa": 1},
        finished_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            resolve_block_ids=lambda rid: (
                ([1, 2, 3, 4], [0, 0, 12, 13])
                if rid == "req-wa"
                else ([21, 22, 23, 24], [0, 0, 32, 33])
            )
        ),
    )
    conn_meta = stub.build_connector_meta(output)
    assert "req-wa" in conn_meta.request_meta
    assert conn_meta.request_meta["req-wa"].dump_wa is True
    assert conn_meta.request_meta["req-wa"].dump_vllm_block_ids[1] == [12, 13]
    # FA-only request stays deferred during cooldown.
    assert "req-fa" not in conn_meta.request_meta


def test_zero_tail_window_group_does_not_suppress_live_wa_group():
    pool = _FakeBlockPool()
    group_metas = {
        0: SimpleNamespace(
            group_id=0, token_block_size=4, tail_blocks=1, tail_tokens=4
        ),
        1: SimpleNamespace(
            group_id=1, token_block_size=4, tail_blocks=2, tail_tokens=8
        ),
        2: SimpleNamespace(
            group_id=2, token_block_size=4, tail_blocks=1, tail_tokens=0
        ),
    }
    stub, ns = _build_fawa_stub(
        gpu_pool=pool, window_group_ids=(1, 2), group_metas=group_metas
    )
    tokens = list(range(20))
    req = _make_request(
        tokens,
        request_id="req-c128",
        num_prompt_tokens=12,
        num_tokens=20,
        num_computed_tokens=16,
        status="RUNNING",
    )
    meta = ns["FAWARequestMeta"](
        ucm_block_ids=stub.request_block_hasher(req),
        hbm_hit_block_num=3,
        total_hit_block_num=3,
        num_token_ids=12,
        vllm_block_ids=([1, 2, 3, 4], [10, 11, 12, 13], [0, 0, 0, 0]),
        token_processed=16,
        request=req,
        next_dump_block=3,
        dump_wa=True,
        last_wa_dump_block=3,
    )
    stub.requests_meta["req-c128"] = meta
    output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-c128"],
            new_block_ids=[None],
            resumed_req_ids=set(),
            num_computed_tokens=[16],
        ),
        num_scheduled_tokens={"req-c128": 1},
        finished_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            resolve_block_ids=lambda _rid: (
                [1, 2, 3, 4],
                [0, 0, 12, 13],
                [0, 0, 0, 0],
            )
        ),
    )
    conn_meta = stub.build_connector_meta(output)
    dispatch = conn_meta.request_meta["req-c128"]
    assert dispatch.dump_wa is True
    assert dispatch.dump_vllm_block_ids[1] == [12, 13]
    assert dispatch.dump_vllm_block_ids[2] == []
    assert meta.last_wa_dump_block == 4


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

    # When D uses a different RequestHasher namespace, D falls back to full hashing.
    d_stub_other, _ = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(1,), is_kv_consumer=True
    )
    d_stub_other.request_hasher = type(d_stub_other.request_hasher)("meta:different-ns")
    fallback_calls = []
    d_stub_other.request_block_hasher = lambda *a, **k: fallback_calls.append(a) or [
        b"\x01",
        b"\x02",
        b"\x03",
    ]
    d_req3 = _make_request(
        tokens,
        request_id="req-pd-3",
        kv_transfer_params=dict(txfer),
        status="RUNNING",
    )
    d_stub_other.get_num_new_matched_tokens(d_req3, 0)
    assert len(fallback_calls) == 1
    assert d_stub_other.requests_meta["req-pd-3"].ucm_block_ids == [
        b"\x01",
        b"\x02",
        b"\x03",
    ]


def test_pd_truncation_block_aligned_prompt_handoff_and_dump_recovery():
    """Mooncake truncates the last prompt token on P for stateful/compressed models.

    When the original prompt is block-aligned (e.g. 12 tokens = 3 blocks of 4),
    P sees 11 tokens (2 full blocks) and dumps blocks 0..1 while D sees 12 tokens
    (3 full blocks). D must accept the 2-block handoff without full re-hashing,
    incrementally hash block 2, and start dumping from block 2 so no hole forms.
    """
    mod = _load_hasher_module()
    warnings = _record_warnings(mod)
    cls = mod["RequestHasher"]
    cls.configure(0)
    hasher = cls("meta:pd-trunc")
    block_hasher = hasher.make_request_block_hasher(4)
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]
    resolve_peer_blocks = mod["resolve_peer_prompt_dump_blocks"]

    full_prompt = list(range(100, 112))  # 12 tokens -> 3 full blocks
    truncated_prompt = full_prompt[:-1]  # 11 tokens -> 2 full blocks on P
    decode_tokens = list(range(200, 208))  # +8 decode tokens -> 20 total -> 5 blocks

    p_req = _make_request(
        truncated_prompt,
        request_id="req-trunc",
        num_prompt_tokens=len(truncated_prompt),
        num_tokens=len(truncated_prompt),
        kv_transfer_params={"do_remote_decode": True},
    )
    p_hashes = block_hasher(p_req)
    assert len(p_hashes) == 2

    txfer = build_params(p_req, p_hashes, 4, hasher)
    assert txfer == {
        "ucm_prompt_last_hash": p_hashes[1].hex(),
        "ucm_prompt_num_blocks": 2,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": hasher.seed.hex(),
    }

    d_req = _make_request(
        full_prompt + decode_tokens,
        request_id="req-trunc",
        num_prompt_tokens=len(full_prompt),
        num_tokens=len(full_prompt) + len(decode_tokens),
        kv_transfer_params=dict(txfer),
    )
    restored = restore_hashes(d_req, 4, hasher)
    assert restored == [b"", p_hashes[1]]
    assert warnings == []
    assert resolve_peer_blocks(d_req, 4, 3) == 2

    restored.extend(block_hasher(d_req, restored))
    expected_full = block_hasher(_make_request(full_prompt + decode_tokens))
    assert len(restored) == len(expected_full) == 5
    assert restored[1:] == expected_full[1:]

    # End-to-end FAWA P -> D stub: D starts dumping at block 2 on its first step.
    p_stub, p_ns = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(), is_kv_consumer=False
    )
    p_stub_hashes = p_stub.request_block_hasher(p_req)
    p_stub.requests_meta["req-trunc"] = p_ns["FAWARequestMeta"](
        ucm_block_ids=p_stub_hashes,
        hbm_hit_block_num=0,
        total_hit_block_num=0,
        num_token_ids=len(truncated_prompt),
        token_processed=len(truncated_prompt),
        request=None,
    )
    _, fawa_txfer = p_stub.request_finished_all_groups(p_req, ([1, 2, 3],))
    assert fawa_txfer is not None
    assert fawa_txfer["ucm_prompt_num_blocks"] == 2

    d_stub, _ = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(1,), is_kv_consumer=True
    )
    d_fawa_req = _make_request(
        full_prompt,
        request_id="req-trunc",
        num_prompt_tokens=len(full_prompt),
        num_tokens=len(full_prompt),
        num_computed_tokens=11,
        kv_transfer_params=dict(fawa_txfer),
        status="RUNNING",
    )
    d_stub.get_num_new_matched_tokens(d_fawa_req, 0)
    d_meta = d_stub.requests_meta["req-trunc"]
    assert d_meta.next_dump_block == 2
    assert d_meta.last_wa_dump_block == 2
    assert len(d_meta.ucm_block_ids) == 3

    expected_fawa_full = d_stub.request_block_hasher(_make_request(full_prompt))
    assert d_meta.ucm_block_ids[2] == expected_fawa_full[2]

    # First scheduled step on D computes the truncated last prompt token (11 -> 12).
    step1 = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-trunc",
                block_ids=([10, 11, 12], [20, 21, 22]),
                num_computed_tokens=11,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={"req-trunc": 1},
        finished_req_ids=set(),
    )
    conn_meta = d_stub.build_connector_meta(step1)
    dispatch = conn_meta.request_meta["req-trunc"]
    assert dispatch.dump_hash_start == 2
    assert dispatch.dump_hash_end == 3
    assert dispatch.dump_keys == [expected_fawa_full[2]]
    assert d_meta.next_dump_block == 3


def test_pd_truncation_single_block_and_invalid_mismatch():
    """Single-block prompt truncated to 0 full blocks on P dumps block 0 on D,
    while genuine mismatches (>1 block gap or peer > local) still warn."""
    mod = _load_hasher_module()
    warnings = _record_warnings(mod)
    cls = mod["RequestHasher"]
    cls.configure(0)
    hasher = cls("meta:pd-trunc-edge")
    build_params = mod["build_prompt_hash_transfer_params"]
    restore_hashes = mod["restore_prompt_hashes_from_transfer_params"]
    resolve_peer_blocks = mod["resolve_peer_prompt_dump_blocks"]

    # 4-token prompt truncated to 3 tokens on P -> 0 full blocks exported.
    p_req = _make_request(
        [1, 2, 3],
        request_id="req-1blk",
        num_prompt_tokens=3,
        num_tokens=3,
        kv_transfer_params={"do_remote_decode": True},
    )
    txfer = build_params(p_req, (), 4, hasher)
    assert txfer == {
        "ucm_prompt_num_blocks": 0,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": hasher.seed.hex(),
    }

    d_req = _make_request(
        [1, 2, 3, 4],
        request_id="req-1blk",
        num_prompt_tokens=4,
        num_tokens=4,
        kv_transfer_params=dict(txfer),
    )
    assert restore_hashes(d_req, 4, hasher) is None
    assert warnings == []
    assert resolve_peer_blocks(d_req, 4, 1) == 0

    # Genuine mismatch: peer=1 vs local=3 must still warn and not alter dump start.
    bad_req = _make_request(
        list(range(12)),
        request_id="req-bad",
        num_prompt_tokens=12,
        num_tokens=12,
        kv_transfer_params={
            "ucm_prompt_last_hash": (b"\xaa" * 16).hex(),
            "ucm_prompt_num_blocks": 1,
            "ucm_hash_block_size": 4,
            "ucm_hash_seed": hasher.seed.hex(),
        },
    )
    assert restore_hashes(bad_req, 4, hasher) is None
    assert "ucm_prompt_num_blocks mismatch" in warnings[-1]
    assert resolve_peer_blocks(bad_req, 4, 3) == 3


def _build_direct_stub(
    *,
    is_kv_consumer=False,
    use_decode_offload=False,
    block_size=4,
    cp_world_size=1,
):
    import ast
    import types
    from dataclasses import dataclass, field

    from test_ucm_v41_compat import UCM_PATH

    ucm_tree = ast.parse(UCM_PATH.read_text(encoding="utf-8-sig"))
    hasher_mod = _load_hasher_module()
    ucm_helpers = [
        n
        for n in ucm_tree.body
        if getattr(n, "name", None)
        in ("_iter_cached_reqs", "_finished_decode_offload_tokens")
    ]
    ucm_classes = [
        n
        for n in ucm_tree.body
        if getattr(n, "name", None)
        in ("RequestMeta", "RequestDispatchMeta", "UCMConnectorMetadata")
    ]
    ucm_cls = next(
        n for n in ucm_tree.body if getattr(n, "name", None) == "UCMDirectConnector"
    )
    method_names = {
        "get_num_new_matched_tokens",
        "_generate_dispatch_meta",
        "build_connector_meta",
        "request_finished",
        "_clear_load_failure",
        "_record_meta_preemptions",
        "_retire_finished_req_id",
        "_queue_final_dump_dispatch",
        "_should_defer_decode_dump",
        "_update_decode_dump_cooldown",
        "_track_async_dump_requests",
    }
    ucm_nodes = [n for n in ucm_cls.body if getattr(n, "name", None) in method_names]
    ns = {
        "Optional": object,
        "Any": object,
        "Iterable": object,
        "KVConnectorMetadata": object,
        "RequestStatus": SimpleNamespace(
            PREEMPTED="PREEMPTED", RUNNING="RUNNING", WAITING="WAITING"
        ),
        "logger": SimpleNamespace(
            info=lambda *a, **k: None,
            info_once=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
        "build_prompt_hash_transfer_params": hasher_mod[
            "build_prompt_hash_transfer_params"
        ],
        "restore_prompt_hashes_from_transfer_params": hasher_mod[
            "restore_prompt_hashes_from_transfer_params"
        ],
        "dataclass": dataclass,
        "field": field,
    }
    mod = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *ucm_helpers,
            *ucm_classes,
            *ucm_nodes,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(UCM_PATH), "exec"), ns)

    hasher_cls = hasher_mod["RequestHasher"]
    hasher_cls.configure(0)
    req_hasher = hasher_cls("meta:direct-stub")
    stub = SimpleNamespace(
        _is_kv_consumer=is_kv_consumer,
        use_decode_offload=use_decode_offload,
        decode_dump_step_interval=1,
        _decode_dump_cooldown=0,
        block_size=block_size,
        cp_world_size=cp_world_size,
        persist_token_threshold=0,
        use_prefetch=False,
        use_layerwise=False,
        enable_record_traces=False,
        requests_meta={},
        _pending_async_load_dispatches={},
        _async_load_req_ids=set(),
        _async_dump_req_ids=set(),
        _load_failed_req_ids=set(),
        request_hasher=req_hasher,
        request_block_hasher=req_hasher.make_request_block_hasher(block_size),
        _skip_failed_load=lambda _rid: False,
        _prefetch_direct_hit_key_hotness=lambda *a, **k: None,
        _record_counter=lambda *a, **k: None,
        _prepare_step_dump_keys=lambda: None,
        _commit_step_dump_keys=lambda: 1,
        _should_record_step_dump_keys=lambda *_args, **_kwargs: True,
        _record_step_dump_keys=lambda *_args, **_kwargs: None,
    )
    for name in method_names:
        setattr(stub, name, types.MethodType(ns[name], stub))
    return stub


def test_fawa_p_short_prompt_remote_decode_dumps_and_hands_off_hash():
    p_stub, _ = _build_fawa_stub(
        gpu_pool=None,
        window_group_ids=(),
        is_kv_consumer=False,
        use_decode_offload=False,
        load_tokens_threshold=2048,
        hash_block_size=4,
    )
    lookup_calls = []
    p_stub._lookup_external_hit_blocks = lambda keys: lookup_calls.append(keys) or 0

    tokens = list(range(12))  # 3 full blocks <= load_tokens_threshold
    p_req = _make_request(
        tokens,
        request_id="req-short-pd",
        num_prompt_tokens=12,
        num_tokens=12,
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_decode": True},
        status="WAITING",
    )
    expected_hashes = p_stub.request_block_hasher(p_req)
    assert p_stub.get_num_new_matched_tokens(p_req, 0) == (0, False)
    assert lookup_calls == []
    meta = p_stub.requests_meta["req-short-pd"]
    assert meta.request is None
    assert meta.next_dump_block == 0

    step = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-short-pd",
                block_ids=([1, 2, 3], [11, 12, 13]),
                num_computed_tokens=0,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={"req-short-pd": 12},
        finished_req_ids=set(),
    )
    conn_meta = p_stub.build_connector_meta(step)
    dispatch = conn_meta.request_meta["req-short-pd"]
    assert dispatch.dump_hash_start == 0
    assert dispatch.dump_hash_end == 3
    assert dispatch.dump_keys == expected_hashes

    delay_free, txfer = p_stub.request_finished_all_groups(p_req, ([1, 2, 3],))
    assert delay_free is True
    assert txfer == {
        "ucm_prompt_last_hash": expected_hashes[-1].hex(),
        "ucm_prompt_num_blocks": 3,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": p_stub.request_hasher.seed.hex(),
        "ucm_dump_wa": False,
    }

    d_stub, _ = _build_fawa_stub(
        gpu_pool=None, window_group_ids=(1,), is_kv_consumer=True, hash_block_size=4
    )
    hasher_calls = []
    d_stub.request_block_hasher = lambda *a, **k: hasher_calls.append(a) or []
    d_req = _make_request(
        tokens,
        request_id="req-short-pd",
        kv_transfer_params=dict(txfer),
        status="RUNNING",
    )
    d_stub.get_num_new_matched_tokens(d_req, 0)
    assert hasher_calls == []
    assert d_stub.requests_meta["req-short-pd"].ucm_block_ids == [
        b"",
        b"",
        expected_hashes[-1],
    ]

    # Local non-PD short prompts still skip metadata creation on P.
    for req_id, kv_params in (
        ("req-local-none", None),
        ("req-local-false", {"do_remote_decode": False}),
    ):
        local_req = _make_request(
            tokens,
            request_id=req_id,
            num_prompt_tokens=12,
            num_tokens=12,
            num_computed_tokens=0,
            kv_transfer_params=kv_params,
            status="WAITING",
        )
        assert p_stub.get_num_new_matched_tokens(local_req, 0) == (0, False)
        assert req_id not in p_stub.requests_meta


def test_fawa_p_high_and_full_hbm_hit_remote_decode_hands_off_hash():
    p_stub, _ = _build_fawa_stub(
        gpu_pool=None,
        window_group_ids=(),
        is_kv_consumer=False,
        use_decode_offload=False,
        load_tokens_threshold=16,
        is_v41_layout=True,
        hash_block_size=4,
    )
    lookup_calls = []
    p_stub._lookup_external_hit_blocks = lambda keys: lookup_calls.append(keys) or 0

    def _empty_cached():
        return SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            num_computed_tokens=[],
        )

    # Case 1: high HBM hit with uncached tail <= load_tokens_threshold.
    high_tokens = list(range(28))  # 7 blocks; 20 computed -> 8 remaining <= 16
    high_req = _make_request(
        high_tokens,
        request_id="req-high-hbm",
        num_prompt_tokens=28,
        num_tokens=28,
        num_computed_tokens=20,
        kv_transfer_params={"do_remote_decode": True},
        status="WAITING",
    )
    high_hashes = p_stub.request_block_hasher(high_req)
    assert p_stub.get_num_new_matched_tokens(high_req, 20) == (0, False)
    assert lookup_calls == []
    assert p_stub.requests_meta["req-high-hbm"].request is None

    high_step = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-high-hbm",
                block_ids=([1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17]),
                num_computed_tokens=20,
            )
        ],
        scheduled_cached_reqs=_empty_cached(),
        num_scheduled_tokens={"req-high-hbm": 8},
        finished_req_ids=set(),
    )
    high_dispatch = p_stub.build_connector_meta(high_step).request_meta["req-high-hbm"]
    assert high_dispatch.dump_hash_start == 5
    assert high_dispatch.dump_hash_end == 7
    assert high_dispatch.dump_keys == high_hashes[5:7]
    delay_free, high_txfer = p_stub.request_finished_all_groups(
        high_req, ([1, 2, 3, 4, 5, 6, 7],)
    )
    assert delay_free is True
    assert high_txfer == {
        "ucm_prompt_last_hash": high_hashes[6].hex(),
        "ucm_prompt_num_blocks": 7,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": p_stub.request_hasher.seed.hex(),
        "ucm_dump_wa": False,
    }

    # Case 2: full HBM hit (V4.1 truncated 27-token prompt -> 6 eligible blocks).
    full_tokens = list(range(27))
    full_req = _make_request(
        full_tokens,
        request_id="req-full-hbm",
        num_prompt_tokens=27,
        num_tokens=27,
        num_computed_tokens=24,
        kv_transfer_params={"do_remote_decode": True},
        status="WAITING",
    )
    full_hashes = p_stub.request_block_hasher(full_req)
    assert len(full_hashes) == 6
    assert p_stub.get_num_new_matched_tokens(full_req, 24) == (0, False)
    assert lookup_calls == []
    assert p_stub.requests_meta["req-full-hbm"].request is None

    full_step = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-full-hbm",
                block_ids=([1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17]),
                num_computed_tokens=24,
            )
        ],
        scheduled_cached_reqs=_empty_cached(),
        num_scheduled_tokens={"req-full-hbm": 3},
        finished_req_ids=set(),
    )
    assert "req-full-hbm" not in p_stub.build_connector_meta(full_step).request_meta
    delay_free, full_txfer = p_stub.request_finished_all_groups(
        full_req, ([1, 2, 3, 4, 5, 6, 7],)
    )
    assert delay_free is False
    assert full_txfer == {
        "ucm_prompt_last_hash": full_hashes[5].hex(),
        "ucm_prompt_num_blocks": 6,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": p_stub.request_hasher.seed.hex(),
        "ucm_dump_wa": False,
    }

    # Case 3: sub-block prompt (< block_size) exports ucm_prompt_num_blocks=0.
    sub_req = _make_request(
        [1, 2, 3],
        request_id="req-sub-block",
        num_prompt_tokens=3,
        num_tokens=3,
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_decode": True},
        status="WAITING",
    )
    assert p_stub.get_num_new_matched_tokens(sub_req, 0) == (0, False)
    assert lookup_calls == []
    assert p_stub.requests_meta["req-sub-block"].ucm_block_ids == []

    sub_step = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-sub-block",
                block_ids=([1], [11]),
                num_computed_tokens=0,
            )
        ],
        scheduled_cached_reqs=_empty_cached(),
        num_scheduled_tokens={"req-sub-block": 3},
        finished_req_ids=set(),
    )
    assert "req-sub-block" not in p_stub.build_connector_meta(sub_step).request_meta
    delay_free, sub_txfer = p_stub.request_finished_all_groups(sub_req, ([1],))
    assert delay_free is False
    assert sub_txfer == {
        "ucm_prompt_num_blocks": 0,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": p_stub.request_hasher.seed.hex(),
        "ucm_dump_wa": False,
    }


def test_direct_p_full_hbm_hit_remote_decode_hands_off_hash():
    p_stub = _build_direct_stub(
        is_kv_consumer=False,
        use_decode_offload=False,
        block_size=4,
        cp_world_size=1,
    )
    tokens = list(range(14))  # 3 full blocks; 12 computed -> external_block_ids == []
    pd_req = _make_request(
        tokens,
        request_id="req-direct-pd",
        num_prompt_tokens=14,
        num_tokens=14,
        num_computed_tokens=12,
        kv_transfer_params={"do_remote_decode": True},
        status="WAITING",
    )
    expected_hashes = p_stub.request_block_hasher(pd_req)
    assert len(expected_hashes) == 3

    assert p_stub.get_num_new_matched_tokens(pd_req, 12) == (0, False)
    assert p_stub.requests_meta["req-direct-pd"].request is None

    step = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-direct-pd",
                block_ids=([1, 2, 3, 4],),
                num_computed_tokens=12,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={"req-direct-pd": 2},
        finished_req_ids=set(),
    )
    assert "req-direct-pd" not in p_stub.build_connector_meta(step).request_meta
    delay_free, txfer = p_stub.request_finished(pd_req, [1, 2, 3, 4])
    assert delay_free is False
    assert txfer == {
        "ucm_prompt_last_hash": expected_hashes[2].hex(),
        "ucm_prompt_num_blocks": 3,
        "ucm_hash_block_size": 4,
        "ucm_hash_seed": p_stub.request_hasher.seed.hex(),
    }

    local_req = _make_request(
        tokens,
        request_id="req-direct-local",
        num_prompt_tokens=14,
        num_tokens=14,
        num_computed_tokens=12,
        kv_transfer_params=None,
        status="WAITING",
    )
    assert p_stub.get_num_new_matched_tokens(local_req, 12) == (0, False)
    assert "req-direct-local" not in p_stub.requests_meta
