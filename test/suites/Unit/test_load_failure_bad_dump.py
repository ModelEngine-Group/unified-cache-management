"""CPU checks for hiding KV dumped after a load failure until rewrite."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "ucm/integration/vllm/rank_consistency.py"
CONNECTOR_SOURCE = ROOT / "ucm/integration/vllm/ucm_connector.py"


def _load_manager():
    ns = {"logger": Mock()}
    for path in (
        ROOT / "ucm/store/pipeline/errors.py",
        SOURCE,
    ):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        module = ast.parse("from __future__ import annotations")
        module.body.extend(n for n in tree.body if isinstance(n, ast.ClassDef))
        exec(compile(module, str(path), "exec"), ns)
    return ns["RankConsistencyManager"]


RankConsistencyManager = _load_manager()


class _HitStore:
    def lookup_on_prefix(self, block_ids):
        return len(block_ids) - 1 if block_ids else -1

    def lookup_on_reverse(self, block_ids):
        return len(block_ids) - 1 if block_ids else -1

    def lookup(self, block_ids):
        return [True] * len(block_ids)


class _PrefixStore:
    def __init__(self, present):
        self.present = set(present)

    def lookup_on_prefix(self, block_ids):
        hit = -1
        for index, block_id in enumerate(block_ids):
            if block_id not in self.present:
                break
            hit = index
        return hit


def _scheduler(enabled=True):
    return RankConsistencyManager(is_scheduler=True, use_consistency_manager=enabled)


def _meta(**kwargs):
    values = {
        "dump_succeeded_blocks": set(),
        "dump_failed_blocks": set(),
        "load_failed_dump_blocks": set(),
        "missing_reqs": set(),
        "missing_blocks": set(),
        "load_failed_reqs": set(),
    }
    for name, value in kwargs.items():
        values[name] = set(value)
    return SimpleNamespace(**values)


def _fa(request, *keys):
    return {("FA", request, key) for key in keys}


def _dispatch(scheduler, writes):
    scheduler.remember_dump_keys(writes)


def test_failed_dump_is_hidden_until_later_rewrite():
    scheduler = _scheduler()
    store = _HitStore()
    keys = [b"c", b"d"]

    _dispatch(scheduler, _fa("bad", *keys))
    scheduler.apply_worker_meta(
        _meta(
            load_failed_dump_blocks=_fa("bad", *keys),
            dump_succeeded_blocks=_fa("bad", *keys),
        )
    )
    assert scheduler.lookup_on_prefix(store, keys) == -1
    assert scheduler.lookup_all(store, keys) == [False, False]

    _dispatch(scheduler, _fa("good", *keys))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("good", *keys)))
    assert scheduler.lookup_on_prefix(store, keys) == 1
    assert scheduler.lookup_all(store, keys) == [True, True]


def test_overlapping_bad_dump_successes_do_not_restore_lookup():
    scheduler = _scheduler()
    store = _HitStore()

    _dispatch(scheduler, _fa("a", b"c"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("a", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"c"]) == -1

    _dispatch(scheduler, _fa("b", b"c"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("b", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"c"]) == -1

    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("a", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"c"]) == -1
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("b", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"c"]) == -1

    _dispatch(scheduler, _fa("good", b"c"))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("good", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"c"]) == 0


def test_unsubmitted_failed_dump_unblocks_after_later_rewrite():
    scheduler = _scheduler()
    store = _HitStore()

    # Scheduler backup can hide a planned dump that the worker never submitted.
    _dispatch(scheduler, _fa("a", b"k"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("a", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == -1

    _dispatch(scheduler, _fa("b", b"k"))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("b", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == 0

    _dispatch(scheduler, _fa("c", b"k"))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("c", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == 0


def test_late_success_from_earlier_dump_does_not_restore_lookup():
    scheduler = _scheduler()
    store = _HitStore()

    _dispatch(scheduler, _fa("a", b"k"))
    _dispatch(scheduler, _fa("b", b"k"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("b", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == -1

    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("b", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == -1

    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("a", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == -1

    _dispatch(scheduler, _fa("c", b"k"))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("c", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == 0


def test_bad_dump_filter_works_when_rank_consistency_is_off():
    scheduler = _scheduler(enabled=False)
    store = _HitStore()

    _dispatch(scheduler, _fa("bad", b"c"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("bad", b"c")))
    assert scheduler.lookup_on_prefix(store, [b"a", b"c"]) == 0
    assert scheduler.lookup_on_reverse(store, [b"a", b"c"]) == 0


def test_worker_reports_dump_keys_for_failed_load():
    worker = RankConsistencyManager(is_scheduler=False, use_consistency_manager=False)
    store = SimpleNamespace(dump_data=lambda *args, **kwargs: object())
    worker.submit_dump(store, {"req": {b"c", b"d"}}, [b"c", b"d"], [0, 0], None, 0)

    meta = SimpleNamespace(
        load_failed_reqs={"req"},
        load_failed_dump_blocks=set(),
        dump_succeeded_blocks=set(),
        dump_failed_blocks=set(),
        missing_reqs=set(),
        missing_blocks=set(),
    )
    worker.update_worker_meta(meta)
    assert meta.load_failed_dump_blocks == {
        ("FA", "req", b"c", 0),
        ("FA", "req", b"d", 0),
    }


def test_prefix_lookup_stops_at_first_bad_dump():
    scheduler = _scheduler()
    store = _HitStore()
    _dispatch(scheduler, _fa("bad", b"c"))
    scheduler.apply_worker_meta(
        _meta(
            load_failed_dump_blocks=_fa("bad", b"c"),
            dump_failed_blocks=_fa("bad", b"c"),
        )
    )
    assert scheduler.lookup_on_prefix(store, [b"a", b"b", b"c", b"d"]) == 1


def test_sparse_wa_boundary_stays_hidden_until_wa_is_rewritten():
    path = SOURCE.with_name("hma_connector.py")
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    connector = next(
        node for node in tree.body if getattr(node, "name", None) == "UCMFAWAConnector"
    )
    lookup = next(
        node
        for node in connector.body
        if getattr(node, "name", None) == "_lookup_external_hit_blocks"
    )
    ns = {}
    exec(compile(ast.Module(body=[lookup], type_ignores=[]), str(path), "exec"), ns)
    scheduler = _scheduler()
    hma = SimpleNamespace(
        fa_store=_HitStore(),
        wa_store=_HitStore(),
        window_group_ids=[1],
        _rank_consistency=scheduler,
    )
    worker = RankConsistencyManager(is_scheduler=False)
    store = SimpleNamespace(dump_data=lambda *args: object(), wait=lambda task: None)
    for request, fa_keys, wa_key, failed in (
        ("a", [b"k"], b"k", True),
        ("b", [b"k", b"z"], b"z", False),
        ("c", [b"k"], b"k", False),
    ):
        dispatched = {("FA", request, key) for key in fa_keys}
        dispatched.add(("WA", request, wa_key))
        _dispatch(scheduler, dispatched)
        generation = scheduler._dump_generation
        for kind, keys in (("FA", fa_keys), ("WA", [wa_key])):
            task = worker.submit_dump(
                store,
                {request: set(keys)},
                keys,
                [0] * len(keys),
                None,
                0,
                kind,
                dump_generation=generation,
            )
            worker.wait_dump(task)
        worker.finish_dump({request})
        meta = _meta(load_failed_reqs={request} if failed else set())
        worker.update_worker_meta(meta)
        scheduler.apply_worker_meta(meta)
        assert ns[lookup.name](hma, [b"k"]) == int(request == "c")


def _load_direct_connector_methods():
    tree = ast.parse(CONNECTOR_SOURCE.read_text(encoding="utf-8-sig"))
    connector = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMDirectConnector"
    )
    wanted = {
        "get_num_new_matched_tokens",
        "_lookup_all_stages",
        "_lookup_one_stage",
        "_skip_failed_load",
        "_get_full_hit_recompute_tokens",
        "_generate_dispatch_meta",
    }
    methods = {
        node.name: node
        for node in connector.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    }
    request_meta = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RequestMeta"
    )
    dispatch_meta = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RequestDispatchMeta"
    )
    module = ast.parse("from __future__ import annotations")
    module.body.extend([request_meta, dispatch_meta, *methods.values()])
    from dataclasses import dataclass, field

    ns = {
        "dataclass": dataclass,
        "field": field,
        "logger": Mock(),
        "RequestStatus": SimpleNamespace(WAITING="waiting", PREEMPTED="preempted"),
    }
    exec(compile(module, str(CONNECTOR_SOURCE), "exec"), ns)
    return ns


def _waiting_connector(scheduler, keys, present):
    methods = _load_direct_connector_methods()
    connector = SimpleNamespace(
        requests_meta={},
        _pending_async_load_dispatches={},
        _async_load_req_ids=set(),
        _load_failed_req_ids=set(),
        _resumed_req_ids=set(),
        request_block_hasher=lambda _request: list(keys),
        enable_record_traces=False,
        persist_token_threshold=0,
        block_size=16,
        cp_world_size=1,
        use_prefetch=False,
        use_layerwise=False,
        store=_PrefixStore(present),
        _rank_consistency=scheduler,
        _prefetch_direct_hit_key_hotness=lambda *_args: None,
        _record_counter=lambda *_args: None,
    )
    for name in (
        "get_num_new_matched_tokens",
        "_lookup_all_stages",
        "_lookup_one_stage",
        "_skip_failed_load",
        "_get_full_hit_recompute_tokens",
        "_generate_dispatch_meta",
    ):
        setattr(connector, name, methods[name].__get__(connector, type(connector)))
    methods["get_num_new_matched_tokens"].__globals__["RequestMeta"] = methods[
        "RequestMeta"
    ]
    methods["_generate_dispatch_meta"].__globals__["RequestDispatchMeta"] = methods[
        "RequestDispatchMeta"
    ]
    methods["_generate_dispatch_meta"].__globals__["logger"] = Mock()
    return connector


def _waiting_request(request_id, num_tokens=64):
    return SimpleNamespace(
        request_id=request_id,
        status="waiting",
        num_tokens=num_tokens,
        all_token_ids=list(range(num_tokens)),
    )


def test_waiting_request_relookup_does_not_skip_newly_bad_block():
    scheduler = _scheduler()
    keys = [b"p", b"k", b"z", b"w"]
    connector = _waiting_connector(scheduler, keys, present=[b"p", b"k", b"z"])
    waiting = _waiting_request("wait")

    first_hit, _ = connector.get_num_new_matched_tokens(waiting, 0)
    assert first_hit == 48
    assert connector.requests_meta["wait"].total_hit_block_num == 3

    _dispatch(scheduler, _fa("bad", b"k"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("bad", b"k")))

    second_hit, _ = connector.get_num_new_matched_tokens(waiting, 0)
    assert second_hit == 16
    dispatch = connector._generate_dispatch_meta(
        connector.requests_meta["wait"], 16, [0, 1, 2, 3]
    )
    assert b"k" not in dispatch.load_block_ids[0]
    assert dispatch.load_block_ids[0] == [b"p"]

    new_hit, _ = connector.get_num_new_matched_tokens(_waiting_request("new"), 0)
    assert new_hit == 16


def test_preempted_old_success_does_not_clear_after_recovery_plan():
    scheduler = _scheduler()
    store = _HitStore()

    _dispatch(scheduler, _fa("a", b"k"))
    gen_a1 = scheduler._dump_generation
    scheduler.apply_worker_meta(
        _meta(dump_succeeded_blocks={("FA", "a", b"k", gen_a1)})
    )
    assert scheduler.lookup_on_prefix(store, [b"p", b"k"]) == 1

    _dispatch(scheduler, _fa("b", b"k"))
    gen_b = scheduler._dump_generation
    scheduler.apply_worker_meta(
        _meta(
            load_failed_dump_blocks={("FA", "b", b"k", gen_b)},
            dump_succeeded_blocks={("FA", "b", b"k", gen_b)},
        )
    )
    assert scheduler.lookup_on_prefix(store, [b"p", b"k"]) == 0

    # Recovery plan is built before the old completion is consumed.
    _dispatch(scheduler, _fa("a", b"k"))
    gen_a3 = scheduler._dump_generation
    assert gen_a3 > gen_b

    scheduler.apply_worker_meta(
        _meta(dump_succeeded_blocks={("FA", "a", b"k", gen_a1)})
    )
    assert scheduler.lookup_on_prefix(store, [b"p", b"k"]) == 0

    scheduler.apply_worker_meta(
        _meta(dump_succeeded_blocks={("FA", "a", b"k", gen_a3)})
    )
    assert scheduler.lookup_on_prefix(store, [b"p", b"k"]) == 1


def test_waiting_request_still_resumes_when_skipped_prefix_is_clear():
    scheduler = _scheduler()
    keys = [b"p", b"k", b"z", b"w"]
    connector = _waiting_connector(scheduler, keys, present=[b"p", b"k", b"z"])
    waiting = _waiting_request("wait")

    first_hit, _ = connector.get_num_new_matched_tokens(waiting, 0)
    assert first_hit == 48

    _dispatch(scheduler, _fa("bad", b"other"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("bad", b"other")))

    second_hit, _ = connector.get_num_new_matched_tokens(waiting, 0)
    assert second_hit == 48
    dispatch = connector._generate_dispatch_meta(
        connector.requests_meta["wait"], 16, [0, 1, 2, 3]
    )
    assert dispatch.load_block_ids[0] == [b"p", b"k", b"z"]


def test_continuous_successful_dumps_do_not_accumulate_repair_state():
    scheduler = _scheduler()
    store = _HitStore()

    for index in range(32):
        request = f"r{index}"
        _dispatch(scheduler, _fa(request, b"k"))
        generation = scheduler._dump_generation
        scheduler.apply_worker_meta(
            _meta(dump_succeeded_blocks={("FA", request, b"k", generation)})
        )

    assert scheduler.lookup_on_prefix(store, [b"k"]) == 0
    assert scheduler._bad_dumps._repair_candidates == {}
    assert not hasattr(scheduler, "_dump_dispatch_generation")


def test_complete_rewrite_after_bad_dump_restores_lookup():
    scheduler = _scheduler()
    store = _HitStore()
    keys = [b"s0", b"s1"]

    _dispatch(scheduler, _fa("bad", *keys))
    bad_generation = scheduler._dump_generation
    scheduler.apply_worker_meta(
        _meta(
            load_failed_dump_blocks={
                ("FA", "bad", key, bad_generation) for key in keys
            },
            dump_succeeded_blocks={("FA", "bad", key, bad_generation) for key in keys},
        )
    )
    assert scheduler.lookup_all(store, keys) == [False, False]
    assert scheduler._bad_dumps._repair_candidates == {}

    _dispatch(scheduler, _fa("good", *keys))
    repair_generation = scheduler._dump_generation
    assert set(scheduler._bad_dumps._repair_candidates) == {("FA", b"s0"), ("FA", b"s1")}

    # CP shard writers succeed on disjoint keys; aggregation must keep both.
    scheduler.apply_worker_meta(
        _meta(
            dump_succeeded_blocks={
                ("FA", "good", b"s0", repair_generation),
                ("FA", "good", b"s1", repair_generation),
            }
        )
    )
    assert scheduler.lookup_all(store, keys) == [True, True]
    assert scheduler._bad_dumps._repair_candidates == {}


def test_remarking_bad_key_invalidates_old_repair_candidate():
    scheduler = _scheduler()
    store = _HitStore()

    _dispatch(scheduler, _fa("a", b"k"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("a", b"k")))

    _dispatch(scheduler, _fa("repair", b"k"))
    repair_generation = scheduler._dump_generation
    assert scheduler._bad_dumps._repair_candidates[("FA", b"k")][0] == (
        "FA",
        "repair",
        b"k",
    )

    _dispatch(scheduler, _fa("b", b"k"))
    scheduler.apply_worker_meta(_meta(load_failed_dump_blocks=_fa("b", b"k")))
    assert scheduler._bad_dumps._repair_candidates == {}

    scheduler.apply_worker_meta(
        _meta(dump_succeeded_blocks={("FA", "repair", b"k", repair_generation)})
    )
    assert scheduler.lookup_on_prefix(store, [b"k"]) == -1

    _dispatch(scheduler, _fa("c", b"k"))
    scheduler.apply_worker_meta(_meta(dump_succeeded_blocks=_fa("c", b"k")))
    assert scheduler.lookup_on_prefix(store, [b"k"]) == 0
