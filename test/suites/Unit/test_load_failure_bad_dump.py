"""CPU checks for hiding KV dumped after a load failure until rewrite."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "ucm/integration/vllm/rank_consistency.py"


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
    assert meta.load_failed_dump_blocks == _fa("req", b"c", b"d")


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
        for kind, keys in (("FA", fa_keys), ("WA", [wa_key])):
            task = worker.submit_dump(
                store, {request: set(keys)}, keys, [0] * len(keys), None, 0, kind
            )
            worker.wait_dump(task)
        worker.finish_dump({request})
        meta = _meta(load_failed_reqs={request} if failed else set())
        worker.update_worker_meta(meta)
        scheduler.apply_worker_meta(meta)
        assert ns[lookup.name](hma, [b"k"]) == int(request == "c")
