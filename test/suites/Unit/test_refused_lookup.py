"""Scheduler lookup hides keys dumped after a failed load.

The connector module imports vLLM, which this suite does not install. Load
the note helper from source and keep worker metadata as a plain object.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

from ucm.integration.vllm.rank_consistency import RankConsistencyManager

_CONNECTOR = (
    Path(__file__).resolve().parents[3]
    / "ucm/integration/vllm/ucm_connector.py"
)


def _note_dump_lookup_keys():
    tree = ast.parse(_CONNECTOR.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMDirectConnector"
    )
    function = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_note_dump_lookup_keys"
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, function], type_ignores=[])
    )
    namespace = {}
    exec(compile(module, str(_CONNECTOR), "exec"), namespace)
    return namespace["_note_dump_lookup_keys"]


_note = _note_dump_lookup_keys()


class _Store:
    def __init__(self):
        self.prefix_queries = []
        self.reverse_queries = []

    def lookup_on_prefix(self, block_ids):
        self.prefix_queries.append(list(block_ids))
        return len(block_ids) - 1

    def lookup_on_reverse(self, block_ids):
        self.reverse_queries.append(list(block_ids))
        return len(block_ids) - 1

    def lookup(self, block_ids):
        return [True] * len(block_ids)


def _meta(refused=(), committed=(), dumped=()):
    return SimpleNamespace(
        refused_lookup_blocks=set(refused),
        committed_lookup_blocks=set(committed),
        dump_succeeded_blocks=set(dumped),
        missing_blocks=set(),
        missing_reqs=set(),
    )


def test_prefix_lookup_stops_before_a_refused_key_when_consistency_is_off():
    manager = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    manager.apply_lookup_filter(_meta(refused=[b"b"]))
    store = _Store()

    assert manager.lookup_on_prefix(store, [b"a", b"b", b"c"]) == 0
    assert store.prefix_queries == [[b"a"]]


def test_refused_key_stays_when_the_same_step_also_commits_it():
    manager = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    manager.apply_lookup_filter(_meta(refused=[b"b"], committed=[b"b", b"c"]))

    store = _Store()
    assert manager.lookup_on_prefix(store, [b"a", b"b"]) == 0
    assert manager.lookup_all(store, [b"b", b"c"]) == [False, True]


def test_later_commit_releases_the_lookup_key():
    manager = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    manager.apply_lookup_filter(_meta(refused=[b"b"]))
    manager.apply_lookup_filter(_meta(committed=[b"b"]))
    store = _Store()

    assert manager.lookup_on_prefix(store, [b"a", b"b"]) == 1
    assert store.prefix_queries == [[b"a", b"b"]]


def test_reverse_lookup_skips_a_refused_hit():
    manager = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    manager.apply_lookup_filter(_meta(refused=[b"c"]))
    store = _Store()

    assert manager.lookup_on_reverse(store, [b"a", b"b", b"c"]) == 1
    assert store.reverse_queries[-1] == [b"a", b"b"]


def test_refused_dump_does_not_clear_a_not_found_mark():
    manager = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=True
    )
    manager._tracker.mark_missing({b"b"})
    meta = _meta(refused=[b"b"], dumped=[b"b", b"d"])
    meta.dump_succeeded_blocks.difference_update(meta.refused_lookup_blocks)
    manager.apply_worker_meta(meta)
    manager.apply_lookup_filter(meta)

    assert b"b" in manager._tracker
    assert b"d" not in manager._tracker


def test_note_dump_lookup_keys_uses_lookup_keys_and_keeps_shared_key_refused():
    connector = SimpleNamespace(_connector_worker_meta=_meta())
    _note(
        connector,
        {"ok": {b"a", b"shared"}, "bad": {b"shared", b"c"}},
        {"bad"},
    )
    meta = connector._connector_worker_meta

    assert meta.refused_lookup_blocks == {b"shared", b"c"}
    assert meta.committed_lookup_blocks == {b"a"}

    _note(connector, {"ok": {b"a"}, "bad": {b"c"}}, set())
    assert b"c" in meta.refused_lookup_blocks
    assert b"c" not in meta.committed_lookup_blocks
