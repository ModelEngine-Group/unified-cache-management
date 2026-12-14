"""Scheduler lookup hides keys dumped after a failed load.

The connector module imports vLLM, which this suite does not install. Load
the note helper from source and keep worker metadata as a plain object.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

from ucm.integration.vllm.rank_consistency import RankConsistencyManager

_CONNECTOR = (
    Path(__file__).resolve().parents[3] / "ucm/integration/vllm/ucm_connector.py"
)


def _connector_method(name, owner="UCMDirectConnector"):
    tree = ast.parse(_CONNECTOR.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == owner
    )
    function = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, function], type_ignores=[])
    )
    namespace = {}
    exec(compile(module, str(_CONNECTOR), "exec"), namespace)
    return namespace[name]


_note = _connector_method("_note_dump_lookup_keys")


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


def _meta(refused=(), committed=(), dumped=(), generation=0):
    return SimpleNamespace(
        refused_lookup_blocks=set(refused),
        committed_lookup_blocks=set(committed),
        dump_succeeded_blocks=set(dumped),
        missing_blocks=set(),
        missing_reqs=set(),
        dump_generation=generation,
    )


def test_prefix_lookup_stops_before_a_refused_key_when_consistency_is_off():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.apply_lookup_filter(_meta(refused=[b"b"]))
    store = _Store()

    assert manager.lookup_on_prefix(store, [b"a", b"b", b"c"]) == 0
    assert store.prefix_queries == [[b"a"]]


def test_refused_key_stays_when_the_same_step_also_commits_it():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.apply_lookup_filter(_meta(refused=[b"b"], committed=[b"b", b"c"]))

    store = _Store()
    assert manager.lookup_on_prefix(store, [b"a", b"b"]) == 0
    assert manager.lookup_all(store, [b"b", b"c"]) == [False, True]


def test_later_commit_releases_the_lookup_key():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.apply_lookup_filter(_meta(refused=[b"b"]))
    manager.apply_lookup_filter(_meta(committed=[b"b"]))
    store = _Store()

    assert manager.lookup_on_prefix(store, [b"a", b"b"]) == 1
    assert store.prefix_queries == [[b"a", b"b"]]


def test_reverse_lookup_skips_a_refused_hit():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.apply_lookup_filter(_meta(refused=[b"c"]))
    store = _Store()

    assert manager.lookup_on_reverse(store, [b"a", b"b", b"c"]) == 1
    assert store.reverse_queries[-1] == [b"a", b"b"]


def test_refused_dump_does_not_clear_a_not_found_mark():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=True)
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
    assert not meta.committed_lookup_blocks

    _note(connector, {"ok": {b"a"}, "bad": {b"c"}}, set())
    assert b"c" in meta.refused_lookup_blocks
    assert b"c" not in meta.committed_lookup_blocks


def test_dispatch_guards_output_keys_before_workers_report():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    dispatch = SimpleNamespace(
        request_meta={
            "mixed": SimpleNamespace(
                load_block_ids=([b"input"], []), dump_block_ids=([b"output"], [])
            ),
            "new": SimpleNamespace(
                load_block_ids=([], []), dump_block_ids=([b"unrelated"], [])
            ),
        },
        guarded_dump_keys=set(),
        dump_generation=1,
    )
    _connector_method("_guard_dispatch")(
        SimpleNamespace(_rank_consistency=manager), dispatch
    )
    assert dispatch.guarded_dump_keys == {b"output"}
    assert manager.lookup_all(_Store(), [b"input", b"output", b"unrelated"]) == [
        True,
        False,
        True,
    ]


def test_old_success_cannot_release_a_newer_guard():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.guard_lookup({b"k"}, 1)
    manager.guard_lookup({b"k"}, 2)
    manager.apply_lookup_filter(_meta(committed=[b"k"], generation=1))
    assert manager.lookup_all(_Store(), [b"k"]) == [False]
    manager.apply_lookup_filter(_meta(refused=[b"k"], generation=2))
    assert manager.lookup_all(_Store(), [b"k"]) == [False]
    manager.guard_lookup({b"k"}, 3)
    manager.apply_lookup_filter(_meta(committed=[b"k"], generation=3))
    assert manager.lookup_all(_Store(), [b"k"]) == [True]


def test_new_success_keeps_key_hidden_while_an_older_write_is_in_flight():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    manager.guard_lookup({b"k"}, 1)
    manager.guard_lookup({b"k"}, 2)
    manager.apply_lookup_filter(_meta(committed=[b"k"], generation=2))
    manager.apply_lookup_filter(_meta(committed=[b"k"], generation=1))
    assert manager.lookup_all(_Store(), [b"k"]) == [False]


def test_layerwise_final_shard_uses_failure_from_non_writing_rank():
    events = []
    metadata = SimpleNamespace(
        request_meta={"r": SimpleNamespace(load_block_ids=([], []))}
    )
    meta = _meta()
    meta.planned_lookup_blocks = {b"k"}
    connector = SimpleNamespace(
        _get_connector_metadata=lambda: metadata,
        _connector_worker_meta=meta,
        _failure_req_ids=set(),
        load_tasks={},
        layer_ids=[0, 1],
        _guarded_dumped_layers={0},
    )

    def gather_failures(plan, local):
        assert plan is metadata and local == set()
        events.append("sync")
        return {"r"}

    def wait_staged():
        events.append("wait")
        return True

    def save_final(layer, failed, *, guarded):
        assert guarded
        events.append((layer, failed))
        connector._guarded_dumped_layers.add(layer)
        _note(connector, {"r": {b"k"}}, failed)

    connector._merge_dump_load_failures = gather_failures
    connector._wait_guarded_dump_tasks = wait_staged
    connector._save_layerwise_dump = save_final
    _connector_method("_finish_guarded_layerwise_dump", "UCMLayerWiseConnector")(
        connector
    )
    assert events == ["sync", "wait", (1, {"r"}), "wait"]
    assert meta.refused_lookup_blocks == {b"k"}
    assert not meta.committed_lookup_blocks


def test_layerwise_holds_only_the_guarded_rows_of_the_final_layer():
    calls = []
    metadata = SimpleNamespace(guarded_dump_keys={b"k"})
    connector = SimpleNamespace(
        _connector_metadata=metadata,
        _get_connector_metadata=lambda: metadata,
        layer_name_to_id={"first": 0, "last": 1},
        layer_ids=[0, 1],
        _save_layerwise_dump=lambda layer, guarded=False: calls.append(
            (layer, guarded)
        ),
    )
    save = _connector_method("save_kv_layer", "UCMLayerWiseConnector")
    save(connector, "first", None, None)
    save(connector, "last", None, None)
    assert calls == [(0, False), (0, True), (1, False)]
