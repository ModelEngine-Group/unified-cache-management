"""Scheduler-side lookup filter for KV dumped after a load failure."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[3]


def _types():
    source = ast.parse(
        (ROOT / "ucm/integration/vllm/rank_consistency.py").read_text(
            encoding="utf-8-sig"
        )
    )
    module = ast.parse("from __future__ import annotations")
    module.body.extend(node for node in source.body if isinstance(node, ast.ClassDef))
    namespace = {
        "Any": object,
        "logger": MagicMock(),
        "StoreNotFoundError": type("StoreNotFoundError", (Exception,), {}),
        "StoreUnhealthyError": type("StoreUnhealthyError", (Exception,), {}),
        "UcmKVStoreBaseV1": object,
    }
    exec(compile(module, "rank_consistency.py", "exec"), namespace)
    return namespace


def _meta(**kwargs):
    values = {
        "load_failed_reqs": set(),
        "missing_reqs": set(),
        "missing_blocks": set(),
        "dump_succeeded_blocks": set(),
        "dump_failed_blocks": set(),
        "dump_owned_records": set(),
        "dump_success_records": set(),
        "dump_failure_records": set(),
        "load_failed_dump_blocks": set(),
    }
    values.update(kwargs)
    return SimpleNamespace(**values)


def _report(writer, store, request, key, generation):
    return (writer, store, request, key, generation)


class _Store:
    def lookup_on_prefix(self, block_ids):
        return len(block_ids) - 1 if block_ids else -1

    def lookup_on_reverse(self, block_ids):
        return len(block_ids) - 1 if block_ids else -1

    def lookup(self, block_ids):
        return [True] * len(block_ids)


def test_failed_dump_hides_lookup_until_later_generation_succeeds():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))

    assert manager.lookup_on_prefix(store, [key]) == -1
    assert manager.lookup_all(store, [key]) == [False]

    manager.apply_worker_meta(
        _meta(
            dump_owned_records={_report(0, "FA", "bad", key, 1)},
            dump_success_records={_report(0, "FA", "bad", key, 1)},
        )
    )
    assert manager.lookup_on_prefix(store, [key]) == -1

    manager.apply_worker_meta(
        _meta(
            dump_owned_records={_report(0, "FA", "good", key, 2)},
            dump_success_records={_report(0, "FA", "good", key, 2)},
        )
    )
    assert manager.lookup_on_prefix(store, [key]) == 0


def test_older_success_and_partial_writers_do_not_restore():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 2)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))

    manager.apply_worker_meta(
        _meta(dump_success_records={_report(0, "FA", "old", key, 1)})
    )
    assert manager.lookup_on_prefix(store, [key]) == -1

    manager.apply_worker_meta(
        _meta(
            dump_owned_records={
                _report(0, "FA", "good", key, 3),
                _report(1, "FA", "good", key, 3),
            },
            dump_success_records={_report(0, "FA", "good", key, 3)},
        )
    )
    assert manager.lookup_on_prefix(store, [key]) == -1

    manager.apply_worker_meta(
        _meta(dump_success_records={_report(1, "FA", "good", key, 3)})
    )
    assert manager.lookup_on_prefix(store, [key]) == 0


def test_fa_rewrite_does_not_restore_wa_and_reverse_lookup_uses_wa():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("WA", "bad", key, 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))

    manager.apply_worker_meta(
        _meta(
            dump_owned_records={_report(0, "FA", "good", key, 2)},
            dump_success_records={_report(0, "FA", "good", key, 2)},
        )
    )
    assert manager.lookup_on_reverse(store, [key], "WA") == -1

    manager.apply_worker_meta(
        _meta(
            dump_owned_records={_report(0, "WA", "good", key, 3)},
            dump_success_records={_report(0, "WA", "good", key, 3)},
        )
    )
    assert manager.lookup_on_reverse(store, [key], "WA") == 0


def test_filter_works_when_consistency_manager_is_disabled():
    manager = _types()["RankConsistencyManager"](
        is_scheduler=True, use_consistency_manager=False
    )
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))
    assert manager.lookup_on_prefix(store, [key]) == -1


def test_same_round_bad_success_cannot_restore_lookup():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 1)})
    manager.apply_worker_meta(
        _meta(
            load_failed_reqs={"bad"},
            dump_owned_records={_report(0, "FA", "bad", key, 1)},
            dump_success_records={_report(0, "FA", "bad", key, 1)},
        )
    )
    assert manager.lookup_on_prefix(store, [key]) == -1


def test_worker_reports_generation_bound_at_submit():
    types = _types()
    worker = types["RankConsistencyManager"](is_scheduler=False)
    scheduler = types["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"

    class DumpStore:
        def dump_data(self, block_ids, shard_indices, ptrs, event_handle):
            return object()

        def wait(self, task):
            return None

        def lookup_on_prefix(self, block_ids):
            return len(block_ids) - 1 if block_ids else -1

    worker.bind_dump_generation(1)
    worker.set_dump_writer_id(0)
    task = worker.submit_dump(DumpStore(), {"bad": {key}}, [key], [0], None, 0)
    worker.wait_dump(task)
    worker.finish_dump({"bad"})
    meta = _meta(load_failed_reqs={"bad"})
    worker.update_worker_meta(meta)
    scheduler.remember_dump_keys({("FA", "bad", key, 1)})
    scheduler.apply_worker_meta(meta)
    assert scheduler.lookup_on_prefix(store, [key]) == -1
    assert meta.dump_success_records == {_report(0, "FA", "bad", key, 1)}

    worker.bind_dump_generation(2)
    task = worker.submit_dump(DumpStore(), {"good": {key}}, [key], [0], None, 0)
    worker.wait_dump(task)
    worker.finish_dump({"good"})
    rewrite = _meta()
    worker.update_worker_meta(rewrite)
    scheduler.apply_worker_meta(rewrite)
    assert scheduler.lookup_on_prefix(store, [key]) == 0


def test_hidden_lookup_keys_detects_skipped_prefix():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    manager.remember_dump_keys({("FA", "bad", b"B", 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))
    assert manager.hidden_lookup_keys([b"A", b"B"]) is True
    assert manager.hidden_lookup_keys([b"A"]) is False


def _completion_counts(manager):
    tracker = manager._bad_dumps
    return (
        len(tracker._owned),
        len(tracker._succeeded),
        len(tracker._failed),
        len(tracker._owned_by_request),
    )


def test_forget_keeps_dump_results_until_finished_release():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    key = b"K"
    report = _report(0, "FA", "req", key, 1)
    manager.remember_dump_keys({("FA", "req", key, 1)})
    manager.forget_dump_request("req")
    manager.apply_worker_meta(
        _meta(dump_owned_records={report}, dump_success_records={report})
    )
    assert _completion_counts(manager) == (1, 1, 0, 1)

    manager.release_dump_requests({"req"})
    assert _completion_counts(manager) == (0, 0, 0, 0)


def test_finished_release_keeps_restored_lookup_visible():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))
    manager.apply_worker_meta(
        _meta(
            dump_owned_records={_report(0, "FA", "good", key, 2)},
            dump_success_records={_report(0, "FA", "good", key, 2)},
        )
    )
    assert manager.lookup_on_prefix(store, [key]) == 0

    manager.release_dump_requests({"bad", "good"})
    assert manager.lookup_on_prefix(store, [key]) == 0
    assert _completion_counts(manager) == (0, 0, 0, 0)


def test_release_one_request_keeps_another_writer_claim():
    manager = _types()["RankConsistencyManager"](is_scheduler=True)
    store = _Store()
    key = b"K"
    manager.remember_dump_keys({("FA", "bad", key, 1)})
    manager.apply_worker_meta(_meta(load_failed_reqs={"bad"}))
    manager.apply_worker_meta(
        _meta(
            dump_owned_records={
                _report(0, "FA", "left", key, 2),
                _report(1, "FA", "right", key, 2),
            },
            dump_success_records={_report(0, "FA", "left", key, 2)},
        )
    )
    manager.release_dump_requests({"left"})
    assert manager.lookup_on_prefix(store, [key]) == -1

    manager.apply_worker_meta(
        _meta(dump_success_records={_report(1, "FA", "right", key, 2)})
    )
    assert manager.lookup_on_prefix(store, [key]) == 0
    manager.release_dump_requests({"right"})
    assert _completion_counts(manager) == (0, 0, 0, 0)
