"""KV dumped after a failed load stays hidden until a newer dump succeeds.

Scheduling, submission, reporting and aggregation run the production connector
code. Only the Store and the engine are simulated.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from test_worker_health_sync import _aggregate_worker_metas, connector_modules

K = b"\x00K"


class HitStore:
    """Scheduler Store in which every key exists."""

    get_unhealthy_layers = staticmethod(list)
    lookup_on_prefix = staticmethod(lambda keys: len(keys) - 1)
    lookup_on_reverse = staticmethod(lambda keys: len(keys) - 1)
    lookup = staticmethod(lambda keys: [True] * len(keys))


class WorkerStore:
    """Dumps complete when waited for; ``error`` fails later submissions."""

    get_unhealthy_layers = staticmethod(list)

    def __init__(self):
        self.error = None

    def dump_data(self, *_):
        return NS(error=self.error)

    def check(self, task):
        return False

    def wait(self, task):
        if task.error:
            raise task.error


class Engine:
    """One scheduler and its workers, driven step by step."""

    def __init__(self, module, *, enabled=False, is_mla=False, rank_keys=(list,)):
        base = module.UCMDirectConnector.__mro__[1]
        base.bind_connector_metadata = lambda self, meta: setattr(self, "_meta", meta)
        base._get_connector_metadata = lambda self: self._meta
        self.module = module
        self.scheduler = self._connector(HitStore(), enabled, is_scheduler=True)
        self.scheduler.requests_meta = {}
        self.scheduler._bypassed_layers = set()
        self.scheduler._pending_async_load_dispatches = {}
        self.scheduler._async_load_req_ids = set()
        self.workers = [
            self._worker(enabled, is_mla, select_keys) for select_keys in rank_keys
        ]

    def _connector(self, store, enabled, *, is_scheduler):
        connector = object.__new__(self.module.UCMDirectConnector)
        connector.store = store
        connector.block_size = connector.cp_world_size = 1
        connector._async_dump_req_ids = set()
        connector._rank_consistency = self.module.RankConsistencyManager(
            is_scheduler=is_scheduler, use_consistency_manager=enabled
        )
        return connector

    def _worker(self, enabled, is_mla, select_keys):
        worker = self._connector(WorkerStore(), enabled, is_scheduler=False)
        worker._connector_worker_meta = self.module.UCMWorkerMetadata(is_mla=is_mla)
        worker._last_reported_unhealthy_layers = set()
        worker._pending_dump_tasks = []
        worker.enable_event_sync = False
        worker.device = None
        worker._kv_cache_config = None
        worker.block_data_size = 1
        worker._get_event_handle = lambda: 0
        worker._rank_store_block_ids = lambda keys: keys
        ptrs = Mock(shape=(1, 1))
        ptrs.reshape.return_value = ptrs
        worker.kv_cache_layout = NS(extract_block_addrs=lambda ids: ptrs)

        def rank_dump_blocks(plan):
            keys = select_keys(plan.dump_block_ids[0])
            return keys, list(range(len(keys)))

        worker._get_rank_dump_blocks = rank_dump_blocks
        return worker

    def dispatch(self, plans=None, finished=()):
        """Schedule one step in which each request dumps the given keys."""
        plans = plans or {}
        for request_id, keys in plans.items():
            self.scheduler.requests_meta[request_id] = self.module.RequestMeta(
                ucm_block_ids=keys, num_token_ids=len(keys)
            )
        metadata = self.scheduler.build_connector_meta(
            NS(
                scheduled_new_reqs=[
                    NS(req_id=rid, block_ids=(list(range(len(keys))),))
                    for rid, keys in plans.items()
                ],
                scheduled_cached_reqs=[],
                num_scheduled_tokens={rid: len(keys) for rid, keys in plans.items()},
                finished_req_ids=set(finished),
                preempted_req_ids=set(),
            )
        )
        return NS(metadata=metadata, finished=set(finished))

    def execute(self, step, load_failed=()):
        """Run a dispatched step on every worker and report it back."""
        metas = []
        for worker in self.workers:
            worker.bind_connector_metadata(step.metadata)
            for request_id in load_failed:
                worker._connector_worker_meta.mark_failed(request_id)
            worker.wait_for_save()
            worker.get_finished(step.finished)
            metas.append(worker.build_connector_worker_meta())
        self.scheduler.update_connector_output(
            NS(kv_connector_worker_meta=_aggregate_worker_metas(metas))
        )

    def run(self, plans=None, *, load_failed=(), finished=()):
        self.execute(self.dispatch(plans, finished), load_failed)

    def visible(self, key=K, store_kind="FA"):
        manager, store = self.scheduler._rank_consistency, self.scheduler.store
        hits = {
            manager.lookup_on_prefix(store, [key], store_kind) == 0,
            manager.lookup_on_reverse(store, [key], store_kind) == 0,
            manager.lookup_all(store, [key], store_kind) == [True],
        }
        assert len(hits) == 1, "lookup methods disagree"
        return hits.pop()


@pytest.fixture
def modules(connector_modules):
    return connector_modules


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("is_mla", [False, True])
def test_bad_dump_is_hidden_until_rewritten(modules, enabled, is_mla):
    engine = Engine(modules[0], enabled=enabled, is_mla=is_mla)
    engine.run({"a": [K]})
    assert engine.visible()
    engine.run({"a": [K]}, load_failed={"a"})
    assert not engine.visible()
    # The bad dump itself completes successfully and must not restore the key.
    engine.run(finished={"a"})
    assert not engine.visible()
    engine.run({"b": [K]})
    assert not engine.visible()
    engine.run(finished={"b"})
    assert engine.visible()
    bad_dumps = engine.scheduler._rank_consistency._bad_dumps
    assert not bad_dumps._inflight
    assert not bad_dumps._repair_candidates


def test_unrelated_request_in_failed_step_stays_visible(modules):
    engine = Engine(modules[0])
    engine.run({"a": [K], "b": [b"other"]}, load_failed={"a"})
    assert not engine.visible()
    assert engine.visible(b"other")


def test_overlapping_rewrites_restore_a_hot_key(modules):
    engine = Engine(modules[0])
    engine.run({"bad": [K]}, load_failed={"bad"})
    engine.run({"r0": [K]})
    # r1 replaces the repair candidate before r0's success is reported.
    engine.run({"r1": [K]}, finished={"r0"})
    assert not engine.visible()
    engine.run(finished={"r1"})
    assert engine.visible()


def test_rewrite_dispatched_before_failure_report_restores_key(modules):
    engine = Engine(modules[0])
    bad = engine.dispatch({"bad": [K]})
    rewrite = engine.dispatch({"good": [K]})
    engine.execute(bad, load_failed={"bad"})
    engine.execute(rewrite)
    assert not engine.visible()
    engine.run(finished={"good"})
    assert engine.visible()


def test_older_dump_failure_does_not_cancel_newer_success(modules):
    engine = Engine(modules[0])
    worker = engine.workers[0]
    worker.store.error = OSError("write failed")
    engine.run({"bad": [K]}, load_failed={"bad"})
    worker.store.error = None
    engine.run({"good": [K]})
    engine.run(finished={"bad", "good"})
    assert engine.visible()


def test_failed_rewrite_keeps_key_hidden(modules):
    engine = Engine(modules[0])
    engine.run({"bad": [K]}, load_failed={"bad"})
    engine.workers[0].store.error = OSError("write failed")
    engine.run({"r": [K]})
    engine.run(finished={"r"})
    assert not engine.visible()


def test_all_steps_in_flight_after_a_failed_load_are_hidden(modules):
    engine = Engine(modules[0])
    keys = [b"n0", b"n1", b"n2"]
    steps = [engine.dispatch({"a": [key]}) for key in keys]
    engine.execute(steps[0], load_failed={"a"})
    assert [engine.visible(key) for key in keys] == [False] * 3
    engine.execute(steps[1])
    engine.execute(steps[2])
    engine.run(finished={"a"})
    assert [engine.visible(key) for key in keys] == [False] * 3


def test_steps_reported_before_the_failed_load_stay_visible(modules):
    engine = Engine(modules[0])
    engine.run({"a": [b"good"]})
    engine.run({"a": [K]}, load_failed={"a"})
    assert engine.visible(b"good")
    assert not engine.visible()


def test_failure_reported_after_request_was_aborted(modules):
    engine = Engine(modules[0])
    step = engine.dispatch({"a": [K]})
    abort = engine.dispatch(finished={"a"})
    engine.execute(step, load_failed={"a"})
    engine.execute(abort)
    assert not engine.visible()


def _cp_ranks(module, tp_size, pcp_size, dcp_size):
    """Key selection and writer group of every rank, as UCMCPConnector derives them."""
    topology = module.CPTopology(tp_size, pcp_size, dcp_size, is_mla=False)

    def select(tp_rank, pcp_rank):
        dcp_rank = (pcp_rank * tp_size + tp_rank) % dcp_size
        return lambda keys: [
            key
            for key in keys[dcp_rank::dcp_size]
            if topology.owns_dump_key(key, tp_rank, pcp_rank)
        ]

    plans = []
    for pcp in range(pcp_size):
        for tp in range(tp_size):
            dcp_rank = (pcp * tp_size + tp) % dcp_size
            plans.append(
                (select(tp, pcp), topology.dump_writer_group(tp, pcp, dcp_rank))
            )
    return plans


@pytest.mark.parametrize("failure", ["store", "before_submit"])
@pytest.mark.parametrize("grid", [(2, 1, 1), (4, 1, 2), (2, 2, 1)])
def test_every_responsible_rank_must_succeed(modules, grid, failure):
    module = modules[0]
    keys = [bytes([i]) for i in range(4)]
    plans = _cp_ranks(module, *grid)
    rank_keys = [select for select, _group in plans]
    for broken, select_keys in enumerate(rank_keys):
        engine = Engine(module, rank_keys=rank_keys)
        for worker, (_select, group) in zip(engine.workers, plans):
            worker._connector_worker_meta.writer_group = group
        engine.run({"bad": keys}, load_failed={"bad"})
        worker, layout = engine.workers[broken], engine.workers[broken].kv_cache_layout
        if failure == "store":
            worker.store.error = OSError("write failed")
        else:
            worker.kv_cache_layout = NS(
                extract_block_addrs=Mock(side_effect=ValueError("bad address"))
            )
        engine.run({"r": keys})
        engine.run(finished={"r"})
        owned = set(select_keys(keys))
        assert owned
        assert {key for key in keys if not engine.visible(key)} == owned
        # Once that rank recovers, a rewrite restores everything.
        worker.store.error, worker.kv_cache_layout = None, layout
        engine.run({"again": keys})
        engine.run(finished={"again"})
        assert all(engine.visible(key) for key in keys)


def test_resumed_lookup_rechecks_the_skipped_prefix(modules):
    module = modules[0]
    engine = Engine(module)
    scheduler, keys = engine.scheduler, [b"0", b"1", b"2", b"3"]
    scheduler.use_layerwise = scheduler.use_prefetch = False
    scheduler.enable_record_traces = False
    scheduler.persist_token_threshold = 0
    scheduler._get_full_hit_recompute_tokens = lambda: 1
    scheduler._prefetch_direct_hit_key_hotness = lambda *_: None
    scheduler._lookup_all_stages = lambda ids: scheduler._lookup_one_stage(
        scheduler.store, ids
    )
    scheduler.request_block_hasher = lambda request: keys
    request = NS(
        request_id="waiting",
        status="waiting",
        num_tokens=5,
        max_tokens=1,
        all_token_ids=range(5),
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (4, False)
    engine.run({"bad": [keys[1]]}, load_failed={"bad"})
    assert scheduler.get_num_new_matched_tokens(request, 0) == (1, False)


def test_fawa_tracks_fa_and_wa_separately(modules):
    ucm_conn, hma_conn, _, _ = modules
    scheduler = object.__new__(hma_conn.UCMFAWAConnector)
    scheduler.window_group_ids = [1]
    scheduler.wa_dump_block_wise = False
    dispatch = hma_conn.FAWARequestDispatchMeta(dump_keys=[b"0", b"1"])
    chunk_wise = {("FA", b"0"), ("FA", b"1"), ("WA", b"1")}
    assert scheduler._dump_lookup_keys("a", dispatch) == chunk_wise
    scheduler.wa_dump_block_wise = True
    assert scheduler._dump_lookup_keys("a", dispatch) == chunk_wise | {("WA", b"0")}
    scheduler.window_group_ids = []
    assert scheduler._dump_lookup_keys("a", dispatch) == {("FA", b"0"), ("FA", b"1")}

    manager = ucm_conn.RankConsistencyManager(is_scheduler=True)
    manager.record_dump_dispatch({"a": chunk_wise})
    manager.apply_worker_meta(
        ucm_conn.UCMWorkerMetadata(load_failed_reqs={"a"}, dump_generation=1)
    )
    manager.record_dump_dispatch({"b": {("FA", b"1")}})
    manager.apply_worker_meta(
        ucm_conn.UCMWorkerMetadata(dump_succeeded_blocks={("FA", b"1", 2)})
    )
    assert manager.lookup_all(HitStore, [b"0", b"1"], "FA") == [False, True]
    assert manager.lookup_all(HitStore, [b"0", b"1"], "WA") == [True, False]


def test_dump_success_intersects_writers_and_unions_disjoint_keys(modules):
    meta_cls = modules[0].UCMWorkerMetadata
    shared = ("FA", b"shared", 1)
    left, right = ("FA", b"left", 1), ("FA", b"right", 1)

    same_key = meta_cls(dump_succeeded_blocks={shared}).aggregate(
        meta_cls(dump_failed_blocks={shared})
    )
    assert same_key.dump_succeeded_blocks == set()
    assert same_key.dump_failed_blocks == {shared}

    silent = meta_cls(dump_succeeded_blocks={shared}).aggregate(meta_cls())
    assert silent.dump_succeeded_blocks == {shared}

    disjoint = meta_cls(writer_group=0, dump_succeeded_blocks={left}).aggregate(
        meta_cls(writer_group=1, dump_succeeded_blocks={right})
    )
    assert disjoint.dump_succeeded_blocks == {left, right}

    stages = meta_cls(pp_rank=0, dump_succeeded_blocks={shared}).aggregate(
        meta_cls(pp_rank=1, dump_failed_blocks={shared})
    )
    assert stages.dump_succeeded_blocks == set()

    hla_stages = meta_cls(
        pp_rank=0, stage_keys_disjoint=True, dump_succeeded_blocks={left}
    ).aggregate(
        meta_cls(pp_rank=1, stage_keys_disjoint=True, dump_succeeded_blocks={right})
    )
    assert hla_stages.dump_succeeded_blocks == {left, right}


def test_engine_without_worker_metadata_tracks_nothing(modules):
    manager = modules[0].RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False, track_bad_dumps=False
    )
    assert manager.record_dump_dispatch({"a": {("FA", K)}}) == 0
    assert manager.lookup_on_prefix(HitStore, [K]) == 0
    manager.submit_dump(WorkerStore(), {"a": {K}}, [K], [0], None, 0)
    assert not manager._dump_blocks_by_request
