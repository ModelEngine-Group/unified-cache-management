"""Early prefetch ordering, window lifetimes and Worker callbacks."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def request(key, blocks=2, *, skip=False):
    return NS(
        request_id=key,
        num_preemptions=0,
        num_computed_tokens=0,
        num_tokens=blocks * 128 + 1,
        all_token_ids=range(blocks * 128 + 1),
        skip_reading_external_kv=skip,
    )


def scheduler(ranks=1, *, resident=None):
    from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import ParallelTopology

    context = NS(
        spec=NS(chunk_size=128, groups=()),
        parallel_topology=ParallelTopology(pcp_size=ranks),
        launch_config={},
        fingerprint="test",
        num_hash_lookahead_tokens=0,
        use_prefetch=True,
        use_layerwise=True,
        drop_eagle_block=False,
    )
    engine = EarlyConnectorScheduler(context)
    engine._prefetch_budget = 64
    engine.groups_by_policy = {RestorePolicy.FA: (NS(group_id=0),)}
    engine.shards_by_group = {0: ((0, 0),)}
    engine.shards_by_policy = {RestorePolicy.FA: ((0, 0, 0),)}
    engine._store_scheduler = Mock()
    engine._store_scheduler.lookup_on_prefix.return_value = (-1, False)
    engine._store_scheduler._proxy.UcmError = RuntimeError
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys
    engine._store_scheduler.prepare_offload.return_value = ()
    engine._chunk_hasher = lambda req: tuple(
        f"{req.request_id}:{n}".encode() for n in range(req.num_tokens // 128)
    )
    if resident is None:
        # Tests of grant ordering use readable keys and explicit Store replies.
        engine._lookup_hit_tokens = lambda hashes, _n, local: (
            len(hashes) * 128 - local,
            hashes[local // 128 :],
        )
    else:
        # Exercise V2's real prefix and shard planner for publication and LOAD.
        store = engine._store_scheduler
        store.lookup_on_prefix.side_effect = lambda keys: (
            len(keys) - 1,
            not resident.issuperset(keys),
        )
        store.prepare_prefetch.side_effect = lambda keys: tuple(
            k for k in keys if k not in resident
        )
        store.finish_prefetch.side_effect = lambda keys, ok: (
            resident.update(keys) if ok else None
        )
    return engine


def _keys(engine, req):
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    return make_ucm_chunk_ids(engine._chunk_hasher(req), group_id=0)


def dispatch(engine, *, busy=False):
    return engine.build_connector_meta(
        NS(
            kv_connector_block_state=NS(req_ids=[]),
            num_scheduled_tokens={"running": 1} if busy else {},
        )
    )


def complete(engine, job, rank=0, success=True):
    from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    engine.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                job_results={
                    JobResult(job.job_id, ParallelRank(pcp_rank=rank), success)
                }
            )
        )
    )


def test_prepare_before_demand_and_freeze_partial_round(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    monkeypatch.setattr(
        early_prefetch, "time", NS(monotonic=iter([0, 1, 2, 4, 5, 6]).__next__)
    )
    engine = scheduler()
    for req in (request("long", 8), request("short", 1), request("skip", skip=True)):
        engine.on_new_request(req)
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys[:1]
    first = dispatch(engine).requests
    assert list(first) == ["short", "long"]
    assert engine._store_scheduler.prepare_prefetch.call_count == 2
    complete(engine, first["long"].prefetch_job)
    engine.on_new_request(request("new", 1))
    engine._lookup_hit_tokens = lambda hashes, _n, local: (128, hashes[1:] or hashes)
    assert list(dispatch(engine).requests) == ["long", "new"]


def test_arrival_age_can_outweigh_a_smaller_request(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    monkeypatch.setattr(early_prefetch, "time", NS(monotonic=iter([0, 9, 10]).__next__))
    engine = scheduler()
    engine.on_new_request(request("old", 4))
    engine.on_new_request(request("new", 1))
    assert list(dispatch(engine).requests) == ["old", "new"]


def test_cancel_before_and_after_dispatch_and_duplicate_rank():
    engine = scheduler(ranks=2)
    req = request("r")
    engine.on_new_request(req)
    engine.prepare_waiting()
    engine.request_finished("r")
    store = engine._store_scheduler
    store.finish_prefetch.assert_called_once_with((b"r:0", b"r:1"), False)
    assert not dispatch(engine).requests
    engine.on_new_request(req)
    job = dispatch(engine).requests["r"].prefetch_job
    engine.request_finished("r")
    complete(engine, job)
    complete(engine, job)
    assert store.finish_prefetch.call_count == 1
    with pytest.raises(RuntimeError, match="reuse"):
        engine.on_new_request(req)
    complete(engine, job, 1)
    store.finish_prefetch.assert_called_with(job.ucm_keys, True)
    assert not engine.has_pending_push_work()
    assert "r" not in engine._request_states


def test_demand_rechecks_local_hits_and_failed_prefetch_is_not_a_hit():
    resident = set()
    engine = scheduler(resident=resident)
    req = request("r")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    complete(engine, dispatch(engine).requests["r"].prefetch_job, success=False)
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    engine.update_state_after_alloc(req, 0)
    # A new attempt may use blocks published by another request.
    req.num_preemptions += 1
    resident.update(_keys(engine, req))
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    assert not engine._request_states["r"].prefetch_failed
    engine.request_finished("r")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    assert not engine.has_pending_push_work()


def _resident_request(ranks=1, capacity=4):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    engine = scheduler(ranks)
    engine._prefetch_budget = capacity
    engine.groups_by_policy = {RestorePolicy.FA: (NS(group_id=0),)}
    engine.shards_by_group = {0: ((0, 0),)}
    engine.shards_by_policy = {RestorePolicy.FA: ((0, 0, 0),)}
    engine._lookup_hit_tokens = Mock(return_value=(256, ()))
    req = request("warm")
    engine.on_new_request(req)
    engine.prepare_waiting()
    return engine, req


def _evicted_waiter(*, ranks=1, local=0):
    """Fill a valid window, then evict the waiting prefix before retry."""
    resident = set()
    engine = scheduler(ranks, resident=resident)
    engine._prefetch_budget = 2
    owner, req = request("owner"), request("warm")
    resident.update(_keys(engine, owner))
    resident.update(_keys(engine, req))
    engine.on_new_request(owner)
    assert engine.get_num_new_matched_tokens(owner, 0) == (256, False)
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, local) == (None, False)
    assert "warm" in engine._capacity_waiters
    engine._store_scheduler.prepare_load.assert_called_once_with(_keys(engine, owner))
    resident.difference_update(_keys(engine, req))
    engine.request_finished("owner")
    return engine, req


def _load_plan(keys):
    import numpy as np

    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.protocol import UCMDispatchPlan, UCMShardPlan

    return UCMDispatchPlan(
        RestorePolicy.FA,
        np.arange(len(keys), dtype=np.uint64) * 128,
        (np.arange(len(keys)),),
        (0,),
        (UCMShardPlan(0, 0, 0, keys),),
    )


def test_resident_prefix_survives_until_all_consumers_finish():
    engine, req = _resident_request(ranks=4)
    store = engine._store_scheduler
    store.prepare_load.assert_called_once()
    keys = store.prepare_load.call_args.args[0]
    assert len(keys) == 2
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    store.prepare_prefetch.assert_not_called()
    store.finish_load.assert_not_called()

    plan = engine._prepare_load_plan("warm", _load_plan(keys))
    store.prepare_load.assert_called_once()
    engine.request_finished("warm")
    for rank in (0, 0, 1, 2):
        complete(engine, plan.prepared_job, rank)
        store.finish_load.assert_not_called()
        assert engine._protected_count == 2
    complete(engine, plan.prepared_job, 3)
    store.finish_load.assert_called_once_with(keys, True)
    assert not engine._load_credits
    assert not engine._protected_count
    assert not engine.has_pending_push_work()


def test_load_credit_preserves_frozen_waiters_until_last_rank():
    engine = scheduler(ranks=4, resident=set())
    engine._prefetch_budget = 1000
    store = engine._store_scheduler
    first = request("a", 1000)
    engine.on_new_request(first)
    prefetch = dispatch(engine).requests["a"].prefetch_job
    for rank in range(4):
        complete(engine, prefetch, rank)
    assert engine._resident_windows["a"] == prefetch.ucm_keys

    assert engine.get_num_new_matched_tokens(first, 0) == (1000 * 128, False)
    engine.update_state_after_alloc(first, 1000 * 128)
    engine.on_new_request(request("b", 500))
    assert not dispatch(engine, busy=True).requests
    assert list(engine._capacity_waiters) == ["b"]
    age = engine._continuations["b"]
    generation = engine._capacity_generation
    job = engine._prepare_load_plan("a", _load_plan(prefetch.ucm_keys)).prepared_job
    engine.on_new_request(request("c", 600))
    assert not dispatch(engine).requests
    assert list(engine._capacity_waiters) == ["b", "c"]
    for rank in (0, 0, 1, 2):
        complete(engine, job, rank)
        assert engine._protected_count == 1000
        assert engine._capacity_generation == generation
        assert not engine._retry_available()
    store.finish_load.assert_not_called()

    complete(engine, job, 3)
    store.finish_load.assert_called_once_with(prefetch.ucm_keys, True)
    assert not engine._protected_count
    assert engine._retry_available()
    assert engine._continuations["b"] == age
    retry = dispatch(engine).requests
    assert list(retry) == ["b", "c"]
    assert len(retry["b"].prefetch_job.ucm_keys) == 500
    assert len(retry["c"].prefetch_job.ucm_keys) == 500
    assert engine._protected_count == 1000


def test_shared_load_credit_survives_failed_and_cancelled_reader():
    engine, req = _resident_request(ranks=2, capacity=2)
    keys = engine._resident_windows[req.request_id]
    hashes = engine._request_states[req.request_id].chunk_hashes
    engine._chunk_hasher = lambda _: hashes
    engine.on_new_request(request("other"))
    engine.prepare_waiting()
    first = engine._prepare_load_plan("warm", _load_plan(keys)).prepared_job
    second = engine._prepare_load_plan("other", _load_plan(keys)).prepared_job
    assert engine._protected_count == len(keys)
    engine.request_finished("other")
    complete(engine, second, 1, success=False)
    assert len(engine._load_credits) == 2
    complete(engine, second, 0)
    engine._store_scheduler.finish_load.assert_called_once_with(keys, False)
    assert list(engine._load_credits) == [first.job_id]
    assert not next(engine._prefetch_windows((b"new",)), ())
    complete(engine, first, 0)
    complete(engine, first, 1)
    assert not engine._protected_count
    assert next(engine._prefetch_windows((b"new",)), ()) == (b"new",)


def test_load_credit_retained_if_store_finish_raises():
    engine, req = _resident_request(capacity=2)
    keys = engine._resident_windows[req.request_id]
    job = engine._prepare_load_plan("warm", _load_plan(keys)).prepared_job
    generation = engine._capacity_generation
    store = engine._store_scheduler
    store.finish_load.side_effect = RuntimeError("unfinished")
    with pytest.raises(RuntimeError, match="unfinished"):
        complete(engine, job)
    assert engine._capacity_generation == generation
    assert engine._protected_count == 2
    assert job.job_id in engine._pending_jobs
    assert engine._load_credits[job.job_id] == keys


def test_rejected_demand_has_no_phantom_load_credit():
    engine, req = _resident_request(capacity=2)
    store = engine._store_scheduler
    keys = engine._resident_windows[req.request_id]
    with pytest.raises(RuntimeError, match="exceeds its protected prefix"):
        engine._prepare_load_plan("warm", _load_plan(keys + (b"suffix",)))
    # A larger HBM hit causes a legitimate second PrepareLoad on the suffix.
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    engine.update_state_after_alloc(req, 128)
    store._proxy.UcmError = ValueError
    store.prepare_load.side_effect = RuntimeError("refused")
    plan = engine._prepare_load_plan("warm", _load_plan(keys[1:]))
    assert plan.prepared_job is None
    store.finish_load.assert_called_once_with(keys, False)
    assert not engine._load_credits
    assert not engine._protected_count


def test_resident_budget_exhaustion_rechecks_lower_tier_once():
    engine, req = _evicted_waiter(local=128)
    store = engine._store_scheduler
    assert engine.get_num_new_matched_tokens(req, 128) == (None, False)
    job = dispatch(engine).requests["warm"].prefetch_job
    assert engine.get_num_new_matched_tokens(req, 128) == (None, False)
    store.prepare_prefetch.assert_called_once_with(_keys(engine, req)[1:])
    complete(engine, job)
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    engine.request_finished("warm")
    assert [c.args for c in store.finish_load.call_args_list] == [
        (_keys(engine, request("owner")), False),
        (job.ucm_keys, False),
    ]
    assert not engine._protected_count


def test_recheck_denial_recomputes_only_when_idle():
    engine, req = _evicted_waiter()
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = lambda _: ()
    assert not dispatch(engine, busy=True).requests
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert "warm" in engine._capacity_waiters
    assert not dispatch(engine).requests
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    store.prepare_prefetch.assert_called_once()
    assert not engine.has_pending_push_work()


@pytest.mark.parametrize("reason", ["cancel", "preempt", "hbm", "shutdown"])
def test_unused_resident_window_closes_once(reason):
    engine, req = _resident_request()
    store = engine._store_scheduler
    keys = store.prepare_load.call_args.args[0]
    if reason == "preempt":
        # Preemption follows allocation. A deferred probe alone owns its pins.
        assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
        engine.update_state_after_alloc(req, 0)
        req.num_preemptions += 1
        engine._lookup_hit_tokens.return_value = (0, ())
        assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
        assert engine._request_states["warm"].num_preemptions == 1
    elif reason == "hbm":
        assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
        store.finish_load.assert_not_called()
        engine.update_state_after_alloc(req, 0)
    elif reason == "shutdown":
        engine.shutdown()
    else:
        engine.request_finished("warm")
    store.finish_load.assert_called_once_with(keys, False)
    engine.request_finished("warm")
    engine.shutdown()
    assert store.finish_load.call_count == 1
    assert not engine._resident_windows


def test_hbm_growth_pins_remaining_suffix_before_dropping_original():
    engine, req = _resident_request()
    store = engine._store_scheduler
    keys = store.prepare_load.call_args.args[0]
    engine._lookup_hit_tokens.return_value = (128, ())
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    plan = engine._prepare_load_plan("warm", _load_plan(keys[1:]))
    assert engine._load_credits[plan.prepared_job.job_id] == keys[1:]
    assert engine._protected_count == 1
    assert [c[0] for c in store.method_calls] == [
        "prepare_load",
        "prepare_load",
        "finish_load",
    ]
    store.prepare_load.assert_called_with(keys[1:])
    store.finish_load.assert_called_once_with(keys, False)
    complete(engine, plan.prepared_job)
    store.finish_load.assert_called_with(keys[1:], True)
    assert engine._protected_count == 0


def test_resident_capacity_reused_after_cancel():
    engine, req = _resident_request(capacity=2)
    store = engine._store_scheduler
    engine.on_new_request(request("second"))
    engine.prepare_waiting()
    store.prepare_load.assert_called_once()
    engine.request_finished(req.request_id)
    engine.on_new_request(request("third"))
    engine.prepare_waiting()
    # prepare_waiting services the released slot before the new arrival.
    assert store.prepare_load.call_count == 2
    assert store.prepare_load.call_args.args[0] == _keys(engine, request("second"))
    assert not dispatch(engine).requests
    assert len(engine._resident_windows["second"]) == 2
    assert list(engine._capacity_waiters) == ["third"]
    assert store.prepare_load.call_count == 2
    engine.shutdown()
    assert store.finish_load.call_count == 2
    assert engine._protected_count == 0


def test_partial_recheck_revalidates_after_each_grant():
    engine, req = _evicted_waiter()
    store = engine._store_scheduler
    keys = _keys(engine, req)
    store.prepare_prefetch.side_effect = lambda batch: batch[:1]
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    first = dispatch(engine).requests["warm"].prefetch_job
    assert first.ucm_keys == keys[:1]
    complete(engine, first)
    # Repeated probes cannot schedule IO or claim the outstanding suffix.
    for _ in range(2):
        assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert store.prepare_prefetch.call_count == 1
    second = dispatch(engine).requests["warm"].prefetch_job
    assert second.ucm_keys == keys[1:]
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    complete(engine, second)
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    engine.request_finished("warm")
    assert store.finish_prefetch.call_count == 2
    assert not engine.has_pending_push_work()


def test_initial_prefetch_rejection_does_not_retry_in_same_probe():
    engine = scheduler()
    req = request("miss")
    engine._store_scheduler.prepare_prefetch.side_effect = lambda _: ()
    engine.on_new_request(req)
    for _ in range(2):
        assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    engine._store_scheduler.prepare_prefetch.assert_not_called()
    assert not dispatch(engine).requests
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    engine._store_scheduler.prepare_prefetch.assert_called_once()


def test_resident_pin_failure_rechecks_without_leaking_or_spinning():
    from ucm.integration.vllm.v2.store_client import StoreIOError

    resident = set()
    engine = scheduler(resident=resident)
    req = request("warm")
    resident.update(_keys(engine, req))
    store = engine._store_scheduler
    store._proxy.UcmError = RuntimeError
    store.prepare_load.side_effect = StoreIOError("pin denied")
    store.prepare_prefetch.side_effect = lambda _: ()
    engine._prefetch_budget = 4
    engine.on_new_request(req)
    engine.prepare_waiting()
    store.prepare_load.assert_called_once()
    resident.clear()
    for _ in range(2):
        assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
        assert not dispatch(engine, busy=True).requests
    assert not dispatch(engine).requests
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    store.prepare_load.assert_called_once()
    store.prepare_prefetch.assert_not_called()
    engine.request_finished(req.request_id)
    store.finish_load.assert_not_called()
    assert engine._protected_count == 0


def test_reissued_prefetch_waits_for_all_ranks_on_failure():
    engine, req = _evicted_waiter(ranks=4)
    store = engine._store_scheduler
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    job = dispatch(engine).requests["warm"].prefetch_job
    for rank in (0, 1, 2):
        complete(engine, job, rank, success=rank != 1)
        assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
        store.finish_prefetch.assert_not_called()
    complete(engine, job, 3)
    store.finish_prefetch.assert_called_once_with(job.ucm_keys, False)
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not engine._resident_windows
    assert not engine.has_pending_push_work()


@pytest.mark.parametrize(
    ("ratio", "exclusive", "budget", "pin_limit"),
    [
        (0.0, 1024, 0, 0),
        (0.25, 1024, 4894, 4894),
        (0.5, 1024, 9788, 9788),
        (0.9, 1024, 17618, 17618),
        (1.0, 1024, 19575, 18551),
        (1.0, 0, 19575, 19575),
        (1.0, 20000, 19575, 9788),
    ],
)
def test_joint_limit_uses_native_aligned_slots(
    monkeypatch, ratio, exclusive, budget, pin_limit
):
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    engine = scheduler()
    engine._store_scheduler = None
    engine.groups_by_policy = {RestorePolicy.FA: ()}
    engine.context.launch_config["store_config"] = {
        "store_pipeline": "Cache|Posix",
        "cache_buffer_capacity_gb": 23,
        "cache_prefetch_window_ratio": ratio,
        "cache_load_exclusive_buffer_number": exclusive,
    }
    monkeypatch.setattr(
        UCMConnectorScheduler, "set_xfer_handshake_metadata", lambda *_: None
    )
    handshake = {0: NS(cache_block_size=1_258_752)}
    if not budget:
        with pytest.raises(ValueError, match="positive prefetch window"):
            engine.set_xfer_handshake_metadata(handshake)
        return
    engine.set_xfer_handshake_metadata(handshake)
    assert engine._prefetch_budget == budget
    keys = tuple(i.to_bytes(4, "big") for i in range(19576))
    assert next(engine._prefetch_windows(keys), ()) == keys[:budget]
    assert engine._window_keys(keys) == keys[:pin_limit]


@pytest.mark.parametrize("last_ok", [True, False])
def test_hbm_bypass_does_not_acknowledge_prefetch(last_ok):
    engine = scheduler(ranks=4)
    req = request("full")
    engine.on_new_request(req)
    job = dispatch(engine).requests["full"].prefetch_job
    assert engine.get_num_new_matched_tokens(req, 255) == (None, False)
    assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    assert engine._request_states["full"].hbm_hit_tokens == 256
    assert not engine._continuations
    engine.update_state_after_alloc(req, 0)
    engine.request_finished("full")
    store = engine._store_scheduler
    for rank in (2, 1, 1, 0):
        complete(engine, job, rank)
        store.finish_prefetch.assert_not_called()
    complete(engine, job, 3, success=last_ok)
    store.finish_prefetch.assert_called_once_with(job.ucm_keys, last_ok)
    assert not engine._request_states
    assert not engine.has_pending_push_work()


def test_full_hbm_arrival_skips_speculation_but_keeps_dump_snapshot():
    engine = scheduler()
    req = request("hot")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    assert not dispatch(engine).requests
    engine._store_scheduler.prepare_prefetch.assert_not_called()
    assert len(engine._request_states["hot"].chunk_hashes) == 2


def test_previous_attempt_cannot_be_bypassed_by_resumed_prefix():
    engine = scheduler()
    req = request("resumed")
    engine.on_new_request(req)
    job = dispatch(engine).requests["resumed"].prefetch_job
    assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    engine.update_state_after_alloc(req, 0)
    req.num_preemptions += 1
    assert engine.get_num_new_matched_tokens(req, 256) == (None, False)
    engine._store_scheduler.finish_prefetch.assert_not_called()
    complete(engine, job)
    assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    assert engine._request_states["resumed"].num_preemptions == 1


@pytest.mark.parametrize("new_hit, expected", [(0, 0), (128, None)])
def test_hbm_covers_prefetch_prefix_but_not_the_uncached_tail(new_hit, expected):
    engine = scheduler()
    req = request("prefix", blocks=4)
    engine.on_new_request(req)
    engine._lookup_hit_tokens = Mock(return_value=(256, (b"first", b"second")))
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys[:1]
    job = dispatch(engine).requests["prefix"].prefetch_job
    assert engine.get_num_new_matched_tokens(req, 128) == (None, False)
    engine._lookup_hit_tokens.return_value = (new_hit, ())
    assert engine.get_num_new_matched_tokens(req, 256) == (expected, False)
    engine.request_finished("prefix")
    complete(engine, job)
    assert not engine._prefetch_ends


@pytest.mark.parametrize("observed", [False, True])
def test_priority_charges_unpublished_work_without_extra_lookups(observed):
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    engine = scheduler()
    engine._prefetch_budget = 2
    engine._store_scheduler.lookup_on_prefix.return_value = (0, True)
    engine.on_new_request(request("existing", 2))
    active = dispatch(engine).requests["existing"].prefetch_job
    engine._resident_windows["pinned"] = (b"r:0",)
    keys = (b"r:0", *active.ucm_keys, b"r:3")
    large = _Offer("r", 1.0, 512, keys, keys[1:] if observed else None)
    small = _Offer("s", 1.0, 256, (b"s:0", b"s:1"))
    store = engine._store_scheduler
    store.reset_mock()

    assert engine._order_new_offers([large, small], 4.0) == [small, large]
    assert large.priority(4.0)[0] == (-2.0 if observed else -1.75)
    assert not store.method_calls
    engine._pending_jobs[active.job_id].failed = True
    assert engine._order_new_offers([large, small], 4.0) == [small, large]
    assert large.keys == keys
    complete(engine, active, success=False)
    engine.request_finished("existing")


def test_prepared_waiters_start_in_hrrn_order_before_demand(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch
    from ucm.integration.vllm.v2.protocol import RequestMetadata

    engine = scheduler()
    monkeypatch.setattr(early_prefetch, "time", NS(monotonic=lambda: 8.0))
    normal = request("running", skip=True)
    engine.on_new_request(normal)
    engine._refresh_attempt(engine._request_states["running"])
    for key, length in (("long", 4), ("short", 1)):
        engine.on_new_request(request(key, length))
    assert engine.has_pending_push_work()
    engine._ready.entered.update(long=1.0, short=1.0)
    demand = RequestMetadata("running")
    engine._build_request_plan = Mock(return_value=demand)
    meta = engine.build_connector_meta(
        NS(
            kv_connector_block_state=NS(
                req_ids=["running"],
                get_block_ids=lambda _: (),
                boundary_state_offloads={},
            ),
            num_scheduled_tokens={"running": 1},
        )
    )
    assert list(meta.requests) == ["short", "long", "running"]
    assert meta.requests["running"] is demand
    for key in ("long", "short"):
        engine.request_finished(key)
        complete(engine, meta.requests[key].prefetch_job)
    assert not engine.has_pending_push_work()


def test_arrival_cancellation_clears_undispatched_work():
    engine = scheduler()
    engine.on_new_request(request("new"))
    assert engine.has_pending_push_work()
    engine.request_finished("new")
    assert not engine.has_pending_push_work()
    assert not dispatch(engine).requests


def test_capacity_retry_needs_last_rank_and_rechecks_shared_blocks():
    engine = scheduler(ranks=4)
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = [(b"owner:0",), (), (), (b"wait:1",)]
    for key in ("owner", "wait", "shared"):
        engine.on_new_request(request(key, 1 if key == "owner" else 2))
    job = dispatch(engine).requests["owner"].prefetch_job
    engine.request_finished("owner")
    lookup = engine._lookup_hit_tokens = Mock(
        side_effect=lambda hashes, *_: (
            256,
            (b"wait:1",) if hashes[0] == b"wait:0" else (),
        )
    )
    for rank in (1, 0, 1, 3):
        complete(engine, job, rank=rank)
        assert not dispatch(engine).requests
    lookup.assert_not_called()
    complete(engine, job, rank=2)
    meta = dispatch(engine)
    assert list(meta.requests) == ["wait"]
    assert meta.requests["wait"].prefetch_job.ucm_keys == (b"wait:1",)
    assert store.prepare_prefetch.call_count == 4
    assert not engine._capacity_waiters


def test_capacity_retry_no_poll_or_push_and_demand_wins():
    engine = scheduler()
    req = request("wait")
    owner = request("owner", 1)
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = [(b"owner:0",), ()]
    engine.on_new_request(owner)
    engine.on_new_request(req)
    engine.prepare_waiting()
    engine.request_finished("owner")
    assert not engine.has_pending_push_work()
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    # A new HBM hit can satisfy demand without spending the released credit.
    assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    engine.update_state_after_alloc(req, 0)
    assert not dispatch(engine).requests
    assert not engine._capacity_waiters
    assert store.prepare_prefetch.call_count == 2


def test_capacity_retry_preserves_age_and_waits_for_new_release(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    now = 0
    monkeypatch.setattr(early_prefetch, "time", NS(monotonic=lambda: now))
    engine = scheduler()
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = [
        (b"first:0",),
        (),
        (),
        (b"second:0",),
        (b"old:0",),
        (b"new:0",),
    ]
    engine.on_new_request(request("first", 1))
    engine.on_new_request(request("old", 4))
    engine.prepare_waiting()
    engine.request_finished("first")
    assert not dispatch(engine, busy=True).requests
    assert engine._continuations["old"] == 0
    for _ in range(5):
        assert not dispatch(engine, busy=True).requests
    assert store.prepare_prefetch.call_count == 3
    engine.on_new_request(request("second", 1))
    engine.prepare_waiting()
    engine.request_finished("second")
    now = 100
    engine.on_new_request(request("new", 1))
    now += 1
    assert list(dispatch(engine).requests) == ["old", "new"]


@pytest.mark.parametrize("reason", ["cancel", "preempt", "hbm", "shutdown", "skip"])
def test_capacity_retry_forgets_obsolete_attempts(reason):
    engine = scheduler()
    req = request("old")
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = [(b"owner:0",), ()]
    engine.on_new_request(request("owner", 1))
    engine.on_new_request(req)
    # Coarse clocks can tie both arrivals and the first offer round.
    # The fixture requires the owner to get the only grant.
    engine._ready.entered["owner"] -= 1.0
    engine.prepare_waiting()
    assert "old" in engine._capacity_waiters
    engine.request_finished("owner")
    if reason == "cancel":
        engine.request_finished("old")
        engine.on_new_request(request("old", skip=True))
    elif reason == "preempt":
        req.num_preemptions += 1
    elif reason == "hbm":
        assert engine.get_num_new_matched_tokens(req, 256) == (0, False)
    elif reason == "skip":
        req.skip_reading_external_kv = True
    else:
        engine.shutdown()
    if reason != "shutdown":
        assert not dispatch(engine).requests
    assert not engine._capacity_waiters
    assert store.prepare_prefetch.call_count == 2


def test_capacity_retry_error_is_not_a_refusal():
    engine = scheduler()
    engine._store_scheduler._proxy.UcmError = ValueError
    engine._store_scheduler.prepare_prefetch.side_effect = RuntimeError("backend")
    req = request("failed")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert not dispatch(engine, busy=True).requests
    engine._store_scheduler.prepare_prefetch.assert_called_once()
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not engine._capacity_waiters
    assert not engine.has_pending_push_work()


def test_capacity_retry_after_resident_release_and_partial_refusal():
    resident = set()
    engine = scheduler(resident=resident)
    store = engine._store_scheduler
    warm, partial, fresh = request("warm"), request("partial"), request("new", 1)
    resident.update(_keys(engine, warm))
    keys = _keys(engine, partial)
    store.prepare_prefetch.side_effect = [keys[:1], (), keys[1:], _keys(engine, fresh)]
    engine.on_new_request(warm)
    engine.on_new_request(partial)
    job = dispatch(engine).requests["partial"].prefetch_job
    complete(engine, job)
    assert not dispatch(engine).requests
    assert not engine.has_pending_push_work()
    assert engine._resident_windows["partial"] == keys[:1]
    engine.request_finished(warm.request_id)
    engine.on_new_request(fresh)
    jobs = dispatch(engine).requests
    assert list(jobs) == ["partial", "new"]
    assert jobs["partial"].prefetch_job.ucm_keys == keys[1:]
    assert jobs["new"].prefetch_job.ucm_keys == _keys(engine, fresh)
    store.finish_load.assert_called_once_with(_keys(engine, warm), False)


def test_capacity_retry_bounded_backlog_rotates_without_another_release():
    from ucm.integration.vllm.v2.early_prefetch import _MAX_RETRIES_PER_STEP

    engine = scheduler()
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = lambda keys: keys if keys[0] == b"x:0" else ()
    engine.on_new_request(request("x", 1))
    for index in range(_MAX_RETRIES_PER_STEP + 1):
        engine.on_new_request(request(str(index)))
    engine.prepare_waiting()
    engine.request_finished("x")
    store.prepare_prefetch.reset_mock()
    assert not dispatch(engine).requests
    assert store.prepare_prefetch.call_count == _MAX_RETRIES_PER_STEP
    assert not dispatch(engine).requests
    assert not dispatch(engine).requests
    assert store.prepare_prefetch.call_count == _MAX_RETRIES_PER_STEP + 1
    assert not engine.has_pending_push_work()


def test_capacity_retry_recheck_denied_until_demand_window_closes():
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation

    engine, req = _evicted_waiter()
    store = engine._store_scheduler
    keys = _keys(engine, req)
    # The refusal must observe a live demand window before it can detect
    # the physical release, even though logical early credit never changes.
    job = engine._track_prepared_job(
        engine._allocate_job_id(), JobOperation.LOAD, None, keys[:1]
    )
    store.prepare_prefetch.side_effect = [(), keys]
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert not dispatch(engine).requests
    assert not dispatch(engine).requests
    store.prepare_prefetch.assert_called_once_with(keys)
    generation = engine._capacity_generation
    complete(engine, job, success=False)
    assert engine._capacity_generation == generation
    assert dispatch(engine).requests["warm"].prefetch_job.ucm_keys == keys
    assert store.prepare_prefetch.call_count == 2


def test_split_tier_hits_stay_pinned_through_refusal_retry_and_handoff():
    resident = set()
    engine = scheduler(ranks=2, resident=resident)
    engine._prefetch_budget = 3
    req, owner = request("wait"), request("owner", 1)
    store = engine._store_scheduler
    keys = _keys(engine, req)
    resident.update(keys[:1])
    store.prepare_prefetch.side_effect = [_keys(engine, owner), (), keys[1:]]
    engine.on_new_request(owner)
    engine.on_new_request(req)
    engine._ready.entered["owner"] -= 1
    engine.prepare_waiting()
    store.prepare_load.assert_called_once_with(keys[:1])
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert engine._protected_count == 2
    assert store.prepare_prefetch.call_count == 2
    engine.request_finished("owner")
    job = dispatch(engine).requests["wait"].prefetch_job
    complete(engine, job, rank=1)
    assert engine._protected_count == 2
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    complete(engine, job)
    assert engine._protected_count == 2
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    engine.update_state_after_alloc(req, 256)
    assert engine._resident_windows["wait"] == keys
    assert store.prepare_load.call_count == 2
    plan = engine._prepare_load_plan("wait", _load_plan(keys))
    assert engine._protected_count == 2
    engine.request_finished("wait")
    complete(engine, plan.prepared_job)
    store.finish_load.assert_not_called()
    complete(engine, plan.prepared_job, rank=1)
    store.finish_load.assert_called_once_with(keys, True)
    assert not engine._protected_count


def test_unpublished_shared_fill_cannot_be_pinned_or_released_as_ready():
    engine = scheduler()
    engine._prefetch_budget = 2
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)
    engine.on_new_request(request("shared", 1))
    job = dispatch(engine).requests["shared"].prefetch_job
    complete(engine, job)
    store.prepare_load.assert_not_called()
    engine.request_finished("shared")
    store.finish_load.assert_not_called()


def test_partial_resident_pin_returns_on_failed_prefetch():
    engine = scheduler()
    engine._prefetch_budget = 2
    store = engine._store_scheduler
    store.lookup_on_prefix.side_effect = lambda keys: (0, keys != (b"r:0",))
    store.prepare_prefetch.side_effect = [(b"r:1",)]
    engine.on_new_request(request("r"))
    job = dispatch(engine).requests["r"].prefetch_job
    assert engine._protected_count == 2
    complete(engine, job, success=False)
    assert not dispatch(engine).requests
    store.finish_load.assert_called_once_with((b"r:0",), False)
    assert not engine._protected_count


def test_full_l1_waiter_retries_protection_only_after_pin_release():
    engine, first = _resident_request(capacity=2)
    second = request("second")
    engine.on_new_request(second)
    engine.prepare_waiting()
    assert "second" in engine._capacity_waiters
    assert engine._protected_count == 2
    engine._lookup_hit_tokens.reset_mock()
    assert not dispatch(engine).requests
    engine._lookup_hit_tokens.assert_not_called()
    assert engine.get_num_new_matched_tokens(second, 0) == (None, False)
    engine.request_finished(first.request_id)
    assert not dispatch(engine).requests
    assert len(engine._resident_windows["second"]) == 2
    assert engine.get_num_new_matched_tokens(second, 0) == (256, False)
    assert not engine._capacity_waiters
    assert engine._protected_count == 2
    engine._store_scheduler.prepare_prefetch.assert_not_called()
    engine.request_finished("second")
    assert engine._protected_count == 0


def test_prefix_larger_than_budget_keeps_partial_pin_until_demand():
    engine, req = _resident_request(capacity=1)
    assert "warm" not in engine._capacity_waiters
    assert engine._protected_count == 1
    assert engine.get_num_new_matched_tokens(req, 0) == (128, False)
    pinned = engine._resident_windows["warm"]
    assert pinned == _keys(engine, req)[:1]
    engine.update_state_after_alloc(req, 128)
    assert not engine._capacity_waiters
    job = engine._prepare_load_plan("warm", _load_plan(pinned)).prepared_job
    store = engine._store_scheduler
    store.prepare_load.assert_called_once_with(pinned)
    store.finish_load.assert_not_called()
    assert engine._protected_count == 1
    assert engine._load_credits[job.job_id] == pinned
    complete(engine, job)
    store.finish_load.assert_called_once_with(pinned, True)
    assert not engine._protected_count
    assert not engine._load_credits


def test_shared_resident_prefix_charged_once_even_at_limit():
    engine, first = _resident_request(capacity=2)
    store = engine._store_scheduler
    keys = engine._resident_windows[first.request_id]
    hashes = engine._request_states[first.request_id].chunk_hashes
    engine._chunk_hasher = lambda req: hashes
    second = request("other")
    engine.on_new_request(second)
    engine.prepare_waiting()
    assert engine._resident_windows["other"] == keys
    assert engine._protected_count == 2
    assert not engine._capacity_waiters
    assert [c.args[0] for c in store.prepare_load.call_args_list] == [keys, keys]

    engine.request_finished(first.request_id)
    assert engine._protected_count == 2
    store.finish_load.assert_called_once_with(keys, False)
    job = engine._prepare_load_plan("other", _load_plan(keys)).prepared_job
    assert engine._protected_count == 2
    engine.request_finished("other")
    assert store.finish_load.call_count == 1
    complete(engine, job)
    assert not engine._protected_count
    assert store.finish_load.call_count == 2
    assert store.finish_load.call_args.args == (keys, True)


def test_overlapping_windows_charge_only_new_keys_on_retry():
    engine, first = _resident_request(capacity=3)
    shared = engine._request_states[first.request_id].chunk_hashes[0]
    engine._chunk_hasher = lambda req: (shared, req.request_id.encode())
    for key in ("second", "third"):
        engine.on_new_request(request(key))
    engine.prepare_waiting()
    assert engine._protected_count == 3
    second = engine._resident_windows["second"]
    assert len(second) == 2
    assert second[0] == engine._resident_windows[first.request_id][0]
    assert list(engine._capacity_waiters) == ["third"]
    engine.request_finished(first.request_id)
    assert engine._protected_count == 2
    assert not dispatch(engine).requests
    assert not engine._capacity_waiters
    assert engine._protected_count == 3
    third = engine._resident_windows["third"]
    assert len(third) == 2 and third[0] == second[0] and third[1] != second[1]
    engine.request_finished("third")
    assert engine._protected_count == 2
    engine.request_finished("second")
    assert not engine._protected_count


def test_shared_resident_confirmation_at_limit():
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    engine, req = _resident_request(capacity=2)
    keys = engine._resident_windows[req.request_id]
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (1, False)
    engine._protect_resident_hits(_Offer("s", 1.0, 384, (*keys, b"miss"), (b"miss",)))
    assert engine._resident_windows["s"] == keys
    assert engine._protected_count == 2
    engine._release_resident("s")
    assert engine._protected_count == 2
    engine.request_finished(req.request_id)
    assert not engine._protected_count


def test_joint_budget_tracks_only_native_grants_through_all_receipts():
    engine = scheduler(ranks=2)
    engine._prefetch_budget = 3
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)
    store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    req = request("first", 4)
    engine.on_new_request(req)
    job = dispatch(engine).requests["first"].prefetch_job
    # The fourth key cannot fit even if every other holder releases.
    store.prepare_prefetch.assert_called_once_with((b"first:0", b"first:1", b"first:2"))
    assert engine._prefetch_ends["first"] == 3 * 128
    assert engine._reserved_prefetch == {b"first:0"}

    # Let the scheduler record a second, independently completable claim.
    second = request("second", 2)
    engine._lookup_hit_tokens = lambda *_: (256, ())
    engine.on_new_request(second)
    engine.prepare_waiting()
    assert engine._resident_windows["second"] == _keys(engine, second)
    assert engine.get_num_new_matched_tokens(second, 0) == (256, False)
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    complete(engine, job, rank=1)
    complete(engine, job, rank=1)
    assert engine._reserved_prefetch == {b"first:0"}
    assert engine._protected_count == 3
    complete(engine, job, rank=0)
    assert not engine._reserved_prefetch
    assert engine._protected_count == 3
    assert engine._resident_windows["first"] == job.ucm_keys
    engine.request_finished("second")
    engine.request_finished("first")
    assert not engine._protection_counts


@pytest.mark.parametrize("reason", ["unsent", "sent", "failed", "hbm", "preempt"])
def test_joint_credit_outlives_sent_parent_until_terminal(reason):
    engine = scheduler(ranks=2)
    engine._prefetch_budget = 1
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)
    req = request("reader", 1)
    engine.on_new_request(req)
    engine.prepare_waiting()
    assert engine._reserved_prefetch == {b"reader:0"}
    if reason == "unsent":
        engine.request_finished("reader")
        store.finish_prefetch.assert_called_once_with((b"reader:0",), False)
    else:
        job = dispatch(engine).requests["reader"].prefetch_job
        if reason == "sent":
            engine.request_finished("reader")
        elif reason == "hbm":
            assert engine.get_num_new_matched_tokens(req, 128) == (0, False)
        elif reason == "preempt":
            req.num_preemptions += 1
        complete(engine, job, success=reason != "failed")
        assert engine._reserved_prefetch == {b"reader:0"}
        store.lookup_on_prefix.return_value = (0, False)
        complete(engine, job, rank=1)
        store.finish_prefetch.assert_called_once_with(job.ucm_keys, reason != "failed")
    assert not engine._reserved_prefetch
    assert not engine._protection_counts
    store.prepare_load.assert_not_called()


def test_joint_budget_shares_published_pins_and_skips_pending_keys():
    engine = scheduler()
    engine._prefetch_budget = 2
    store = engine._store_scheduler
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, b"busy" in keys)
    engine._pin_confirmed("first", 1.0, (b"a", b"busy"))
    engine._pin_confirmed("second", 2.0, (b"b", b"b", b"c", b"a"))
    assert engine._resident_windows == {"first": (b"a",), "second": (b"b", b"a")}
    assert engine._protected_count == 2
    engine._release_resident("first")
    assert engine._protected_count == 2
    engine._release_resident("second")
    assert not engine._protection_counts


def test_resumed_turn_keeps_original_position_after_partial_denial():
    engine = scheduler()
    store = engine._store_scheduler
    a, b, c = request("a", 3), request("b", 3), request("c", 1)
    for req in (a, b):
        engine.on_new_request(req)
    engine._ready.entered.update(a=1.0, b=1.0)
    store.prepare_prefetch.side_effect = [
        (b"a:0",),
        (b"b:0",),
        (),
        (b"a:1",),
        (b"b:1",),
        (b"c:0",),
    ]
    first = dispatch(engine).requests
    assert list(first) == ["a", "b"]
    complete(engine, first["a"].prefetch_job)
    engine._lookup_hit_tokens = lambda hashes, *_: (
        len(hashes) * 128,
        hashes[1:] or hashes,
    )
    assert not dispatch(engine).requests
    assert "a" in engine._capacity_waiters
    assert engine._continuations["a"] == 1.0
    complete(engine, first["b"].prefetch_job)
    engine.on_new_request(c)
    assert list(dispatch(engine).requests) == ["a", "b", "c"]
    assert engine._continuations["a"] == 1.0


def test_resumed_order_survives_fresh_short_offer_and_backfill():
    engine = scheduler()
    engine._prefetch_budget = 3
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)

    def grant(keys):
        if keys[0].startswith(b"a:"):
            return (b"a:0",) if b"a:0" in keys and engine._retry_attempts else ()
        return keys

    store.prepare_prefetch.side_effect = grant
    engine.on_new_request(request("a", 6))
    engine.prepare_waiting()
    assert list(engine._capacity_waiters) == ["a"]
    engine.on_new_request(request("b", 1))
    engine.prepare_waiting()
    assert list(engine._undispatched_prefetch_jobs.values())[0].request_id == "b"
    engine.request_finished("b")
    engine.on_new_request(request("c", 1))
    engine._ready.entered["c"] = 0
    assert list(dispatch(engine).requests) == ["a", "c"]
    assert not engine._capacity_waiters


@pytest.mark.parametrize("committed", [True, False])
def test_demand_probe_after_partial_completion_does_not_rearm_prefetch(committed):
    engine = scheduler(resident=set())
    engine._prefetch_budget = 2
    req = request("reader")
    keys = _keys(engine, req)
    engine.on_new_request(req)
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    job = dispatch(engine).requests["reader"].prefetch_job
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    complete(engine, job)
    engine.on_new_request(request("new", 1))
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    store.prepare_prefetch.assert_called_once_with(keys)
    assert engine._resident_windows["reader"] == keys[:1]

    # Scheduling, not the demand probe, may resume the missing suffix.
    retry = dispatch(engine).requests
    assert list(retry) == ["reader"]
    suffix = retry["reader"].prefetch_job
    assert suffix.ucm_keys == keys[1:]
    complete(engine, suffix)
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert engine._resident_windows["reader"] == keys
    engine.request_finished("new")
    store.prepare_load.reset_mock()
    if committed:
        engine.update_state_after_alloc(req, 256)
        assert "reader" not in engine._continuations
        plan = engine._prepare_load_plan("reader", _load_plan(keys))
        assert plan.prepared_job.ucm_keys == keys
        store.finish_load.assert_not_called()
        complete(engine, plan.prepared_job)
    else:
        engine.request_finished("reader")
    store.prepare_load.assert_not_called()
    store.finish_load.assert_called_once_with(keys, committed)
    assert not engine._resident_windows
    assert not engine._capacity_waiters
    assert not engine._protected_count


def test_joint_admission_preserves_partial_prefix_without_waiting_for_quota():
    resident = set()
    engine = scheduler(resident=resident)
    engine._prefetch_budget = 394
    req = request("wide", 560)
    keys = _keys(engine, req)
    resident.update(keys[:200])
    engine.on_new_request(req)
    store = engine._store_scheduler
    job = dispatch(engine).requests["wide"].prefetch_job
    assert engine._resident_windows["wide"] == keys[:200]
    assert job.ucm_keys == keys[200:394]
    assert engine._protected_count == 394
    complete(engine, job)
    assert engine._resident_windows["wide"] == keys[:394]
    assert not engine._reserved_prefetch
    assert engine.get_num_new_matched_tokens(req, 0) == (394 * 128, False)
    engine.update_state_after_alloc(req, 394 * 128)
    store.prepare_load.reset_mock()
    demand = engine._prepare_load_plan("wide", _load_plan(keys[:394]))
    assert demand.prepared_job.ucm_keys == keys[:394]
    store.prepare_load.assert_not_called()
    store.prepare_prefetch.assert_called_once_with(keys[200:394])
    assert engine._protected_count == 394
    complete(engine, demand.prepared_job)
    assert not engine._load_credits
    assert not engine._protected_count
    assert not engine.has_pending_push_work()


def test_unrelated_inflight_turn_allows_new_arrival_to_use_spare_credit():
    engine = scheduler()
    engine._prefetch_budget = 2
    engine._store_scheduler.lookup_on_prefix.return_value = (0, True)
    engine.on_new_request(request("a", 1))
    a = dispatch(engine).requests["a"].prefetch_job
    b = request("b", 1)
    engine.on_new_request(b)
    assert engine.get_num_new_matched_tokens(b, 0) == (None, False)
    assert engine._reserved_prefetch == {b"a:0"}
    engine.prepare_waiting()
    assert engine._reserved_prefetch == {b"a:0", b"b:0"}
    engine.request_finished("b")
    assert engine._reserved_prefetch == {b"a:0"}
    engine.request_finished("a")
    complete(engine, a)
    assert not engine._reserved_prefetch


def test_probe_cannot_spend_credit_released_to_a_frozen_waiter():
    engine = scheduler()
    engine._prefetch_budget = 1
    engine._store_scheduler.lookup_on_prefix.return_value = (0, True)
    engine.on_new_request(request("active", 1))
    engine.prepare_waiting()
    engine.on_new_request(request("waiting", 2))
    engine.prepare_waiting()
    assert list(engine._capacity_waiters) == ["waiting"]
    engine.request_finished("active")
    fresh = request("fresh", 1)
    engine.on_new_request(fresh)
    assert engine.get_num_new_matched_tokens(fresh, 0) == (None, False)
    assert not engine._reserved_prefetch
    assert list(dispatch(engine).requests) == ["waiting"]
    assert engine._reserved_prefetch == {b"waiting:0"}
    assert list(engine._capacity_waiters) == ["fresh"]


def test_new_lower_suffix_obeys_frozen_order_without_blocking_demand():
    engine, warm = _resident_request(capacity=4)
    store = engine._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)
    reader = request("reader", 2)
    engine._lookup_hit_tokens.return_value = (128, ())
    engine.on_new_request(reader)
    engine.prepare_waiting()
    assert len(engine._resident_windows["reader"]) == 1

    engine._lookup_hit_tokens.side_effect = lambda hashes, *_: (
        len(hashes) * 128,
        hashes,
    )
    engine.on_new_request(request("active", 1))
    engine.prepare_waiting()
    engine.on_new_request(request("waiting", 1))
    engine.prepare_waiting()
    engine.request_finished("active")
    # A new SSD suffix cannot expand an already published READY prefix.
    assert engine.get_num_new_matched_tokens(reader, 0) == (128, False)
    assert list(engine._continuations) == ["waiting"]
    assert not engine._reserved_prefetch

    retry = dispatch(engine).requests
    assert list(retry) == ["waiting"]
    assert engine._reserved_prefetch == {b"waiting:0"}
    assert engine.get_num_new_matched_tokens(reader, 0) == (128, False)
    engine.update_state_after_alloc(reader, 128)
    assert "reader" not in engine._continuations
    engine.request_finished("reader")
    engine.request_finished(warm.request_id)
    complete(engine, retry["waiting"].prefetch_job, success=False)
    assert not engine._reserved_prefetch
    assert not engine._protection_counts


def test_joint_room_counts_unique_pins_and_active_grants_once():
    engine = scheduler()
    engine._prefetch_budget = 5
    store = engine._store_scheduler
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    engine._pin_confirmed("first", 0.0, (b"shared", b"other"))
    engine._pin_confirmed("second", 0.0, (b"shared",))
    engine.on_new_request(request("active", 1))
    # An unrelated producer already owns one of the remaining three credits.
    engine._refresh_attempt(engine._request_states["active"])
    assert engine._prepare_prefetch(
        "active", (b"inflight",), 128, engine._ready.entered["active"]
    )
    offered = (b"shared", b"inflight", b"one", b"two", b"one", b"three")
    assert next(engine._prefetch_windows(offered), ()) == (b"one", b"two")
    engine.request_finished("active")
    assert next(engine._prefetch_windows(offered), ()) == (b"inflight", b"one", b"two")
    engine._release_resident("first")
    engine._release_resident("second")
    assert not engine._reserved_prefetch
    assert not engine._protection_counts


def test_early_pin_ceiling_restricts_new_prefetch_to_live_headroom():
    engine = scheduler(ranks=2)
    engine._prefetch_budget = 5
    engine._early_pin_ceiling = 3
    store = engine._store_scheduler
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    engine._pin_confirmed("first", 0.0, (b"a", b"shared"))
    engine._pin_confirmed("second", 0.0, (b"shared",))

    def check_room():
        pins = {k for keys in engine._resident_windows.values() for k in keys}
        grants = engine._reserved_prefetch
        assert pins.isdisjoint(grants)
        free = max(0, engine._prefetch_budget - len(pins | grants))
        unrelated = tuple(bytes([i]) for i in range(6))
        assert next(engine._prefetch_windows(unrelated), ()) == unrelated[:free]

    check_room()
    req = request("reader", 3)
    engine.on_new_request(req)
    engine._lookup_hit_tokens = lambda *_: (384, (b"x", b"y", b"z"))
    store.lookup_on_prefix.return_value = (0, True)
    store.lookup_on_prefix.side_effect = None
    store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    job = dispatch(engine).requests["reader"].prefetch_job
    assert engine._completion_limit == 3
    store.prepare_prefetch.assert_called_once_with((b"x",))
    assert engine._reserved_prefetch == {b"x"}
    check_room()
    assert not engine._window_keys((b"extra",))
    complete(engine, job, rank=1)
    check_room()
    store.lookup_on_prefix.return_value = (0, False)
    complete(engine, job, rank=0)
    assert engine._resident_windows["reader"] == (b"x",)
    assert not engine._reserved_prefetch
    check_room()
    engine.request_finished("reader")
    engine._release_resident("first")
    check_room()
    engine._release_resident("second")
    check_room()


def _fragmented_prefetch(*, late_error=False):
    engine = scheduler(ranks=2, resident=set())
    engine._prefetch_budget = 4
    req = request("r", 6)
    keys = _keys(engine, req)
    store = engine._store_scheduler
    # The claim spans four blocks. An unrelated pin leaves three slots.
    # A pending fill owns the first key, so the Store can backfill the fourth.
    engine._pin_ready("busy", (b"busy",))
    if late_error:
        store._proxy.UcmError = ValueError
        store.prepare_prefetch.side_effect = [keys[1:2], RuntimeError("unavailable")]
    else:
        store.prepare_prefetch.side_effect = lambda batch: tuple(
            k for k in batch if k != keys[0]
        )
    engine.on_new_request(req)
    engine.prepare_waiting()
    engine._release_resident("busy")
    return engine, req


@pytest.mark.parametrize("first", [0, 1])
def test_backfill_waits_for_all_grants_and_ranks(first):
    import pickle

    engine, req = _fragmented_prefetch()
    store = engine._store_scheduler
    entry = dispatch(engine).requests["r"]
    group = pickle.loads(pickle.dumps(entry.prefetch_job))
    keys = _keys(engine, req)
    assert group.ucm_keys == keys[1:4]
    assert [c.args[0] for c in store.prepare_prefetch.call_args_list] == [
        keys[:3],
        keys[3:4],
    ]
    assert engine._protected_count == 3
    assert len(engine._pending_jobs) == 2
    head, tail = group.parts[first], group.parts[1 - first]
    assert head.job_id != tail.job_id
    age = engine._continuations["r"]
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    complete(engine, head, 0)
    complete(engine, head, 0)
    complete(engine, tail, 1)
    store.finish_prefetch.assert_not_called()
    complete(engine, head, 1)
    store.finish_prefetch.assert_called_once_with(head.ucm_keys, True)
    assert engine._request_states["r"].prefetch_job_id == tail.job_id
    assert engine._continuations["r"] == age
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert not dispatch(engine).requests
    assert engine._protected_count == 3
    complete(engine, tail, 0)
    assert [c.args for c in store.finish_prefetch.call_args_list] == [
        (head.ucm_keys, True),
        (tail.ucm_keys, True),
    ]
    assert set(engine._resident_windows["r"]) == set(group.ucm_keys)
    assert not engine._prefetch_parts
    assert not engine._pending_jobs
    engine.request_finished("r")
    assert not engine._protected_count


@pytest.mark.parametrize("mode", ["unsent", "sent", "failed"])
def test_backfill_cancel_or_fail_closes_each_grant_once(mode):
    engine, req = _fragmented_prefetch()
    store = engine._store_scheduler
    engine.prepare_waiting()
    jobs = tuple(engine._prefetch_parts["r"].values())
    if mode != "unsent":
        dispatch(engine)
    if mode != "failed":
        engine.request_finished("r")
    if mode != "unsent":
        store.finish_prefetch.assert_not_called()
        complete(engine, jobs[0], 0, success=False)
        complete(engine, jobs[0], 1)
        assert engine._request_states["r"].prefetch_job_id == jobs[1].job_id
        assert engine._protected_count == 1
        complete(engine, jobs[1], 1)
        complete(engine, jobs[1], 0)
    assert [c.args for c in store.finish_prefetch.call_args_list] == [
        (jobs[0].ucm_keys, False),
        (jobs[1].ucm_keys, mode != "unsent"),
    ]
    if mode == "failed":
        assert engine._request_states["r"].prefetch_failed
        assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
        engine.request_finished("r")
    assert not engine._pending_jobs
    assert not engine._undispatched_prefetch_jobs
    assert not engine._prefetch_parts
    assert not engine._request_states
    assert not engine._protected_count


def test_backfill_skips_duplicates_and_protected_keys_until_exhaustion():
    engine = scheduler()
    engine._prefetch_budget = 5
    store = engine._store_scheduler
    engine._pin_ready("other", (b"held", b"x", b"y", b"z"))
    offered = (b"held", b"a", b"a", b"b", b"a", b"c", b"d")
    req = request("r", len(offered))
    engine.on_new_request(req)
    engine._lookup_hit_tokens = lambda *_: (len(offered) * 128, offered)
    store.lookup_on_prefix.return_value = (0, True)
    store.prepare_prefetch.side_effect = [(), (), (b"c",)]
    job = dispatch(engine).requests["r"].prefetch_job
    assert [c.args[0] for c in store.prepare_prefetch.call_args_list] == [
        (b"a",),
        (b"b",),
        (b"c",),
    ]
    assert job.ucm_keys == (b"c",)
    assert engine._protected_count == 5
    assert not engine._capacity_waiters
    complete(engine, job, success=False)
    engine._release_resident("other")
    assert not engine._protected_count


def test_backfill_late_error_keeps_granted_window_on_receipt_path():
    engine, req = _fragmented_prefetch(late_error=True)
    store = engine._store_scheduler
    job = dispatch(engine).requests["r"].prefetch_job
    assert store.prepare_prefetch.call_count == 2
    assert job.ucm_keys == _keys(engine, req)[1:2]
    assert not engine._capacity_waiters
    engine.request_finished("r")
    complete(engine, job, 0)
    assert engine._protected_count == 1
    complete(engine, job, 1)
    store.finish_prefetch.assert_called_once_with(job.ucm_keys, True)
    assert not engine._protected_count


@pytest.mark.parametrize("failed", [False, True])
def test_backfill_all_parts_close_in_one_report(failed):
    from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    engine, req = _fragmented_prefetch()
    store = engine._store_scheduler
    group = dispatch(engine).requests["r"].prefetch_job
    store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    results = {
        JobResult(
            job.job_id, ParallelRank(pcp_rank=rank), not (failed and idx == rank == 0)
        )
        for idx, job in enumerate(group.parts)
        for rank in range(2)
    }
    output = NS(kv_connector_worker_meta=UCMWorkerMetadata(job_results=results))
    engine.update_connector_output(output)
    engine.update_connector_output(output)
    assert not engine._prefetch_parts
    assert not engine._pending_jobs
    assert engine._request_states["r"].prefetch_job_id is None
    assert engine._request_states["r"].prefetch_failed is failed
    assert engine._protected_count == (0 if failed else 3)
    assert store.finish_prefetch.call_count == 2
    if failed:
        assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    else:
        # The three receipts leave a hole at the first block. Recheck its
        # publication before exposing the four-block protected prefix.
        assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
        assert not dispatch(engine).requests
        assert engine._resident_windows["r"] == _keys(engine, req)[:4]
        assert engine.get_num_new_matched_tokens(req, 0) == (512, False)
        assert store.prepare_prefetch.call_count == 2
    engine.request_finished("r")
    assert not engine._protected_count


def test_backfill_matches_unique_native_headroom_with_shared_credit():
    engine = scheduler()
    store = engine._store_scheduler
    engine._pin_ready("shared", (b"held",))
    keys = (b"a", b"b", b"c", b"d")
    offered = (b"held", b"a", b"a", b"b", b"c", b"a", b"d")
    for mask in range(16):
        eligible = [key for i, key in enumerate(keys) if not mask & (1 << i)]
        for room in range(4):
            engine._prefetch_budget = room + 1
            for spare in range(4):
                visited = []
                admitted = []

                def grant(batch):
                    assert 0 < len(batch) <= room - len(admitted)
                    visited.extend(batch)
                    available = [key for key in batch if key in eligible]
                    accepted = available[: spare - len(admitted)]
                    admitted.extend(accepted)
                    return tuple(accepted)

                store.prepare_prefetch.side_effect = grant
                engine.on_new_request(request("req", 4))
                expected = eligible[: min(room, spare)]
                assert engine._prepare_prefetch(
                    "req", offered, 512, engine._ready.entered["req"]
                ) == bool(expected)
                assert admitted == expected
                assert tuple(visited) == keys[: len(visited)]
                if len(admitted) < room:
                    assert tuple(visited) == keys
                assert engine._protected_count == len(expected) + 1
                assert engine._protected_count <= engine._prefetch_budget
                engine.request_finished("req")
                assert engine._protected_count == 1
                assert not engine._pending_jobs
                assert not engine._prefetch_parts
                assert not engine._reserved_prefetch
    engine._release_resident("shared")
    assert not engine._protected_count


def _retry_engine(budget, ranks=1):
    engine = scheduler(ranks=ranks)
    engine._prefetch_budget = budget
    engine._store_scheduler.lookup_on_prefix.return_value = (0, True)
    engine._lookup_hit_tokens = Mock(wraps=engine._lookup_hit_tokens)
    return engine


@pytest.mark.parametrize("budget", [1000, 1001])
def test_retry_signal_equal_repin_does_not_probe_unrelated_waiter(budget):
    engine = _retry_engine(budget, ranks=4)
    store = engine._store_scheduler
    owner = request("owner", 1000)
    engine.on_new_request(owner)
    job = dispatch(engine).requests["owner"].prefetch_job
    engine.on_new_request(request("wait", 1))
    store.prepare_prefetch.side_effect = lambda keys: ()
    assert not dispatch(engine).requests
    assert list(engine._capacity_waiters) == ["wait"]
    generation = engine._capacity_generation
    age = engine._continuations["wait"]
    assert store.prepare_prefetch.call_count == (1 if budget == 1000 else 2)
    store.prepare_prefetch.reset_mock()
    store.lookup_on_prefix.side_effect = lambda keys: (
        len(keys) - 1,
        keys[0] == b"wait:0",
    )
    engine._lookup_hit_tokens.reset_mock()
    for rank in (0, 0, 1, 2, 3):
        complete(engine, job, rank)
        assert engine._protected_count == 1000
    assert engine._resident_windows["owner"] == job.ucm_keys
    engine.update_state_after_alloc(owner, 128000)
    # The owner was scheduled but has not dispatched its LOAD yet.
    for _ in range(3):
        assert not dispatch(engine, busy=True).requests
    engine._lookup_hit_tokens.assert_not_called()
    store.prepare_prefetch.assert_not_called()
    assert engine._capacity_generation == generation
    assert engine._continuations["wait"] == age
    load = engine._prepare_load_plan("owner", _load_plan(job.ucm_keys)).prepared_job
    for rank in (2, 1, 3):
        complete(engine, load, rank)
        assert not dispatch(engine).requests
    engine._lookup_hit_tokens.assert_not_called()
    assert engine._protected_count == 1000
    store.prepare_prefetch.side_effect = lambda keys: keys
    complete(engine, load, 0)
    assert not engine._protected_count
    retry = dispatch(engine).requests["wait"].prefetch_job
    assert retry.ucm_keys == (b"wait:0",)
    assert engine._continuations["wait"] == age
    store.prepare_prefetch.assert_called_once_with((b"wait:0",))


def test_retry_signal_budget_consumed_in_same_pass():
    engine = _retry_engine(1)
    for name in ("active", "first", "last"):
        engine.on_new_request(request(name, 1))
        engine.prepare_waiting()
    assert list(engine._capacity_waiters) == ["first", "last"]
    engine.request_finished("active")
    engine._lookup_hit_tokens.reset_mock()
    engine.prepare_waiting()
    assert engine._lookup_hit_tokens.call_count == 1
    assert list(engine._capacity_waiters) == ["last"]
    assert not engine._retry_available()
    engine.request_finished("first")
    assert list(dispatch(engine).requests) == ["last"]


def test_retry_signal_shared_publication_can_bypass_unrelated_sleeper():
    engine = scheduler(resident=set())
    engine._prefetch_budget = 1
    engine._lookup_hit_tokens = Mock(wraps=engine._lookup_hit_tokens)
    producer = request("producer", 1)
    engine.on_new_request(producer)
    job = dispatch(engine).requests["producer"].prefetch_job
    engine.on_new_request(request("unrelated", 1))
    engine.prepare_waiting()
    hashes = engine._request_states["producer"].chunk_hashes
    engine._chunk_hasher = lambda _: hashes
    shared = request("shared", 1)
    engine.on_new_request(shared)
    engine.prepare_waiting()
    assert list(engine._capacity_waiters) == ["unrelated", "shared"]
    store = engine._store_scheduler
    complete(engine, job)
    engine.update_state_after_alloc(producer, 128)
    engine._lookup_hit_tokens.reset_mock()
    assert not dispatch(engine).requests
    assert engine._lookup_hit_tokens.call_count == 1
    assert engine._resident_windows["shared"] == job.ucm_keys
    assert engine.get_num_new_matched_tokens(shared, 0) == (128, False)
    assert engine._protected_count == 1
    assert "unrelated" in engine._capacity_waiters
    engine.request_finished("producer")
    assert not dispatch(engine).requests
    assert engine._lookup_hit_tokens.call_count == 1
    assert store.prepare_prefetch.call_count == 1


def test_retry_signal_native_release_only_after_last_shared_reference():
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation

    engine = _retry_engine(2)
    store = engine._store_scheduler
    readers = [
        engine._track_prepared_job(
            engine._allocate_job_id(), JobOperation.LOAD, None, (b"demand",)
        )
        for _ in range(2)
    ]
    engine.on_new_request(request("waiting", 1))
    store.prepare_prefetch.side_effect = [(), (b"waiting:0",)]
    assert not dispatch(engine).requests
    complete(engine, readers[0])
    assert not dispatch(engine).requests
    assert engine._lookup_hit_tokens.call_count == 1
    assert store.prepare_prefetch.call_count == 1
    complete(engine, readers[1])
    assert list(dispatch(engine).requests) == ["waiting"]
    assert store.prepare_prefetch.call_count == 2


@pytest.mark.parametrize("operation", ["LOAD", "DUMP", "OFFLOAD"])
def test_retry_signal_physical_wake_only_for_store_refusal(operation):
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation

    engine = _retry_engine(3)
    store = engine._store_scheduler
    job = engine._track_prepared_job(
        engine._allocate_job_id(), JobOperation[operation], None, (b"other",)
    )
    engine.on_new_request(request("producer", 1))
    engine.prepare_waiting()
    engine.on_new_request(request("store", 1))
    store.prepare_prefetch.side_effect = lambda keys: ()
    engine.prepare_waiting()
    engine._chunk_hasher = lambda _: (b"producer:0",)
    engine.on_new_request(request("shared", 1))
    engine.prepare_waiting()
    assert list(engine._capacity_waiters) == ["store", "shared"]
    engine._lookup_hit_tokens.reset_mock()
    store.prepare_prefetch.reset_mock()
    complete(engine, job)
    for _ in range(5):
        engine.prepare_waiting()
    assert engine._lookup_hit_tokens.call_count == 1
    store.prepare_prefetch.assert_called_once_with((b"store:0",))


def test_retry_signal_ignores_replaced_slot_and_rechecks_before_probe():
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation

    engine = _retry_engine(4)
    store = engine._store_scheduler

    def hold(block):
        return engine._track_prepared_job(
            engine._allocate_job_id(), JobOperation.LOAD, None, (block,)
        )

    first = hold(b"first")
    engine.on_new_request(request("waiting", 1))
    store.prepare_prefetch.side_effect = [(), (b"waiting:0",)]
    assert not dispatch(engine).requests
    second = hold(b"second")
    complete(engine, first)
    assert not dispatch(engine).requests
    complete(engine, second)
    third = hold(b"third")
    assert not dispatch(engine).requests
    assert engine._lookup_hit_tokens.call_count == 1
    complete(engine, third)
    assert list(dispatch(engine).requests) == ["waiting"]


def test_lower_subset_applies_only_to_order():
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    keys = tuple(i.to_bytes(16, "big") for i in range(281))
    nearly = _Offer("late", 2.0, 35968, keys, keys[-1:])
    cold = _Offer("first", 1.0, 35968, keys, keys)
    assert nearly.priority(5) < cold.priority(5)
    assert nearly.keys == keys and nearly.priority(5)[0] == -4.0


def test_published_progress_changes_only_the_next_score():
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    keys = tuple(i.to_bytes(16, "big") for i in range(100))
    initial = _Offer("a", 1.0, 12800, keys, keys)
    for published in (0, 30, 80):
        current = replace(initial, lower_keys=keys[published:])
        assert current.priority(3.0)[0] == -(1 + 2 / (100 - published))
        assert current.keys is keys
    assert initial.priority(3.0)[0] == -1.02


def test_lower_slice_drops_incomplete_tail():
    from ucm.integration.vllm.v2.early_prefetch import scoring_keys

    a, b, c, d = (i.to_bytes(16, "big") for i in range(4))
    assert scoring_keys((a, b, c), b + d) == (b,)
    assert scoring_keys((a, b, c), a + b + c) == (a, b, c)
    assert scoring_keys((a, b, c), d) is None
    assert scoring_keys((a, b, c), b"broken") is None
    assert scoring_keys((a, b, c), None) is None


def test_truncated_or_failed_observation_keeps_the_original_offer():
    engine = scheduler()
    engine._observer = Mock()
    engine._observer.end.return_value = None
    engine.on_new_request(request("first", 2))
    offer = engine._offer("first", 1.0)
    assert offer.lower_keys is None and offer.priority(5)[0] == -3.0
    engine._match = Mock(side_effect=ValueError("invalid lookup"))
    with pytest.raises(ValueError, match="invalid lookup"):
        engine._offer("first", 1.0)
    assert engine._observer.end.call_count == 2


@pytest.fixture
def step(monkeypatch):
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreIOError,
        TransferTask,
    )

    calls = []
    releases = []
    failures = set()

    def record(action, job, layer):
        item = (action, job, layer)
        calls.append(item)
        if item in failures:
            raise StoreIOError("injected transfer failure")

    def load(job, batches, *, is_layerwise, prerequisite_handle):
        assert is_layerwise and len(batches) == 1
        layer = batches[0].layer
        record("load", job.job_id, layer)
        return TransferTask(job.job_id, layer, prerequisite_handle)

    def wait(task):
        record("wait", task.job_id, task.sub_job_id)

    def make_request(job):
        plan = NS(
            prepared_job=PreparedJob(job, (b"prefix",)),
            vllm_block_ids_by_group=((job, 0),),
            state_checkpoint_block_ids_by_group=(),
        )
        return RequestMetadata(str(job), load_plans=(plan,))

    monkeypatch.setattr(connector_worker, "create_device", lambda: None)
    context = NS(
        spec=None, parallel_topology=None, use_layerwise=True, rank=ParallelRank()
    )
    worker = EarlyConnectorWorker(context, None, num_hidden_layers=8)
    worker.layout = NS(layer_ids=(1, 3, 7), layer_id_by_name={"a": 1, "b": 3, "c": 7})
    worker._device = NS(
        shared_event_scope=nullcontext,
        acquire_event_handle=lambda: 42,
        release_event_handle=releases.append,
        destroy_event_handles=lambda: None,
    )
    worker._store_worker = NS(load=load, wait=wait, close=lambda: None)
    worker._build_transfer_batches = lambda plan, is_dump, layer_id: (
        NS(layer=layer_id),
    )
    meta = UCMConnectorMetadata(requests={str(i): make_request(i) for i in (1, 2)})
    worker.begin_step(meta)
    return NS(
        worker=worker, meta=meta, calls=calls, releases=releases, failures=failures
    )


def _phase(action, layer):
    return [(action, job, layer) for job in (1, 2)]


def _results(step):
    return sorted(
        (result.job_id, result.success)
        for result in step.worker._completion_metadata.job_results
    )


def test_submit_whole_batch_then_advance_once(step):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    assert step.calls == _phase("load", 1)
    with pytest.raises(RuntimeError, match="still active"):
        worker.begin_step(step.meta)
    worker.wait_for_layer_load("a")
    worker.wait_for_layer_load("a")
    assert step.calls == _phase("load", 1) + _phase("wait", 1) + _phase("load", 3)
    assert step.releases == [42, 42]
    worker.wait_for_layer_load("c")
    worker.wait_for_layer_load("b")
    assert not _results(step)
    worker.finish_forward(step.meta)
    worker.finish_forward(step.meta)
    assert step.calls == sum(
        (_phase("load", i) + _phase("wait", i) for i in (1, 3, 7)), []
    )
    assert step.releases == [42] * 6
    assert _results(step) == [(1, True), (2, True)]


@pytest.mark.parametrize("empty_tail", [False, True])
def test_early_layer_metrics_count_one_batch(step, monkeypatch, empty_tail):
    from ucm.integration.vllm.v2 import connector_worker

    span = "layerwise_batch_load_span_ms"
    waits = "layerwise_batch_load_wait_duration_sum_ms"
    worker = step.worker
    worker._metrics = NS(enabled={span, waits}, record_duration=Mock())
    worker.begin_step(step.meta)
    if empty_tail:
        batches = worker._build_transfer_batches
        worker._build_transfer_batches = lambda plan, is_dump, layer_id: (
            () if layer_id == 7 else batches(plan, is_dump, layer_id)
        )
    # Submission at 0, waits at 2-3, 5-7 and (if nonempty) 9-12.
    clock = Mock(side_effect=[0, 2, 3, 5, 7, 9, 12])
    monkeypatch.setattr(connector_worker, "time", NS(perf_counter=clock))
    worker.start_load_kv(step.meta, None)
    worker.wait_for_layer_load("a")
    record = worker._metrics.record_duration
    record.assert_not_called()
    worker.finish_forward(step.meta)
    worker.finish_forward(step.meta)
    assert [call.args for call in record.call_args_list] == [
        (span, 7 if empty_tail else 12),
        (waits, 3 if empty_tail else 6),
    ]
    assert _results(step) == [(1, True), (2, True)]


def test_missing_callbacks_drain_before_completion(step):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    worker.wait_for_save(step.meta)
    assert step.calls[-2:] == _phase("wait", 7)
    assert step.releases == [42] * 6
    assert _results(step) == [(1, True), (2, True)]
    worker.begin_step(step.meta)
    worker.start_load_kv(step.meta, None)
    assert step.calls[-2:] == _phase("load", 1)
    worker.finish_forward(step.meta)


@pytest.mark.parametrize("failed", ["load", "wait"])
def test_failed_transfer_stops_only_its_request(step, failed):
    worker = step.worker
    step.failures.add((failed, 1, 3))
    worker.start_load_kv(step.meta, None)
    worker.wait_for_layer_load("a")
    worker.wait_for_layer_load("b")
    worker.finish_forward(step.meta)
    assert ("load", 1, 7) not in step.calls
    assert step.calls[-1] == ("wait", 2, 7)
    assert step.releases == [42] * 5
    assert _results(step) == [(1, False), (2, True)]
    assert worker.get_block_ids_with_load_errors() == {1}


@pytest.mark.parametrize("teardown", ["unregister_kv_caches", "shutdown"])
def test_teardown_drains_only_submitted_work(step, teardown):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    getattr(worker, teardown)()
    worker.finish_forward(step.meta)
    assert step.calls == _phase("load", 1) + _phase("wait", 1)
    assert step.releases == [42, 42]
    assert _results(step) == [(1, False), (2, False)]


@pytest.fixture
def connector_entry(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

    from ucm.integration.vllm.v2 import store_metrics
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import ParallelTopology, UCMRuntimeContext

    monkeypatch.setattr(store_metrics, "StoreMetrics", Mock())
    ctx = NS(
        launch_config={},
        worker_rank=None,
        parallel_topology=ParallelTopology(),
        fingerprint="test",
        num_hash_lookahead_tokens=0,
        use_prefetch=True,
        use_layerwise=True,
        spec=NS(chunk_size=128, groups=(NS(restore_policy=RestorePolicy.FA),)),
    )
    cfg = NS(
        scheduler_config=NS(scheduler_cls=None),
        kv_transfer_config=NS(kv_load_failure_policy="fail"),
        model_config=NS(enforce_eager=False, hf_text_config=NS(num_hidden_layers=3)),
        compilation_config=NS(cudagraph_mode=NS(has_full_cudagraphs=lambda: True)),
        speculative_config=None,
    )
    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *_: None)
    monkeypatch.setattr(UCMRuntimeContext, "from_vllm_config", lambda *_: ctx)
    return ctx, cfg, NS(kv_cache_groups=[object()])


@pytest.mark.parametrize("mode", ["stock", "native", "ready"])
def test_connector_entry_constructs_one_scheduler_with_graph_suffix(
    monkeypatch, connector_entry, mode
):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2 import early_adapter, ucm_connector

    # The stock entry must not require the optional scheduler.
    ctx, cfg, cache = connector_entry
    if mode == "ready":
        cfg.scheduler_config.scheduler_cls = (
            "ucm.integration.vllm.v2.early_scheduler.EarlyScheduler"
        )
    elif mode == "stock":
        cfg.speculative_config = NS(num_speculative_tokens=3)
    module, attr = (
        (ucm_connector, "UCMConnectorScheduler")
        if mode == "stock"
        else (early_adapter, "EarlyConnectorScheduler")
    )
    implementation = getattr(module, attr)
    selected = Mock(wraps=implementation)
    monkeypatch.setattr(module, attr, selected)
    entry = ucm_connector if mode == "stock" else early_adapter
    connector = entry.UCMConnector(cfg, KVConnectorRole.SCHEDULER, cache)
    selected.assert_called_once_with(
        ctx,
        recompute_tokens=5 if mode == "stock" else 2,
        metrics=connector._store_metrics,
    )
    assert type(connector.connector_scheduler) is implementation
    assert connector.connector_scheduler._metrics is connector._store_metrics
    assert connector.connector_scheduler._recompute_tokens == (
        5 if mode == "stock" else 2
    )
    assert connector.connector_worker is None


@pytest.mark.parametrize("ttft", [False, True])
def test_adapter_constructs_only_the_layer_window_worker(
    monkeypatch, connector_entry, ttft
):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2 import early_adapter

    ctx, cfg, cache = connector_entry
    if ttft:
        cfg.scheduler_config.scheduler_cls = (
            "ucm.integration.vllm.v2.early_scheduler.EarlyScheduler"
        )
    worker = Mock()
    monkeypatch.setattr(early_adapter, "EarlyConnectorWorker", worker)
    entry = early_adapter.UCMConnector(cfg, KVConnectorRole.WORKER, cache)
    assert (
        entry.connector_worker is worker.return_value
        and entry.connector_scheduler is None
    )
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cache.kv_cache_groups.append(object())
    with pytest.raises(ValueError, match="kv_load_failure_policy"):
        early_adapter.UCMConnector(cfg, KVConnectorRole.WORKER, cache)
    worker.assert_called_once_with(
        ctx, cache, num_hidden_layers=3, metrics=entry._store_metrics
    )


@pytest.mark.parametrize("flag", ["use_layerwise", "use_prefetch"])
def test_adapter_rejects_ambiguous_flags(flag):
    from ucm.integration.vllm.v2.early_adapter import _select_components

    with pytest.raises(TypeError, match=flag):
        _select_components(NS(launch_config={flag: "false"}), "fail")


def test_adapter_example_enables_early():
    from pathlib import Path

    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.runtime import _load_launch_config

    root = Path(__file__).resolve().parents[5]
    config_file = root / "examples" / "early_prefetch_v2" / "ucm.yaml"
    kv = NS(kv_connector_extra_config={"UCM_CONFIG_FILE": str(config_file)})
    config = _load_launch_config(NS(kv_transfer_config=kv))
    assert config["use_prefetch"] is True and config["use_layerwise"] is True
    context = NS(
        launch_config=config,
        use_prefetch=config["use_prefetch"],
        use_layerwise=config["use_layerwise"],
        spec=NS(groups=[]),
    )
    assert _select_components(context, "fail") == (
        EarlyConnectorScheduler,
        EarlyConnectorWorker,
    )


def test_early_adapter_selects_layer_window_and_rejects_incompatible_modes():
    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    context = NS(
        launch_config={},
        use_prefetch=True,
        use_layerwise=True,
        spec=NS(groups=(NS(restore_policy=RestorePolicy.FA),)),
    )
    assert _select_components(context, "fail") == (
        EarlyConnectorScheduler,
        EarlyConnectorWorker,
    )
    with pytest.raises(ValueError, match="fail policy"):
        _select_components(context, "recompute")
    context.use_layerwise = False
    with pytest.raises(ValueError, match="layerwise"):
        _select_components(context, "fail")
    context.use_prefetch = False
    with pytest.raises(ValueError, match="use_prefetch"):
        _select_components(context, "fail")
