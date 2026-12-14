"""CPU regression tests for FAWA request-level load failure recovery."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_ucm_connector_metrics  # installs the existing CPU dependency stubs
from vllm.v1.request import RequestStatus

from ucm.integration.vllm.hma_connector import UCMFAWAConnector
from ucm.integration.vllm.ucm_connector import UCMWorkerMetadata


def connector():
    obj = object.__new__(UCMFAWAConnector)
    obj._load_failed_req_ids = set()
    obj.requests_meta = {"req": object()}
    obj._pending_async_load_dispatches = {"req": object()}
    obj._async_load_req_ids = {"req"}
    obj._async_dump_req_ids = set()
    obj._rank_consistency = SimpleNamespace(apply_worker_meta=Mock())
    obj.request_block_hasher = Mock(side_effect=AssertionError("lookup attempted"))
    obj._lookup_external_hit_blocks = Mock(
        side_effect=AssertionError("store lookup attempted")
    )
    return obj


@pytest.mark.parametrize("source", ["transfer", "metadata"])
def test_failed_request_skips_lookup_across_repeated_preemption(source):
    obj = connector()
    meta = UCMWorkerMetadata()
    if source == "metadata":
        meta.mark_failed("req")
    obj.update_connector_output(
        SimpleNamespace(
            failed_recving={"req"} if source == "transfer" else set(),
            kv_connector_worker_meta=meta,
        )
    )
    req = SimpleNamespace(request_id="req", status=RequestStatus.PREEMPTED)
    for _ in range(3):
        assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
    obj.request_block_hasher.assert_not_called()
    obj._lookup_external_hit_blocks.assert_not_called()
    assert "req" not in obj.requests_meta
    assert "req" not in obj._pending_async_load_dispatches
    assert "req" not in obj._async_load_req_ids
    assert obj.request_finished(req, []) == (False, None)
    assert "req" not in obj._load_failed_req_ids


def test_finished_step_cleans_failed_request_without_scheduling_it():
    obj = connector()
    obj._load_failed_req_ids.add("req")
    step = SimpleNamespace(
        preempted_req_ids=set(),
        finished_req_ids={"req"},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )
    meta = obj.build_connector_meta(step)
    assert not meta.request_meta
    assert not obj._load_failed_req_ids


def test_real_scheduler_failure_rolls_back_then_fawa_skips_lookup():
    from test_fawa_vllm_protocol import _engine_protocol

    engine = _engine_protocol()
    req = SimpleNamespace(
        request_id="req",
        num_computed_tokens=1024,
        status=engine.RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    scheduler = object.__new__(engine.Scheduler)
    scheduler.requests = {"req": req}
    scheduler.recompute_kv_load_failures = True
    scheduler.failed_recving_kv_req_ids = set()
    scheduler._refresh_queued_workload = Mock()
    assert scheduler._handle_failed_recving({"req"}) == set()
    assert req.num_computed_tokens == 0
    obj = connector()
    obj.update_connector_output(
        SimpleNamespace(
            failed_recving={"req"},
            kv_connector_worker_meta=None,
        )
    )
    req.status = RequestStatus.PREEMPTED
    assert obj.get_num_new_matched_tokens(req, req.num_computed_tokens) == (0, False)
    obj._lookup_external_hit_blocks.assert_not_called()


@pytest.mark.parametrize("source", ["transfer", "metadata"])
def test_late_failure_does_not_restore_finished_request_marker(source):
    obj = connector()
    step = SimpleNamespace(
        preempted_req_ids=set(),
        finished_req_ids={"req"},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )
    obj.build_connector_meta(step)
    meta = UCMWorkerMetadata()
    if source == "metadata":
        meta.mark_failed("req")
    output = SimpleNamespace(
        failed_recving={"req"} if source == "transfer" else set(),
        kv_connector_worker_meta=meta,
    )
    obj.update_connector_output(output)
    obj.update_connector_output(output)
    assert not obj._load_failed_req_ids
    assert not obj.requests_meta


def test_duplicate_failure_preserves_active_recompute_marker():
    obj = connector()
    output = SimpleNamespace(failed_recving={"req"}, kv_connector_worker_meta=None)
    obj.update_connector_output(output)
    assert "req" not in obj.requests_meta
    obj.update_connector_output(output)
    assert obj._load_failed_req_ids == {"req"}
    req = SimpleNamespace(request_id="req", status=RequestStatus.PREEMPTED)
    assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
