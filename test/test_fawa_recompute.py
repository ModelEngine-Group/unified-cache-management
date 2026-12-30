"""CPU regression tests for FAWA request-level load failure recovery."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_ucm_connector_metrics  # installs the existing CPU dependency stubs
from vllm.v1.request import RequestStatus

from ucm.integration.vllm.hla_connector import UCMHybridLinearAttentionConnector
from ucm.integration.vllm.hma_connector import UCMFAWAConnector
from ucm.integration.vllm.ucm_connector import (
    RequestMeta,
    UCMDirectConnector,
    UCMWorkerMetadata,
)


def connector(cls=UCMFAWAConnector):
    obj = object.__new__(cls)
    obj._bypassed_layers = set()
    obj.use_layerwise = False
    # These tests exercise the request-async load/recompute paths.
    obj.use_prefetch = True
    obj.block_size = 16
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


@pytest.mark.parametrize("cls", [UCMDirectConnector, UCMHybridLinearAttentionConnector])
def test_direct_failure_skips_persistent_store_hit(cls):
    obj = connector(cls)
    obj._lookup_all_stages = Mock(
        return_value=1 if cls is UCMDirectConnector else (16, 1, [])
    )
    meta = UCMWorkerMetadata()
    meta.mark_failed("req")
    obj.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    req = SimpleNamespace(request_id="req", status=RequestStatus.PREEMPTED)
    for _ in range(2):
        assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
        obj.update_state_after_alloc(req, None, 0)
    obj.request_block_hasher.assert_not_called()
    obj._lookup_all_stages.assert_not_called()
    assert not obj._pending_async_load_dispatches
    obj.request_finished_all_groups(req, ([],))
    assert not obj._load_failed_req_ids


def test_layerwise_failure_does_not_disable_lookup():
    obj = connector(UCMDirectConnector)
    obj.use_layerwise = True
    meta = UCMWorkerMetadata()
    meta.mark_failed("req")
    obj.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    assert not obj._load_failed_req_ids


def test_direct_missing_recomputes_and_keeps_dump_metadata():
    obj = connector(UCMDirectConnector)
    obj.get_block_size = Mock(return_value=16)
    obj.cp_world_size = 1
    repair = RequestMeta(
        ucm_block_ids=[b"a", b"b", b"c"],
        hbm_hit_block_num=1,
        total_hit_block_num=3,
        num_token_ids=49,
    )
    obj.requests_meta["req"] = repair
    meta = UCMWorkerMetadata()
    meta.mark_failed("req")
    meta.mark_missing("req", [])
    obj.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    req = SimpleNamespace(request_id="req", status=None)
    assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
    assert repair.token_processed == 0

    # Preemption releases block 11 before the first block is complete.
    first = obj._generate_dispatch_meta(repair, 8, [11])
    assert first.dump_block_ids == ([], [])
    req.status = RequestStatus.PREEMPTED
    assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
    resumed = obj._generate_dispatch_meta(obj.requests_meta["req"], 16, [22])
    assert resumed.dump_block_ids == ([b"a"], [22])
    assert repair.vllm_block_ids == [22]


@pytest.mark.parametrize(
    "mode,protocol,allowed",
    [
        ("cuda", True, True),
        ("packed", True, True),
        ("layerwise", True, False),
        ("cuda", False, False),
        ("packed", False, False),
        ("mock", True, False),
    ],
)
def test_hla_recompute_checks_final_connector(monkeypatch, mode, protocol, allowed):
    from ucm.integration.vllm import hla_connector as hla
    from ucm.integration.vllm import ucm_connector as ucm

    config = {"use_layerwise": True, "use_prefetch": True}
    if mode == "mock":
        config["hit_ratio"] = 0.5
    cfg = test_ucm_connector_metrics._vllm_config(launch_config=config)
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    monkeypatch.setattr(ucm.UCMConnector, "_setup_ucm_metrics", lambda *args: None)
    monkeypatch.setattr(
        ucm,
        "KVConnectorTransferResults",
        SimpleNamespace(
            __dataclass_fields__={"failed_recving": object()} if protocol else {}
        ),
    )
    monkeypatch.setattr(UCMFAWAConnector, "can_handle_kv_cache_config", lambda _: False)
    monkeypatch.setattr(
        UCMHybridLinearAttentionConnector, "supports_kv_cache_layout", lambda _: True
    )
    monkeypatch.setattr(hla, "uses_packed_hla_layout", lambda _: mode == "packed")
    monkeypatch.setattr(
        hla,
        "current_platform",
        SimpleNamespace(
            is_cuda_alike=lambda: mode in ("cuda", "mock"), device_type="cuda"
        ),
    )
    monkeypatch.setattr(
        UCMHybridLinearAttentionConnector, "__init__", lambda *args: None
    )

    def create():
        return ucm.UCMConnector(
            cfg,
            ucm.KVConnectorRole.SCHEDULER,
            SimpleNamespace(kv_cache_groups=[object(), object()]),
        )

    if allowed:
        assert type(create().connector) is UCMHybridLinearAttentionConnector
    else:
        with pytest.raises(
            RuntimeError, match="async" if mode == "layerwise" else "failed_recving"
        ):
            create()


def test_direct_store_still_hits_after_failure():
    obj = connector(UCMDirectConnector)
    obj.requests_meta.clear()
    obj.cp_world_size = 1
    obj.enable_record_traces = False
    obj.persist_token_threshold = 0
    obj.request_block_hasher = Mock(return_value=[b"a", b"b"])
    obj._lookup_all_stages = Mock(return_value=1)
    obj._prefetch_direct_hit_key_hotness = Mock()
    obj._get_full_hit_recompute_tokens = Mock(return_value=1)
    req = SimpleNamespace(
        request_id="req", status=None, num_tokens=33, all_token_ids=list(range(33))
    )
    assert obj.get_num_new_matched_tokens(req, 0) == (32, True)
    meta = UCMWorkerMetadata()
    meta.mark_failed("req")
    obj.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    assert obj.get_num_new_matched_tokens(req, 0) == (0, False)
    obj._lookup_all_stages.assert_called_once()


@pytest.mark.parametrize("cls", [UCMFAWAConnector, UCMHybridLinearAttentionConnector])
def test_group_failure_drops_stale_metadata_even_for_missing_blocks(cls):
    obj = connector(cls)
    meta = UCMWorkerMetadata()
    meta.mark_failed("req")
    meta.mark_missing("req", [])
    obj.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    assert not obj.requests_meta
    assert obj._load_failed_req_ids == {"req"}


@pytest.mark.parametrize(
    "mode,layerwise,policy,allowed",
    [
        ("plain", True, "recompute", False),
        ("plain", False, "recompute", True),
        ("plain", True, "fail", True),
        ("cp", True, "recompute", False),
        ("cp", False, "recompute", True),
        ("fawa", True, "recompute", True),
        ("lite", False, "recompute", False),
        ("monitor", False, "recompute", False),
    ],
)
def test_recompute_requires_async_connector(
    monkeypatch, mode, layerwise, policy, allowed
):
    from ucm.integration.vllm import ucm_connector as ucm

    cfg = test_ucm_connector_metrics._vllm_config(
        launch_config={
            "use_layerwise": layerwise,
            "use_prefetch": True,
            "use_lite": mode == "lite",
            "use_inference_duration_monitor": mode == "monitor",
        }
    )
    cfg.kv_transfer_config.kv_load_failure_policy = policy
    cfg.parallel_config.prefill_context_parallel_size = 2 if mode == "cp" else 1
    cfg.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(ucm.UCMConnector, "_setup_ucm_metrics", lambda *args: None)
    monkeypatch.setattr(ucm, "_apply_cuda_indexer_io_config", lambda *args: None)
    monkeypatch.setattr(
        UCMFAWAConnector, "can_handle_kv_cache_config", lambda _: mode == "fawa"
    )
    monkeypatch.setattr(
        UCMHybridLinearAttentionConnector, "supports_kv_cache_layout", lambda _: False
    )
    monkeypatch.setattr(
        ucm,
        "KVConnectorTransferResults",
        SimpleNamespace(__dataclass_fields__={"failed_recving": object()}),
    )
    expected = {"cp": ucm.UCMCPConnector, "fawa": UCMFAWAConnector}.get(
        mode, ucm.UCMLayerWiseConnector if layerwise else ucm.UCMDirectConnector
    )
    monkeypatch.setattr(expected, "__init__", lambda *args: None)

    def create():
        groups = [object(), object()] if mode == "fawa" else [object()]
        return ucm.UCMConnector(
            cfg, ucm.KVConnectorRole.SCHEDULER, SimpleNamespace(kv_cache_groups=groups)
        )

    if allowed:
        assert type(create().connector) is expected
    else:
        with pytest.raises(RuntimeError, match="async"):
            create()
