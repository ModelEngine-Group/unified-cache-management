# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""CPU tests for inference timing, bandwidth summaries and V2 cache layouts."""

import importlib.util
import logging
import sys
from enum import Enum
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def monitor(monkeypatch, caplog):
    """Load the real monitor without importing vLLM or initializing a device."""
    path = (
        Path(__file__).resolve().parents[3]
        / "ucm/integration/vllm/inference_duration_monitor_connector.py"
    )
    stubs = {
        "sim.v2.engine_compat": SimpleNamespace(
            num_attn_modules=lambda hf: 1,
            resolve_layer_index=lambda name, *args: int(name.split(".")[2]),
        ),
        "torch": SimpleNamespace(Tensor=object),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": SimpleNamespace(
            KVConnectorBase_V1=type("Base", (), {}),
            KVConnectorMetadata=object,
            KVConnectorWorkerMetadata=object,
            KVConnectorRole=object,
            SupportsHMA=type("SupportsHMA", (), {}),
        ),
        "vllm.v1.core.sched.output": SimpleNamespace(SchedulerOutput=object),
        "vllm.v1.outputs": SimpleNamespace(KVConnectorOutput=object),
        "ucm.integration.vllm.device": SimpleNamespace(
            Device=object, create_device=None
        ),
        "ucm.logger": SimpleNamespace(init_logger=logging.getLogger),
        "ucm.utils": SimpleNamespace(Config=object),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    spec = importlib.util.spec_from_file_location("sim.monitor_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    caplog.set_level(logging.INFO, logger=spec.name)
    return module


def _report(monitor, *samples):
    """Merge worker replies through the same interface used by vLLM."""
    replies = [
        monitor.InferenceDurationMonitorWorkerMetadata(
            dp_rank=2,
            scheduler_iteration_id=7,
            forward_id=5,
            worker_ranks={rank},
            io_by_rank={rank: sample} if sample is not None else {},
        )
        for rank, sample in enumerate(samples)
    ]
    metadata = replies[0]
    for reply in replies[1:]:
        metadata.aggregate(reply)
    connector = object.__new__(monitor.UCMInferenceDurationMonitorConnector)
    connector.update_connector_output(
        SimpleNamespace(kv_connector_worker_meta=metadata)
    )


def _rows(caplog, label):
    prefix = f"Inference IO {label}: "
    return [
        dict(field.split("=") for field in msg[len(prefix) :].split(", "))
        for msg in caplog.messages
        if msg.startswith(prefix)
    ]


def test_sum_rank_rates_using_each_ranks_own_window(monitor, caplog):
    _report(
        monitor,
        monitor._ForwardIO({0: 0, 1: 100_000_000}, 10, 8.0, {0: 2.0, 1: 1.0}),
        monitor._ForwardIO({0: 0, 1: 60_000_000}, 20, 9.0, {0: 3.0, 1: 1.0}),
    )
    assert len(_rows(caplog, "forward")) == 2
    assert len(_rows(caplog, "layer")) == 4
    (forward,) = _rows(caplog, "forward aggregate")
    assert forward == {
        "dp_rank": "2",
        "scheduler_iteration_id": "7",
        "forward_id": "5",
        "workers": "2",
        "forward_load_bytes": "160000030",
        "unattributed_bytes": "30",
    }
    first, second = _rows(caplog, "layer aggregate")
    assert float(first["total_required_GBps"]) == 0
    assert second["load_layer_id"] == "1"
    assert second["workers"] == "2"
    assert second["total_load_bytes"] == "160000000"
    assert second["total_required_GBps"] == "70.000000"
    assert second["max_required_GBps"] == "50.000000"
    assert second["unavailable_workers"] == "0"


def test_round_only_after_summing_rank_rates(monitor, caplog):
    sample = monitor._ForwardIO({1: 1}, 0, 4.0, {0: 3.0})
    _report(monitor, sample, sample)
    second = _rows(caplog, "layer aggregate")[1]
    assert second["load_layer_id"] == "1"
    assert second["total_required_GBps"] == "0.000001"


@pytest.mark.parametrize("size,window", [(None, 2.0), (10, 0.0), (10, float("nan"))])
def test_incomplete_layer_cannot_report_partial_demand(monitor, caplog, size, window):
    _report(
        monitor,
        monitor._ForwardIO({1: 10}, 0, 5.0, {0: 1.0}),
        monitor._ForwardIO({1: size}, 10 if size is None else 0, 5.0, {0: window}),
    )
    (forward,) = _rows(caplog, "forward aggregate")
    assert forward["forward_load_bytes"] == "20"
    second = _rows(caplog, "layer aggregate")[1]
    assert second["load_layer_id"] == "1"
    assert second["total_load_bytes"] == ("null" if size is None else "20")
    assert second["total_required_GBps"] == second["max_required_GBps"] == "null"
    assert second["unavailable_workers"] == "1"


def test_pp_does_not_borrow_prev_stage_window(monitor, caplog):
    _report(
        monitor,
        monitor._ForwardIO({0: 10}, 0, 5.0, {0: 2.0}),
        monitor._ForwardIO({1: 20}, 0, 5.0, {1: 3.0}),
    )
    first, second = _rows(caplog, "layer aggregate")
    assert first["workers"] == second["workers"] == "1"
    assert first["total_required_GBps"] == second["total_required_GBps"] == "null"
    assert all(row["reason"] == "no_prev_layer" for row in _rows(caplog, "layer"))


def test_no_duplicate_logs_for_single_worker_or_timing_only(monitor, caplog):
    _report(monitor, monitor._ForwardIO({0: 10}, 0, 5.0, {0: 2.0}))
    _report(monitor, None, None)
    assert len(_rows(caplog, "forward")) == 1
    assert not _rows(caplog, "forward aggregate")
    assert not _rows(caplog, "layer aggregate")
    assert not _rows(caplog, "forward node")
    assert not _rows(caplog, "layer node")


def test_single_worker_timing_only_logs_duration_aggregate(monitor, caplog):
    stats = monitor.DurationStats()
    stats.observe(2.5)
    metadata = monitor.InferenceDurationMonitorWorkerMetadata(
        worker_ranks={0}, duration_stats={"forward": stats}
    )
    connector = object.__new__(monitor.UCMInferenceDurationMonitorConnector)
    connector.update_connector_output(
        SimpleNamespace(kv_connector_worker_meta=metadata)
    )
    rows = [
        msg
        for msg in caplog.messages
        if msg.startswith("Inference duration aggregate:")
    ]
    assert len(rows) == 1
    assert "workers=1, scope=forward" in rows[0]
    assert "avg_ms=2.500" in rows[0]
    assert not any(msg.startswith("Inference IO ") for msg in caplog.messages)


def test_node_summary_groups_workers_by_host_and_isolates_incomplete_node(
    monitor, caplog
):
    _report(
        monitor,
        monitor._ForwardIO(
            {0: 0, 1: 100_000_000},
            10,
            8.0,
            {0: 2.0, 1: 1.0},
            host="node-a",
            forward_start_ts_ms=1000.0,
            forward_end_ts_ms=1008.0,
            layer_window_ts_ms={0: (1001.5, 1003.5), 1: (1003.5, 1004.5)},
        ),
        monitor._ForwardIO(
            {0: 0, 1: 60_000_000},
            20,
            9.0,
            {0: 3.0, 1: 1.0},
            host="node-a",
            forward_start_ts_ms=1000.2,
            forward_end_ts_ms=1009.2,
            layer_window_ts_ms={0: (1001.6, 1004.6), 1: (1004.6, 1005.6)},
        ),
        monitor._ForwardIO(
            {0: 0, 1: 40_000_000}, 5, 7.0, {0: 2.0, 1: 1.0}, host="node-b"
        ),
        monitor._ForwardIO(
            {0: 0, 1: 40_000_000}, 5, 7.0, {0: 0.0, 1: 1.0}, host="node-b"
        ),
    )
    node_a_fwd, node_b_fwd = _rows(caplog, "forward node")
    assert node_a_fwd == {
        "dp_rank": "2",
        "host": "node-a",
        "scheduler_iteration_id": "7",
        "forward_id": "5",
        "workers": "2",
        "forward_load_bytes": "160000030",
        "unattributed_bytes": "30",
        "start_ts_ms": "1000.000",
        "end_ts_ms": "1009.200",
    }
    assert node_b_fwd == {
        "dp_rank": "2",
        "host": "node-b",
        "scheduler_iteration_id": "7",
        "forward_id": "5",
        "workers": "2",
        "forward_load_bytes": "80000010",
        "unattributed_bytes": "10",
        "start_ts_ms": "null",
        "end_ts_ms": "null",
    }
    node_layers = {
        (row["host"], row["load_layer_id"]): row for row in _rows(caplog, "layer node")
    }
    assert node_layers[("node-a", "1")]["workers"] == "2"
    assert node_layers[("node-a", "1")]["total_load_bytes"] == "160000000"
    assert node_layers[("node-a", "1")]["total_required_GBps"] == "70.000000"
    assert node_layers[("node-a", "1")]["max_required_GBps"] == "50.000000"
    assert node_layers[("node-a", "1")]["unavailable_workers"] == "0"
    assert node_layers[("node-a", "1")]["window_start_ts_ms"] == "1001.500"
    assert node_layers[("node-a", "1")]["window_end_ts_ms"] == "1004.600"
    assert node_layers[("node-b", "1")]["workers"] == "2"
    assert node_layers[("node-b", "1")]["total_load_bytes"] == "80000000"
    assert node_layers[("node-b", "1")]["total_required_GBps"] == "null"
    assert node_layers[("node-b", "1")]["max_required_GBps"] == "null"
    assert node_layers[("node-b", "1")]["unavailable_workers"] == "1"
    assert node_layers[("node-b", "1")]["window_start_ts_ms"] == "null"
    assert node_layers[("node-b", "1")]["window_end_ts_ms"] == "null"
    # DP-wide aggregate still sees the incomplete worker on node-b.
    dp_layer1 = _rows(caplog, "layer aggregate")[1]
    assert dp_layer1["load_layer_id"] == "1"
    assert dp_layer1["workers"] == "4"
    assert dp_layer1["total_required_GBps"] == "null"
    assert dp_layer1["unavailable_workers"] == "1"


def test_single_worker_on_host_logs_node_summary_without_dp_aggregate(monitor, caplog):
    _report(
        monitor,
        monitor._ForwardIO(
            {0: 0, 1: 80_000_000}, 0, 5.0, {0: 2.0, 1: 1.0}, host="node-single"
        ),
    )
    assert not _rows(caplog, "forward aggregate")
    assert not _rows(caplog, "layer aggregate")
    (node_fwd,) = _rows(caplog, "forward node")
    assert node_fwd["host"] == "node-single"
    assert node_fwd["workers"] == "1"
    assert node_fwd["forward_load_bytes"] == "80000000"
    layer0, layer1 = _rows(caplog, "layer node")
    assert layer0["total_required_GBps"] == "0"
    assert layer1["host"] == "node-single"
    assert layer1["total_required_GBps"] == "40.000000"
    assert layer1["max_required_GBps"] == "40.000000"


def test_rank_windows_preserve_disjoint_loads_on_one_host(monitor, caplog):
    _report(
        monitor,
        monitor._ForwardIO(
            {1: 100_000_000},
            0,
            4.0,
            {0: 2.0, 1: 1.0},
            host="node-a",
            layer_window_ts_ms={0: (1000, 1002), 1: (1002, 1003)},
        ),
        monitor._ForwardIO(
            {1: 60_000_000},
            0,
            5.0,
            {0: 3.0, 1: 1.0},
            host="node-a",
            layer_window_ts_ms={0: (1003, 1006), 1: (1006, 1007)},
        ),
    )
    rows = [row for row in _rows(caplog, "layer") if row["load_layer_id"] == "1"]
    assert [
        (
            row["host"],
            row["rank"],
            row["window_start_ts_ms"],
            row["window_end_ts_ms"],
            row["required_GBps"],
        )
        for row in rows
    ] == [
        ("node-a", "0", "1000.000", "1002.000", "50.000000"),
        ("node-a", "1", "1003.000", "1006.000", "20.000000"),
    ]
    assert _rows(caplog, "layer node")[1]["total_required_GBps"] == "70.000000"
    assert all(row["host"] == "node-a" for row in _rows(caplog, "forward"))


@pytest.mark.parametrize(
    "bad_window", [None, (float("nan"), 5), (2, float("inf")), (4, 4), (5, 3)]
)
@pytest.mark.parametrize("missing_first", [True, False])
def test_partial_timestamps_do_not_invalidate_bandwidth(
    monitor, caplog, bad_window, missing_first
):
    good = monitor._ForwardIO(
        {1: 100_000_000},
        0,
        5.0,
        {0: 2.0},
        host="a",
        forward_start_ts_ms=1,
        forward_end_ts_ms=6,
        layer_window_ts_ms={0: (2, 4)},
    )
    bad = monitor._ForwardIO(
        {1: 60_000_000},
        0,
        6.0,
        {0: 3.0},
        host="a",
        layer_window_ts_ms={} if bad_window is None else {0: bad_window},
    )
    _report(monitor, *((bad, good) if missing_first else (good, bad)))
    second = _rows(caplog, "layer node")[1]
    assert second["load_layer_id"] == "1"
    assert second["total_required_GBps"] == "70.000000"
    assert second["unavailable_workers"] == "0"
    assert second["missing_window_workers"] == "1"
    assert second["window_start_ts_ms"] == second["window_end_ts_ms"] == "null"
    rank_rows = [row for row in _rows(caplog, "layer") if row["load_layer_id"] == "1"]
    invalid = rank_rows[0 if missing_first else 1]
    assert invalid["window_start_ts_ms"] == invalid["window_end_ts_ms"] == "null"
    (forward,) = _rows(caplog, "forward node")
    assert forward["start_ts_ms"] == forward["end_ts_ms"] == "null"
    assert any("window timestamps" in msg for msg in caplog.messages)


@pytest.mark.parametrize("idle_window", [{}, {0: (50, 60)}])
def test_zero_load_rank_does_not_change_node_window(monitor, caplog, idle_window):
    _report(
        monitor,
        monitor._ForwardIO(
            {1: 10}, 0, 3.0, {0: 2.0}, host="a", layer_window_ts_ms={0: (1, 3)}
        ),
        monitor._ForwardIO(
            {1: 0}, 0, 12.0, {0: 10.0}, host="a", layer_window_ts_ms=idle_window
        ),
    )
    second = _rows(caplog, "layer node")[1]
    assert second["load_layer_id"] == "1"
    assert second["missing_window_workers"] == "0"
    assert second["window_start_ts_ms"] == "1.000"
    assert second["window_end_ts_ms"] == "3.000"


def test_offset_failure_keeps_measured_duration(monitor, monkeypatch, caplog):
    monkeypatch.setattr(
        monitor, "Config", lambda cfg: SimpleNamespace(get_config=lambda: {})
    )
    monkeypatch.setattr(monitor.KVConnectorBase_V1, "__init__", lambda *a, **k: None)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(rank=1),
        kv_transfer_config=SimpleNamespace(),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=2),
            hf_config=SimpleNamespace(),
        ),
    )
    worker = monitor.UCMInferenceDurationMonitorConnector(config, role=object())
    worker._get_connector_metadata = lambda: monitor.InferenceDurationMonitorMetadata(
        scheduled_tokens=1, load_counts={0: 1}
    )
    worker._load_estimator = SimpleNamespace(
        estimate_load_bytes=lambda counts: ({1: 60_000_000}, 0)
    )
    events = iter([0, 1, 4, 5])

    def elapsed_ms(start, end):
        if (start, end) == (0, 1):
            raise RuntimeError("device clock unavailable")
        return end - start

    worker._device = SimpleNamespace(
        synchronize=lambda: None,
        record_timing_event=lambda: next(events),
        elapsed_time_ms=elapsed_ms,
    )
    worker.start_load_kv(None)
    worker.wait_for_layer_load("model.layers.0.attn")
    worker.wait_for_layer_load("model.layers.1.attn")
    worker.wait_for_save()
    sample = worker.build_connector_worker_meta().io_by_rank[1]
    assert sample.layer_ms[0] == 3
    assert 0 not in sample.layer_window_ts_ms
    assert "device clock unavailable" in caplog.text
    _report(monitor, sample)
    second = _rows(caplog, "layer")[1]
    assert second["load_layer_id"] == "1"
    assert second["window_layer_id"] == "0"
    assert second["required_GBps"] == "20.000000"
    assert second["window_start_ts_ms"] == second["window_end_ts_ms"] == "null"


def test_dp_rank_prefers_data_parallel_index_for_non_moe(monitor, monkeypatch):
    monkeypatch.setattr(
        monitor, "Config", lambda cfg: SimpleNamespace(get_config=lambda: {})
    )
    monkeypatch.setattr(monitor.KVConnectorBase_V1, "__init__", lambda *a, **k: None)

    vllm_config = SimpleNamespace(
        speculative_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            data_parallel_index=3, data_parallel_rank=0, rank=1
        ),
        kv_transfer_config=SimpleNamespace(),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=2),
            hf_config=SimpleNamespace(),
        ),
    )
    connector = monitor.UCMInferenceDurationMonitorConnector(
        vllm_config, role=object(), kv_cache_config=None
    )
    assert connector._dp_rank == 3

    vllm_config.parallel_config = SimpleNamespace(data_parallel_rank=2, rank=0)
    connector_fallback = monitor.UCMInferenceDurationMonitorConnector(
        vllm_config, role=object(), kv_cache_config=None
    )
    assert connector_fallback._dp_rank == 2


@pytest.fixture
def v2_monitor(monitor, monkeypatch):
    """Load the V2 entry point with CPU timing events and a resolved toy layout."""
    policy = SimpleNamespace(FA="FA", WA="WA", STATE="State")
    context = SimpleNamespace(
        launch_config={},
        shared_kv_cache_layers=set(),
        num_hash_lookahead_tokens=0,
        parallel_topology=SimpleNamespace(pp_size=1),
        rank=SimpleNamespace(pcp_rank=0),
        spec=SimpleNamespace(
            device_type="npu",
            num_attn_module=1,
            chunk_size=16,
            groups=[
                SimpleNamespace(group_id=i, restore_policy=p)
                for i, p in enumerate((policy.FA, policy.WA, policy.STATE, None))
            ],
        ),
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_load_failure_policy="fail"),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(rank=0),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=2),
            hf_config=SimpleNamespace(model_type="test"),
        ),
    )

    def layout(ctx, cache_config, caches, *, num_hidden_layers):
        assert num_hidden_layers == 2
        return ctx.spec, {
            0: ({0: 100, 1: 200}, 0, set()),
            1: ({1: 30}, 0, set()),
            2: ({1: 5}, 0, set()),
        }

    def resolve(name, device, layers, count):
        parts = name.split(".")
        return int(parts[2]) * count + (int(parts[4]) if count == 2 else 0)

    def make_context(*args):
        if getattr(context, "missing_checkpoints", False):
            raise ValueError("connector v2 requires Mamba prefix checkpoints")
        return context

    stubs = {
        "sim.v2.kv_cache_spec": SimpleNamespace(RestorePolicy=policy),
        "sim.v2.runtime": SimpleNamespace(
            UCMStorageHandshake=SimpleNamespace,
        ),
        "sim.v2.engine_compat": SimpleNamespace(
            resolve_layer_index=resolve,
            num_attn_modules=lambda hf: 2 if hf.model_type == "longcat_flash" else 1,
        ),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(monitor, "_monitor_context", make_context)
    monkeypatch.setattr(monitor, "_build_monitor_layout", layout)
    options = {
        "inference_duration_monitor_enable_io": True,
        "inference_duration_monitor_fake_hit_ratio": 1.0,
    }
    monkeypatch.setattr(
        monitor, "Config", lambda cfg: SimpleNamespace(get_config=lambda: options)
    )
    monkeypatch.setattr(monitor.KVConnectorBase_V1, "__init__", lambda *a, **kw: None)
    cls = monitor.UCMInferenceDurationMonitorConnector
    return cls, config, context, options


def _step(tokens, new=False):
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r")] if new else [],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"r": tokens} if tokens else {},
        preempted_req_ids=set(),
        has_sync_kv_loads=False,
    )


@pytest.mark.parametrize("new,hit", [(True, 48), (True, 0), (False, 0)])
def test_v2_monitor_mrv2_step(v2_monitor, new, hit):
    """Exercise the inner monitor after layer dispatch, not Ascend routing."""
    cls, cfg, ctx, options = v2_monitor
    assert cls.requires_piecewise_for_cudagraph(options)
    assert cls.supports_composite_kv_loads and cls.supports_composite_kv_saves
    scheduler = cls(cfg, "scheduler", object())
    worker = cls(cfg, "worker", object())
    events = iter([0, 1, 3, 5])
    worker._create_device = lambda: SimpleNamespace(
        synchronize=lambda: None,
        record_timing_event=lambda: next(events),
        elapsed_time_ms=lambda a, b: b - a,
    )
    worker.register_kv_caches({})
    req = SimpleNamespace(request_id="r", num_tokens=64, skip_reading_external_kv=False)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (48, False)
    scheduler.update_state_after_alloc(req, None, hit)
    step = _step(1, new)
    meta = scheduler.build_connector_meta(step)
    assert step.has_sync_kv_loads
    assert meta.load_counts == ({0: 3, 1: 1, 2: 2} if hit else {})
    worker._get_connector_metadata = lambda: meta
    if step.has_sync_kv_loads:
        worker.start_load_kv(None)
    for i in range(2):
        worker.wait_for_layer_load(f"model.layers.{i}.v41_attn")
    worker.wait_for_save()
    sample = worker.build_connector_worker_meta().io_by_rank[0]
    assert sample.layer_ms == {0: 2, 1: 2}
    assert sample.layer_bytes == ({0: 300, 1: 640} if hit else {0: 0, 1: 0})
    assert scheduler.build_connector_meta(_step(1)).load_counts == {}
    idle = _step(0)
    scheduler.build_connector_meta(idle)
    assert not idle.has_sync_kv_loads


def test_v2_monitor_pp_threshold_and_preemption(v2_monitor):
    cls, cfg, ctx, options = v2_monitor
    ctx.parallel_topology.pp_size = 2
    ctx.launch_config["load_tokens_threshold"] = 32
    scheduler = cls(cfg, "scheduler", object())
    ctx.spec = SimpleNamespace(**{**vars(ctx.spec), "chunk_size": 32})
    worker = cls(cfg, "worker", object())
    assert scheduler._is_pp and worker._is_pp
    scheduler.set_xfer_handshake_metadata_pp_aware(
        {(0, 0): worker.get_handshake_metadata()}
    )
    assert scheduler.get_block_size() == 32
    req = SimpleNamespace(request_id="r", num_tokens=64, skip_reading_external_kv=False)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
    req.num_tokens = 65
    assert scheduler.get_num_new_matched_tokens(req, 0) == (64, False)
    req.skip_reading_external_kv = True
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
    scheduler.update_state_after_alloc(req, None, 64)
    step = _step(1)
    step.preempted_req_ids.add("r")
    assert scheduler.build_connector_meta(step).load_counts == {}


def test_v2_monitor_guards(v2_monitor):
    cls, cfg, ctx, options = v2_monitor
    cfg.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix caching"):
        cls(cfg, "scheduler", object())
    cfg.cache_config.enable_prefix_caching = False
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    with pytest.raises(ValueError, match="fail"):
        cls(cfg, "scheduler", object())
    cfg.kv_transfer_config.kv_load_failure_policy = "fail"
    cfg.speculative_config = object()
    with pytest.raises(ValueError, match="speculative"):
        cls(cfg, "scheduler", object())


@pytest.mark.parametrize("ratio,expected", [(1.0, 48), (0.7, 32), (0.1, 0)])
def test_v2_timing_only_aligns_fake_hits(v2_monitor, ratio, expected):
    cls, cfg, ctx, options = v2_monitor
    options.pop("inference_duration_monitor_enable_io")
    options["inference_duration_monitor_fake_hit_ratio"] = ratio
    scheduler = cls(cfg, "scheduler", object())
    req = SimpleNamespace(num_tokens=64, skip_reading_external_kv=False)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (expected, False)
    assert scheduler.get_block_size() == 16
    step = _step(1, new=True)
    assert scheduler.build_connector_meta(step).load_counts is None
    assert step.has_sync_kv_loads
    req.num_tokens = 1
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)


def test_v2_timing_only_pp_uses_worker_chunk(v2_monitor):
    cls, cfg, ctx, options = v2_monitor
    options["inference_duration_monitor_enable_io"] = False
    ctx.parallel_topology.pp_size = 2
    scheduler = cls(cfg, "scheduler", object())
    worker = cls(cfg, "worker", object())
    ctx.spec = SimpleNamespace(**{**vars(ctx.spec), "chunk_size": 32})
    worker._create_device = lambda: object()
    worker.register_kv_caches({})
    assert scheduler._is_pp and worker._is_pp
    scheduler.set_xfer_handshake_metadata_pp_aware(
        {(0, 0): SimpleNamespace(spec=None), (1, 0): worker.get_handshake_metadata()}
    )
    assert scheduler.get_block_size() == 32
    scheduler.set_xfer_handshake_metadata_pp_aware({(0, 0): SimpleNamespace(spec=None)})
    assert scheduler.get_block_size() == 32


def test_v2_mamba_without_checkpoints_requires_pure_timing(v2_monitor):
    cls, cfg, ctx, options = v2_monitor
    ctx.missing_checkpoints = True
    for io in (True, False):
        options["inference_duration_monitor_enable_io"] = io
        with pytest.raises(ValueError, match="without prefix checkpoints"):
            cls(cfg, "scheduler", object())
    options["inference_duration_monitor_fake_hit_ratio"] = 0
    scheduler = cls(cfg, "scheduler", object())
    step = _step(1, new=True)
    assert scheduler.build_connector_meta(step).should_collect_duration
    assert step.has_sync_kv_loads


@pytest.mark.parametrize("io", [True, False])
def test_v2_multi_attention_layer_indices(v2_monitor, io):
    cls, cfg, ctx, options = v2_monitor
    cfg.model_config.hf_config.model_type = "longcat_flash"
    options["inference_duration_monitor_enable_io"] = io
    options["inference_duration_monitor_fake_hit_ratio"] = 0
    worker = cls(cfg, "worker", object())
    assert [
        worker._extract_layer_index(f"model.layers.{i}.self_attn.{j}")
        for i in range(2)
        for j in range(2)
    ] == [0, 1, 2, 3]


@pytest.fixture
def v2(monitor, monkeypatch):
    """Run V2 registration and segment arithmetic without vLLM or a Store."""
    package = ModuleType("_monitor_v2")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "ucm/integration/vllm/v2")
    ]
    kinds = Enum(
        "Kind",
        "FULL_ATTENTION MLA_ATTENTION SINK_FULL_ATTENTION SLIDING_WINDOW "
        "SLIDING_WINDOW_MLA MAMBA",
    )
    kvi = SimpleNamespace(
        KVCacheSpecKind=kinds,
        KVCacheGroup=object,
        MambaSpec=type("State", (), {"tp_replicated": False}),
    )
    layouts = {
        name: SimpleNamespace(is_block_outermost=outer, is_block_compact=True)
        for name, outer in (("BLHNC", True), ("LBHNC", False))
    }
    stubs = {
        "_monitor_v2": package,
        "_monitor_v2.store_client": SimpleNamespace(BLOCK_ID_SIZE=16),
        "ucm.logger": SimpleNamespace(init_logger=logging.getLogger),
        "ucm.utils": SimpleNamespace(Config=object),
        "vllm.v1": SimpleNamespace(kv_cache_interface=kvi),
        "vllm.v1.kv_cache_interface": kvi,
        "vllm.v1.kv_cache_layout": SimpleNamespace(KVCacheLayout=layouts),
        "vllm.model_executor.models.utils": SimpleNamespace(
            extract_layer_index=lambda name, count: int(name.split(".")[1])
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": SimpleNamespace(
            KVConnectorHandshakeMetadata=object, KVConnectorRole=object
        ),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    # Only imports under this private package bypass monkeypatch.
    prefix = package.__name__ + "."
    existing = {name for name in sys.modules if name.startswith(prefix)}
    try:
        runtime = import_module("_monitor_v2.runtime")
        monkeypatch.setitem(
            sys.modules,
            "sim.v2.kv_cache_layout",
            import_module("_monitor_v2.kv_cache_layout"),
        )
        yield SimpleNamespace(
            build=monitor._build_monitor_layout,
            runtime=runtime,
            spec=package.kv_cache_spec,
            kvi=kvi,
            kind=kinds,
        )
    finally:
        for name in tuple(sys.modules):
            if name.startswith(prefix) and name not in existing:
                sys.modules.pop(name, None)


def _context(v2, groups, **kwargs):
    runtime = v2.runtime
    return runtime.UCMRuntimeContext(
        role="worker",
        device_type="cpu",
        engine_id=None,
        worker_rank=0,
        rank=kwargs.pop("rank", runtime.ParallelRank()),
        parallel_topology=kwargs.pop("topology", runtime.ParallelTopology()),
        launch_config={},
        use_prefetch=False,
        use_layerwise=False,
        spec=v2.spec.UCMKVCacheSpec(tuple(groups), kwargs.pop("chunk_size", 32), "cpu"),
        fingerprint="test",
        **kwargs,
    )


def _page(ptr, states=16, stride=128):
    # Mimic a BHNC view with four bytes per state and trailing block padding.
    return SimpleNamespace(
        shape=(8, 1, states, 4),
        stride=lambda: (stride, states * 4, 4, 1),
        numel=lambda: np.prod((8, 1, states, 4)),
        element_size=lambda: 1,
        data_ptr=lambda: ptr,
        untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: ptr),
    )


def _config(*groups):
    return SimpleNamespace(
        kv_cache_layout="LBHNC",
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[SimpleNamespace(kv_cache_specs=group) for group in groups],
    )


def test_local_segments_shared_alias_state_and_partial_window(v2):
    group = v2.spec.UCMKVCacheGroupSpec
    context = _context(
        v2,
        [
            group(0, 16, {v2.kind.FULL_ATTENTION}),
            group(1, 16, {v2.kind.SLIDING_WINDOW}, tail_tokens=19),
            group(2, 16, {v2.kind.MAMBA}, dcp_sharded=False),
        ],
        shared_kv_cache_layers=frozenset({"layers.3"}),
        topology=v2.runtime.ParallelTopology(tp_size=2),
        rank=v2.runtime.ParallelRank(tp_rank=1),
        state_shard_ranks={2: (0, 0)},
    )
    fa = SimpleNamespace(num_states=16, max_tp_shards=1)
    config = _config(
        dict.fromkeys(["layers.0", "layers.0.index", "layers.1", "layers.3"], fa),
        {"layers.1.wa": fa},
        {"layers.2": v2.kvi.MambaSpec()},
    )
    page = _page(1000)
    caches = {
        "layers.0": (page, page),
        "layers.0.index": _page(3000),
        "layers.1": _page(5000),
        "layers.1.wa": _page(7000),
        "layers.2": _page(9000, states=1),
    }
    spec, sizes = v2.build(context, config, caches, num_hidden_layers=4)
    assert spec is context.spec
    assert sizes == {
        0: ({0: 256, 1: 128}, 0, set()),
        1: ({1: 76}, 0, set()),
        2: ({2: 4}, 0, set()),
    }


def test_indivisible_page_preserves_total(v2):
    group = v2.spec.UCMKVCacheGroupSpec(0, 16, {v2.kind.FULL_ATTENTION})
    context = _context(v2, [group])
    names = ["layers.0", "layers.1"]
    config = _config(
        dict.fromkeys(names, SimpleNamespace(num_states=16, max_tp_shards=1))
    )
    config.kv_cache_layout = "BLHNC"
    config.kv_cache_tensors = [
        SimpleNamespace(layers=names, offset=0, layer_stride=80, block_stride=192)
    ]
    caches = {name: _page(1000 + 80 * i, stride=192) for i, name in enumerate(names)}
    _, sizes = v2.build(context, config, caches, num_hidden_layers=2)
    assert sizes == {0: ({}, 320, {0, 1})}


def test_pp_reconciles_chunk_but_only_counts_local_dcp_segments(v2, monkeypatch):
    group = v2.spec.UCMKVCacheGroupSpec
    fa = {v2.kind.FULL_ATTENTION}
    context = _context(
        v2,
        [group(0, 16, fa, dcp_size=2), group(1, 64, fa, dcp_sharded=False)],
        topology=v2.runtime.ParallelTopology(tp_size=2, pp_size=2, dcp_size=2),
        rank=v2.runtime.ParallelRank(tp_rank=1, pp_rank=1),
    )

    def gather(reports, local, group):
        spec, metadata = local[0]
        reports[0] = {0: (spec, metadata), 1: (context.spec.groups[1], metadata)}

    dist = SimpleNamespace(all_gather_object=gather)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist))
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        SimpleNamespace(get_pp_group=lambda: SimpleNamespace(cpu_group=None)),
    )
    config = _config({"layers.4": SimpleNamespace(num_states=16, max_tp_shards=2)}, {})
    spec, sizes = v2.build(
        context, config, {"layers.4": _page(1000)}, num_hidden_layers=5
    )
    assert spec.chunk_size == 64
    assert sizes == {0: ({4: 128}, 0, set())}


@pytest.mark.parametrize(
    "block_first,chunk_size,expected", [(True, 16, 80), (False, 8, 32)]
)
def test_single_layer_page_and_partial_chunk(v2, block_first, chunk_size, expected):
    group = v2.spec.UCMKVCacheGroupSpec(0, 16, {v2.kind.FULL_ATTENTION})
    context = _context(v2, [group], chunk_size=chunk_size)
    config = _config({"layers.0": SimpleNamespace(num_states=16, max_tp_shards=1)})
    if block_first:
        config.kv_cache_layout = "BLHNC"
        config.kv_cache_tensors = [
            SimpleNamespace(
                layers=["layers.0"], offset=0, layer_stride=80, block_stride=128
            )
        ]
    _, sizes = v2.build(context, config, {"layers.0": _page(1000)}, num_hidden_layers=1)
    assert sizes == {0: ({0: expected}, 0, set())}


def test_v2_mamba_policy_distinguishes_missing_checkpoints(v2):
    policy = v2.spec.GroupPolicy(
        block_size=16, dcp_sharded=False, kinds=frozenset({v2.kind.MAMBA})
    )
    with pytest.raises(ValueError, match="Mamba prefix"):
        v2.spec._validate_group_policy(0, policy)


def test_monitor_without_store_config_uses_native_v2_spec(v2, monitor, monkeypatch):
    """Only the monitor switches are needed for synchronous V2 matching."""
    for name in ("engine_compat", "kv_cache_spec", "runtime"):
        monkeypatch.setitem(
            sys.modules, f"sim.v2.{name}", import_module(f"_monitor_v2.{name}")
        )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.kv_cache_utils",
        SimpleNamespace(
            resolve_kv_cache_block_sizes=lambda cache, cfg: (16, 16),
            is_mamba_prefix_caching_group=lambda group: False,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.single_type_kv_cache_manager",
        SimpleNamespace(
            DFlashSlidingWindowManager=type("DFlash", (), {}),
            RSWAManager=type("RSWA", (), {}),
            get_kv_cache_kind=lambda manager, specs: v2.kind.FULL_ATTENTION,
        ),
    )
    options = dict(
        use_inference_duration_monitor=True,
        inference_duration_monitor_enable_io=True,
        inference_duration_monitor_fake_hit_ratio=0.5,
    )
    monkeypatch.setattr(
        monitor,
        "Config",
        lambda transfer: SimpleNamespace(
            get_config=lambda: transfer.kv_connector_extra_config
        ),
    )
    monkeypatch.setattr(monitor.KVConnectorBase_V1, "__init__", lambda *a: None)
    monkeypatch.setattr(monitor, "KVConnectorRole", SimpleNamespace(WORKER="worker"))
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=options),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(
            nnodes_within_dp=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=2),
            hf_config=SimpleNamespace(),
        ),
        num_hash_lookahead_tokens=0,
    )
    group = SimpleNamespace(
        block_size=16,
        dcp_sharded=False,
        host_resident=False,
        distinct_specs=(object(),),
        manager_config=SimpleNamespace(manager_cls=object, params=SimpleNamespace()),
    )
    cache = SimpleNamespace(kv_cache_groups=[group], prefix_cacheable_group_ids=(0,))
    assert monitor.inference_duration_monitor_enabled(options)
    scheduler = monitor.UCMInferenceDurationMonitorConnector(config, "scheduler", cache)
    request = SimpleNamespace(
        request_id="a", num_tokens=100, skip_reading_external_kv=False
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (48, False)
    scheduler.update_state_after_alloc(request, None, 48)
    step = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a")],
        num_scheduled_tokens={"a": 52},
        preempted_req_ids=set(),
        has_sync_kv_loads=False,
    )
    assert scheduler.build_connector_meta(step).load_counts == {0: 3}
    assert step.has_sync_kv_loads
    assert "ucm_connectors" not in options
