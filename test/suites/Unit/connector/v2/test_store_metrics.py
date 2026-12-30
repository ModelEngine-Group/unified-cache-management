"""Connector and Store V2 probes, rank attribution and vLLM Prometheus export."""

import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def _exporter(launch_config, registry):
    from prometheus_client import Counter, Gauge, Histogram

    from ucm.integration.vllm.v2.ucm_connector import UCMConnector

    config = {
        "ucm_connectors": [
            {"ucm_connector_name": "UCMConnectorV2", "ucm_connector_config": {}}
        ],
        **launch_config,
    }
    transfer = SimpleNamespace(kv_connector_extra_config=config)
    return UCMConnector.build_prom_metrics(
        SimpleNamespace(kv_transfer_config=transfer),
        {t: partial(t, registry=registry) for t in (Counter, Gauge, Histogram)},
        ["engine"],
        {0: ["0"]},
    )


def test_defaults_match_native_store_and_v1_connector_definitions():
    from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG
    from ucm.integration.vllm.v2.store_metrics import store_metrics_config
    from ucm.integration.vllm.v2.ucm_connector import UCMConnector
    from ucm.metrics_config import get_metric_definitions

    store = Path(__file__).resolve().parents[5] / "ucm/v2/store"
    names = {
        name
        for header in store.glob("*/*_metrics.h")
        for name in re.findall(
            r'"((?:cache|posix)[_.][a-z0-9_.]+)"', header.read_text()
        )
    }
    definitions = get_metric_definitions(store_metrics_config({}))
    assert {d.name for d in definitions if "." in d.name} == names
    assert len({d.vllm_connector_name for d in definitions}) == len(definitions) == 57
    v1 = {d.name: d for d in get_metric_definitions(DEFAULT_METRICS_CONFIG)}
    connector = [d for d in definitions if d.name not in names]
    assert len(connector) == 31
    span = "layerwise_batch_load_span_ms"
    assert all(d == v1[d.name] for d in connector if d.name != span)
    assert {d.multiprocess_mode for d in definitions if d.metric_type == "gauge"} == {
        "livemostrecent"
    }
    assert "handle_preemptions" not in vars(UCMConnector)
    assert (
        next(d.buckets for d in connector if d.name == span)
        == v1["layerwise_batch_load_duration_sum_ms"].buckets
    )
    assert {d.name for d in connector if d.metric_type == "histogram"} == {
        f"connector_{name.lstrip('_')}_duration_ms"
        for name, callback in vars(UCMConnector).items()
        if callable(callback) and hasattr(callback, "__wrapped__")
    } | {
        "connector_get_kv_connector_stats_duration_ms",
        span,
        "layerwise_batch_load_wait_duration_sum_ms",
    }
    assert all("." not in d.vllm_connector_name for d in definitions)


@pytest.mark.parametrize(
    "options",
    [
        {"enable_metrics": "false"},
        {"metrics_config": {}},
        {
            "metrics_config": {
                "histogram": [{"name": "connector_get_finished_duration_ms"}]
            }
        },
        {"metrics_config": {"counter": [{"name": "cache_load_bytes_total"}]}},
        {
            "metrics_config": {
                "consumers": {"vllm_connector": False},
                "counter": [{"name": "cache.load.blocks.reader"}],
            }
        },
    ],
)
def test_disabled_store_metrics_do_not_register_or_collect(monkeypatch, options):
    from ucm.integration.vllm.v2.store_metrics import StoreMetrics
    from ucm.shared.metrics import ucmmetrics

    setup = Mock()
    monkeypatch.setattr(ucmmetrics, "set_up", setup)
    assert StoreMetrics(options, 0).snapshot() is None
    assert _exporter(options, None) is None
    setup.assert_not_called()


def test_store_metrics_config_file_is_an_allowlist(tmp_path):
    from ucm.integration.vllm.v2.store_metrics import store_metrics_config
    from ucm.metrics_config import get_metric_definitions

    path = tmp_path / "metrics.yaml"
    path.write_text(
        "counter:\n  - name: cache.load.blocks.reader\n"
        "  - name: cache_load_bytes_total\n"
        "histogram:\n  - name: posix.open.batch\n    buckets: [1, 5]\n"
    )
    config = store_metrics_config({"metrics_config_path": str(path)})
    counter, histogram = get_metric_definitions(config)
    assert counter.vllm_connector_name == "ucm:cache_load_blocks_reader_total"
    assert histogram.buckets == (1, 5)


def test_store_metrics_export_ranked_deltas(monkeypatch):
    from prometheus_client import CollectorRegistry

    from ucm import metrics_dispatcher
    from ucm.integration.vllm.v2.store_metrics import StoreMetrics
    from ucm.integration.vllm.v2.ucm_connector import UCMConnector
    from ucm.shared.metrics import ucmmetrics

    monkeypatch.setattr(metrics_dispatcher, "_DISPATCHER", None)
    monkeypatch.setattr(ucmmetrics, "set_up", Mock())
    create = Mock()
    monkeypatch.setattr(ucmmetrics, "create_stats", create)
    monkeypatch.setattr(
        ucmmetrics,
        "get_all_stats_and_clear",
        Mock(
            side_effect=[
                (
                    {"posix.lookup.timeouts": 2},
                    {"cache.prefetch.windows": 3},
                    {},
                ),
                ({"cache.load.blocks.reader": 1}, {}, {"posix.job.ok": ([1, 1, 0], 1)}),
                ({}, {}, {}),
            ]
        ),
    )
    scheduler = StoreMetrics({}, None)
    worker = StoreMetrics({"metrics_flush_interval_s": 0}, 0)
    create.assert_any_call("posix.job.ok", "histogram", [0, 1])
    create.assert_any_call("posix.lookup.timeouts", "counter", [])
    stats = UCMConnector.build_kv_connector_stats(scheduler.snapshot().data)
    stats.aggregate(worker.snapshot())
    assert worker.snapshot() is None
    assert ucmmetrics.get_all_stats_and_clear.call_count == 3

    registry = CollectorRegistry()
    _exporter({}, registry).observe(stats.data)
    labels = {"engine": "0", "worker_rank": "scheduler"}
    assert registry.get_sample_value("ucm:posix_lookup_timeouts_total", labels) == 2
    assert registry.get_sample_value("ucm:cache_prefetch_windows", labels) == 3
    labels["worker_rank"] = "0"
    assert registry.get_sample_value("ucm:cache_load_blocks_reader_total", labels) == 1
    assert registry.get_sample_value("ucm:posix_job_ok_count", labels) == 2
    assert registry.get_sample_value("ucm:posix_job_ok_sum", labels) == 1
    assert (
        registry.get_sample_value(
            "ucm:connector_get_kv_connector_stats_duration_ms_count", labels
        )
        == 1
    )


@pytest.fixture
def collector(monkeypatch):
    from ucm import metrics_dispatcher
    from ucm.integration.vllm.v2.store_metrics import StoreMetrics
    from ucm.shared.metrics import ucmmetrics

    monkeypatch.setattr(metrics_dispatcher, "_DISPATCHER", None)
    monkeypatch.setattr(ucmmetrics, "set_up", Mock())
    monkeypatch.setattr(ucmmetrics, "create_stats", Mock())
    updates = Mock()
    monkeypatch.setattr(ucmmetrics, "update_stats", updates)
    return StoreMetrics({}, 0), updates


@pytest.mark.parametrize("role", ["worker", "scheduler"])
def test_stats_throttle_empty_polls_and_flush_on_completion(
    collector, monkeypatch, role
):
    from ucm.integration.vllm.v2 import store_metrics
    from ucm.integration.vllm.v2.ucm_connector import UCMConnector

    metrics, updates = collector
    connector = object.__new__(UCMConnector)
    connector._store_metrics = metrics
    connector.connector_worker = Mock()
    connector.connector_scheduler = Mock()
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(
        store_metrics, "time", SimpleNamespace(monotonic=clock, perf_counter=clock)
    )
    dispatcher = metrics.dispatcher = Mock()
    dispatcher.get_stats_and_clear.side_effect = [
        ({}, {}, {}),
        ({"load_bytes_total": 9}, {}, {}),
        ({}, {}, {}),
    ]
    convert = Mock(wraps=store_metrics.UCMConnectorStats.from_ucm_snapshot)
    monkeypatch.setattr(store_metrics.UCMConnectorStats, "from_ucm_snapshot", convert)
    assert connector.get_kv_connector_stats() is None
    connector.get_transfer_results(set())
    clock.return_value = 10.5
    assert connector.get_kv_connector_stats() is None
    dispatcher.drain_to_consumers.assert_called_once()
    convert.assert_not_called()
    updates.assert_not_called()

    if role == "worker":
        connector.get_transfer_results({"r"})
    else:
        connector.request_finished_all_groups(SimpleNamespace(request_id="r"), ())
    stats = connector.get_kv_connector_stats()
    assert stats.data["counters_by_rank"]["0"] == {"load_bytes_total": 9}
    assert (
        convert.call_args.kwargs["definitions_by_name"] is metrics._definitions_by_name
    )
    assert convert.call_args.kwargs["dynamic_bases"] is metrics._dynamic_bases
    clock.return_value = 11.49
    assert connector.get_kv_connector_stats() is None
    assert dispatcher.drain_to_consumers.call_count == 2
    clock.return_value = 11.5
    assert connector.get_kv_connector_stats() is None
    assert dispatcher.drain_to_consumers.call_count == 3
    assert convert.call_count == 1
    assert all(
        "get_kv_connector_stats" not in c.args[0] for c in updates.call_args_list
    )


def test_skipping_external_kv_does_not_count_a_query(collector):
    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
    )

    metrics, updates = collector
    request = SimpleNamespace(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(129),
        skip_reading_external_kv=True,
    )
    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler._metrics = metrics
    scheduler._request_states = {"r": RequestState(request)}
    scheduler._chunk_hasher = Mock(return_value=())
    assert scheduler.get_num_new_matched_tokens(request, 32) == (0, False)
    scheduler.update_state_after_alloc(request, 0)
    updates.assert_not_called()


def test_prepare_errors_exclude_rejected_dump_mask(collector):
    import numpy as np

    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.protocol import UCMDispatchPlan, UCMShardPlan
    from ucm.integration.vllm.v2.store_client import StoreIOError

    metrics, updates = collector
    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler._metrics = metrics
    scheduler._job_ids = iter(range(3))
    scheduler._gpu_block_pool = Mock()
    scheduler._store_scheduler = Mock()
    scheduler._store_scheduler.prepare_load.side_effect = StoreIOError("failed")
    scheduler._store_scheduler.prepare_dump.side_effect = [
        StoreIOError("failed"),
        bytes([0]),
    ]
    plan = UCMDispatchPlan(
        RestorePolicy.FA,
        np.array([0]),
        (np.array([1]),),
        (0,),
        (UCMShardPlan(0, 0, 0, (b"x" * 16,)),),
    )
    assert scheduler._prepare_load_plan("r", plan).prepared_job is None
    assert scheduler._prepare_dump_plan("r", plan) is None
    assert scheduler._prepare_dump_plan("r", plan) is None
    assert [c.args for c in updates.call_args_list] == [
        ("connector_load_submit_errors_total", 1),
        ("connector_dump_submit_errors_total", 1),
    ]


def test_prefix_allocation_counts_once_after_prefetch_and_again_on_resume(collector):
    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
    )

    metrics, updates = collector
    request = SimpleNamespace(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(129),
        skip_reading_external_kv=False,
    )
    state = RequestState(request, prefetch_job_id=1)
    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler._metrics = metrics
    scheduler.context = SimpleNamespace(hash_block_size=32, use_prefetch=True)
    scheduler.spec = SimpleNamespace(chunk_size=128)
    scheduler._request_states = {"r": state}
    scheduler._chunk_hasher = Mock(return_value=())
    scheduler.load_threshold_tokens = 0
    scheduler._lookup_hit_tokens = Mock(return_value=(64, ()))
    assert scheduler.get_num_new_matched_tokens(request, 32) == (None, False)
    state.prefetch_job_id = None
    for _ in range(2):
        assert scheduler.get_num_new_matched_tokens(request, 32) == (64, False)
    updates.assert_not_called()
    scheduler.update_state_after_alloc(request, 64)
    scheduler.update_state_after_alloc(request, 0)
    updates.assert_called_once_with(
        {
            "total_prefix_query_tokens_total": 129,
            "gpu_hbm_hit_tokens_total": 32,
            "ucm_hit_tokens_total": 64,
            "total_prefix_query_blocks_total": 4,
            "gpu_hbm_hit_blocks_total": 1,
        }
    )
    request.num_preemptions = 1
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.update_state_after_alloc(request, 64)
    assert updates.call_count == 2
    assert updates.call_args.args[0]["gpu_hbm_hit_tokens_total"] == 0


def test_lookup_fallback_counts_one_error(collector):
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.store_client import StoreIOError

    metrics, updates = collector
    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler._metrics = metrics
    scheduler.spec = SimpleNamespace(chunk_size=128)
    scheduler._recompute_tokens = 1
    scheduler.groups_by_policy = {RestorePolicy.FA: (0,)}
    scheduler.shards_by_policy = {RestorePolicy.FA: ((0, 0, 0),)}
    scheduler._lookup_keys = Mock(return_value=(b"x" * 16,))
    scheduler._store_scheduler = Mock()
    scheduler._store_scheduler.lookup_on_prefix.side_effect = StoreIOError("failed")
    assert scheduler._lookup_hit_tokens((b"x" * 16,), 129, 0) == (0, ())
    updates.assert_called_once_with("connector_lookup_errors_total", 1)


def test_callback_timer_on_error_and_config_allowlist(collector, monkeypatch):
    from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG
    from ucm.integration.vllm.v2 import ucm_connector
    from ucm.integration.vllm.v2.store_metrics import StoreMetrics
    from ucm.metrics_config import get_metric_definitions

    _, updates = collector
    name = "connector_get_num_new_matched_tokens_duration_ms"
    config = {"metrics_config": {"histogram": [{"name": name}]}}
    metrics = StoreMetrics(config, None)
    expected = [
        d for d in get_metric_definitions(DEFAULT_METRICS_CONFIG) if d.name == name
    ]
    assert metrics.definitions == expected
    connector = object.__new__(ucm_connector.UCMConnector)
    connector._store_metrics = metrics
    connector.connector_scheduler = Mock()
    connector.connector_scheduler.get_num_new_matched_tokens.side_effect = ValueError(
        "test"
    )
    clock = Mock(side_effect=[1.0, 1.125])
    monkeypatch.setattr(ucm_connector, "time", SimpleNamespace(perf_counter=clock))
    with pytest.raises(ValueError, match="test"):
        connector.get_num_new_matched_tokens(Mock(), 0)
    connector.build_connector_meta(Mock())
    metrics.record_prefix(256, 128, 64, 32)
    metrics.record("connector_lookup_errors_total")
    updates.assert_called_once_with(name, 125)
    assert clock.call_count == 2


@pytest.fixture
def worker_io(collector, monkeypatch):
    import numpy as np

    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.protocol import (
        RequestMetadata,
        UCMConnectorMetadata,
        UCMShardPlan,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import PreparedJob

    metrics, updates = collector
    monkeypatch.setattr(connector_worker, "create_device", lambda: None)
    context = SimpleNamespace(
        spec=None,
        parallel_topology=None,
        rank=ParallelRank(),
        use_layerwise=False,
        shared_kv_cache_layers=frozenset(),
    )
    worker = connector_worker.UCMConnectorWorker(
        context, None, num_hidden_layers=1, metrics=metrics
    )
    worker.layout = SimpleNamespace(
        layer_ids=(0,), layer_id_by_name={"layer": 0}, block_first_layout=False
    )
    worker._store_worker = Mock()
    # Two segments and a second target share key a. Key b needs a separate IO.
    worker.layout.store_layouts = {}
    shards = []
    for group_id, (key, sizes) in enumerate(
        [(b"a", [16, 8]), (b"a", [4]), (b"b", [64])]
    ):
        layout = Mock(shard=SimpleNamespace(head_shard=0, dcp_shard=0))
        layout.group_layout.segment_mask.return_value = None
        layout.dump_chunk_mask.return_value = None
        layout.resolve_transfer_ranges.return_value = (
            None,
            None,
            np.array([sizes], dtype=np.uint64),
        )
        worker.layout.store_layouts[group_id] = layout
        shards.append(UCMShardPlan(group_id, 0, 0, (key,)))
    plan = SimpleNamespace(
        prepared_job=PreparedJob(1, (b"a", b"b")),
        group_ids=(0, 1, 2),
        token_starts=np.array([0]),
        shard_plans=tuple(shards),
        vllm_block_ids_by_group=((1,), (2,), (3,)),
        state_checkpoint_block_ids_by_group=(),
    )
    request = RequestMetadata("r", load_plans=(plan,), dump_plans=(plan,))
    metadata = UCMConnectorMetadata(requests={"r": request})
    worker.begin_step(metadata)
    return worker, metadata, updates


@pytest.mark.parametrize(
    "layerwise,block_first,empty",
    [
        (False, True, False),
        (True, False, True),
        (False, False, False),
        (True, False, False),
    ],
)
def test_layer_callbacks_only_time_active_paths(
    worker_io, monkeypatch, layerwise, block_first, empty
):
    from ucm.integration.vllm.v2 import ucm_connector
    from ucm.integration.vllm.v2.protocol import UCMConnectorMetadata
    from ucm.integration.vllm.v2.store_client import TransferTask

    worker, metadata, updates = worker_io
    if empty:
        metadata = UCMConnectorMetadata()
    worker.use_layerwise = layerwise
    worker.layout.block_first_layout = block_first
    worker._store_worker.load.side_effect = [TransferTask(1, 2), TransferTask(1, 4)]
    worker._store_worker.dump.side_effect = [TransferTask(1, 6), TransferTask(1, 8)]
    connector = object.__new__(ucm_connector.UCMConnector)
    connector._store_metrics = worker._metrics
    connector.connector_worker = worker
    connector.bind_connector_metadata(metadata)
    connector.start_load_kv(None)
    updates.reset_mock()
    clock = Mock(return_value=0)
    monkeypatch.setattr(ucm_connector, "time", SimpleNamespace(perf_counter=clock))
    connector.wait_for_layer_load("layer")
    connector.save_kv_layer("layer", None, None)
    names = [
        c.args[0] for c in updates.call_args_list if c.args[0].startswith("connector_")
    ]
    assert ("connector_wait_for_layer_load_duration_ms" in names) == (
        layerwise and not empty
    )
    assert ("connector_save_kv_layer_duration_ms" in names) == (
        not block_first and not empty
    )
    assert clock.call_count == len(names) * 2
    assert worker._store_worker.dump.call_count == (0 if block_first or empty else 2)


@pytest.mark.parametrize("layerwise", [True, False])
def test_transfer_bytes_match_successful_loads_and_accepted_dumps(worker_io, layerwise):
    from ucm.integration.vllm.v2.store_client import TransferTask

    worker, metadata, updates = worker_io
    worker.use_layerwise = layerwise
    worker.begin_step(metadata)
    worker._store_worker.load.side_effect = [TransferTask(1, 2), TransferTask(1, 4)]
    worker.start_load_kv(metadata, None)
    if layerwise:
        updates.assert_not_called()
        worker.wait_for_layer_load("layer")
        worker.wait_for_layer_load("layer")
    worker.finish_forward(metadata)
    dumps = [TransferTask(1, 6), TransferTask(1, 8)]
    worker._store_worker.dump.side_effect = dumps
    worker.wait_for_save(metadata)
    assert [
        c.args for c in updates.call_args_list if c.args[0].endswith("_bytes_total")
    ] == [
        ("load_bytes_total", 92),
        ("save_bytes_total", 92),
    ]
    worker.poll_finished()
    dumps[0].success, dumps[1].success = True, False
    worker.poll_finished()
    worker.poll_finished()
    assert updates.call_count == (5 if layerwise else 3)
    updates.assert_called_with("connector_dump_wait_errors_total", 1)


@pytest.mark.parametrize("op", ["load", "dump"])
def test_rejected_submission_does_not_count_bytes_or_wait_failures(worker_io, op):
    from ucm.integration.vllm.v2.store_client import StoreIOError, TransferTask

    worker, metadata, updates = worker_io
    accepted = TransferTask(1, 2, success=True)
    getattr(worker._store_worker, op).side_effect = [accepted, StoreIOError("rejected")]
    if op == "load":
        worker.start_load_kv(metadata, None)
        worker.finish_forward(metadata)
        assert [c.args for c in updates.call_args_list] == [
            ("connector_load_submit_errors_total", 1),
            ("load_bytes_total", 28),
        ]
    else:
        worker.wait_for_save(metadata)
        worker.poll_finished()
        assert [c.args for c in updates.call_args_list] == [
            ("connector_dump_submit_errors_total", 1),
            ("save_bytes_total", 28),
        ]


def test_payload_size_cache_reuses_segment_width_not_key_count(worker_io):
    import numpy as np

    from ucm.integration.vllm.v2.protocol import UCMShardPlan

    worker, metadata, _ = worker_io
    plan = metadata.requests["r"].load_plans[0]
    plan.shard_plans = (UCMShardPlan(0, 0, 0, (b"a",)),)
    layout = worker.layout.store_layouts[0]
    (batch,) = worker._build_transfer_batches(plan, is_dump=False, layer_id=0)
    assert batch.payload_bytes == 24
    plan.shard_plans = (UCMShardPlan(0, 0, 0, (b"a", b"b")),)
    plan.token_starts = np.array([0, 128])
    layout.resolve_transfer_ranges.return_value = (
        None,
        None,
        np.broadcast_to([16, 8], (2, 2)),
    )
    (batch,) = worker._build_transfer_batches(plan, is_dump=True, layer_id=0)
    assert batch.payload_bytes == 48
    layout.resolve_transfer_ranges.return_value = (
        None,
        None,
        np.broadcast_to([32], (2, 1)),
    )
    (batch,) = worker._build_transfer_batches(plan, is_dump=True, layer_id=1)
    assert batch.payload_bytes == 64


def test_failed_load_wait_excludes_only_failed_transfer(worker_io):
    from ucm.integration.vllm.v2.store_client import StoreIOError, TransferTask

    worker, metadata, updates = worker_io
    worker._store_worker.load.side_effect = [TransferTask(1, 2), TransferTask(1, 4)]
    worker._store_worker.wait.side_effect = [StoreIOError("failed"), None]
    worker.start_load_kv(metadata, None)
    worker.finish_forward(metadata)
    assert [c.args for c in updates.call_args_list] == [
        ("connector_load_wait_errors_total", 1),
        ("load_bytes_total", 64),
    ]


def test_only_clear_metadata_is_timed(collector, monkeypatch):
    from ucm.integration.vllm.v2 import ucm_connector

    metrics, updates = collector
    connector = object.__new__(ucm_connector.UCMConnector)
    connector._store_metrics = metrics
    metadata = object()
    connector._connector_metadata = metadata
    clock = Mock(side_effect=[2, 2.25])
    monkeypatch.setattr(ucm_connector, "time", SimpleNamespace(perf_counter=clock))
    connector.handle_preemptions(metadata)
    assert connector._connector_metadata is metadata
    connector.clear_connector_metadata()
    assert connector._connector_metadata is None
    assert [call.args for call in updates.call_args_list] == [
        ("connector_clear_connector_metadata_duration_ms", 250),
    ]


@pytest.mark.parametrize("fail_wait", [False, True])
def test_layerwise_timing_includes_drained_layers_once(
    worker_io, monkeypatch, fail_wait
):
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.store_client import StoreIOError, TransferTask

    worker, metadata, updates = worker_io
    worker.use_layerwise = True
    worker.layout.layer_ids = (0, 1)
    worker.begin_step(metadata)
    # Each layer has two IOs. First submission at 0, waits at 3–4
    # and 5–7. The second layer has no hook and is drained at finish_forward.
    clock = Mock(side_effect=[0, 3, 4, 5, 7])
    monkeypatch.setattr(connector_worker, "time", SimpleNamespace(perf_counter=clock))
    worker._store_worker.load.side_effect = [TransferTask(1, i) for i in (2, 4, 6, 8)]
    if fail_wait:
        worker._store_worker.wait.side_effect = [
            StoreIOError("failed"),
            None,
            None,
            None,
        ]
    worker.start_load_kv(metadata, None)
    worker.wait_for_layer_load("layer")
    worker.wait_for_layer_load("layer")
    assert not any(c.args[0].startswith("layerwise_") for c in updates.call_args_list)
    worker.finish_forward(metadata)
    worker.finish_forward(metadata)
    assert [
        c.args for c in updates.call_args_list if c.args[0].startswith("layerwise_")
    ] == [
        ("layerwise_batch_load_span_ms", 7000),
        ("layerwise_batch_load_wait_duration_sum_ms", 3000),
    ]
    assert clock.call_count == 5
    assert [
        c.args for c in updates.call_args_list if c.args[0] == "load_bytes_total"
    ] == [("load_bytes_total", 156 if fail_wait else 184)]


def test_layerwise_no_samples_for_rejected_or_empty_batch(worker_io):
    from ucm.integration.vllm.v2.store_client import StoreIOError

    worker, metadata, updates = worker_io
    worker.use_layerwise = True
    worker._store_worker.load.side_effect = StoreIOError("rejected")
    worker.begin_step(metadata)
    worker.start_load_kv(metadata, None)
    worker.finish_forward(metadata)
    worker.layout.store_layouts.clear()
    worker.begin_step(metadata)
    worker.start_load_kv(metadata, None)
    worker.finish_forward(metadata)
    updates.assert_called_once_with("connector_load_submit_errors_total", 1)


@pytest.mark.parametrize(
    "name",
    ["layerwise_batch_load_span_ms", "layerwise_batch_load_wait_duration_sum_ms"],
)
def test_layerwise_timer_respects_allowlist(worker_io, monkeypatch, name):
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.store_client import TransferTask

    worker, metadata, updates = worker_io
    worker.use_layerwise = True
    clock = Mock(side_effect=[1, 1.125])
    monkeypatch.setattr(connector_worker, "time", SimpleNamespace(perf_counter=clock))
    for enabled in [set(), {name}]:
        worker._metrics.enabled = enabled
        worker.begin_step(metadata)
        worker._store_worker.load.side_effect = [TransferTask(1, 2), TransferTask(1, 4)]
        worker.start_load_kv(metadata, None)
        worker.finish_forward(metadata)
        if not enabled:
            clock.assert_not_called()
    updates.assert_called_once_with(name, 125)
