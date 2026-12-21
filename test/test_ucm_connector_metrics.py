import ast
import copy
import importlib
import json
import math
import re
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import get_type_hints
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


class FakeValue:
    def __init__(self):
        self.value = 0

    def inc(self, value):
        self.value += value


class FakeMetric:
    created = {}

    def __init__(self, name, documentation, labelnames=None, buckets=None, **kwargs):
        self.name = name
        self.documentation = documentation
        self.labelnames = list(labelnames or [])
        self.buckets = list(buckets or [])
        self.children = {}
        self.observations = []
        self.increments = []
        self.set_values = []
        self.labelvalues = ()
        self.kwargs = kwargs
        self._init_storage()
        self.__class__.created[name] = self

    def _init_storage(self):
        pass

    def labels(self, *labelvalues, **labelkwargs):
        if labelkwargs:
            labelvalues = tuple(labelkwargs[name] for name in self.labelnames)
        child = self.__class__.__new__(self.__class__)
        child.name = self.name
        child.documentation = self.documentation
        child.labelnames = self.labelnames
        child.buckets = self.buckets
        child.children = {}
        child.observations = []
        child.increments = []
        child.set_values = []
        child.labelvalues = tuple(labelvalues)
        child.kwargs = self.kwargs
        child._init_storage()
        self.children[child.labelvalues] = child
        return child

    def observe(self, value):
        self.observations.append(value)

    def inc(self, value):
        self.increments.append(value)

    def set(self, value):
        self.set_values.append(value)


class FakeGauge(FakeMetric):
    created = {}


class FakeCounter(FakeMetric):
    created = {}


class FakeHistogram(FakeMetric):
    created = {}

    def _init_storage(self):
        self._upper_bounds = list(self.buckets)
        if not self._upper_bounds or not math.isinf(self._upper_bounds[-1]):
            self._upper_bounds.append(math.inf)
        self._buckets = [FakeValue() for _ in self._upper_bounds]
        self._sum = FakeValue()


class FakeThread:
    def __init__(self, target):
        self.target = target
        self.started = False
        self.joined = False

    def start(self):
        self.started = True

    def join(self):
        self.joined = True


def _install_package(name, path):
    parent_name, _, child_name = name.rpartition(".")
    if parent_name and parent_name not in sys.modules:
        _install_package(parent_name, path.parent)
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    if parent_name:
        setattr(sys.modules[parent_name], child_name, module)
    return module


def _install_module(name, **attrs):
    parent_name, _, child_name = name.rpartition(".")
    if parent_name and parent_name not in sys.modules:
        try:
            importlib.import_module(parent_name)
        except ModuleNotFoundError:
            _install_module(parent_name)
    module = ModuleType(name)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    sys.modules[name] = module
    if parent_name:
        setattr(sys.modules[parent_name], child_name, module)
    return module


class KVConnectorRole(Enum):
    WORKER = "worker"
    SCHEDULER = "scheduler"


class KVConnectorBase_V1:
    def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
        self._vllm_config = vllm_config
        self._role = role
        self._kv_cache_config = kv_cache_config

    def bind_connector_metadata(self, metadata):
        self._connector_metadata = metadata

    def clear_connector_metadata(self):
        self._connector_metadata = None

    def _get_connector_metadata(self):
        return self._connector_metadata

    def get_kv_connector_stats(self):
        return None


class SupportsHMA:
    pass


class KVConnectorMetadata:
    pass


@dataclass
class KVConnectorTransferResults:
    finished_sending: set[str] = field(default_factory=set)
    finished_recving: set[str] = field(default_factory=set)
    failed_recving: set[str] = field(default_factory=set)


@dataclass
class KVConnectorStats:
    data: dict = field(default_factory=dict)

    def is_empty(self):
        return not self.data


class KVConnectorPromMetrics:
    def __init__(self, vllm_config, metric_types, labelnames, per_engine_labelvalues):
        self._kv_transfer_config = vllm_config.kv_transfer_config
        self._gauge_cls = metric_types[FakeGauge]
        self._counter_cls = metric_types[FakeCounter]
        self._histogram_cls = metric_types[FakeHistogram]
        self._labelnames = labelnames
        self.per_engine_labelvalues = per_engine_labelvalues


class FakeUcmMetrics:
    def __init__(self):
        self.created = []
        self.updated = []
        self.setup_calls = 0
        self.drained = []
        self.snapshot = ({}, {}, {})
        self.on_drain = None

    def set_up(self, *args, **kwargs):
        self.setup_calls += 1

    def create_stats(self, name, metric_type, buckets=None):
        self.created.append((name, metric_type, tuple(buckets or ())))

    def update_stats(self, stats):
        self.updated.append(stats)

    def get_all_stats_and_clear(self):
        self.drained.append("all")
        if self.on_drain is not None:
            self.on_drain()
        snapshot = self.snapshot
        self.snapshot = ({}, {}, {})
        return snapshot


class _Logger:
    def info(self, *args, **kwargs):
        pass

    def info_once(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def warning_once(self, *args, **kwargs):
        pass


class CaptureLogger:
    def __init__(self):
        self.infos = []

    def info(self, message, *args, **kwargs):
        if args:
            message = message % args
        self.infos.append(str(message))

    def debug(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def warning_once(self, *args, **kwargs):
        pass


class FakeConfig:
    def __init__(self, kv_transfer_config):
        self._config = getattr(kv_transfer_config, "launch_config", {})

    def get_config(self):
        return self._config


fake_ucmmetrics = FakeUcmMetrics()

GRAFANA_VLLM_UCM_TAG = "ucm-vllm-connector-metrics"
GRAFANA_UCM_DASHBOARDS = [
    "grafana_connector.json",
    "grafana_store.json",
]
CONNECTOR_INTERFACE_METHODS = {
    "get_block_size",
    "get_kv_connector_stats",
    "get_num_new_matched_tokens",
    "update_state_after_alloc",
    "register_kv_caches",
    "build_connector_meta",
    "bind_connector_metadata",
    "handle_preemptions",
    "has_connector_metadata",
    "start_load_kv",
    "wait_for_layer_load",
    "save_kv_layer",
    "wait_for_save",
    "request_finished_all_groups",
    "request_finished",
    "get_finished",
    "build_connector_worker_meta",
    "update_connector_output",
    "clear_connector_metadata",
    "get_block_ids_with_load_errors",
}


def _install_stubs():
    _install_module(
        "numpy",
        ndarray=object,
        bool_=bool,
        uint64="uint64",
        int64="int64",
        zeros=lambda shape, *args, **kwargs: [
            [0 for _ in range(shape[1])] for _ in range(shape[0])
        ],
        vstack=lambda rows: list(rows),
        concatenate=lambda arrays, axis=0: [
            item for array in arrays for item in list(array)
        ],
        asarray=lambda values, dtype=None: values,
        arange=lambda *args, **kwargs: list(range(*args)),
        isscalar=lambda value: isinstance(value, (int, float, bool, str, bytes)),
    )
    _install_package("ucm", REPO_ROOT / "ucm")
    _install_package("ucm.integration", REPO_ROOT / "ucm" / "integration")
    _install_package("ucm.integration.vllm", REPO_ROOT / "ucm" / "integration" / "vllm")
    # Python 3.12 evaluates torch.dtype annotations while importing HMA/HLA.
    _install_module("torch", Tensor=type("Tensor", (), {}), dtype=type("dtype", (), {}))
    _install_module(
        "prometheus_client",
        Counter=FakeCounter,
        Gauge=FakeGauge,
        Histogram=FakeHistogram,
    )
    _install_module("wrapt", ObjectProxy=object)
    # Keep CPU protocol tests isolated even when a real vLLM is installed.
    _install_module("vllm", __path__=[])
    _install_module("vllm.config", VllmConfig=type("VllmConfig", (), {}))
    _install_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorBase_V1=KVConnectorBase_V1,
        KVConnectorMetadata=KVConnectorMetadata,
        KVConnectorRole=KVConnectorRole,
        KVConnectorTransferResults=KVConnectorTransferResults,
        SupportsHMA=SupportsHMA,
    )
    _install_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
        KVConnectorPromMetrics=KVConnectorPromMetrics,
        KVConnectorStats=KVConnectorStats,
        PromMetric=object,
        PromMetricT=object,
    )
    _install_module(
        "vllm.distributed.parallel_state",
        get_pp_group=lambda: SimpleNamespace(world_size=1, rank_in_group=0),
        get_world_group=lambda: SimpleNamespace(local_rank=0, rank=0),
    )
    _install_module(
        "vllm.model_executor.models.utils",
        extract_layer_index=lambda layer_name: 0,
    )
    _install_module(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_cuda_alike=lambda: True,
            device_type="cuda",
        ),
    )
    _install_module(
        "vllm.v1.core.sched.output",
        SchedulerOutput=type("SchedulerOutput", (), {}),
    )
    _install_module(
        "vllm.v1.kv_cache_interface",
        FullAttentionSpec=type("FullAttentionSpec", (), {}),
        KVCacheConfig=type("KVCacheConfig", (), {}),
        KVCacheSpec=type("KVCacheSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        MLAAttentionSpec=type("MLAAttentionSpec", (), {}),
        SlidingWindowSpec=type("SlidingWindowSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    _install_module(
        "vllm.v1.outputs",
        KVConnectorOutput=type("KVConnectorOutput", (), {}),
    )
    _install_module(
        "vllm.v1.request",
        RequestStatus=SimpleNamespace(PREEMPTED="preempted"),
    )
    _install_module(
        "ucm.integration.vllm.device",
        create_device=lambda *args, **kwargs: None,
        get_cache_device_family=lambda: "cuda",
        get_current_device_id=lambda: 0,
        get_ucm_worker_torch_device=lambda local_rank: f"cuda:{local_rank}",
    )
    _install_module("ucm.logger", init_logger=lambda name: _Logger())
    _install_module(
        "ucm.shared.metrics",
        __path__=[str(REPO_ROOT / "ucm/shared/metrics")],
        ucmmetrics=fake_ucmmetrics,
    )
    _install_module(
        "ucm.store.factory_v1",
        UcmConnectorFactoryV1=type("UcmConnectorFactoryV1", (), {}),
    )
    _install_module(
        "ucm.store.ucmstore_v1",
        Task=type("Task", (), {}),
        UcmKVStoreBaseV1=type("UcmKVStoreBaseV1", (), {}),
    )
    _install_module("ucm.utils", Config=FakeConfig)
    _install_module("ucm.sparse.state", has_ucm_sparse=lambda *args, **kwargs: False)


_install_stubs()

import ucm.integration.vllm.ucm_connector as ucm_connector_module
from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG
from ucm.integration.vllm.metrics import UCMConnectorStats, UCMPromMetrics
from ucm.integration.vllm.ucm_connector import (
    PendingDumpTask,
    PendingLoadTask,
    RequestDispatchMeta,
    RequestMeta,
    UCMConnector,
    UCMDirectConnector,
    UCMLayerWiseConnector,
)
from ucm.metrics_config import (
    consumer_enabled,
    get_metric_definitions,
    get_vllm_connector_metric_definitions,
    load_launch_metrics_config,
    metrics_enabled,
    multiproc_metric_name,
    setup_ucm_metrics,
    vllm_connector_prefix,
)
from ucm.metrics_dispatcher import get_metrics_dispatcher
from ucm.store.yuanrongstore import resource_reporter as yuanrong_reporter_module
from ucm.store.yuanrongstore.resource_reporter import (
    YuanRongResourceReporter,
    counter_deltas,
    parse_yuanrong_resource_snapshot,
    start_yuanrong_resource_reporter,
)


def _metric_types():
    return {
        FakeGauge: FakeGauge,
        FakeCounter: FakeCounter,
        FakeHistogram: FakeHistogram,
    }


def _strip_yaml_comment(line):
    in_quote = False
    previous = ""
    for index, char in enumerate(line):
        if char == '"' and previous != "\\":
            in_quote = not in_quote
        if char == "#" and not in_quote:
            return line[:index].rstrip()
        previous = char
    return line.rstrip()


def _parse_yaml_scalar(value):
    value = value.strip()
    if not value:
        return ""
    if value in {"true", "false"}:
        return value == "true"
    if value[0] in {'"', "'", "["}:
        return ast.literal_eval(value)
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _load_example_metrics_config_without_yaml():
    path = REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml"
    lines = path.read_text(encoding="utf-8").splitlines()
    config = {}
    section = None
    current_item = None
    index = 0

    while index < len(lines):
        raw = _strip_yaml_comment(lines[index])
        stripped = raw.strip()
        if not stripped:
            index += 1
            continue

        indent = len(raw) - len(raw.lstrip())
        if indent == 0:
            key, _, value = stripped.partition(":")
            if value.strip():
                config[key] = _parse_yaml_scalar(value)
                section = None
            else:
                config[key] = [] if key in {"counter", "gauge", "histogram"} else {}
                section = key
            current_item = None
            index += 1
            continue

        if section == "consumers" and indent == 2:
            key, _, value = stripped.partition(":")
            config[section][key] = _parse_yaml_scalar(value)
            index += 1
            continue

        if section in {"counter", "gauge", "histogram"}:
            if stripped.startswith("- name:"):
                current_item = {"name": _parse_yaml_scalar(stripped.split(":", 1)[1])}
                config[section].append(current_item)
                index += 1
                continue
            if current_item is not None:
                key, _, value = stripped.partition(":")
                if key == "buckets":
                    bucket_text = value.strip()
                    while "]" not in bucket_text:
                        index += 1
                        bucket_text += " " + _strip_yaml_comment(lines[index]).strip()
                    current_item[key] = _parse_yaml_scalar(bucket_text)
                else:
                    current_item[key] = _parse_yaml_scalar(value)
        index += 1

    return config


def _metrics_config(consumers=None):
    return {
        "multiproc_prefix": "ucm_multiproc:",
        "vllm_connector_prefix": "ucm:",
        "consumers": consumers or {"multiproc": True, "vllm_connector": True},
        "counter": [
            {
                "name": "load_bytes_total",
                "documentation": "Total load bytes.",
            }
        ],
        "gauge": [
            {
                "name": "test_health",
                "documentation": "Latest cache lookup hit rate.",
            }
        ],
        "histogram": [
            {
                "name": "load_duration",
                "documentation": "Load duration in ms.",
                "buckets": [50, 100],
            },
            {
                "name": "cache_load_duration_ms",
                "documentation": "Cache load duration in ms.",
                "buckets": [1, 5],
            },
        ],
    }


def _vllm_config(config=None, launch_config=None):
    launch_config = dict(launch_config or {})
    if config is not None:
        launch_config["metrics_config"] = config
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="UCM",
            engine_id="engine-0",
            launch_config=launch_config,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
    )


def _reset_fakes():
    fake_ucmmetrics.created.clear()
    fake_ucmmetrics.updated.clear()
    fake_ucmmetrics.setup_calls = 0
    fake_ucmmetrics.drained.clear()
    fake_ucmmetrics.snapshot = ({}, {}, {})
    fake_ucmmetrics.on_drain = None
    FakeGauge.created = {}
    FakeCounter.created = {}
    FakeHistogram.created = {}
    import ucm.metrics_dispatcher as dispatcher_module

    dispatcher_module._DISPATCHER = None


def test_config_definitions_register_enable_list_and_metric_names():
    _reset_fakes()
    config = _metrics_config()

    definitions = get_metric_definitions(config)
    by_name = {definition.name: definition for definition in definitions}
    setup_ucm_metrics(config)

    assert consumer_enabled(config, "multiproc")
    assert consumer_enabled(config, "vllm_connector")
    assert not consumer_enabled({"consumers": {"vllm_connector": True}}, "multiproc")
    assert consumer_enabled({"consumers": {"vllm_connector": True}}, "vllm_connector")
    assert (
        multiproc_metric_name(config, "load_bytes_total")
        == "ucm_multiproc:load_bytes_total"
    )
    assert vllm_connector_prefix({}) == "ucm:"
    assert list(by_name) == [
        "load_bytes_total",
        "test_health",
        "load_duration",
        "cache_load_duration_ms",
    ]
    assert by_name["load_duration"].vllm_connector_name == "ucm:load_duration"
    assert by_name["load_duration"].vllm_connector_buckets == (50, 100)
    assert by_name["load_duration"].vllm_connector_value_scale == 1.0
    assert (
        by_name["cache_load_duration_ms"].vllm_connector_name
        == "ucm:cache_load_duration_ms"
    )
    assert by_name["test_health"].multiprocess_mode == ""
    assert fake_ucmmetrics.created == [
        ("load_bytes_total", "counter", ()),
        ("test_health", "gauge", ()),
        ("load_duration", "histogram", (50, 100)),
        ("cache_load_duration_ms", "histogram", (1, 5)),
    ]


def test_yuanrong_resource_snapshot_parse_and_counter_reset():
    line = json.dumps(
        {
            "time": "2023-06-02T14:58:32+00:00",
            "event": "resource_snapshot",
            "version": "v0",
            "metrics": {
                "oc_hit_num": {
                    "mem_hit_num": 13,
                    "remote_hit_num": 5,
                    "disk_hit_num": 7,
                    "l2_hit_num": 0,
                },
                "shared_memory": {
                    "physical_memory_usage": 25,
                    "total_limit": 100,
                },
                "spill_hard_disk": {
                    "physical_space_usage": 30,
                    "total_limit": 200,
                },
            },
        }
    )

    snapshot = parse_yuanrong_resource_snapshot(line)

    assert snapshot.counters == {
        "yuanrong_local_dram_load_hits_total": 13.0,
        "yuanrong_remote_load_hits_total": 5.0,
        "yuanrong_local_ssd_load_hits_total": 7.0,
        "yuanrong_l2_load_hits_total": 0.0,
    }
    assert snapshot.gauges["yuanrong_dram_usage_ratio"] == 0.25
    assert snapshot.gauges["yuanrong_ssd_usage_ratio"] == 0.15
    assert snapshot.timestamp == 1685717912.0
    assert counter_deltas(
        snapshot.counters,
        {
            "yuanrong_local_dram_load_hits_total": 10,
            "yuanrong_remote_load_hits_total": 8,
            "yuanrong_local_ssd_load_hits_total": 1,
            "yuanrong_l2_load_hits_total": 0,
        },
    ) == {
        "yuanrong_local_dram_load_hits_total": 3.0,
        "yuanrong_remote_load_hits_total": 5.0,
        "yuanrong_local_ssd_load_hits_total": 6.0,
        "yuanrong_l2_load_hits_total": 0.0,
    }


def test_yuanrong_resource_reporter_ignores_partial_tail(tmp_path):
    complete = '{"event":"resource_snapshot","version":"v0"}'
    log_path = tmp_path / "kv_resource.log"
    log_path.write_bytes((complete + '\n{"event":').encode())
    reporter = YuanRongResourceReporter(
        str(log_path), "127.0.0.1:18481", shared_memory_dir=str(tmp_path)
    )

    assert reporter._read_latest_complete_line() == complete


def test_yuanrong_resource_reporter_loser_exits_after_one_lock_attempt(
    tmp_path, monkeypatch
):
    reporter = YuanRongResourceReporter(
        str(tmp_path / "kv_resource.log"),
        "127.0.0.1:18481",
        interval_sec=60,
        shared_memory_dir=str(tmp_path),
    )
    attempts = []
    collections = []

    def lose_election():
        attempts.append(True)
        return False

    monkeypatch.setattr(reporter, "_try_become_leader", lose_election)
    monkeypatch.setattr(reporter, "_collect_once", lambda: collections.append(True))

    reporter.start()
    reporter._thread.join(timeout=1)

    assert not reporter._thread.is_alive()
    assert attempts == [True]
    assert collections == []


def test_yuanrong_resource_reporter_baselines_then_emits_deltas(tmp_path):
    _reset_fakes()
    log_path = tmp_path / "kv_resource.log"

    def write_snapshot(mem_hits, disk_hits):
        log_path.write_text(
            json.dumps(
                {
                    "time": "2023-06-02T14:58:32+00:00",
                    "event": "resource_snapshot",
                    "version": "v0",
                    "metrics": {
                        "oc_hit_num": {
                            "mem_hit_num": mem_hits,
                            "remote_hit_num": 3,
                            "disk_hit_num": disk_hits,
                            "l2_hit_num": 0,
                        },
                        "shared_memory": {
                            "physical_memory_usage": 25,
                            "total_limit": 100,
                        },
                        "spill_hard_disk": {
                            "physical_space_usage": 30,
                            "total_limit": 200,
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

    reporter = YuanRongResourceReporter(
        str(log_path), "127.0.0.1:18481", shared_memory_dir=str(tmp_path)
    )
    write_snapshot(10, 4)
    reporter._collect_once()
    first = fake_ucmmetrics.updated[-1]
    assert first["yuanrong_local_dram_load_hits_total"] == 0
    assert first["yuanrong_local_ssd_load_hits_total"] == 0
    assert first["yuanrong_dram_used_bytes"] == 25

    write_snapshot(15, 6)
    reporter._collect_once()
    second = fake_ucmmetrics.updated[-1]
    assert second["yuanrong_local_dram_load_hits_total"] == 5
    assert second["yuanrong_local_ssd_load_hits_total"] == 2


def test_yuanrong_store_starts_resource_reporter_only_for_host_store(monkeypatch):
    created = []

    class Reporter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(yuanrong_reporter_module, "YuanRongResourceReporter", Reporter)
    yuanrong_reporter_module._REPORTERS.clear()

    assert start_yuanrong_resource_reporter({}) is None
    assert (
        start_yuanrong_resource_reporter(
            {"yuanrong_resource_log_path": "/tmp/kv_resource.log", "device_id": 0}
        )
        is None
    )

    reporter = start_yuanrong_resource_reporter(
        {
            "yuanrong_resource_log_path": "/tmp/kv_resource.log",
            "yuanrong_host": "127.0.0.1",
            "yuanrong_port": 18483,
        }
    )

    assert reporter is created[0]
    assert reporter.started
    assert reporter.kwargs == {
        "log_path": "/tmp/kv_resource.log",
        "endpoint": "127.0.0.1:18483",
        "interval_sec": 15.0,
    }
    yuanrong_reporter_module._REPORTERS.clear()


def test_default_metrics_config_matches_example_yaml():
    example = _load_example_metrics_config_without_yaml()
    assert DEFAULT_METRICS_CONFIG.keys() == example.keys()
    for key, value in DEFAULT_METRICS_CONFIG.items():
        if key in ("counter", "gauge", "histogram"):
            assert sorted(value, key=lambda metric: metric["name"]) == sorted(
                example[key], key=lambda metric: metric["name"]
            )
        else:
            assert value == example[key]


def test_posix_lookup_metrics_record_queries_and_returned_hits():
    source = (
        REPO_ROOT / "ucm" / "store" / "posix" / "cc" / "posix_store.cc"
    ).read_text(encoding="utf-8")

    assert 'NAME_TO_METRIC_ID("posix_lookup_query_blocks_total")' in source
    assert 'NAME_TO_METRIC_ID("posix_lookup_hit_blocks_total")' in source
    assert source.count("RecordLookupQueries(") == 4
    assert source.count("RecordLookupHits(") == 4


def test_launch_metrics_config_defaults_to_builtin_metrics_when_path_is_missing():
    _reset_fakes()

    config = load_launch_metrics_config({})
    definitions = get_metric_definitions(config)
    setup_ucm_metrics(config)

    assert config == DEFAULT_METRICS_CONFIG
    assert definitions
    assert consumer_enabled(config, "vllm_connector")
    assert not consumer_enabled(config, "multiproc")
    assert fake_ucmmetrics.setup_calls == 1
    assert {name for name, _, _ in fake_ucmmetrics.created} == {
        definition.name for definition in definitions
    }


def test_launch_metrics_config_uses_explicit_file_as_enable_list(monkeypatch):
    import ucm.metrics_config as metrics_config

    custom_config = {
        "vllm_connector_prefix": "ucm:",
        "consumers": {"vllm_connector": True},
        "counter": [
            {
                "name": "only_this_counter_total",
                "documentation": "Only configured metric.",
            }
        ],
    }
    monkeypatch.setattr(metrics_config, "load_metrics_config", lambda _: custom_config)

    config = load_launch_metrics_config({"metrics_config_path": "metrics.yaml"})
    definitions = get_metric_definitions(config)

    assert [definition.name for definition in definitions] == [
        "only_this_counter_total"
    ]


def test_launch_metrics_config_respects_enable_metrics_switch():
    assert metrics_enabled({}) is True
    assert metrics_enabled({"enable_metrics": False}) is False
    assert load_launch_metrics_config({"enable_metrics": False}) == {}
    assert (
        load_launch_metrics_config(
            {"enable_metrics": False, "metrics_config": _metrics_config()}
        )
        == {}
    )


def test_setup_ucm_metrics_logs_registered_metrics(monkeypatch):
    _reset_fakes()
    import ucm.metrics_config as metrics_config

    capture_logger = CaptureLogger()
    monkeypatch.setattr(metrics_config, "logger", capture_logger)

    setup_ucm_metrics(_metrics_config())

    assert capture_logger.infos == [
        "UCM metrics enabled for multiproc, vllm_connector: "
        "total=5, counters=1, gauges=1, histograms=3"
    ]


def test_scheduler_side_metrics_are_configured_for_vllm_connector():
    config = load_launch_metrics_config({})
    definitions = {
        definition.name for definition in get_vllm_connector_metric_definitions(config)
    }

    assert {
        "total_prefix_query_tokens_total",
        "gpu_hbm_hit_tokens_total",
        "ucm_hit_tokens_total",
        "total_prefix_query_blocks_total",
        "gpu_hbm_hit_blocks_total",
        "connector_lookup_errors_total",
        "connector_get_num_new_matched_tokens_duration_ms",
    } <= definitions


def test_store_health_and_mooncake_lookup_metrics_are_configured():
    config = load_launch_metrics_config({})
    definitions = {
        definition.name: definition.metric_type
        for definition in get_metric_definitions(config)
    }

    assert definitions["mooncake_lookup_hit_blocks_total"] == "counter"
    assert definitions["posix_healthy_count_total"] == "counter"
    assert definitions["posix_unhealthy_count_total"] == "counter"
    assert definitions["mooncake_healthy_count_total"] == "counter"
    assert definitions["mooncake_unhealthy_count_total"] == "counter"
    assert definitions["posix_store_health"] == "gauge"
    assert definitions["mooncake_store_health"] == "gauge"
    assert definitions["posix_gc_running"] == "gauge"


def test_dispatcher_fans_out_single_core_drain_to_independent_consumers():
    _reset_fakes()
    config = _metrics_config()
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 4096.0, "not_configured": 99.0},
        {"test_health": 0.5},
        {
            "load_duration": ([0, 1, 0], 75.0),
        },
    )
    dispatcher = get_metrics_dispatcher(config)

    dispatcher.drain_to_consumers()
    multiproc_stats = dispatcher.get_stats_and_clear("multiproc")
    vllm_stats = dispatcher.get_stats_and_clear("vllm_connector")

    assert fake_ucmmetrics.drained == ["all"]
    assert multiproc_stats[0] == {"load_bytes_total": 4096.0}
    assert multiproc_stats[1] == {"test_health": 0.5}
    assert multiproc_stats[2]["load_duration"] == ([0, 1, 0], 75.0)
    assert vllm_stats[0] == {"load_bytes_total": 4096.0}
    assert vllm_stats[1] == {"test_health": 0.5}
    assert vllm_stats[2] == {"load_duration": ([0, 1, 0], 75.0)}
    assert dispatcher.get_stats_and_clear("multiproc") == ({}, {}, {})


def test_dispatcher_accumulates_deltas_and_keeps_gauge_latest():
    _reset_fakes()
    dispatcher = get_metrics_dispatcher(_metrics_config())

    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 100.0},
        {"test_health": 0.25},
        {"load_duration": ([1, 0, 0], 50.0)},
    )
    dispatcher.drain_to_consumers()
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 50.0},
        {"test_health": 0.75},
        {"load_duration": ([0, 2, 0], 125.0)},
    )
    dispatcher.drain_to_consumers()

    counters, gauges, histograms = dispatcher.get_stats_and_clear("vllm_connector")

    assert counters == {"load_bytes_total": 150.0}
    assert gauges == {"test_health": 0.75}
    assert histograms == {"load_duration": ([1, 2, 0], 175.0)}


def test_dispatcher_lock_covers_core_drain_and_fanout():
    _reset_fakes()
    dispatcher = get_metrics_dispatcher(_metrics_config())
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 100.0},
        {},
        {"load_duration": ([1, 0, 0], 50.0)},
    )
    reader_snapshot = None
    reader_started = threading.Event()
    reader_thread = None

    def read_consumer():
        nonlocal reader_snapshot
        reader_started.set()
        reader_snapshot = dispatcher.get_stats_and_clear("vllm_connector")

    def read_while_core_drain_is_active():
        nonlocal reader_thread
        reader_thread = threading.Thread(target=read_consumer)
        reader_thread.start()
        reader_started.wait(timeout=1)

    fake_ucmmetrics.on_drain = read_while_core_drain_is_active

    dispatcher.drain_to_consumers()
    reader_thread.join(timeout=1)

    assert reader_snapshot == (
        {"load_bytes_total": 100.0},
        {},
        {"load_duration": ([1, 0, 0], 50.0)},
    )
    assert dispatcher.get_stats_and_clear("vllm_connector") == ({}, {}, {})


def test_dispatcher_disabled_consumer_does_not_store_snapshot():
    _reset_fakes()
    config = _metrics_config({"multiproc": False, "vllm_connector": True})
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 10.0},
        {},
        {"load_duration": ([1, 0, 0], 50.0)},
    )
    dispatcher = get_metrics_dispatcher(config)

    dispatcher.drain_to_consumers()

    assert dispatcher.get_stats_and_clear("multiproc") == ({}, {}, {})
    assert dispatcher.get_stats_and_clear("vllm_connector")[0] == {
        "load_bytes_total": 10.0
    }


def test_dispatcher_rejects_invalid_consumer_name():
    _reset_fakes()
    dispatcher = get_metrics_dispatcher(_metrics_config())

    with pytest.raises(ValueError):
        dispatcher.get_stats_and_clear("legacy")


def test_stats_from_ucm_snapshot_preserves_metric_types_and_worker_rank():
    definitions = get_vllm_connector_metric_definitions(_metrics_config())
    stats = UCMConnectorStats.from_ucm_snapshot(
        counter_stats={"load_bytes_total": 2048.0, "not_configured": 99.0},
        gauge_stats={"test_health": 0.75},
        histogram_stats={
            "load_duration": ([1, 2, 0], 150.0),
        },
        worker_rank=7,
        metric_definitions=definitions,
    )

    assert stats.worker_rank == "7"
    assert stats.data["counters_by_rank"]["7"]["load_bytes_total"] == 2048.0
    assert stats.data["gauges_by_rank"]["7"]["test_health"] == 0.75
    assert stats.data["histograms_by_rank"]["7"]["load_duration"] == {
        "bucket_counts": [1, 2, 0],
        "sum": 150.0,
    }
    assert "not_configured" not in stats.data["counters_by_rank"]["7"]


def test_stats_record_aggregate_clone_and_reset_preserve_worker_rank():
    rank0 = UCMConnectorStats(worker_rank=0)
    rank1 = UCMConnectorStats(worker_rank=1)

    rank0.record({"load_duration": 50.0}, {"load_duration": "histogram"})
    rank1.aggregate(
        UCMConnectorStats(
            data={
                "counters_by_rank": {"1": {"load_bytes_total": 10.0}},
                "gauges_by_rank": {"1": {"test_health": 0.5}},
                "histograms_by_rank": {
                    "1": {"load_duration": {"bucket_counts": [0, 1], "sum": 75.0}}
                },
            }
        )
    )

    rank0.aggregate(rank1)
    snapshot = rank0.clone_and_reset()

    assert rank0.is_empty()
    assert snapshot.data["histograms_by_rank"]["0"]["load_duration"] == [50.0]
    assert snapshot.data["counters_by_rank"]["1"]["load_bytes_total"] == 10.0
    assert snapshot.data["gauges_by_rank"]["1"]["test_health"] == 0.5
    assert snapshot.data["histograms_by_rank"]["1"]["load_duration"] == {
        "bucket_counts": [0, 1],
        "sum": 75.0,
    }
    assert snapshot.worker_rank == "0"


def test_stats_reduce_skips_ucm_cli_summary():
    stats = UCMConnectorStats(
        data={
            "counters_by_rank": {"0": {"load_bytes_total": 10.0}},
            "gauges_by_rank": {"0": {"test_health": 0.5}},
            "histograms_by_rank": {
                "0": {
                    "load_duration": {"bucket_counts": [1, 0], "sum": 50.0},
                    "cache_load_duration_ms": {
                        "bucket_counts": [0, 1],
                        "sum": 75.0,
                    },
                }
            },
        }
    )

    assert stats.reduce() == {}


@pytest.mark.parametrize("name", ["plain", "kv:sample", "ucm:sample", "custom:sample"])
@pytest.mark.parametrize("field", ["name", "prometheus_name", "vllm_connector_name"])
def test_explicit_metric_namespace_is_preserved(name, field):
    item = {"name": "internal", field: name}
    config = {"counter": [item]}
    expected = name if ":" in name else "ucm:" + name
    definition = get_metric_definitions(config)[0]
    assert definition.vllm_connector_name == expected
    export_name = str(item.get("prometheus_name") or item["name"])
    assert multiproc_metric_name(config, export_name) == (
        "ucm:internal" if field == "vllm_connector_name" else expected
    )


def test_default_kv_export_names_keep_internal_snapshot_keys():
    _reset_fakes()
    from ucm.default_metrics_config import get_default_metrics_config

    config = get_default_metrics_config()
    definitions = setup_ucm_metrics(config)
    kv_definitions = [
        d for d in definitions if d.name.startswith(("kv_client_", "kv_transport_"))
    ]
    assert len(kv_definitions) == 37
    for definition in definitions:
        prefix = "kv:" if definition in kv_definitions else "ucm:"
        assert definition.vllm_connector_name == prefix + definition.name
        assert (
            multiproc_metric_name(config, definition.vllm_connector_name)
            == prefix + definition.name
        )
    prom = UCMPromMetrics(_vllm_config(config), _metric_types(), [], {0: []})
    prom.observe(
        {
            "counters_by_rank": {"0": {"kv_client_query_requests_total": 3}},
            "histograms_by_rank": {"0": {"kv_client_task_e2e_duration_seconds": [0.5]}},
        }
    )
    assert FakeCounter.created["kv:kv_client_query_requests_total"].children[
        ("0",)
    ].increments == [3]
    assert FakeHistogram.created["kv:kv_client_task_e2e_duration_seconds"].children[
        ("0",)
    ].observations == [0.5]
    assert all(not name.startswith("kv:") for name, _, _ in fake_ucmmetrics.created)


def test_prom_metrics_register_vllm_connector_prefixed_metrics():
    _reset_fakes()
    import ucm.integration.vllm.metrics as metrics_module

    capture_logger = CaptureLogger()
    metrics_module.logger = capture_logger
    prom = UCMPromMetrics(
        _vllm_config(_metrics_config()),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )

    prom.observe(
        {
            "counters_by_rank": {"7": {"load_bytes_total": 2048.0}},
            "gauges_by_rank": {"7": {"test_health": 0.75}},
            "histograms_by_rank": {
                "7": {"load_duration": {"bucket_counts": [1, 2, 0], "sum": 150.0}}
            },
        },
        engine_idx=0,
    )

    assert all(name.startswith("ucm:") for name in FakeCounter.created)
    assert all(name.startswith("ucm:") for name in FakeGauge.created)
    assert all(name.startswith("ucm:") for name in FakeHistogram.created)
    assert capture_logger.infos == [
        "UCM metrics vllm_connector path enabled: "
        "total=4, counters=1, gauges=1, histograms=2, "
        "labels=['model_name', 'engine', 'worker_rank']"
    ]

    counter = FakeCounter.created["ucm:load_bytes_total"]
    gauge = FakeGauge.created["ucm:test_health"]
    histogram = FakeHistogram.created["ucm:load_duration"]

    assert counter.labelnames == ["model_name", "engine", "worker_rank"]
    assert counter.children[("model-a", "0", "7")].increments == [2048.0]
    assert gauge.children[("model-a", "0", "7")].set_values == [0.75]
    histogram_child = histogram.children[("model-a", "0", "7")]
    assert [bucket.value for bucket in histogram_child._buckets] == [1, 2, 0]
    assert histogram_child._sum.value == 150.0


def test_prom_health_gauges_use_latest_value_across_processes():
    _reset_fakes()
    UCMPromMetrics(
        _vllm_config(),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )

    assert FakeGauge.created["ucm:posix_store_health"].kwargs == {
        "multiprocess_mode": "livemostrecent"
    }
    assert FakeGauge.created["ucm:mooncake_store_health"].kwargs == {
        "multiprocess_mode": "livemostrecent"
    }
    assert FakeGauge.created["ucm:posix_gc_running"].kwargs == {
        "multiprocess_mode": "livemostrecent"
    }


def test_prom_metrics_keeps_ucm_duration_observations_in_ms():
    _reset_fakes()
    prom = UCMPromMetrics(
        _vllm_config(_metrics_config()),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )

    prom.observe({"histograms_by_rank": {"3": {"load_duration": [50.0]}}})

    histogram = FakeHistogram.created["ucm:load_duration"]
    assert histogram.children[("model-a", "0", "3")].observations == [50.0]


def test_ucm_connector_builds_stats_and_respects_vllm_connector_switch():
    data = {"histograms_by_rank": {"3": {"load_duration": [2.0]}}}

    stats = UCMConnector.build_kv_connector_stats(data)
    prom = UCMConnector.build_prom_metrics(
        _vllm_config(_metrics_config({"multiproc": True, "vllm_connector": True})),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )
    disabled = UCMConnector.build_prom_metrics(
        _vllm_config(_metrics_config({"multiproc": True, "vllm_connector": False})),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )
    default_prom = UCMConnector.build_prom_metrics(
        _vllm_config(),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )
    disabled_by_launch_config = UCMConnector.build_prom_metrics(
        _vllm_config(launch_config={"enable_metrics": False}),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )

    assert isinstance(stats, UCMConnectorStats)
    assert stats.data == data
    assert isinstance(prom, UCMPromMetrics)
    assert isinstance(default_prom, UCMPromMetrics)
    assert disabled is None
    assert disabled_by_launch_config is None


def test_ucm_connector_metrics_registration_is_owned_by_outer_connector():
    class CustomInnerConnector(UCMDirectConnector):
        pass

    prom = UCMConnector.build_prom_metrics(
        _vllm_config(),
        _metric_types(),
        ["model_name", "engine"],
        {0: ["model-a", "0"]},
    )
    stats = UCMConnector.build_kv_connector_stats(
        {"counters_by_rank": {"0": {"load_bytes_total": 1.0}}}
    )

    assert "get_kv_connector_stats" in UCMConnector.__dict__
    assert "build_kv_connector_stats" in UCMConnector.__dict__
    assert "build_prom_metrics" in UCMConnector.__dict__
    assert not hasattr(CustomInnerConnector, "build_prom_metrics")
    assert isinstance(prom, UCMPromMetrics)
    assert isinstance(stats, UCMConnectorStats)
    assert stats.data["counters_by_rank"]["0"]["load_bytes_total"] == 1.0


def test_ucm_connector_uses_fawa_lite_when_lite_and_fawa_are_both_enabled(monkeypatch):
    class FakeInnerConnector(KVConnectorBase_V1):
        pass

    class FakeFawaLiteConnector(KVConnectorBase_V1):
        pass

    class FakeFawaConnector(KVConnectorBase_V1):
        @classmethod
        def can_handle_kv_cache_config(cls, kv_cache_config):
            return True

    monkeypatch.setattr(UCMConnector, "_setup_ucm_metrics", lambda *args: None)
    monkeypatch.setattr(ucm_connector_module, "UCMLiteConnector", FakeInnerConnector)
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.hma_connector",
        SimpleNamespace(
            UCMFAWAConnector=FakeFawaConnector,
            UCMFAWALiteConnector=FakeFawaLiteConnector,
        ),
    )

    connector = UCMConnector(
        _vllm_config(launch_config={"use_lite": True}),
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )

    assert type(connector.connector) is FakeFawaLiteConnector


def test_ucm_connector_drains_dispatcher_vllm_connector_snapshot():
    _reset_fakes()
    config = _metrics_config()
    dispatcher = get_metrics_dispatcher(config)
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 4096.0},
        {"test_health": 0.5},
        {"load_duration": ([0, 1, 0], 75.0)},
    )
    connector = object.__new__(UCMConnector)
    connector.connector = SimpleNamespace(
        get_kv_connector_stats=lambda: pytest.fail(
            "inner connector metrics should not be used"
        )
    )
    connector._vllm_metrics_enabled = True
    connector._vllm_metric_definitions = get_vllm_connector_metric_definitions(config)
    connector._metrics_dispatcher = dispatcher
    connector._worker_rank = 5

    stats = connector.get_kv_connector_stats()

    assert fake_ucmmetrics.drained == ["all"]
    assert stats.data["counters_by_rank"]["5"]["load_bytes_total"] == 4096.0
    assert stats.data["gauges_by_rank"]["5"]["test_health"] == 0.5
    assert stats.data["histograms_by_rank"]["5"]["load_duration"] == {
        "bucket_counts": [0, 1, 0],
        "sum": 75.0,
    }
    assert connector.get_kv_connector_stats() is None


def test_ucm_connector_drains_scheduler_vllm_connector_snapshot():
    _reset_fakes()
    connector = object.__new__(UCMConnector)
    connector.launch_config = {}
    connector.engine_id = "engine-0"
    connector._worker_rank = "scheduler"

    connector._setup_ucm_metrics(_vllm_config(), KVConnectorRole.SCHEDULER)
    fake_ucmmetrics.snapshot = (
        {
            "total_prefix_query_tokens_total": 2048,
            "gpu_hbm_hit_tokens_total": 512,
            "ucm_hit_tokens_total": 384,
        },
        {},
        {"connector_get_num_new_matched_tokens_duration_ms": ([0, 1], 12.0)},
    )

    stats = connector.get_kv_connector_stats()

    assert stats.data["counters_by_rank"]["scheduler"] == {
        "total_prefix_query_tokens_total": 2048.0,
        "gpu_hbm_hit_tokens_total": 512.0,
        "ucm_hit_tokens_total": 384.0,
    }
    assert stats.data["histograms_by_rank"]["scheduler"][
        "connector_get_num_new_matched_tokens_duration_ms"
    ] == {
        "bucket_counts": [0, 1],
        "sum": 12.0,
    }


def test_ucm_connector_records_prefix_cache_token_counters():
    _reset_fakes()
    connector = object.__new__(UCMConnector)
    connector.connector = SimpleNamespace(
        get_num_new_matched_tokens=lambda request, num_computed_tokens: (384, False),
        get_block_size=lambda: 128,
    )
    request = SimpleNamespace(num_tokens=2048)

    assert connector.get_num_new_matched_tokens(request, 512) == (384, False)

    assert {
        "total_prefix_query_tokens_total": 2048,
        "gpu_hbm_hit_tokens_total": 512,
        "ucm_hit_tokens_total": 384,
        "total_prefix_query_blocks_total": 16,
        "gpu_hbm_hit_blocks_total": 4,
    } in fake_ucmmetrics.updated
    assert {
        next(iter(update)) for update in fake_ucmmetrics.updated if len(update) == 1
    } >= {
        "connector_get_block_size_duration_ms",
        "connector_get_num_new_matched_tokens_duration_ms",
    }


def test_ucm_connector_public_interfaces_record_durations_on_failure():
    _reset_fakes()
    configured_histograms = {
        metric["name"] for metric in DEFAULT_METRICS_CONFIG["histogram"]
    }
    duration_metrics = {
        f"connector_{method_name}_duration_ms"
        for method_name in CONNECTOR_INTERFACE_METHODS
    }
    assert duration_metrics <= configured_histograms
    metrics_list = (
        REPO_ROOT / "docs" / "source" / "user-guide" / "metrics" / "metrics_list.md"
    ).read_text(encoding="utf-8")
    error_duration_metric = "connector_get_block_ids_with_load_errors_duration_ms"
    assert all(
        f"ucm:{metric_name}" in metrics_list
        for metric_name in duration_metrics - {error_duration_metric}
    )
    assert f"ucm:{error_duration_metric}" not in metrics_list
    for method_name in CONNECTOR_INTERFACE_METHODS:
        method = UCMConnector.__dict__[method_name]
        assert method.__wrapped__.__name__ == method_name

    connector = object.__new__(UCMConnector)

    def raise_error():
        raise RuntimeError("boom")

    connector.connector = SimpleNamespace(has_connector_metadata=raise_error)
    times = iter([1.0, 1.025])
    original_perf_counter = ucm_connector_module.time.perf_counter
    ucm_connector_module.time.perf_counter = lambda: next(times)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            connector.has_connector_metadata()
    finally:
        ucm_connector_module.time.perf_counter = original_perf_counter

    assert fake_ucmmetrics.updated == [
        {"connector_has_connector_metadata_duration_ms": pytest.approx(25.0)}
    ]


def test_mooncake_lookup_records_direct_hits_before_backend_descent():
    source = (
        REPO_ROOT / "ucm" / "store" / "mooncakestore" / "cc" / "mooncake_store.cc"
    ).read_text(encoding="utf-8")

    metric = 'NAME_TO_METRIC_ID("mooncake_lookup_hit_blocks_total")'
    assert metric in source
    assert source.index(metric) < source.index("config_.storeBackend->LookupOnPrefix")


def test_vllm_ascend_scheduler_patch_collects_scheduler_only_stats():
    from ucm.integration.vllm.patch import scheduler_metrics_patch

    class Stats:
        def __init__(self, name, empty=False):
            self.name = name
            self.empty = empty

        def is_empty(self):
            return self.empty

    class Connector:
        def __init__(self, stats):
            self.stats = stats
            self.calls = 0

        def get_kv_connector_stats(self):
            self.calls += 1
            return self.stats

    class Scheduler:
        def __init__(self, connector):
            self.connector = connector

        def make_stats(
            self,
            spec_decoding_stats=None,
            kv_connector_stats=None,
            cudagraph_stats=None,
            perf_stats=None,
        ):
            return kv_connector_stats

    scheduler_metrics_patch.patch_recompute_scheduler_cls(Scheduler)

    scheduler_stats = Stats("scheduler")
    scheduler = Scheduler(Connector(scheduler_stats))
    assert scheduler.make_stats(kv_connector_stats=None) is scheduler_stats
    assert scheduler.connector.calls == 1

    worker_stats = Stats("worker")
    scheduler = Scheduler(Connector(scheduler_stats))
    assert scheduler.make_stats(kv_connector_stats=worker_stats) is worker_stats
    assert scheduler.connector.calls == 0


def test_vllm_ascend_scheduler_patch_entrypoints_are_versioned():
    root = REPO_ROOT / "ucm" / "integration" / "vllm" / "patch"
    common_import = "ucm.integration.vllm.patch.scheduler_metrics_patch"

    assert not (root / "vllm_ascend").exists()
    assert common_import in (
        root / "v0180" / "vllm_ascend" / "ucm_connector_patch.py"
    ).read_text(encoding="utf-8")
    assert common_import in (
        root / "v0191" / "vllm_ascend" / "pc_ascend_patch.py"
    ).read_text(encoding="utf-8")
    assert common_import in (
        root / "v0202" / "vllm_ascend" / "ascend_hybrid_cache_patch.py"
    ).read_text(encoding="utf-8")


def test_direct_connector_get_finished_records_async_durations():
    _reset_fakes()
    import ucm.integration.vllm.ucm_connector as ucm_connector_module

    class RankConsistency:
        def __init__(self):
            self.waited = []
            self.finished = []

        def wait_dump(self, task):
            self.waited.append(task)

        def finish_dump(self, request_ids):
            self.finished.append(request_ids)

    class Device:
        def __init__(self):
            self.destroyed = []

        def destroy_event_handle(self, event_handle):
            self.destroyed.append(event_handle)

    connector = object.__new__(UCMDirectConnector)
    connector._rank_consistency = RankConsistency()
    connector.enable_event_sync = True
    connector.device = Device()
    task = object()
    pending = PendingDumpTask(
        task=task,
        request_ids={"req-1"},
        event_handle=7,
        wait_for_save_start_ms=900.0,
    )
    connector._pending_dump_tasks = [pending]
    connector._async_dump_req_ids = {"req-1"}

    times = iter([1.0, 1.025])
    original_perf_counter = ucm_connector_module.time.perf_counter
    ucm_connector_module.time.perf_counter = lambda: next(times)
    try:
        finished, skipped = connector.get_finished({"req-1"})
    finally:
        ucm_connector_module.time.perf_counter = original_perf_counter

    assert finished == {"req-1"}
    assert skipped is None
    assert connector._pending_dump_tasks == []
    assert connector._async_dump_req_ids == set()
    assert connector._rank_consistency.waited == [task]
    assert connector._rank_consistency.finished == [{"req-1"}]
    assert connector.device.destroyed == [7]
    assert pending.event_handle == 0
    assert fake_ucmmetrics.updated == [
        {
            "save_duration": 125.0,
            "save_completion_wait_duration": 25.0,
        }
    ]


def test_direct_connector_poll_records_zero_completion_wait_duration():
    _reset_fakes()
    import ucm.integration.vllm.ucm_connector as ucm_connector_module

    class Store:
        def __init__(self):
            self.checked = []

        def check(self, task):
            self.checked.append(task)
            return True

    class RankConsistency:
        def __init__(self):
            self.waited = []

        def wait_dump(self, task):
            self.waited.append(task)

    connector = object.__new__(UCMDirectConnector)
    connector.store = Store()
    connector._rank_consistency = RankConsistency()
    connector.enable_event_sync = False
    connector.device = None
    task = object()
    connector._pending_dump_tasks = [
        PendingDumpTask(
            task=task,
            request_ids={"req-1"},
            wait_for_save_start_ms=900.0,
        )
    ]

    times = iter([1.0, 1.0])
    original_perf_counter = ucm_connector_module.time.perf_counter
    ucm_connector_module.time.perf_counter = lambda: next(times)
    try:
        connector._poll_pending_dump_tasks()
    finally:
        ucm_connector_module.time.perf_counter = original_perf_counter

    assert connector._pending_dump_tasks == []
    assert connector.store.checked == [task]
    assert connector._rank_consistency.waited == [task]
    assert fake_ucmmetrics.updated == [
        {
            "save_duration": 100.0,
            "save_completion_wait_duration": 0.0,
        }
    ]


@pytest.mark.parametrize("layerwise", [False, True])
def test_request_async_alloc_dispatches_load_without_scheduled_forward(layerwise):
    connector = object.__new__(UCMDirectConnector)
    connector.use_layerwise = layerwise
    connector.block_size = 16
    connector.cp_world_size = 1
    connector.requests_meta = {
        "req-async": RequestMeta(
            ucm_block_ids=[b"u0", b"u1", b"u2", b"u3", b"u4", b"u5"],
            hbm_hit_block_num=2,
            total_hit_block_num=5,
            num_token_ids=96,
            token_processed=80,
        )
    }
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._async_dump_req_ids = set()

    blocks = SimpleNamespace(get_block_ids=lambda: ([10, 11, 40, 41, 42],))
    connector.update_state_after_alloc(
        SimpleNamespace(request_id="req-async"), blocks, 48
    )

    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    metadata = connector.build_connector_meta(scheduler_output)

    if layerwise:
        assert metadata.request_meta == {}
        assert connector._async_load_req_ids == set()
        return

    assert metadata.request_meta == {
        "req-async": RequestDispatchMeta(
            load_block_ids=([b"u2", b"u3", b"u4"], [40, 41, 42]),
            dump_block_ids=([], []),
            load_async=True,
        )
    }
    assert connector._pending_async_load_dispatches == {}
    assert connector._async_load_req_ids == {"req-async"}


def test_request_dispatch_async_flag_preserves_subclass_positional_fields():
    @dataclass
    class SpecializedRequestDispatchMeta(RequestDispatchMeta):
        required_value: int

    dispatch = SpecializedRequestDispatchMeta(
        ([b"u0"], [10]),
        ([], []),
        7,
        load_async=True,
    )

    assert dispatch.required_value == 7
    assert dispatch.load_async is True


def test_request_async_reschedule_does_not_dispatch_duplicate_load():
    connector = object.__new__(UCMDirectConnector)
    connector.block_size = 16
    connector.cp_world_size = 1
    connector.requests_meta = {
        "req-async": RequestMeta(
            ucm_block_ids=[b"u0", b"u1", b"u2", b"u3", b"u4", b"u5"],
            hbm_hit_block_num=2,
            total_hit_block_num=5,
            num_token_ids=96,
            token_processed=80,
        )
    }
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = {"req-async"}
    connector._async_dump_req_ids = set()

    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req-async", block_ids=([10, 11, 40, 41, 42, 43],))
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req-async": 16},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    metadata = connector.build_connector_meta(scheduler_output)
    dispatch = metadata.request_meta["req-async"]

    assert dispatch.load_block_ids == ([], [])
    assert dispatch.dump_block_ids == ([b"u5"], [43])
    assert dispatch.load_async is False


def _decode_offload_connector(use_decode_offload):
    connector = object.__new__(UCMDirectConnector)
    connector.use_decode_offload = use_decode_offload
    connector.block_size = 16
    connector.cp_world_size = 1
    connector.requests_meta = {}
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._async_dump_req_ids = set()
    connector.request_block_hasher = lambda request, prev_block_hashes=None: [
        b"u%d" % block
        for block in range(
            len(prev_block_hashes or []), len(request.all_token_ids) // 16
        )
    ]
    return connector


def _decode_step(connector, new_block_ids=None):
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req"],
            new_block_ids=[new_block_ids],
            resumed_from_preemption=[False],
        ),
        num_scheduled_tokens={"req": 1},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    metadata = connector.build_connector_meta(scheduler_output)
    dispatch = metadata.request_meta.get("req")
    return ([], []) if dispatch is None else dispatch.dump_block_ids


@pytest.mark.parametrize("use_decode_offload", [True, False])
def test_decode_offload_dumps_blocks_filled_by_output_tokens(use_decode_offload):
    connector = _decode_offload_connector(use_decode_offload)
    request = SimpleNamespace(request_id="req", all_token_ids=list(range(24)))
    connector.requests_meta["req"] = RequestMeta(
        ucm_block_ids=[b"u0"],
        num_token_ids=24,
        request=request,
    )

    prefill = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="req", block_ids=([10, 11],))],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 24},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert prefill.request_meta["req"].dump_block_ids == ([b"u0"], [10])

    # Async scheduling: each step computes a token the scheduler cannot see
    # yet. Tokens 24..31 are computed by steps 0..7 and visible one step later.
    decode_dumps = []
    for step in range(10):
        decode_dumps.append(_decode_step(connector, ([12],) if step == 8 else None))
        request.all_token_ids.append(24 + step)

    expected_dumps = [([], [])] * 10
    if use_decode_offload:
        expected_dumps[8] = ([b"u1"], [11])
    assert decode_dumps == expected_dumps


def test_decode_offload_tracks_request_without_prompt_blocks():
    connector = _decode_offload_connector(True)
    connector.enable_record_traces = False
    connector.persist_token_threshold = 0
    connector._prefetch_direct_hit_key_hotness = Mock()
    request = SimpleNamespace(
        request_id="req",
        status=None,
        all_token_ids=list(range(10)),
        num_tokens=10,
    )

    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)

    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="req", block_ids=([10],))],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 10},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    request.all_token_ids.extend(range(10, 17))
    decode_dumps = [_decode_step(connector) for _ in range(6)]
    decode_dumps.append(_decode_step(connector, ([11],)))

    assert decode_dumps == [([], [])] * 5 + [([b"u0"], [10])] + [([], [])]


@pytest.mark.parametrize("use_decode_offload", [True, False])
def test_cp_connector_decode_offload_dcp_incremental_hashes_and_worker_dedup(
    use_decode_offload,
):
    from ucm.integration.vllm.request_hasher import RequestHasher
    from ucm.integration.vllm.ucm_connector import CPTopology, UCMCPConnector

    assert UCMCPConnector._supports_decode_offload() is True
    other = type("OtherCPConnector", (UCMCPConnector,), {})
    assert other._supports_decode_offload() is False

    # Logical block size = physical_block_size(8) * dcp_size(2) = 16.
    scheduler = object.__new__(UCMCPConnector)
    scheduler._role = KVConnectorRole.SCHEDULER
    scheduler.use_decode_offload = use_decode_offload
    scheduler.use_layerwise = True
    scheduler.cp_world_size = 2
    scheduler.block_size = 16
    scheduler.hash_block_size = 16
    scheduler.request_hasher = RequestHasher("cp-dcp-test")
    scheduler._seed = scheduler.request_hasher.seed
    scheduler._logical_block_hashes = {}
    scheduler._bind_request_block_hasher()
    scheduler.requests_meta = {}
    scheduler._pending_async_load_dispatches = {}
    scheduler._async_load_req_ids = set()
    scheduler._async_dump_req_ids = set()
    scheduler._resumed_req_ids = set()

    request = SimpleNamespace(request_id="req", all_token_ids=list(range(24)))
    initial_hashes = scheduler.request_block_hasher(request)
    assert len(initial_hashes) == 2
    assert len(scheduler._logical_block_hashes["req"]) == 1

    scheduler.requests_meta["req"] = RequestMeta(
        ucm_block_ids=list(initial_hashes),
        num_token_ids=24,
        request=request,
    )
    prefill = scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="req", block_ids=([10, 11],))],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 24},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req"]
    assert prefill.dump_block_ids == (initial_hashes, [10])
    scheduler._async_dump_req_ids.clear()

    # Simulate async scheduling: step 7 computes token 32, step 8 observes it.
    decode_metas = []
    for step in range(10):
        new_blocks = ([12],) if step == 8 else ([],)
        meta = scheduler.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=[
                    SimpleNamespace(
                        req_id="req",
                        new_block_ids=new_blocks,
                        resumed_from_preemption=False,
                    )
                ],
                num_scheduled_tokens={"req": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        decode_metas.append(meta)
        request.all_token_ids.append(24 + step)

    full_hashes = scheduler.request_block_hasher(
        SimpleNamespace(request_id="full", all_token_ids=list(request.all_token_ids))
    )
    assert len(full_hashes) == 4
    if not use_decode_offload:
        assert all("req" not in meta.request_meta for meta in decode_metas)
        return

    assert scheduler.requests_meta["req"].ucm_block_ids == full_hashes
    dump_meta = decode_metas[8]
    assert dump_meta.request_meta["req"].dump_block_ids == (full_hashes[2:4], [11])
    for step, meta in enumerate(decode_metas):
        if step != 8:
            assert "req" not in meta.request_meta

    # Worker side: TP=4, PCP=1, DCP=2, MLA=True -> 2 DCP shards, each owned by
    # exactly 1 of its 2 TP replicas; non-owner ranks skip wait_for_save backfill.
    topology = CPTopology(tp_size=4, pcp_size=1, dcp_size=2, is_mla=True)
    dumped_by_rank = {}
    for tp_rank in range(4):
        worker = object.__new__(UCMCPConnector)
        worker.use_decode_offload = True
        worker.use_layerwise = True
        worker.is_mla = True
        worker.tp_size = 4
        worker.tp_rank = 0
        worker._dump_tp_rank = tp_rank
        worker.pcp_rank = 0
        worker.current_rank = tp_rank % 2
        worker.cp_topology = topology
        worker._kv_cache_config = None
        worker.enable_event_sync = False
        worker.layer_name_to_id = {"layer.0": 0, "layer.1": 1}
        worker._dumped_layer_ids = set()
        worker.load_tasks = {}
        worker.request_data = {}
        worker._failure_req_ids = set()
        worker._layerwise_load_start_by_layer = {}
        worker._pending_dump_tasks = []
        worker._layerwise_save_bytes = 0
        worker._async_dump_req_ids = set()
        worker._poll_pending_dump_tasks = Mock()
        worker.save_kv_layer = Mock()
        worker.bind_connector_metadata(dump_meta)
        keys, blocks = worker._get_rank_dump_blocks(
            worker._get_connector_metadata().request_meta["req"]
        )
        worker.wait_for_save()
        dumped_by_rank[tp_rank] = (keys, blocks, worker.save_kv_layer.call_count)

    all_dumped_keys = [k for keys, _, _ in dumped_by_rank.values() for k in keys]
    assert sorted(all_dumped_keys) == sorted(full_hashes[2:4])
    for keys, blocks, calls in dumped_by_rank.values():
        assert len(keys) == len(blocks)
        assert calls == (2 if keys else 0)

    # Finishing the request cleans up logical hash cache.
    scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={},
            finished_req_ids={"req"},
            preempted_req_ids=None,
        )
    )
    assert "req" not in scheduler._logical_block_hashes


def test_cp_connector_decode_offload_pure_pcp_dedup():
    from ucm.integration.vllm.request_hasher import RequestHasher
    from ucm.integration.vllm.ucm_connector import CPTopology, UCMCPConnector

    scheduler = object.__new__(UCMCPConnector)
    scheduler._role = KVConnectorRole.SCHEDULER
    scheduler.use_decode_offload = True
    scheduler.use_layerwise = True
    scheduler.cp_world_size = 1
    scheduler.block_size = 16
    scheduler.hash_block_size = 16
    scheduler.request_hasher = RequestHasher("cp-pcp-test")
    scheduler._seed = scheduler.request_hasher.seed
    scheduler._logical_block_hashes = {}
    scheduler._bind_request_block_hasher()
    scheduler.requests_meta = {}
    scheduler._pending_async_load_dispatches = {}
    scheduler._async_load_req_ids = set()
    scheduler._async_dump_req_ids = set()
    scheduler._resumed_req_ids = set()

    request = SimpleNamespace(request_id="req", all_token_ids=list(range(32)))
    hashes = scheduler.request_block_hasher(request)
    scheduler.requests_meta["req"] = RequestMeta(
        ucm_block_ids=[hashes[0]],
        num_token_ids=16,
        token_processed=16,
        vllm_block_ids=[10, 11],
        request=request,
        next_dump_block=1,
    )
    meta = scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[
                SimpleNamespace(
                    req_id="req", new_block_ids=([],), resumed_from_preemption=False
                )
            ],
            num_scheduled_tokens={"req": 16},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert meta.request_meta["req"].dump_block_ids == ([hashes[1]], [11])

    # TP=2, PCP=2, DCP=1, non-MLA: each head partition is replicated across 2 PCP ranks.
    topology = CPTopology(tp_size=2, pcp_size=2, dcp_size=1, is_mla=False)
    owners_by_tp = {0: [], 1: []}
    for tp_rank in range(2):
        for pcp_rank in range(2):
            worker = object.__new__(UCMCPConnector)
            worker.is_mla = False
            worker.tp_size = 2
            worker.tp_rank = tp_rank
            worker._dump_tp_rank = tp_rank
            worker.pcp_rank = pcp_rank
            worker.current_rank = 0
            worker.cp_topology = topology
            worker._kv_cache_config = None
            worker.enable_event_sync = False
            worker._dumped_layer_ids = set()
            worker.load_tasks = {}
            worker.request_data = {}
            worker._failure_req_ids = set()
            worker._layerwise_load_start_by_layer = {}
            worker.bind_connector_metadata(meta)
            keys, blocks = worker._get_rank_dump_blocks(
                worker._get_connector_metadata().request_meta["req"]
            )
            if keys:
                owners_by_tp[tp_rank].append((pcp_rank, keys, blocks))
    assert len(owners_by_tp[0]) == 1 and len(owners_by_tp[1]) == 1
    assert owners_by_tp[0][0][1:] == ([hashes[1]], [11])


def test_decode_offload_syncs_token_processed_after_mtp_rejection():
    from ucm.integration.vllm.request_hasher import RequestHasher

    connector = object.__new__(UCMDirectConnector)
    connector.use_decode_offload = True
    connector.use_layerwise = True
    connector.cp_world_size = 1
    connector.block_size = 16
    connector.request_hasher = RequestHasher("mtp-reject-test")
    connector.request_block_hasher = connector.request_hasher.make_request_block_hasher(
        16
    )
    connector.requests_meta = {}
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._async_dump_req_ids = set()
    connector._resumed_req_ids = set()

    request = SimpleNamespace(
        request_id="req", all_token_ids=list(range(12)), num_computed_tokens=0
    )
    connector.requests_meta["req"] = RequestMeta(
        ucm_block_ids=[],
        num_token_ids=12,
        token_processed=0,
        request=request,
    )

    # Prefill 12 tokens -> token_processed=12.
    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="req", block_ids=([10],), num_computed_tokens=0)
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={"req": 12},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert connector.requests_meta["req"].token_processed == 12

    # MTP=2 step schedules 3 tokens (12..14), then rejects both drafts:
    # vLLM rolls num_computed_tokens back to 13 and appends 1 accepted token.
    request.all_token_ids.append(12)
    request.num_computed_tokens = 12
    step1 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[None],
                resumed_from_preemption=[False],
                num_computed_tokens=[12],
            ),
            num_scheduled_tokens={"req": 3},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert "req" not in step1.request_meta
    assert connector.requests_meta["req"].token_processed == 15

    # Next step starts from rolled-back num_computed_tokens=13 with 2 tokens (13..14).
    # Without rollback sync, token_processed would drift to 17 and dump block 0
    # before token 15's KV is computed.
    request.all_token_ids.extend([13, 14, 15])
    request.num_computed_tokens = 13
    step2 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[None],
                resumed_from_preemption=[False],
                num_computed_tokens=[13],
            ),
            num_scheduled_tokens={"req": 2},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    )
    assert "req" not in step2.request_meta
    assert connector.requests_meta["req"].token_processed == 15

    # Once real computed_tokens reaches 15 and computes token 15, block 0 dumps.
    expected_hash = connector.request_block_hasher(
        SimpleNamespace(all_token_ids=list(range(16)))
    )
    request.num_computed_tokens = 15
    step3 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req"],
                new_block_ids=[([11],)],
                resumed_from_preemption=[False],
                num_computed_tokens=[15],
            ),
            num_scheduled_tokens={"req": 3},
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
    ).request_meta["req"]
    assert step3.dump_block_ids == (expected_hash, [10])
    assert connector.requests_meta["req"].token_processed == 18


def test_decode_offload_final_block_dump_on_request_finished_and_no_forward():
    from ucm.integration.vllm.request_hasher import RequestHasher

    scheduler = object.__new__(UCMDirectConnector)
    scheduler.use_decode_offload = True
    scheduler.use_layerwise = True
    scheduler.cp_world_size = 1
    scheduler.block_size = 16
    scheduler.request_hasher = RequestHasher("final-dump-test")
    scheduler.request_block_hasher = scheduler.request_hasher.make_request_block_hasher(
        16
    )
    scheduler.requests_meta = {}
    scheduler._pending_async_load_dispatches = {}
    scheduler._pending_final_dump_dispatches = {}
    scheduler._async_load_req_ids = set()
    scheduler._async_dump_req_ids = set()
    scheduler._resumed_req_ids = set()

    # Case 1: Async scheduling finished after computing token 15 and sampling EOS
    # at token 16 (in-flight placeholder = 1, so committed = 17 - 1 = 16).
    req_ok = SimpleNamespace(
        request_id="req-ok",
        all_token_ids=list(range(17)),
        num_prompt_tokens=10,
        num_computed_tokens=17,
        num_output_placeholders=1,
        status=None,
    )
    scheduler.requests_meta["req-ok"] = RequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=[10, 11],
        request=req_ok,
        next_dump_block=0,
    )
    delay_free, _ = scheduler.request_finished(req_ok, [10, 11])
    assert delay_free is True

    # Case 2: Request sampled EOS at token 15 without computing slot 15
    # (under MTP rejection, slot 15 holds a rejected draft's KV). Must NOT dump.
    req_eos = SimpleNamespace(
        request_id="req-eos",
        all_token_ids=list(range(16)),
        num_prompt_tokens=10,
        num_computed_tokens=15,
        num_output_placeholders=0,
        status=None,
    )
    scheduler.requests_meta["req-eos"] = RequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=[20],
        request=req_eos,
        next_dump_block=0,
    )
    delay_free_eos, _ = scheduler.request_finished(req_eos, [20])
    assert delay_free_eos is False

    # Case 3: Aborted request with committed=16 (placeholders=0) dumps block 0;
    # aborted request with uncommitted placeholder (committed=15) does NOT.
    aborted_status = SimpleNamespace(name="FINISHED_ABORTED")
    req_abort_ok = SimpleNamespace(
        request_id="req-abort-ok",
        all_token_ids=list(range(16)),
        num_prompt_tokens=10,
        num_computed_tokens=16,
        num_output_placeholders=0,
        status=aborted_status,
    )
    scheduler.requests_meta["req-abort-ok"] = RequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=[30],
        request=req_abort_ok,
        next_dump_block=0,
    )
    assert scheduler.request_finished(req_abort_ok, [30]) == (True, None)

    req_abort_inflight = SimpleNamespace(
        request_id="req-abort-inflight",
        all_token_ids=list(range(16)),
        num_prompt_tokens=10,
        num_computed_tokens=16,
        num_output_placeholders=1,
        status=aborted_status,
    )
    scheduler.requests_meta["req-abort-inflight"] = RequestMeta(
        ucm_block_ids=[],
        num_token_ids=10,
        token_processed=16,
        vllm_block_ids=[40],
        request=req_abort_inflight,
        next_dump_block=0,
    )
    assert scheduler.request_finished(req_abort_inflight, [40]) == (False, None)

    # Next schedule step dispatches final dumps for finished_req_ids without
    # retaining them in scheduler._async_dump_req_ids.
    expected_ok_hash = scheduler.request_block_hasher(
        SimpleNamespace(all_token_ids=list(range(16)))
    )
    meta = scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_from_preemption=[],
                num_computed_tokens=[],
            ),
            num_scheduled_tokens={},
            finished_req_ids={
                "req-ok",
                "req-eos",
                "req-abort-ok",
                "req-abort-inflight",
            },
            preempted_req_ids=None,
        )
    )
    assert set(meta.request_meta) == {"req-ok", "req-abort-ok"}
    assert meta.request_meta["req-ok"].dump_block_ids == (expected_ok_hash, [10])
    assert meta.request_meta["req-abort-ok"].dump_block_ids == (expected_ok_hash, [30])
    assert not scheduler._async_dump_req_ids
    assert not scheduler.requests_meta

    # Worker side on a kv_connector_no_forward step (wait_for_save skipped):
    # get_finished() flushes wait_for_save() and reports finished_sending.
    worker = object.__new__(UCMLayerWiseConnector)
    worker.use_decode_offload = True
    worker.use_layerwise = True
    worker.is_mla = False
    worker.tp_rank = 0
    worker._dump_tp_rank = 0
    worker._kv_cache_config = None
    worker.enable_event_sync = False
    worker.layer_name_to_id = {"layer.0": 0}
    worker._dumped_layer_ids = set()
    worker.load_tasks = {}
    worker.request_data = {}
    worker._failure_req_ids = set()
    worker._layerwise_load_start_by_layer = {}
    worker._pending_dump_tasks = []
    worker._layerwise_save_bytes = 0
    worker._async_dump_req_ids = set()
    worker._pending_load_tasks = {}
    worker._finished_async_load_req_ids = set()
    worker._poll_pending_dump_tasks = Mock()
    worker.save_kv_layer = Mock()
    worker._rank_consistency = Mock()

    worker.bind_connector_metadata(meta)
    sending, recving = worker.get_finished({"req-ok", "req-eos", "req-abort-ok"})
    assert worker.save_kv_layer.call_count == 1
    assert sending == {"req-ok", "req-abort-ok"}
    assert recving is None
    assert not worker._async_dump_req_ids


@pytest.mark.parametrize("early_event", [0, 17])
def test_request_async_poll_reports_only_completed_loads(early_event):
    task = object()
    request_id = "req-async"
    previous_metrics = len(fake_ucmmetrics.updated)

    connector = object.__new__(UCMDirectConnector)
    connector.block_data_size = 64
    connector._skip_null_vllm_blocks = False
    connector.tp_rank = 0
    connector.is_mla = False
    connector.cp_world_size = 1
    connector._kv_cache_config = SimpleNamespace(needs_kv_cache_zeroing=True)
    connector._async_load_timeout_s = 30
    connector.enable_event_sync = True
    connector._get_event_handle = Mock(return_value=17)
    connector.device = SimpleNamespace(
        get_event_handle=Mock(return_value=early_event), destroy_event_handle=Mock()
    )
    connector.kv_cache_layout = SimpleNamespace(
        extract_block_addrs=Mock(return_value=Mock(shape=(2, 1)))
    )
    connector.store = object()
    connector._rank_consistency = SimpleNamespace(
        submit_load=Mock(return_value=task),
        check_load=Mock(return_value=False),
        wait_load=Mock(),
    )
    connector._pending_load_tasks = {}
    connector._async_load_event_refs = {}
    connector._finished_async_load_req_ids = set()
    metadata = ucm_connector_module.UCMConnectorMetadata(
        {
            request_id: RequestDispatchMeta(
                load_block_ids=([b"u0", b"u1"], [40, 41]),
                dump_block_ids=([], []),
                load_async=True,
            )
        }
    )

    connector.bind_connector_metadata(metadata)
    connector.device.get_event_handle.assert_called_once_with()
    connector._get_event_handle.assert_not_called()
    connector._rank_consistency.submit_load.assert_not_called()
    connector.start_load_kv(None)
    assert connector._get_event_handle.call_count == int(not early_event)
    assert (
        connector._rank_consistency.submit_load.call_args.kwargs["event_handle"] == 17
    )
    connector.clear_connector_metadata()
    assert connector._poll_pending_load_tasks() == set()
    connector._rank_consistency.wait_load.assert_not_called()
    connector.device.destroy_event_handle.assert_not_called()

    connector._rank_consistency.check_load.return_value = True
    assert connector._poll_pending_load_tasks() == {request_id}
    assert connector._pending_load_tasks == {}
    connector._rank_consistency.wait_load.assert_called_once_with(task)
    connector.device.destroy_event_handle.assert_called_once_with(17)
    assert fake_ucmmetrics.updated[previous_metrics:] == [{"load_bytes_total": 128}]


def test_request_async_poll_timeout_unblocks_and_invalidates_blocks(monkeypatch):
    class WorkerMeta:
        def __init__(self):
            self.failed = set()

        def mark_failed(self, request_id):
            self.failed.add(request_id)

    connector = object.__new__(UCMDirectConnector)
    connector._async_load_timeout_s = 30
    connector._rank_consistency = SimpleNamespace(
        check_load=Mock(return_value=False),
        wait_load=Mock(side_effect=TimeoutError("load timed out after draining")),
    )
    connector._connector_worker_meta = WorkerMeta()
    connector._invalid_block_ids = set()
    now = 129.0
    monkeypatch.setattr(ucm_connector_module.time, "monotonic", lambda: now)
    pending = PendingLoadTask(object(), "req-async", [40, 41], submitted_at=100.0)
    connector._pending_load_tasks = {"req-async": pending}
    connector._finished_async_load_req_ids = set()

    assert connector._poll_pending_load_tasks() == set()
    connector._rank_consistency.wait_load.assert_not_called()
    now = 130.0
    assert connector._poll_pending_load_tasks() == {"req-async"}
    connector._rank_consistency.wait_load.assert_called_once_with(pending.task)
    assert connector._pending_load_tasks == {}
    assert connector._connector_worker_meta.failed == {"req-async"}
    assert connector._invalid_block_ids == {40, 41}


@pytest.mark.parametrize("public_names", [False, True])
def test_multiproc_logger_uses_prefix_and_dispatcher_snapshot(
    tmp_path, public_names, monkeypatch
):
    _reset_fakes()
    import ucm.observability as observability

    config = _metrics_config()
    if public_names:
        for kind in ("counter", "gauge", "histogram"):
            for item in config[kind]:
                item["prometheus_name"] = "kv:" + item["name"]
    config["multiproc_dir"] = str(tmp_path)
    capture_logger = CaptureLogger()
    observability._metric_mappings.clear()
    observability.load_metrics_config = lambda _: config
    observability.logger = capture_logger
    monkeypatch.setattr(observability.threading, "Thread", FakeThread)
    original_sleep = observability.time.sleep
    logger = observability.PrometheusStatsLogger("model-a", "worker-0", "unused.yaml")
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 1024.0},
        {"test_health": 0.25},
        {"load_duration": ([1, 0, 0], 50.0)},
    )

    observability.time.sleep = lambda _: setattr(logger, "is_running", False)
    try:
        logger.update_stats_loop()
    finally:
        observability.time.sleep = original_sleep

    prefix = "kv:" if public_names else "ucm_multiproc:"
    counter = FakeCounter.created[prefix + "load_bytes_total"]
    gauge = FakeGauge.created[prefix + "test_health"]
    histogram = FakeHistogram.created[prefix + "load_duration"]

    assert logger.thread.started
    assert any(
        "UCM metrics multiproc path enabled: total=5, counters=1, gauges=1, "
        "histograms=3, prefix=ucm_multiproc:, labels=['model_name', 'worker_id']"
        in message
        for message in capture_logger.infos
    )
    assert counter.children[("model-a", "worker-0")].increments == [1024.0]
    assert gauge.children[("model-a", "worker-0")].set_values == [0.25]
    histogram_child = histogram.children[("model-a", "worker-0")]
    assert [bucket.value for bucket in histogram_child._buckets] == [1, 0, 0]
    assert histogram_child._sum.value == 50.0


def test_multiproc_logger_respects_consumer_switch():
    _reset_fakes()
    import ucm.observability as observability

    observability._metric_mappings.clear()
    observability.load_metrics_config = lambda _: _metrics_config(
        {"multiproc": False, "vllm_connector": True}
    )
    logger = observability.PrometheusStatsLogger("model-a", "worker-0", "unused.yaml")

    assert not hasattr(logger, "thread")
    assert FakeCounter.created == {}


def test_ucm_connector_get_kv_connector_stats_skips_inner_when_disabled():
    connector = object.__new__(UCMConnector)
    connector.connector = SimpleNamespace(
        get_kv_connector_stats=lambda: pytest.fail(
            "inner connector metrics should not be used"
        )
    )
    connector._vllm_metrics_enabled = False

    assert connector.get_kv_connector_stats() is None


def test_example_metrics_config_defaults_to_vllm_connector_metrics():
    text = (REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml").read_text(
        encoding="utf-8"
    )
    assert "connector_task_" not in text
    assert 'name: "save_completion_wait_duration"' in text
    assert 'name: "cache_d2h_callback_wait_ms"' not in text
    assert 'name: "save_speed"' not in text
    assert '# multiproc_dir: "/vllm-workspace"' in text
    assert '# multiproc_prefix: "ucm_multiproc:"' in text
    assert 'vllm_connector_prefix: "ucm:"' in text
    assert "# multiproc: true" in text
    assert re.search(r"^\s+vllm_connector:\s+true$", text, re.MULTILINE)
    assert not re.search(r"^\s+multiproc:\s+true$", text, re.MULTILINE)


def test_connector_dashboard_layout_and_metrics():
    dashboard_path = REPO_ROOT / "examples" / "metrics" / "grafana_connector.json"
    text = dashboard_path.read_text(encoding="utf-8")
    dashboard = json.loads(text)
    panels = dashboard["panels"]
    titles = [panel.get("title", "") for panel in panels]

    assert "UCM Connector 性能指标" in dashboard["description"]
    described_panels = [panel for panel in panels if panel.get("description")]
    assert len(described_panels) == 12
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in panel["description"])
        for panel in described_panels
    )

    assert "_seconds" not in text
    assert "1000 *" not in text
    assert "save_speed" not in text
    critical_methods = [
        "wait_for_save",
        "get_num_new_matched_tokens",
        "start_load_kv",
        "wait_for_layer_load",
        "save_kv_layer",
    ]
    critical_grids = [
        {"h": 8, "w": 12, "x": 12, "y": 0},
        {"h": 8, "w": 12, "x": 0, "y": 8},
        {"h": 8, "w": 12, "x": 12, "y": 8},
        {"h": 8, "w": 12, "x": 0, "y": 16},
        {"h": 8, "w": 12, "x": 12, "y": 16},
    ]
    assert panels[0]["title"] == "Connector Aggregate Bandwidth"
    assert panels[0]["gridPos"] == {"h": 8, "w": 12, "x": 0, "y": 0}
    assert panels[0]["fieldConfig"]["defaults"]["unit"] == "gbytes"
    assert len(panels[0]["targets"]) == 2
    assert "rate(ucm:load_bytes_total" in panels[0]["targets"][0]["expr"]
    assert "rate(ucm:save_bytes_total" in panels[0]["targets"][1]["expr"]
    assert all("/ 1e9" in target["expr"] for target in panels[0]["targets"])

    for panel, method, grid in zip(
        panels[1:6], critical_methods, critical_grids, strict=True
    ):
        assert panel["title"] == f"Connector method duration: {method}"
        assert panel["gridPos"] == grid
        assert panel["fieldConfig"]["defaults"]["unit"] == "ms"
        assert len(panel["targets"]) == 4
        assert [
            target["legendFormat"].split(" ", maxsplit=1)[0]
            for target in panel["targets"]
        ] == ["avg", "p50", "p90", "p99"]
        average_expr = panel["targets"][0]["expr"]
        assert f"ucm:connector_{method}_duration_ms_sum" in average_expr
        assert f"ucm:connector_{method}_duration_ms_count" in average_expr
        assert [
            target["expr"].split(",", maxsplit=1)[0] for target in panel["targets"][1:]
        ] == [
            "histogram_quantile(0.5",
            "histogram_quantile(0.9",
            "histogram_quantile(0.99",
        ]
        assert all(
            f"ucm:connector_{method}_duration_ms_bucket" in target["expr"]
            for target in panel["targets"][1:]
        )

    other_methods = CONNECTOR_INTERFACE_METHODS - set(critical_methods)
    other_panels = panels[6:10]
    assert [panel["title"] for panel in other_panels] == [
        "Other Connector Interfaces (Avg)",
        "Other Connector Interfaces (P50)",
        "Other Connector Interfaces (P90)",
        "Other Connector Interfaces (P99)",
    ]
    assert [panel["gridPos"] for panel in other_panels] == [
        {"h": 8, "w": 12, "x": 0, "y": 24},
        {"h": 8, "w": 12, "x": 12, "y": 24},
        {"h": 8, "w": 12, "x": 0, "y": 32},
        {"h": 8, "w": 12, "x": 12, "y": 32},
    ]
    for panel, quantile in zip(other_panels, (None, "0.5", "0.9", "0.99"), strict=True):
        assert len(panel["targets"]) == len(other_methods)
        assert {
            re.search(
                r"ucm:connector_([a-z0-9_]+)_duration_ms_(?:bucket|sum)",
                target["expr"],
            )[1]
            for target in panel["targets"]
        } == other_methods
        if quantile is None:
            assert all(
                "_sum" in target["expr"] and "_count" in target["expr"]
                for target in panel["targets"]
            )
        else:
            assert all(
                target["expr"].startswith(f"histogram_quantile({quantile},")
                for target in panel["targets"]
            )

    layerwise_panels = panels[10:12]
    assert [panel["title"] for panel in layerwise_panels] == [
        "Layerwise All-Layer Load Duration Sum",
        "Layerwise All-Layer Load Wait Duration Sum",
    ]
    assert [panel["gridPos"] for panel in layerwise_panels] == [
        {"h": 8, "w": 12, "x": 0, "y": 40},
        {"h": 8, "w": 12, "x": 12, "y": 40},
    ]
    for panel, metric in zip(
        layerwise_panels,
        (
            "layerwise_batch_load_duration_sum_ms",
            "layerwise_batch_load_wait_duration_sum_ms",
        ),
        strict=True,
    ):
        assert len(panel["targets"]) == 4
        assert [
            target["legendFormat"].split(" ", maxsplit=1)[0]
            for target in panel["targets"]
        ] == ["avg", "p50", "p90", "p99"]
        average_expr = panel["targets"][0]["expr"]
        assert f"ucm:{metric}_sum" in average_expr
        assert f"ucm:{metric}_count" in average_expr
        assert all(
            f"ucm:{metric}_bucket" in target["expr"] for target in panel["targets"][1:]
        )
        assert [
            target["expr"].split(",", maxsplit=1)[0] for target in panel["targets"][1:]
        ] == [
            "histogram_quantile(0.5",
            "histogram_quantile(0.9",
            "histogram_quantile(0.99",
        ]

    assert "Direct Connector" not in titles
    assert "Layerwise Connector" not in titles
    assert not any(title.startswith("Layerwise /") for title in titles)
    assert "Connector Dump Duration" not in titles
    assert "Connector Dump Completion Wait Duration" not in titles
    assert not any(title.startswith("FAWA") for title in titles)
    assert not any("Requests Rate" in title for title in titles)
    assert not any("Size Distribution" in title for title in titles)

    expected_failure_titles = [
        "Failures",
        "Failure Counts by Type",
        "Failure Ratio by Type",
        "Failure Count Over Time",
    ]
    assert titles[-len(expected_failure_titles) :] == expected_failure_titles

    by_title = {panel["title"]: panel for panel in panels}
    assert by_title["Failures"]["type"] == "row"
    assert by_title["Failures"]["gridPos"] == {
        "h": 1,
        "w": 24,
        "x": 0,
        "y": 48,
    }

    occupied = set()
    for panel in panels:
        grid = panel["gridPos"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                cell = (x, y)
                assert cell not in occupied
                occupied.add(cell)


def test_ucm_dashboards_reference_configured_vllm_connector_metrics():
    metrics_text = (
        REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml"
    ).read_text(encoding="utf-8")
    configured_names = set(
        re.findall(r'^\s*-\s+name:\s+"([^"]+)"', metrics_text, re.MULTILINE)
    )
    expected_vllm_names = {f"ucm:{name}" for name in configured_names}

    for filename in GRAFANA_UCM_DASHBOARDS:
        dashboard_text = (REPO_ROOT / "examples" / "metrics" / filename).read_text(
            encoding="utf-8"
        )
        dashboard = json.loads(dashboard_text)

        def target_expressions(panels):
            for panel in panels:
                yield from (
                    target["expr"]
                    for target in panel.get("targets", [])
                    if "expr" in target
                )
                yield from target_expressions(panel.get("panels", []))

        assert "vllm:ucm_" not in dashboard_text
        referenced = set(
            re.findall(
                r"ucm:[A-Za-z0-9_]+",
                "\n".join(target_expressions(dashboard["panels"])),
            )
        )
        referenced = {
            re.sub(r"_(bucket|sum|count)$", "", metric) for metric in referenced
        }

        assert referenced <= expected_vllm_names
        assert not any(
            metric.startswith("ucm:connector_task_") for metric in referenced
        )


def test_vllm_dashboard_uses_combined_prefix_cache_hit_rate_breakdown():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_vllm.json").read_text(
            encoding="utf-8"
        )
    )
    panels = {panel["title"]: panel for panel in dashboard["panels"]}

    assert "GPU Prefix Cache Hit Rate" not in panels
    assert "External Connector Hit Rate" not in panels

    panel = panels["KV Cache Hit Rate Breakdown"]
    assert panel["fieldConfig"]["defaults"]["unit"] == "percentunit"
    assert panel["fieldConfig"]["defaults"]["min"] == 0
    assert panel["fieldConfig"]["defaults"]["max"] == 1
    assert panel["fieldConfig"]["defaults"]["custom"]["stacking"] == {
        "group": "A",
        "mode": "none",
    }
    assert panel["gridPos"] == {"h": 8, "w": 12, "x": 12, "y": 0}
    assert len(panel["targets"]) == 6

    expected = {
        "HBM": {
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
        },
        "YuanRong DRAM": {
            "ucm:yuanrong_load_success_shards_total",
            "ucm:yuanrong_local_dram_load_hits_total",
            "ucm:yuanrong_remote_load_hits_total",
        },
        "YuanRong SSD": {
            "ucm:yuanrong_load_success_shards_total",
            "ucm:yuanrong_local_ssd_load_hits_total",
        },
        "Cache": {
            "ucm:cache_load_shards_total",
            "ucm:cache_load_wait_shards_total",
        },
        "Posix Store": {
            "ucm:cache_load_shards_total",
            "ucm:cache_load_wait_shards_total",
            "ucm:yuanrong_lookup_miss_posix_load_success_shards_total",
            "ucm:yuanrong_load_fallback_posix_load_success_shards_total",
        },
        "Total": {
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
            "vllm:external_prefix_cache_hits_total",
            "vllm:external_prefix_cache_queries_total",
        },
    }
    for target in panel["targets"]:
        legend = target["legendFormat"]
        assert target["legendFormat"] == legend
        expr = target["expr"]
        for metric_name in expected[legend]:
            assert metric_name in expr
        assert 'model_name="$model_name"' in expr
        assert 'job=~"$job"' in expr
        assert 'instance="$instance"' in expr
        assert "clamp_min" in expr

    assert "ucm:yuanrong_l2_load_hits_total" not in " ".join(
        target["expr"] for target in panel["targets"]
    )
    assert "ucm:yuanrong_l2_load_hits_total" not in json.dumps(dashboard)

    targets = {target["legendFormat"]: target["expr"] for target in panel["targets"]}
    for legend in ("YuanRong DRAM", "YuanRong SSD"):
        assert "and on()" in targets[legend]
        assert "ucm:yuanrong_load_success_shards_total" in targets[legend]
        assert targets[legend].endswith(") > 0)")
    assert "and on()" in targets["Cache"]
    assert "ucm:cache_load_wait_shards_total" in targets["Cache"]
    assert targets["Cache"].endswith(") > 0)")
    assert targets["Posix Store"].count("and on()") == 2
    assert "\nor\n" in targets["Posix Store"]

    capacity_panel = panels["Store Capacity Watermark"]
    assert {target["legendFormat"] for target in capacity_panel["targets"]} == {
        "YuanRong DRAM",
        "YuanRong SSD",
    }
    assert capacity_panel["targets"][0]["expr"].startswith("max(")
    assert capacity_panel["targets"][1]["expr"].startswith("max(")

    used_panel = panels["Store Used and Capacity"]
    assert {target["legendFormat"] for target in used_panel["targets"]} == {
        "YuanRong DRAM used",
        "YuanRong DRAM capacity",
        "YuanRong SSD used",
        "YuanRong SSD capacity",
    }
    assert "Tier Attribution Diagnostics" not in panels


def test_vllm_dashboard_shows_prefix_breakdown_without_summary_stats():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_vllm.json").read_text(
            encoding="utf-8"
        )
    )
    panels = {panel["title"]: panel for panel in dashboard["panels"]}

    assert {
        "Total Input Tokens",
        "Total Output Tokens",
        "Prefix Cache Query Tokens",
        "GPU/HBM Prefix Hit Tokens",
        "UCM Prefix Hit Tokens",
    }.isdisjoint(panels)

    pie = panels["Prefix Cache Query Breakdown"]
    assert pie["type"] == "piechart"
    assert pie["gridPos"] == {"h": 8, "w": 12, "x": 0, "y": 0}
    assert pie["options"]["displayLabels"] == ["name", "value", "percent"]
    assert pie["options"]["legend"]["displayMode"] == "table"
    assert pie["options"]["legend"]["values"] == ["value", "percent"]
    pie_targets = {target["legendFormat"]: target["expr"] for target in pie["targets"]}
    assert set(pie_targets) == {
        "GPU/HBM Prefix Hit Tokens",
        "UCM Prefix Hit Tokens",
        "Misses",
    }
    assert pie_targets["GPU/HBM Prefix Hit Tokens"] == (
        'sum(increase(ucm:gpu_hbm_hit_tokens_total{model_name="$model_name", '
        'job=~"$job", instance="$instance", engine=~"$engine"}[$__range]))\n'
        "or\n"
        'sum(increase(vllm:prefix_cache_hits_total{model_name="$model_name", '
        'job=~"$job", instance="$instance", engine=~"$engine"}[$__range]))'
    )
    assert pie_targets["UCM Prefix Hit Tokens"] == (
        'sum(increase(ucm:ucm_hit_tokens_total{model_name="$model_name", '
        'job=~"$job", instance="$instance", engine=~"$engine"}[$__range]))'
    )
    misses_primary, misses_fallback = pie_targets["Misses"].split("\nor\n")
    assert "ucm:total_prefix_query_tokens_total" in misses_primary
    assert "ucm:gpu_hbm_hit_tokens_total" in misses_primary
    assert "ucm:ucm_hit_tokens_total" in misses_primary
    assert "vllm:prefix_cache_queries_total" not in misses_primary
    assert "vllm:external_prefix_cache_hits_total" not in pie_targets["Misses"]
    assert misses_primary.startswith("clamp_min(")
    assert "vllm:prefix_cache_queries_total" in misses_fallback
    assert "vllm:prefix_cache_hits_total" in misses_fallback
    assert misses_fallback.startswith("clamp_min(")
    assert "$__rate_interval" not in pie_targets["Misses"]

    assert panels["E2E Request Latency"]["gridPos"]["y"] == 8


def test_vllm_dashboard_uses_engine_filter_and_aggregates_engine_series():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_vllm.json").read_text(
            encoding="utf-8"
        )
    )
    variables = {var["name"]: var for var in dashboard["templating"]["list"]}

    engine = variables["engine"]
    assert engine["includeAll"] is True
    assert engine["allValue"] == ".*"
    assert engine["current"] == {"selected": True, "text": "All", "value": "$__all"}
    assert (
        engine["definition"]
        == 'label_values(vllm:num_requests_running{job=~"$job", model_name="$model_name"}, engine)'
    )

    instance = variables["instance"]
    assert 'engine=~"$engine"' in instance["definition"]
    assert 'engine=~"$engine"' in instance["query"]["query"]

    panels = {panel["title"]: panel for panel in dashboard["panels"]}
    e2e_average = next(
        target
        for target in panels["E2E Request Latency"]["targets"]
        if target["legendFormat"] == "Average"
    )["expr"]
    assert "sum(rate(vllm:e2e_request_latency_seconds_sum" in e2e_average
    assert "sum(rate(vllm:e2e_request_latency_seconds_count" in e2e_average

    scheduler_exprs = {
        target["legendFormat"]: target["expr"]
        for target in panels["Scheduler State"]["targets"]
    }
    assert scheduler_exprs["Num Running"].startswith("sum(")
    assert scheduler_exprs["Num Waiting"].startswith("sum(")

    cache_usage_expr = panels["Cache Utilization"]["targets"][0]["expr"]
    assert cache_usage_expr.startswith("avg(")

    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            expr = target.get("expr", "")
            if "vllm:" in expr:
                assert 'engine=~"$engine"' in expr


def test_grafana_dashboards_use_isolated_vllm_ucm_identity():
    expected = {
        "grafana_connector.json": (
            "vLLM - UCM Connector (vLLM Metrics)",
            "ucm-vllm-connector-overview",
        ),
        "grafana_store.json": (
            "vLLM - UCM Store (vLLM Metrics)",
            "ucm-vllm-pipeline-store",
        ),
        "grafana_vllm.json": (
            "vLLM (UCM Metrics)",
            "ucm-vllm-overview",
        ),
    }
    old_uids = {
        "ucm-connector-overview",
        "ucm-layerwise",
        "ucm-pipeline-store",
        "vllm-overview",
    }

    for filename, (title, uid) in expected.items():
        dashboard = json.loads(
            (REPO_ROOT / "examples" / "metrics" / filename).read_text(encoding="utf-8")
        )

        assert dashboard["title"] == title
        assert dashboard["uid"] == uid
        assert dashboard["id"] is None
        assert dashboard["uid"] not in old_uids
        assert GRAFANA_VLLM_UCM_TAG in dashboard["tags"]
        assert "ucm" not in dashboard["tags"]
        assert "(tag: ucm)" not in dashboard.get("description", "")
        if "other UCM dashboards" in dashboard.get("description", ""):
            assert f"(tag: {GRAFANA_VLLM_UCM_TAG})" in dashboard["description"]
        for link in dashboard.get("links", []):
            if link.get("type") == "dashboards":
                assert link["title"] == "Other UCM vLLM metrics dashboards"
                assert link["tags"] == [GRAFANA_VLLM_UCM_TAG]


def test_vllm_dashboard_removes_summary_stats_and_adds_health_group():
    metrics_dir = REPO_ROOT / "examples" / "metrics"
    dashboard = json.loads(
        (metrics_dir / "grafana_vllm.json").read_text(encoding="utf-8")
    )
    variables = {item["name"]: item for item in dashboard["templating"]["list"]}
    worker_rank = variables["worker_rank"]
    assert worker_rank["includeAll"] is True
    assert worker_rank["allValue"] == ".*"
    assert 'instance="$instance"' in worker_rank["definition"]
    assert 'engine=~"$engine"' in worker_rank["definition"]
    panel_list = dashboard["panels"]
    titles = [panel["title"] for panel in panel_list]
    panels = {panel["title"]: panel for panel in dashboard["panels"]}

    assert {
        "Total Input Tokens",
        "Total Output Tokens",
        "Prefix Cache Query Tokens",
        "GPU/HBM Prefix Hit Tokens",
        "UCM Prefix Hit Tokens",
    }.isdisjoint(titles)
    assert panels["Prefix Cache Query Breakdown"]["gridPos"]["y"] == 0
    health_row = panels["Store Health Metrics"]
    assert health_row["type"] == "row"
    assert health_row["collapsed"] is False
    assert panel_list[-5] is health_row

    pie = panels["Store Health"]
    assert pie["type"] == "piechart"
    assert (
        "(1（Scheduler 个数）+ tp_size（Worker 个数）) × dp_size" in pie["description"]
    )
    assert {target["legendFormat"] for target in pie["targets"]} == {
        "Healthy",
        "Unhealthy",
    }
    for target in pie["targets"]:
        assert "and on(job, instance)" not in target["expr"]
        assert "up{" not in target["expr"]
        assert "or vector(0)" in target["expr"]
    details = panels["Store Health Details"]
    assert details["type"] == "table"
    assert (
        "(1（Scheduler 个数）+ tp_size（Worker 个数）) × dp_size"
        in details["description"]
    )
    detail_expr = "\n".join(target["expr"] for target in details["targets"])
    assert '"Posix"' in detail_expr
    assert '"Mooncake"' in detail_expr
    assert '"Total"' not in detail_expr
    assert "and on(job, instance)" not in detail_expr
    assert "up{" not in detail_expr
    assert "or vector(0)" not in detail_expr
    assert any(item["id"] == "groupingToMatrix" for item in details["transformations"])

    trend = panels["Healthy and Unhealthy Store Count"]
    assert {target["legendFormat"] for target in trend["targets"]} == {
        "Healthy",
        "Unhealthy",
    }
    for target in trend["targets"]:
        assert "and on(job, instance)" not in target["expr"]
        assert "up{" not in target["expr"]
        assert "or vector(0)" not in target["expr"]
    assert trend["fieldConfig"]["defaults"]["custom"]["spanNulls"] is True
    probes = panels["Store Health Probes"]
    assert probes["gridPos"] == {"h": 8, "w": 24, "x": 0, "y": 81}
    assert {target["legendFormat"] for target in probes["targets"]} == {
        "Posix Healthy",
        "Posix Unhealthy",
        "Mooncake Healthy",
        "Mooncake Unhealthy",
    }
    defaults = probes["fieldConfig"]["defaults"]
    assert defaults["custom"]["spanNulls"] is True
    assert defaults["unit"] == "short"
    for target in probes["targets"]:
        assert "sum(increase(" in target["expr"]
        assert "[$__rate_interval]" in target["expr"]
        assert "sum(rate(" not in target["expr"]


def test_ucm_dashboards_use_engine_and_worker_rank_filters():
    for filename in GRAFANA_UCM_DASHBOARDS:
        dashboard_text = (REPO_ROOT / "examples" / "metrics" / filename).read_text(
            encoding="utf-8"
        )
        dashboard = json.loads(dashboard_text)
        variables = {item["name"]: item for item in dashboard["templating"]["list"]}
        variable_names = [item["name"] for item in dashboard["templating"]["list"]]

        assert variable_names.index("perWorker") < variable_names.index("engine")
        assert variables["perWorker"]["current"]["text"] == "Aggregated"
        assert variables["perWorker"]["current"]["value"] == "model_name"
        assert variables["perWorker"]["options"] == [
            {
                "selected": True,
                "text": "Aggregated",
                "value": "model_name",
            },
            {
                "selected": False,
                "text": "Per Worker",
                "value": "model_name, engine, worker_rank",
            },
        ]
        assert "${perWorker:raw}" in dashboard_text
        assert variables["engine"]["includeAll"] is True
        assert variables["engine"]["allValue"] == ".*"
        assert "label_values" in variables["engine"]["definition"]
        assert "engine" in variables["engine"]["definition"]
        assert variables["worker_rank"]["includeAll"] is True
        assert variables["worker_rank"]["allValue"] == ".*"
        assert 'engine=~"$engine"' in variables["worker_rank"]["definition"]

        exprs = [
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
            if "expr" in target
        ]
        legends = [
            target["legendFormat"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
            if "legendFormat" in target and "ucm:" in target.get("expr", "")
        ]
        assert legends
        for legend in legends:
            if legend == "{{le}}":
                continue
            if filename == "grafana_connector.json" and legend in {
                "{{failure_type}}",
                "failures",
            }:
                continue
            assert "engine={{engine}}" not in legend
            assert "worker={{worker_rank}}" not in legend
            assert "Aggregated" not in legend
            assert "${perWorker:text}" not in legend
            assert "{{engine}}" in legend
            assert "{{worker_rank}}" in legend

        for expr in exprs:
            if "ucm:" not in expr:
                continue
            assert 'engine=~"$engine"' in expr
            assert 'worker_rank=~"$worker_rank"' in expr
            failure_aggregate = (
                filename == "grafana_connector.json"
                and "(errors|failure_events)_total" in expr
            )
            if "sum by (" in expr and not failure_aggregate:
                assert (
                    "sum by (${perWorker:raw})" in expr
                    or "sum by (le, ${perWorker:raw})" in expr
                    or "sum by (le)" in expr
                )


def test_layerwise_wait_for_save_records_completion_start():
    source = (
        REPO_ROOT / "ucm" / "integration" / "vllm" / "ucm_connector.py"
    ).read_text(encoding="utf-8")

    assert "wait_for_save_start_ms = time.perf_counter() * 1000" in source
    assert "pending_dump_task.wait_for_save_start_ms = wait_for_save_start_ms" in source


@pytest.fixture(params=[0, 30], ids=["pp-first", "pp-later"])
def layerwise_connector(request):
    _reset_fakes()
    connector = object.__new__(UCMLayerWiseConnector)
    connector._vllm_config = SimpleNamespace(speculative_config=None)
    connector._is_pp = True
    connector.first_layer_id = request.param
    connector.layer_ids = [request.param, request.param + 1]
    connector.layer_name_to_id = {
        f"layer.{layer_id}": layer_id for layer_id in connector.layer_ids
    }
    connector.load_tasks = defaultdict(dict)
    connector.request_data = []
    connector._failure_req_ids = set()
    connector._dumped_layer_ids = set()
    connector._layerwise_load_start_by_layer = {}
    connector._layerwise_layer_load_duration_sum_ms = 0.0
    connector._layerwise_layer_load_wait_duration_sum_ms = 0.0
    connector._layerwise_load_bytes = 0
    connector._layerwise_save_bytes = 0
    connector.need_load = False
    connector.cp_world_size = 1
    connector.tp_rank = 0
    connector.tp_size = 8
    connector.is_mla = True
    connector.store = object()
    connector.kv_cache_layout = SimpleNamespace(
        shard_size=64, extract_block_addrs=lambda *args, **kwargs: [[101], [102]]
    )
    connector._rank_consistency = SimpleNamespace(
        submit_load=Mock(side_effect=lambda *args, **kwargs: object()), wait_load=Mock()
    )
    connector._connector_worker_meta = SimpleNamespace(mark_failed=Mock())
    connector._record_load_error = Mock()
    connector._pending_dump_tasks = []
    connector._poll_pending_dump_tasks = Mock()
    connector._async_dump_req_ids = set()
    return connector


@pytest.mark.parametrize("fail_load", [False, True])
def test_layerwise_decode_hooks_do_not_reuse_previous_batch_loads(
    layerwise_connector, fail_load
):
    connector = layerwise_connector
    connector.bind_connector_metadata(
        SimpleNamespace(
            request_meta={
                "prefix": RequestDispatchMeta(
                    load_block_ids=([b"a"], [1]), dump_block_ids=([], [])
                )
            }
        )
    )
    if fail_load:
        connector._rank_consistency.wait_load.side_effect = RuntimeError("load failed")
    connector.start_load_kv(None)
    for layer_name in connector.layer_name_to_id:
        connector.wait_for_layer_load(layer_name)
    connector.wait_for_save()
    connector.clear_connector_metadata()
    submit_count = connector._rank_consistency.submit_load.call_count
    wait_count = connector._rank_consistency.wait_load.call_count

    # has_sync_kv_loads=False: bind -> forward hooks -> start_load_kv.
    connector.bind_connector_metadata(
        SimpleNamespace(
            request_meta={
                "decode": RequestDispatchMeta(
                    load_block_ids=([], []), dump_block_ids=([], [])
                )
            }
        )
    )
    for layer_name in connector.layer_name_to_id:
        connector.wait_for_layer_load(layer_name)
    connector.start_load_kv(None)

    assert connector._rank_consistency.submit_load.call_count == submit_count
    assert connector._rank_consistency.wait_load.call_count == wait_count
    assert not connector.load_tasks
    assert not connector.need_load


def test_layerwise_repeated_hook_does_not_replace_next_layer_task(layerwise_connector):
    connector = layerwise_connector
    connector.bind_connector_metadata(
        SimpleNamespace(
            request_meta={
                "prefix": RequestDispatchMeta(
                    load_block_ids=([b"a"], [1]), dump_block_ids=([], [])
                )
            }
        )
    )
    connector.start_load_kv(None)
    first, second = connector.layer_name_to_id
    connector.wait_for_layer_load(first)
    connector.wait_for_layer_load(first)
    connector.wait_for_layer_load(second)
    assert connector._rank_consistency.submit_load.call_count == 2
    assert connector._rank_consistency.wait_load.call_count == 2
    assert not connector.load_tasks


def test_layerwise_deferred_start_preserves_saves_and_resets_each_batch(
    layerwise_connector,
):
    connector = layerwise_connector

    def submit_dump(*args):
        connector._layerwise_save_bytes += 64
        return True

    connector._submit_layerwise_dump_task = Mock(side_effect=submit_dump)
    for request_id in ("first", "second"):
        connector.bind_connector_metadata(
            SimpleNamespace(
                request_meta={
                    request_id: RequestDispatchMeta(
                        load_block_ids=([], []), dump_block_ids=([b"a"], [1])
                    )
                }
            )
        )
        # Saves happen during forward, before the deferred load start.
        for layer_name in connector.layer_name_to_id:
            connector.save_kv_layer(layer_name, None, None)
            connector.save_kv_layer(layer_name, None, None)
        connector.start_load_kv(None)
        # A deferred draft forward may revisit layers after start_load_kv.
        for layer_name in connector.layer_name_to_id:
            connector.save_kv_layer(layer_name, None, None)
        connector.wait_for_save()
        connector.clear_connector_metadata()

    assert connector._submit_layerwise_dump_task.call_count == 4
    assert fake_ucmmetrics.updated == [
        {"save_bytes_total": 128},
        {"save_bytes_total": 128},
    ]


@pytest.mark.parametrize("use_decode_offload", [True, False])
def test_layerwise_decode_offload_dumps_layers_skipped_by_hooks(
    layerwise_connector, use_decode_offload
):
    connector = layerwise_connector
    connector.use_decode_offload = use_decode_offload
    connector._submit_layerwise_dump_task = Mock(return_value=True)
    connector.bind_connector_metadata(
        SimpleNamespace(
            request_meta={
                "decode": RequestDispatchMeta(
                    load_block_ids=([], []), dump_block_ids=([b"a"], [1])
                ),
                "idle": RequestDispatchMeta(
                    load_block_ids=([], []), dump_block_ids=([], [])
                ),
            }
        )
    )
    first, second = connector.layer_name_to_id

    # Only the first layer runs its hook; the second one is skipped.
    connector.save_kv_layer(first, None, None)
    connector.wait_for_save()

    dumped_layer_ids = [
        call.args[0] for call in connector._submit_layerwise_dump_task.call_args_list
    ]
    expected_layer_ids = [connector.layer_name_to_id[first]]
    if use_decode_offload:
        expected_layer_ids.append(connector.layer_name_to_id[second])
    assert dumped_layer_ids == expected_layer_ids


def test_layerwise_records_per_layer_load_duration_and_batch_sum():
    _reset_fakes()
    connector = object.__new__(UCMLayerWiseConnector)
    connector._connector_metadata = object()
    connector.need_load = True
    metadata = SimpleNamespace(
        request_meta={
            "req-1": SimpleNamespace(
                load_block_ids=([b"a", b"b"], [1, 2]),
                dump_block_ids=([], []),
            )
        }
    )
    connector._get_connector_metadata = lambda: metadata
    connector.layer_name_to_id = {"layer.0": 0}
    connector.layer_ids = {0}
    connector.load_tasks = {0: {"req-1": object()}}
    connector._rank_consistency = SimpleNamespace(wait_load=lambda task: None)
    connector.kv_cache_layout = SimpleNamespace(shard_size=64)
    connector._failure_req_ids = set()
    connector._layerwise_load_start_by_layer = {0: 1.0}
    connector._layerwise_layer_load_duration_sum_ms = 0.0
    connector._layerwise_layer_load_wait_duration_sum_ms = 0.0
    connector._layerwise_load_bytes = 0

    times = iter([1.01, 1.03])
    original_perf_counter = ucm_connector_module.time.perf_counter
    ucm_connector_module.time.perf_counter = lambda: next(times)
    try:
        connector.wait_for_layer_load("layer.0")
    finally:
        ucm_connector_module.time.perf_counter = original_perf_counter

    assert fake_ucmmetrics.updated == [
        {
            "layerwise_batch_load_duration_sum_ms": pytest.approx(30.0),
            "layerwise_batch_load_wait_duration_sum_ms": pytest.approx(20.0),
            "load_bytes_total": 128,
        },
    ]
    assert connector._layerwise_load_start_by_layer == {}
    assert connector._layerwise_layer_load_duration_sum_ms == 0.0
    assert connector._layerwise_layer_load_wait_duration_sum_ms == 0.0
    assert connector._layerwise_load_bytes == 0


def test_layerwise_records_save_bytes_once():
    _reset_fakes()
    connector = object.__new__(UCMLayerWiseConnector)
    connector._vllm_config = SimpleNamespace(speculative_config=None)
    connector._pending_dump_tasks = []
    connector._poll_pending_dump_tasks = lambda: None
    connector._layerwise_save_bytes = 512
    connector._connector_metadata = None
    connector.dump_total_ptrs = object()

    connector.wait_for_save()
    connector.wait_for_save()

    assert fake_ucmmetrics.updated == [{"save_bytes_total": 512}]
    assert connector._layerwise_save_bytes == 0
    assert connector.dump_total_ptrs is None


def test_hybrid_layerwise_records_load_bytes_once():
    _reset_fakes()
    from ucm.integration.vllm.hla_connector import (
        UCMHybridLinearAttentionLayerWiseConnector,
    )

    connector = object.__new__(UCMHybridLinearAttentionLayerWiseConnector)
    connector._load_bytes_total = 768
    connector._load_bytes_recorded = False

    connector._record_load_bytes()
    connector._record_load_bytes()

    assert fake_ucmmetrics.updated == [{"load_bytes_total": 768}]


def test_hybrid_layerwise_records_save_bytes_once():
    _reset_fakes()
    from ucm.integration.vllm.hla_connector import (
        UCMHybridLinearAttentionLayerWiseConnector,
    )

    connector = object.__new__(UCMHybridLinearAttentionLayerWiseConnector)
    connector.is_save = True
    connector.need_load = False
    connector._dump_plan = None
    connector._dump_tasks = []
    connector._dumped_layers = set()
    connector._dumped_group_slots = set()
    connector._submitted_group_slots = set()
    connector._waited_group_slots = set()
    connector._load_bytes_total = 0
    connector._load_bytes_recorded = False
    connector._connector_metadata = None
    connector._save_bytes_total = 896
    connector._rank_consistency = SimpleNamespace(finish_dump=lambda request_ids: None)
    connector.enable_event_sync = False

    connector.wait_for_save()
    connector.wait_for_save()

    assert fake_ucmmetrics.updated == [{"save_bytes_total": 896}]
    assert connector._save_bytes_total == 0
    assert connector.is_save is False


def _create_metrics_test_store(monkeypatch, kind, launch_config, store_config):
    from ucm.integration.vllm.hla_connector import (
        UCMHybridLinearAttentionConnector,
        UCMHybridLinearAttentionLayerWiseConnector,
    )
    from ucm.integration.vllm.hma_connector import UCMFAWAConnector

    connector_class = {
        "direct": UCMDirectConnector,
        "hma": UCMFAWAConnector,
        "hla": UCMHybridLinearAttentionConnector,
        "hla_layerwise": UCMHybridLinearAttentionLayerWiseConnector,
    }[kind]
    connector = object.__new__(connector_class)
    connector.launch_config = launch_config
    original_launch = copy.deepcopy(launch_config)
    connector.connector_configs = [
        {"ucm_connector_name": "test-store", "ucm_connector_config": store_config}
    ]
    original = copy.deepcopy(connector.connector_configs)
    connector.is_mla = False
    connector.unique_id = "metrics-switch-test"
    connector._role = KVConnectorRole.SCHEDULER
    # A non-owner scheduler does not need a GPU layout or shared-memory setup.
    connector._vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=1, tensor_parallel_size=1)
    )
    calls = []

    def create_connector(name, config, module_path):
        calls.append((name, config, module_path))
        return config

    monkeypatch.setattr(
        ucm_connector_module.UcmConnectorFactoryV1,
        "create_connector",
        create_connector,
        raising=False,
    )
    if kind != "hma":
        config = connector._create_store(None)
    else:
        connector.file_size = {"FA": 4096}
        config = connector._create_store("FA", "fa", None)
    assert calls == [("test-store", config, None)]
    assert connector.connector_configs == original
    assert connector.launch_config == original_launch
    return config


@pytest.mark.parametrize("kind", ["direct", "hma", "hla", "hla_layerwise"])
@pytest.mark.parametrize("pipeline", ["ASU", "Cache|Empty"])
@pytest.mark.parametrize("launch_enabled", [None, False, True])
@pytest.mark.parametrize("store_enabled", [None, False, True])
def test_store_metrics_switch_is_passed_through(
    monkeypatch, kind, pipeline, launch_enabled, store_enabled
):
    launch_config = {} if launch_enabled is None else {"enable_metrics": launch_enabled}
    store_config = {"store_pipeline": pipeline}
    if store_enabled is not None:
        store_config["enable_metrics"] = store_enabled
    config = _create_metrics_test_store(monkeypatch, kind, launch_config, store_config)
    if store_enabled is None:
        assert "enable_metrics" not in config
    else:
        assert config["enable_metrics"] is store_enabled


@pytest.mark.parametrize("kind", ["direct", "hma", "hla", "hla_layerwise"])
@pytest.mark.parametrize("pipeline", ["ASU", "Cache|Empty"])
@pytest.mark.parametrize("store_enabled", [False, True])
@pytest.mark.parametrize(
    "source, consumers, expected_setup",
    [
        pytest.param("default", None, True, id="builtin-defaults"),
        pytest.param("inline", None, True, id="consumers-omitted"),
        pytest.param("inline", {}, False, id="empty-consumers"),
        pytest.param(
            "inline",
            {"multiproc": False, "vllm_connector": False},
            False,
            id="both-off",
        ),
        pytest.param(
            "inline",
            {"multiproc": True, "vllm_connector": False},
            True,
            id="multiproc-only",
        ),
        pytest.param(
            "inline", {"multiproc": False, "vllm_connector": True}, True, id="vllm-only"
        ),
        pytest.param(
            "inline", {"multiproc": True, "vllm_connector": True}, True, id="both-on"
        ),
        pytest.param(
            "inline", {"multiproc": False}, False, id="omitted-consumer-is-off"
        ),
        pytest.param(
            "inline",
            {"multiproc": "false", "vllm_connector": "false"},
            False,
            id="string-false",
        ),
        pytest.param(
            "inline",
            {"multiproc": "true", "vllm_connector": "false"},
            True,
            id="string-true",
        ),
        pytest.param("empty-inline", None, False, id="empty-inline-config"),
        pytest.param("missing-file", None, False, id="missing-file"),
        pytest.param("invalid-file", None, False, id="invalid-yaml"),
        pytest.param("empty-file", None, False, id="empty-file"),
        pytest.param(
            "file",
            {"multiproc": False, "vllm_connector": False},
            False,
            id="file-both-off",
        ),
        pytest.param(
            "file",
            {"multiproc": True, "vllm_connector": False},
            True,
            id="file-multiproc-only",
        ),
    ],
)
def test_store_metrics_switch_is_independent_of_outer_setup(
    monkeypatch,
    tmp_path,
    kind,
    pipeline,
    store_enabled,
    source,
    consumers,
    expected_setup,
):
    _reset_fakes()
    launch_config = {"enable_metrics": True}
    effective_config = _metrics_config()
    if consumers is None:
        effective_config.pop("consumers")
    else:
        effective_config["consumers"] = consumers
    if source == "inline":
        launch_config["metrics_config"] = effective_config
    elif source == "empty-inline":
        launch_config["metrics_config"] = {}
    elif source != "default":
        path = tmp_path / "metrics.yaml"
        launch_config["metrics_config_path"] = str(path)
        if source != "missing-file":
            content = {"empty-file": "", "invalid-file": "counter: ["}.get(
                source, json.dumps(effective_config)
            )
            path.write_text(content, encoding="utf-8")

    setup_configs = []

    def record_setup(config):
        setup_configs.append(copy.deepcopy(config))
        return setup_ucm_metrics(config)

    monkeypatch.setattr(ucm_connector_module, "setup_ucm_metrics", record_setup)
    monkeypatch.setattr(
        ucm_connector_module, "get_metrics_dispatcher", lambda config: object()
    )
    monkeypatch.setattr(
        ucm_connector_module, "PrometheusStatsLogger", lambda *args: object()
    )
    outer = object.__new__(UCMConnector)
    outer.launch_config = launch_config
    outer.engine_id = "metrics-gate-test"
    vllm_config = _vllm_config(launch_config=launch_config)
    vllm_config.model_config = SimpleNamespace(served_model_name="test-model")
    outer._setup_ucm_metrics(vllm_config, KVConnectorRole.SCHEDULER)

    assert len(setup_configs) == int(expected_setup)
    assert fake_ucmmetrics.setup_calls == int(expected_setup)
    assert (outer._metrics_dispatcher is not None) is expected_setup
    config = _create_metrics_test_store(
        monkeypatch,
        kind,
        launch_config,
        {"store_pipeline": pipeline, "enable_metrics": store_enabled},
    )
    assert config["enable_metrics"] is store_enabled
    # Store creation leaves the switch untouched; the outer connector owns setup.
    assert len(setup_configs) == int(expected_setup)
    assert fake_ucmmetrics.setup_calls == int(expected_setup)


@pytest.mark.parametrize("kind", ["direct", "hma", "hla", "hla_layerwise"])
def test_disabled_consumers_preserve_store_metrics_switch(monkeypatch, kind):
    config = _create_metrics_test_store(
        monkeypatch,
        kind,
        {
            "metrics_config": {
                "consumers": {"multiproc": False, "vllm_connector": False}
            }
        },
        {"store_pipeline": "Cache|Empty", "enable_metrics": True},
    )
    assert config["enable_metrics"] is True


def test_sparse_utils_annotations_resolve_with_torch_stub():
    from ucm.sparse.utils import align_to_256bytes, get_type_size

    # Also evaluate lazy annotations on Python 3.14, so local runs catch missing
    # stub attributes that fail at import time on the CI's Python 3.12.
    for function in (get_type_size, align_to_256bytes):
        assert get_type_hints(function)["return"] is int


class RecordingEventDevice:
    """NPU device stub tracking event create/destroy and synchronize calls."""

    def __init__(self):
        self.created = []
        self.destroyed = []
        self.syncs = 0
        self._next_handle = 100

    def synchronize(self):
        self.syncs += 1

    def get_event_handle(self):
        self._next_handle += 1
        self.created.append(self._next_handle)
        return self._next_handle

    def destroy_event_handle(self, event_handle):
        self.destroyed.append(event_handle)


def _async_fawa_worker(has_window=True, load_async=True):
    from ucm.integration.vllm.hma_connector import (
        FAWARequestDispatchMeta,
        UCMFAWAConnector,
        UCMFAWAConnectorMetadata,
    )
    from ucm.integration.vllm.rank_consistency import RankConsistencyManager

    connector = object.__new__(UCMFAWAConnector)
    connector.is_v41_layout = True
    connector.is_mla = False
    connector.enable_event_sync = True
    connector.device = RecordingEventDevice()
    connector.fa_store = SimpleNamespace(
        check=Mock(return_value=False),
        wait=Mock(),
        load_data=Mock(return_value=object()),
    )
    connector.wa_store = (
        SimpleNamespace(
            check=Mock(return_value=False),
            wait=Mock(),
            load_data=Mock(return_value=object()),
        )
        if has_window
        else None
    )
    connector.window_group_ids = [1] if has_window else []
    connector.file_size = {"FA": 100, "WA": 40}
    connector._pending_fawa_loads = {}
    connector._async_load_event_refs = {}
    connector._failed_fawa_loads = set()
    connector._async_dump_req_ids = set()
    connector._async_load_timeout_s = 30
    connector._finished_async_load_req_ids = set()
    connector._invalid_block_ids = set()
    connector._connector_worker_meta = SimpleNamespace(
        mark_failed=Mock(), completed_dump_batches={}
    )
    connector._reap_dump_batches = Mock()
    connector._dump_batches = []
    connector._finished_dumping_req_ids = set()
    connector._extract_fa_ptr = Mock(return_value=[])
    connector._extract_wa_ptr = Mock(return_value=[])
    # IDs deliberately overlap between groups: they cannot identify failures.
    connector._connector_metadata = UCMFAWAConnectorMetadata(
        {
            "req": FAWARequestDispatchMeta(
                load_keys=[b"a", b"b"],
                load_hash_end=2,
                load_vllm_block_ids=([10, 11], [10]) if has_window else ([10, 11],),
                load_async=load_async,
            )
        }
    )
    connector._rank_consistency = RankConsistencyManager(
        is_scheduler=False, use_consistency_manager=True
    )
    connector._rank_consistency.finish_dump = Mock()
    return connector


@pytest.mark.parametrize("has_window", [False, True])
@pytest.mark.parametrize("failure", [None, "submit", "wait", "both_wait"])
def test_fawa_async_load_drains_before_releasing_cancelled_request(has_window, failure):
    _reset_fakes()
    connector = _async_fawa_worker(has_window)
    failing_store = connector.wa_store if has_window else connector.fa_store
    if failure == "submit":
        failing_store.load_data.side_effect = RuntimeError("submit failed")
    connector.start_load_kv(None)
    submitted = [
        store
        for store in (connector.fa_store, connector.wa_store)
        if store is not None and store.load_data.side_effect is None
    ]
    if submitted:
        calls = connector.fa_store.load_data.call_count
        connector.start_load_kv(None)
        assert connector.fa_store.load_data.call_count == calls
        assert connector.get_transfer_results({"req"}) == KVConnectorTransferResults()
        assert not connector._failed_fawa_loads
        connector._connector_worker_meta.mark_failed.assert_not_called()
        for index, store in enumerate(submitted):
            store.check.return_value = True
            if failure == "both_wait" or (failure == "wait" and store is failing_store):
                store.wait.side_effect = RuntimeError("wait failed")
            if index < len(submitted) - 1:
                assert (
                    connector.get_transfer_results(set())
                    == KVConnectorTransferResults()
                )
                assert not connector._failed_fawa_loads
                connector._connector_worker_meta.mark_failed.assert_not_called()

    # Completion survives replacement of the dispatch step's metadata.
    connector.clear_connector_metadata()
    assert connector.get_transfer_results({"req"}) == KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"} if failure else set()
    )
    assert connector.get_transfer_results(set()) == KVConnectorTransferResults()
    assert not connector._pending_fawa_loads
    assert not connector._rank_consistency._load_task_contexts
    assert connector.get_block_ids_with_load_errors() == set()
    if failure:
        connector._connector_worker_meta.mark_failed.assert_called_once_with("req")
        assert not any("load_bytes_total" in stats for stats in fake_ucmmetrics.updated)
    else:
        connector._connector_worker_meta.mark_failed.assert_not_called()
        assert fake_ucmmetrics.updated == [
            {"load_bytes_total": 240 if has_window else 200}
        ]


@pytest.mark.parametrize("shutdown", [False, True])
def test_fawa_async_load_events_outlive_start_load_kv(shutdown):
    """Async task events must survive until each store wait drains."""
    connector = _async_fawa_worker(has_window=True)
    connector.start_load_kv(None)

    # Waits still pending: nothing released, one shared event per request.
    assert connector.device.destroyed == []
    assert len(connector.device.created) == 1
    pending = connector._pending_fawa_loads["req"]
    assert pending.event_handle == connector.device.created[0]

    # One wait drains: the request's event stays for the other task.
    connector.fa_store.check.return_value = True
    assert connector.get_finished(set()) == (None, None)
    assert connector.device.destroyed == []

    # The last wait drains: the request's event is released exactly once.
    if shutdown:
        prior_checks = connector.wa_store.check.call_count
        connector.shutdown()
        assert connector.wa_store.check.call_count == prior_checks
    else:
        connector.wa_store.check.return_value = True
        assert connector.get_finished(set()) == (None, {"req"})
    connector.fa_store.wait.assert_called_once()
    connector.wa_store.wait.assert_called_once()
    assert connector.device.destroyed == connector.device.created
    assert not connector._pending_fawa_loads


def test_fawa_shares_pre_forward_event_until_last_request_drains():
    connector = _async_fawa_worker()
    metadata = connector._get_connector_metadata()
    metadata.request_meta["second"] = copy.copy(metadata.request_meta["req"])
    stores = (connector.fa_store, connector.wa_store)
    done = set()
    for store in stores:
        store.load_data.side_effect = lambda *args, **kwargs: object()
        store.check.side_effect = lambda task: task in done

    connector.bind_connector_metadata(metadata)
    assert len(connector.device.created) == 1
    handle = connector.device.created[0]
    for store in stores:
        store.load_data.assert_not_called()

    connector.start_load_kv(None)
    connector.clear_connector_metadata()
    for store in stores:
        assert [
            call.kwargs["prerequisite_handle"]
            for call in store.load_data.call_args_list
        ] == [handle, handle]
    assert connector.device.created == [handle]
    assert connector.device.destroyed == []

    done.update(load.task for load in connector._pending_fawa_loads["req"].tasks)
    assert connector.get_finished(set()) == (None, {"req"})
    assert connector.device.destroyed == []

    connector.shutdown()
    assert connector.device.destroyed == [handle]
    assert connector._async_load_event_refs == {}


def test_fawa_releases_pre_forward_event_without_submitting():
    connector = _async_fawa_worker()
    connector.bind_connector_metadata(connector._get_connector_metadata())
    assert len(connector.device.created) == 1

    connector.clear_connector_metadata()
    connector.shutdown()
    assert connector.device.destroyed == connector.device.created
    assert connector._async_load_event_refs == {}


def test_fawa_async_load_event_released_when_wait_fails():
    connector = _async_fawa_worker(has_window=False)
    connector.start_load_kv(None)
    assert connector.device.destroyed == []
    connector.fa_store.check.return_value = True
    connector.fa_store.wait.side_effect = RuntimeError("DMA failed")
    result = connector.get_transfer_results(set())
    assert result.failed_recving == {"req"}
    assert connector.device.destroyed == connector.device.created


def test_fawa_async_load_event_released_when_submit_fails():
    connector = _async_fawa_worker(has_window=True)
    connector.fa_store.load_data.side_effect = RuntimeError("submit failed")
    connector.start_load_kv(None)
    # Never submitted: the owned event is released immediately.
    assert connector.device.destroyed == connector.device.created
    assert len(connector.device.created) == 1
    assert connector._failed_fawa_loads == {"req"}


def test_fawa_sync_load_event_released_after_wait():
    """Sync loads share one step event: passed to the stores, destroyed after the wait."""
    _reset_fakes()
    connector = _async_fawa_worker(has_window=True, load_async=False)
    connector.start_load_kv(None)

    # One shared event reached both stores as the prerequisite handle.
    assert len(connector.device.created) == 1
    handle = connector.device.created[0]
    fa_kwargs = connector.fa_store.load_data.call_args.kwargs
    wa_kwargs = connector.wa_store.load_data.call_args.kwargs
    assert fa_kwargs["prerequisite_handle"] == handle
    assert wa_kwargs["prerequisite_handle"] == handle

    # Drained inside the call: the shared event is destroyed exactly once.
    assert connector.device.destroyed == [handle]
    assert not connector._pending_fawa_loads


def test_fawa_waits_on_expired_tasks_and_keeps_hbm_until_both_tasks_drain(monkeypatch):
    connector = _async_fawa_worker()
    now = 100.0
    monkeypatch.setattr(ucm_connector_module.time, "monotonic", lambda: now)

    def wait(task):
        assert not connector.device.destroyed
        connector._connector_worker_meta.mark_failed.assert_not_called()
        raise TimeoutError("Store timeout after draining")

    connector.fa_store.wait.side_effect = wait
    connector.wa_store.wait.side_effect = wait
    connector.start_load_kv(None)
    connector._pending_fawa_loads["req"].tasks[1].submitted_at = 101.0

    now = 129.0
    assert connector.get_transfer_results({"req"}) == KVConnectorTransferResults()
    connector.fa_store.wait.assert_not_called()
    connector.wa_store.wait.assert_not_called()

    now = 130.0
    assert connector.get_transfer_results({"req"}) == KVConnectorTransferResults()
    connector.fa_store.wait.assert_called_once()
    connector.wa_store.wait.assert_not_called()
    assert not connector.device.destroyed
    assert connector.get_block_ids_with_load_errors() == set()

    now = 131.0
    assert connector.get_transfer_results({"req"}) == KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    connector.wa_store.wait.assert_called_once()
    assert connector.device.destroyed == connector.device.created
    assert not connector._rank_consistency._load_task_contexts


def test_fawa_legacy_protocol_fails_closed_only_after_io_drains(monkeypatch):
    import ucm.integration.vllm.hma_connector as hma

    monkeypatch.setattr(hma, "KVConnectorTransferResults", None)
    connector = _async_fawa_worker()
    connector.start_load_kv(None)
    connector.fa_store.check.return_value = True
    connector.fa_store.wait.side_effect = RuntimeError("FA failed")
    assert connector.get_finished({"req"}) == (None, None)
    connector.wa_store.check.return_value = True
    with pytest.raises(
        RuntimeError, match="lacks KVConnectorTransferResults.failed_recving"
    ):
        connector.get_finished({"req"})
    assert not connector._pending_fawa_loads
    assert connector.get_block_ids_with_load_errors() == set()


def test_fawa_legacy_protocol_still_reports_successful_async_completion(monkeypatch):
    import ucm.integration.vllm.hma_connector as hma

    monkeypatch.setattr(hma, "KVConnectorTransferResults", None)
    connector = _async_fawa_worker()
    connector.start_load_kv(None)
    assert connector.get_finished({"req"}) == (None, None)
    connector.fa_store.check.return_value = True
    connector.wa_store.check.return_value = True
    assert connector.get_finished({"req"}) == (None, {"req"})
    assert connector.get_finished(set()) == (None, None)


def test_fawa_wait_not_found_updates_rank_consistency():
    from ucm.store.pipeline.errors import StoreNotFoundError

    connector = _async_fawa_worker(False)
    connector.start_load_kv(None)
    mark_missing = Mock()
    connector._rank_consistency._mark_load_context_missing = mark_missing
    connector.fa_store.check.return_value = True
    connector.fa_store.wait.side_effect = StoreNotFoundError("missing")
    mark_missing.assert_not_called()
    result = connector.get_transfer_results(set())
    assert result.failed_recving == {"req"}
    mark_missing.assert_called_once_with({"req": [b"a", b"b"]})


def test_outer_connector_exposes_failed_recving_after_all_groups_drain():
    worker = _async_fawa_worker()
    outer = object.__new__(UCMConnector)
    outer.connector = worker
    worker.start_load_kv(None)
    worker.fa_store.check.return_value = True
    worker.fa_store.wait.side_effect = RuntimeError("FA failed")
    assert outer.get_transfer_results(set()) == KVConnectorTransferResults()
    worker.wa_store.check.return_value = True
    assert outer.get_transfer_results(set()) == KVConnectorTransferResults(
        finished_recving={"req"}, failed_recving={"req"}
    )
    assert outer.get_block_ids_with_load_errors() == set()
    assert outer.get_transfer_results(set()) == KVConnectorTransferResults()


def test_fawa_records_only_successful_load_task_bytes():
    _reset_fakes()
    from ucm.integration.vllm.hma_connector import FAWALoadTask, UCMFAWAConnector

    class RankConsistency:
        @staticmethod
        def wait_load(task):
            if task == "failed":
                raise RuntimeError("load failed")

    connector = object.__new__(UCMFAWAConnector)
    connector._rank_consistency = RankConsistency()
    connector.file_size = {"FA": 100, "WA": 40}
    failed_requests = []
    connector._handle_load_err = failed_requests.append
    tasks = [
        FAWALoadTask("req-1", "FA", "fa", 2, submitted_at=0.0),
        FAWALoadTask("req-1", "WA", "wa", 1, submitted_at=0.0),
        FAWALoadTask("req-2", "WA", "failed", 1, submitted_at=0.0),
    ]

    connector._wait_all_load_task(tasks)

    assert fake_ucmmetrics.updated == [{"load_bytes_total": 240}]
    assert failed_requests == ["req-2"]


def test_fawa_records_submitted_save_bytes():
    _reset_fakes()
    import numpy as np

    from ucm.integration.vllm.hma_connector import (
        FAWADumpTask,
        UCMFAWAConnector,
        UCMFAWAConnectorMetadata,
    )

    connector = object.__new__(UCMFAWAConnector)
    connector.dump_owner_size = 1
    connector._async_dump_req_ids = set()
    request = SimpleNamespace(
        dump_keys=[b"key"],
        dump_hash_start=0,
        dump_hash_end=1,
        dump_vllm_block_ids=([1],),
    )
    metadata = UCMFAWAConnectorMetadata(request_meta={"req-1": request})
    connector._get_connector_metadata = lambda: metadata
    connector.fa_store = object()
    connector.wa_store = object()
    connector.window_group_ids = [1]
    connector._reap_dump_batches = lambda: None
    connector.dump_owner_size = 1
    connector.dump_owner_rank = 0
    connector.tp_size = 1
    connector.tp_rank = 0
    connector.wa_dump_block_wise = False
    connector._async_dump_req_ids = set()
    connector._dump_batches = []
    connector.file_size = {"FA": 100, "WA": 40}
    connector._extract_fa_ptr = lambda *args: np.zeros((1, 1), dtype=np.uint64)
    connector._extract_wa_ptr = lambda *args: np.zeros((1, 1), dtype=np.uint64)
    connector._get_event_handle = lambda: 7
    connector._submit_dump_task = (
        lambda label, store, keys, ptrs, event_handle, block_ids_by_request: (
            FAWADumpTask(label, store, object(), len(keys), event_handle)
        )
    )
    connector._rank_consistency = SimpleNamespace(wait_dump=lambda task: None)
    connector.device = SimpleNamespace(destroy_event_handle=lambda event_handle: None)

    connector.wait_for_save()

    assert fake_ucmmetrics.updated == [{"save_bytes_total": 140}]


def test_cache_load_h2d_duration_records_stream_synchronize_only():
    source = (REPO_ROOT / "ucm" / "store" / "cache" / "v2" / "load_queue.h").read_text(
        encoding="utf-8"
    )
    synchronize = source.split("Status SynchronizeH2d(", 1)[1].split(
        "void FinishShard(", 1
    )[0]
    start = synchronize.index("const auto startTp = NowTime::Now();")
    sync = synchronize.index("auto s = stream.Synchronize();")
    duration = synchronize.index('NAME_TO_METRIC_ID("cache_h2d_sync_ms")')
    elapsed = synchronize.index("(NowTime::Now() - startTp) * 1e3")
    assert start < sync < duration < elapsed
    assert "cache_h2d_bandwidth_gbps" not in source


def test_cache_store_uses_single_shard_counter_per_operation():
    cache_dir = REPO_ROOT / "ucm" / "store" / "cache" / "v2"
    trans_manager = (cache_dir / "trans_manager.h").read_text(encoding="utf-8")
    load_queue = (cache_dir / "load_queue.h").read_text(encoding="utf-8")
    dump_queue = (cache_dir / "dump_queue.h").read_text(encoding="utf-8")
    buffer_manager = (cache_dir / "buffer_manager.h").read_text(encoding="utf-8")
    source = trans_manager + load_queue + dump_queue + buffer_manager

    assert "cache_load_blocks_total" not in source
    assert "cache_dump_blocks_total" not in source
    assert source.count('NAME_TO_METRIC_ID("cache_load_shards_total")') == 1
    assert source.count('NAME_TO_METRIC_ID("cache_load_wait_shards_total")') == 1
    assert source.count('NAME_TO_METRIC_ID("cache_dump_shards_total")') == 1
    assert 'NAME_TO_METRIC_ID("cache_lookup_hit_blocks_total")' in buffer_manager
    assert 'NAME_TO_METRIC_ID("cache_lookup_miss_blocks_total")' in buffer_manager


def test_cache_dump_d2h_metrics_measure_stream_synchronize():
    source = (REPO_ROOT / "ucm" / "store" / "cache" / "v2" / "dump_queue.h").read_text(
        encoding="utf-8"
    )
    complete = source.split("Status CompleteD2h(", 1)[1].split(
        "Status SubmitBackendDump(", 1
    )[0]
    start = complete.index("const auto startTp = NowTime::Now();")
    sync = complete.index("auto s = stream.Synchronize();")
    duration = complete.index('NAME_TO_METRIC_ID("cache_d2h_duration_ms")')
    ready = complete.index("handle.MarkReady()")
    assert start < sync < duration < ready
    assert "(NowTime::Now() - startTp) * 1e3" in complete
    assert "if (copiedShards > 0)" in complete
    assert 'NAME_TO_METRIC_ID("cache_dump_backend_submit_duration_ms")' not in complete
    assert "cache_d2h_bandwidth_gbps" not in source


def test_h2d_d2h_bandwidth_metrics_are_not_configured_or_recorded():
    metrics_text = (
        REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml"
    ).read_text(encoding="utf-8")
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (
            REPO_ROOT / "ucm" / "store" / "cache" / "v2" / "load_queue.h",
            REPO_ROOT / "ucm" / "store" / "cache" / "v2" / "dump_queue.h",
            REPO_ROOT / "ucm" / "store" / "mooncakestore" / "cc" / "load_queue.cc",
            REPO_ROOT / "ucm" / "store" / "mooncakestore" / "cc" / "dump_queue.cc",
            REPO_ROOT
            / "ucm"
            / "store"
            / "mooncakestore"
            / "cc"
            / "share_load_queue.cc",
        )
    )
    removed_metrics = {
        "cache_h2d_bandwidth_gbps",
        "cache_d2h_bandwidth_gbps",
        "mooncake_h2d_bandwidth_gbps",
        "mooncake_d2h_bandwidth_gbps",
    }

    for metric in removed_metrics:
        assert metric not in metrics_text
        assert metric not in sources


def test_mooncake_store_links_metrics_target_for_metrics_api_includes():
    mooncake_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (REPO_ROOT / "ucm" / "store" / "mooncakestore" / "cc").glob("*.cc")
    )
    cmake_text = (
        REPO_ROOT / "ucm" / "store" / "mooncakestore" / "CMakeLists.txt"
    ).read_text(encoding="utf-8")

    assert '#include "metrics_api.h"' in mooncake_sources
    assert re.search(
        r"target_link_libraries\(\s*mooncakestore\s+PUBLIC[\s\S]*?\bmetrics\b",
        cmake_text,
    )


def test_health_breaker_store_links_metrics_target_for_metrics_api_includes():
    cmake_text = (
        REPO_ROOT / "ucm" / "store" / "pipeline" / "CMakeLists.txt"
    ).read_text(encoding="utf-8")

    assert re.search(
        r"target_link_libraries\(\s*healthbreakerstore\s+PUBLIC[\s\S]*?\bmetrics\b",
        cmake_text,
    )


def test_pipeline_dashboard_orders_cache_bandwidth_rows():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_store.json").read_text(
            encoding="utf-8"
        )
    )
    panels = {panel["title"]: panel for panel in dashboard["panels"]}

    assert panels["Cache Load Queue Status"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 0,
        "y": 25,
    }
    assert panels["Cache Dump Queue Status"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 12,
        "y": 25,
    }
    assert panels["Cache Load Bandwidth (aggregated)"]["gridPos"]["y"] == 33
    assert panels["Cache Dump Bandwidth (aggregated)"]["gridPos"]["y"] == 33
    assert panels["Cache Load Bandwidth (per task)"]["gridPos"]["y"] == 41
    assert panels["Cache Dump Bandwidth (per task)"]["gridPos"]["y"] == 41
    assert "Cache Load H2D Bandwidth (per task)" not in panels
    assert "Cache Dump D2H Bandwidth (per task)" not in panels
    assert panels["Cache Load Shard Metrics"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 0,
        "y": 57,
    }
    assert "Cache Load H2D Submit Cost" not in panels
    assert "Cache Load Backend Wait Duration" not in panels
    assert panels["Cache Dump Wait Compute Duration"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 12,
        "y": 57,
    }
    assert panels["Cache Load H2D Sync Duration"]["gridPos"]["y"] == 65
    assert "Cache Dump D2H Sync Duration" in panels
    assert "Cache Dump D2H Duration" not in panels
    assert panels["Cache Lookup Duration"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 0,
        "y": 81,
    }
    assert panels["Cache Dump Backend Submit Duration"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 12,
        "y": 81,
    }
    assert panels["Cache Dump Backend Wait Duration"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 12,
        "y": 89,
    }
    assert panels["Cache Lookup Backend Duration"]["gridPos"] == {
        "h": 8,
        "w": 12,
        "x": 0,
        "y": 89,
    }


def test_pipeline_dashboard_cache_load_breakdown_uses_backend_submit():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_store.json").read_text(
            encoding="utf-8"
        )
    )
    panel = next(
        panel
        for panel in dashboard["panels"]
        if panel["title"] == "Cache Load Avg Breakdown"
    )
    targets = {
        target["legendFormat"].split(" {{", 1)[0]: target for target in panel["targets"]
    }

    assert set(targets) == {
        "H2D sync",
        "waiting queue wait",
        "backend submit",
        "backend wait",
        "cache ready wait",
        "H2D submit",
        "running queue wait",
    }
    assert "cache_h2d_sync_ms" in targets["H2D sync"]["expr"]
    assert "cache_load_queue_wait_duration_ms" in targets["waiting queue wait"]["expr"]
    assert "cache_load_backend_submit_duration_ms" in targets["backend submit"]["expr"]
    assert "cache_task_total_backend_wait_ms" in targets["backend wait"]["expr"]
    assert "cache_task_total_ready_wait_ms" in targets["cache ready wait"]["expr"]
    assert "cache_task_total_h2d_submit_ms" in targets["H2D submit"]["expr"]
    residual = targets["running queue wait"]["expr"]
    for metric in (
        "cache_load_duration_ms",
        "cache_h2d_sync_ms",
        "cache_load_queue_wait_duration_ms",
        "cache_load_backend_submit_duration_ms",
        "cache_task_total_backend_wait_ms",
        "cache_task_total_ready_wait_ms",
        "cache_task_total_h2d_submit_ms",
    ):
        assert metric in residual
    assert "cache_shard_running_queue_wait_ms" not in residual
    description = panel["description"]
    assert "本面板所有曲线均为**任务级**指标" in description
    assert (
        "`waiting queue wait`：指标 `ucm:cache_load_queue_wait_duration_ms`；"
        in description
    )
    assert (
        "`backend submit`：指标 `ucm:cache_load_backend_submit_duration_ms`；"
        in description
    )
    assert (
        "`backend wait`：指标 `ucm:cache_task_total_backend_wait_ms`；" in description
    )
    assert (
        "`cache ready wait`：指标 `ucm:cache_task_total_ready_wait_ms`；" in description
    )
    assert "`H2D submit`：指标 `ucm:cache_task_total_h2d_submit_ms`；" in description
    assert "`H2D sync`：指标 `ucm:cache_h2d_sync_ms`；" in description
    assert (
        "`running queue wait`：计算方式 `ucm:cache_load_duration_ms` "
        "减去上面六段的平均耗时" in description
    )


def test_pipeline_dashboard_groups_performance_stores_in_order():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_store.json").read_text(
            encoding="utf-8"
        )
    )
    panels = dashboard["panels"]
    rows = {panel["title"]: panel for panel in panels if panel["type"] == "row"}
    store_titles = [
        panel["title"]
        for panel in panels
        if panel["title"]
        in {"Cache Store", "YuanRong Store", "Mooncake Store", "Posix Store"}
    ]

    assert dashboard["title"] == "vLLM - UCM Store (vLLM Metrics)"
    assert store_titles == [
        "Cache Store",
        "Mooncake Store",
        "Posix Store",
    ]
    assert rows["Cache Store"]["collapsed"] is False
    assert rows["Posix Store"]["collapsed"] is False
    assert rows["Mooncake Store"]["collapsed"] is True
    assert rows["Cache Store"]["panels"] == []
    assert rows["Posix Store"]["panels"] == []

    mooncake_children = rows["Mooncake Store"]["panels"]
    assert {panel["title"] for panel in mooncake_children} == {
        "Mooncake Block Rate",
        "Mooncake Byte Rate",
        "Mooncake Load Hit / Miss Shards",
        "Mooncake Dump Existing / Missing Shards",
        "Mooncake Load / Dump Duration",
        "Mooncake Load / Dump Bandwidth",
        "Mooncake Load Stage Avg Breakdown",
        "Mooncake Dump Stage Avg Breakdown",
    }

    dashboard_text = json.dumps(dashboard)
    assert "yuanrong_" not in dashboard_text
    assert "Mooncake Error Rate" not in dashboard_text

    all_panels = list(panels)
    for row in rows.values():
        all_panels.extend(row.get("panels", []))
    ids = [panel["id"] for panel in all_panels]
    assert len(ids) == len(set(ids))


def test_pipeline_dashboard_contains_only_performance_panels_with_chinese_hints():
    dashboard = json.loads(
        (REPO_ROOT / "examples" / "metrics" / "grafana_store.json").read_text(
            encoding="utf-8"
        )
    )
    all_panels = list(dashboard["panels"])
    for row in dashboard["panels"]:
        all_panels.extend(row.get("panels", []))

    assert "Cache / Posix Load Ratio" not in {panel["title"] for panel in all_panels}
    metric_panels = [panel for panel in all_panels if panel["type"] != "row"]
    assert all("代码位置" in panel["description"] for panel in metric_panels)
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in panel["description"])
        for panel in all_panels
    )


def test_dump_pin_metrics_defined_in_default_and_example_configs():
    from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG

    expected_names = {
        "connector_dump_pinned_blocks_total",
        "connector_dump_unpinned_blocks_total",
    }
    default_counters = {
        metric["name"]: metric for metric in DEFAULT_METRICS_CONFIG["counter"]
    }
    assert expected_names.issubset(default_counters.keys())

    yaml_text = (REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml").read_text(
        encoding="utf-8"
    )
    for name in expected_names:
        assert f'- name: "{name}"' in yaml_text


class _FakePinnedBlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_cnt = 1
        self.is_null = block_id == 0


class _FakeBlockPool:
    def __init__(self, num_blocks: int = 16):
        self.blocks = [_FakePinnedBlock(i) for i in range(num_blocks)]
        self.null_block = self.blocks[0]
        self.touch_calls = []
        self.free_calls = []

    def touch(self, blocks):
        self.touch_calls.append([b.block_id for b in blocks])
        for block in blocks:
            block.ref_cnt += 1

    def free_blocks(self, blocks):
        self.free_calls.append([b.block_id for b in blocks])
        for block in blocks:
            block.ref_cnt -= 1


def _make_direct_pin_scheduler(pool=None, *, enable_pin_blocks=True, num_workers=2):
    from ucm.integration.vllm.ucm_connector import UCMDirectConnector

    connector = object.__new__(UCMDirectConnector)
    connector.enable_pin_blocks = enable_pin_blocks
    connector._gpu_block_pool = None
    connector._next_dump_batch_id = 0
    connector._pinned_dump_batches = {}
    connector._num_workers = num_workers
    connector.requests_meta = {}
    connector._rank_consistency = SimpleNamespace(
        enabled=False,
        apply_worker_meta=lambda meta: None,
    )
    if pool is not None:
        connector.bind_gpu_block_pool(pool)
    return connector


def test_direct_connector_pin_unpin_lifecycle_and_metrics():
    _reset_fakes()
    from ucm.integration.vllm.ucm_connector import UCMWorkerMetadata

    pool = _FakeBlockPool()
    scheduler = _make_direct_pin_scheduler(pool, num_workers=2)
    assert not scheduler.has_pending_push_work()

    # Step 1: duplicates and null block 0 are ignored; blocks 2 and 5 are pinned.
    batch1 = scheduler._pin_dump_blocks([0, 2, 5, 2])
    assert batch1 == 0
    assert pool.touch_calls == [[2, 5]]
    assert pool.blocks[2].ref_cnt == 2
    assert pool.blocks[5].ref_cnt == 2
    assert scheduler.has_pending_push_work()

    # Step 2: overlaps step 1 with block 5 (ref_cnt -> 3) and block 6 (ref_cnt -> 2).
    batch2 = scheduler._pin_dump_blocks([5, 6])
    assert batch2 == 1
    assert pool.touch_calls == [[2, 5], [5, 6]]
    assert pool.blocks[5].ref_cnt == 3
    assert pool.blocks[6].ref_cnt == 2

    # Step 3: empty block list still issues a batch id without touching the pool.
    batch3 = scheduler._pin_dump_blocks([0])
    assert batch3 == 2
    assert len(pool.touch_calls) == 2

    assert fake_ucmmetrics.updated == [
        {"connector_dump_pinned_blocks_total": 2},
        {"connector_dump_pinned_blocks_total": 2},
    ]

    # Only worker 0 reports batch 0 & 2 -> still pinned.
    w0 = UCMWorkerMetadata(completed_dump_batches={0: 1, 2: 1})
    scheduler.update_connector_output(SimpleNamespace(kv_connector_worker_meta=w0))
    assert pool.free_calls == []
    assert 0 in scheduler._pinned_dump_batches
    assert 2 in scheduler._pinned_dump_batches

    # Worker 1 reports batch 0 & 2, and both workers report batch 1 aggregated.
    w1 = UCMWorkerMetadata(completed_dump_batches={0: 1, 2: 1, 1: 1})
    w2 = UCMWorkerMetadata(completed_dump_batches={1: 1})
    aggregated = w1.aggregate(w2)
    scheduler.update_connector_output(
        SimpleNamespace(kv_connector_worker_meta=aggregated)
    )

    assert pool.free_calls == [[2, 5], [5, 6]]
    assert pool.blocks[2].ref_cnt == 1
    assert pool.blocks[5].ref_cnt == 1
    assert pool.blocks[6].ref_cnt == 1
    assert not scheduler.has_pending_push_work()
    assert fake_ucmmetrics.updated == [
        {"connector_dump_pinned_blocks_total": 2},
        {"connector_dump_pinned_blocks_total": 2},
        {"connector_dump_unpinned_blocks_total": 2},
        {"connector_dump_unpinned_blocks_total": 2},
    ]


def test_direct_connector_pin_disabled_and_dispatcher_forwarding():
    _reset_fakes()
    from ucm.integration.vllm.ucm_connector import UCMConnector

    pool = _FakeBlockPool()
    scheduler = _make_direct_pin_scheduler(pool, enable_pin_blocks=False)
    assert scheduler._pin_dump_blocks([1, 2]) is None
    assert pool.touch_calls == []
    assert fake_ucmmetrics.updated == []

    dispatcher = object.__new__(UCMConnector)
    dispatcher.connector = _make_direct_pin_scheduler(num_workers=1)
    dispatcher.bind_gpu_block_pool(pool)
    assert dispatcher.connector._gpu_block_pool is pool
    assert not dispatcher.has_pending_push_work()
    dispatcher.connector._pin_dump_blocks([3])
    assert dispatcher.has_pending_push_work()


def test_fawa_pinned_and_unpinned_dump_batch_lifecycle():
    _reset_fakes()
    from ucm.integration.vllm.hma_connector import (
        UCMFAWAConnector,
        UCMFAWAConnectorMetadata,
    )
    from ucm.integration.vllm.ucm_connector import DumpBatchTask, UCMWorkerMetadata

    worker = object.__new__(UCMFAWAConnector)
    worker._dump_batches = []
    worker._finished_dumping_req_ids = set()
    worker._async_dump_req_ids = {"req-pinned", "req-unpinned"}
    worker._pending_fawa_loads = {}
    worker._finished_async_load_req_ids = set()
    worker._failed_fawa_loads = set()
    worker._connector_worker_meta = UCMWorkerMetadata()
    waited_tasks = []
    finished_dumps = []
    destroyed_events = []
    worker._rank_consistency = SimpleNamespace(
        enabled=False,
        wait_dump=lambda task: waited_tasks.append(task),
        finish_dump=lambda req_ids: finished_dumps.append(set(req_ids)),
        update_worker_meta=lambda meta: None,
    )
    worker.device = SimpleNamespace(
        destroy_event_handle=lambda handle: destroyed_events.append(handle)
    )

    fa_done = {"done": False}
    wa_raises = {"done": False}

    fa_store = SimpleNamespace(check=lambda task: fa_done["done"])

    def wa_check(task):
        if wa_raises["done"]:
            raise OSError("wa check failed")
        return False

    wa_store = SimpleNamespace(check=wa_check)
    unpinned_store = SimpleNamespace(check=lambda task: False)

    worker._register_dump_batch(
        ("req-pinned",),
        [
            DumpBatchTask(
                fa_store, "fa-task", event_handle=10, label="FA", key_count=1
            ),
            DumpBatchTask(
                wa_store, "wa-task", event_handle=11, label="WA", key_count=1
            ),
        ],
        dump_batch_id=7,
    )
    worker._register_dump_batch(
        ("req-unpinned",),
        [
            DumpBatchTask(
                unpinned_store,
                "unpinned-task",
                event_handle=12,
                label="WA",
                key_count=1,
            ),
        ],
        dump_batch_id=None,
    )

    # handle_preemptions with no preempted reqs must host-wait only the unpinned batch.
    worker.handle_preemptions(UCMFAWAConnectorMetadata())
    assert waited_tasks == ["unpinned-task"]
    assert destroyed_events == [12]
    assert len(worker._dump_batches) == 1
    assert worker._dump_batches[0].dump_batch_id == 7

    # While FA/WA are still running, finished request is held and no batch is reported.
    assert worker.get_finished({"req-pinned"}) == (None, None)
    assert worker.build_connector_worker_meta() is None

    # FA completes, WA still in flight -> batch 7 still not reported.
    fa_done["done"] = True
    assert worker.get_finished(set()) == (None, None)
    assert destroyed_events == [12, 10]
    assert worker.build_connector_worker_meta() is None

    # WA check raises -> task is cleaned up, batch 7 is still reported so pin is freed,
    # and req-pinned is finally returned in finished_sending.
    wa_raises["done"] = True
    assert worker.get_finished(set()) == ({"req-pinned"}, None)
    assert destroyed_events == [12, 10, 11]
    assert finished_dumps == [{"req-pinned"}]
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_dump_batches == {7: 1}
    assert worker.build_connector_worker_meta() is None


def test_ucm_connector_stats_flush_interval_batches_and_flushes_on_finish(monkeypatch):
    from ucm.metrics_config import MetricDefinition

    _reset_fakes()
    now = {"t": 100.0}
    monkeypatch.setattr(ucm_connector_module.time, "monotonic", lambda: now["t"])

    defn = MetricDefinition(
        name="save_bytes_total",
        metric_type="counter",
        documentation="Saved bytes",
        vllm_connector_enabled=True,
    )
    pending = {"bytes": 100.0}

    class FakeDispatcher:
        def __init__(self):
            self.drains = 0

        def drain_to_consumers(self):
            self.drains += 1

        def get_stats_and_clear(self, consumer):
            val = pending["bytes"]
            pending["bytes"] = 0.0
            return ({"save_bytes_total": val} if val else {}, {}, {})

    dispatcher = FakeDispatcher()
    conn = object.__new__(UCMConnector)
    conn._metrics_enabled = True
    conn._vllm_metrics_enabled = True
    conn._metrics_dispatcher = dispatcher
    conn._worker_rank = 0
    conn._vllm_metric_definitions = [defn]
    conn._vllm_metric_defs_by_name = {"save_bytes_total": defn}
    conn._vllm_metric_dynamic_bases = []
    conn._stats_flush_interval_s = 1.0
    conn._last_stats_flush_s = None
    conn._force_next_stats_flush = False
    conn.connector = SimpleNamespace(
        get_finished=lambda req_ids: (None, None),
        get_transfer_results=lambda req_ids: None,
    )

    # First call flushes immediately.
    first = conn.get_kv_connector_stats()
    assert isinstance(first, UCMConnectorStats)
    assert first.data["counters_by_rank"]["0"]["save_bytes_total"] == 100.0
    assert dispatcher.drains == 1

    # Within interval, returns None without draining.
    pending["bytes"] = 200.0
    now["t"] = 100.4
    assert conn.get_kv_connector_stats() is None
    assert dispatcher.drains == 1

    # Finishing a request forces immediate flush on next stats poll.
    conn.get_finished({"req-done"})
    forced = conn.get_kv_connector_stats()
    assert isinstance(forced, UCMConnectorStats)
    assert forced.data["counters_by_rank"]["0"]["save_bytes_total"] == 200.0
    assert dispatcher.drains == 2

    # After interval elapses, next poll flushes again.
    pending["bytes"] = 300.0
    now["t"] = 101.5
    periodic = conn.get_kv_connector_stats()
    assert isinstance(periodic, UCMConnectorStats)
    assert periodic.data["counters_by_rank"]["0"]["save_bytes_total"] == 300.0
    assert dispatcher.drains == 3

    # Disabling metrics skips _record_connector_interface_duration updates.
    before_updates = len(fake_ucmmetrics.updated)
    conn._metrics_enabled = False
    conn.get_finished(set())
    assert len(fake_ucmmetrics.updated) == before_updates


def test_metrics_dispatcher_and_stats_zero_copy_swap_isolation():
    from ucm.metrics_config import VLLM_CONNECTOR_CONSUMER
    from ucm.metrics_dispatcher import MetricsDispatcher

    _reset_fakes()
    config = _metrics_config()
    dispatcher = MetricsDispatcher(config)
    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 64.0},
        {"test_health": 0.5},
        {"load_duration": ([1, 0, 0], 5.0)},
    )
    dispatcher.drain_to_consumers()
    snap1 = dispatcher.get_stats_and_clear(VLLM_CONNECTOR_CONSUMER)

    fake_ucmmetrics.snapshot = (
        {"load_bytes_total": 128.0},
        {"test_health": 0.9},
        {"load_duration": ([0, 1, 0], 10.0)},
    )
    dispatcher.drain_to_consumers()
    snap2 = dispatcher.get_stats_and_clear(VLLM_CONNECTOR_CONSUMER)
    assert snap1 == (
        {"load_bytes_total": 64.0},
        {"test_health": 0.5},
        {"load_duration": ([1, 0, 0], 5.0)},
    )
    assert snap2 == (
        {"load_bytes_total": 128.0},
        {"test_health": 0.9},
        {"load_duration": ([0, 1, 0], 10.0)},
    )

    defs = get_vllm_connector_metric_definitions(config)
    stats = UCMConnectorStats.from_ucm_snapshot(
        {"load_bytes_total": 64.0}, {}, {}, worker_rank=0, metric_definitions=defs
    )
    cloned = stats.clone_and_reset()
    stats.aggregate(
        UCMConnectorStats.from_ucm_snapshot(
            {"load_bytes_total": 256.0}, {}, {}, worker_rank=0, metric_definitions=defs
        )
    )
    assert cloned.data["counters_by_rank"]["0"] == {"load_bytes_total": 64.0}
    assert stats.data["counters_by_rank"]["0"] == {"load_bytes_total": 256.0}


def test_layerwise_failed_load_filters_dump_keys_and_rebuilds_addresses(
    layerwise_connector,
    monkeypatch,
):
    connector = layerwise_connector
    monkeypatch.setattr(
        sys.modules["numpy"], "ascontiguousarray", lambda row: row, raising=False
    )
    connector.bind_connector_metadata(
        SimpleNamespace(
            request_meta={
                "failed": RequestDispatchMeta(
                    load_block_ids=([b"old-bad"], [1]),
                    dump_block_ids=([b"new-bad"], [11]),
                ),
                "healthy": RequestDispatchMeta(
                    load_block_ids=([b"old-good"], [2]),
                    dump_block_ids=([b"new-good"], [22]),
                ),
            }
        )
    )
    connector._get_rank_dump_blocks = lambda req: req.dump_block_ids
    connector._is_pp = True
    connector._get_event_handle = lambda: 0
    connector._rank_consistency.submit_dump = Mock(return_value=object())
    connector.kv_cache_layout.extract_block_addrs = Mock(
        side_effect=lambda blocks, **kwargs: [
            [100 * layer + block for block in blocks] for layer in range(2)
        ]
    )
    first, second = connector.layer_name_to_id
    connector.save_kv_layer(first, None, None)
    assert connector.dump_total_ptrs == [[11, 22], [111, 122]]

    connector.start_load_kv(None)
    connector._rank_consistency.wait_load.side_effect = [
        RuntimeError("prefix load failed"),
        None,
    ]
    connector.wait_for_layer_load(first)
    assert connector._failure_req_ids == {"failed"}

    connector.save_kv_layer(second, None, None)
    call = connector._rank_consistency.submit_dump.call_args.args
    assert call[1] == {"healthy": {b"new-good"}}
    assert call[2] == [b"new-good"]
    assert call[3] == [1]
    assert list(call[4]) == [122]
    assert connector.kv_cache_layout.extract_block_addrs.call_args.args == ([22],)
    connector.wait_for_save()
    assert connector._async_dump_req_ids == {"healthy"}
