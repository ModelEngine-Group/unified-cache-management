# -*- coding: utf-8 -*-
#
# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Observability stats and Prometheus metrics for the UCM EC connector."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ucm.logger import init_logger
from ucm.metrics_config import (
    VLLM_CONNECTOR_CONSUMER,
    MetricDefinition,
    consumer_enabled,
    dynamic_label_bases,
    get_metric_definitions,
    load_launch_metrics_config,
    split_dynamic_metric_name,
)
from ucm.utils import Config

try:
    from vllm.distributed.ec_transfer.ec_connector.metrics import (
        ECConnectorPromMetrics,
        ECConnectorStats,
        PromMetric,
        PromMetricT,
    )

    UCM_EC_HAS_PROM_METRICS = True
except ImportError:
    try:
        from vllm.distributed.ec_transfer.ec_connector.metrics import (
            ECConnectorStats,
        )
    except ImportError:

        @dataclass(slots=True)
        class ECConnectorStats:  # type: ignore[no-redef]
            data: dict[str, Any] = field(default_factory=dict)

            def reset(self) -> None:
                self.data.clear()

            def aggregate(self, other: "ECConnectorStats") -> "ECConnectorStats":
                return self

            def reduce(self) -> dict[str, int | float]:
                return {}

            def is_empty(self) -> bool:
                return not self.data

    ECConnectorPromMetrics = object  # type: ignore[misc, assignment]
    PromMetric = Any  # type: ignore[misc, assignment]
    PromMetricT = Any  # type: ignore[misc, assignment]
    UCM_EC_HAS_PROM_METRICS = False

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

EC_SCHEDULER_COUNTERS = frozenset(
    {
        "ec_lookup_items_total",
        "ec_kv_prefix_hit_items_total",
        "ec_hbm_hit_items_total",
        "ec_ucm_hit_items_total",
        "ec_miss_items_total",
        "ec_lookup_errors_total",
        "ec_local_evict_relookups_total",
        "ec_epd_poll_rounds_total",
        "ec_epd_fallback_items_total",
        "ec_epd_timeout_requests_total",
        "ec_layout_error_requests_total",
    }
)
EC_WORKER_COUNTERS = frozenset(
    {
        "ec_load_items_total",
        "ec_load_chunks_total",
        "ec_load_bytes_total",
        "ec_load_submit_errors_total",
        "ec_load_wait_errors_total",
        "ec_save_items_total",
        "ec_save_chunks_total",
        "ec_save_bytes_total",
        "ec_save_submit_errors_total",
        "ec_save_wait_errors_total",
        "ec_save_dedup_skipped_total",
    }
)
EC_COUNTERS = EC_SCHEDULER_COUNTERS | EC_WORKER_COUNTERS
EC_GAUGES = frozenset({"ec_inflight_saves"})
EC_HISTOGRAMS = frozenset(
    {
        "ec_lookup_duration_ms",
        "ec_epd_wait_duration_ms",
        "ec_item_bytes",
        "ec_item_chunks",
        "ec_load_duration_ms",
        "ec_save_duration_ms",
    }
)
EC_METRIC_NAMES = EC_COUNTERS | EC_GAUGES | EC_HISTOGRAMS

_EC_ERROR_COUNTER_NAMES = (
    "ec_lookup_errors_total",
    "ec_epd_timeout_requests_total",
    "ec_layout_error_requests_total",
    "ec_load_submit_errors_total",
    "ec_load_wait_errors_total",
    "ec_save_submit_errors_total",
    "ec_save_wait_errors_total",
)

_KV_ONLY_PREFIXES = ("connector_", "kv_client_", "kv_transport_")
_KV_ONLY_NAMES = frozenset(
    {
        "load_bytes_total",
        "save_bytes_total",
        "save_duration",
        "save_completion_wait_duration",
        "total_prefix_query_tokens_total",
        "gpu_hbm_hit_tokens_total",
        "ucm_hit_tokens_total",
        "total_prefix_query_blocks_total",
        "gpu_hbm_hit_blocks_total",
    }
)


def has_ucm_kv_connector(vllm_config: Any) -> bool:
    """Return True when ``UCMConnector`` is configured on the KV transfer path."""
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return False
    kv_name = getattr(kv_cfg, "kv_connector", None)
    if kv_name == "UCMConnector":
        return True
    if kv_name == "MultiConnector":
        extra = getattr(kv_cfg, "kv_connector_extra_config", None)
        connectors = extra.get("connectors") if isinstance(extra, dict) else None
        if isinstance(connectors, list):
            return any(
                isinstance(item, dict)
                and item.get("kv_connector") == "UCMConnector"
                for item in connectors
            )
    return False


def extract_ec_metrics_launch_config(ec_config: dict[str, Any]) -> dict[str, Any]:
    """Extract metrics settings from top-level ``ucm_ec_connector`` or nested config."""
    encoder_cfg = ec_config.get("encoder_cache_config")
    nested = encoder_cfg if isinstance(encoder_cfg, dict) else {}
    launch: dict[str, Any] = {}
    for key in ("enable_metrics", "metrics_config_path", "metrics_config"):
        if key in ec_config:
            launch[key] = ec_config[key]
        elif key in nested:
            launch[key] = nested[key]
    return launch


def load_ec_metrics_config(vllm_config: Any) -> dict[str, Any]:
    """Load metrics config for ``UCMECConnector`` from ``VllmConfig``."""
    ec_transfer_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_transfer_config is None:
        return {}
    try:
        ec_config = Config.load_ec_config(ec_transfer_config)
    except Exception:
        return {}
    return load_launch_metrics_config(extract_ec_metrics_launch_config(ec_config))


def get_ec_metric_definitions(
    config: dict[str, Any] | None,
    *,
    include_store_metrics: bool,
) -> list[MetricDefinition]:
    """Select Prometheus definitions owned by ``UCMECPromMetrics``.

    EC-owned ``ec_*`` definitions are always included (they set
    ``vllm_connector_enabled=False`` so ``UCMPromMetrics`` skips them).
    Underlying Store definitions are included only when no UCM KV connector
    exists in the process, avoiding duplicate Prometheus registration.
    """
    definitions: list[MetricDefinition] = []
    for definition in get_metric_definitions(config):
        if definition.name in EC_METRIC_NAMES:
            definitions.append(definition)
            continue
        if (
            include_store_metrics
            and definition.vllm_connector_enabled
            and definition.name not in _KV_ONLY_NAMES
            and not definition.name.startswith(_KV_ONLY_PREFIXES)
        ):
            definitions.append(definition)
    return definitions


def _finite(value: Any) -> float | None:
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_float):
        return None
    return value_float


def _histogram_snapshot(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        bucket_counts = value.get("bucket_counts", [])
        sum_delta = value.get("sum", 0.0)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        bucket_counts, sum_delta = value
    else:
        bucket_counts = getattr(value, "bucketCounts", None)
        sum_delta = getattr(value, "sum", None)
    if bucket_counts is None or sum_delta is None:
        return None
    return {
        "bucket_counts": [int(count) for count in bucket_counts],
        "sum": float(sum_delta),
    }


def _merge_histogram_value(
    accumulator: dict[str, Any], metric_name: str, value: Any
) -> None:
    if isinstance(value, list):
        accumulator.setdefault(metric_name, []).extend(value)
        return
    if not isinstance(value, dict):
        return
    value_counts = [int(count) for count in value.get("bucket_counts", [])]
    value_sum = float(value.get("sum", 0.0))
    target = accumulator.setdefault(
        metric_name,
        {"bucket_counts": [0] * len(value_counts), "sum": 0.0},
    )
    if isinstance(target, list):
        target.append(value_sum)
        return
    target_counts = target.setdefault("bucket_counts", [0] * len(value_counts))
    if len(target_counts) < len(value_counts):
        target_counts.extend([0] * (len(value_counts) - len(target_counts)))
    for idx, count in enumerate(value_counts):
        target_counts[idx] += count
    target["sum"] = float(target.get("sum", 0.0)) + value_sum


class ECMetricsRecorder:
    """Lightweight per-role metrics accumulator for ``ECScheduler`` and ``ECWorker``."""

    def __init__(
        self,
        *,
        rank: int | str,
        enabled: bool = True,
        buffer_local: bool | None = None,
        mirror_to_ucmmetrics: bool = False,
    ) -> None:
        self._rank = str(rank)
        self._buffer_local = (
            enabled if buffer_local is None else (enabled and buffer_local)
        )
        self._mirror_to_ucmmetrics = enabled and mirror_to_ucmmetrics
        self._enabled = self._buffer_local or self._mirror_to_ucmmetrics
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def buffer_local(self) -> bool:
        return self._buffer_local

    @property
    def rank(self) -> str:
        return self._rank

    def _mirror_update(self, stats: dict[str, float]) -> None:
        if not self._mirror_to_ucmmetrics:
            return
        try:
            from ucm.shared.metrics import ucmmetrics

            ucmmetrics.update_stats(stats)
        except Exception:
            logger.debug("Failed to mirror EC metrics to ucmmetrics", exc_info=True)

    def inc(self, name: str, value: float = 1.0) -> None:
        if not self._enabled:
            return
        value_float = _finite(value)
        if value_float is None or value_float <= 0.0:
            return
        if self._buffer_local:
            self._counters[name] = self._counters.get(name, 0.0) + value_float
        self._mirror_update({name: value_float})

    def set_gauge(self, name: str, value: float) -> None:
        if not self._enabled:
            return
        value_float = _finite(value)
        if value_float is None:
            return
        if self._buffer_local:
            self._gauges[name] = value_float
        self._mirror_update({name: value_float})

    def observe(self, name: str, value: float) -> None:
        if not self._enabled:
            return
        value_float = _finite(value)
        if value_float is None or value_float < 0.0:
            return
        if self._buffer_local:
            self._histograms.setdefault(name, []).append(value_float)
        self._mirror_update({name: value_float})

    def has_data(self) -> bool:
        return bool(self._counters or self._gauges or self._histograms)

    def snapshot_and_reset(self) -> UCMECConnectorStats | None:
        if not self._buffer_local or not self.has_data():
            return None
        counters = self._counters
        gauges = self._gauges
        histograms = self._histograms
        self._counters = {}
        self._gauges = {}
        self._histograms = {}

        data: dict[str, Any] = {
            "counters_by_rank": {self._rank: counters} if counters else {},
            "gauges_by_rank": {self._rank: gauges} if gauges else {},
            "histograms_by_rank": {self._rank: histograms} if histograms else {},
        }
        return UCMECConnectorStats(data=data)

    def reset(self) -> None:
        self._counters.clear()
        self._gauges.clear()
        self._histograms.clear()


@dataclass(slots=True)
class UCMECConnectorStats(ECConnectorStats):
    """Serializable per-interval EC connector stats compatible with v0.34.0+."""

    def __post_init__(self) -> None:
        if not self.data:
            self.reset()

    @classmethod
    def from_ucm_snapshot(
        cls,
        counter_stats: dict[str, int | float],
        gauge_stats: dict[str, int | float],
        histogram_stats: dict[str, Any],
        worker_rank: int | str,
        metric_definitions: list[MetricDefinition],
    ) -> UCMECConnectorStats:
        stats = cls()
        rank = str(worker_rank)
        definitions_by_name = {d.name: d for d in metric_definitions}
        dynamic_bases = dynamic_label_bases(metric_definitions)

        def _resolve(metric_name: str) -> MetricDefinition | None:
            definition = definitions_by_name.get(metric_name)
            if definition is not None:
                return definition
            resolved = split_dynamic_metric_name(metric_name, dynamic_bases)
            return resolved[0] if resolved is not None else None

        for metric_name, value in counter_stats.items():
            definition = _resolve(metric_name)
            if definition is None or definition.metric_type != "counter":
                continue
            value_float = _finite(value)
            if value_float is None:
                continue
            stats.data["counters_by_rank"].setdefault(rank, {})[
                metric_name
            ] = value_float

        for metric_name, value in gauge_stats.items():
            definition = _resolve(metric_name)
            if definition is None or definition.metric_type != "gauge":
                continue
            value_float = _finite(value)
            if value_float is None:
                continue
            stats.data["gauges_by_rank"].setdefault(rank, {})[
                metric_name
            ] = value_float

        for metric_name, value in histogram_stats.items():
            definition = _resolve(metric_name)
            if definition is None or definition.metric_type != "histogram":
                continue
            histogram = _histogram_snapshot(value)
            if histogram is None:
                continue
            stats.data["histograms_by_rank"].setdefault(rank, {})[
                metric_name
            ] = histogram

        return stats

    def reset(self) -> None:
        self.data = {
            "counters_by_rank": {},
            "gauges_by_rank": {},
            "histograms_by_rank": {},
        }

    def aggregate(self, other: ECConnectorStats) -> UCMECConnectorStats:
        if other.is_empty():
            return self

        counters_target = self.data.setdefault("counters_by_rank", {})
        for rank, rank_data in other.data.get("counters_by_rank", {}).items():
            dest = counters_target.setdefault(str(rank), {})
            for metric_name, value in rank_data.items():
                value_float = _finite(value)
                if value_float is not None:
                    dest[metric_name] = dest.get(metric_name, 0.0) + value_float

        gauges_target = self.data.setdefault("gauges_by_rank", {})
        for rank, rank_data in other.data.get("gauges_by_rank", {}).items():
            dest = gauges_target.setdefault(str(rank), {})
            for metric_name, value in rank_data.items():
                value_float = _finite(value)
                if value_float is not None:
                    dest[metric_name] = value_float

        histograms_target = self.data.setdefault("histograms_by_rank", {})
        for rank, rank_data in other.data.get("histograms_by_rank", {}).items():
            dest = histograms_target.setdefault(str(rank), {})
            for metric_name, value in rank_data.items():
                _merge_histogram_value(dest, metric_name, value)
        return self

    def _sum_counter(self, name: str) -> float:
        total = 0.0
        for rank_data in self.data.get("counters_by_rank", {}).values():
            value = rank_data.get(name)
            if value is not None:
                total += float(value)
        return total

    def _sum_histogram(self, name: str) -> tuple[int, float]:
        count = 0
        total = 0.0
        for rank_data in self.data.get("histograms_by_rank", {}).values():
            hist = rank_data.get(name)
            if isinstance(hist, dict):
                count += sum(int(c) for c in hist.get("bucket_counts", []))
                total += float(hist.get("sum", 0.0))
            elif isinstance(hist, list):
                count += len(hist)
                total += sum(float(v) for v in hist)
        return count, total

    def reduce(self) -> dict[str, int | float]:
        """Produce concise per-interval EC summary for ``ECConnectorLogging``."""
        summary: dict[str, int | float] = {}

        lookup_items = int(self._sum_counter("ec_lookup_items_total"))
        kv_prefix_hits = int(self._sum_counter("ec_kv_prefix_hit_items_total"))
        hbm_hits = int(self._sum_counter("ec_hbm_hit_items_total"))
        ucm_hits = int(self._sum_counter("ec_ucm_hit_items_total"))
        misses = int(self._sum_counter("ec_miss_items_total"))
        if lookup_items > 0 or kv_prefix_hits > 0:
            summary["lookup_items"] = lookup_items
            if kv_prefix_hits > 0:
                summary["kv_prefix_hits"] = kv_prefix_hits
            summary["hbm_hits"] = hbm_hits
            summary["ucm_hits"] = ucm_hits
            summary["misses"] = misses
            denom = hbm_hits + ucm_hits + misses
            if denom > 0:
                summary["hit_rate"] = round((hbm_hits + ucm_hits) / denom, 4)

        epd_polls = int(self._sum_counter("ec_epd_poll_rounds_total"))
        epd_fallbacks = int(self._sum_counter("ec_epd_fallback_items_total"))
        epd_timeouts = int(self._sum_counter("ec_epd_timeout_requests_total"))
        epd_wait_cnt, epd_wait_sum = self._sum_histogram("ec_epd_wait_duration_ms")
        if epd_polls > 0 or epd_wait_cnt > 0 or epd_fallbacks > 0 or epd_timeouts > 0:
            summary["epd_polls"] = epd_polls
            if epd_wait_cnt > 0:
                summary["epd_wait_avg_ms"] = round(epd_wait_sum / epd_wait_cnt, 2)
            if epd_fallbacks > 0:
                summary["epd_fallbacks"] = epd_fallbacks
            if epd_timeouts > 0:
                summary["epd_timeouts"] = epd_timeouts

        load_items = int(self._sum_counter("ec_load_items_total"))
        if load_items > 0:
            load_chunks = int(self._sum_counter("ec_load_chunks_total"))
            load_bytes = self._sum_counter("ec_load_bytes_total")
            load_cnt, load_ms_sum = self._sum_histogram("ec_load_duration_ms")
            summary["load_items"] = load_items
            summary["load_chunks"] = load_chunks
            summary["load_mb"] = round(load_bytes / (1024 * 1024), 2)
            if load_cnt > 0:
                summary["load_avg_ms"] = round(load_ms_sum / load_cnt, 2)

        save_items = int(self._sum_counter("ec_save_items_total"))
        save_dedup = int(self._sum_counter("ec_save_dedup_skipped_total"))
        if save_items > 0 or save_dedup > 0:
            save_chunks = int(self._sum_counter("ec_save_chunks_total"))
            save_bytes = self._sum_counter("ec_save_bytes_total")
            save_cnt, save_ms_sum = self._sum_histogram("ec_save_duration_ms")
            summary["save_items"] = save_items
            summary["save_chunks"] = save_chunks
            summary["save_mb"] = round(save_bytes / (1024 * 1024), 2)
            if save_cnt > 0:
                summary["save_avg_ms"] = round(save_ms_sum / save_cnt, 2)
            if save_dedup > 0:
                summary["save_dedup_skipped"] = save_dedup

        errors = int(sum(self._sum_counter(name) for name in _EC_ERROR_COUNTER_NAMES))
        if errors > 0:
            summary["errors"] = errors

        if not summary and not self.is_empty():
            # ECConnectorLogging.log() lacks an empty-dict guard in v0.34.x;
            # emit a compact count when only store passthrough metrics arrived.
            store_metric_count = sum(
                len(rank_data)
                for section in (
                    "counters_by_rank",
                    "gauges_by_rank",
                    "histograms_by_rank",
                )
                for rank_data in self.data.get(section, {}).values()
            )
            summary["store_metrics_reported"] = store_metric_count

        return summary

    def is_empty(self) -> bool:
        for section in (
            "counters_by_rank",
            "gauges_by_rank",
            "histograms_by_rank",
        ):
            for rank_data in self.data.get(section, {}).values():
                if rank_data:
                    return False
        return True


if UCM_EC_HAS_PROM_METRICS:

    class UCMECPromMetrics(ECConnectorPromMetrics):
        """Prometheus exporter for ``UCMECConnector``."""

        def __init__(
            self,
            vllm_config: VllmConfig,
            metric_types: dict[type[PromMetric], type[PromMetricT]],
            labelnames: list[str],
            per_engine_labelvalues: dict[int, list[object]],
            *,
            metrics_config: dict[str, Any] | None = None,
            include_store_metrics: bool | None = None,
        ) -> None:
            super().__init__(
                vllm_config, metric_types, labelnames, per_engine_labelvalues
            )
            config = (
                metrics_config
                if metrics_config is not None
                else load_ec_metrics_config(vllm_config)
            )
            if include_store_metrics is None:
                include_store_metrics = not has_ucm_kv_connector(vllm_config)
            self._include_store_metrics = include_store_metrics

            definitions = get_ec_metric_definitions(
                config, include_store_metrics=include_store_metrics
            )
            self._definitions = {d.name: d for d in definitions}
            self._dynamic_bases = dynamic_label_bases(definitions)
            self._dynamic_label_by_name = {
                base_name: definition.dynamic_labels[0]
                for base_name, definition in self._dynamic_bases
            }
            self._metrics_by_name: dict[str, PromMetricT] = {}
            self._labeled_metrics: dict[tuple[int, str, str], PromMetricT] = {}
            counts = {"counter": 0, "gauge": 0, "histogram": 0}

            for definition in definitions:
                metric_labelnames = labelnames + ["worker_rank"]
                dynamic_label = self._dynamic_label_by_name.get(definition.name)
                if dynamic_label is not None:
                    metric_labelnames = metric_labelnames + [dynamic_label]
                self._metrics_by_name[definition.name] = self._create_metric(
                    definition, metric_labelnames
                )
                counts[definition.metric_type] += 1

            logger.info(
                "UCM EC Prometheus metrics enabled: total=%d, counters=%d, "
                "gauges=%d, histograms=%d, include_store_metrics=%s, labels=%s",
                len(definitions),
                counts["counter"],
                counts["gauge"],
                counts["histogram"],
                include_store_metrics,
                labelnames + ["worker_rank"],
            )

        def observe(
            self, transfer_stats_data: dict[str, Any], engine_idx: int = 0
        ) -> None:
            self._observe_counters(transfer_stats_data, engine_idx)
            self._observe_gauges(transfer_stats_data, engine_idx)
            self._observe_histograms(transfer_stats_data, engine_idx)

        def _create_metric(
            self,
            definition: MetricDefinition,
            labelnames: list[str],
        ) -> PromMetricT:
            metric_kwargs: dict[str, Any] = {
                "name": definition.vllm_connector_name,
                "documentation": definition.documentation,
                "labelnames": labelnames,
            }
            if definition.metric_type == "gauge" and definition.multiprocess_mode:
                metric_kwargs["multiprocess_mode"] = definition.multiprocess_mode
            if definition.metric_type == "histogram":
                metric_kwargs["buckets"] = list(definition.vllm_connector_buckets)
                return self._histogram_cls(**metric_kwargs)
            if definition.metric_type == "counter":
                return self._counter_cls(**metric_kwargs)
            return self._gauge_cls(**metric_kwargs)

        def _observe_counters(
            self, transfer_stats_data: dict[str, Any], engine_idx: int
        ) -> None:
            for worker_rank, rank_data in transfer_stats_data.get(
                "counters_by_rank", {}
            ).items():
                for metric_name, value in rank_data.items():
                    definition = self._definition(metric_name, "counter")
                    if definition is None:
                        continue
                    value_float = _finite(value)
                    if value_float is None or value_float < 0:
                        continue
                    self._metric(engine_idx, worker_rank, metric_name).inc(value_float)

        def _observe_gauges(
            self, transfer_stats_data: dict[str, Any], engine_idx: int
        ) -> None:
            for worker_rank, rank_data in transfer_stats_data.get(
                "gauges_by_rank", {}
            ).items():
                for metric_name, value in rank_data.items():
                    definition = self._definition(metric_name, "gauge")
                    if definition is None:
                        continue
                    value_float = _finite(value)
                    if value_float is None:
                        continue
                    self._metric(engine_idx, worker_rank, metric_name).set(value_float)

        def _observe_histograms(
            self, transfer_stats_data: dict[str, Any], engine_idx: int
        ) -> None:
            for worker_rank, rank_data in transfer_stats_data.get(
                "histograms_by_rank", {}
            ).items():
                for metric_name, value in rank_data.items():
                    definition = self._definition(metric_name, "histogram")
                    if definition is None:
                        continue
                    histogram = self._metric(engine_idx, worker_rank, metric_name)
                    if isinstance(value, list):
                        for observation in value:
                            value_float = _finite(observation)
                            if value_float is not None:
                                histogram.observe(
                                    value_float * definition.vllm_connector_value_scale
                                )
                    elif isinstance(value, dict):
                        self._update_histogram_snapshot(histogram, value, definition)

        def _update_histogram_snapshot(
            self,
            histogram: PromMetricT,
            value: dict[str, Any],
            definition: MetricDefinition,
        ) -> None:
            expected_buckets = tuple(
                b * definition.vllm_connector_value_scale
                for b in definition.buckets
            )
            if (
                definition.buckets
                and definition.vllm_connector_buckets != expected_buckets
            ):
                logger.warning_once(
                    "Skipping pre-bucketed store histogram %s because custom "
                    "vllm_connector_buckets differs from source buckets.",
                    definition.name,
                )
                return
            bucket_counts = list(value.get("bucket_counts", []))
            sum_delta = (
                float(value.get("sum", 0.0)) * definition.vllm_connector_value_scale
            )
            buckets = getattr(histogram, "_buckets", None)
            metric_sum = getattr(histogram, "_sum", None)
            if (
                buckets is None
                or metric_sum is None
                or len(bucket_counts) != len(buckets)
            ):
                logger.warning_limit(
                    "EC histogram snapshot bucket mismatch for %s: "
                    "got=%d, expected=%s",
                    definition.name,
                    len(bucket_counts),
                    len(buckets) if buckets is not None else "none",
                )
                return
            for bucket, count in zip(buckets, bucket_counts):
                if count:
                    bucket.inc(count)
            if sum_delta:
                metric_sum.inc(sum_delta)

        def _definition(
            self, metric_name: str, metric_type: str
        ) -> MetricDefinition | None:
            definition = self._definitions.get(metric_name)
            if definition is None:
                resolved = split_dynamic_metric_name(metric_name, self._dynamic_bases)
                definition = resolved[0] if resolved is not None else None
            if definition is None or definition.metric_type != metric_type:
                return None
            if definition.name not in self._metrics_by_name:
                return None
            return definition

        def _metric(
            self, engine_idx: int, worker_rank: int | str, metric_name: str
        ) -> PromMetricT:
            worker_rank = str(worker_rank)
            key = (engine_idx, worker_rank, metric_name)
            if key not in self._labeled_metrics:
                resolved = split_dynamic_metric_name(metric_name, self._dynamic_bases)
                if resolved is not None:
                    definition, _label_name, label_value = resolved
                    metric = self._metrics_by_name[definition.name]
                    labelvalues = self._engine_labelvalues[engine_idx] + [
                        worker_rank,
                        label_value,
                    ]
                else:
                    metric = self._metrics_by_name[metric_name]
                    labelvalues = self._engine_labelvalues[engine_idx] + [worker_rank]
                self._labeled_metrics[key] = metric.labels(*labelvalues)
            return self._labeled_metrics[key]

        @property
        def _engine_labelvalues(self) -> dict[int, list[object]]:
            if hasattr(self, "per_engine_labelvalues"):
                return self.per_engine_labelvalues
            return self._per_engine_labelvalues

else:

    class UCMECPromMetrics:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("vLLM EC connector Prometheus metrics are unavailable.")


def build_ec_prom_metrics(
    vllm_config: VllmConfig,
    metric_types: dict[type[PromMetric], type[PromMetricT]],
    labelnames: list[str],
    per_engine_labelvalues: dict[int, list[object]],
) -> UCMECPromMetrics | None:
    """Factory used by ``UCMECConnector.build_prom_metrics``."""
    if not UCM_EC_HAS_PROM_METRICS:
        return None
    config = load_ec_metrics_config(vllm_config)
    if not config or not consumer_enabled(config, VLLM_CONNECTOR_CONSUMER):
        return None
    include_store = not has_ucm_kv_connector(vllm_config)
    if not get_ec_metric_definitions(config, include_store_metrics=include_store):
        return None
    return UCMECPromMetrics(
        vllm_config,
        metric_types,
        labelnames,
        per_engine_labelvalues,
        metrics_config=config,
        include_store_metrics=include_store,
    )
