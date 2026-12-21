"""Collect native Store V2 probes and V1-compatible connector metrics."""

import time
from typing import Any

from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG
from ucm.integration.vllm.metrics import UCMConnectorStats
from ucm.metrics_config import (
    VLLM_CONNECTOR_CONSUMER,
    consumer_enabled,
    dynamic_label_bases,
    load_launch_metrics_config,
    metrics_enabled,
    setup_ucm_metrics,
)
from ucm.metrics_dispatcher import get_metrics_dispatcher
from ucm.shared.metrics import ucmmetrics

# Import only the V1 definitions whose sampling points also exist in V2.
_CONNECTOR_METRICS = {
    "total_prefix_query_tokens_total",
    "gpu_hbm_hit_tokens_total",
    "ucm_hit_tokens_total",
    "total_prefix_query_blocks_total",
    "gpu_hbm_hit_blocks_total",
    "load_bytes_total",
    "save_bytes_total",
    "connector_lookup_errors_total",
    "connector_load_submit_errors_total",
    "connector_load_wait_errors_total",
    "connector_dump_submit_errors_total",
    "connector_dump_wait_errors_total",
    "connector_get_kv_connector_stats_duration_ms",
    "connector_get_num_new_matched_tokens_duration_ms",
    "connector_build_connector_meta_duration_ms",
    "connector_update_connector_output_duration_ms",
    "connector_set_xfer_handshake_metadata_pp_aware_duration_ms",
    "connector_get_handshake_metadata_duration_ms",
    "connector_register_kv_caches_duration_ms",
    "connector_bind_connector_metadata_duration_ms",
    "connector_clear_connector_metadata_duration_ms",
    "connector_start_load_kv_duration_ms",
    "connector_wait_for_layer_load_duration_ms",
    "connector_save_kv_layer_duration_ms",
    "connector_wait_for_save_duration_ms",
    "connector_build_connector_worker_meta_duration_ms",
    "connector_get_block_ids_with_load_errors_duration_ms",
    "connector_update_state_after_alloc_duration_ms",
    "connector_request_finished_all_groups_duration_ms",
    "layerwise_batch_load_wait_duration_sum_ms",
}

# Keep the native dotted names for registration. Only Prometheus uses underscores.
_COUNTERS = {
    **{
        f"cache.{op}.blocks.{role}": f"Cache {op} blocks assigned the {role} role"
        for op in ("load", "prefetch")
        for role in ("owner", "waiter", "reader")
    },
    "cache.offload.blocks": "Cache blocks selected for offload",
    **{
        f"posix.{op}.timeouts": f"POSIX {op} timeouts"
        for op in ("lookup", "open", "touch", "finalize")
    },
    **{
        f"posix.{op}.stalled": f"POSIX {op} walks reporting an unhealthy backend"
        for op in ("lookup", "touch", "finalize")
    },
    **{
        f"posix.{op}.failed": f"POSIX {op} failures excluding missing files"
        for op in ("touch", "remove", "stabilize")
    },
}
_QUEUE_OPS = ("open", "touch", "finalize")
_GAUGES = {
    "cache.prefetch.windows": "Active cache prefetch windows",
    "cache.quarantine.slots": "Quarantined cache slots",
    **{f"posix.{op}.pending": f"Last observed POSIX {op} backlog" for op in _QUEUE_OPS},
}
_HISTOGRAMS = {
    **{
        f"posix.{op}.batch": {
            "documentation": f"Entries per POSIX {op} batch",
            "buckets": [2**i for i in range(11)],
        }
        for op in _QUEUE_OPS
    },
    # The native probe emits both 0 and 1. A counter would lose failed jobs.
    "posix.job.ok": {
        "documentation": "POSIX job outcome (sum = successes, count = completions)",
        "buckets": [0, 1],
    },
}
_NATIVE = {
    "counter": {name: {"documentation": doc} for name, doc in _COUNTERS.items()},
    "gauge": {
        name: {"documentation": doc, "multiprocess_mode": "livemostrecent"}
        for name, doc in _GAUGES.items()
    },
    "histogram": _HISTOGRAMS,
}


def store_metrics_config(launch_config: dict[str, Any]) -> dict[str, Any]:
    """Use an explicit inline or YAML configuration as an allowlist."""
    if not metrics_enabled(launch_config):
        return {}
    custom = isinstance(launch_config.get("metrics_config"), dict) or bool(
        launch_config.get("metrics_config_path")
    )
    config = load_launch_metrics_config(launch_config) if custom else {}
    if not consumer_enabled(config, VLLM_CONNECTOR_CONSUMER):
        return {}

    result = {**config, "consumers": {VLLM_CONNECTOR_CONSUMER: True}}
    for kind, probes in _NATIVE.items():
        selected = {
            item.get("name"): item
            for item in config.get(kind) or []
            if isinstance(item, dict)
        }
        result[kind] = []
        for name, defaults in probes.items():
            if custom and name not in selected:
                continue
            alias = name.replace(".", "_")
            if kind == "counter":
                alias += "_total"
            result[kind].append(
                {
                    "name": name,
                    "prometheus_name": alias,
                    **defaults,
                    **selected.get(name, {}),
                }
            )
        for definition in DEFAULT_METRICS_CONFIG[kind]:
            name = definition["name"]
            # V2 issues all layer loads up front. Reuse only the V1 buckets,
            # never the name or semantics of the sum of overlapping durations.
            if name == "layerwise_batch_load_duration_sum_ms":
                name = "layerwise_batch_load_span_ms"
                definition = {
                    "name": name,
                    "documentation": (
                        "Time from first accepted layer load submission to "
                        "last wait completion in a batch (ms)"
                    ),
                    "buckets": definition["buckets"],
                }
            elif name not in _CONNECTOR_METRICS:
                continue
            if not custom or name in selected:
                result[kind].append({**definition, **selected.get(name, {})})
    return result


class StoreMetrics:
    """One process-local collector for the scheduler or a worker."""

    def __init__(self, launch_config: dict[str, Any], worker_rank: int | None):
        config = store_metrics_config(launch_config)
        self.rank = "scheduler" if worker_rank is None else worker_rank
        self.definitions = setup_ucm_metrics(config)
        enabled = [d for d in self.definitions if d.vllm_connector_enabled]
        self._definitions_by_name = {d.name: d for d in enabled}
        self._dynamic_bases = dynamic_label_bases(enabled)
        self.enabled = self._definitions_by_name.keys()
        self._flush_interval_s = max(
            float(launch_config.get("metrics_flush_interval_s", 1.0)), 0.0
        )
        self._next_flush_s = 0.0
        self.dispatcher = get_metrics_dispatcher(config) if self.enabled else None

    def force_next_flush(self) -> None:
        self._next_flush_s = 0.0

    @staticmethod
    def record_duration(name: str, elapsed_s: float) -> None:
        """The caller checks the allowlist before starting the timer."""
        ucmmetrics.update_stats(name, elapsed_s * 1000)

    def record(self, name: str, value: float = 1.0) -> None:
        if name in self.enabled:
            ucmmetrics.update_stats(name, value)

    def record_prefix(
        self, total: int, hbm: int, external: int, block_size: int
    ) -> None:
        if not self.enabled:
            return
        block_size = max(1, block_size)
        total = max(0, total)
        hbm = min(total, max(0, hbm))
        external = min(total - hbm, max(0, external))
        values = {
            "total_prefix_query_tokens_total": total,
            "gpu_hbm_hit_tokens_total": hbm,
            "ucm_hit_tokens_total": external,
            "total_prefix_query_blocks_total": total // block_size,
            "gpu_hbm_hit_blocks_total": hbm // block_size,
        }
        selected = {k: v for k, v in values.items() if k in self.enabled}
        if selected:
            ucmmetrics.update_stats(selected)

    def snapshot(self) -> UCMConnectorStats | None:
        if self.dispatcher is None:
            return None
        if self._flush_interval_s:
            now = time.monotonic()
            if now < self._next_flush_s:
                return None
            self._next_flush_s = now + self._flush_interval_s

        timer = "connector_get_kv_connector_stats_duration_ms"
        start = time.perf_counter() if timer in self.enabled else None
        self.dispatcher.drain_to_consumers()
        snapshot = self.dispatcher.get_stats_and_clear(VLLM_CONNECTOR_CONSUMER)
        if not any(snapshot):
            return None
        stats = UCMConnectorStats.from_ucm_snapshot(
            *snapshot,
            worker_rank=self.rank,
            metric_definitions=self.definitions,
            definitions_by_name=self._definitions_by_name,
            dynamic_bases=self._dynamic_bases,
        )
        if stats.is_empty():
            return None
        if start is not None:
            # Attach to this payload so an idle poll cannot seed the next one.
            stats.record({timer: (time.perf_counter() - start) * 1000})
        return stats
