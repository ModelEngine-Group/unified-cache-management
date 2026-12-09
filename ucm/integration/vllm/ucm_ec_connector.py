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
"""UCM-backed vLLM encoder-cache connector."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorRole,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_world_group,
)

from ucm.integration.vllm.ec.common import (
    DEFAULT_CHUNK_BYTES_KB,
    ECLoadSpec,
    ECTensorInfo,
    EncoderCacheLayout,
    EncoderCacheLayoutError,
    PendingSaveHandle,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMEncoderCacheError,
    UCMECWorkerMetadata,
    build_ec_hash_meta,
    get_video_pruning_spec,
    resolve_configured_encoder_widths,
    resolve_encoder_cache_layout,
)
from ucm.integration.vllm.ec.metrics import (
    EC_METRIC_NAMES,
    UCM_EC_HAS_PROM_METRICS,
    ECMetricsRecorder,
    UCMECConnectorStats,
    UCMECPromMetrics,
    build_ec_prom_metrics,
    get_ec_metric_definitions,
    has_ucm_kv_connector,
)
from ucm.integration.vllm.ec.scheduler import ECScheduler
from ucm.integration.vllm.ec.store_adapter import (
    UCMStoreV1Adapter,
    create_ucm_ec_store,
)
from ucm.integration.vllm.ec.worker import ECWorker
from ucm.logger import init_logger
from ucm.metrics_config import (
    MULTIPROC_CONSUMER,
    VLLM_CONNECTOR_CONSUMER,
    MetricDefinition,
    consumer_enabled,
    load_launch_metrics_config,
    setup_ucm_metrics,
)
from ucm.metrics_dispatcher import MetricsDispatcher, get_metrics_dispatcher
from ucm.observability import PrometheusStatsLogger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.metrics import (
        ECConnectorPromMetrics,
        ECConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _is_ec_save_rank() -> bool:
    return (
        get_pp_group().is_first_rank
        and get_tensor_model_parallel_rank() == 0
        and get_pcp_group().rank_in_group == 0
    )


def _resolve_worker_rank(role: ECConnectorRole) -> str:
    if role == ECConnectorRole.SCHEDULER:
        return "scheduler"
    try:
        return str(get_world_group().rank)
    except Exception:
        return str(get_tensor_model_parallel_rank())


class UCMECConnector(ECConnectorBase):
    """Thin role-routed ECConnectorBase facade for UCM encoder caching."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: ECConnectorRole,
    ) -> None:
        super().__init__(vllm_config, role)
        self.config = UCMECConfig.from_vllm_config(vllm_config)
        self.layout = self.config.layout
        self._worker_rank = _resolve_worker_rank(role)
        self._setup_ec_metrics(vllm_config, role)
        self._store = UCMStoreV1Adapter(
            self.config,
            vllm_config,
            role,
            metrics=self._metrics,
        )
        self._scheduler: ECScheduler | None = None
        self._worker: ECWorker | None = None

        save_rank = False
        if role == ECConnectorRole.SCHEDULER:
            self._scheduler = ECScheduler(
                self.config,
                vllm_config,
                self._store,
                is_producer=self.is_producer,
                is_consumer=self.is_consumer,
                metrics=self._metrics,
            )
        elif role == ECConnectorRole.WORKER:
            save_rank = _is_ec_save_rank()
            self._worker = ECWorker(
                self.config,
                self._store,
                is_producer=self.is_producer,
                is_consumer=self.is_consumer,
                is_save_rank=save_rank,
                metrics=self._metrics,
            )
        else:
            raise ValueError(f"Unknown ECConnectorRole: {role!r}")

        logger.info(
            "Initialized UCMECConnector: role=%s, producer=%s, consumer=%s, "
            "epd=%s, dtype=%s, chunk_bytes=%d, pruning=%s, "
            "configured_hidden_dim=%s, configured_hidden_dims=%s, save_rank=%s, "
            "metrics=%s, store_metrics_owner=%s",
            role.name,
            self.is_producer,
            self.is_consumer,
            self.config.enable_epd_disaggregate,
            self.layout.dtype,
            self.layout.chunk_bytes,
            self.config.pruning_spec,
            self.config.configured_hidden_dim,
            self.config.configured_hidden_dims or None,
            save_rank,
            self._metrics.enabled,
            "ec" if self._include_store_metrics else "kv",
        )

    def _setup_ec_metrics(
        self, vllm_config: VllmConfig, role: ECConnectorRole
    ) -> None:
        self._vllm_metrics_enabled = False
        self._include_store_metrics = not has_ucm_kv_connector(vllm_config)
        self._store_metric_definitions: list[MetricDefinition] = []
        self._metrics_dispatcher: MetricsDispatcher | None = None
        self._stats_logger: PrometheusStatsLogger | None = None

        launch_cfg = self.config.metrics_launch_config
        self._metrics_config = load_launch_metrics_config(launch_cfg)
        vllm_on = bool(self._metrics_config) and consumer_enabled(
            self._metrics_config, VLLM_CONNECTOR_CONSUMER
        )
        multiproc_on = bool(self._metrics_config) and consumer_enabled(
            self._metrics_config, MULTIPROC_CONSUMER
        )
        ec_defs = get_ec_metric_definitions(
            self._metrics_config,
            include_store_metrics=self._include_store_metrics,
        )
        self._metrics = ECMetricsRecorder(
            rank=self._worker_rank,
            enabled=bool(ec_defs) and (vllm_on or multiproc_on),
            buffer_local=vllm_on,
            mirror_to_ucmmetrics=multiproc_on,
        )
        self._vllm_metrics_enabled = bool(ec_defs) and vllm_on

        if not (vllm_on or multiproc_on):
            return

        if self._include_store_metrics:
            self._store_metric_definitions = [
                d for d in ec_defs if d.name not in EC_METRIC_NAMES
            ]
            setup_ucm_metrics(self._metrics_config)
            self._metrics_dispatcher = get_metrics_dispatcher(
                self._metrics_config
            )
        elif multiproc_on:
            # UCM KV connector owns the process-wide PrometheusStatsLogger
            # lifecycle when coexisting; EC only ensures its stats exist in
            # ucmmetrics and mirrors updates into it.
            setup_ucm_metrics(self._metrics_config)
            return

        if multiproc_on:
            engine_id = str(
                getattr(vllm_config.ec_transfer_config, "engine_id", "ec")
            )
            worker_id = (
                f"{engine_id}_{self._worker_rank}"
                if role == ECConnectorRole.WORKER
                else engine_id
            )
            served_model = getattr(
                vllm_config.model_config,
                "served_model_name",
                getattr(vllm_config.model_config, "model", "unknown"),
            )
            self._stats_logger = PrometheusStatsLogger(
                served_model, worker_id, self._metrics_config
            )

    def _require_metadata(self) -> UCMECConnectorMetadata:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, UCMECConnectorMetadata):
            raise TypeError(
                "UCMECConnector expected UCMECConnectorMetadata, got "
                f"{type(metadata).__name__}."
            )
        return metadata

    # ==============================
    # Scheduler-side forwarders
    # ==============================

    def bind_encoder_cache_query(
        self, query: Callable[[Request, int], int | None]
    ) -> None:
        assert self._scheduler is not None
        self._scheduler.bind_encoder_cache_query(query)

    def on_new_request(self, request: Request) -> None:
        assert self._scheduler is not None
        self._scheduler.on_new_request(request)

    def ensure_cache_available(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> bool:
        assert self._scheduler is not None
        return self._scheduler.ensure_cache_available(
            request, num_computed_tokens
        )

    def requires_encoder_cache_readmission(
        self, request: Request, input_id: int
    ) -> bool:
        assert self._scheduler is not None
        return self._scheduler.requires_encoder_cache_readmission(
            request, input_id
        )

    def has_cache_item(self, identifier: str) -> bool:
        assert self._scheduler is not None
        return self._scheduler.has_cache_item(identifier)

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        assert self._scheduler is not None
        self._scheduler.update_state_after_alloc(request, index)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMECConnectorMetadata:
        assert self._scheduler is not None
        return self._scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(
        self, connector_output: ECConnectorOutput
    ) -> None:
        assert self._scheduler is not None
        self._scheduler.update_connector_output(connector_output)

    def take_unavailable_requests(self) -> set[str]:
        assert self._scheduler is not None
        return self._scheduler.take_unavailable_requests()

    def request_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self._scheduler is not None
        return self._scheduler.request_finished(request)

    # ==============================
    # Worker-side forwarders
    # ==============================

    def start_save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        if not (self.config.enable_epd_disaggregate and self.is_producer):
            self._worker.start_save_caches(
                encoder_cache, UCMECConnectorMetadata()
            )
            return
        if not self._worker.is_save_rank or encoder_cache is None:
            self._worker.start_save_caches(
                encoder_cache, UCMECConnectorMetadata()
            )
            return
        self._worker.start_save_caches(encoder_cache, self._require_metadata())

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        self._worker.start_load_caches(encoder_cache, self._require_metadata())

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        self._worker.save_caches(encoder_cache, mm_hash)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        assert self._worker is not None
        return self._worker.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> UCMECWorkerMetadata | None:
        assert self._worker is not None
        return self._worker.build_connector_worker_meta()

    # ==============================
    # Metrics & observability
    # ==============================

    def get_ec_connector_stats(self) -> ECConnectorStats | None:
        if not self._vllm_metrics_enabled:
            return None
        stats = self._metrics.snapshot_and_reset()
        if (
            self._include_store_metrics
            and self._metrics_dispatcher is not None
            and self._store_metric_definitions
        ):
            self._metrics_dispatcher.drain_to_consumers()
            counter_stats, gauge_stats, histogram_stats = (
                self._metrics_dispatcher.get_stats_and_clear(
                    VLLM_CONNECTOR_CONSUMER
                )
            )
            store_stats = UCMECConnectorStats.from_ucm_snapshot(
                counter_stats,
                gauge_stats,
                histogram_stats,
                worker_rank=self._worker_rank,
                metric_definitions=self._store_metric_definitions,
            )
            if not store_stats.is_empty():
                stats = (
                    store_stats
                    if stats is None
                    else stats.aggregate(store_stats)
                )
        if stats is None or stats.is_empty():
            return None
        return stats

    @classmethod
    def build_ec_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> ECConnectorStats | None:
        return (
            UCMECConnectorStats(data=data)
            if data is not None
            else UCMECConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> ECConnectorPromMetrics | None:
        return build_ec_prom_metrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

    # ==============================
    # Shared lifecycle
    # ==============================

    def reset(self) -> None:
        if self._scheduler is not None:
            self._scheduler.reset()
        if self._worker is not None:
            self._worker.reset()

    def shutdown(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown()
        if self._worker is not None:
            self._worker.shutdown()
        stats_logger = getattr(self, "_stats_logger", None)
        if stats_logger is not None:
            stats_logger.shutdown()
            self._stats_logger = None
        self.clear_connector_metadata()


__all__ = [
    "DEFAULT_CHUNK_BYTES_KB",
    "EC_METRIC_NAMES",
    "ECLoadSpec",
    "ECTensorInfo",
    "ECMetricsRecorder",
    "EncoderCacheLayout",
    "EncoderCacheLayoutError",
    "PendingSaveHandle",
    "UCMECConfig",
    "UCMECConnector",
    "UCMECConnectorMetadata",
    "UCMECConnectorStats",
    "UCMECPromMetrics",
    "UCMECWorkerMetadata",
    "UCMEncoderCacheError",
    "UCMStoreV1Adapter",
    "UCM_EC_HAS_PROM_METRICS",
    "build_ec_hash_meta",
    "build_ec_prom_metrics",
    "create_ucm_ec_store",
    "get_ec_metric_definitions",
    "get_video_pruning_spec",
    "has_ucm_kv_connector",
    "resolve_configured_encoder_widths",
    "resolve_encoder_cache_layout",
]
