"""vLLM callbacks with base metadata and separate Scheduler/Worker state."""

from __future__ import annotations

import time
from functools import wraps
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)

from ucm.logger import init_logger

from .connector_scheduler import UCMConnectorScheduler
from .connector_worker import UCMConnectorWorker
from .protocol import UCMConnectorMetadata, UCMWorkerMetadata
from .runtime import UCMRuntimeContext, _load_launch_config

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _timed(callback):
    """Match the V1 callback wall clock, including calls that raise."""
    name = f"connector_{callback.__name__.lstrip('_')}_duration_ms"

    @wraps(callback)
    def timed(self, *args, **kwargs):
        metrics = self._store_metrics
        if metrics is None or name not in metrics.enabled:
            return callback(self, *args, **kwargs)
        start = time.perf_counter()
        try:
            return callback(self, *args, **kwargs)
        finally:
            metrics.record_duration(name, time.perf_counter() - start)

    return timed


class UCMConnector(KVConnectorBase_V1, SupportsHMA):
    # vLLM-Ascend gates layerwise hooks on composite KV layers (e.g.
    # DeepSeek-V4.1's v41_attn, which declares kv_transfer_cache_names) behind
    # these flags; UCMConnectorWorker resolves composite layer names to their
    # registered persistent layer IDs.
    supports_composite_kv_loads = True
    supports_composite_kv_saves = True
    _store_metrics = None
    _has_layer_dumps = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        if (
            len(kv_cache_config.kv_cache_groups) > 1
            and vllm_config.kv_transfer_config.kv_load_failure_policy != "fail"
        ):
            raise ValueError(
                "UCM v2 multi-group KV cache requires kv_load_failure_policy='fail'"
            )
        self.context = UCMRuntimeContext.from_vllm_config(
            vllm_config, role, kv_cache_config
        )
        # Register before the Store starts its background threads.
        from .store_metrics import StoreMetrics

        self._store_metrics = StoreMetrics(
            self.context.launch_config, self.context.worker_rank
        )
        graph_mode = vllm_config.compilation_config.cudagraph_mode
        has_full_graphs = (
            not vllm_config.model_config.enforce_eager
            and graph_mode is not None
            and graph_mode.has_full_cudagraphs()
        )
        speculative = vllm_config.speculative_config
        recompute_tokens = 1
        if has_full_graphs:
            recompute_tokens = 2 + (
                speculative.num_speculative_tokens if speculative is not None else 0
            )
        self.connector_scheduler = (
            UCMConnectorScheduler(
                self.context,
                recompute_tokens=recompute_tokens,
                metrics=self._store_metrics,
            )
            if role == KVConnectorRole.SCHEDULER
            else None
        )
        self.connector_worker = (
            UCMConnectorWorker(
                self.context,
                kv_cache_config,
                num_hidden_layers=vllm_config.model_config.hf_text_config.num_hidden_layers,
                metrics=self._store_metrics,
            )
            if role == KVConnectorRole.WORKER
            else None
        )

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: KVTransferConfig
    ) -> bool:
        return True

    @property
    def requires_kv_delivery(self):
        return False

    def get_kv_connector_stats(self):
        return self._store_metrics.snapshot()

    @classmethod
    def build_kv_connector_stats(cls, data=None):
        from ucm.integration.vllm.metrics import UCMConnectorStats

        return UCMConnectorStats(data=data) if data is not None else UCMConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls, vllm_config, metric_types, labelnames, per_engine_labelvalues
    ):
        from ucm.integration.vllm.metrics import UCM_HAS_PROM_METRICS, UCMPromMetrics
        from ucm.metrics_config import get_vllm_connector_metric_definitions

        from .store_metrics import store_metrics_config

        if not UCM_HAS_PROM_METRICS:
            return None
        config = store_metrics_config(_load_launch_config(vllm_config))
        definitions = get_vllm_connector_metric_definitions(config)
        if not definitions:
            return None
        return UCMPromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
            definitions=definitions,
        )

    def shutdown(self):
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()
        else:
            self.connector_worker.shutdown()

    def on_new_request(self, request: Request) -> None:
        self.connector_scheduler.on_new_request(request)

    def may_load_async(self, request: Request) -> bool:
        return False

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

    def has_pending_block_frees(self) -> bool:
        return (
            self.connector_scheduler is not None
            and self.connector_scheduler.has_pending_block_frees()
        )

    def has_pending_push_work(self) -> bool:
        return (
            self.connector_scheduler is not None
            and self.connector_scheduler.has_pending_push_work()
        )

    def reset_cache(self) -> bool:
        """Report the KV connector reset as failed: the Store keeps its entries.

        vLLM calls this from ``reset_prefix_cache(reset_connector=True)``, for
        example around a weight update. The Store cannot delete entries, so KV
        written before the reset would still be loaded, and vLLM counts the base
        class's ``None`` as a successful reset.
        """
        logger.warning(
            "UCM cannot clear its KV store, so the KV connector reset is reported "
            "as failed. If the model weights did not change, skip the connector "
            "reset (sleep(reset_connector=False), or "
            "pause_generation(clear_cache=False) followed by reset_prefix_cache()). "
            "After a weight update, start UCM on a new storage directory so KV "
            "computed with the old weights is not loaded."
        )
        return False

    @_timed
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    @_timed
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    @_timed
    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        self.connector_scheduler.update_connector_output(connector_output)

    def set_xfer_handshake_metadata(self, metadata):
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    @_timed
    def set_xfer_handshake_metadata_pp_aware(self, metadata):
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    @_timed
    def get_handshake_metadata(self):
        return self.connector_worker.get_handshake_metadata()

    @_timed
    def register_kv_caches(self, kv_caches):
        self.connector_worker.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.unregister_kv_caches()

    @_timed
    def bind_connector_metadata(self, connector_metadata):
        self.connector_worker.begin_step(connector_metadata)
        # Bulk loads can still use layerwise dumps on non-block-first layouts.
        self._has_layer_dumps = (
            any(req.dump_plans for req in connector_metadata.requests.values())
            and not self.connector_worker.layout.block_first_layout
        )
        super().bind_connector_metadata(connector_metadata)

    @_timed
    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()

    @_timed
    def start_load_kv(self, forward_context, **kwargs):
        if self.has_connector_metadata():
            self.connector_worker.start_load_kv(
                self._get_connector_metadata(),
                forward_context,
                **kwargs,
            )

    def wait_for_layer_load(self, layer_name):
        if self.connector_worker.has_layer_loads and self.has_connector_metadata():
            self._wait_for_layer_load(layer_name)

    @_timed
    def _wait_for_layer_load(self, layer_name):
        self.connector_worker.wait_for_layer_load(layer_name)

    def finish_forward(self):
        if self.has_connector_metadata():
            self.connector_worker.finish_forward(self._get_connector_metadata())

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self._has_layer_dumps and self.has_connector_metadata():
            self._save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    @_timed
    def _save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        self.connector_worker.save_kv_layer(
            self._get_connector_metadata(),
            layer_name,
            kv_layer,
            attn_metadata,
            **kwargs,
        )

    @_timed
    def wait_for_save(self):
        if self.has_connector_metadata():
            self.connector_worker.wait_for_save(self._get_connector_metadata())

    def get_transfer_results(self, finished_req_ids):
        if finished_req_ids and self._store_metrics is not None:
            self._store_metrics.force_next_flush()
        self.connector_worker.poll_finished()
        return KVConnectorTransferResults()

    @_timed
    def build_connector_worker_meta(self):
        return self.connector_worker.build_connector_worker_meta()

    @_timed
    def get_block_ids_with_load_errors(self):
        return self.connector_worker.get_block_ids_with_load_errors()

    @_timed
    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.connector_scheduler.update_state_after_alloc(request, num_external_tokens)

    @_timed
    def request_finished_all_groups(self, request, block_ids):
        if self._store_metrics is not None:
            self._store_metrics.force_next_flush()
        self.connector_scheduler.request_finished(request.request_id)
        return False, None


__all__ = [
    "UCMConnector",
    "UCMConnectorMetadata",
    "UCMWorkerMetadata",
    "UCMRuntimeContext",
]
