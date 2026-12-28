"""Opt-in early prefetch entry point for the native vLLM V2 connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .connector_scheduler import UCMConnectorScheduler
from .connector_worker import UCMConnectorWorker
from .early_prefetch import EarlyConnectorScheduler
from .early_worker import EarlyConnectorWorker, EarlyPrefetchWorker
from .kv_cache_spec import RestorePolicy
from .runtime import UCMRuntimeContext
from .ucm_connector import UCMConnector as BaseConnector

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _select_components(
    context: UCMRuntimeContext,
    scheduler_cls: str | type | None = None,
    failure_policy: str | None = None,
) -> tuple[type[UCMConnectorScheduler], type[UCMConnectorWorker]]:
    config = context.launch_config
    store = config.get("store_config", {})
    enabled = config.get(
        "enable_early_prefetch", store.get("enable_early_prefetch", False)
    )
    if not isinstance(enabled, bool):
        raise TypeError("enable_early_prefetch must be a boolean")
    if not isinstance(config.get("use_prefetch", True), bool):
        raise TypeError("use_prefetch must be a boolean")

    if isinstance(scheduler_cls, type):
        scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
    queued = scheduler_cls == f"{__package__}.early_scheduler.EarlyScheduler"
    if not enabled or not context.use_prefetch:
        if queued:
            raise ValueError("READY scheduling requires early prefetch")
        return UCMConnectorScheduler, UCMConnectorWorker

    layer_window = context.use_layerwise and all(
        group.restore_policy is RestorePolicy.FA for group in context.spec.groups
    )
    if queued:
        if not layer_window or failure_policy != "fail":
            raise ValueError("READY scheduling requires layerwise FA and fail policy")
        from .early_scheduler import ReadyConnectorScheduler

        return ReadyConnectorScheduler, EarlyConnectorWorker
    return EarlyConnectorScheduler, (
        EarlyConnectorWorker if layer_window else EarlyPrefetchWorker
    )


class UCMConnector(BaseConnector):
    """Select the role implementation once and inherit V2's transfer lifecycle."""

    def _component_classes(
        self, vllm_config: VllmConfig
    ) -> tuple[type[UCMConnectorScheduler], type[UCMConnectorWorker]]:
        return _select_components(
            self.context,
            vllm_config.scheduler_config.scheduler_cls,
            vllm_config.kv_transfer_config.kv_load_failure_policy,
        )
