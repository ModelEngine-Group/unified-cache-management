"""READY admission with a single layerwise V2 connector pair."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .connector_scheduler import UCMConnectorScheduler
from .connector_worker import UCMConnectorWorker
from .early_prefetch import EarlyConnectorScheduler
from .early_worker import EarlyConnectorWorker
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
    """Require a matching vLLM scheduler before opening a Store on either role."""
    if isinstance(scheduler_cls, type):
        scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
    if scheduler_cls != f"{__package__}.early_scheduler.EarlyScheduler":
        raise ValueError("READY requires EarlyScheduler. Use ucm_connector for stock V2.")
    config = context.launch_config
    for flag in ("use_prefetch", "use_layerwise"):
        if not isinstance(config.get(flag, True), bool):
            raise TypeError(f"{flag} must be a boolean")
    if not context.use_prefetch:
        raise ValueError("READY requires use_prefetch")
    if not context.use_layerwise or any(
        group.restore_policy is not RestorePolicy.FA for group in context.spec.groups
    ):
        raise ValueError("READY requires layerwise FA")
    if failure_policy != "fail":
        raise ValueError("READY requires the fail policy for KV load failures")
    return EarlyConnectorScheduler, EarlyConnectorWorker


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
