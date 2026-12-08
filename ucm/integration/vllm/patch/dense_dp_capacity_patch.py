"""Keep the launch-time local DP count when vLLM isolates a Dense replica."""

from functools import wraps
from inspect import signature

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported


def _uses_managed_mp(parallel):
    return (
        parallel.data_parallel_backend == "mp"
        and parallel.distributed_executor_backend in (None, "mp", "uni")
        and not parallel.data_parallel_external_lb
    )


@when_imported("vllm.v1.engine.utils")
def patch_mp_engine_launch(module):
    manager = getattr(module, "CoreEngineProcManager", None)
    if manager is None:
        return

    original = manager.__init__
    try:
        launch_signature = signature(original)
    except (TypeError, ValueError):
        return
    if not {"local_engine_count", "vllm_config"} <= launch_signature.parameters.keys():
        return

    @wraps(original)
    def init(self, *args, **kwargs):
        launch = launch_signature.bind(self, *args, **kwargs)
        launch.apply_defaults()
        local_count = launch.arguments["local_engine_count"]
        config = launch.arguments["vllm_config"]
        parallel = config.parallel_config
        if (
            local_count > 1
            and getattr(config.model_config, "is_moe", None) is False
            and _uses_managed_mp(parallel)
        ):
            # vLLM serializes this config when it starts each EngineCore.
            parallel._ucm_launch_local_dp_size = local_count
        return original(self, *args, **kwargs)

    patch_or_inject(manager, "__init__", init)


@when_imported("vllm.config.parallel")
def patch_independent_dp_reconfiguration(module):
    parallel_config = getattr(module, "ParallelConfig", None)
    method_name = "reconfigure_for_independent_dp_rank"
    original = getattr(parallel_config, method_name, None)
    if not callable(original):
        return

    @wraps(original)
    def reconfigure(self, *args, **kwargs):
        local_count = self.data_parallel_size_local
        if (
            local_count > 1
            and _uses_managed_mp(self)
            and not hasattr(self, "_ucm_launch_local_dp_size")
        ):
            # Also cover direct calls that bypass the engine launch manager.
            self._ucm_launch_local_dp_size = local_count
        return original(self, *args, **kwargs)

    patch_or_inject(parallel_config, method_name, reconfigure)
