"""Keep the launch-time local DP count when vLLM isolates a Dense replica."""

from functools import wraps

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported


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
            and self.data_parallel_backend == "mp"
            and self.distributed_executor_backend in (None, "mp", "uni")
            and not self.data_parallel_external_lb
        ):
            # Keep the capacity divisor before vLLM switches to DP=1.
            self._ucm_launch_local_dp_size = local_count
        return original(self, *args, **kwargs)

    patch_or_inject(parallel_config, method_name, reconfigure)
