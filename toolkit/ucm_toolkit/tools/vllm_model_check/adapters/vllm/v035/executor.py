# SPDX-License-Identifier: MIT
"""Replace accelerator profiling with a budget for the synthetic workload."""

from __future__ import annotations

import copy

from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from ....case import worker_options


def _copy_layer_configs(configs):
    """Copy one worker's layer configs so in-place padding cannot leak back."""
    copied = {}
    for name, layer_config in configs.items():
        try:
            copied[name] = copy.deepcopy(layer_config)
        except Exception:
            copied[name] = copy.copy(layer_config)
    return copied


class ModelCheckExecutor(MultiprocExecutor):
    """Use the native worker lifecycle, message queues and output aggregation."""

    def get_kv_cache_layer_configs(self):
        configs = super().get_kv_cache_layer_configs()
        # The engine merges these configs once before profiling memory, and the
        # Ascend builders pad page sizes in place on the objects of the first
        # worker. Keep a pristine copy for the merge done by the tool.
        self.layer_configs = configs
        self.pristine_layer_configs = [_copy_layer_configs(one) for one in configs]
        return configs

    def determine_available_memory(self):
        args = worker_options()
        pristine = getattr(self, "pristine_layer_configs", None)
        if pristine is None:
            raise RuntimeError("EngineCore never asked the workers for layer configs")
        if args.vllm.kv_mib is not None:
            return [args.vllm.kv_mib << 20] * len(pristine)
        vllm_config = self.vllm_config
        groups = planning.get_global_kv_cache_groups(vllm_config, pristine)
        builder = get_kv_cache_config_builder(vllm_config)
        budgets = []
        for layer_configs in pristine:
            local = planning._project_kv_cache_groups_to_worker(groups, layer_configs)
            per_request = planning._max_memory_usage_bytes_from_groups(
                builder, vllm_config, local
            )
            block_bytes = planning._pool_bytes_per_block_from_builder(
                builder, vllm_config, local
            )
            budgets.append(per_request * 2 + block_bytes * 4)
        return budgets
