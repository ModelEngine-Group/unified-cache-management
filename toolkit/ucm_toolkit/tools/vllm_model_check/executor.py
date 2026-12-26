# SPDX-License-Identifier: MIT
"""Replace accelerator profiling with a budget for the synthetic workload."""

from __future__ import annotations

from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from .run import worker_options


class ModelCheckExecutor(MultiprocExecutor):
    """Use the native worker lifecycle, message queues and output aggregation."""

    def get_kv_cache_specs(self):
        self.specs = super().get_kv_cache_specs()
        return self.specs

    def determine_available_memory(self):
        args = worker_options()
        if args.kv_mib is not None:
            return [args.kv_mib << 20] * len(self.specs)
        engine = self.vllm_config
        groups = planning.get_global_kv_cache_groups(engine, self.specs)
        builder = get_kv_cache_config_builder(engine)
        budgets = []
        for specs in self.specs:
            local = planning._project_kv_cache_groups_to_worker(groups, specs)
            per_request = planning._max_memory_usage_bytes_from_groups(
                builder, engine, local
            )
            block_bytes = planning._pool_bytes_per_block_from_builder(
                builder, engine, local
            )
            budgets.append(per_request * 2 + block_bytes * 4)
        return budgets
