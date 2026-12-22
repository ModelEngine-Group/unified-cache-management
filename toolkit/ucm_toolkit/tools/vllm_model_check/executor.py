# SPDX-License-Identifier: MIT
"""Replace accelerator profiling with a budget for the synthetic workload."""

from __future__ import annotations

import copy

from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from .native_cache import raise_cache_capacity_to_store_minimum
from .run import worker_options


def _copy_specs(specs):
    """Copy the specs of one worker so in-place page padding cannot leak back."""
    copied = {}
    for name, spec in specs.items():
        try:
            copied[name] = copy.deepcopy(spec)
        except Exception:
            copied[name] = copy.copy(spec)
    return copied


class ModelCheckExecutor(MultiprocExecutor):
    """Use the native worker lifecycle, message queues and output aggregation."""

    def get_kv_cache_specs(self):
        self.specs = super().get_kv_cache_specs()
        # The engine merges these specs once before profiling memory, and the
        # Ascend builders pad page sizes in place on the spec objects of the
        # first worker. Keep a pristine copy for the merge done by the tool.
        self.pristine_specs = [_copy_specs(one) for one in self.specs]
        return self.specs

    def initialize_from_config(self, kv_cache_configs):
        # The scheduler-side Store joins the workers' Cache domain, so its
        # budget must match what the workers compute for the same configs.
        for kv_cache_config in kv_cache_configs:
            raise_cache_capacity_to_store_minimum(
                self.vllm_config, kv_cache_config, label="scheduler"
            )
        return super().initialize_from_config(kv_cache_configs)

    def determine_available_memory(self):
        args = worker_options()
        if args.kv_mib is not None:
            return [args.kv_mib << 20] * len(self.specs)
        engine = self.vllm_config
        pristine = getattr(self, "pristine_specs", self.specs)
        groups = planning.get_global_kv_cache_groups(engine, pristine)
        builder = get_kv_cache_config_builder(engine)
        budgets = []
        for specs in pristine:
            local = planning._project_kv_cache_groups_to_worker(groups, specs)
            per_request = planning._max_memory_usage_bytes_from_groups(
                builder, engine, local
            )
            block_bytes = planning._pool_bytes_per_block_from_builder(
                builder, engine, local
            )
            budgets.append(per_request * 2 + block_bytes * 4)
        return budgets
