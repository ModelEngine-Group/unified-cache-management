# SPDX-License-Identifier: MIT
"""Replace accelerator profiling with a budget for the synthetic workload."""

from __future__ import annotations

import copy

from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from ....case import worker_options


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

    def determine_available_memory(self):
        args = worker_options()
        if args.vllm.kv_mib is not None:
            return [args.vllm.kv_mib << 20] * len(self.specs)
        vllm_config = self.vllm_config
        pristine = getattr(self, "pristine_specs", self.specs)
        groups = planning.get_global_kv_cache_groups(vllm_config, pristine)
        builder = get_kv_cache_config_builder(vllm_config)
        budgets = []
        for specs in pristine:
            local = planning._project_kv_cache_groups_to_worker(groups, specs)
            per_request = planning._max_memory_usage_bytes_from_groups(
                builder, vllm_config, local
            )
            block_bytes = planning._pool_bytes_per_block_from_builder(
                builder, vllm_config, local
            )
            budgets.append(per_request * 2 + block_bytes * 4)
        return budgets
