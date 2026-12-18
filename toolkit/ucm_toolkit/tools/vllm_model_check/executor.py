# SPDX-License-Identifier: MIT
"""Replace accelerator profiling with a budget for the synthetic workload."""

from __future__ import annotations

from math import lcm

from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig

from .native_cache import set_workload
from .run import resolve_schedule_plan, worker_options


class ModelCheckExecutor(MultiprocExecutor):
    """Use the native worker lifecycle, message queues and output aggregation."""

    def get_kv_cache_specs(self):
        self.specs = super().get_kv_cache_specs()
        return self.specs

    def determine_available_memory(self):
        # EngineCore has resolved the layout across PP stages by this point.
        # Size the workload before it builds the final per-worker KV plans.
        args = worker_options()
        engine = self.vllm_config
        groups = planning.get_global_kv_cache_groups(engine, self.specs)
        if args.auto_align_chunks:
            geometry = KVCacheConfig(
                num_blocks=0, kv_cache_tensors=[], kv_cache_groups=groups
            )
            geometry = kv_cache_utils.generate_scheduler_kv_cache_config([geometry])
            if len(groups) == 1:
                engine.cache_config.block_size = groups[0].kv_cache_spec.block_size
            block, hash_size = kv_cache_utils.resolve_kv_cache_block_sizes(
                geometry, engine
            )
            alignment = kv_cache_utils.resolve_cache_hit_alignment_tokens(
                geometry, engine, block, hash_size
            )
            tokens, batch, _, _ = resolve_schedule_plan(
                requested_tokens=args.tokens,
                requested_batch=args.max_num_batched_tokens,
                hit_alignment=lcm(block, alignment, args.chunk_size or 1),
                prefix_percent=args.prefix_percent,
                auto_align_chunks=args.auto_align_chunks,
                max_model_len=engine.model_config.max_model_len,
            )
            set_workload(engine, tokens, batch)
            self.collective_rpc("set_workload", args=(tokens, batch))

        if args.kv_mib is not None:
            return [args.kv_mib << 20] * len(self.specs)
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
