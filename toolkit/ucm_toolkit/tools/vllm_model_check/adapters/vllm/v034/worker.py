# SPDX-License-Identifier: MIT
"""vLLM 0.34 worker hooks on top of the shared worker lifecycle."""

from __future__ import annotations

from vllm.config import set_current_vllm_config

from .... import protocol
from ..common.worker import ModelCheckWorkerBase
from . import native_cache


class ModelCheckWorker(ModelCheckWorkerBase):
    adapter_name = "v034"
    native_cache = native_cache

    def load_model(self, **kwargs):
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

        self.cleanup.enter_context(set_current_vllm_config(self.vllm_config))
        register_all_kvcache_specs(self.vllm_config)
        self.model = native_cache.make_model(
            self.vllm_config, allow_kpool_host_stub=self.device.type == "cpu"
        )

    def get_kv_cache_spec(self):
        # WorkerProc has already run the platform's block-size alignment hook.
        if self.rank == 0:
            print(
                f"[rank 0] KV alignment: {self.current_platform.update_block_size_for_backend.__module__}, "
                f"block_size={self.cache_config.block_size}, mamba_block_size={self.cache_config.mamba_block_size}",
                flush=True,
            )
        specs, self.head_partitions, self.draft_names = native_cache.collect_specs(
            self.vllm_config, self.model, self.args.ucm.connector
        )
        # vLLM can merge full and windowed layers into one FullAttentionSpec.
        # A stored None explicitly marks a full-attention layer.
        self.layer_windows = {
            name: getattr(spec, "sliding_window", None) for name, spec in specs.items()
        }
        return specs


for _rpc in protocol.WORKER_RPCS:
    if not callable(getattr(ModelCheckWorker, _rpc, None)):
        raise AssertionError(f"ModelCheckWorker must implement the {_rpc} RPC")
