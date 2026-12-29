# SPDX-License-Identifier: MIT
"""vLLM 0.35 worker hooks on top of the shared worker lifecycle."""

from __future__ import annotations

from vllm.config import set_current_vllm_config

from .... import protocol
from ..common.worker import ModelCheckWorkerBase
from . import layout, native_cache


class ModelCheckWorker(ModelCheckWorkerBase):
    adapter_name = "v035"
    native_cache = native_cache

    def load_model(self, **kwargs):
        # 0.35 resolves the KV manager kinds from the layer configs, so there
        # is no spec registration step to run here.
        layout.install_mamba_cache_mode(self.vllm_config.cache_config)
        self.cleanup.enter_context(set_current_vllm_config(self.vllm_config))
        self.model = native_cache.make_model(
            self.vllm_config, allow_kpool_host_stub=self.device.type == "cpu"
        )

    def get_kv_cache_layer_configs(self):
        # WorkerProc has already run the platform's block-size alignment hook.
        if self.rank == 0:
            print(
                f"[rank 0] KV alignment: {self.current_platform.update_block_size_for_backend.__module__}, "
                f"block_size={self.cache_config.block_size}, mamba_block_size={self.cache_config.mamba_block_size}",
                flush=True,
            )
        (
            layer_configs,
            self.head_partitions,
            self.draft_names,
        ) = native_cache.collect_layer_configs(
            self.vllm_config, self.model, self.args.ucm.connector
        )
        # vLLM can merge full and windowed layers into one FullAttentionSpec.
        # A stored None explicitly marks a full-attention layer.
        self.layer_windows = {
            name: getattr(layer_config.spec, "sliding_window", None)
            for name, layer_config in layer_configs.items()
        }
        return layer_configs

    def synchronize_device(self):
        # 0.35 adds this RPC and calls it from notify_kv_cache_ready. Host KV
        # buffers have no device work to wait for.
        if self.device.type == "cpu":
            return None
        return super().synchronize_device()

    def worker_config_view(self, config):
        # The oracle reads 0.34-shaped groups; vLLM and UCM keep the real config.
        return layout.worker_config_view(config)


for _rpc in protocol.WORKER_RPCS:
    if not callable(getattr(ModelCheckWorker, _rpc, None)):
        raise AssertionError(f"ModelCheckWorker must implement the {_rpc} RPC")
