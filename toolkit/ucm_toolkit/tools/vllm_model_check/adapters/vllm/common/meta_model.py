# SPDX-License-Identifier: MIT
"""Build vLLM 0.34 models on meta without materializing weights."""

from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import ExitStack
from unittest.mock import patch


class _HostBackendStub:
    """Answers the HCCL comm-name lookup when a host group has no NPU backend."""

    def get_hccl_comm_name(self, local_rank):
        return f"ucm_model_check_host_{local_rank}"


class _HostGroupProxy:
    """Process-group view that answers _get_backend() for a missing NPU backend."""

    def __init__(self, group):
        self._group = group

    def _get_backend(self, device):
        try:
            return self._group._get_backend(device)
        except (RuntimeError, AttributeError):
            return _HostBackendStub()

    def __getattr__(self, name):
        return getattr(self._group, name)


def _unwrap_host_group(group):
    return group._group if isinstance(group, _HostGroupProxy) else group


class _HostCoordinatorProxy:
    """Group-coordinator view whose device group tolerates a missing NPU backend."""

    def __init__(self, coordinator):
        self._coordinator = coordinator

    @property
    def device_group(self):
        return _HostGroupProxy(self._coordinator.device_group)

    def __getattr__(self, name):
        return getattr(self._coordinator, name)


def make_model(vllm_config, *, allow_kpool_host_stub: bool = False):
    import torch
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    class MetaPlacement(torch.overrides.TorchFunctionMode):
        """Keep weights and scales on meta even when constructors force a device."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            device = kwargs.get("device")
            if "device" in kwargs and (
                isinstance(device, int) or (func is torch.empty and device is None)
            ):
                kwargs["device"] = torch.device("meta")
            if isinstance(device, (str, torch.device)) and torch.device(
                device
            ).type in ("cuda", "npu"):
                kwargs["device"] = torch.device("meta")
            if (
                func is torch.Tensor.to
                and len(args) > 1
                and isinstance(args[1], (str, torch.device))
                and torch.device(args[1]).type in ("cuda", "npu")
            ):
                args = (args[0], torch.device("meta"), *args[2:])
            return func(*args, **kwargs)

    with (
        set_default_torch_dtype(vllm_config.model_config.dtype),
        torch.device("meta"),
        MetaPlacement(),
        ExitStack() as model_patches,
    ):
        architectures = vllm_config.model_config.architectures or ()
        if any(name.startswith("DeepseekV41") for name in architectures):
            if vllm_config.device_config.device_type == "npu":
                if (
                    importlib.util.find_spec(
                        "vllm_ascend.models.deepseek_v41.engram.embedding"
                    )
                    is not None
                ):
                    from vllm_ascend.models.deepseek_v41.engram.embedding import (
                        AscendParallelEngramEmbedding as EngramEmbedding,
                    )
                else:
                    from vllm_ascend.models.deepseek_v41 import (
                        ParallelEngramEmbedding as EngramEmbedding,
                    )
            else:
                from vllm.models.deepseek_v41.common import engram

                EngramEmbedding = engram.ParallelEngramEmbedding
                model_patches.enter_context(
                    patch.object(engram, "is_uva_available", lambda: True)
                )

            def meta_engram_weights(embedding):
                dtype = getattr(embedding, "storage_dtype", torch.float8_e4m3fn)
                codes = torch.empty(
                    (embedding.part_num_embeddings, embedding.dim),
                    dtype=dtype,
                    device="meta",
                )
                scales = None
                if dtype != torch.bfloat16:
                    scales = torch.empty(
                        (
                            embedding.part_num_embeddings,
                            embedding.dim // embedding.block_size,
                        ),
                        dtype=getattr(embedding, "scale_dtype", torch.uint8),
                        device="meta",
                    )
                return codes, scales

            model_patches.enter_context(
                patch.object(EngramEmbedding, "_allocate_weights", meta_engram_weights)
            )

        if vllm_config.device_config.device_type == "cuda" and any(
            name.startswith("Qwen4Exp") for name in architectures
        ):
            from vllm.models.qwen4_exp.nvidia import ngram_embedding

            model_patches.enter_context(
                patch.object(
                    ngram_embedding,
                    "Qwen4ExpPLEPinnedHostEmbedding",
                    ngram_embedding.Qwen4ExpPLEDeviceEmbedding,
                )
            )

        if vllm_config.device_config.device_type == "npu":
            from vllm_ascend.distributed import parallel_state as ascend_ps

            if any(name.startswith("Qwen4Exp") for name in architectures):
                from vllm_ascend.models.qwen4_exp.ple_embedding import (
                    AscendPLEHostEmbedding,
                )

                def meta_ple_weight(self, num_embeddings, embedding_dim, dtype):
                    return torch.empty(
                        (num_embeddings, embedding_dim), dtype=dtype, device="meta"
                    )

                model_patches.enter_context(
                    patch.object(
                        AscendPLEHostEmbedding,
                        "allocate_embedding_weight",
                        meta_ple_weight,
                    )
                )

            if ascend_ps._MC2 is not None:
                model_patches.enter_context(
                    patch.object(ascend_ps._MC2, "device_group", None)
                )

            try:
                from vllm_ascend.ops.fused_moe import token_dispatcher as ascend_td
            except ImportError:
                ascend_td = None

            dispatcher = getattr(ascend_td, "MoETokenDispatcher", None)
            ep_group = getattr(dispatcher, "ep_group", None)
            host_ep_group = ep_group if isinstance(ep_group, property) else None
            host_mc2_group = getattr(ascend_td, "get_mc2_group", None)
            if not callable(host_mc2_group):
                host_mc2_group = None

            if host_ep_group is not None:

                def host_ep_group_property(self):
                    return _HostGroupProxy(host_ep_group.fget(self))

                model_patches.enter_context(
                    patch.object(
                        dispatcher,
                        "ep_group",
                        property(host_ep_group_property),
                    )
                )
            if host_mc2_group is not None:

                def host_mc2_coordinator():
                    return _HostCoordinatorProxy(host_mc2_group())

                model_patches.enter_context(
                    patch.object(ascend_td, "get_mc2_group", host_mc2_coordinator)
                )
            if host_ep_group is not None or host_mc2_group is not None:
                host_get_rank = torch.distributed.get_rank
                model_patches.enter_context(
                    patch.object(
                        torch.distributed,
                        "get_rank",
                        lambda group=None: host_get_rank(_unwrap_host_group(group)),
                    )
                )
            elif int(os.environ.get("RANK", "0")) == 0:
                print(
                    "[rank 0] Note: MoE host stub skipped: token_dispatcher "
                    "exposes no ep_group property or get_mc2_group",
                    flush=True,
                )

            try:
                from vllm_ascend.ascend_forward_context import set_mc2_tokens_capacity
            except ImportError:
                set_mc2_tokens_capacity = None
            if set_mc2_tokens_capacity is None:
                if int(os.environ.get("RANK", "0")) == 0:
                    print(
                        "[rank 0] Note: MC2 token capacity not seeded: "
                        "ascend_forward_context.set_mc2_tokens_capacity missing",
                        flush=True,
                    )
            else:
                spec_tokens = getattr(
                    getattr(vllm_config, "speculative_config", None),
                    "num_speculative_tokens",
                    0,
                )
                set_mc2_tokens_capacity(
                    vllm_config,
                    vllm_config.scheduler_config.max_num_seqs,
                    1 + int(spec_tokens or 0),
                )

            if (
                allow_kpool_host_stub
                and any(name.startswith("Glm5Next") for name in architectures)
                and importlib.util.find_spec("cann_ops_transformer") is None
            ):
                from vllm_ascend.attention.indexer_kpool import (
                    Glm5NextKPoolIndexerBackend,
                )

                if int(os.environ.get("RANK", "0")) == 0:
                    print(
                        "[rank 0] Note: stubbing Glm5NextKPoolIndexerBackend._init_cann_ops "
                        "for host meta build (cann_ops_transformer absent)",
                        flush=True,
                    )
                model_patches.enter_context(
                    patch.object(
                        Glm5NextKPoolIndexerBackend,
                        "_init_cann_ops",
                        lambda self: None,
                    )
                )

        model = initialize_model(vllm_config)
        if vllm_config.speculative_config is not None:
            from vllm.distributed import get_pp_group
            from vllm.model_executor.model_loader import base_loader
            from vllm.model_executor.model_loader import utils as loader_utils

            use_pp = vllm_config.parallel_config.pipeline_parallel_size > 1
            if getattr(vllm_config.speculative_config, "uses_aux_hidden_states", False):
                from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
                    set_eagle3_aux_hidden_state_layers,
                )

                set_eagle3_aux_hidden_state_layers(
                    model, vllm_config.speculative_config, use_pp
                )

            is_last_pp_rank = (not use_pp) or get_pp_group().is_last_rank
            if is_last_pp_rank:
                if vllm_config.device_config.device_type == "npu":
                    from vllm_ascend.worker.v2.spec_decode import init_speculator
                else:
                    from vllm.v1.worker.gpu.spec_decode import init_speculator

                noop = lambda *args, **kwargs: None
                model_patches.enter_context(
                    patch.object(base_loader, "process_weights_after_loading", noop)
                )
                model_patches.enter_context(
                    patch.object(loader_utils, "process_weights_after_loading", noop)
                )
                if hasattr(base_loader, "finalize_layerwise_processing"):
                    model_patches.enter_context(
                        patch.object(base_loader, "finalize_layerwise_processing", noop)
                    )
                if vllm_config.device_config.device_type == "npu":
                    try:
                        from vllm_ascend.models import quarot_utils
                    except ImportError:
                        quarot_utils = None
                    if quarot_utils is not None and hasattr(
                        quarot_utils, "align_draft_weights"
                    ):
                        model_patches.enter_context(
                            patch.object(quarot_utils, "align_draft_weights", noop)
                        )
                    for mod_name in (
                        "vllm_ascend.models.qwen3_dspark",
                        "vllm_ascend.models.kimi_k3.kimi_k3_dspark",
                        "vllm_ascend.models.glm5_dspark",
                        "vllm_ascend.models.qwen3_dflash2",
                    ):
                        mod = sys.modules.get(mod_name)
                        if mod is not None and hasattr(mod, "align_draft_weights"):
                            model_patches.enter_context(
                                patch.object(mod, "align_draft_weights", noop)
                            )

                speculator = init_speculator(vllm_config, torch.device("cpu"), None)
                speculator.load_model(model)
                draft_layers = speculator.draft_attn_layer_names
                if not draft_layers:
                    raise ValueError("Speculative draft registered no attention layers")
                if any(not param.is_meta for param in speculator.model.parameters()):
                    raise RuntimeError("Draft model materialized weights outside meta")
                model._ucm_test_speculator = speculator

    if any(not param.is_meta for param in model.parameters()):
        raise RuntimeError("Model construction materialized weights outside meta")
    return model
