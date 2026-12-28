# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Engine, platform and model-specific KV cache compatibility rules.

Collects all vLLM / vllm-ascend and model-specific layout quirks in one flat
module so kv_cache_spec.py and runtime.py stay focused on generic KV geometry
and runtime contracts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from .kv_cache_spec import UCMKVCacheSpec
    from .runtime import ParallelTopology


def num_attn_modules(hf_config: Any) -> int:
    """Return the number of attention modules per decoder layer."""
    # Longcat has two attention modules per decoder layer.
    return 2 if getattr(hf_config, "model_type", None) == "longcat_flash" else 1


def storage_block_size(spec: "KVCacheSpec", device_type: str) -> int:
    """Physical attention entries per block, including native DCP replicas."""
    block_entries = int(spec.num_states)
    if device_type == "npu":
        from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

        if isinstance(spec, AscendSFAIndexerCacheSpec):
            block_entries *= spec.sfa_dcp_replicated_indexer_size
    return block_entries


def attention_view_order(
    spec: "KVCacheSpec", device_type: str, layer_name: str
) -> Literal["BHNC", "BNHC"]:
    """Match the native worker's view ABI; physical ordering remains in strides."""
    if device_type != "npu":
        return "BHNC"
    from vllm import envs
    from vllm.v1.kv_cache_interface import (
        HiddenStateCacheSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
    )

    # Ascend cache-only views keep upstream BHNC. MLA/SFA backends publish
    # BNHC independently of the ordinary GQA backend's layout setting.
    if isinstance(spec, HiddenStateCacheSpec) or "cache_only_layers" in layer_name:
        return "BHNC"
    if isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
        return "BNHC"
    return "BHNC" if envs.VLLM_KV_CACHE_LAYOUT in ("LBHNC", "HND") else "BNHC"


def resolve_layer_index(
    layer_name: str,
    device_type: str,
    num_hidden_layers: int,
    num_attn_module: int = 1,
) -> int:
    """Ascend MTP uses local IDs; upstream uses global IDs."""
    from vllm.model_executor.models.utils import extract_layer_index

    layer_index = extract_layer_index(layer_name, num_attn_module)
    if device_type.lower() == "npu" and "mtp" in layer_name.split("."):
        if layer_index < num_hidden_layers:
            layer_index += num_hidden_layers
    return layer_index


def sliding_tail_tokens(
    layer_name: str,
    spec: "KVCacheSpec",
    hf_text_config: Any,
    device_type: str,
    num_attn_module: int,
) -> int:
    """Resolve logical history retention for one sliding-window layer."""
    tail_tokens = spec.sliding_window
    if layer_name.endswith(".compressor.state_cache"):
        # DSV4: a restore boundary closes every compression group, so only
        # the overlap of the next group (window - ratio) is read again.
        layer_index = resolve_layer_index(
            layer_name,
            device_type,
            hf_text_config.num_hidden_layers,
            num_attn_module,
        )
        tail_tokens -= max(1, int(hf_text_config.compress_ratios[layer_index]))
    if tail_tokens < 0:
        raise ValueError(f"Negative sliding tail for {layer_name}: {tail_tokens}")
    return tail_tokens


def group_dcp_world_size(native_spec: "KVCacheSpec", dcp_size: int) -> int:
    """Resolve whether a native group shards blocks across DCP ranks."""
    return dcp_size if native_spec.dcp_sharded else 1


def shared_kv_cache_layers(vllm_config: "VllmConfig") -> frozenset[str]:
    """Return layer names that alias another layer's KV cache."""
    compilation_config = getattr(vllm_config, "compilation_config", None)
    forward_context = getattr(compilation_config, "static_forward_context", None)
    if not forward_context:
        return frozenset()
    return frozenset(
        layer_name
        for layer_name, layer in forward_context.items()
        if getattr(layer, "kv_sharing_target_layer_name", None)
    )


def resolve_state_shard_ranks(
    kv_cache_config: "KVCacheConfig",
    spec: "UCMKVCacheSpec",
    topology: "ParallelTopology",
    *,
    device_type: str,
) -> dict[int, tuple[int, ...]]:
    """Resolve Ascend PCP Mamba State shard ranks for each (pcp_rank, tp_rank).

    In vllm-ascend 0.34.0+, non-replicated Mamba/GDN/KDA state groups shard
    heads across TP x PCP with rank ``tp_rank * pcp_size + pcp_rank``
    (see ``vllm_ascend.ops.head_parallel`` and ``glm5next.kda``).
    """
    if (
        device_type != "npu"
        or topology.pcp_size <= 1
        or not any(group.is_state_snapshot for group in spec.groups)
    ):
        return {}

    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    head_parallel_ranks = tuple(
        tp_rank * topology.pcp_size + pcp_rank
        for pcp_rank in range(topology.pcp_size)
        for tp_rank in range(topology.tp_size)
    )
    state_shard_ranks: dict[int, tuple[int, ...]] = {}
    for group in spec.groups:
        if not group.is_state_snapshot:
            continue
        native_spec = kv_cache_config.kv_cache_groups[group.group_id].kv_cache_spec
        member_specs = (
            tuple(native_spec.kv_cache_specs.values())
            if isinstance(native_spec, UniformTypeKVCacheSpecs)
            else (native_spec,)
        )
        replicated_flags = {
            bool(getattr(member, "tp_replicated", False)) for member in member_specs
        }
        if len(replicated_flags) != 1:
            raise ValueError(
                f"Mamba cache group {group.group_id} has inconsistent state sharding"
            )
        if not replicated_flags.pop():
            state_shard_ranks[group.group_id] = head_parallel_ranks
    return state_shard_ranks
