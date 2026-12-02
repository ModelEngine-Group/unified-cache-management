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
    block_entries = int(spec.block_size // spec.tokens_per_state)
    if device_type == "npu":
        from vllm_ascend.core.kv_cache_interface import (
            AscendSFAIndexerCacheSpec,
            AscendSlidingWindowMLASpec,
        )

        if isinstance(spec, AscendSlidingWindowMLASpec):
            block_entries = spec.storage_block_size
        elif isinstance(spec, AscendSFAIndexerCacheSpec):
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
    if hasattr(native_spec, "dcp_sharded"):
        return dcp_size if native_spec.dcp_sharded else 1
    # Older MRV2 versions declare DCP ownership through a helper.
    from vllm.v1.core.kv_cache_utils import dcp_world_size_for_kv_cache_spec

    return dcp_world_size_for_kv_cache_spec(native_spec, dcp_size)


def resolve_state_shard_ranks(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    spec: "UCMKVCacheSpec",
    topology: "ParallelTopology",
    *,
    device_type: str,
) -> dict[int, tuple[int, ...]]:
    """Read Ascend PCP Mamba State shard ranks for each (pcp_rank, tp_rank)."""
    if (
        device_type != "npu"
        or topology.pcp_size <= 1
        or not any(group.is_state_snapshot for group in spec.groups)
    ):
        return {}

    from vllm.model_executor.model_loader.utils import get_model_cls
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    model_cls = get_model_cls(vllm_config.model_config)
    get_sharding = getattr(model_cls, "get_mamba_state_sharding", None)
    if get_sharding is None:
        return {}

    declarations = tuple(
        get_sharding(vllm_config.parallel_config, tp_rank, pcp_rank)
        for pcp_rank in range(topology.pcp_size)
        for tp_rank in range(topology.tp_size)
    )
    state_shard_ranks = {}
    for group in spec.groups:
        if not group.is_state_snapshot:
            continue
        native_spec = kv_cache_config.kv_cache_groups[group.group_id].kv_cache_spec
        member_specs = (
            tuple(native_spec.kv_cache_specs.values())
            if isinstance(native_spec, UniformTypeKVCacheSpecs)
            else (native_spec,)
        )
        mamba_types = {member.mamba_type for member in member_specs}
        shardings = {
            tuple(declaration.get(mamba_type) for declaration in declarations)
            for mamba_type in mamba_types
        }
        if len(shardings) != 1:
            raise ValueError(
                f"Mamba cache group {group.group_id} has inconsistent state sharding"
            )
        (shards,) = shardings
        if all(shard is None for shard in shards):
            continue
        if any(shard is None for shard in shards):
            raise ValueError(
                f"Mamba cache group {group.group_id} has incomplete state sharding"
            )
        state_shard_ranks[group.group_id] = tuple(shard.shard_rank for shard in shards)
    return state_shard_ranks
