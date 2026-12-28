"""Translate native cache groups, platform layouts and model conventions for V2."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from vllm.v1 import kv_cache_interface as kvi

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from .kv_cache_spec import UCMKVCacheSpec
    from .runtime import ParallelTopology


# Ascend 0.35 compatibility groups also expose the legacy kv_cache_spec.
# Select the API once, using the new group type as the discriminator.
_HAS_MANAGER_CONFIG = hasattr(kvi, "KVCacheGroup")
if _HAS_MANAGER_CONFIG:
    from vllm.v1.kv_cache_interface import KVCacheGroup
else:
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec as KVCacheGroup


@dataclass(frozen=True, slots=True)
class GroupPolicy:
    """Native group properties used only while building the UCM spec."""

    block_size: int
    dcp_sharded: bool
    kinds: frozenset[kvi.KVCacheSpecKind] = frozenset()
    sliding_window: int | None = None
    state_checkpoints: bool = False


def member_specs(group: KVCacheGroup) -> Collection[KVCacheSpec]:
    """Group declarations remain available even on an empty PP stage."""
    if _HAS_MANAGER_CONFIG:
        return group.distinct_specs
    return kvi.iter_layer_specs(group.kv_cache_spec)


def local_layer_specs(group: KVCacheGroup) -> Mapping[str, KVCacheSpec]:
    """Return the layer map for this PP stage before filtering shared layers."""
    if _HAS_MANAGER_CONFIG:
        return group.kv_cache_specs
    # In 0.34 an empty stage retains the global map. On nonempty stages
    # sharing aliases can appear in layer_names only.
    if not group.layer_names:
        return {}
    spec = group.kv_cache_spec
    if isinstance(spec, kvi.UniformTypeKVCacheSpecs):
        return spec.kv_cache_specs
    return dict.fromkeys(group.layer_names, spec)


def read_group_policy(group: KVCacheGroup, *, persistent: bool) -> GroupPolicy:
    source = group if _HAS_MANAGER_CONFIG else group.kv_cache_spec
    if not persistent:
        return GroupPolicy(source.block_size, source.dcp_sharded)
    if group.host_resident:
        raise NotImplementedError("UCM V2 does not support host-resident KV groups")

    members = member_specs(group)
    if _HAS_MANAGER_CONFIG:
        from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group
        from vllm.v1.core.single_type_kv_cache_manager import (
            DFlashSlidingWindowManager,
            RSWAManager,
            get_kv_cache_kind,
        )

        manager = group.manager_config
        # These managers can leave holes in otherwise ordinary FA/WA ranges.
        if issubclass(manager.manager_cls, (DFlashSlidingWindowManager, RSWAManager)):
            raise NotImplementedError(
                f"UCM V2 does not support {manager.manager_cls.__name__}"
            )
        # A group-wide query collapses mixed MLA and attention kinds.
        kinds = frozenset(get_kv_cache_kind(manager, (spec,)) for spec in members)
        window = getattr(manager.params, "sliding_window", None)
        checkpoints = is_mamba_prefix_caching_group(group)
    else:
        if any(isinstance(spec, kvi.RSWASpec) for spec in members):
            raise NotImplementedError("UCM V2 does not support RSWASpec")
        kinds = frozenset(kvi.get_kv_cache_spec_kind(spec) for spec in members)
        window = kvi.get_kv_cache_spec_sliding_window(source)
        checkpoints = kinds == {kvi.KVCacheSpecKind.MAMBA} and all(
            spec.mamba_cache_mode == "align" for spec in members
        )
    return GroupPolicy(
        block_size=source.block_size,
        dcp_sharded=source.dcp_sharded,
        kinds=kinds,
        sliding_window=window,
        state_checkpoints=checkpoints,
    )


def _is_mla(spec: KVCacheSpec, device_type: str) -> bool:
    if isinstance(spec, kvi.MLAAttentionSpec):
        return True
    if device_type == "npu":
        # Ascend still exposes its own sliding MLA class on 0.35.
        from vllm_ascend.core.kv_cache_interface import SlidingWindowMLASpec

        return isinstance(spec, SlidingWindowMLASpec)
    return not _HAS_MANAGER_CONFIG and isinstance(spec, kvi.SlidingWindowMLASpec)


def max_tp_shards(spec: KVCacheSpec, device_type: str) -> int | None:
    """None means every TP rank can own a distinct shard."""
    if isinstance(spec, kvi.MambaSpec):
        return 1 if spec.tp_replicated else None
    # 0.35 allows a single latent head to be sharded (e.g. indexer CP).
    if _HAS_MANAGER_CONFIG and spec.max_tp_shards is not None:
        return spec.max_tp_shards
    if _is_mla(spec, device_type):
        return 1
    return spec.max_tp_shards


def ascend_head_first(layout: str | None) -> bool:
    from vllm import envs

    # 0.34 reads the environment directly. 0.35 prefers the resolved layout.
    if not _HAS_MANAGER_CONFIG or layout is None:
        layout = envs.VLLM_KV_CACHE_LAYOUT
    return layout in ("LBHNC", "HND", "BLHNC")


def num_attn_modules(hf_config: Any) -> int:
    """Return the number of attention modules per decoder layer."""
    # Longcat has two attention modules per decoder layer.
    return 2 if getattr(hf_config, "model_type", None) == "longcat_flash" else 1


def layer_storage(spec: KVCacheSpec, device_type: str) -> tuple[int, bool]:
    """Physical rows per block and whether token slicing is forbidden."""
    if isinstance(spec, kvi.MambaSpec):
        return 1, True  # One indivisible checkpoint per page.
    block_entries = int(spec.num_states)
    if device_type == "npu":
        from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

        if isinstance(spec, AscendSFAIndexerCacheSpec):
            cp_size = getattr(spec, "indexer_cp_size", 1)
            local_entries = block_entries // cp_size
            return local_entries * spec.sfa_dcp_replicated_indexer_size, cp_size > 1
    return block_entries, False


def attention_view_order(
    spec: "KVCacheSpec", device_type: str, layer_name: str, config: KVCacheConfig
) -> Literal["BHNC", "BNHC"]:
    """Match the native worker's view ABI; physical ordering remains in strides."""
    if device_type != "npu":
        return "BHNC"
    # Ascend cache-only views keep upstream BHNC. MLA/SFA backends publish
    # BNHC independently of the ordinary GQA backend's layout setting.
    if isinstance(spec, kvi.HiddenStateCacheSpec) or "cache_only_layers" in layer_name:
        return "BHNC"
    if _is_mla(spec, device_type) or hasattr(spec, "get_packed_cache_layout"):
        return "BNHC"
    return "BHNC" if ascend_head_first(config.kv_cache_layout) else "BNHC"


def ascend_attention_component(
    tensor: torch.Tensor, spec: KVCacheSpec, component: int
) -> torch.Tensor:
    """Convert a BNHC backend component to BHNC without copying."""
    # MiniMax M3 INT8 packs BNHC keys and values with a BHNC scale.
    if component == 2 and hasattr(spec, "get_packed_cache_layout"):
        return tensor
    if component == 1 and getattr(spec, "cache_sparse_li_c4", False):
        tensor = tensor.view(*tensor.shape[:-2], -1)
    # MiniMax M3 indexer keys and scales omit the singleton head axis.
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(2)
    return tensor.transpose(1, 2)


def drop_eagle_block(config: VllmConfig) -> bool:
    """Only legacy speculators can fall back to dropping a trailing block."""
    if config.num_hash_lookahead_tokens:
        return False
    drop = getattr(config.speculative_config, "use_eagle_block_drop", None)
    return drop is not None and drop()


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
    sliding_window: int,
    hf_text_config: Any,
    device_type: str,
    num_attn_module: int,
) -> int:
    """Resolve logical history retention for one sliding-window layer."""
    tail_tokens = sliding_window
    if layer_name.endswith(".compressor.state_cache"):
        from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

        # DSV4: a restore boundary closes every compression group, so only
        # the overlap of the next group (window - ratio) is read again.
        layer_index = resolve_layer_index(
            layer_name,
            device_type,
            hf_text_config.num_hidden_layers,
            num_attn_module,
        )
        tail_tokens -= max(1, int(get_compress_ratios(hf_text_config)[layer_index]))
    if tail_tokens < 0:
        raise ValueError(f"Negative sliding tail for {layer_name}: {tail_tokens}")
    return tail_tokens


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

    head_parallel_ranks = tuple(
        tp_rank * topology.pcp_size + pcp_rank
        for pcp_rank in range(topology.pcp_size)
        for tp_rank in range(topology.tp_size)
    )
    state_shard_ranks: dict[int, tuple[int, ...]] = {}
    for group in spec.groups:
        if not group.is_state_snapshot:
            continue
        members = member_specs(kv_cache_config.kv_cache_groups[group.group_id])
        replicated_flags = {
            bool(getattr(member, "tp_replicated", False)) for member in members
        }
        if len(replicated_flags) != 1:
            raise ValueError(
                f"Mamba cache group {group.group_id} has inconsistent state sharding"
            )
        if not replicated_flags.pop():
            state_shard_ranks[group.group_id] = head_parallel_ranks
    return state_shard_ranks
