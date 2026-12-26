# SPDX-License-Identifier: MIT
"""KV families: what each kind of vLLM KV cache spec means for the oracle.

vLLM hands the model check one KVCacheSpec per layer, and the families differ in
the few questions the oracle has to ask: does a view hold Mamba state slots, is
it replicated across TP, how many blocks does one logical block span under DCP,
which workers must hold identical bytes, and how many tokens share one state.
Every answer lives here, so a new family is a new branch in classify() instead
of another isinstance chain in the verifier and the planner.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class KVFamily:
    """What one kind of KV cache spec means for the oracle."""

    is_state: bool
    tp_replicated: bool


def classify(spec) -> KVFamily:
    """Which family a concrete KV cache spec belongs to."""
    from vllm.v1.kv_cache_interface import (
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
    )

    return KVFamily(
        is_state=isinstance(spec, MambaSpec),
        tp_replicated=(
            isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
            or type(spec).__name__.endswith("MLASpec")
            or bool(getattr(spec, "tp_replicated", False))
        ),
    )


def align_precopy_needed(spec) -> bool:
    """Whether MRV2 pre-copies this spec's state before a load."""
    return (
        classify(spec).is_state and getattr(spec, "mamba_cache_mode", None) == "align"
    )


def unwrap_layer_spec(spec, layer_name: str | None = None):
    """Unwrap UniformTypeKVCacheSpecs to the concrete per-layer KVCacheSpec."""
    nested = getattr(spec, "kv_cache_specs", None)
    if isinstance(nested, dict) and nested:
        if layer_name is not None and layer_name in nested:
            return nested[layer_name]
        return next(iter(nested.values()))
    return spec


def _layer_index(layer_name: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", layer_name)
    return int(match.group(1)) if match else None


def effective_sliding_window(
    name: str,
    sliding_window: int,
    compress_ratios: list[int] | tuple[int, ...] | None,
) -> int:
    """DeepSeek-V4 only persists the overlap left by this layer's compressor."""
    if not compress_ratios or not name.endswith(".compressor.state_cache"):
        return sliding_window
    idx = _layer_index(name)
    if idx is None or not 0 <= idx < len(compress_ratios):
        return sliding_window
    return max(0, sliding_window - max(1, int(compress_ratios[idx])))


def tokens_per_state(spec) -> int:
    """Read concrete tokens_per_state/compress_ratio without hitting abstract stubs."""
    concrete = unwrap_layer_spec(spec)
    for attr in ("tokens_per_state", "compress_ratio"):
        try:
            value = getattr(concrete, attr, None)
        except NotImplementedError:
            continue
        if value is not None and int(value) > 0:
            return int(value)
    return 1


def group_dcp_size(spec, global_dcp_size: int) -> int:
    if global_dcp_size <= 1:
        return 1
    try:
        from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size

        if hasattr(spec, "dcp_sharded"):
            return max(
                1, resolve_dcp_kv_block_size(spec, global_dcp_size) // spec.block_size
            )
    except ImportError:
        pass
    try:
        from vllm.v1.core.kv_cache_utils import dcp_world_size_for_kv_cache_spec

        return max(1, int(dcp_world_size_for_kv_cache_spec(spec, global_dcp_size)))
    except ImportError:
        return global_dcp_size


def content_key(
    worker_config,
    layer_name: str,
    coords,
    *,
    num_blocks: int,
    leading_dim: int,
    head_partitions: dict[str, int] | None = None,
) -> tuple[int, int, int, str]:
    """Return a seed key shared ONLY by workers whose native KV bytes must match.

    Two workers share the same key if and only if they belong to the same PP
    stage, hold the same KV head partition, and hold the same sequence shard
    for this layer. Replicas therefore start with identical bytes (so whichever
    replica UCM picks as dump writer, every replica loads back exact bytes),
    while distinct shards start with distinct bytes (catching cross-rank mixups).
    """
    spec = None
    for group in worker_config.kv_cache_groups:
        if layer_name in group.layer_names:
            spec = unwrap_layer_spec(group.kv_cache_spec, layer_name)
            break

    family = classify(spec)
    if family.tp_replicated:
        tp_shard = 0
    else:
        max_tp_shards = (head_partitions or {}).get(layer_name)
        if max_tp_shards is None:
            max_tp_shards = getattr(spec, "max_tp_shards", None) or coords.tp_size
        tp_shards = min(coords.tp_size, int(max_tp_shards))
        tp_shard = coords.tp_rank * tp_shards // coords.tp_size

    # DCP-replicated tensors allocate num_blocks * dcp_size rows per rank,
    # holding the same full logical block across all DCP peers.
    rows_per_block = leading_dim // max(1, num_blocks)
    dcp_replicated = (
        getattr(spec, "sfa_dcp_replicated_indexer_size", 1) > 1
        if head_partitions is not None
        else rows_per_block > 1 and rows_per_block == coords.dcp_size
    )
    if family.is_state:
        # At TP=1 with PCP>1, HLA scopes state per PCP rank.
        seq_shard = coords.pcp_rank if coords.tp_size == 1 else 0
    elif dcp_replicated:
        seq_shard = 0
    else:
        group_dcp = group_dcp_size(spec, coords.dcp_size) if spec is not None else 1
        seq_shard = coords.dcp_rank if group_dcp > 1 else 0

    return (coords.pp_rank, tp_shard, seq_shard, layer_name)
