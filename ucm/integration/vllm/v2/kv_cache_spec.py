"""Shared KV policy and Worker declarations parsed from native configuration.

Group/chunk specs are shared by Scheduler and Worker. Layer specs describe
native placement, storage granularity and view-axis conventions for Worker
registration; they carry no tensor pointers or resolved memory segments.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import lcm
from typing import TYPE_CHECKING, Any, Literal

from vllm.v1.kv_cache_interface import KVCacheSpecKind

from ucm.logger import init_logger

from .engine_compat import (
    GroupPolicy,
    attention_view_order,
    layer_storage,
    local_layer_specs,
    max_tp_shards,
    member_specs,
    read_group_policy,
    resolve_layer_index,
    sliding_tail_tokens,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


class RestorePolicy(Enum):
    """How a stored group must be restored, derived from its native spec."""

    FA = "FA"  # full-attention groups
    WA = "WA"  # sliding-window groups that store a window tail
    STATE = "State"  # mamba state snapshot groups


_SLIDING_KINDS = frozenset(
    (KVCacheSpecKind.SLIDING_WINDOW, KVCacheSpecKind.SLIDING_WINDOW_MLA)
)
_SUPPORTED_KINDS = frozenset(
    (
        KVCacheSpecKind.FULL_ATTENTION,
        KVCacheSpecKind.MLA_ATTENTION,
        KVCacheSpecKind.SINK_FULL_ATTENTION,
        KVCacheSpecKind.SLIDING_WINDOW,
        KVCacheSpecKind.SLIDING_WINDOW_MLA,
        KVCacheSpecKind.MAMBA,
    )
)


@dataclass(frozen=True)
class TensorDescriptor:
    """One native ``KVCacheTensor`` declaration, as handed over.

    Layer ``layers[l]``'s block ``b`` starts at ``offset + l *
    layer_stride + b * block_stride`` bytes into the backing.
    """

    layers: tuple[str, ...]
    offset: int
    layer_stride: int
    block_stride: int


@dataclass(frozen=True)
class UCMLayerSpec:
    """Worker declaration; storage_block_size counts cache entries (one for State)."""

    layer_name: str
    layer_index: int
    kv_cache_spec: "KVCacheSpec"
    storage_block_size: int
    num_blocks: int
    # The native placement declaration for this layer.
    descriptor: "TensorDescriptor | None" = None
    # The worker backend's logical attention axes, before view normalization.
    attention_view_order: Literal["BHNC", "BNHC"] = "BHNC"
    max_tp_shards: int | None = None
    # State checkpoints and TP-striped indexer pages cannot be sliced by token.
    whole_block_only: bool = False


def _parse_descriptors(
    kv_cache_tensors: Sequence[object],
) -> dict[str, TensorDescriptor]:
    """Index the worker's native placement declarations by registered owner."""
    descriptor_by_layer_name = {}
    for native_tensor in kv_cache_tensors:
        descriptor = TensorDescriptor(
            layers=tuple(native_tensor.layers),
            offset=native_tensor.offset,
            layer_stride=native_tensor.layer_stride,
            block_stride=native_tensor.block_stride,
        )
        for layer_name in descriptor.layers:
            descriptor_by_layer_name[layer_name] = descriptor
    return descriptor_by_layer_name


def is_block_first_layout(kv_cache_config: "KVCacheConfig", device_type: str) -> bool:
    """Interpret the native allocation layout, before binding actual tensors."""
    if device_type not in ("cuda", "cpu"):
        return False
    from vllm.v1.kv_cache_layout import KVCacheLayout

    native_layout = KVCacheLayout[kv_cache_config.kv_cache_layout]
    return native_layout.is_block_outermost and native_layout.is_block_compact


def parse_layer_specs(
    spec: UCMKVCacheSpec,
    kv_cache_config: "KVCacheConfig",
    *,
    num_hidden_layers: int,
    shared_layer_names: Collection[str] = (),
) -> dict[int, tuple[UCMLayerSpec, ...]]:
    """Parse this Worker's persistent layer declarations, without tensor access."""
    descriptor_by_layer_name = _parse_descriptors(kv_cache_config.kv_cache_tensors)
    shared_layers = set(shared_layer_names)
    layer_specs_by_group = {}
    for group in spec.groups:
        if group.restore_policy is None:
            continue
        native_group = kv_cache_config.kv_cache_groups[group.group_id]
        layer_specs = []
        for layer_name, native_spec in local_layer_specs(native_group).items():
            if layer_name in shared_layers:
                continue
            layer_storage_block_size, whole_block_only = layer_storage(
                native_spec, spec.device_type
            )
            layer_specs.append(
                UCMLayerSpec(
                    layer_name=layer_name,
                    layer_index=resolve_layer_index(
                        layer_name,
                        spec.device_type,
                        num_hidden_layers,
                        spec.num_attn_module,
                    ),
                    kv_cache_spec=native_spec,
                    max_tp_shards=max_tp_shards(native_spec, spec.device_type),
                    whole_block_only=whole_block_only,
                    storage_block_size=layer_storage_block_size,
                    num_blocks=kv_cache_config.num_blocks,
                    descriptor=descriptor_by_layer_name.get(layer_name),
                    attention_view_order=attention_view_order(
                        native_spec, spec.device_type, layer_name, kv_cache_config
                    ),
                )
            )
        if layer_specs:
            layer_specs_by_group[group.group_id] = tuple(layer_specs)
    return layer_specs_by_group


@dataclass(frozen=True)
class UCMKVCacheGroupSpec:
    """Native local block capacity and its effective logical token span."""

    group_id: int
    block_size: int
    kinds: frozenset[KVCacheSpecKind]
    # SWA history length; None for groups without tail semantics.
    tail_tokens: int | None = None
    # Only groups vLLM lists in prefix_cacheable_group_ids are stored.
    is_persistent: bool = True
    # True when this group actually uses DCP: one block then covers
    # block_size * dcp_size logical tokens, following the scheduler helper.
    dcp_sharded: bool = True
    dcp_size: int = 1

    @property
    def block_token_span(self) -> int:
        return self.block_size * (self.dcp_size if self.dcp_sharded else 1)

    @property
    def is_sliding_window(self) -> bool:
        return not self.kinds.isdisjoint(_SLIDING_KINDS)

    @property
    def is_state_snapshot(self) -> bool:
        return KVCacheSpecKind.MAMBA in self.kinds

    @property
    def restore_policy(self) -> RestorePolicy | None:
        """Normalize native kinds into UCM restore semantics."""
        if not self.is_persistent:
            return None
        if self.is_state_snapshot:
            return RestorePolicy.STATE
        if self.is_sliding_window:
            return RestorePolicy.WA if (self.tail_tokens or 0) > 0 else None
        return RestorePolicy.FA


@dataclass(frozen=True)
class UCMKVCacheSpec:
    """Stored groups and the global logical token span of one UCM object.

    Default chunk_size is the LCM of stored groups' effective block spans.
    Explicit non-DCP FA slices may divide a block and must align to entries.
    Engine scheduler granularity is a parser diagnostic, not stored metadata.
    """

    groups: tuple[UCMKVCacheGroupSpec, ...]
    chunk_size: int
    device_type: str
    # Attention modules per decoder layer, for layer ids (Longcat has 2).
    num_attn_module: int = 1
    # vLLM blocks one UCM chunk's window spans in each group, indexed by the
    # native group ID (0 = the group stores nothing). Scheduler and worker
    # share it.
    blocks_per_chunk: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "blocks_per_chunk",
            tuple(
                _group_blocks_per_chunk(group, self.chunk_size) for group in self.groups
            ),
        )


def _group_blocks_per_chunk(group: UCMKVCacheGroupSpec, chunk_size: int) -> int:
    """vLLM blocks one UCM chunk's window spans (0 = the group stores nothing).

    HMA's ``tail_blocks`` with the one generalization v2 needs: a tail
    that does not divide the block still keeps its partial head block
    (ceil, not HMA's floor).  A state snapshot is one indivisible
    checkpoint page; a full-attention UCM chunk spans every vLLM block it
    covers, or one slice of a vLLM block when it is smaller.
    """
    restore_policy = group.restore_policy
    if restore_policy is None:
        return 0
    if restore_policy is RestorePolicy.STATE:
        return 1
    tokens_per_block = group.block_token_span
    span = group.tail_tokens if restore_policy is RestorePolicy.WA else chunk_size
    return (span + tokens_per_block - 1) // tokens_per_block


def _validate_group_policy(group_id: int, policy: GroupPolicy) -> None:
    unsupported = policy.kinds - _SUPPORTED_KINDS
    if unsupported:
        raise TypeError(
            f"Unsupported KV cache kinds in group {group_id}: {unsupported}"
        )
    if KVCacheSpecKind.MAMBA in policy.kinds:
        if len(policy.kinds) != 1:
            raise TypeError(f"Mamba and attention specs cannot share group {group_id}")
        if not policy.state_checkpoints:
            raise ValueError("connector v2 requires Mamba prefix checkpoints")
    if not policy.kinds.isdisjoint(_SLIDING_KINDS) and policy.sliding_window is None:
        raise ValueError(f"Group {group_id} has no common sliding window")


def _group_sliding_tail_tokens(
    layer_names: Collection[str],
    sliding_window: int,
    hf_text_config: Any,
    device_type: str,
    num_attn_module: int,
) -> int | None:
    """Empty PP stages learn the tail from the owning stage at handshake."""
    if not layer_names:
        return None
    tail_sizes = {
        sliding_tail_tokens(
            name, sliding_window, hf_text_config, device_type, num_attn_module
        )
        for name in layer_names
    }
    if len(tail_sizes) != 1:
        raise ValueError(f"Group has inconsistent tail sizes {sorted(tail_sizes)}")
    return tail_sizes.pop()


def _select_chunk_size(
    groups: Sequence[UCMKVCacheGroupSpec],
    scheduler_block_size: int,
    requested_chunk_size: int | None,
    tokens_per_state: Mapping[int, int],
    dcp_size: int,
) -> int:
    stored_groups = tuple(group for group in groups if group.restore_policy is not None)
    if requested_chunk_size is None:
        # Choose once, after resolving DCP spans. Scratch/zero-tail groups
        # do not constrain an object that never stores them.
        chunk_size = (
            lcm(*(group.block_token_span for group in stored_groups))
            if stored_groups
            else scheduler_block_size
        )
    else:
        chunk_size = requested_chunk_size
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
    for group in stored_groups:
        span = group.block_token_span
        if (
            dcp_size == 1
            and group.restore_policy is RestorePolicy.FA
            and chunk_size < span
        ):
            if span % chunk_size or chunk_size % tokens_per_state[group.group_id]:
                raise ValueError(
                    f"FA group {group.group_id}: chunk_size {chunk_size} "
                    f"must divide its block span {span} and be a multiple of "
                    f"its tokens_per_state={tokens_per_state[group.group_id]}"
                )
        elif chunk_size % span:
            if dcp_size > 1:
                raise ValueError(
                    f"CP UCM chunks must contain whole distributed KV pages: group {group.group_id} span {span} must divide chunk_size {chunk_size}"
                )
            raise ValueError(
                f"Group {group.group_id} block span {span} must divide chunk_size {chunk_size}"
            )
        if group.restore_policy is RestorePolicy.WA and chunk_size < group.tail_tokens:
            raise ValueError(
                f"WA group {group.group_id}: chunk_size {chunk_size} "
                f"must cover its tail_tokens {group.tail_tokens}"
            )
    return chunk_size


def parse_kv_cache_config(
    kv_cache_config: "KVCacheConfig",
    *,
    scheduler_block_size: int,
    hf_text_config: Any,
    chunk_size: int | None = None,
    dcp_size: int = 1,
    device_type: str = "npu",
    num_attn_module: int = 1,
    defer_chunk_size: bool = False,
) -> UCMKVCacheSpec:
    """Compile group persistence and restore policy on scheduler and worker.

    No physical row counts, placement descriptors or layer layouts are parsed.
    hf_text_config supplies the DSV4 compressor ratios the native specs do not
    carry. vLLM's prefix_cacheable_group_ids selects the groups UCM stores;
    rebuilding scratch caches belongs to the engine. Native group positions
    remain block-table IDs, including non-persistent and empty PP groups.
    """
    device_type = device_type.lower()
    native_groups = kv_cache_config.kv_cache_groups
    if not native_groups:
        raise ValueError("kv_cache_config.kv_cache_groups must not be empty")
    group_specs: list[UCMKVCacheGroupSpec] = []
    # Groups vLLM does not list as prefix-cacheable (scratch rings, replayed
    # windows) are not stored.
    stored_group_ids = set(kv_cache_config.prefix_cacheable_group_ids)
    # Tokens one KV row covers in compressed attention (vLLM's
    # tokens_per_state, 1 when not compressed). Not about Mamba state.
    # A slice of a vLLM block must hold whole rows.
    tokens_per_state: dict[int, int] = {}
    for group_id, native_group in enumerate(native_groups):
        is_persistent = group_id in stored_group_ids
        policy = read_group_policy(native_group, persistent=is_persistent)
        _validate_group_policy(group_id, policy)
        tail_tokens = None
        if policy.sliding_window is not None:
            tail_tokens = _group_sliding_tail_tokens(
                local_layer_specs(native_group).keys(),
                policy.sliding_window,
                hf_text_config,
                device_type,
                num_attn_module,
            )
        if is_persistent and not defer_chunk_size and chunk_size is not None:
            tokens_per_state[group_id] = lcm(
                *(
                    max(int(spec.tokens_per_state), 1)
                    for spec in member_specs(native_group)
                )
            )
        group_dcp_size = dcp_size if is_persistent and policy.dcp_sharded else 1
        group_specs.append(
            UCMKVCacheGroupSpec(
                group_id=group_id,
                block_size=policy.block_size,
                kinds=policy.kinds,
                tail_tokens=tail_tokens,
                is_persistent=is_persistent,
                dcp_sharded=group_dcp_size > 1,
                dcp_size=group_dcp_size,
            )
        )
    selected_chunk_size = (
        scheduler_block_size
        if defer_chunk_size
        else _select_chunk_size(
            group_specs,
            scheduler_block_size,
            chunk_size,
            tokens_per_state,
            dcp_size,
        )
    )
    spec = UCMKVCacheSpec(
        tuple(group_specs),
        selected_chunk_size,
        device_type,
        num_attn_module,
    )
    for group_spec, blocks_per_chunk in zip(spec.groups, spec.blocks_per_chunk):
        logger.info(
            "UCM group=%d kinds=%s persistent=%s block_size=%d block_token_span=%d "
            "tail=%s blocks_per_chunk=%d",
            group_spec.group_id,
            sorted(kind.value for kind in group_spec.kinds),
            group_spec.is_persistent,
            group_spec.block_size,
            group_spec.block_token_span,
            group_spec.tail_tokens,
            blocks_per_chunk,
        )
    logger.info(
        "UCM spec initialized: scheduler_block_size=%d chunk_size=%d device=%s",
        scheduler_block_size,
        selected_chunk_size,
        device_type,
    )
    return spec


def groups_by_restore_policy(
    spec: UCMKVCacheSpec,
) -> dict[RestorePolicy, tuple[UCMKVCacheGroupSpec, ...]]:
    """Restore policies in dispatch order, each with the groups it stores.

    FA holds the full-attention groups; WA the sliding groups that
    re-store a window tail (tail 0 groups store nothing); State the
    mamba snapshot groups. Absent restore policies are omitted, and
    dispatch plans index groups in this order.
    """

    return {
        restore_policy: groups
        for restore_policy in RestorePolicy
        if (
            groups := tuple(
                group for group in spec.groups if group.restore_policy is restore_policy
            )
        )
    }
