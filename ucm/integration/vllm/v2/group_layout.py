# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Registered HBM geometry and block/layer addressing, without chunk rules.

Each column describes a physical segment. StoreLayout chooses token ranges,
byte offsets and IO sizes; this module resolves block bases and converts token
ranges using the segments' physical storage granularity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

import numpy as np

from . import cache_view
from .cache_view import LayerView, MemorySegment

if TYPE_CHECKING:
    import torch

    from .kv_cache_spec import TensorDescriptor, UCMLayerSpec


@dataclass(frozen=True)
class GroupLayoutMetadata:
    """Registration-only facts about one complete local group block; no pointers."""

    sizes: tuple[int, ...]
    states_per_block: tuple[int, ...]
    supports_partial_tokens: bool
    tp_shards: int
    # Model-declared State partitions in PCP-major, TP-minor rank order.
    state_shard_ranks: tuple[int, ...] | None = None


class KVCacheGroupLayout:
    """One KV group's addressing facts, distilled once into columns.

    Resolve block IDs and layer selections to physical segment bases.
    StoreLayout chooses ranges and record packing; physical token-to-byte
    conversion lives here with the registered segment geometry.
    """

    def __init__(
        self,
        group_id: int,
        kv_caches: "Mapping[str, torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]]",
        *,
        layer_specs: "Sequence[UCMLayerSpec]",
        block_first_layout: bool,
        state_snapshot: bool,
        device_type: str = "npu",
    ) -> None:
        self.group_id = group_id
        self.layer_specs = tuple(
            sorted(layer_specs, key=lambda item: (item.layer_index, item.layer_name))
        )

        # Walk the group's layers once, in layer order.  One model layer
        # contributes several layer names (attn, indexer.k_cache, swa_cache,
        # compressor states all belong to layer 5), so layer_index is the
        # order key and the name is only a stable tiebreak within the same
        # layer -- the record layout must not depend on the config's
        # enumeration order.
        segment_layer_ids: list[int] | None = []
        base_ptrs: list[int] = []
        block_strides: list[int] = []
        states_per_block: list[int] = []
        payload_bytes: list[int] = []
        self.layer_views: dict[str, LayerView] = {}
        for layer in self.layer_specs:
            layer_view = cache_view.build_layer_view(
                kv_caches[layer.layer_name],
                layer,
                state_snapshot=state_snapshot,
                device_type=device_type,
            )
            self.layer_views[layer.layer_name] = layer_view
            segments = layer_view.segments
            if not segments:
                raise ValueError(
                    f"Layer {layer.layer_name} registered no addressable view"
                )
            # Ascend may split K/V or trim allocation padding before registering
            # these views. Only the CUDA/CPU ABI preserves descriptor geometry.
            if device_type != "npu" and layer.descriptor is not None:
                for segment in segments:
                    if segment.block_stride_bytes != layer.descriptor.block_stride:
                        raise ValueError(
                            f"Layer {layer.layer_name}: view block stride "
                            f"{segment.block_stride_bytes} disagrees with the "
                            f"declared {layer.descriptor.block_stride}"
                        )
            for segment in segments:
                segment_layer_ids.append(layer.layer_index)
                base_ptrs.append(segment.base_ptr)
                block_strides.append(segment.block_stride_bytes)
                states_per_block.append(segment.states_per_block)
                payload_bytes.append(segment.payload_bytes)

        self.supports_partial_tokens = all(
            layer_view.supports_partial_tokens
            for layer_view in self.layer_views.values()
        )
        if block_first_layout:
            segment = self._block_first_segment()
            if segment is not None:
                # Normalize the whole group to one indivisible IO segment.
                # Real layer declarations remain available for names/shards.
                segment_layer_ids = None
                base_ptrs = [segment.base_ptr]
                block_strides = [segment.block_stride_bytes]
                states_per_block = [segment.states_per_block]
                payload_bytes = [segment.payload_bytes]
                self.supports_partial_tokens = False

        # Flat columns carry the arithmetic; None denotes group-wide IO.
        self.segment_layer_ids = (
            np.asarray(segment_layer_ids, dtype=np.uint64)
            if segment_layer_ids is not None
            else None
        )
        self.base_ptrs = np.asarray(base_ptrs, dtype=np.uint64)
        self.block_strides = np.asarray(block_strides, dtype=np.uint64)
        self.states_per_block = np.asarray(states_per_block, dtype=np.uint64)
        self.payload_bytes = np.asarray(payload_bytes, dtype=np.uint64)

    def export_metadata(
        self, tp_size: int, *, state_shard_ranks: tuple[int, ...] | None = None
    ) -> GroupLayoutMetadata:
        """Export this stage's segment geometry for the shared Store layout."""
        from .kv_cache_spec import _spec_tp_shards

        tp_shards = lcm(
            *(
                _spec_tp_shards(layer.kv_cache_spec, tp_size)
                for layer in self.layer_specs
            )
        )
        return GroupLayoutMetadata(
            sizes=tuple(map(int, self.payload_bytes)),
            states_per_block=tuple(map(int, self.states_per_block)),
            supports_partial_tokens=self.supports_partial_tokens,
            tp_shards=tp_shards,
            state_shard_ranks=state_shard_ranks,
        )

    def _block_first_segment(self) -> MemorySegment | None:
        """Use CUDA/CPU BLHNC/BLNHC placement declarations directly.

        The native allocator places a group's descriptors consecutively
        from offset zero in one backing. GLM's special slot descriptors
        have layer-outer strides and do not qualify. Ascend never enters
        this path; its registered components use per-layer segments.
        """
        descriptors: dict[int, TensorDescriptor] = {}
        for layer in self.layer_specs:
            descriptor = layer.descriptor
            if descriptor is None:
                return None
            descriptors[id(descriptor)] = descriptor
        first_descriptor = min(descriptors.values(), key=lambda item: item.offset)
        if any(
            not 0 < descriptor.layer_stride <= descriptor.block_stride
            or descriptor.block_stride != first_descriptor.block_stride
            for descriptor in descriptors.values()
        ):
            return None
        first_segment = self.layer_views[first_descriptor.layers[0]].segments[0]
        end = max(
            descriptor.offset + len(descriptor.layers) * descriptor.layer_stride
            for descriptor in descriptors.values()
        )
        size = end - first_descriptor.offset
        return MemorySegment(
            base_ptr=first_segment.base_ptr,
            block_stride_bytes=first_descriptor.block_stride,
            states_per_block=1,
            bytes_per_state=size,
            payload_bytes=size,
            storage_base_ptr=first_segment.storage_base_ptr,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def segment_mask(self, layer_id: int | None = None) -> np.ndarray | None:
        """Select all registered segments of one model layer; None selects all."""
        if layer_id is None:
            return None
        if self.segment_layer_ids is None:
            raise ValueError(f"KV cache group {self.group_id} requires whole-group IO")
        return self.segment_layer_ids == np.uint64(layer_id)

    def resolve_ptrs(
        self,
        vllm_block_ids: Sequence[int] | np.ndarray,
        *,
        segment_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return [block, segment] bases, in caller-supplied block order."""
        vllm_block_ids = np.asarray(vllm_block_ids, dtype=np.uint64)
        segment_columns = slice(None) if segment_mask is None else segment_mask
        return (
            self.base_ptrs[None, segment_columns]
            + vllm_block_ids[:, None] * self.block_strides[None, segment_columns]
        )

    def tokens_to_bytes(
        self,
        tokens: np.ndarray,
        tokens_per_block: int,
        segment_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert token spans/displacements to [range, segment] byte counts.

        The caller supplies the logical block span; no chunk/window metadata is
        retained here. StoreLayout validates physical capability and entry
        alignment once when compiling the fixed ranges.
        """
        segment_columns = slice(None) if segment_mask is None else segment_mask
        return np.multiply.outer(
            tokens, self.payload_bytes[segment_columns]
        ) // np.uint64(tokens_per_block)
