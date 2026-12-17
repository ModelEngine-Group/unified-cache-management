"""Compile complete distributed blocks into a ready-to-use group store layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .group_layout import GroupLayoutMetadata, KVCacheGroupLayout
    from .kv_cache_spec import UCMKVCacheGroupSpec, UCMKVCacheSpec
    from .runtime import ParallelRank, ParallelTopology


class UCMShard(NamedTuple):
    head_shard: int
    dcp_shard: int
    pp_rank: int


def shard_replicas(
    topology: ParallelTopology,
    pp_rank: int,
    tp_shards: int,
    dcp_sharded: bool,
    *,
    state_shard_ranks: tuple[int, ...] | None = None,
) -> dict[UCMShard, tuple[ParallelRank, ...]]:
    """Group workers holding the same head and token partitions."""
    from .runtime import ParallelRank

    owners: dict[UCMShard, list[ParallelRank]] = {}
    for pcp_rank in range(topology.pcp_size):
        for tp_rank in range(topology.tp_size):
            dcp_shard = 0
            if dcp_sharded and topology.dcp_size > 1:
                # vLLM constructs DCP groups over (PP, TP, PCP) order.
                dcp_shard = (tp_rank * topology.pcp_size + pcp_rank) % topology.dcp_size
            head_shard = tp_rank * tp_shards // topology.tp_size
            if state_shard_ranks is not None:
                head_shard = state_shard_ranks[pcp_rank * topology.tp_size + tp_rank]
            shard = UCMShard(head_shard, dcp_shard, pp_rank)
            owners.setdefault(shard, []).append(
                ParallelRank(tp_rank, pp_rank, pcp_rank)
            )
    return {shard: tuple(ranks) for shard, ranks in sorted(owners.items())}


@dataclass(frozen=True)
class GroupStoreLayout:
    """Final local IO sizes and offsets within a complete distributed chunk."""

    spec: UCMKVCacheSpec
    group_id: int
    group_layout: KVCacheGroupLayout | None
    shard: UCMShard | None
    replica_index: int | None
    replica_count: int
    # Matrices: [blocks in this chunk/window, local segments].
    # HBM offsets are relative to each segment's local block base.
    segment_byte_offsets_in_block: np.ndarray
    chunk_segment_bytes: np.ndarray
    # Store offsets within the complete policy object.
    chunk_segment_offsets: np.ndarray
    whole_chunk_nbytes: int
    # Segment byte size -> count across all shards, before rank-local slicing.
    segment_size_counts: dict[int, int]

    @property
    def group(self) -> UCMKVCacheGroupSpec:
        return self.spec.groups[self.group_id]

    @classmethod
    def build(
        cls,
        kv_cache_spec: UCMKVCacheSpec,
        group_id: int,
        group_layout: KVCacheGroupLayout | None,
        parallel_topology: ParallelTopology,
        parallel_rank: ParallelRank,
        metadata_by_stage: Mapping[int, GroupLayoutMetadata],
        *,
        group_store_offset: int = 0,
    ) -> GroupStoreLayout:
        """Assemble a full block, expand to a chunk, then create the final layout."""
        group_spec = kv_cache_spec.groups[group_id]
        blocks_per_chunk = kv_cache_spec.blocks_per_chunk[group_id]
        if group_spec.restore_policy is None or blocks_per_chunk <= 0:
            raise ValueError(f"KV cache group {group_id} is not stored")
        global_block_sizes, global_states_per_block = [], []
        local_segment_start, local_segment_count, local_shard = 0, 0, None
        replica_index: int | None = None
        replica_count = 0
        owners = {
            shard: replicas
            for pp_rank, metadata in metadata_by_stage.items()
            for shard, replicas in shard_replicas(
                parallel_topology,
                pp_rank,
                metadata.tp_shards,
                group_spec.dcp_sharded,
                state_shard_ranks=metadata.state_shard_ranks,
            ).items()
        }
        for ucm_shard, replica_ranks in sorted(owners.items()):
            metadata = metadata_by_stage[ucm_shard.pp_rank]
            if parallel_rank in replica_ranks:
                local_segment_start = len(global_block_sizes)
                local_segment_count = len(metadata.sizes)
                local_shard = ucm_shard
                replica_index = replica_ranks.index(parallel_rank)
                replica_count = len(replica_ranks)
            global_block_sizes.extend(metadata.sizes)
            global_states_per_block.extend(metadata.states_per_block)
        block_token_span = group_spec.block_token_span
        block_token_counts = np.full(
            blocks_per_chunk, block_token_span, dtype=np.uint64
        )
        block_token_offsets = np.zeros(blocks_per_chunk, dtype=np.uint64)
        if group_spec.is_sliding_window:
            remainder = group_spec.tail_tokens % block_token_span
            if remainder:
                block_token_counts[0] = remainder
                block_token_offsets[0] = block_token_span - remainder
        elif (
            not group_spec.is_state_snapshot
            and kv_cache_spec.chunk_size < block_token_span
        ):
            block_token_counts[0] = kv_cache_spec.chunk_size
        block_segment_bytes = np.asarray(global_block_sizes, dtype=np.uint64)
        block_segment_states = np.asarray(global_states_per_block, dtype=np.uint64)
        for token_count in block_token_counts:
            if token_count != block_token_span:
                if not all(
                    meta.supports_partial_tokens for meta in metadata_by_stage.values()
                ):
                    raise ValueError(
                        f"KV cache group {group_id} requires whole-block access: "
                        f"its KV layout is not token-contiguous for {int(token_count)}-token slices"
                    )
                if (
                    token_count * block_segment_states % np.uint64(block_token_span)
                ).any():
                    raise ValueError(
                        f"Token ranges must align with stored states in group {group_id}"
                    )
        chunk_segment_bytes = (
            block_token_counts[:, None]
            * block_segment_bytes[None, :]
            // np.uint64(block_token_span)
        )
        chunk_segment_offsets = (
            np.cumsum(chunk_segment_bytes).reshape(chunk_segment_bytes.shape)
            - chunk_segment_bytes
        )
        sizes, counts = np.unique(chunk_segment_bytes, return_counts=True)
        local_segment_slice = slice(
            local_segment_start, local_segment_start + local_segment_count
        )
        return cls(
            spec=kv_cache_spec,
            group_id=group_id,
            group_layout=group_layout,
            shard=local_shard,
            replica_index=replica_index,
            replica_count=replica_count,
            segment_byte_offsets_in_block=block_token_offsets[:, None]
            * block_segment_bytes[local_segment_slice][None, :]
            // np.uint64(block_token_span),
            chunk_segment_bytes=chunk_segment_bytes[:, local_segment_slice].copy(),
            chunk_segment_offsets=(
                chunk_segment_offsets[:, local_segment_slice]
                + np.uint64(group_store_offset)
            ),
            whole_chunk_nbytes=int(chunk_segment_bytes.sum()),
            segment_size_counts=dict(zip(sizes.tolist(), counts.tolist(), strict=True)),
        )

    def dump_chunk_mask(self, token_starts: np.ndarray) -> np.ndarray | None:
        """Select chunks this replica dumps by absolute chunk position; None dumps all."""
        if self.replica_index is None:
            return np.zeros(len(token_starts), dtype=bool)
        if self.replica_count <= 1:
            return None
        chunk_indices = np.asarray(token_starts, dtype=np.uint64) // np.uint64(
            self.spec.chunk_size
        )
        return (chunk_indices % np.uint64(self.replica_count)) == np.uint64(
            self.replica_index
        )

    def resolve_transfer_ranges(
        self,
        vllm_block_ids: np.ndarray,
        token_starts: np.ndarray,
        *,
        segment_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Final [chunk,entry] offsets, ptrs, sizes; layout compilation is over."""
        if self.group_layout is None:
            raise RuntimeError(
                f"KV cache group {self.group_id} has no local layout on this rank"
            )
        chunk_count = len(token_starts)
        segment_columns = slice(None) if segment_mask is None else segment_mask
        segment_byte_sizes = self.chunk_segment_bytes[:, segment_columns]
        blocks_per_chunk = self.spec.blocks_per_chunk[self.group_id]
        device_ptrs = self.group_layout.resolve_ptrs(
            vllm_block_ids, segment_mask=segment_mask
        ).reshape(chunk_count, blocks_per_chunk, segment_byte_sizes.shape[1])
        device_ptrs += self.segment_byte_offsets_in_block[:, segment_columns]
        if not self.group.is_sliding_window:
            device_ptrs += self.group_layout.tokens_to_bytes(
                np.asarray(token_starts, dtype=np.uint64)
                % np.uint64(self.group.block_token_span),
                self.group.block_token_span,
                segment_mask,
            )[:, None, :]
        transfer_shape = (chunk_count, segment_byte_sizes.size)
        return (
            np.broadcast_to(
                self.chunk_segment_offsets[:, segment_columns].reshape(-1),
                transfer_shape,
            ),
            device_ptrs.reshape(transfer_shape),
            np.broadcast_to(segment_byte_sizes.reshape(-1), transfer_shape),
        )
