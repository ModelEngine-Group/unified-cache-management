# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compile stage-local transfers for independently keyed group shards."""

from __future__ import annotations

from collections import Counter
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
    """Final local IO sizes and offsets within one logical shard."""

    spec: UCMKVCacheSpec
    group_id: int
    group_layout: KVCacheGroupLayout | None
    shard: UCMShard | None
    replica_index: int | None
    replica_count: int
    # Matrices: [blocks in this chunk/window, local segments].
    # HBM offsets are relative to each segment's local block base.
    local_hbm_offsets: np.ndarray
    local_segment_bytes: np.ndarray
    # Store offsets within the shard object.
    local_store_offsets: np.ndarray
    shards: tuple[tuple[int, int], ...]
    shard_chunk_nbytes: int
    # Segment byte size -> count across PP stages in one shard.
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
    ) -> GroupStoreLayout:
        """Pack all blocks of a PP stage together in each logical shard."""
        group_spec = kv_cache_spec.groups[group_id]
        blocks_per_chunk = kv_cache_spec.blocks_per_chunk[group_id]
        if group_spec.restore_policy is None or blocks_per_chunk <= 0:
            raise ValueError(f"KV cache group {group_id} is not stored")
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
        shards = ()
        local_shard = replica_index = None
        replica_count = 0
        local_segment_bytes = local_store_offsets = local_hbm_offsets = np.empty(
            (blocks_per_chunk, 0), dtype=np.uint64
        )
        shard_chunk_nbytes = 0
        segment_counts: Counter[int] = Counter()
        for pp_rank, metadata in sorted(metadata_by_stage.items()):
            owners = shard_replicas(
                parallel_topology,
                pp_rank,
                metadata.tp_shards,
                group_spec.dcp_sharded,
                state_shard_ranks=metadata.state_shard_ranks,
            )
            stage_shards = tuple(
                (shard.head_shard, shard.dcp_shard) for shard in owners
            )
            if shards and stage_shards != shards:
                raise ValueError(
                    f"PP stages disagree on shards for KV group {group_id}"
                )
            shards = stage_shards

            block_segment_bytes = np.asarray(metadata.sizes, dtype=np.uint64)
            if block_token_counts[0] != block_token_span:
                if not metadata.supports_partial_tokens:
                    raise ValueError(
                        f"KV cache group {group_id} requires whole-block access: "
                        f"its KV layout is not token-contiguous for {int(block_token_counts[0])}-token slices"
                    )
                states = np.asarray(metadata.states_per_block, dtype=np.uint64)
                if (block_token_counts[0] * states % np.uint64(block_token_span)).any():
                    raise ValueError(
                        f"Token ranges must align with stored states in group {group_id}"
                    )
            # Rows are blocks, columns are segments. A partial first block
            # contributes only the bytes covered by the requested tokens.
            stage_segment_bytes = (
                block_token_counts[:, None]
                * block_segment_bytes
                // np.uint64(block_token_span)
            )
            unique, counts = np.unique(stage_segment_bytes, return_counts=True)
            segment_counts.update(
                dict(zip(unique.tolist(), counts.tolist(), strict=True))
            )
            if pp_rank == parallel_rank.pp_rank:
                for shard, ranks in owners.items():
                    if parallel_rank in ranks:
                        local_shard = shard
                        replica_index = ranks.index(parallel_rank)
                        replica_count = len(ranks)
                        break
                local_segment_bytes = stage_segment_bytes
                # Earlier PP stages occupy the prefix of this shard. Within
                # this stage, flatten in block-major order to get segment ends.
                stage_offset = np.uint64(shard_chunk_nbytes)
                segment_ends = np.cumsum(stage_segment_bytes).reshape(
                    stage_segment_bytes.shape
                )
                local_store_offsets = stage_offset + segment_ends - stage_segment_bytes

                # HBM offsets start at each segment's block base. A sliding
                # window may skip the first block's leading tokens.
                local_hbm_offsets = (
                    block_token_offsets[:, None]
                    * block_segment_bytes
                    // np.uint64(block_token_span)
                )
            shard_chunk_nbytes += int(stage_segment_bytes.sum())

        return cls(
            spec=kv_cache_spec,
            group_id=group_id,
            group_layout=group_layout,
            shard=local_shard,
            replica_index=replica_index,
            replica_count=replica_count,
            local_hbm_offsets=local_hbm_offsets,
            local_segment_bytes=local_segment_bytes,
            local_store_offsets=local_store_offsets,
            shards=shards,
            shard_chunk_nbytes=shard_chunk_nbytes,
            segment_size_counts=dict(segment_counts),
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
        segment_byte_sizes = self.local_segment_bytes[:, segment_columns]
        blocks_per_chunk = self.spec.blocks_per_chunk[self.group_id]
        device_ptrs = self.group_layout.resolve_ptrs(
            vllm_block_ids, segment_mask=segment_mask
        ).reshape(chunk_count, blocks_per_chunk, segment_byte_sizes.shape[1])
        device_ptrs += self.local_hbm_offsets[:, segment_columns]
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
                self.local_store_offsets[:, segment_columns].reshape(-1),
                transfer_shape,
            ),
            device_ptrs.reshape(transfer_shape),
            np.broadcast_to(segment_byte_sizes.reshape(-1), transfer_shape),
        )
