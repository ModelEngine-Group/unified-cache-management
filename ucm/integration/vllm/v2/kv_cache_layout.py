# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Bind parsed layer declarations to tensors and collect registered layouts.

Native configuration interpretation belongs to kv_cache_spec. This module
constructs group layouts from those declarations and the Worker's real tensors,
then collects distributed Store layouts and registered layer indexes.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ucm.logger import init_logger

from .group_layout import GroupLayoutMetadata, KVCacheGroupLayout
from .kv_cache_spec import (
    UCMKVCacheGroupSpec,
    UCMKVCacheSpec,
    _select_chunk_size,
    is_block_first_layout,
    parse_layer_specs,
)
from .store_layout import GroupStoreLayout

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .runtime import ParallelRank, ParallelTopology

logger = init_logger(__name__)


def build_group_layouts(
    spec: UCMKVCacheSpec,
    kv_cache_config: "KVCacheConfig",
    kv_caches: Mapping[
        str, "torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]"
    ],
    *,
    num_hidden_layers: int,
    shared_layer_names: Collection[str] = (),
    block_first_layout: bool | None = None,
) -> dict[int, KVCacheGroupLayout]:
    """Bind previously parsed declarations to actual registered tensor views."""
    if block_first_layout is None:
        block_first_layout = is_block_first_layout(kv_cache_config, spec.device_type)
    layer_specs_by_group = parse_layer_specs(
        spec,
        kv_cache_config,
        num_hidden_layers=num_hidden_layers,
        shared_layer_names=shared_layer_names,
    )
    return {
        group_id: KVCacheGroupLayout(
            group_id,
            kv_caches,
            layer_specs=layer_specs,
            block_first_layout=block_first_layout,
            state_snapshot=spec.groups[group_id].is_state_snapshot,
            device_type=spec.device_type,
        )
        for group_id, layer_specs in layer_specs_by_group.items()
    }


class UCMKVCacheLayout:
    """Local device ranges and their placement in a DP replica's Store records."""

    def __init__(
        self,
        spec: UCMKVCacheSpec,
        kv_caches: Mapping[
            str, torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]
        ],
        *,
        kv_cache_config: "KVCacheConfig",
        num_hidden_layers: int,
        shared_layer_names: Collection[str] = (),
    ) -> None:
        self.spec = spec
        self.block_first_layout = is_block_first_layout(
            kv_cache_config, spec.device_type
        )
        self.group_layouts: Mapping[int, "KVCacheGroupLayout"] = build_group_layouts(
            spec,
            kv_cache_config,
            kv_caches,
            num_hidden_layers=num_hidden_layers,
            shared_layer_names=shared_layer_names,
            block_first_layout=self.block_first_layout,
        )
        # A callback may name only attention, while indexer and other caches
        # of the same model layer have distinct registered names/groups.
        self.layer_id_by_name = {
            layer.layer_name: layer.layer_index
            for group_layout in self.group_layouts.values()
            for layer in group_layout.layer_specs
        }
        self.layer_ids = tuple(sorted(set(self.layer_id_by_name.values())))

    def build_store_layouts(
        self,
        topology: ParallelTopology,
        rank: ParallelRank,
        *,
        chunk_size: int | None = None,
        state_shard_ranks: Mapping[int, tuple[int, ...]] | None = None,
    ) -> None:
        state_shard_ranks = state_shard_ranks or {}
        local_report = {
            group_id: (
                self.spec.groups[group_id],
                layout.export_metadata(
                    topology.tp_size,
                    state_shard_ranks=state_shard_ranks.get(group_id),
                ),
            )
            for group_id, layout in self.group_layouts.items()
            if self.spec.groups[group_id].restore_policy is not None
        }
        reports = [local_report] * topology.pp_size
        if topology.pp_size > 1:
            import torch.distributed as dist
            from vllm.distributed.parallel_state import get_pp_group

            dist.all_gather_object(
                reports, local_report, group=get_pp_group().cpu_group
            )
        groups_by_id: dict[int, dict[int, GroupLayoutMetadata]] = {}
        stored_specs: dict[int, UCMKVCacheGroupSpec] = {}
        for stage, report in enumerate(reports):
            for group_id, (group, metadata) in report.items():
                groups_by_id.setdefault(group_id, {})[stage] = metadata
                previous = stored_specs.setdefault(group.group_id, group)
                if (
                    group.block_token_span != previous.block_token_span
                    or group.dcp_sharded != previous.dcp_sharded
                    or group.restore_policy != previous.restore_policy
                    or group.tail_tokens != previous.tail_tokens
                ):
                    raise ValueError(
                        f"PP stages disagree on restore geometry for KV group {group.group_id}"
                    )
        if topology.pp_size > 1:
            groups = tuple(
                stored_specs.get(group.group_id, replace(group, is_persistent=False))
                for group in self.spec.groups
            )
            self.spec = replace(
                self.spec,
                # GroupStoreLayout checks partial-token alignment against
                # every registered segment across PP stages.
                chunk_size=_select_chunk_size(
                    groups,
                    self.spec.chunk_size,
                    chunk_size,
                    dict.fromkeys(stored_specs, 1),
                    topology.dcp_size,
                ),
                groups=groups,
            )
        self.store_layouts: dict[int, GroupStoreLayout] = {}
        self.shards_by_group: dict[int, tuple[tuple[int, int], ...]] = {}
        self.shard_sizes_by_group: dict[int, int] = {}
        self.segment_sizes_by_group: dict[int, dict[int, int]] = {}
        for group_id, metadata in sorted(groups_by_id.items()):
            layout = GroupStoreLayout.build(
                self.spec,
                group_id,
                self.group_layouts.get(group_id),
                topology,
                rank,
                metadata,
            )
            self.shards_by_group[group_id] = layout.shards
            self.shard_sizes_by_group[group_id] = layout.shard_chunk_nbytes
            self.segment_sizes_by_group[group_id] = layout.segment_size_counts
            if layout.group_layout is not None:
                self.store_layouts[group_id] = layout
        self.cache_block_size = max(self.shard_sizes_by_group.values(), default=0)

    def log_store_layout(self, block_size: int) -> None:
        """Report one object per logical shard before Store-side alignment."""
        for group_id, size in self.shard_sizes_by_group.items():
            segments = self.segment_sizes_by_group[group_id]
            logger.info(
                "UCM Store policy=%s, group_id=%d, num_shards=%d, shard_size_bytes=%d, "
                "block_size=%d, padding_bytes=%d, utilization=%.2f%%, blocks_per_chunk=%d, "
                "segments_per_shard=%d, segment_sizes=%s",
                self.spec.groups[group_id].restore_policy.value,
                group_id,
                len(self.shards_by_group[group_id]),
                size,
                block_size,
                block_size - size,
                100 * size / block_size,
                self.spec.blocks_per_chunk[group_id],
                sum(segments.values()),
                segments,
            )
