"""Pure chunk-window and block-table planning for FA, WA and State groups."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from .kv_cache_spec import RestorePolicy, UCMKVCacheGroupSpec, UCMKVCacheSpec
from .protocol import UCMDispatchPlan, UCMShardPlan
from .runtime import make_ucm_chunk_ids

ShardsByGroup = Mapping[int, tuple[tuple[int, int], ...]]


def _build_shard_plans(
    groups: Sequence[UCMKVCacheGroupSpec],
    hashes: Sequence[bytes],
    shards_by_group: ShardsByGroup,
) -> tuple[UCMShardPlan, ...]:
    return tuple(
        UCMShardPlan(
            group.group_id,
            head,
            dcp,
            make_ucm_chunk_ids(
                hashes, group_id=group.group_id, head_shard=head, dcp_shard=dcp
            ),
        )
        for group in groups
        for head, dcp in shards_by_group[group.group_id]
    )


def build_state_dump_plans(
    spec: UCMKVCacheSpec,
    groups_by_policy: Mapping[RestorePolicy, tuple[UCMKVCacheGroupSpec, ...]],
    chunk_hashes: Sequence[bytes],
    *,
    shards_by_group: ShardsByGroup,
    num_tokens: int,
    matched_prefix_tokens: int,
    offloads: Sequence[tuple[int, int, int]],
) -> tuple[UCMDispatchPlan, ...]:
    """Build one dump plan per complete State checkpoint boundary."""
    state_groups = groups_by_policy.get(RestorePolicy.STATE, ())
    if not state_groups:
        return ()
    group_ids = tuple(group.group_id for group in state_groups)
    chunk_size = spec.chunk_size
    blocks_by_boundary: dict[int, dict[int, int]] = defaultdict(dict)
    for group_id, block_id, boundary_token in offloads:
        # Exclude imported snapshots using the initial hit boundary:
        # engine hand-offs can arrive after the request has advanced.
        if boundary_token <= matched_prefix_tokens or boundary_token > num_tokens:
            continue
        # Native State checkpoints may be finer than the UCM key stride.
        if boundary_token % chunk_size:
            continue
        blocks_by_boundary[boundary_token][group_id] = block_id

    plans: list[UCMDispatchPlan] = []
    for boundary_token, blocks_by_group in sorted(blocks_by_boundary.items()):
        # One State boundary requires every participating State group.
        if any(group_id not in blocks_by_group for group_id in group_ids):
            continue
        chunk_index = boundary_token // chunk_size - 1
        shard_plans = _build_shard_plans(
            state_groups,
            (chunk_hashes[chunk_index],),
            shards_by_group,
        )
        plans.append(
            UCMDispatchPlan(
                restore_policy=RestorePolicy.STATE,
                shard_plans=shard_plans,
                token_starts=np.asarray([chunk_index * chunk_size], dtype=np.uint64),
                vllm_block_ids_by_group=tuple(
                    np.asarray([blocks_by_group[group_id]], dtype=np.uint64)
                    for group_id in group_ids
                ),
                group_ids=group_ids,
            )
        )
    return tuple(plans)


def build_dispatch_plans(
    spec: UCMKVCacheSpec,
    groups_by_policy: Mapping[RestorePolicy, tuple[UCMKVCacheGroupSpec, ...]],
    chunk_hashes: Sequence[bytes],
    block_tables: Sequence[Sequence[int]],
    token_start: int,
    token_end: int,
    *,
    shards_by_group: ShardsByGroup,
    is_load: bool,
    scheduled_tokens: int = 0,
) -> tuple[UCMDispatchPlan, ...]:
    """Build FA/WA plans and State load plans for one token range.

    FA covers every complete UCM chunk the range touches; WA covers only the
    newest complete boundary. State loads restore that restore boundary's UCM
    chunk into both the running block and imported checkpoint. State dumps are
    built separately from the engine's exact ``boundary_state_offloads``.
    """
    if token_end <= token_start:
        return ()
    chunk_size = spec.chunk_size
    # Type-invariant UCM chunk bounds: the first chunk the range touches
    # and the boundary it ends on. No complete UCM chunk in range means
    # no plan for any restore policy: FA has nothing to store or load, and the
    # WA/State boundary was not reached.
    first_chunk_index = token_start // chunk_size
    end_chunk_index = token_end // chunk_size
    if end_chunk_index <= first_chunk_index:
        return ()

    plans: list[UCMDispatchPlan] = []
    for restore_policy, groups in groups_by_policy.items():
        if restore_policy is RestorePolicy.STATE:
            if not is_load:
                continue
            plans.append(
                _build_state_load_plan(
                    spec,
                    groups,
                    chunk_hashes,
                    block_tables,
                    shards_by_group=shards_by_group,
                    chunk_index=end_chunk_index - 1,
                    checkpoint_token_index=end_chunk_index * chunk_size - 1,
                    running_token_index=token_end + scheduled_tokens - 1,
                )
            )
            continue

        start_chunk_index = (
            end_chunk_index - 1
            if restore_policy is RestorePolicy.WA
            else first_chunk_index
        )
        plans.append(
            _build_attention_dispatch_plan(
                spec,
                restore_policy,
                groups,
                chunk_hashes,
                block_tables,
                shards_by_group=shards_by_group,
                start_chunk_index=start_chunk_index,
                end_chunk_index=end_chunk_index,
            )
        )
    return tuple(plans)


def _build_state_load_plan(
    spec: UCMKVCacheSpec,
    groups: Sequence[UCMKVCacheGroupSpec],
    chunk_hashes: Sequence[bytes],
    block_tables: Sequence[Sequence[int]],
    *,
    shards_by_group: ShardsByGroup,
    chunk_index: int,
    checkpoint_token_index: int,
    running_token_index: int,
) -> UCMDispatchPlan:
    """Restore one State snapshot into its checkpoint and, on sync loads, running slot."""
    shard_plans = _build_shard_plans(
        groups,
        (chunk_hashes[chunk_index],),
        shards_by_group,
    )
    token_starts = np.asarray([chunk_index * spec.chunk_size], dtype=np.uint64)
    running_block_ids = tuple(
        _select_state_block_id(group, block_tables[group.group_id], running_token_index)
        for group in groups
    )
    # Async loads have no scheduled tokens yet (running_token_index ==
    # checkpoint_token_index), so only the checkpoint block is allocated; MRV2
    # copies it into the running slot on the next step. Sync/layerwise loads run
    # after MRV2's pre-copy and must restore both slots with one pin.
    checkpoint_block_ids = ()
    if running_token_index != checkpoint_token_index:
        checkpoint_block_ids = tuple(
            _select_state_block_id(
                group, block_tables[group.group_id], checkpoint_token_index
            )
            for group in groups
        )
    return UCMDispatchPlan(
        restore_policy=RestorePolicy.STATE,
        shard_plans=shard_plans,
        token_starts=token_starts,
        vllm_block_ids_by_group=running_block_ids,
        group_ids=tuple(group.group_id for group in groups),
        state_checkpoint_block_ids_by_group=checkpoint_block_ids,
    )


def _build_attention_dispatch_plan(
    spec: UCMKVCacheSpec,
    restore_policy: RestorePolicy,
    groups: Sequence[UCMKVCacheGroupSpec],
    chunk_hashes: Sequence[bytes],
    block_tables: Sequence[Sequence[int]],
    *,
    shards_by_group: ShardsByGroup,
    start_chunk_index: int,
    end_chunk_index: int,
) -> UCMDispatchPlan:
    """Build block-major dispatch ranges for one FA or WA restore policy."""
    chunk_size = spec.chunk_size
    shard_plans = _build_shard_plans(
        groups,
        chunk_hashes[start_chunk_index:end_chunk_index],
        shards_by_group,
    )
    token_starts = np.arange(start_chunk_index, end_chunk_index, dtype=np.uint64) * (
        np.uint64(chunk_size)
    )
    block_ids_by_group = tuple(
        _select_attention_block_ids(
            spec,
            group,
            block_tables[group.group_id],
            start_chunk_index,
            end_chunk_index,
        )
        for group in groups
    )
    return UCMDispatchPlan(
        restore_policy=restore_policy,
        shard_plans=shard_plans,
        token_starts=token_starts,
        vllm_block_ids_by_group=block_ids_by_group,
        group_ids=tuple(group.group_id for group in groups),
    )


def _select_state_block_id(
    group: UCMKVCacheGroupSpec,
    vllm_block_table: Sequence[int],
    token_index: int,
) -> np.ndarray:
    """Resolve one State group's physical block for a 0-based token index."""
    table_index = token_index // group.block_token_span
    vllm_block_id = vllm_block_table[table_index]
    if vllm_block_id == 0:
        raise RuntimeError(
            f"State group {group.group_id} resolved null block at index {table_index}"
        )
    return np.asarray([vllm_block_id], dtype=np.uint64)


def _select_attention_block_ids(
    spec: UCMKVCacheSpec,
    group: UCMKVCacheGroupSpec,
    vllm_block_table: Sequence[int],
    start_chunk_index: int,
    end_chunk_index: int,
) -> np.ndarray:
    """Select one FA/WA group's vLLM block IDs in block-major chunk order.

    Every window spans ``blocks_per_chunk`` vLLM blocks ending at the block
    containing the window's last token: chunk ``k`` ends at
    ``(k + 1) * chunk_size - 1`` (for WA, ``start_chunk_index`` is already
    ``end_chunk_index - 1``). Parse-time chunk/tail and divisibility checks
    keep the resulting table indices valid.
    """
    chunk_size = spec.chunk_size
    blocks_per_chunk = spec.blocks_per_chunk[group.group_id]
    boundary_tokens = (
        np.arange(start_chunk_index + 1, end_chunk_index + 1, dtype=np.uint64)
        * chunk_size
        - 1
    )
    boundary_table_indices = boundary_tokens // group.block_token_span
    # Convert only the table range the windows touch -- a WA group's table
    # spans the whole request while its window holds only a few blocks.
    first_table_index = int(boundary_table_indices.min()) - (blocks_per_chunk - 1)
    last_table_index = int(boundary_table_indices.max())
    vllm_block_ids = np.asarray(
        vllm_block_table[first_table_index : last_table_index + 1], dtype=np.uint64
    )
    window_end_offsets = boundary_table_indices - first_table_index
    if blocks_per_chunk == 1:
        return vllm_block_ids[window_end_offsets]
    steps_back = np.arange(blocks_per_chunk, dtype=np.uint64)[::-1]
    return vllm_block_ids[
        (window_end_offsets[:, None] - steps_back[None, :]).reshape(-1)
    ]
