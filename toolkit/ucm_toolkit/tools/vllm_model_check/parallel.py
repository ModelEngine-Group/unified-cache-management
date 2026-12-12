# SPDX-License-Identifier: MIT
"""Gloo groups and platform-specific KV handshake keys for model-check workers."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from unittest.mock import patch


@dataclass(frozen=True)
class RankCoords:
    """Native distributed coordinates reported by vLLM process groups."""

    world_rank: int
    pp_rank: int
    pcp_rank: int
    tp_rank: int
    dcp_rank: int
    pp_size: int
    pcp_size: int
    tp_size: int
    dcp_size: int


def init_groups(engine, rank, local_rank, rendezvous, cleanup):
    """Use host collectives even when local KV buffers live on an NPU."""
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        parallel_state,
    )

    parallel = engine.parallel_config
    world = parallel.world_size
    is_ascend = engine.device_config.device_type == "npu"
    coordinator = parallel_state.GroupCoordinator

    def host_group(**kwargs):
        kwargs.update(
            use_device_communicator=False, use_message_queue_broadcaster=False
        )
        return coordinator(**kwargs)

    with ExitStack() as group_options:
        group_options.enter_context(
            patch.object(parallel_state, "GroupCoordinator", host_group)
        )
        if is_ascend:
            from vllm_ascend.patch.worker import patch_distributed

            group_options.enter_context(
                patch.object(
                    patch_distributed, "create_hccl_pg_options", lambda name: None
                )
            )
        init_distributed_environment(
            world, rank, rendezvous, local_rank, "gloo", timeout=timedelta(minutes=5)
        )
        initialize_model_parallel(
            tensor_model_parallel_size=parallel.tensor_parallel_size,
            pipeline_model_parallel_size=parallel.pipeline_parallel_size,
            prefill_context_model_parallel_size=parallel.prefill_context_parallel_size,
            decode_context_model_parallel_size=parallel.decode_context_parallel_size,
            backend="gloo",
        )
        if is_ascend:
            from vllm_ascend.distributed.parallel_state import (
                destroy_ascend_model_parallel,
                init_ascend_model_parallel,
            )

            engram_cfg = getattr(engine, "engram_config", None)
            if (
                hasattr(parallel_state, "get_engram_dp_group")
                and parallel_state.get_engram_dp_group() is not None
            ):
                engram_cfg = None
            init_ascend_model_parallel(parallel, engram_cfg)
            cleanup.callback(destroy_ascend_model_parallel)


def expected_rank_coords(
    world_rank: int, tp_size: int, pcp_size: int, pp_size: int
) -> tuple[int, int, int]:
    """Return (pp_rank, pcp_rank, tp_rank) matching vLLM's PP x PCP x TP grid."""
    stage_width = tp_size * pcp_size
    pp_rank, within_stage = divmod(world_rank, stage_width)
    pcp_rank, tp_rank = divmod(within_stage, tp_size)
    if not 0 <= pp_rank < pp_size:
        raise AssertionError(f"World rank {world_rank} out of bounds for PP={pp_size}")
    return pp_rank, pcp_rank, tp_rank


def inspect_local_coords(args) -> RankCoords:
    """Read and verify this worker's native PP/PCP/TP/DCP group coordinates."""
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_dcp_group,
        get_pcp_group,
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    world_rank = dist.get_rank()
    pp_group = get_pp_group()
    pcp_group = get_pcp_group()
    tp_group = get_tp_group()
    dcp_group = get_dcp_group()

    for group in (get_world_group(), tp_group, pp_group, pcp_group, dcp_group):
        backend = dist.get_backend(group.device_group)
        if backend != "gloo":
            raise AssertionError(f"Expected a Gloo group, got {backend}")

    actual_sizes = (
        tp_group.world_size,
        pp_group.world_size,
        pcp_group.world_size,
        dcp_group.world_size,
    )
    requested_sizes = (args.tp, args.pp, args.pcp, args.dcp)
    if actual_sizes != requested_sizes:
        raise AssertionError(
            f"Native group sizes (TP, PP, PCP, DCP)={actual_sizes} "
            f"disagree with requested {requested_sizes}"
        )

    expected_pp, expected_pcp, expected_tp = expected_rank_coords(
        world_rank, args.tp, args.pcp, args.pp
    )
    actual_tuple = (
        pp_group.rank_in_group,
        pcp_group.rank_in_group,
        tp_group.rank_in_group,
    )
    if actual_tuple != (expected_pp, expected_pcp, expected_tp):
        raise AssertionError(
            f"Rank {world_rank} coordinates (pp, pcp, tp)={actual_tuple} "
            f"disagree with expected {(expected_pp, expected_pcp, expected_tp)}"
        )

    return RankCoords(
        world_rank=world_rank,
        pp_rank=pp_group.rank_in_group,
        pcp_rank=pcp_group.rank_in_group,
        tp_rank=tp_group.rank_in_group,
        dcp_rank=dcp_group.rank_in_group,
        pp_size=pp_group.world_size,
        pcp_size=pcp_group.world_size,
        tp_size=tp_group.world_size,
        dcp_size=dcp_group.world_size,
    )


def worker_handshake(worker, coords, args):
    """EngineCore merges these dicts across PP stages and PCP ranks."""
    metadata = worker.get_handshake_metadata()
    if metadata is None:
        if (
            not args.expect_reject
            and args.connector == "v1"
            and (args.multi_connector != "none" or args.pp > 1)
        ):
            raise AssertionError(f"Missing handshake from rank {coords.world_rank}")
        return None
    children = getattr(metadata, "metadata", ())
    for item in (metadata, *(children if isinstance(children, tuple) else ())):
        if getattr(item, "world_rank", coords.world_rank) != coords.world_rank:
            raise AssertionError(f"Wrong handshake rank for worker {coords.world_rank}")

    if coords.pcp_size > 1 and (
        args.platform.startswith("ascend") or args.connector == "v2"
    ):
        key = (coords.pp_rank, coords.pcp_rank, coords.tp_rank)
    else:
        tp_rank = coords.tp_rank
        if coords.pcp_size > 1 and coords.dcp_size > 1:
            tp_rank += coords.pcp_rank * coords.tp_size
        key = (coords.pp_rank, tp_rank)
    return {key: metadata}
