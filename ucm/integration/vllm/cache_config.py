# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cache capacity, domain geometry and worker-local NUMA hints for KV and EC."""

from typing import Any

from ucm.integration.vllm.device import get_cache_device_family
from ucm.logger import init_logger

logger = init_logger(__name__)

_EC_DEFAULT_GIB_PER_RANK = 3
_DEFAULT_CAPACITY_GIB_PER_RANK = {"A2": 20, "A3": 10, "A5": 50, "CUDA": 20}


def configure_cache_capacity(
    config: dict[str, Any],
    vllm_config: Any,
    *,
    store: str = "KV",
    pp_rank: int | None = None,
) -> None:
    """Translate a worker's budget into the native store's local domain budget."""
    device_family = get_cache_device_family()
    capacity = config.pop("cache_buffer_capacity_gb_per_rank", None)
    source = "explicit_config"
    if capacity is None and store == "EC":
        capacity = _EC_DEFAULT_GIB_PER_RANK
        source = "ec_default"
    elif capacity is None:
        capacity = _DEFAULT_CAPACITY_GIB_PER_RANK.get(device_family, 20)
        source = "platform_default"
    minimum = 2 if store in ("FA", "WA") else 1
    if type(capacity) is not int or capacity < minimum:
        raise ValueError(
            "cache_buffer_capacity_gb_per_rank must be an integer >= "
            f"{minimum} for the {store} store, got {capacity!r}."
        )
    rank_count = config["local_rank_size"]
    if rank_count <= 0:
        raise ValueError(f"Invalid Cache local_rank_size={rank_count}.")
    per_rank = capacity
    if store == "FA":
        per_rank = (capacity + 1) // 2
    elif store == "WA":
        per_rank = capacity // 2

    # Overwrite any obsolete YAML value with the native domain capacity.
    domain_capacity = per_rank * rank_count
    config["cache_buffer_capacity_gb"] = domain_capacity
    device_id = config.get("device_id", -1)
    pipeline = config.get("store_pipeline") or "Cache"
    if device_id >= 0 and "Cache" in pipeline.split("|"):
        parallel = vllm_config.parallel_config
        logger.info(
            "Cache capacity planned: platform=%s source=%s dp_index=%s pp_rank=%s "
            "store=%s unique_id=%s worker_rank=%s device_id=%s local_rank_size=%s "
            "configured_per_rank_gib=%s effective_per_rank_gib=%s store_capacity_gib=%s.",
            device_family,
            source,
            cache_dp_index(parallel),
            pp_rank,
            store,
            config["unique_id"],
            parallel.rank,
            device_id,
            rank_count,
            capacity,
            per_rank,
            domain_capacity,
        )


def cache_dp_index(parallel: Any) -> int:
    """Return the DP replica index from before independent engine setup."""
    return getattr(parallel, "data_parallel_index", parallel.data_parallel_rank)


def cache_rank_count(parallel: Any) -> int:
    """Count workers on this machine in one DP-isolated cache domain."""
    world = int(getattr(parallel, "world_size", parallel.tensor_parallel_size))
    local = int(getattr(parallel, "local_world_size", world))
    count = min(world, local)
    if count <= 0:
        raise ValueError(f"Invalid Cache worker count: world={world}, local={local}.")
    return count


def cache_stage_rank_count(parallel: Any, pp_rank: int) -> int:
    """Count the stage workers belonging to the local Cache domain."""
    local_ranks = cache_rank_count(parallel)
    # DCP reuses the TP/PCP grid without adding workers.
    stage_width = parallel.tensor_parallel_size * getattr(
        parallel, "prefill_context_parallel_size", 1
    )
    if (
        getattr(parallel, "distributed_executor_backend", None) == "mp"
        and getattr(parallel, "nnodes_within_dp", 1) > 1
    ):
        # MultiprocExecutor assigns each host a contiguous rank interval.
        node_start = parallel.node_rank_within_dp * local_ranks
        stage_start = pp_rank * stage_width
        overlap = min(node_start + local_ranks, stage_start + stage_width) - max(
            node_start, stage_start
        )
        if overlap > 0:
            return overlap
    return min(stage_width, local_ranks)


def _fallback_numa_rank(device_id: int) -> int:
    """Resolve the device index used for round-robin NUMA fallback.

    Prefer the physical device ID when the platform exposes it so fallback
    placement spreads across all usable NUMA nodes even when an external
    launcher or Ray isolates visible devices per process, without depending on
    vLLM's DP/TP/PP/PCP metadata.
    """
    rank = int(device_id)
    try:
        from vllm.platforms import current_platform

        physical_id = current_platform.visible_device_id_to_physical_device_id(rank)
        if physical_id is not None:
            rank = int(physical_id)
    except Exception:
        pass
    if rank < 0:
        raise ValueError(f"Invalid fallback NUMA device id: {rank}.")
    return rank


def configure_cache_numa(config: dict[str, Any], device: Any, device_id: int) -> None:
    """Pass device affinity and the device index used if that node is unavailable."""
    if not config.get("cache_numa_binding_enable", True):
        return
    node = device.get_numa_node(device_id)
    if node is not None:
        config["cache_detected_numa_node"] = node
    try:
        rank = _fallback_numa_rank(device_id)
    except (TypeError, ValueError) as error:
        config.pop("cache_fallback_numa_rank", None)
        logger.warning(
            "NUMA fallback device index unavailable for device %s: %s",
            device_id,
            error,
        )
        return
    config["cache_fallback_numa_rank"] = rank
