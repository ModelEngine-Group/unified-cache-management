# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cache capacity, domain geometry and worker-local NUMA hints for KV and EC."""

from typing import Any

from ucm.integration.cache_slots import GIB, CacheSlots, ceil_div
from ucm.integration.vllm.device import get_cache_device_family
from ucm.logger import init_logger

logger = init_logger(__name__)

_EC_DEFAULT_GIB_PER_RANK = 3
_DEFAULT_CAPACITY_GIB_PER_RANK = {"A2": 20, "A3": 10, "A5": 40, "CUDA": 24}


def configure_cache_capacity(
    config: dict[str, Any],
    *,
    store: str = "KV",
    wa_store: bool = True,
) -> str:
    """Set the native Store budget and return the worker's capacity log prefix."""
    device_family = get_cache_device_family()
    capacity = config.pop("cache_rank_capacity_gb", None)
    source = "configured"
    if capacity is None and store == "EC":
        capacity = _EC_DEFAULT_GIB_PER_RANK
        source = "default"
    elif capacity is None:
        capacity = _DEFAULT_CAPACITY_GIB_PER_RANK.get(device_family, 20)
        source = "default"
    minimum = 2 if store in ("FA", "WA") else 1
    if type(capacity) is not int or capacity < minimum:
        raise ValueError(
            "cache_rank_capacity_gb must be an integer >= "
            f"{minimum} for the {store} store, got {capacity!r}."
        )
    rank_count = config["local_rank_size"]
    if rank_count <= 0:
        raise ValueError(f"Invalid Cache local_rank_size={rank_count}.")
    per_rank = capacity
    if store == "FA" and wa_store:
        # Without a WA store, FA owns the whole per-rank budget.
        per_rank = (capacity + 1) // 2
    elif store == "WA":
        per_rank = capacity // 2

    pipeline = config.get("store_pipeline") or "Cache"
    uses_cache = "Cache" in pipeline.split("|")
    if uses_cache and config.get("cache_buffer_capacity_gb") is not None:
        logger.warning_once(
            "cache_buffer_capacity_gb is deprecated and ignored; configure per-rank "
            "capacity with cache_rank_capacity_gb instead (using %dGiB(%s) per rank).",
            capacity,
            source,
        )

    # Overwrite any obsolete YAML value with the native domain capacity.
    domain_capacity = per_rank * rank_count
    config["cache_buffer_capacity_gb"] = domain_capacity
    device_id = config.get("device_id", -1)
    if device_id < 0 or not uses_cache:
        return ""
    return (
        f"Cache capacity: platform={device_family} per_rank={capacity}GiB({source}) "
        f"local_ranks={rank_count} store={store} capacity={domain_capacity}GiB"
    )


def validate_cache_slots(
    config: dict[str, Any],
    slots: CacheSlots,
    *,
    store: str,
    max_model_len: int,
    step_tokens: int,
    split_fa: bool = False,
) -> tuple[int, int]:
    """Validate the final geometry and return available and required slots per rank."""
    ranks = config["local_rank_size"]
    shard = config["shard_size"]
    available = config["cache_buffer_capacity_gb"] * GIB // shard // ranks
    bounds = slots.bounds(config, ranks, config["block_size"] // shard)

    def per_rank_gib(count: int) -> int:
        gib = ceil_div(count * shard, GIB)
        if split_fa:
            # FA receives ceil(budget / 2), WA receives floor(budget / 2).
            return max(2, 2 * gib - (1 if store == "FA" else 0))
        return gib

    if available < bounds.minimum:
        raise ValueError(
            f"Cache2 {store} capacity too small: slots_per_rank={available}, "
            f"min_slots_per_rank={bounds.minimum}, shard_size={shard}, "
            f"local_rank_size={ranks}. Each rank needs at least one non-exclusive slot. "
            f"Set cache_rank_capacity_gb to at least {per_rank_gib(bounds.minimum)} GiB "
            f"for this store."
        )
    if bounds.load:
        config["cache_registration_hint"] = slots.registration_hint(
            f"{store} only" if split_fa else store,
            per_rank_gib(max(bounds.minimum, bounds.load)),
            per_rank_gib(bounds.recommended) if step_tokens > 0 else None,
        )
    if available < bounds.load:
        logger.warning_once(
            "Cache2 %s has %d slots/rank, below the estimated %d for a single Load "
            "at max_model_len=%d. Long cache-hit requests may time out waiting for slots. "
            "Consider cache_rank_capacity_gb=%d GiB or higher.",
            store,
            available,
            bounds.load,
            max_model_len,
            per_rank_gib(bounds.recommended),
        )
    elif step_tokens > 0 and available < bounds.recommended:
        logger.warning_once(
            "Cache2 %s has %d slots/rank, below the recommended %d for Load plus "
            "8 Dump steps (max_num_batched_tokens=%d). Slow writes may delay Load. "
            "Consider cache_rank_capacity_gb=%d GiB or higher.",
            store,
            available,
            bounds.recommended,
            step_tokens,
            per_rank_gib(bounds.recommended),
        )
    return available, bounds.minimum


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
