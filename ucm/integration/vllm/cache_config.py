"""Cache capacity, domain geometry and worker-local NUMA hints for KV and EC."""

from typing import Any

from ucm.logger import init_logger

logger = init_logger(__name__)


def configure_cache_capacity(
    config: dict[str, Any], vllm_config: Any, stores_per_dp: int = 1
) -> None:
    """Split the configured budget across the applicable Cache stores.

    Dense and externally launched DP replicas each provide their own budget.
    vLLM-managed MoE DP uses a node budget shared by the local replicas.
    """
    capacity = config.get("cache_buffer_capacity_gb")
    if capacity is None:
        capacity = 160
    capacity = int(capacity)
    # Zero selects the C++ Cache default; never pass a rounded-down zero back.
    if capacity == 0:
        capacity = 160
    parallel = vllm_config.parallel_config
    model_config = getattr(vllm_config, "model_config", None)
    dense = getattr(model_config, "is_moe", None) is False
    executor_backend = getattr(parallel, "distributed_executor_backend", None)
    external_dp = (
        getattr(parallel, "data_parallel_external_lb", False)
        or executor_backend == "external_launcher"
    )
    per_replica = dense or external_dp
    local_dp_size = (
        1 if per_replica else int(getattr(parallel, "data_parallel_size_local", 1))
    )
    if local_dp_size <= 0 or stores_per_dp <= 0:
        raise ValueError(
            f"Invalid Cache capacity partition: local_dp_size={local_dp_size}, "
            f"stores_per_dp={stores_per_dp}."
        )
    divisor = local_dp_size * stores_per_dp
    per_store = capacity // divisor
    if per_store < 1:
        raise ValueError(
            f"cache_buffer_capacity_gb={capacity} is too small for "
            f"local_dp_size={local_dp_size}, stores_per_dp={stores_per_dp}, "
            f"set at least {divisor}GB."
        )
    if per_replica:
        logger.warning_once(
            "With external DP load balancing, each DP rank has its own vLLM "
            "endpoint and an external router distributes requests across them. "
            "For MoE, vllm serve --data-parallel-rank <rank> enables this mode "
            "(--data-parallel-external-lb). For external DP launches and Dense "
            "replicas (e.g. Qwen3.8-27B), set "
            "ucm_connector_config.cache_buffer_capacity_gb in the UCM YAML to "
            "160 / the actual number of DP replicas on this node, rounded down "
            "(e.g. 160 / 4 = 40 GiB per replica). Leaving 160 GiB per replica "
            "can exceed the node's memory budget and cause startup to fail."
        )
    config["cache_buffer_capacity_gb"] = per_store
    logger.info(
        "Cache capacity: configured=%sGB, local_dp_size=%s, stores_per_dp=%s, "
        "per_store=%sGB, per_replica=%s.",
        capacity,
        local_dp_size,
        stores_per_dp,
        per_store,
        per_replica,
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
