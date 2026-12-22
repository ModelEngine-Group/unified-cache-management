# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""P/D disaggregation role resolution and Mooncake peer topology validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_PD_ROLES = ("kv_producer", "kv_consumer")
_PARALLEL_AXES = ("tp_size", "pp_size", "pcp_size", "dcp_size")


def _as_positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def get_multi_connector_pd_context(vllm_config: "VllmConfig") -> dict[str, Any]:
    """Return optional outer MultiConnector PD metadata attached to kv_transfer_config."""
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    ctx = getattr(ktc, "_ucm_pd_context", None)
    return ctx if isinstance(ctx, dict) else {}


def resolve_pd_role(vllm_config: "VllmConfig") -> str:
    """Resolve effective P/D role ('kv_producer', 'kv_consumer', or 'kv_both')."""
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    own_role = getattr(ktc, "kv_role", None)
    if own_role in _PD_ROLES:
        return own_role
    outer_role = get_multi_connector_pd_context(vllm_config).get("outer_kv_role")
    if outer_role in _PD_ROLES:
        return outer_role
    return own_role or "kv_both"


def _extract_side_parallel(cfg: Mapping[str, Any], side: str) -> dict[str, int]:
    result: dict[str, int] = {}
    nested = cfg.get(side)
    if isinstance(nested, Mapping):
        for axis in _PARALLEL_AXES:
            val = _as_positive_int(nested.get(axis))
            if val is not None:
                result[axis] = val
    for axis in _PARALLEL_AXES:
        val = _as_positive_int(cfg.get(f"{side}_{axis}"))
        if val is not None:
            result[axis] = val
    return result


def validate_pd_peer_topology(
    vllm_config: "VllmConfig",
    pd_role: str,
) -> None:
    """Fail fast when sibling Mooncake peer parallelism cannot share KV cache.

    GQA requires identical TP/PP/PCP/DCP across prefill and decode. MLA latent
    KV is replicated across TP, DP, EP, and pure-PCP (DCP=1) ranks, so MLA only
    requires matching PP, DCP, and PCP when DCP>1.
    """
    peer_configs = get_multi_connector_pd_context(vllm_config).get("peer_configs", ())
    prefill_axes: dict[str, int] = {}
    decode_axes: dict[str, int] = {}
    for cfg in peer_configs:
        if isinstance(cfg, Mapping):
            prefill_axes.update(_extract_side_parallel(cfg, "prefill"))
            decode_axes.update(_extract_side_parallel(cfg, "decode"))
    if not prefill_axes and not decode_axes:
        return

    is_mla = bool(
        getattr(getattr(vllm_config, "model_config", None), "is_deepseek_mla", False)
    )
    parallel = vllm_config.parallel_config
    local_axes = {
        "tp_size": _as_positive_int(getattr(parallel, "tensor_parallel_size", 1)) or 1,
        "pp_size": _as_positive_int(getattr(parallel, "pipeline_parallel_size", 1))
        or 1,
        "pcp_size": _as_positive_int(
            getattr(parallel, "prefill_context_parallel_size", 1)
        )
        or 1,
        "dcp_size": _as_positive_int(
            getattr(parallel, "decode_context_parallel_size", 1)
        )
        or 1,
    }
    any_dcp_gt_1 = (
        local_axes["dcp_size"] > 1
        or (prefill_axes.get("dcp_size") or 1) > 1
        or (decode_axes.get("dcp_size") or 1) > 1
    )
    if is_mla:
        checked_axes = (
            ("pp_size", "pcp_size", "dcp_size")
            if any_dcp_gt_1
            else ("pp_size", "dcp_size")
        )
    else:
        checked_axes = _PARALLEL_AXES

    diffs: list[str] = []
    for axis in checked_axes:
        p_val = prefill_axes.get(axis)
        d_val = decode_axes.get(axis)
        if p_val is not None and d_val is not None and p_val != d_val:
            diffs.append(f"{axis}(prefill={p_val}, decode={d_val})")
        elif (
            pd_role == "kv_consumer" and p_val is not None and p_val != local_axes[axis]
        ):
            diffs.append(f"{axis}(decode_local={local_axes[axis]}, prefill={p_val})")
        elif (
            pd_role == "kv_producer" and d_val is not None and d_val != local_axes[axis]
        ):
            diffs.append(f"{axis}(prefill_local={local_axes[axis]}, decode={d_val})")

    if diffs:
        req_desc = (
            "MLA P/D disaggregation requires identical PP and DCP (plus PCP when DCP>1)"
            if is_mla
            else "GQA P/D disaggregation requires identical TP/PP/PCP/DCP"
        )
        raise ValueError(
            f"Incompatible P/D launch configuration: {req_desc} between prefill "
            f"and decode so KV cache blocks can hit across nodes. Mismatches: "
            f"{', '.join(diffs)}."
        )
