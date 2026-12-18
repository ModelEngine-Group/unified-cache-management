"""MLA/GQA/FAWA P/D disaggregation role resolution and compatibility checks."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_PD_ROLES = ("kv_producer", "kv_consumer")
_UNSET = "<unset>"
UCM_PD_SIGNATURE_PARAM = "ucm_pd_signature"
UCM_PD_PROMPT_HASH_PARAM = "ucm_pd_prompt_hash"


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
    """Resolve effective P/D role ('kv_producer', 'kv_consumer', or 'kv_both').

    Prefers an explicit child kv_role when set to kv_producer or kv_consumer;
    otherwise inherits the enclosing MultiConnector's PD role.
    """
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
        for axis in ("tp_size", "pp_size", "pcp_size", "dcp_size"):
            val = _as_positive_int(nested.get(axis))
            if val is not None:
                result[axis] = val
    for axis in ("tp_size", "pp_size", "pcp_size", "dcp_size"):
        val = _as_positive_int(cfg.get(f"{side}_{axis}"))
        if val is not None:
            result[axis] = val
    return result


def validate_pd_peer_topology(
    vllm_config: "VllmConfig",
    launch_config: Optional[Mapping[str, Any]],
    pd_role: str,
    raw_extra_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Fail fast when declared prefill/decode parallelism cannot share KV cache.

    GQA requires identical TP/PP/PCP/DCP across prefill and decode. MLA latent
    KV is replicated across TP, DP, EP, and pure-PCP (DCP=1) ranks, so MLA only
    requires matching PP, DCP, and PCP when DCP>1.
    """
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

    candidate_configs: list[Mapping[str, Any]] = []
    if isinstance(raw_extra_config, Mapping):
        candidate_configs.append(raw_extra_config)
    if isinstance(launch_config, Mapping) and launch_config is not raw_extra_config:
        candidate_configs.append(launch_config)
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(ktc, "kv_connector_extra_config", None)
    if (
        isinstance(extra, Mapping)
        and extra is not launch_config
        and extra is not raw_extra_config
    ):
        candidate_configs.append(extra)
    for peer_cfg in get_multi_connector_pd_context(vllm_config).get("peer_configs", ()):
        if isinstance(peer_cfg, Mapping):
            candidate_configs.append(peer_cfg)

    prefill_axes: dict[str, int] = {}
    decode_axes: dict[str, int] = {}
    for cfg in candidate_configs:
        prefill_axes.update(_extract_side_parallel(cfg, "prefill"))
        decode_axes.update(_extract_side_parallel(cfg, "decode"))

    if not prefill_axes and not decode_axes:
        return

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
        checked_axes = ("tp_size", "pp_size", "pcp_size", "dcp_size")

    diffs: list[str] = []
    for axis in checked_axes:
        p_val = prefill_axes.get(axis)
        d_val = decode_axes.get(axis)
        if p_val is not None and d_val is not None and p_val != d_val:
            diffs.append(f"{axis}(prefill={p_val}, decode={d_val})")
            continue
        if pd_role == "kv_consumer" and p_val is not None and p_val != local_axes[axis]:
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


def build_pd_compat_signature(
    vllm_config: "VllmConfig",
    connector: Any,
    sparse_c8_flags: tuple[bool, bool],
) -> dict[str, Any]:
    """Build the launch signature that must match between P and D for cache hits."""
    parallel = vllm_config.parallel_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    speculative_config = getattr(vllm_config, "speculative_config", None)

    is_mla = bool(getattr(model_config, "is_deepseek_mla", False))
    pcp_size = int(getattr(parallel, "prefill_context_parallel_size", 1))
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1))
    mla_pure_pcp_agnostic = is_mla and dcp_size == 1
    interleave = (
        int(getattr(parallel, "cp_kv_cache_interleave_size", 1))
        if (dcp_size > 1 or (pcp_size > 1 and not is_mla))
        else 1
    )
    spec_method = (
        str(getattr(speculative_config, "method", "") or "")
        if speculative_config is not None
        else ""
    )
    spec_tokens = (
        int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
        if speculative_config is not None
        else 0
    )
    hash_meta = ""
    request_hasher = getattr(connector, "request_hasher", None)
    if request_hasher is not None and hasattr(request_hasher, "meta_bytes"):
        hash_meta = request_hasher.meta_bytes.decode("utf-8", errors="replace")

    signature: dict[str, Any] = {
        "model_name": model_config.model.rstrip("/").split("/")[-1],
        "is_mla": is_mla,
        "use_layerwise": bool(getattr(connector, "use_layerwise", False)),
        "pp_size": int(parallel.pipeline_parallel_size),
        "pp_layer_partition": (
            os.getenv("VLLM_PP_LAYER_PARTITION", "")
            if int(parallel.pipeline_parallel_size) > 1
            else ""
        ),
        "dcp_size": dcp_size,
        "cp_kv_cache_interleave_size": interleave,
        "block_size": int(
            getattr(connector, "hash_block_size", cache_config.block_size)
        ),
        "cache_dtype": str(getattr(cache_config, "cache_dtype", "auto")),
        "dtype": str(model_config.dtype),
        "spec_method": spec_method,
        "spec_tokens": spec_tokens,
        "sfa_c8": bool(sparse_c8_flags[0]),
        "li_c8": bool(sparse_c8_flags[1]),
        "hash_meta": hash_meta,
    }
    if not is_mla:
        signature["tp_size"] = int(parallel.tensor_parallel_size)
    if not mla_pure_pcp_agnostic:
        signature["pcp_size"] = pcp_size
    if hasattr(connector, "window_group_ids") and hasattr(connector, "fa_group_ids"):
        has_wa = bool(connector.window_group_ids)
        signature["fawa_has_wa_store"] = has_wa
        if has_wa:
            signature["fawa_wa_file_size"] = int(
                getattr(connector, "file_size", {}).get("WA", 0)
            )
    return signature


def diff_pd_compat_signatures(
    mine: Mapping[str, Any], peer: Mapping[str, Any]
) -> list[str]:
    """Return human-readable field mismatches between two P/D signatures.

    ``mine`` is the decode (kv_consumer) signature and ``peer`` is the prefill
    (kv_producer) signature. For FAWA/V4.1, bounded replay on prefill
    (``peer["fawa_has_wa_store"] == False``) paired with decode without bounded
    replay (``mine["fawa_has_wa_store"] == True``) is compatible because prefill
    only reads FA records and replays SWA; the reverse direction is rejected.
    """
    allow_asymmetric_fawa_replay = (
        mine.get("fawa_has_wa_store") is True and peer.get("fawa_has_wa_store") is False
    )
    diffs: list[str] = []
    for key in sorted(set(mine) | set(peer)):
        if allow_asymmetric_fawa_replay and key in (
            "fawa_has_wa_store",
            "fawa_wa_file_size",
        ):
            continue
        my_val = mine.get(key, _UNSET)
        peer_val = peer.get(key, _UNSET)
        if my_val != peer_val:
            diffs.append(f"{key}(decode={my_val!r}, prefill={peer_val!r})")
    return diffs


def build_pd_prompt_hash_handoff(
    request: Any,
    req_meta: Any,
    block_size: int,
    cp_world_size: int = 1,
) -> Optional[dict[str, Any]]:
    """Build a JSON-safe tail-hash summary of full prompt blocks for P->D handoff.

    Carries only the last full prompt block's hash so the decode node can resume
    incremental decode hashing in O(1) without rehashing the entire prompt.
    """
    if (
        req_meta is None
        or block_size <= 0
        or cp_world_size != 1
        or getattr(request, "mm_features", None)
    ):
        return None
    ucm_block_ids = getattr(req_meta, "ucm_block_ids", None)
    if not ucm_block_ids:
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    prompt_full_blocks = int(prompt_tokens) // block_size
    if prompt_full_blocks <= 0 or prompt_full_blocks > len(ucm_block_ids):
        return None
    last_hash = ucm_block_ids[prompt_full_blocks - 1]
    if not isinstance(last_hash, (bytes, bytearray)) or not last_hash:
        return None
    return {
        "num_blocks": prompt_full_blocks,
        "block_size": block_size,
        "last_hash": bytes(last_hash).hex(),
    }


def seed_hashes_from_pd_prompt_handoff(
    request: Any,
    block_size: int,
    cp_world_size: int = 1,
) -> Optional[list[bytes]]:
    """Reconstruct a placeholder prompt-hash prefix ending at P's tail block hash.

    Decode nodes never load or dump prompt blocks `[0, num_blocks)`, and
    `RequestHasher.make_request_block_hasher` only reads `len(prev)` and
    `prev[-1]` when extending the hash chain into decode blocks.
    """
    if block_size <= 0 or cp_world_size != 1 or getattr(request, "mm_features", None):
        return None
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, Mapping):
        return None
    handoff = params.get(UCM_PD_PROMPT_HASH_PARAM)
    if not isinstance(handoff, Mapping):
        return None
    if handoff.get("block_size") != block_size:
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    expected_blocks = int(prompt_tokens) // block_size
    num_blocks = handoff.get("num_blocks")
    if (
        not isinstance(num_blocks, int)
        or isinstance(num_blocks, bool)
        or num_blocks <= 0
        or num_blocks != expected_blocks
    ):
        return None
    last_hash_hex = handoff.get("last_hash")
    if not isinstance(last_hash_hex, str) or not last_hash_hex:
        return None
    try:
        last_hash = bytes.fromhex(last_hash_hex)
    except ValueError:
        return None
    if not last_hash:
        return None
    return [b""] * (num_blocks - 1) + [last_hash]


def attach_pd_signature_to_txfer_params(
    request: Any,
    txfer_params: Optional[dict[str, Any]],
    local_signature: Optional[Mapping[str, Any]],
    is_kv_consumer: bool,
    prompt_hash_handoff: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Attach UCM's P/D signature and optional prompt tail hash on remote-decode responses."""
    if is_kv_consumer or local_signature is None:
        return txfer_params
    req_params = getattr(request, "kv_transfer_params", None)
    if not isinstance(req_params, Mapping) or not req_params.get("do_remote_decode"):
        return txfer_params
    merged = dict(txfer_params) if txfer_params is not None else {}
    merged[UCM_PD_SIGNATURE_PARAM] = dict(local_signature)
    if prompt_hash_handoff is not None:
        merged[UCM_PD_PROMPT_HASH_PARAM] = dict(prompt_hash_handoff)
    return merged


def _aggregate_finished_with_merge(multi_connector, request, call_child):
    async_saves = 0
    kv_txfer_params = None
    for child in multi_connector._connectors:
        async_save, txfer_params = call_child(child)
        if async_save:
            async_saves += 1
        if txfer_params is not None:
            if kv_txfer_params is not None:
                clashes = set(kv_txfer_params) & set(txfer_params)
                if clashes:
                    raise RuntimeError(
                        "Key clash in kv_transfer_params from multiple "
                        f"connectors: {clashes}"
                    )
                kv_txfer_params.update(txfer_params)
            else:
                kv_txfer_params = dict(txfer_params)
    if async_saves > 1:
        multi_connector._extra_async_saves[request.request_id] = async_saves - 1
    multi_connector._requests_to_connector.pop(request.request_id, None)
    return async_saves > 0, kv_txfer_params


def patch_multi_connector_merge_txfer_params(cls) -> None:
    if cls.__dict__.get("_ucm_txfer_params_merge_patched"):
        return
    if not hasattr(cls, "_aggregate_request_finished") and hasattr(
        cls, "request_finished"
    ):

        def _request_finished_with_merge(self, request, blocks):
            return _aggregate_finished_with_merge(
                self, request, lambda c: c.request_finished(request, blocks)
            )

        cls.request_finished = _request_finished_with_merge
    cls._ucm_txfer_params_merge_patched = True


def patch_ascend_multi_connector_merge_txfer_params(cls) -> None:
    if cls.__dict__.get("_ucm_ascend_txfer_params_merge_patched"):
        return
    if hasattr(cls, "request_finished_all_groups"):

        def _request_finished_all_groups_with_merge(self, request, block_ids):
            if not getattr(self, "_all_support_hma", True):
                assert len(block_ids) == 1, (
                    "HMA with multiple kv_cache_groups requires all "
                    "sub-connectors to support HMA"
                )
                return super(cls, self).request_finished(request, block_ids[0])
            return _aggregate_finished_with_merge(
                self,
                request,
                lambda c: c.request_finished_all_groups(request, block_ids),
            )

        cls.request_finished_all_groups = _request_finished_all_groups_with_merge
    cls._ucm_ascend_txfer_params_merge_patched = True


def ensure_multi_connector_txfer_params_merge() -> None:
    """Apply non-clashing kv_transfer_params merge if MultiConnector is loaded."""
    mc_mod = sys.modules.get(
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector"
    )
    if mc_mod is not None and hasattr(mc_mod, "MultiConnector"):
        patch_multi_connector_merge_txfer_params(mc_mod.MultiConnector)
    amc_mod = sys.modules.get(
        "vllm_ascend.distributed.kv_transfer.ascend_multi_connector"
    )
    if amc_mod is not None and hasattr(amc_mod, "AscendMultiConnector"):
        patch_ascend_multi_connector_merge_txfer_params(amc_mod.AscendMultiConnector)
