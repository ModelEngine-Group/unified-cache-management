# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared runtime context, parallel topology and storage identity contract."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorRole,
)

from ucm.logger import init_logger
from ucm.utils import Config

from .engine_compat import (
    num_attn_modules,
    resolve_state_shard_ranks,
    shared_kv_cache_layers,
)
from .kv_cache_spec import (
    UCMKVCacheSpec,
    is_block_first_layout,
    parse_kv_cache_config,
)
from .store_client import BLOCK_ID_SIZE

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


logger = init_logger(__name__)


# Development format revision; compatibility with old records is not maintained.
UCM_CHUNK_ID_VERSION = 9
UCM_CONNECTOR_V2_NAME = "UCMConnectorV2"
_CONNECTOR_LAUNCH_KEYS = (
    "chunk_size",
    "use_prefetch",
    "use_layerwise",
    "wa_dump_block_wise",
    "load_tokens_threshold",
    "metrics_flush_interval_s",
    "store_module",
)


class ParallelRank(NamedTuple):
    """This worker's coordinates inside the engine's parallel groups."""

    tp_rank: int = 0
    pp_rank: int = 0
    pcp_rank: int = 0


@dataclass(frozen=True)
class ParallelTopology:
    tp_size: int = 1
    pp_size: int = 1
    pcp_size: int = 1
    dcp_size: int = 1
    cp_kv_cache_interleave_size: int = 1
    pp_partition: str = ""

    @classmethod
    def from_config(cls, config: VllmConfig) -> ParallelTopology:
        parallel_config = config.parallel_config
        if parallel_config.nnodes_within_dp != 1:
            raise ValueError(
                "UCM v2 requires each DP replica's workers on one node; "
                "cross-node TP/PP/PCP/DCP is not supported"
            )
        # Engine configuration validation owns dimensions and legal TP/PCP/DCP
        # combinations. Only project the already-resolved configuration here.
        return cls(
            tp_size=parallel_config.tensor_parallel_size,
            pp_size=parallel_config.pipeline_parallel_size,
            pcp_size=parallel_config.prefill_context_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
            pp_partition=os.getenv("VLLM_PP_LAYER_PARTITION", ""),
        )

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size * self.pcp_size


@dataclass(frozen=True)
class UCMStorageHandshake(KVConnectorHandshakeMetadata):
    rank: ParallelRank
    cache_block_size: int
    spec: UCMKVCacheSpec | None = None
    shards_by_group: tuple[tuple[int, tuple[tuple[int, int], ...]], ...] = ()


def make_ucm_chunk_ids(
    chunk_hashes: Sequence[bytes],
    *,
    group_id: int,
    head_shard: int = 0,
    dcp_shard: int = 0,
) -> tuple[bytes, ...]:
    """Keep 13 digest bytes and append one byte per logical shard coordinate."""
    suffix = bytes((group_id, head_shard, dcp_shard))
    prefix_size = BLOCK_ID_SIZE - len(suffix)
    return tuple(digest[:prefix_size] + suffix for digest in chunk_hashes)


def _parse_launch_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Validate ucm_connectors entry and extract Connector v2 / Store config."""
    connectors = raw_config.get("ucm_connectors")
    if not isinstance(connectors, list) or len(connectors) != 1:
        raise ValueError(
            "UCM v2 requires 'ucm_connectors' with a single connector entry"
        )
    entry = connectors[0]
    if not isinstance(entry, dict):
        raise ValueError("UCM v2 'ucm_connectors[0]' must be a mapping")
    name = entry.get("ucm_connector_name")
    if name != UCM_CONNECTOR_V2_NAME:
        raise ValueError(
            f"UCM v2 requires ucm_connector_name={UCM_CONNECTOR_V2_NAME!r}, "
            f"got {name!r}"
        )
    connector_config = entry.get("ucm_connector_config")
    if not isinstance(connector_config, dict):
        raise ValueError("UCM v2 'ucm_connector_config' must be a mapping")
    launch_config = {
        key: value for key, value in raw_config.items() if key != "ucm_connectors"
    }
    for key in _CONNECTOR_LAUNCH_KEYS:
        if key not in launch_config and key in connector_config:
            launch_config[key] = connector_config[key]
    store_config = {
        key: value for key, value in connector_config.items() if value is not None
    }
    # v1 accepts colon-separated paths. Native Posix expects a list.
    backends = store_config.get("storage_backends")
    if isinstance(backends, str):
        store_config["storage_backends"] = backends.split(":")
    launch_config["store_config"] = store_config
    return launch_config


def _load_launch_config(vllm_config: "VllmConfig") -> dict[str, Any]:
    """Resolve kv_connector_extra_config through the shared ucm.utils.Config.

    The UCM_CONFIG_FILE yaml and terminal-input forms resolve like v1 connectors,
    requiring a single UCMConnectorV2 entry under ucm_connectors.
    """
    raw_config = dict(Config(vllm_config.kv_transfer_config).get_config())
    return _parse_launch_config(raw_config)


def _worker_rank(topology: ParallelTopology, rank: ParallelRank) -> int:
    """Flatten PP/PCP/TP coordinates within one DP replica, TP innermost."""
    return (
        rank.pp_rank * topology.pcp_size + rank.pcp_rank
    ) * topology.tp_size + rank.tp_rank


def _worker_parallel_ranks(topology: ParallelTopology) -> ParallelRank:
    """This worker's (tp_rank, pp_rank, pcp_rank), read from vLLM's groups."""
    from vllm.distributed.parallel_state import (
        get_pcp_group,
        get_pp_group,
        get_tp_group,
    )

    pcp_rank = get_pcp_group().rank_in_group if topology.pcp_size > 1 else 0
    return ParallelRank(
        tp_rank=get_tp_group().rank_in_group,
        pp_rank=get_pp_group().rank_in_group,
        pcp_rank=pcp_rank,
    )


def _dump_raw_kv_cache_config(kv_cache_config: KVCacheConfig, rank: int | None) -> None:
    """Write the raw KVCacheConfig vLLM handed over to a JSON file.

    Enabled by ``UCM_V2_DUMP_CONFIG=<path>``; a ``%d`` in the path receives
    the DP-local worker rank so shards can be captured side by side. Separate
    DP replicas should use separate output paths.
    """

    path_template = os.environ.get("UCM_V2_DUMP_CONFIG", "")
    if not path_template:
        return
    path = Path(
        path_template % rank
        if "%d" in path_template or "%s" in path_template
        else path_template
    )

    # Native configuration, group specs and tensor descriptors are dataclasses.
    # JSON's leaf fallback is needed for dtype and enum values only.
    payload = asdict(kv_cache_config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as config_file:
        json.dump(payload, config_file, indent=2, ensure_ascii=False, default=str)
    logger.info(
        "[ucm-v2] raw KVCacheConfig dumped to %s (num_blocks=%s, tensors=%d, groups=%d)",
        path,
        payload["num_blocks"],
        len(kv_cache_config.kv_cache_tensors),
        len(kv_cache_config.kv_cache_groups),
    )


def _normalize_hf_overrides(hf_overrides: Any) -> Any:
    """Convert ModelConfig.hf_overrides into a deterministic JSON-safe value."""
    if not hf_overrides:
        return None
    if callable(hf_overrides):
        return f"{hf_overrides.__module__}.{hf_overrides.__qualname__}"
    return dict(hf_overrides)


def _compute_fingerprint(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    spec: UCMKVCacheSpec,
    parallel_topology: ParallelTopology,
    *,
    device_type: str,
    model_dtype: str,
    requested_chunk_size: int | None,
    use_layerwise: bool,
    num_hash_lookahead_tokens: int = 0,
) -> str:
    """Hash all model, parallel and layout settings that affect stored bytes."""
    model_config = vllm_config.model_config
    speculative_config = vllm_config.speculative_config
    additional_config = vllm_config.additional_config or {}
    attention_config = getattr(vllm_config, "attention_config", None)
    fingerprint_schema = {
        "device_type": device_type,
        "model_dtype": model_dtype,
        "chunk_size": (
            requested_chunk_size if parallel_topology.pp_size > 1 else spec.chunk_size
        ),
        "parallel_topology": asdict(parallel_topology),
        "format_version": UCM_CHUNK_ID_VERSION,
        "use_layerwise": use_layerwise,
        "model_identity": {
            "model": Path(model_config.model.rstrip("/")).name,
            "revision": model_config.revision,
            "code_revision": model_config.code_revision,
            "hf_overrides": _normalize_hf_overrides(
                getattr(model_config, "hf_overrides", None)
            ),
        },
        "quantization": getattr(model_config, "quantization", None),
        "speculative": (
            {
                "method": speculative_config.method,
                "num_speculative_tokens": speculative_config.num_speculative_tokens,
                "draft_decode_context_parallel_size": getattr(
                    speculative_config, "draft_decode_context_parallel_size", None
                ),
                "num_hash_lookahead_tokens": num_hash_lookahead_tokens,
            }
            if speculative_config is not None
            else None
        ),
        "sparse": {
            "enable_sparse_sfa_c8": bool(
                additional_config.get("enable_sparse_sfa_c8", False)
            ),
            "enable_sparse_li_c8": bool(
                additional_config.get("enable_sparse_li_c8", False)
            ),
            "enable_sparse_li_c4": bool(
                additional_config.get("enable_sparse_li_c4", False)
            ),
            "indexer_kv_dtype": getattr(attention_config, "indexer_kv_dtype", None),
        },
        "kv_dtype": vllm_config.cache_config.cache_dtype,
        "mamba_dtype": vllm_config.cache_config.mamba_cache_dtype,
        "mamba_ssm_dtype": vllm_config.cache_config.mamba_ssm_cache_dtype,
        "kv_cache_layout": kv_cache_config.kv_cache_layout,
        # vLLM decides which groups are stored; a change makes new records.
        "stored_groups": [
            (group.group_id, group.block_size)
            for group in spec.groups
            if group.is_persistent
        ],
        "ascend_gqa_head_first": (
            envs.VLLM_KV_CACHE_LAYOUT in ("LBHNC", "HND")
            if device_type == "npu"
            else None
        ),
    }
    if is_block_first_layout(kv_cache_config, device_type):
        # Group spans include page padding but exclude the unused slot tail.
        fingerprint_schema["block_first_store_format"] = 2
    return hashlib.sha256(
        json.dumps(
            fingerprint_schema, sort_keys=True, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class UCMRuntimeContext:
    """Stable configuration, process identity and logical KV contract.

    Constructed independently for each role; owns no requests, physical KV
    views, raw engine configurations or transfer lifetimes.
    """

    role: KVConnectorRole
    device_type: str
    engine_id: str | None
    worker_rank: int | None
    rank: ParallelRank | None
    parallel_topology: ParallelTopology
    launch_config: dict[str, Any]
    use_prefetch: bool
    use_layerwise: bool
    spec: UCMKVCacheSpec
    fingerprint: str
    state_shard_ranks: dict[int, tuple[int, ...]] = field(default_factory=dict)
    shared_kv_cache_layers: frozenset[str] = field(default_factory=frozenset)
    num_hash_lookahead_tokens: int = 0
    drop_eagle_block: bool = False
    hash_block_size: int = 1

    def store_runtime(self, block_size: int, *, device_id: int = 0) -> dict[str, Any]:
        # CacheRegion derives its abstract socket name from unique_id (at most
        # 96 bytes of [A-Za-z0-9._-]). Hash engine_id (which vLLM/Ascend may
        # extend) to 32 hex chars; omit unique_id when engine_id is absent so
        # proxy Dict conversion never sees None.
        runtime: dict[str, Any] = {
            "llm_role": (
                "scheduler" if self.role == KVConnectorRole.SCHEDULER else "worker"
            ),
            "worker_number": self.parallel_topology.world_size,
            "worker_index": self.worker_rank if self.worker_rank is not None else 0,
            "device_id": device_id,
            "block_size": block_size,
        }
        if self.engine_id is not None:
            domain_id = hashlib.sha256(self.engine_id.encode("utf-8")).hexdigest()[:32]
            runtime["unique_id"] = domain_id
            logger.info(
                "UCM cache domain %s from engine_id %s", domain_id, self.engine_id
            )
        return runtime

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> UCMRuntimeContext:
        launch_config = _load_launch_config(vllm_config)
        # vLLM's resolved scheduler token-alignment granularity, not the raw
        # CacheConfig block size: DCP-scaled for a single sharded group, or
        # the LCM of effective group block sizes across multiple groups.
        from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        chunk_size = launch_config.get("chunk_size")
        if chunk_size is not None:
            chunk_size = int(chunk_size)
        parallel_topology = ParallelTopology.from_config(vllm_config)
        rank = (
            _worker_parallel_ranks(parallel_topology)
            if role == KVConnectorRole.WORKER
            else None
        )
        worker_rank = (
            _worker_rank(parallel_topology, rank) if rank is not None else None
        )
        _dump_raw_kv_cache_config(kv_cache_config, worker_rank)
        device_type = vllm_config.device_config.device_type
        text_config = vllm_config.model_config.hf_text_config
        spec: UCMKVCacheSpec = parse_kv_cache_config(
            kv_cache_config,
            scheduler_block_size=scheduler_block_size,
            hf_text_config=text_config,
            chunk_size=chunk_size,
            dcp_size=parallel_topology.dcp_size,
            device_type=device_type,
            defer_chunk_size=parallel_topology.pp_size > 1,
            num_attn_module=num_attn_modules(vllm_config.model_config.hf_config),
        )
        state_shard_ranks = (
            resolve_state_shard_ranks(
                kv_cache_config,
                spec,
                parallel_topology,
                device_type=device_type,
            )
            if role == KVConnectorRole.WORKER
            else {}
        )
        shared_layers = (
            shared_kv_cache_layers(vllm_config)
            if role == KVConnectorRole.WORKER
            else frozenset()
        )
        model_dtype = str(vllm_config.model_config.dtype).rsplit(".", 1)[-1]
        block_first = is_block_first_layout(kv_cache_config, device_type)
        use_prefetch = bool(launch_config.get("use_prefetch", True))
        use_layerwise = bool(
            launch_config.get(
                "use_layerwise", device_type != "cuda" and not block_first
            )
        )
        if (device_type == "cuda" or block_first) and use_layerwise:
            logger.warning(
                "UCM v2 on %s (%s) only supports non-layerwise loads. "
                "Overriding use_layerwise=True with False.",
                device_type,
                kv_cache_config.kv_cache_layout,
            )
            use_layerwise = False
        num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        speculative_config = vllm_config.speculative_config
        drop_eagle_block = (
            not num_hash_lookahead_tokens
            and speculative_config is not None
            and speculative_config.use_eagle_block_drop()
        )
        fingerprint = _compute_fingerprint(
            vllm_config,
            kv_cache_config,
            spec,
            parallel_topology,
            device_type=device_type,
            model_dtype=model_dtype,
            requested_chunk_size=chunk_size,
            use_layerwise=use_layerwise,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        logger.info(
            "UCM fingerprint=%s model=%s device=%s dtype=%s chunk_size=%d "
            "topology=%s prefetch=%s layerwise=%s lookahead=%d",
            fingerprint,
            vllm_config.model_config.model,
            device_type,
            model_dtype,
            spec.chunk_size,
            parallel_topology,
            use_prefetch,
            use_layerwise,
            num_hash_lookahead_tokens,
        )
        return cls(
            role=role,
            device_type=device_type,
            engine_id=vllm_config.kv_transfer_config.engine_id,
            worker_rank=worker_rank,
            rank=rank,
            parallel_topology=parallel_topology,
            launch_config=launch_config,
            use_prefetch=use_prefetch,
            use_layerwise=use_layerwise,
            spec=spec,
            fingerprint=fingerprint,
            state_shard_ranks=state_shard_ranks,
            shared_kv_cache_layers=shared_layers,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            drop_eagle_block=drop_eagle_block,
            hash_block_size=hash_block_size,
        )
