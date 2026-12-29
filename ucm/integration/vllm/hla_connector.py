# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import copy
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.platforms import current_platform
from vllm.v1 import kv_cache_interface
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.request import RequestStatus

from ucm.integration.vllm.cache_config import (
    cache_stage_rank_count,
    configure_cache_capacity,
)
from ucm.integration.vllm.device import create_device
from ucm.integration.vllm.kv_cache_compat import GroupSpec
from ucm.integration.vllm.kv_cache_metadata import export_kv_cache_metadata
from ucm.integration.vllm.request_hasher import RequestHasher
from ucm.integration.vllm.ucm_connector import (
    DumpBatchTask,
    KVCacheLayout,
    KVCacheSegment,
    KVConnectorTransferResults,
    PendingLoadTask,
    RequestDispatchMeta,
    RequestMeta,
    UCMConnectorMetadata,
    UCMDirectConnector,
    UCMLiteConnector,
    UCMWorkerMetadata,
    _finished_decode_offload_tokens,
    _get_store_gc_block_size,
    _get_store_io_sizes,
    _iter_cached_reqs,
    _record_counter,
    _scheduler_read_block_size,
    _short_list,
    _use_ucm_connector_cpu_affinity,
)
from ucm.logger import init_logger
from ucm.shared.metrics import ucmmetrics
from ucm.sparse.state import has_ucm_sparse
from ucm.store.factory_v1 import UcmConnectorFactoryV1
from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

FullAttentionSpec = getattr(kv_cache_interface, "FullAttentionSpec", ())
UniformTypeKVCacheSpecs = (
    GroupSpec,
    getattr(kv_cache_interface, "UniformTypeKVCacheSpecs", ()),
)

logger = init_logger(__name__)


def _kv_cache_tensor_layers(raw_tensor) -> list[str]:
    """Read layer names from both new and legacy vLLM tensor descriptors."""
    names = getattr(raw_tensor, "layers", None)
    if names is None:
        names = getattr(raw_tensor, "shared_by", None)
    return names if names is not None else []


@dataclass
class HLARequestMeta(RequestMeta):
    """RequestMeta extended with per-group block tracking for hybrid models."""

    group_ucm_block_ids: list[list[bytes]] = field(default_factory=list)
    group_vllm_block_ids: list[list[int]] = field(default_factory=list)
    # Decode offload only: next undumped full-attention block per group.
    group_next_dump_block: list[int] = field(default_factory=list)
    # Decode offload only: an LCM boundary just crossed whose state block is
    # still intact in MambaManager for at most one async-scheduling lag step.
    pending_state_boundary: int = 0
    # Highest full LCM state boundary dumped per state group id.
    last_dumped_state_boundary: dict[int, int] = field(default_factory=dict)
    group_partial_block_ids: list[dict[int, bytes]] = field(default_factory=list)
    group_load_keys: dict[int, bytes] = field(default_factory=dict)


@dataclass
class HLARequestDispatchMeta(RequestDispatchMeta):
    """Extends RequestDispatchMeta with full-attn block count for MLA rank scoping."""

    load_full_attn_count: int = 0
    dump_full_attn_count: int = 0
    load_group_ids: list[int] = field(default_factory=list)
    dump_group_ids: list[int] = field(default_factory=list)


@dataclass
class HLAWorkerMetadata(UCMWorkerMetadata):
    """Worker metadata of stages that share one store and differ by key.

    The stages dump disjoint key namespaces, so non-MLA dump success is the
    intersection inside a stage, unioned across stages. Under DCP every rank
    dumps its own shard keys, so a stage is the union of its ranks there too.

    Dump failures union as well: a rank that failed to write its shard keeps
    the scheduler's missing mark for the logical block.
    """

    dcp_world_size: int = 1

    def fresh(self) -> "HLAWorkerMetadata":
        return type(self)(is_mla=self.is_mla, dcp_world_size=self.dcp_world_size)

    def aggregate(self, other: Any) -> Any:
        assert isinstance(other, HLAWorkerMetadata)
        assert self.is_mla == other.is_mla
        assert self.dcp_world_size == other.dcp_world_size

        self._merge_dump_key_step_id(other)
        self.load_failed_reqs.update(other.load_failed_reqs)
        self.missing_reqs.update(other.missing_reqs)
        self.missing_blocks.update(other.missing_blocks)
        for dump_batch_id, num_reports in other.completed_dump_batches.items():
            self.completed_dump_batches[dump_batch_id] = (
                self.completed_dump_batches.get(dump_batch_id, 0) + num_reports
            )
        self.dump_failed_blocks.update(other.dump_failed_blocks)
        self.unhealthy_layers.update(other.unhealthy_layers)
        # Stage keys are disjoint, so the MLA union already spans stages.
        # DCP ranks write disjoint shard keys, so they union as well.
        if self.is_mla or self.dcp_world_size > 1:
            self.dump_succeeded_blocks.update(other.dump_succeeded_blocks)
            return self
        by_stage = self.dump_succeeded_by_stage
        if not by_stage:
            by_stage[self.pp_rank] = set(self.dump_succeeded_blocks)
        if other.pp_rank in by_stage:
            by_stage[other.pp_rank].intersection_update(other.dump_succeeded_blocks)
        else:
            by_stage[other.pp_rank] = set(other.dump_succeeded_blocks)
        self.dump_succeeded_blocks = set().union(*by_stage.values())
        return self


@dataclass
class HLAPendingLoad:
    request_id: str
    tasks: list[PendingLoadTask] = field(default_factory=list)
    load_bytes: int = 0
    failed: bool = False
    event_handle: int = 0
    # Submitted block count (MLA + state tasks), captured before draining
    # so completed stats are independent of per-task failures.
    num_blocks: int = 0


def layer_name_to_kv_cache_spec(
    kv_cache_config: "KVCacheConfig",
) -> dict[str, list[KVCacheSpec]]:
    """Map each model layer name to its concrete KVCacheSpec.

    Handles merged group specs and UniformTypeKVCacheSpecs (per-layer
    ``kv_cache_specs`` entries).
    """
    out: dict[str, list[KVCacheSpec]] = defaultdict(list)
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            by_name = spec.kv_cache_specs
            for name in group.layer_names:
                out[name].append(by_name[name])
        else:
            for name in group.layer_names:
                out[name].append(spec)
    return out


def block_size_from_kv_cache_spec(
    spec: KVCacheSpec, vllm_config: Optional["VllmConfig"] = None
) -> int:
    """Token block size used for KV scheduling / hashing for one group spec.

    DCP shards the token dimension of ``dcp_sharded`` specs across ranks: one
    scheduler block covers ``block_size * dcp`` tokens while every rank still
    stores one ``block_size``-token page. Mamba state is never sharded and
    keeps its own block size. Without a config the per-rank size is returned.
    """
    dcp_world_size = getattr(
        getattr(vllm_config, "parallel_config", None),
        "decode_context_parallel_size",
        1,
    )
    # A projected v0.35 group retains both fields even with no local layers.
    if isinstance(spec, UniformTypeKVCacheSpecs) and not hasattr(
        spec, "manager_config"
    ):
        inner_specs = spec.kv_cache_specs.values()
        block_size = next(iter(inner_specs)).block_size
        sharded = any(
            bool(getattr(inner, "dcp_sharded", False)) for inner in inner_specs
        )
    else:
        block_size = spec.block_size
        sharded = bool(getattr(spec, "dcp_sharded", False))
    if sharded and dcp_world_size > 1:
        return block_size * dcp_world_size
    return block_size


def is_mamba_align_kv_cache_spec(spec: KVCacheSpec) -> bool:
    if hasattr(spec, "is_mamba_align"):
        return spec.is_mamba_align
    if isinstance(spec, UniformTypeKVCacheSpecs):
        sample = next(iter(spec.kv_cache_specs.values()))
        return is_mamba_align_kv_cache_spec(sample)
    return isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align"


def participates_in_prefix_caching(spec: KVCacheSpec) -> bool:
    """Read HLA prefix-cache eligibility, excluding transient GLM indexer state."""
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return getattr(spec, "prefix_cacheable", True) and all(
            participates_in_prefix_caching(inner)
            for inner in spec.kv_cache_specs.values()
        )
    if any(base.__name__ == "CircularBufferSpec" for base in type(spec).__mro__):
        return False
    # Ascend KpoolTail is request-local ring state,
    # not a historical prefix, even when KV transfer is enabled.
    return bool(getattr(spec, "prefix_cacheable", True)) and bool(
        getattr(spec, "participates_in_prefix_caching", True)
    )


def kv_cache_layout_name(kv_cache_config: "KVCacheConfig") -> str:
    """Return the resolved layout name, without an enum class prefix."""
    raw = getattr(kv_cache_config, "kv_cache_layout", None)
    return str(raw or "").split(".")[-1]


def is_cuda_blhnc_layout(kv_cache_config: "KVCacheConfig") -> bool:
    return (
        current_platform.is_cuda() and kv_cache_layout_name(kv_cache_config) == "BLHNC"
    )


def is_cuda_blnhc_layout(kv_cache_config: "KVCacheConfig") -> bool:
    """CUDA qwen3-flash-next block-first layout. NPU keeps its current path."""
    return (
        current_platform.is_cuda_alike()
        and kv_cache_layout_name(kv_cache_config) == "BLNHC"
    )


def is_npu_layer_major_blnhc(kv_cache_config: "KVCacheConfig") -> bool:
    """NPU flash-next whose BLNHC name still stores each layer's blocks contiguously."""
    if getattr(current_platform, "device_type", None) != "npu":
        return False
    if kv_cache_layout_name(kv_cache_config) != "BLNHC":
        return False
    saw_multi_layer = False
    for raw in getattr(kv_cache_config, "kv_cache_tensors", []) or []:
        names = _kv_cache_tensor_layers(raw)
        if len(names) <= 1:
            continue
        layer_stride = int(getattr(raw, "layer_stride", 0) or 0)
        block_stride = int(getattr(raw, "block_stride", 0) or 0)
        if layer_stride <= 0 or block_stride <= 0 or layer_stride <= block_stride:
            return False
        saw_multi_layer = True
    return saw_multi_layer


def uses_packed_hla_layout(kv_cache_config: "KVCacheConfig") -> bool:
    """Select per-group packed copies for block-first HLA layouts."""
    return is_cuda_blhnc_layout(kv_cache_config) or (
        getattr(current_platform, "device_type", None) == "npu"
        and kv_cache_layout_name(kv_cache_config) == "BLNHC"
        and not is_npu_layer_major_blnhc(kv_cache_config)
    )


def ple_stage_row_map(block_ids: list[int]) -> dict[int, int]:
    """Map each live block id to a dense row in the layerwise PLE stage.

    Block id 0 is the vLLM null slot and is omitted. Rows follow first-seen
    order so the stage is one full page per block in this dump or load.
    """
    rows: dict[int, int] = {}
    for block_id in block_ids:
        block_id = int(block_id)
        if block_id == 0 or block_id in rows:
            continue
        rows[block_id] = len(rows)
    return rows


def npu_flash_next_store_columns(
    n_slots: int,
    full_page: int,
    compressed_page: int,
    ple_page: Optional[int],
    layerwise: bool,
) -> tuple[list[int], int, int]:
    """Column sizes, one shard, and the single UCM block size.

    Whole-store lists every column of the block. Layerwise lists one shard;
    the block is ``n_slots`` of those shards. ``ple_page`` is ``None`` on a
    PP stage without the PLE layer, which then has no PLE column.
    """
    if layerwise:
        columns = [full_page, compressed_page]
        shard = full_page + compressed_page
        return columns, shard, shard * n_slots
    columns = [full_page] * n_slots + [compressed_page] * n_slots
    if ple_page:
        columns.append(ple_page)
    total = sum(columns)
    return columns, total, total


def npu_flash_next_column_owners(
    n_slots: int,
    full_gid: int,
    linear_gids: list[int],
    ple_gid: Optional[int],
    layerwise: bool,
    n_linear_slots: Optional[int] = None,
) -> dict[int, set[tuple[int, int]]]:
    """Group id to the ``(type_id, slot)`` columns that group fills.

    ``n_slots`` counts every full-attention slot, including MTP draft slots
    that have no linear counterpart. ``n_linear_slots`` is how many of them
    the linear groups fill; it defaults to ``n_slots``.
    """
    owned: dict[int, set[tuple[int, int]]] = {}
    linear_slots = n_slots if n_linear_slots is None else n_linear_slots
    if layerwise:
        owned[full_gid] = {
            (type_id, slot) for type_id in (0, 1) for slot in range(n_slots)
        }
        for gid in linear_gids:
            owned[gid] = {(0, slot) for slot in range(linear_slots)}
        if ple_gid is not None:
            owned[ple_gid] = {(0, 0)}
        return owned
    owned[full_gid] = {(type_id, 0) for type_id in range(n_slots * 2)}
    for gid in linear_gids:
        owned[gid] = {(type_id, 0) for type_id in range(linear_slots)}
    if ple_gid is not None:
        owned[ple_gid] = {(n_slots * 2, 0)}
    return owned


def _is_embedded_mtp_layer(layout, name: str, num_hidden_layers: int) -> bool:
    """MTP draft modules register as model.layers.<num_hidden_layers>."""
    return (
        num_hidden_layers > 0
        and layout.layer_name_to_id.get(name, -1) >= num_hidden_layers
    )


def _layer_ordinal(layer_name: str) -> Optional[int]:
    parts = layer_name.split(".")
    if "layers" not in parts:
        return None
    index = parts.index("layers") + 1
    if index < len(parts) and parts[index].isdigit():
        return int(parts[index])
    return None


def blnhc_layer_role(layer_name: str) -> str:
    """Classify one flash-next layer as raw_key, compressed, ple, or plain.

    ``raw_key`` matches a dotted segment that is exactly ``raw_key`` or starts
    with ``raw_key_`` (engine QSA owner uses ``...indexer.raw_key_cache``).
    Underscore-splitting alone would turn ``raw_key_cache`` into
    ``raw``/``key``/``cache`` and miss the role.
    """
    parts = [part for part in layer_name.lower().replace("-", "_").split(".") if part]
    tokens: list[str] = []
    for part in parts:
        tokens.append(part)
        tokens.extend(piece for piece in part.split("_") if piece)
    if any(part == "raw_key" or part.startswith("raw_key_") for part in parts):
        return "raw_key"
    if "raw_key" in tokens:
        return "raw_key"
    if any("compress" in token for token in tokens):
        return "compressed"
    if "ple" in tokens:
        return "ple"
    return ""


# Groups and tensors with these roles are recomputed. They do not take a hash
# or a store column.
_BLNHC_UNHASHED_ROLES = ("compressed", "raw_key")


def blnhc_group_role(layer_names: list[str]) -> str:
    """Return a role only when every layer in the group has that same role."""
    roles = [blnhc_layer_role(name) for name in layer_names]
    if not roles or any(role == "" for role in roles):
        return ""
    if len(set(roles)) == 1:
        return roles[0]
    return ""


def group_state_flags(
    kv_cache_config: "KVCacheConfig", group, role: Optional[str] = None
) -> tuple[bool, bool]:
    """Return ``(is_mamba_align, is_ple)`` for one cache group.

    PLE keeps the state-hash role even when its spec is not mamba-align.
    A mamba-align spec with a PLE, compressed, or raw_key role does not.
    ``role`` is the group's role over all its layers; under PP the scheduler
    only sees stage 0's layer names, so the caller supplies the merged one.
    """
    if not getattr(group, "enable_kv_transfer", True):
        return False, False
    if role is None:
        role = ""
        if is_cuda_blnhc_layout(kv_cache_config) or is_npu_layer_major_blnhc(
            kv_cache_config
        ):
            role = blnhc_group_role(group.layer_names)
    is_mamba_align = is_mamba_align_kv_cache_spec(group.kv_cache_spec) and role not in (
        "ple",
        *_BLNHC_UNHASHED_ROLES,
    )
    return is_mamba_align, role == "ple"


def state_group_ids(kv_cache_config: "KVCacheConfig") -> set[int]:
    """Group ids whose load must stay on the submitting rank."""
    return {
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if any(group_state_flags(kv_cache_config, group))
    }


def extend_non_null(
    dst_ucm_block_ids: list[bytes],
    dst_vllm_block_ids: list[int],
    dst_group_ids: list[int],
    src_ucm_block_ids: list[bytes],
    src_vllm_block_ids: list[int],
    group_id: int,
) -> None:
    # Skip vLLM null blocks (block_id=0) used as mamba-align placeholders.
    for ucm_block_id, vllm_block_id in zip(src_ucm_block_ids, src_vllm_block_ids):
        if vllm_block_id == 0:
            continue
        dst_ucm_block_ids.append(ucm_block_id)
        dst_vllm_block_ids.append(vllm_block_id)
        dst_group_ids.append(group_id)


def _detect_engine_keeps_decode_mamba_state(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> bool:
    """Return True when vLLM's MambaManager holds the latest decode-crossed
    boundary state alive until free() (vLLM >= 0.35 with sparse retention)."""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    except Exception:
        return False
    if not hasattr(MambaManager, "cache_blocks_on_free"):
        return False
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None and not getattr(
        cache_config, "enable_prefix_caching", True
    ):
        return False
    retention = getattr(kv_cache_config, "prefix_cache_retention_interval", None)
    if retention is None and cache_config is not None:
        retention = getattr(cache_config, "prefix_cache_retention_interval", None)
    return retention is not None


def _normalize_tensor_size_list(tensor_size_list: Any) -> list[int]:
    if isinstance(tensor_size_list, np.ndarray):
        return [int(v) for v in tensor_size_list.reshape(-1).tolist()]
    if isinstance(tensor_size_list, (list, tuple)):
        return [int(v) for v in tensor_size_list]
    return [int(tensor_size_list)]


@dataclass
class GroupInfo:
    """Per-group metadata used by :class:`KVCacheGroupManager`."""

    group_id: int
    block_size: int
    layer_names: tuple[str, ...]
    # Independent hash chain seed per group (see ``KVCacheGroupManager``).
    seed: bytes
    is_mamba_align: bool = False
    is_ple: bool = False
    is_compressed: bool = False
    is_raw_key: bool = False
    block_hasher: Optional[Callable[["Request"], list[bytes]]] = None
    participates_in_prefix_caching: bool = True

    @property
    def is_state_hash(self) -> bool:
        """Mamba-align and flash-next PLE share the state-hash lookup."""
        return self.is_mamba_align or self.is_ple

    @property
    def is_full_attention(self) -> bool:
        return (
            self.participates_in_prefix_caching
            and not self.is_mamba_align
            and not self.is_ple
            and not self.is_compressed
            and not self.is_raw_key
        )


def _packed_descriptor_ranges(kv_cache_config, layer_to_group, allow_aliases):
    """Yield one entry per persisted copy column, in Store order."""
    for raw in kv_cache_config.kv_cache_tensors:
        names = _kv_cache_tensor_layers(raw)
        group_ids = {layer_to_group.get(name) for name in names}
        if not group_ids or group_ids == {None}:
            continue
        if allow_aliases and raw.layer_stride == 0 and not raw.host_resident:
            for name in names:
                if name in layer_to_group:
                    yield raw, [name], layer_to_group[name], True
            continue
        if len(group_ids) != 1 or None in group_ids or raw.host_resident:
            raise ValueError(
                "Packed KV descriptor must belong to one device cache group."
            )
        yield raw, names, next(iter(group_ids)), False


def packed_hla_store_format(
    kv_cache_config: "KVCacheConfig", allow_aliases: bool = False
) -> tuple:
    """Describe the shared shard format using scheduler-visible cache metadata."""
    layers = {}
    group_order = []
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        if not getattr(
            group, "enable_kv_transfer", True
        ) or not participates_in_prefix_caching(spec):
            continue
        group_order.append((gid, tuple(group.layer_names)))
        for name in group.layer_names:
            layer_spec = (
                spec.kv_cache_specs[name]
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else spec
            )
            layers[name] = (
                gid,
                layer_spec.block_size,
                layer_spec.page_size_bytes,
                str(getattr(layer_spec, "dtype", None)),
                tuple(str(dtype) for dtype in getattr(layer_spec, "dtypes", ())),
                tuple(tuple(shape) for shape in getattr(layer_spec, "shapes", ())),
                str(getattr(layer_spec, "kv_quant_mode", None)),
            )

    layer_to_group = {name: metadata[0] for name, metadata in layers.items()}
    columns = tuple(
        (
            layers[names[0]][2] if aliased else raw.layer_stride * len(names),
            tuple((name, layers[name]) for name in names),
        )
        for raw, names, _, aliased in _packed_descriptor_ranges(
            kv_cache_config, layer_to_group, allow_aliases
        )
    )
    return tuple(group_order), columns


@dataclass
class SchedulerContext:
    """Scheduler-side context: the local config only sees stage 0, so the
    workers' handshake facts land here. Later facts become fields, not
    constructor parameters of their consumers."""

    role_by_gid: dict[int, str]
    owner_stages: dict[int, list[int]]
    pp_size: int


def _resolve_hash_block_size(kv_cache_config, vllm_config) -> Optional[int]:
    """Hash granularity the engine resolved; 0.30 keeps it off KVCacheConfig."""
    if getattr(kv_cache_config, "hash_block_size", None) is not None:
        return kv_cache_config.hash_block_size
    if vllm_config is None:
        return None
    try:
        from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    except ImportError:
        return None
    try:
        _, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    except Exception as e:
        logger.warning("Cannot resolve the hash granularity: %s", e)
        return None
    return hash_block_size


class KVCacheGroupManager:
    """Group-aware hashing and two-stage lookup for hybrid (HLA) connectors."""

    def __init__(
        self,
        kv_cache_config: "KVCacheConfig",
        vllm_config: Optional["VllmConfig"],
        request_hasher: "RequestHasher",
        base_seed: bytes,
        context: Optional[SchedulerContext] = None,
        block_hash_cache_size: int = 0,
    ) -> None:
        self.request_hasher = request_hasher
        self.dcp_world_size = getattr(
            getattr(vllm_config, "parallel_config", None),
            "decode_context_parallel_size",
            1,
        )
        self.groups_by_id: list[GroupInfo] = []
        self.full_attn_groups: list[GroupInfo] = []
        self.state_groups: list[GroupInfo] = []
        self.non_prefix_groups: list[GroupInfo] = []
        layout_name = kv_cache_layout_name(kv_cache_config)
        group_namespace = b"UCM_GROUP_SEED"
        npu_packed = layout_name == "BLNHC" and uses_packed_hla_layout(kv_cache_config)
        if layout_name == "BLHNC" or npu_packed:
            group_namespace = (
                b"UCM_HLA_NPU_BLNHC_GROUP_V2"
                if npu_packed
                else b"UCM_HLA_BLHNC_GROUP_V2"
            )
            base_seed = request_hasher(
                (base_seed, packed_hla_store_format(kv_cache_config, npu_packed))
            )

        tp_size = getattr(
            getattr(vllm_config, "parallel_config", None),
            "tensor_parallel_size",
            1,
        )
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            block_size = block_size_from_kv_cache_spec(spec, vllm_config)
            if context is not None:
                # Under PP the config is stage 0's; the roles arrive by handshake.
                role = context.role_by_gid.get(group_id, "")
            elif is_cuda_blnhc_layout(kv_cache_config) or is_npu_layer_major_blnhc(
                kv_cache_config
            ):
                role = blnhc_group_role(group.layer_names)
            else:
                role = ""
            is_mamba_align, is_ple = group_state_flags(
                kv_cache_config, group, role=role
            )
            if is_mamba_align or is_ple:
                # Recurrent/PLE state is TP-sharded even when full-attention is
                # MLA (whose base_seed folds TP to 1), so preserve TP isolation.
                seed = request_hasher((group_namespace, base_seed, group_id, tp_size))
            else:
                seed = request_hasher((group_namespace, base_seed, group_id))
            info = GroupInfo(
                group_id=group_id,
                block_size=block_size,
                layer_names=tuple(group.layer_names),
                seed=seed,
                is_mamba_align=is_mamba_align,
                is_ple=is_ple,
                is_compressed=role == "compressed",
                is_raw_key=role == "raw_key",
                participates_in_prefix_caching=getattr(
                    group, "enable_kv_transfer", True
                )
                and participates_in_prefix_caching(spec)
                and role not in _BLNHC_UNHASHED_ROLES,
            )
            if not info.is_state_hash and info.participates_in_prefix_caching:
                info.block_hasher = request_hasher.make_request_block_hasher(
                    block_size, seed, cache_size=block_hash_cache_size
                )
            self.groups_by_id.append(info)
            if info.is_full_attention:
                self.full_attn_groups.append(info)
            elif info.is_state_hash:
                self.state_groups.append(info)
            else:
                self.non_prefix_groups.append(info)

        assert len(self.full_attn_groups) >= 1, (
            "UCMHybridLinearAttentionConnector expects at least one full-attention group in "
            "kv_cache_config.kv_cache_groups."
        )

        # Non-prefix groups (for example GLM-5.3-Flash KpoolTail) have independent
        # lifetimes and must not constrain prefix-cache resume boundaries.
        cached_groups = self.full_attn_groups + self.state_groups
        all_block_sizes = [g.block_size for g in cached_groups]
        self.lcm_block_size: int = math.lcm(*all_block_sizes)

        for g in cached_groups:
            assert self.lcm_block_size % g.block_size == 0, (
                f"group {g.group_id} block_size={g.block_size} does not "
                f"divide LCM={self.lcm_block_size}"
            )
        for sg in self.state_groups:
            assert sg.is_state_hash, (
                f"state group {sg.group_id} is not mamba-align or PLE; "
                f"UCMHybridLinearAttentionConnector only supports those "
                f"state groups."
            )

        resolved_match_unit = _resolve_hash_block_size(kv_cache_config, vllm_config)
        # hash_block_size when vLLM accepted fine-grained hits, else the
        # scheduler block size; off means no sub-block chunk boundary exists.
        engine_hit_alignment = getattr(
            kv_cache_config, "cache_hit_alignment_tokens", None
        )
        engine_partial_on = engine_hit_alignment is None or (
            resolved_match_unit is not None
            and engine_hit_alignment == resolved_match_unit
        )
        self.prefix_match_unit = resolved_match_unit or self.lcm_block_size
        self.enable_partial = bool(
            resolved_match_unit is not None
            and 0 < resolved_match_unit < self.lcm_block_size
            and engine_partial_on
            and self.state_groups
            and all(g.block_size % resolved_match_unit == 0 for g in cached_groups)
            # Under DCP the full-attention block spans bs*D tokens while the
            # state groups keep bs, so a sub-block boundary is still a valid
            # state checkpoint at the match unit.
            and (
                self.dcp_world_size > 1
                or all(g.block_size == self.lcm_block_size for g in cached_groups)
            )
            # PLE state is keyed like mamba-align; only raw_key/compressed
            # roles stay out of fine-grained hits.
            and all(g.is_mamba_align or g.is_ple for g in self.state_groups)
        )

        self.owner_stages: dict[int, list[int]] = (
            dict(context.owner_stages) if context is not None else {}
        )
        self._lookup_pool: Optional[ThreadPoolExecutor] = None
        self._owned_group_ids_by_stage: dict[int, set[int]] = {}
        self._full_attn_stages: list[int] = []
        if self.owner_stages:
            for group in cached_groups:
                if not self.owner_stages.get(group.group_id):
                    raise ValueError(
                        f"KV cache group {group.group_id} is owned by no PP stage."
                    )
            stages = sorted(
                {s for owners in self.owner_stages.values() for s in owners}
            )
            self._owned_group_ids_by_stage = {
                stage: {
                    gid for gid, owners in self.owner_stages.items() if stage in owners
                }
                for stage in stages
            }
            self._full_attn_stages = [
                stage
                for stage in stages
                if any(
                    group.group_id in self._owned_group_ids_by_stage[stage]
                    for group in self.full_attn_groups
                )
            ]
        if context is not None and context.pp_size > 1:
            self._lookup_pool = ThreadPoolExecutor(
                max_workers=context.pp_size, thread_name_prefix="ucm-hla-lookup"
            )

        logger.info(
            "KVCacheGroupManager initialized: "
            f"lcm_block_size={self.lcm_block_size}, "
            f"full_attn_groups="
            f"{[(g.group_id, g.block_size) for g in self.full_attn_groups]}, "
            f"state_groups="
            f"{[(g.group_id, g.block_size, g.is_mamba_align, g.is_ple) for g in self.state_groups]}, "
            f"non_prefix_groups="
            f"{[(g.group_id, g.block_size) for g in self.non_prefix_groups]}, "
            f"prefix_match_unit={self.prefix_match_unit}, "
            f"enable_partial_hit={self.enable_partial}"
        )

    @property
    def num_groups(self) -> int:
        return len(self.groups_by_id)

    def compute_block_hashes(
        self,
        group: GroupInfo,
        request: "Request",
        prev_block_hashes: Optional[list[bytes]] = None,
    ) -> list[bytes]:
        """Hash a request at one group's block boundaries and chain seed."""
        if not group.participates_in_prefix_caching:
            return []
        if group.is_state_hash:
            # mamba-align and PLE pad the block table with null blocks; no per-block hash.
            prev_count = len(prev_block_hashes) if prev_block_hashes else 0
            total = len(request.all_token_ids) // group.block_size
            return [b""] * max(total - prev_count, 0)

        assert group.block_hasher is not None
        if prev_block_hashes is None:
            return group.block_hasher(request)
        return group.block_hasher(request, prev_block_hashes)

    def compute_all_group_block_ids(
        self,
        request: "Request",
        prev_group_block_ids: Optional[list[list[bytes]]] = None,
    ) -> list[list[bytes]]:
        """Compute full block hashes for every group, indexed by group_id.

        With ``prev_group_block_ids``, continue each group's chain and return
        only the newly completed blocks for each group.
        """
        if prev_group_block_ids is None:
            return [self.compute_block_hashes(g, request) for g in self.groups_by_id]
        return [
            self.compute_block_hashes(g, request, prev_group_block_ids[gid])
            for gid, g in enumerate(self.groups_by_id)
        ]

    def compute_partial_tail_hashes(
        self,
        request: "Request",
        group_block_ids: list[list[bytes]],
    ) -> list[dict[int, bytes]]:
        """Precompute each FA group's original tail at prefix_match_unit granularity."""
        partial_hashes: list[dict[int, bytes]] = [{} for _ in range(self.num_groups)]
        match_unit = self.prefix_match_unit
        lookahead = self.request_hasher.num_hash_lookahead_tokens
        tail_end = (
            max(0, len(request.all_token_ids) - max(1, lookahead))
            // match_unit
            * match_unit
        )
        for group in self.full_attn_groups:
            full_hashes = group_block_ids[group.group_id]
            # The last reusable boundary can sit inside a block that already
            # has a full-block hash: locate that block and take the previous
            # full block as the parent.
            tail_start = (tail_end // group.block_size) * group.block_size
            if tail_start >= tail_end:
                continue
            parent_index = tail_start // group.block_size - 1
            parent = (
                group.seed
                if parent_index < 0
                else (
                    full_hashes[parent_index]
                    if parent_index < len(full_hashes)
                    else None
                )
            )
            if not parent:
                continue
            partial_hashes[group.group_id] = (
                self.request_hasher.compute_partial_block_hash_chain(
                    request,
                    parent,
                    block_start=tail_start,
                    end_token=tail_end,
                    match_unit=match_unit,
                )
            )
        return partial_hashes

    def primary_hash_available(
        self, seq_len: int, group_block_ids: list[list[bytes]]
    ) -> bool:
        """Whether the primary block ending at ``seq_len`` has a hash yet."""
        if seq_len <= 0 or seq_len % self.lcm_block_size != 0:
            return False
        primary = self.full_attn_groups[0]
        prefix_idx = seq_len // primary.block_size - 1
        return 0 <= prefix_idx < len(group_block_ids[primary.group_id])

    def compute_mamba_align_state_hash_at_boundary(
        self,
        group: GroupInfo,
        seq_len: int,
        group_block_ids: list[list[bytes]],
        group_partial_block_ids: list[dict[int, bytes]],
    ) -> Optional[bytes]:
        """Resolve an exact Mamba state key at either a full or prefix_match_unit boundary."""
        if seq_len % self.lcm_block_size == 0:
            return self.compute_mamba_align_state_hash(group, seq_len, group_block_ids)
        if (
            not self.enable_partial
            or seq_len <= 0
            or seq_len % self.prefix_match_unit != 0
        ):
            return None
        primary = self.full_attn_groups[0]
        prefix_hash = group_partial_block_ids[primary.group_id].get(seq_len)
        if not prefix_hash:
            return None
        return self.request_hasher(
            (group.seed, b"UCM_MAMBA_ALIGN_STATE", seq_len, prefix_hash)
        )

    def compute_mamba_align_state_hash(
        self,
        group: GroupInfo,
        seq_len: int,
        group_block_ids: list[list[bytes]],
    ) -> Optional[bytes]:
        """Derive the mamba-align state hash at ``seq_len`` from the prefix hash."""
        if seq_len <= 0 or seq_len % self.lcm_block_size != 0:
            return None
        primary = self.full_attn_groups[0]
        prefix_idx = seq_len // primary.block_size - 1
        primary_ids = group_block_ids[primary.group_id]
        if prefix_idx < 0 or prefix_idx >= len(primary_ids):
            # The block ending at seq_len needs lookahead tokens this request
            # does not have, so it has no reproducible key. Skip by design.
            return None
        prefix_hash = primary_ids[prefix_idx]
        if not prefix_hash:
            return None
        return self.request_hasher(
            (group.seed, b"UCM_MAMBA_ALIGN_STATE", seq_len, prefix_hash)
        )

    def lookup_full_attention_group(
        self,
        num_computed_tokens: int,
        group_block_ids: list[list[bytes]],
        lookup_on_prefix: Callable[[list[bytes]], int],
        owned_group_ids: Optional[set[int]] = None,
    ) -> Optional[int]:
        """Return the external full-attention hit cap aligned to the LCM.

        ``None`` means this caller owns no full-attention group and therefore
        places no constraint on the global hit window.
        """
        assert len(group_block_ids) == self.num_groups, (
            f"group_block_ids length {len(group_block_ids)} does not match "
            f"num_groups {self.num_groups}"
        )
        assert num_computed_tokens % self.lcm_block_size == 0, (
            f"num_computed_tokens={num_computed_tokens} is not aligned to "
            f"lcm_block_size={self.lcm_block_size}"
        )

        candidates: list[int] = []
        for fa in self.full_attn_groups:
            if owned_group_ids is not None and fa.group_id not in owned_group_ids:
                continue
            fa_block_ids = group_block_ids[fa.group_id]
            fa_hbm_blocks = num_computed_tokens // fa.block_size
            fa_external = fa_block_ids[fa_hbm_blocks:]
            if not fa_external:
                candidates.append(0)
                continue
            try:
                fa_hit_blocks = lookup_on_prefix(fa_external) + 1
            except Exception as e:
                logger.error(
                    f"full-attn group {fa.group_id} lookup error. "
                    f"{type(e).__name__}: {e}"
                )
                _record_counter("connector_lookup_errors_total")
                candidates.append(0)
                continue
            candidates.append(max(fa_hit_blocks, 0) * fa.block_size)

        if not candidates:
            return None
        return (min(candidates) // self.lcm_block_size) * self.lcm_block_size

    def lookup_external_hit_tokens(
        self,
        num_computed_tokens: int,
        group_block_ids: list[list[bytes]],
        lookup_on_prefix: Callable[[list[bytes]], int],
        lookup_all: Callable[[list[bytes]], list[bool]],
    ) -> tuple[int, int, list[bytes], int]:
        """Two-stage HLA lookup using precomputed per-group hashes.

        Stage 1 finds the full-attention prefix cap. Stage 2 walks candidate
        LCM boundaries from right to left and accepts only a position where
        every mamba/PLE state group exists. Returns (external_hit_tokens,
        external_hit_lcm_blocks, mamba_prefetch_hashes for GC heat update,
        fa_cap_tokens).

        fa_cap_tokens is stage 1's cap alone, LCM-aligned. It is returned
        even when stage 2 finds no state, so a partial-hit caller can probe
        the tail from it; such a hit still needs the FA tail key and the
        state at that tail boundary.
        """
        assert len(group_block_ids) == self.num_groups, (
            f"group_block_ids length {len(group_block_ids)} does not match "
            f"num_groups {self.num_groups}"
        )
        assert num_computed_tokens % self.lcm_block_size == 0, (
            f"num_computed_tokens={num_computed_tokens} is not aligned to "
            f"lcm_block_size={self.lcm_block_size}"
        )

        fa_cap_tokens = self.lookup_full_attention_group(
            num_computed_tokens,
            group_block_ids,
            lookup_on_prefix,
        )
        assert fa_cap_tokens is not None
        if fa_cap_tokens <= 0:
            return 0, 0, [], 0

        total_hit_tokens = num_computed_tokens + fa_cap_tokens
        if not self.state_groups:
            return (
                fa_cap_tokens,
                fa_cap_tokens // self.lcm_block_size,
                [],
                fa_cap_tokens,
            )

        best_pos: Optional[int] = None
        for pos in range(
            total_hit_tokens,
            num_computed_tokens,
            -self.lcm_block_size,
        ):
            state_hashes: list[bytes] = []
            for group in self.state_groups:
                state_hash = self.compute_mamba_align_state_hash(
                    group, pos, group_block_ids
                )
                if state_hash is not None:
                    state_hashes.append(state_hash)
            if len(state_hashes) != len(self.state_groups):
                continue
            try:
                if all(lookup_all(state_hashes)):
                    best_pos = pos
                    break
            except Exception as e:
                logger.error(
                    f"mamba-align state lookup error at position {pos}. "
                    f"{type(e).__name__}: {e}"
                )
                _record_counter("connector_lookup_errors_total")
                return 0, 0, [], 0

        if best_pos is None:
            return 0, 0, [], fa_cap_tokens
        external_hit_tokens = best_pos - num_computed_tokens

        # Collect mamba state hashes for GC heat update.
        mamba_prefetch_hashes: list[bytes] = []
        for pos in range(
            self.lcm_block_size,
            best_pos + self.lcm_block_size,
            self.lcm_block_size,
        ):
            for sg in self.state_groups:
                state_hash = self.compute_mamba_align_state_hash(
                    sg, pos, group_block_ids
                )
                if state_hash is not None:
                    mamba_prefetch_hashes.append(state_hash)

        return (
            external_hit_tokens,
            external_hit_tokens // self.lcm_block_size,
            mamba_prefetch_hashes,
            fa_cap_tokens,
        )

    def lookup_external_hit_tokens_pp(
        self,
        num_computed_tokens: int,
        group_block_ids: list[list[bytes]],
        stage_ids: Callable[[int, list[bytes]], list[bytes]],
        lookup_on_prefix: Callable[[list[bytes]], int],
        lookup_all: Callable[[list[bytes]], list[bool]],
    ) -> tuple[int, int, list[bytes], int]:
        """Find a full-attention and state checkpoint shared by every PP stage.

        Each owning stage answers for its own re-keyed blocks: ``stage_ids``
        maps context ids to the given stage's tp0 keys, so the lookup
        callbacks only ever see ids already in one stage's namespace.

        Returns the same four values as ``lookup_external_hit_tokens``;
        fa_cap_tokens is the smallest full-attention cap across the stages.
        """
        assert len(group_block_ids) == self.num_groups, (
            f"group_block_ids length {len(group_block_ids)} does not match "
            f"num_groups {self.num_groups}"
        )
        assert num_computed_tokens % self.lcm_block_size == 0, (
            f"num_computed_tokens={num_computed_tokens} is not aligned to "
            f"lcm_block_size={self.lcm_block_size}"
        )

        def stage_prefix(stage: int) -> Callable[[list[bytes]], int]:
            def prefix(block_ids: list[bytes]) -> int:
                return lookup_on_prefix(stage_ids(stage, block_ids))

            return prefix

        assert self._lookup_pool is not None
        futures = [
            self._lookup_pool.submit(
                self.lookup_full_attention_group,
                num_computed_tokens,
                group_block_ids,
                stage_prefix(stage),
                self._owned_group_ids_by_stage[stage],
            )
            for stage in self._full_attn_stages
        ]
        caps = [future.result() for future in futures]
        caps = [cap for cap in caps if cap is not None]
        if not caps:
            return 0, 0, [], 0
        fa_cap = min(caps)
        if fa_cap <= 0:
            return 0, 0, [], 0

        best_pos: Optional[int] = None
        for pos in range(
            num_computed_tokens + fa_cap,
            num_computed_tokens,
            -self.lcm_block_size,
        ):
            state_hashes: list[bytes] = []
            expected = 0
            for group in self.state_groups:
                owners = self.owner_stages[group.group_id]
                expected += len(owners)
                state_hash = self.compute_mamba_align_state_hash(
                    group, pos, group_block_ids
                )
                if state_hash is None:
                    continue
                for stage in owners:
                    state_hashes.append(stage_ids(stage, [state_hash])[0])
            if len(state_hashes) != expected:
                continue
            try:
                if all(lookup_all(state_hashes)):
                    best_pos = pos
                    break
            except Exception as e:
                logger.error(
                    f"PP state lookup error at position {pos}. {type(e).__name__}: {e}"
                )
                _record_counter("connector_lookup_errors_total")
                return 0, 0, [], 0
        if best_pos is None:
            return 0, 0, [], fa_cap

        external_hit_tokens = best_pos - num_computed_tokens
        prefetch_hashes: list[bytes] = []
        for pos in range(
            self.lcm_block_size,
            best_pos + self.lcm_block_size,
            self.lcm_block_size,
        ):
            for group in self.state_groups:
                state_hash = self.compute_mamba_align_state_hash(
                    group, pos, group_block_ids
                )
                if state_hash is not None:
                    prefetch_hashes.append(state_hash)
        return (
            external_hit_tokens,
            external_hit_tokens // self.lcm_block_size,
            prefetch_hashes,
            fa_cap,
        )

    def lookup_external_partial_hit(
        self,
        request: "Request",
        num_computed_tokens: int,
        base_external_tokens: int,
        group_block_ids: list[list[bytes]],
        lookup_all: Callable[[list[bytes]], list[bool]],
        *,
        recompute_tokens: int,
        stage_ids: Optional[Callable[[int, list[bytes]], list[bytes]]] = None,
    ) -> tuple[int, dict[int, bytes], list[bytes]]:
        """Rebuild the block after the full hit, then probe it right to left."""
        base_hit = num_computed_tokens + base_external_tokens
        match_unit = self.prefix_match_unit
        lookahead = self.request_hasher.num_hash_lookahead_tokens
        latest = min(
            max(0, request.num_tokens - max(recompute_tokens, lookahead))
            // match_unit
            * match_unit,
            base_hit + self.lcm_block_size - match_unit,
        )
        if latest <= base_hit:
            return base_external_tokens, {}, []

        target_partial_hashes: dict[int, dict[int, bytes]] = {}
        for group in self.full_attn_groups:
            parent_index = base_hit // group.block_size - 1
            full_hashes = group_block_ids[group.group_id]
            parent = (
                group.seed
                if parent_index < 0
                else (
                    full_hashes[parent_index]
                    if parent_index < len(full_hashes)
                    else None
                )
            )
            if parent:
                target_partial_hashes[group.group_id] = (
                    self.request_hasher.compute_partial_block_hash_chain(
                        request,
                        parent,
                        block_start=base_hit,
                        end_token=latest,
                        match_unit=match_unit,
                    )
                )

        primary = self.full_attn_groups[0]
        query_partial_hashes = [{} for _ in range(self.num_groups)]
        query_partial_hashes[primary.group_id] = target_partial_hashes.get(
            primary.group_id, {}
        )
        cached_groups = self.full_attn_groups + self.state_groups

        for boundary in range(latest, base_hit, -match_unit):
            selected: dict[int, bytes] = {}
            keys_to_lookup: list[bytes] = []
            for group in cached_groups:
                if group.is_full_attention:
                    key = target_partial_hashes.get(group.group_id, {}).get(boundary)
                else:
                    key = self.compute_mamba_align_state_hash_at_boundary(
                        group,
                        boundary,
                        group_block_ids,
                        query_partial_hashes,
                    )
                if not key:
                    break
                selected[group.group_id] = key
                owners = self.owner_stages.get(group.group_id) or [0]
                for stage in owners:
                    keys = [key] if stage_ids is None else stage_ids(stage, [key])
                    keys_to_lookup.extend(keys)

            if len(selected) != len(cached_groups):
                continue
            try:
                hits = lookup_all(keys_to_lookup)
            except Exception as e:
                logger.error(
                    f"partial-tail joint lookup error at position {boundary}. "
                    f"{type(e).__name__}: {e}"
                )
                _record_counter("connector_lookup_errors_total")
                continue
            if not all(hits):
                continue
            state_keys = [selected[group.group_id] for group in self.state_groups]
            return boundary - num_computed_tokens, selected, state_keys

        return base_external_tokens, {}, []

    def shutdown(self) -> None:
        pool = self._lookup_pool
        self._lookup_pool = None
        if pool is not None:
            pool.shutdown(wait=False)


class HybridLinearAttentionLayout(KVCacheLayout):
    """Per-layer physical layout for hybrid full/linear-attention models.

    Derived purely from ``KVCacheConfig`` descriptors and the live
    ``kv_caches`` tensors. Store columns: one per page type — ``[P]`` for
    group-packed descriptors, ``[main_page, small_page]`` for GLM's
    per-slot descriptors.
    """

    def __init__(
        self,
        kvcaches,
        ucm_config: dict,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(kvcaches, ucm_config, vllm_config, kv_cache_config)

    def _build_layout(self, kvcaches) -> None:
        if uses_packed_hla_layout(self.kv_cache_config):
            self._build_packed_block_first_layout(kvcaches)
            return
        if is_cuda_blnhc_layout(self.kv_cache_config):
            self._build_cuda_blnhc_layout(kvcaches)
            return
        if is_npu_layer_major_blnhc(self.kv_cache_config):
            self._build_npu_flash_next_layout(kvcaches)
            return
        specs = layer_name_to_kv_cache_spec(self.kv_cache_config)
        self._map_layers_to_slots()
        self._build_layer_anchors(kvcaches, specs)
        self._finalize_layer_arrays()

    def _tensor_block0(self, tensor: torch.Tensor, offset: int) -> int:
        """Block start. Storage-base views still need the descriptor offset."""
        ptr = int(tensor.data_ptr())
        storage_ptr = int(tensor.untyped_storage().data_ptr())
        if ptr == storage_ptr:
            return ptr + int(offset)
        return ptr

    def _iter_kv_tensors(self, kv_layer: Any) -> Iterator[torch.Tensor]:
        """Yield live tensors, expanding tuples or lists and skipping empty ones."""
        if isinstance(kv_layer, torch.Tensor):
            if kv_layer.numel() > 0:
                yield kv_layer
            return
        if isinstance(kv_layer, (tuple, list)):
            for item in kv_layer:
                yield from self._iter_kv_tensors(item)

    def _descriptor_block0(self, names: list[str], offset: int, kvcaches) -> int:
        origins: list[int] = []
        for name in names:
            kv_layer = kvcaches.get(name)
            if kv_layer is None:
                continue
            for tensor in self._iter_kv_tensors(kv_layer):
                origins.append(self._tensor_block0(tensor, offset))
        if not origins:
            raise ValueError(
                "BLNHC KV tensor has no live layer view: "
                f"layers={_short_list(names)}"
            )
        return min(origins)

    def _build_packed_block_first_layout(self, kvcaches) -> None:
        """Build direct-transfer columns from each group's packed page ranges."""
        if self.use_layerwise or self.num_blocks <= 0:
            raise ValueError(
                "Packed block-first layout requires a nonempty direct HLA cache."
            )

        cache_config = self.kv_cache_config
        self.layer_name_to_group = {
            name: gid
            for gid, group in enumerate(cache_config.kv_cache_groups)
            if getattr(group, "enable_kv_transfer", True)
            and participates_in_prefix_caching(group.kv_cache_spec)
            for name in group.layer_names
        }
        specs = layer_name_to_kv_cache_spec(cache_config)
        buffers: dict[int, int] = {}
        ranges: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        allocation_strides: dict[int, int] = {}
        strides: list[int] = []
        self.page_types = []
        self.pair_bases = {}
        self.group_owns_type = {}
        self.group_pairs = defaultdict(set)
        self.direct_group_bytes = defaultdict(int)
        self.layer_anchors = {}
        self.layer_name_to_slot = {}
        self.layer_column_bytes = {}

        for raw, names, gid, aliased in _packed_descriptor_ranges(
            cache_config,
            self.layer_name_to_group,
            current_platform.device_type == "npu",
        ):
            page = int(raw.layer_stride)
            if aliased:
                (spec,) = specs[names[0]]
                page = spec.page_size_bytes
            stride = int(raw.block_stride)
            offset = int(raw.offset)
            copy_size = page * len(names)
            end = offset + copy_size
            span = (self.num_blocks - 1) * stride + end
            if page <= 0 or offset < 0 or end > stride or span > raw.size:
                raise ValueError(
                    "Packed KV descriptor exceeds its block or allocation."
                )

            storage_base = None
            for index, name in enumerate(names):
                if name in self.layer_anchors or len(specs[name]) != 1:
                    raise ValueError(f"Ambiguous packed KV cache layer: {name}.")
                if specs[name][0].page_size_bytes != page:
                    raise ValueError(f"Packed KV layer page size mismatch: {name}.")
                tensors = list(self._iter_kv_tensors(kvcaches.get(name)))
                if not tensors:
                    raise ValueError(f"Packed KV layer has no live tensor: {name}.")
                storage = tensors[0].untyped_storage()
                base = storage.data_ptr()
                if storage_base is None:
                    storage_base = base
                ptrs = [tensor.data_ptr() for tensor in tensors]
                if aliased:
                    # Ascend may align the slot inside the underlying storage.
                    # Use its live address for registration and overlap checks.
                    offset = min(ptrs) - base
                    end = offset + copy_size
                    span = (self.num_blocks - 1) * stride + end
                layer_start = base + offset + index * page
                if (
                    base != storage_base
                    or offset < 0
                    or storage.nbytes() < span
                    or min(ptrs) != layer_start
                    or max(ptrs) >= layer_start + page
                    or any(t.untyped_storage().data_ptr() != base for t in tensors)
                ):
                    raise ValueError(
                        f"Packed KV tensor disagrees with its descriptor: {name}."
                    )
                self.layer_anchors[name] = [
                    KVCacheSegment(
                        ptr=layer_start,
                        copy_size=page,
                        block_stride=stride,
                        buffer_size=(self.num_blocks - 1) * stride + page,
                    )
                ]
                self.layer_name_to_slot[name] = 0
                self.layer_column_bytes[name] = page

            assert storage_base is not None
            if allocation_strides.setdefault(storage_base, stride) != stride:
                raise ValueError(
                    "Inconsistent packed KV strides in a shared allocation."
                )
            storage_ranges = ranges[gid, storage_base]
            if any(
                offset < old_end and old_start < end
                for old_start, old_end in storage_ranges
            ):
                raise ValueError("Overlapping packed KV ranges within a cache group.")
            storage_ranges.append((offset, end))
            buffers[storage_base] = max(buffers.get(storage_base, 0), span)
            column = len(self.page_types)
            self.page_types.append(copy_size)
            strides.append(stride)
            self.pair_bases[column, 0] = storage_base + offset
            self.group_owns_type[gid, column] = True
            self.group_pairs[gid].add(0)
            self.direct_group_bytes[gid] += copy_size

        missing = self.layer_name_to_group.keys() - self.layer_anchors.keys()
        if missing or not self.page_types:
            raise ValueError(
                f"Packed KV layout is missing cacheable layer ranges: {sorted(missing)}."
            )
        self.num_slots = 1
        self.width = len(self.page_types)
        self.slot_shard_size = sum(self.page_types)
        self.tensor_size_lists = np.asarray([self.page_types], dtype=np.uint64)
        # Store columns hold packed copy lengths. Physical blocks advance by
        # the descriptor stride, which can be larger than the copy length.
        self.direct_column_strides = tuple(strides)
        self.block_stride_lists = np.asarray(strides, dtype=np.uint64)
        self.base_ptrs = np.asarray(list(buffers), dtype=np.uint64)
        self.buffer_sizes = np.asarray(list(buffers.values()), dtype=np.uint64)

    def _build_cuda_blnhc_layout(self, kvcaches) -> None:
        """One column per physical block_stride segment on CUDA BLNHC.

        Linear tensors each own a column. full and compressed share a column
        when their block starts fall inside one block_stride; the full-attn
        group owns that column. PLE owns its own column. raw_key is omitted.
        """
        self.layer_name_to_slot = {}
        self.layer_name_to_group = {}
        self.layer_anchors = {}
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                self.layer_name_to_group[name] = gid

        records = []
        for raw in self.kv_cache_config.kv_cache_tensors:
            names = _kv_cache_tensor_layers(raw)
            if not names:
                continue
            role = blnhc_group_role(names)
            # raw_key is recomputed on resume. It has no store column and no hash.
            if role == "raw_key":
                continue
            block_stride = int(getattr(raw, "block_stride", 0) or 0)
            if block_stride <= 0:
                raise ValueError(
                    "BLNHC KV tensor is missing block_stride: "
                    f"layers={_short_list(names)}"
                )
            offset = int(getattr(raw, "offset", 0) or 0)
            gid = self.layer_name_to_group.get(names[0])
            if gid is None:
                raise ValueError(
                    "BLNHC KV tensor layers are not in a cache group: "
                    f"layers={_short_list(names)}"
                )
            if any(self.layer_name_to_group.get(name) != gid for name in names):
                raise ValueError(
                    "BLNHC KV tensor spans multiple cache groups: "
                    f"layers={_short_list(names)}"
                )
            records.append(
                {
                    "names": names,
                    "role": role,
                    "gid": gid,
                    "block_stride": block_stride,
                    "block0": self._descriptor_block0(names, offset, kvcaches),
                }
            )
        if not records:
            raise ValueError("CUDA BLNHC layout found no copyable KV tensors.")

        # Plain-role rows whose owning group is full attention:
        # not mamba-align and not PLE.
        full_rows = [row for row in records if row["role"] == ""]
        full_rows = [
            row
            for row in full_rows
            if not is_mamba_align_kv_cache_spec(
                self.kv_cache_config.kv_cache_groups[row["gid"]].kv_cache_spec
            )
            and blnhc_group_role(
                self.kv_cache_config.kv_cache_groups[row["gid"]].layer_names
            )
            != "ple"
        ]
        compressed_rows = [row for row in records if row["role"] == "compressed"]
        owned_rows = [row for row in records if row["role"] != "compressed"]

        columns: list[dict] = []
        for row in owned_rows:
            columns.append(
                {
                    "block0": row["block0"],
                    "block_stride": row["block_stride"],
                    "gid": row["gid"],
                    "names": list(row["names"]),
                }
            )
        for row in compressed_rows:
            match = None
            for column in columns:
                if column["gid"] not in {item["gid"] for item in full_rows}:
                    continue
                if abs(column["block0"] - row["block0"]) < row["block_stride"]:
                    match = column
                    break
            if match is None:
                raise ValueError(
                    "BLNHC compressed KV is not inside a full-attention "
                    "block_stride: "
                    f"compressed_block0={row['block0']}, "
                    f"compressed_block_stride={row['block_stride']}, "
                    f"layers={_short_list(row['names'])}"
                )
            match["block0"] = min(match["block0"], row["block0"])
            match["names"].extend(row["names"])

        self.page_types = [int(column["block_stride"]) for column in columns]
        self.num_slots = 1
        self.width = len(self.page_types)
        self.pair_bases = {
            (type_id, 0): int(column["block0"])
            for type_id, column in enumerate(columns)
        }
        self.group_owns_type = {
            (int(column["gid"]), type_id): True
            for type_id, column in enumerate(columns)
        }
        self.group_pairs = defaultdict(set)
        for gid, _type_id in self.group_owns_type:
            self.group_pairs[gid].add(0)
        self.direct_group_bytes = {
            gid: sum(
                self.page_types[type_id]
                for pair in pairs
                for type_id in range(len(self.page_types))
                if self.group_owns_type.get((gid, type_id))
                and (type_id, pair) in self.pair_bases
            )
            for gid, pairs in self.group_pairs.items()
        }
        tensor_size_list = list(self.page_types)
        self.tensor_size_lists = np.asarray([tensor_size_list], dtype=np.uint64)
        self.slot_shard_size = int(sum(tensor_size_list))
        pairs = sorted(self.pair_bases)
        self.base_ptrs = np.asarray(
            [self.pair_bases[key] for key in pairs], dtype=np.uint64
        )
        self.buffer_sizes = np.asarray(
            [self.page_types[key[0]] * self.num_blocks for key in pairs],
            dtype=np.uint64,
        )
        self.block_stride_lists = np.asarray(
            [self.page_types[key[0]] for key in pairs], dtype=np.uint64
        )
        self.layer_column_bytes = {}
        for column in columns:
            segment = KVCacheSegment(
                ptr=int(column["block0"]),
                copy_size=int(column["block_stride"]),
                block_stride=int(column["block_stride"]),
                buffer_size=self.num_blocks * int(column["block_stride"]),
            )
            for name in column["names"]:
                if name not in self.layer_name_to_id:
                    continue
                self.layer_anchors[name] = [segment]
                self.layer_name_to_slot[name] = 0
                self.layer_column_bytes[name] = int(column["block_stride"])
        if not self.layer_anchors:
            raise ValueError("CUDA BLNHC layout found no cacheable layers.")
        self.group_pair_bases = None
        logger.info(
            "CUDA BLNHC block-first layout: columns=%s",
            [
                {
                    "group": column["gid"],
                    "block0": column["block0"],
                    "block_stride": column["block_stride"],
                    "layers": _short_list(column["names"]),
                }
                for column in columns
            ],
        )

    def _npu_layer_block0(
        self,
        name: str,
        offset: int,
        layer_index: int,
        layer_stride: int,
        kvcaches,
    ) -> int:
        """Block 0 of one layer.

        A sliced view already points at that layer. A storage-base view
        still needs the layer offset.
        """
        kv_layer = kvcaches.get(name)
        if kv_layer is None:
            raise ValueError(f"NPU flash-next layer has no KV cache: {name}")
        tensors = list(self._iter_kv_tensors(kv_layer))
        if not tensors:
            raise ValueError(f"NPU flash-next layer has no live tensor: {name}")
        origins: list[int] = []
        for tensor in tensors:
            ptr = int(tensor.data_ptr())
            storage_ptr = int(tensor.untyped_storage().data_ptr())
            if ptr != storage_ptr:
                origins.append(ptr)
            else:
                origins.append(ptr + int(offset) + int(layer_index) * int(layer_stride))
        return min(origins)

    def _build_npu_flash_next_layout(self, kvcaches) -> None:
        """Layer-major flash-next columns. One UCM block size for every group.

        Whole-store columns are 12 full pages, 12 compressed pages, and one
        PLE page. Layerwise keeps the same 12 slots, but each slot is one
        shard of ``[full_page, compressed_page]``. PLE is its own block: only
        slot 0 is filled. The store still copies a full page, so each dump or
        load packs the blocks it touches into a stage of one row per block.
        """
        self.layer_name_to_slot = {}
        self.layer_name_to_group = {}
        self.layer_anchors = {}
        self.layer_column_bytes = {}
        self.group_pair_bases = {}
        self.ple_layer_name = None
        self.ple_group_id = None
        self._ple_stage = None
        self._ple_stage_reusable = True
        self._ple_rows: dict[int, int] = {}
        self._ple_tensor = None
        self._ple_block0 = 0
        self._ple_block_stride = 0

        groups = self.kv_cache_config.kv_cache_groups
        for gid, group in enumerate(groups):
            for name in group.layer_names:
                self.layer_name_to_group[name] = gid

        records = []
        for raw in self.kv_cache_config.kv_cache_tensors:
            names = _kv_cache_tensor_layers(raw)
            if not names or blnhc_group_role(names) == "raw_key":
                continue
            block_stride = int(getattr(raw, "block_stride", 0) or 0)
            layer_stride = int(getattr(raw, "layer_stride", 0) or 0)
            offset = int(getattr(raw, "offset", 0) or 0)
            if block_stride <= 0:
                raise ValueError(
                    "NPU flash-next KV tensor is missing block_stride: "
                    f"layers={_short_list(names)}"
                )
            for index, name in enumerate(names):
                gid = self.layer_name_to_group.get(name)
                if gid is None:
                    raise ValueError(
                        "NPU flash-next layer is not in a cache group: " f"{name}"
                    )
                records.append(
                    {
                        "name": name,
                        "role": blnhc_layer_role(name),
                        "gid": gid,
                        "block_stride": block_stride,
                        "block0": self._npu_layer_block0(
                            name, offset, index, layer_stride, kvcaches
                        ),
                        "tensor": next(self._iter_kv_tensors(kvcaches[name]), None),
                    }
                )

        def ordered(gid: int, role: str) -> list[dict]:
            positions = {
                name: index for index, name in enumerate(groups[gid].layer_names)
            }
            rows = [row for row in records if row["gid"] == gid and row["role"] == role]
            return sorted(rows, key=lambda row: positions[row["name"]])

        full_gids = []
        linear_gids = []
        ple_gids = []
        for gid, group in enumerate(groups):
            if not group.layer_names:
                # Under pipeline parallelism the group's layers sit on
                # another stage; an empty group has no role on this one.
                continue
            role = blnhc_group_role(group.layer_names)
            if role == "raw_key":
                continue
            if role == "ple":
                ple_gids.append(gid)
            elif role == "compressed":
                continue
            elif is_mamba_align_kv_cache_spec(group.kv_cache_spec):
                linear_gids.append(gid)
            elif role == "" and participates_in_prefix_caching(group.kv_cache_spec):
                full_gids.append(gid)
        if len(full_gids) != 1:
            raise ValueError(
                "NPU flash-next expects one full-attention group, "
                f"found {len(full_gids)}."
            )
        full_gid = full_gids[0]
        full_rows = ordered(full_gid, "")
        compressed_rows = [row for row in records if row["role"] == "compressed"]
        compressed_rows.sort(key=lambda row: _layer_ordinal(row["name"]) or 0)
        if not full_rows or len(compressed_rows) != len(full_rows):
            raise ValueError(
                "NPU flash-next full and compressed layer counts differ: "
                f"full={len(full_rows)}, compressed={len(compressed_rows)}."
            )
        for full_row, compressed_row in zip(full_rows, compressed_rows):
            full_ordinal = _layer_ordinal(full_row["name"])
            compressed_ordinal = _layer_ordinal(compressed_row["name"])
            if full_ordinal is None or full_ordinal != compressed_ordinal:
                raise ValueError(
                    "NPU flash-next full and compressed layers are not paired: "
                    f"{full_row['name']} vs {compressed_row['name']}."
                )
        # MTP draft layers are full-attention layers without a linear
        # counterpart, so they add slots beyond the layer pattern.
        specs_by_name = layer_name_to_kv_cache_spec(self.kv_cache_config)

        def is_draft_layer(name: str) -> bool:
            return any(
                getattr(spec, "is_draft", False) for spec in specs_by_name.get(name, [])
            )

        pattern_full: list[dict] = []
        pattern_compressed: list[dict] = []
        extra_full: list[dict] = []
        extra_compressed: list[dict] = []
        for full_row, compressed_row in zip(full_rows, compressed_rows):
            if is_draft_layer(full_row["name"]):
                extra_full.append(full_row)
                extra_compressed.append(compressed_row)
            else:
                pattern_full.append(full_row)
                pattern_compressed.append(compressed_row)
        ordered_full = pattern_full + extra_full
        ordered_compressed = pattern_compressed + extra_compressed
        n_slots = len(pattern_full)
        total_slots = len(ordered_full)
        linear_rows: dict[int, list[dict]] = {}
        for gid in linear_gids:
            rows = ordered(gid, "")
            if len(rows) != n_slots:
                raise ValueError(
                    "NPU flash-next linear group does not have "
                    f"{n_slots} layers: group={gid}, layers={len(rows)}. "
                    "A stage must hold whole repeats of the layer pattern; "
                    "under pipeline parallelism choose a pp_size that keeps "
                    "num_hidden_layers / pp_size a multiple of the pattern "
                    "length."
                )
            linear_rows[gid] = rows
        # A single PLE layer lives on one stage under PP.
        if len(ple_gids) > 1:
            raise ValueError(
                f"NPU flash-next expects at most one PLE group, found {len(ple_gids)}."
            )
        ple_gid = ple_gids[0] if ple_gids else None
        ple_rows = ordered(ple_gid, "ple") if ple_gid is not None else []
        if len(ple_rows) > 1:
            raise ValueError(
                f"NPU flash-next expects one PLE layer, found {len(ple_rows)}."
            )
        ple_row = ple_rows[0] if ple_rows else None
        full_page = self._uniform_page(ordered_full, "full attention")
        compressed_page = self._uniform_page(ordered_compressed, "compressed")
        ple_page = int(ple_row["block_stride"]) if ple_row else None
        for gid, rows in linear_rows.items():
            self._uniform_page(rows, f"linear group {gid}")
            if rows[0]["block_stride"] != full_page:
                raise ValueError(
                    "NPU flash-next linear page differs from full attention: "
                    f"group={gid}, page={rows[0]['block_stride']}, full={full_page}."
                )

        columns, shard_size, block_size = npu_flash_next_store_columns(
            total_slots, full_page, compressed_page, ple_page, self.use_layerwise
        )
        owners = npu_flash_next_column_owners(
            total_slots,
            full_gid,
            linear_gids,
            ple_gid,
            self.use_layerwise,
            n_linear_slots=n_slots,
        )
        self.page_types = list(columns)
        self.width = len(columns)
        self.num_slots = total_slots if self.use_layerwise else 1
        self.slot_shard_size = shard_size if self.use_layerwise else block_size
        self.tensor_size_lists = np.asarray([columns], dtype=np.uint64)
        self.ple_layer_name = ple_row["name"] if ple_row else None
        self.ple_group_id = ple_gid
        self._ple_block0 = int(ple_row["block0"]) if ple_row else 0
        self._ple_block_stride = int(ple_page) if ple_row else 0
        self._ple_tensor = ple_row["tensor"] if ple_row else None
        if ple_row is not None and self.use_layerwise and self._ple_tensor is None:
            raise ValueError("NPU flash-next PLE layer has no live tensor.")

        bases: dict[tuple[int, int, int], int] = {}
        for slot, row in enumerate(ordered_full):
            self._npu_anchor(row["name"], row["gid"], slot, row["block0"], full_page)
            if self.use_layerwise:
                bases[(full_gid, 0, slot)] = int(row["block0"])
                bases[(full_gid, 1, slot)] = int(ordered_compressed[slot]["block0"])
            else:
                bases[(full_gid, slot, 0)] = int(row["block0"])
                bases[(full_gid, total_slots + slot, 0)] = int(
                    ordered_compressed[slot]["block0"]
                )
            self.layer_column_bytes[row["name"]] = (
                full_page + compressed_page if self.use_layerwise else full_page
            )
        for gid, rows in linear_rows.items():
            for slot, row in enumerate(rows):
                self._npu_anchor(row["name"], gid, slot, row["block0"], full_page)
                if self.use_layerwise:
                    bases[(gid, 0, slot)] = int(row["block0"])
                else:
                    bases[(gid, slot, 0)] = int(row["block0"])
                self.layer_column_bytes[row["name"]] = full_page
        if ple_row is not None:
            ple_base = int(ple_row["block0"])
            self._npu_anchor(
                ple_row["name"],
                ple_gid,
                0,
                ple_base,
                full_page if self.use_layerwise else ple_page,
            )
            if self.use_layerwise:
                # The base is published when the dump/load blocks are known.
                self.layer_column_bytes[ple_row["name"]] = full_page
            else:
                bases[(ple_gid, total_slots * 2, 0)] = ple_base
                self.layer_column_bytes[ple_row["name"]] = ple_page
        self.group_pair_bases = bases
        self.group_owns_type = {
            (gid, type_id): True
            for gid, cells in owners.items()
            for type_id, _slot in cells
        }
        self.group_pairs = defaultdict(set)
        for gid, cells in owners.items():
            for _type_id, slot in cells:
                self.group_pairs[gid].add(slot if self.use_layerwise else 0)
        self.direct_group_bytes = {}
        for gid, cells in owners.items():
            self.direct_group_bytes[gid] = sum(
                self.page_types[type_id] for type_id, _slot in cells
            )
        self.pair_bases = {}
        buffers: dict[int, int] = {}
        for (gid, type_id, _slot), base in bases.items():
            page = self.page_types[type_id]
            buffers[base] = max(buffers.get(base, 0), self.num_blocks * page)
        self.base_ptrs = np.asarray(list(buffers), dtype=np.uint64)
        self.buffer_sizes = np.asarray(
            [buffers[base] for base in buffers], dtype=np.uint64
        )
        self.block_stride_lists = np.asarray(self.page_types, dtype=np.uint64)
        logger.info(
            "NPU flash-next %s layout: slots=%s draft_slots=%s block_size=%s",
            "layerwise" if self.use_layerwise else "whole-store",
            n_slots,
            total_slots - n_slots,
            block_size,
        )

    @staticmethod
    def _uniform_page(rows: list[dict], label: str) -> int:
        pages = {int(row["block_stride"]) for row in rows}
        if len(pages) != 1:
            raise ValueError(f"NPU flash-next {label} pages differ: {sorted(pages)}.")
        return pages.pop()

    def _npu_anchor(
        self, name: str, gid: int, slot: int, block0: int, page: int
    ) -> None:
        self.layer_name_to_group[name] = gid
        self.layer_name_to_slot[name] = slot
        self.layer_anchors[name] = [
            KVCacheSegment(
                ptr=int(block0),
                copy_size=int(page),
                block_stride=int(page),
                buffer_size=self.num_blocks * int(page),
            )
        ]

    def _bind_ple_stage(self, block_ids: list[int], *, fresh: bool = False) -> None:
        """Allocate one full-page row per live block in this dump or load.

        Dumps pass ``fresh=True`` so an async D2H reads a dedicated staging
        tensor instead of sharing memory with the next step's load or dump.
        """
        if not self.use_layerwise:
            return
        rows = ple_stage_row_map(block_ids)
        stage = getattr(self, "_ple_stage", None)
        if (
            not fresh
            and getattr(self, "_ple_stage_reusable", True)
            and rows == getattr(self, "_ple_rows", None)
            and (stage is not None or not rows)
        ):
            return
        self._ple_rows = rows
        if not rows:
            self._ple_stage = None
            self._ple_stage_reusable = True
            return
        if self._ple_tensor is None:
            raise ValueError("NPU flash-next PLE layer has no live tensor.")
        page = int(self.page_types[0])
        stage_bytes = len(rows) * page
        self._ple_stage = torch.empty(
            stage_bytes,
            dtype=torch.uint8,
            device=self._ple_tensor.device,
        )
        self._ple_stage_reusable = not fresh
        bases = getattr(self, "group_pair_bases", None)
        if isinstance(bases, dict) and self.ple_group_id is not None:
            bases[(self.ple_group_id, 0, 0)] = int(self._ple_stage.data_ptr())

    def _ple_stage_addr(self, block_id: int) -> int:
        row = self._ple_rows.get(int(block_id))
        stage = self._ple_stage
        if row is None or stage is None:
            return 0
        return int(stage.data_ptr()) + row * int(self.page_types[0])

    def pack_ple_blocks(self, block_ids: list[int]) -> Optional[torch.Tensor]:
        """Copy PLE pages into a fresh dense full-page buffer, then zero-pad."""
        self._bind_ple_stage(block_ids, fresh=True)
        stage = self._ple_stage
        if stage is None:
            return None
        page = int(self.page_types[0])
        stride = int(self._ple_block_stride)
        for block_id in block_ids:
            if int(block_id) == 0:
                continue
            block_id = int(block_id)
            row = self._ple_rows[block_id]
            dst = stage[row * page : (row + 1) * page]
            dst.zero_()
            dst[:stride].copy_(self._ple_block_view(block_id))
        return stage

    def unpack_ple_blocks(self, block_ids: list[int]) -> None:
        """Copy the loaded PLE prefix out of the dense full-page rows."""
        stage = self._ple_stage
        if stage is None:
            return
        page = int(self.page_types[0])
        stride = int(self._ple_block_stride)
        for block_id in block_ids:
            if int(block_id) == 0:
                continue
            block_id = int(block_id)
            row = self._ple_rows.get(block_id)
            if row is None:
                continue
            src = stage[row * page : row * page + stride]
            self._ple_block_view(block_id).copy_(src)

    def _ple_block_view(self, block_id: int) -> torch.Tensor:
        tensor = self._ple_tensor
        stride = int(self._ple_block_stride)
        block = None
        if tensor.dim() >= 1 and int(tensor.shape[0]) > block_id:
            block = tensor[block_id]
        if (
            block is not None
            and int(tensor.stride(0)) * int(tensor.element_size()) == stride
            and block.is_contiguous()
        ):
            flat = block.view(torch.uint8).reshape(-1)
            if int(flat.numel()) != stride:
                raise ValueError(
                    "NPU flash-next PLE block is not a dense page: "
                    f"bytes={int(flat.numel())}, page={stride}."
                )
            return flat
        storage = tensor.untyped_storage()
        start = self._ple_block0 + block_id * stride - int(storage.data_ptr())
        if start < 0:
            raise ValueError(
                "NPU flash-next PLE block falls outside its storage: "
                f"block_id={block_id}."
            )
        view = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        view.set_(storage, int(start), (stride,), (1,))
        return view

    def _map_layers_to_slots(self) -> None:
        """Assign every cached layer its pair index and page type.

        Group-packed descriptors (``layer_stride > 0``): pair = region index
        within the family, ``(offset - family_base) // layer_stride +
        position``. Per-slot descriptors (``layer_stride == 0``, GLM-Next
        Ascend): pair = the descriptor's ordinal within its type. A
        dump/load for pair p covers every page type the layer's GROUP owns
        (null address for the rest — the column size stays, the store
        skips that copy).
        """
        self.layer_name_to_slot: dict[str, int] = {}
        self.layer_alloc_blocks: dict[str, int] = {}
        self.layer_name_to_group: dict[str, int] = {}
        self.layer_type: dict[str, int] = {}
        self.page_types: list[int] = []
        type_ids: dict[int, int] = {}
        type_counters: dict[int, int] = {}

        # Group numbering must match KVCacheGroupManager (plain enumerate over
        # kv_cache_groups, non-prefix groups included).
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                self.layer_name_to_group[name] = gid

        num_slots = 0
        descriptors = []
        for raw in self.kv_cache_config.kv_cache_tensors:
            names = _kv_cache_tensor_layers(raw)
            if not names:
                continue
            descriptors.append(
                (
                    names,
                    int(getattr(raw, "layer_stride", 0) or 0),
                    int(getattr(raw, "offset", 0) or 0),
                    int(getattr(raw, "block_stride", 0) or 0),
                    int(getattr(raw, "size", 0) or 0),
                )
            )

        # Family bases for group-packed descriptors: each page-type family
        # lays its regions consecutively from its own base offset.
        family_base: dict[int, int] = {}
        for _, layer_stride, offset, block_stride, _ in descriptors:
            if layer_stride > 0 and block_stride > 0:
                family_base[block_stride] = min(
                    family_base.get(block_stride, offset), offset
                )

        for names, layer_stride, offset, block_stride, size in descriptors:
            type_id = type_ids.get(block_stride)
            if type_id is None:
                type_id = len(self.page_types)
                type_ids[block_stride] = type_id
                self.page_types.append(block_stride)
                type_counters[type_id] = 0
            if layer_stride == 0:
                # Per-slot descriptor: the descriptor IS one (type, pair).
                pair = type_counters[type_id]
                type_counters[type_id] = pair + 1
                alloc_blocks = self.num_blocks
                if block_stride > 0 and size > 0 and size % block_stride == 0:
                    alloc_blocks = size // block_stride
                for name in names:
                    self.layer_name_to_slot[name] = pair
                    self.layer_type[name] = type_id
                    self.layer_alloc_blocks[name] = alloc_blocks
            else:
                base = family_base.get(block_stride, offset)
                rel = offset - base
                if rel % layer_stride != 0:
                    raise ValueError(
                        "KV tensor offset is not aligned to its family's "
                        "region grid: offset="
                        f"{offset}, family_base={base}, "
                        f"layer_stride={layer_stride}, "
                        f"layers={_short_list(names)}"
                    )
                base_slot = rel // layer_stride
                for pos, name in enumerate(names):
                    self.layer_name_to_slot[name] = base_slot + pos
                    self.layer_type[name] = type_id
                    self.layer_alloc_blocks[name] = self.num_blocks
                type_counters[type_id] = max(
                    type_counters[type_id], base_slot + len(names)
                )
            num_slots = max(num_slots, type_counters[type_id])

        self.num_slots = num_slots
        if num_slots <= 0:
            raise ValueError("Hybrid per-layer layout found no KV cache tensor slots.")
        if not self.page_types or any(page <= 0 for page in self.page_types):
            raise ValueError(f"Invalid KV cache page sizes: {self.page_types}")

        missing = [
            name
            for name in self.layer_name_to_group
            if name not in self.layer_name_to_slot
        ]
        if missing:
            raise ValueError(
                "Cached layers missing from KV cache tensors: "
                f"{_short_list(missing)}"
            )

    def _layer_components(
        self,
        layer_name: str,
        kv_layer,
        allocation_blocks: int,
    ) -> list[KVCacheSegment]:
        """Extract one layer's live components with byte-level geometry.

        ``allocation_blocks`` is the number of scheduler blocks the layer's
        backing holds (``num_blocks`` for group-packed descriptors, the
        descriptor's own block count for per-slot allocations which may pad).
        A component's dim-0 must be a multiple of it; each scheduler block
        then covers ``chunks = dim0 // allocation_blocks`` kernel rows.
        """
        if isinstance(kv_layer, torch.Tensor):
            tensors: tuple = (kv_layer,)
        elif isinstance(kv_layer, (tuple, list)):
            tensors = tuple(kv_layer)
        else:
            raise TypeError(
                f"Unsupported KV cache entry for layer={layer_name}: "
                f"type={type(kv_layer)}."
            )

        segments: list[KVCacheSegment] = []
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Unsupported KV cache component: layer={layer_name}, "
                    f"type={type(tensor)}."
                )
            if tensor.numel() == 0:
                # Empty views (e.g. an all-rank-0 rope projection) carry no
                # state; they consume no store column.
                continue
            if tensor.dim() < 1 or tensor.shape[0] <= 0:
                raise ValueError(f"Empty KV cache block dim: layer={layer_name}.")
            chunks, remainder = divmod(int(tensor.shape[0]), allocation_blocks)
            if remainder or chunks < 1:
                raise ValueError(
                    "KV component rows do not divide the allocation blocks: "
                    f"layer={layer_name}, rows={tensor.shape[0]}, "
                    f"allocation_blocks={allocation_blocks}"
                )
            inner = math.prod(int(dim) for dim in tensor.shape[1:])
            # The row (dims 1..n-1) must form one dense contiguous run in any
            # dim order (vLLM's default LBNHC stores N before H).
            packing = sorted(
                (int(tensor.stride(dim)), int(tensor.shape[dim]))
                for dim in range(1, tensor.dim())
                if int(tensor.shape[dim]) > 1
            )
            expected_stride = 1
            for stride_dim, shape_dim in packing:
                if stride_dim != expected_stride:
                    raise ValueError(
                        f"KV block component is not a dense page: "
                        f"layer={layer_name}"
                    )
                expected_stride *= shape_dim
            # stride(0) may exceed `inner` legitimately: vllm-ascend
            # interleaves partner K/V kernel blocks between this component's
            # rows, and padded hybrid pages insert inter-row padding. The
            # whole-page copy covers the raw span; only overlaps are invalid.
            element_size = tensor.element_size()
            content_size = chunks * inner * element_size
            block_stride = chunks * int(tensor.stride(0)) * element_size
            if block_stride < content_size:
                raise ValueError(f"Overlapping KV blocks: layer={layer_name}.")
            segments.append(
                KVCacheSegment(
                    ptr=int(tensor.data_ptr()),
                    copy_size=block_stride,
                    block_stride=block_stride,
                    buffer_size=self.num_blocks * block_stride,
                )
            )
        if not segments:
            raise ValueError(f"Empty KV cache entry for layer={layer_name}.")
        return segments

    def _build_layer_anchors(self, kvcaches, specs: dict) -> None:
        """Per-layer component anchors for every prefix-cacheable layer."""
        self.layer_anchors: dict[str, list[KVCacheSegment]] = {}
        for layer_name, kv_layer in kvcaches.items():
            gid = self.layer_name_to_group.get(layer_name)
            if gid is None:
                logger.warning(
                    "KV cache layer not in any cache group, skipping: %s",
                    layer_name,
                )
                continue
            group = self.kv_cache_config.kv_cache_groups[gid]
            if not participates_in_prefix_caching(group.kv_cache_spec):
                # Transient request-local state (e.g. GLM KPoolTail): never
                # dumped or loaded, so it gets no columns and no anchors.
                continue
            if layer_name not in specs:
                logger.warning(
                    "KV cache layer without spec, skipping: %s",
                    layer_name,
                )
                continue
            allocation_blocks = self.layer_alloc_blocks.get(layer_name, self.num_blocks)
            self.layer_anchors[layer_name] = self._layer_components(
                layer_name, kv_layer, allocation_blocks
            )
        if not self.layer_anchors:
            raise ValueError("Hybrid per-layer layout found no cacheable layers.")

    def _finalize_layer_arrays(self) -> None:
        """Store columns (one per page type) plus the flat arrays.

        ``tensor_size_list`` = the page types (Qwen/Kimi: ``[P]``; GLM:
        ``[main_page, small_page]``), ``shard_size`` = their sum,
        ``block_size = shard_size x num_pairs``. Every component must stride
        at its type's page size. Page bases are per (type, pair): the minimum
        component pointer of the layers sharing that pair — the raw page copy
        is interpretation-free because a block is owned by one group at a
        time.
        """
        self.pair_bases: dict[tuple[int, int], int] = {}
        self.group_owns_type: dict[tuple[int, int], bool] = {}
        for name, anchors in self.layer_anchors.items():
            type_id = self.layer_type[name]
            page = self.page_types[type_id]
            for segment in anchors:
                if segment.block_stride != page:
                    raise ValueError(
                        "KV component block stride does not match its page "
                        f"size: layer={name}, "
                        f"stride={segment.block_stride}, page={page}"
                    )
            key = (type_id, self.layer_name_to_slot[name])
            base = min(segment.ptr for segment in anchors)
            self.pair_bases[key] = min(self.pair_bases.get(key, base), base)
            self.group_owns_type[(self.layer_name_to_group[name], type_id)] = True

        tensor_size_list = list(self.page_types)
        self.layer_column_bytes = {
            name: sum(
                page
                for type_id, page in enumerate(self.page_types)
                if self.group_owns_type.get((self.layer_name_to_group[name], type_id))
            )
            for name in self.layer_anchors
        }

        # Direct (whole-block) transfer support: which pairs each group covers
        # (it has a cacheable layer there) and the actual DMA bytes one block
        # of that group transfers (covered pairs × owned page types).
        self.group_pairs: dict[int, set[int]] = defaultdict(set)
        for name in self.layer_anchors:
            self.group_pairs[self.layer_name_to_group[name]].add(
                self.layer_name_to_slot[name]
            )
        self.direct_group_bytes: dict[int, int] = {
            gid: sum(
                self.page_types[type_id]
                for pair in pairs
                for type_id in range(len(self.page_types))
                if self.group_owns_type.get((gid, type_id))
                and (type_id, pair) in self.pair_bases
            )
            for gid, pairs in self.group_pairs.items()
        }

        # ``tensor_size_list`` / ``shard_size`` are base-class properties
        # derived from ``tensor_size_lists``; feed them one row so they stay
        # correct for anything that reads them.
        self.tensor_size_lists = np.asarray([tensor_size_list], dtype=np.uint64)
        self.width = len(tensor_size_list)
        self.slot_shard_size = int(sum(tensor_size_list))

        # Buffer registration: one span per (type, pair) — every generated
        # address lies within [base, base + num_blocks x page).
        pairs = sorted(self.pair_bases)
        self.base_ptrs = np.asarray(
            [self.pair_bases[key] for key in pairs], dtype=np.uint64
        )
        self.buffer_sizes = np.asarray(
            [self.page_types[key[0]] * self.num_blocks for key in pairs],
            dtype=np.uint64,
        )
        self.block_stride_lists = np.asarray(
            [self.page_types[key[0]] for key in pairs], dtype=np.uint64
        )

    def _column_base(self, gid: int, type_id: int, pair: int) -> Optional[int]:
        """Pointer for one column.

        Per-group bases stay on that group. A missing key is a null column.
        """
        group_bases = getattr(self, "group_pair_bases", None)
        if group_bases:
            return group_bases.get((int(gid), int(type_id), int(pair)))
        return self.pair_bases.get((type_id, pair))

    def extract_layer_addrs(
        self,
        layer_name: str,
        vllm_block_ids: list[int],
    ) -> np.ndarray:
        """Address matrix [num_blocks, num_page_types] for one layer.

        Column t is the layer's pair's page of type t (``base + block ×
        page``) when the layer's group owns that type, 0 otherwise (the
        column size stays; the store skips the null address). E.g. GLM:
        an attention layer covers [main, small], a mamba layer [main, 0].
        """
        if hasattr(self, "direct_column_strides"):
            raise ValueError(
                "Packed block-first layout supports only direct block addressing."
            )
        anchors = self.layer_anchors.get(layer_name)
        if anchors is None:
            raise ValueError(f"Layer has no per-layer anchors: {layer_name}")
        pair = self.layer_name_to_slot[layer_name]
        gid = self.layer_name_to_group[layer_name]
        block_ids = np.asarray(vllm_block_ids, dtype=np.uint64)
        addrs = np.zeros((block_ids.shape[0], self.width), dtype=np.uint64)
        if getattr(self, "_ple_rows", None) and layer_name == getattr(
            self, "ple_layer_name", None
        ):
            for index, block_id in enumerate(vllm_block_ids):
                addrs[index, 0] = self._ple_stage_addr(int(block_id))
            return np.ascontiguousarray(addrs)
        for type_id, page in enumerate(self.page_types):
            if not self.group_owns_type.get((gid, type_id)):
                continue
            base = self._column_base(gid, type_id, pair)
            if base is None:
                continue
            addrs[:, type_id] = base + block_ids * page
        return np.ascontiguousarray(addrs)

    def direct_store_config(self) -> tuple[list[int], int, int]:
        """Store config for whole-block (direct) transfer: one shard per block.

        ``tensor_size_list`` tiles the page-type columns per pair, so
        ``shard_size`` is the full per-block cost and ``block_size ==
        shard_size`` (the commit fires when the single task lands).
        """
        tensor_size_list = list(self.page_types) * self.num_slots
        shard_size = sum(self.page_types) * self.num_slots
        return tensor_size_list, shard_size, shard_size

    def extract_block_addrs(
        self,
        vllm_block_ids: list[int],
        group_ids: list[int],
    ) -> np.ndarray:
        """Address matrix [num_blocks, num_slots * width] for whole-block transfer.

        One row per block, one column per (pair, page type): the raw page
        address when the block's owning group covers that (pair, type), else
        0 — the column size stays and the store skips the null address (e.g.
        GLM mamba blocks cover only main pages).
        """
        if len(vllm_block_ids) != len(group_ids):
            raise ValueError(
                "Direct block/group id lengths differ: "
                f"blocks={len(vllm_block_ids)}, groups={len(group_ids)}"
            )
        column_strides = getattr(self, "direct_column_strides", self.page_types)
        if hasattr(self, "direct_column_strides") and any(
            block < 0 or block >= self.num_blocks for block in vllm_block_ids
        ):
            raise ValueError("Packed KV block id is outside the cache allocation.")
        block_ids = np.asarray(vllm_block_ids, dtype=np.uint64)
        group_ids_np = np.asarray(group_ids, dtype=np.int64)
        addrs = np.zeros(
            (block_ids.shape[0], self.num_slots * self.width), dtype=np.uint64
        )
        for gid in np.unique(group_ids_np):
            pairs = self.group_pairs.get(int(gid))
            if not pairs:
                continue
            selected = np.flatnonzero(group_ids_np == gid)
            for pair in pairs:
                for type_id in range(self.width):
                    if not self.group_owns_type.get((int(gid), type_id)):
                        continue
                    base = self._column_base(int(gid), type_id, pair)
                    if base is None:
                        continue
                    addrs[selected, pair * self.width + type_id] = (
                        base + block_ids[selected] * column_strides[type_id]
                    )
        return np.ascontiguousarray(addrs)


class UCMHybridLinearAttentionConnector(UCMDirectConnector, SupportsHMA):
    """Direct (whole-block) connector for hybrid multi-group KV cache layouts.

    The scheduler side (group-aware hashing, two-stage lookup, per-group
    dispatch meta) is shared between direct and layerwise modes.  The worker
    side here is DIRECT: separate shared MLA and private state tasks per request
    at ``start_load_kv`` (sync waits inline; async completes through
    ``get_finished``), ONE whole-batch dump task in
    ``wait_for_save`` — a single shard per block, no deferred-commit logic.
    The layerwise subclass overrides ``register_kv_caches`` and the whole
    transfer pipeline.
    """

    supports_failed_recving = True
    _engine_keeps_decode_state: bool = False

    @classmethod
    def _supports_decode_offload(cls) -> bool:
        return cls in (
            UCMHybridLinearAttentionConnector,
            UCMHybridLinearAttentionLayerWiseConnector,
        )

    @classmethod
    def supports_kv_cache_layout(cls, kv_cache_config) -> bool:
        if kv_cache_config is None:
            return False

        if (
            current_platform.device_type != "npu"
            and not current_platform.is_cuda_alike()
        ):
            return False

        has_full_attention = False
        has_mamba_align = False
        for group in kv_cache_config.kv_cache_groups:
            specs = group.kv_cache_spec
            if isinstance(specs, UniformTypeKVCacheSpecs) and not hasattr(
                specs, "manager_config"
            ):
                specs = specs.kv_cache_specs.values()
            else:
                specs = [specs]
            for spec in specs:
                has_full_attention |= isinstance(spec, FullAttentionSpec) or getattr(
                    spec, "is_full_attention", False
                )
                has_mamba_align |= is_mamba_align_kv_cache_spec(spec)
            if has_full_attention and has_mamba_align:
                return True
        return False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        # The scheduler has no stage of its own.
        self.pp_rank = (
            get_pp_group().rank_in_group if role == KVConnectorRole.WORKER else 0
        )
        self._is_pp = self.pp_size > 1
        if self._is_pp:
            # The store waits for the handshake: the workers know the geometry.
            self._defer_scheduler_store = True
        self.store = None

        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )
        if self._is_pp:
            store_config = self.connector_configs[0]["ucm_connector_config"]
            pipeline = store_config.get("store_pipeline")
            backends = store_config.get("storage_backends")
            if pipeline not in ("Cache|Posix", "Posix") or not backends:
                raise ValueError(
                    "The current model with pipeline parallelism (PP) cannot use "
                    "a memory-only cache: set store_pipeline to 'Cache|Posix' and "
                    "configure a storage_backends shared by all PP stages "
                    f"(got store_pipeline={pipeline!r}, "
                    f"storage_backends={backends!r})."
                )
        if role == KVConnectorRole.WORKER:
            # Dump success aggregates per stage here; see HLAWorkerMetadata.
            self._connector_worker_meta = HLAWorkerMetadata(
                is_mla=self.is_mla,
                dcp_world_size=getattr(
                    vllm_config.parallel_config, "decode_context_parallel_size", 1
                ),
            )
        self._skip_null_vllm_blocks = True
        self._stage_hasher = None
        self._stage_hashers: dict[int, Optional[RequestHasher]] = {}
        self._setup_cp_scoping(vllm_config)
        self._setup_stage_scoping(vllm_config)
        self._state_group_ids = (
            state_group_ids(kv_cache_config) if kv_cache_config is not None else set()
        )
        # group manager only lives on the scheduler side, where ``self._seed``
        # and ``self.request_hasher`` are populated by the parent ctor. Under
        # PP it waits for the other stages' roles from the handshake.
        self.group_manager: Optional[KVCacheGroupManager] = None
        if role == KVConnectorRole.SCHEDULER:
            self._engine_keeps_decode_state = _detect_engine_keeps_decode_mamba_state(
                vllm_config, kv_cache_config
            )
            if not self._is_pp:
                self.group_manager = KVCacheGroupManager(
                    kv_cache_config,
                    vllm_config,
                    self.request_hasher,
                    self._seed,
                    block_hash_cache_size=getattr(self, "block_hash_cache_size", 0),
                )
                lcm_block_size = self.group_manager.lcm_block_size
                self.block_size = lcm_block_size
                self.hash_block_size = lcm_block_size
                self._bind_request_block_hasher()

        # Per-request memo; the entries die with the request.
        self._stage_id_cache: dict[str, dict[tuple[int, bytes], bytes]] = {}
        self._store_block_size = 0
        self._owned_group_ids: set[int] = set()

        # ---- worker-side transfer state --------------------------------------
        # Direct uses: request_data / _failure_req_ids / _dump_plan /
        # _load_bytes_total / is_save. The remaining fields are owned by the
        # LAYERWISE pipeline but live here so the shared per-step reset can
        # clear them uniformly; direct leaves them empty.
        self.request_data: list[
            tuple[str, list[bytes], list[bytes], list[int], list[int]]
        ] = []
        self.load_tasks: dict[tuple[int, int], dict[str, Task]] = defaultdict(dict)
        self._load_bytes_by_pair: dict[tuple[int, int], int] = defaultdict(int)
        self._failure_req_ids: set[str] = set()
        self._submitted_positions: set[int] = set()
        self._waited_layers: set[str] = set()
        self._dump_plan: Optional[
            tuple[
                list[bytes],
                list[int],
                list[int],
                set[str],
                dict[str, set[bytes]],
            ]
        ] = None
        self._dump_tasks: list[DumpBatchTask] = []
        self._step_dumped_req_ids: set[str] = set()
        self._step_dumped_state: bool = False
        self._dumped_layers: set[str] = set()
        # One submission per (group, pair): e.g. GLM's MLA layer and indexer
        # layer share a repeating-unit pair and would dump identical bytes.
        self._dumped_group_slots: set[tuple[int, int]] = set()
        self._submitted_group_slots: set[tuple[int, int]] = set()
        self._waited_group_slots: set[tuple[int, int]] = set()
        self.layer_order: list[str] = []
        self.layer_pos: dict[str, int] = {}
        self.layer_to_group: dict[str, int] = {}
        self.layer_to_slot: dict[str, int] = {}
        self.need_load = False
        self.is_save = False
        # Direct vs layerwise store geometry differs (whole-block shard vs
        # per-pair shard); the layerwise subclass flips this to True.
        self.use_layerwise = False
        self._load_bytes_total = 0
        self._load_bytes_recorded = False
        self._save_bytes_total = 0
        self._pending_hla_loads: dict[str, HLAPendingLoad] = {}
        self._failed_hla_loads: set[str] = set()

        if self.use_decode_offload and role == KVConnectorRole.SCHEDULER:
            logger.info(
                f"{type(self).__name__} initialized "
                f"(engine_keeps_decode_state={self._engine_keeps_decode_state})"
            )
        else:
            logger.info(f"{type(self).__name__} initialized")

    def _setup_cp_scoping(self, vllm_config: "VllmConfig") -> None:
        """Create the PCP/DCP hashers; the scoping policy lives in ``_scope_blocks*``.

        The cp sizes come from ``parallel_config`` (the scheduler process
        never initializes the CP groups); ``rank_in_group`` is worker-only.
        The scheduler also gets its pcp rank shards for the heat refresh.

        DCP shards the token dimension of the full-attention cache: the
        scheduler hashes one logical block per ``bs * dcp`` tokens, and every
        worker re-keys the full-attention entries into its own dcp rank's
        namespace. State entries are not sharded and keep the TP/PCP keys.

        PCP does not replicate the state cache on the engines checked here
        (GLM / Kimi KDA, Qwen4Exp GDN): they split the state heads over the
        ``tp * pcp`` grid, so every PCP rank gets its own state namespace on
        top of its TP key. The scheduler's chain also carries a ``:pcp=N``
        namespace and every other key is derived from it, so a PCP deployment
        never reads or writes the objects of a non-PCP one: the state head
        split differs with the pcp size, and ``build_kv_hash_meta`` keeps pcp
        out of the MLA (DCP=1) namespace so the latent can be shared across
        pcp sizes.
        """
        parallel_config = vllm_config.parallel_config
        self.pcp_world_size = getattr(
            parallel_config, "prefill_context_parallel_size", 1
        )
        self.pcp_rank = 0
        self._pcp_shard_hasher = None
        self._pcp_shard_hashers: list[RequestHasher] = []
        self.dcp_world_size = getattr(
            parallel_config, "decode_context_parallel_size", 1
        )
        self.dcp_rank = 0
        self._dcp_shard_hasher = None
        if self.dcp_world_size > 1 and self._role == KVConnectorRole.WORKER:
            # Local import: the PCP branch below binds RequestHasher too, so
            # the name is function-local for the whole method.
            from vllm.distributed import get_dcp_group

            from ucm.integration.vllm.request_hasher import RequestHasher

            self.dcp_rank = get_dcp_group().rank_in_group
            if self.dcp_rank > 0:
                # Rank-independent meta: the TP replicas of one dcp position
                # must derive the same shard keys, so the dump slices they
                # write complement each other. The logical block keys being
                # hashed already carry the model and config namespace, DCP
                # size included.
                self._dcp_shard_hasher = RequestHasher(f"dcp_rank={self.dcp_rank}")
        if self.pcp_world_size == 1:
            return
        if self._role == KVConnectorRole.WORKER:
            from vllm.distributed import get_pcp_group

            self.pcp_rank = get_pcp_group().rank_in_group
        # The state is sharded across the PCP ranks, so each one hashes its
        # section into its own namespace. The suffix goes on the scheduler
        # chain; every other key -- TP rank, pcp shard, PP stage, DCP shard --
        # is derived from those ids, so a PCP deployment never shares an
        # object with a non-PCP one. The workers keep their unsuffixed TP
        # rank hashers: they must stay distinct from the pcp shard hashers,
        # whose meta uses the same rank field.
        suffix = f":pcp={self.pcp_world_size}"
        from ucm.integration.vllm.request_hasher import RequestHasher
        from ucm.integration.vllm.ucm_connector import build_kv_hash_meta

        if self._role == KVConnectorRole.SCHEDULER:
            # Rank 0's keys ARE the scheduler's own hashes, so the chain
            # itself has to carry the suffix; at TP=1 this is all there is.
            self.request_hasher = RequestHasher(
                build_kv_hash_meta(vllm_config, 0) + suffix
            )
            self._seed = self.request_hasher.seed
            # ``_setup_stage_scoping`` rebuilds ``_other_rank_hashers`` from the
            # TP rank shards at TP>1 and chains these pcp shards onto them.
            self._pcp_shard_hashers = [
                RequestHasher(build_kv_hash_meta(vllm_config, pcp_rank) + suffix)
                for pcp_rank in range(1, self.pcp_world_size)
            ]
            if parallel_config.tensor_parallel_size == 1:
                self._other_rank_hashers = list(self._pcp_shard_hashers)
        else:
            self._pcp_shard_hasher = RequestHasher(
                build_kv_hash_meta(vllm_config, self.pcp_rank) + suffix
            )

    def _setup_stage_scoping(self, vllm_config: "VllmConfig") -> None:
        """Create the hashers that namespace this connector's store keys.

        The worker gets this PP stage's re-keying hasher. The scheduler gets
        the pp'd request hasher, one lookup hasher per stage, and the
        hotness-refresh hashers: the TP rank shards plus, under PP, every
        other stage's tp0 hash with the rank shards chained after it
        exactly as the workers compute their keys.

        The PP suffix also names the layers of the stage, as vLLM's
        ``get_pp_indices`` splits them, so a re-partition cannot read the KV
        of layers the stage no longer holds.
        """
        from ucm.integration.vllm.ucm_connector import build_kv_hash_meta

        def stage_suffix(pp_rank: int) -> str:
            from vllm.distributed.utils import get_pp_indices

            num_layers = vllm_config.model_config.hf_text_config.num_hidden_layers
            start, end = get_pp_indices(num_layers, pp_rank, self.pp_size)
            return f":pp={pp_rank}/{self.pp_size}:l{start}-{end - start}"

        if self._role == KVConnectorRole.WORKER:
            if self._is_pp and self.pp_rank != 0:
                self._stage_hasher = RequestHasher(
                    build_kv_hash_meta(vllm_config, 0) + stage_suffix(self.pp_rank)
                )
            return

        if self.tp_size > 1:
            self._other_rank_hashers = [
                RequestHasher(build_kv_hash_meta(vllm_config, rank_id))
                for rank_id in range(1, self.tp_size)
            ]
            # Under PCP the state keys carry the pcp namespace on top of the
            # TP key -- pcp(tp(block)) -- so the heat refresh needs those
            # chains too. They go in before the PP stages chain onto the rank
            # shards, which gives pcp(tp(stage(block))).
            tp_shards = list(self._other_rank_hashers)
            for pcp_shard in getattr(self, "_pcp_shard_hashers", ()):
                self._other_rank_hashers.append(pcp_shard)
                self._other_rank_hashers.extend(
                    lambda block_id, p=pcp_shard, r=tp_shard: p(r(block_id))
                    for tp_shard in tp_shards
                )
        if not self._is_pp:
            return

        self.request_hasher = RequestHasher(
            self.request_hasher.meta_bytes.decode() + stage_suffix(0)
        )
        self._seed = self.request_hasher.seed
        self._stage_hashers = {
            pp_rank: (
                None
                if pp_rank == 0
                else RequestHasher(
                    build_kv_hash_meta(vllm_config, 0) + stage_suffix(pp_rank)
                )
            )
            for pp_rank in range(self.pp_size)
        }
        rank_shards = list(self._other_rank_hashers)
        for pp_rank in range(1, self.pp_size):
            stage = self._stage_hashers[pp_rank]
            self._other_rank_hashers.append(stage)
            self._other_rank_hashers.extend(
                lambda block_id, s=stage, r=rank_shard: r(s(block_id))
                for rank_shard in rank_shards
            )

    def _stage_ids(
        self, stage: int, block_ids: list[bytes], cache: dict
    ) -> list[bytes]:
        """Context ids as the stage's tp0 keys; stage 0 keeps them as they are."""
        hasher = self._stage_hashers.get(stage)
        if hasher is None:
            return block_ids
        out = []
        for block_id in block_ids:
            key = (stage, block_id)
            value = cache.get(key)
            if value is None:
                value = hasher(block_id)
                cache[key] = value
            out.append(value)
        return out

    def _split_hla_dump_keys(
        self,
        dump_keys: list[bytes],
        dump_full_attn_count: int = 0,
        dump_group_ids: Optional[list[int]] = None,
    ) -> tuple[list[bytes], list[bytes]]:
        """Split Scheduler dump keys into full-attention and state lists.

        Dispatch metadata keeps FA keys first, then state. ``dump_group_ids``
        is authoritative when present; MLA can also split on
        ``dump_full_attn_count``. A bare key list cannot distinguish the two
        groups, so MLA treats those keys as lookup keys and non-MLA treats
        them as per-rank keys.
        """
        if not dump_keys:
            return [], []
        if getattr(self, "group_manager", None) is not None:
            self._refresh_hla_state_group_ids()
        group_ids = list(dump_group_ids or [])
        state_ids = getattr(self, "_state_group_ids", None) or set()
        if group_ids and len(group_ids) == len(dump_keys) and state_ids:
            fa_keys = [
                key for key, gid in zip(dump_keys, group_ids) if gid not in state_ids
            ]
            state_keys = [
                key for key, gid in zip(dump_keys, group_ids) if gid in state_ids
            ]
            return fa_keys, state_keys
        if getattr(self, "is_mla", False):
            full_attn_count = int(dump_full_attn_count or 0)
            if full_attn_count:
                return dump_keys[:full_attn_count], dump_keys[full_attn_count:]
            return list(dump_keys), []
        return list(dump_keys), []

    def _hla_fa_keys_are_shared(self) -> bool:
        # MLA latent is TP-replicated. TP=1 full attention, including PCP
        # gathered GQA, keeps the Scheduler key. TP>1 non-MLA FA is per-rank.
        return (
            bool(getattr(self, "is_mla", False))
            or int(getattr(self, "tp_size", 1) or 1) == 1
        )

    def _hla_stage_dump_keys(self, stage: int, keys: list[bytes]) -> list[bytes]:
        hasher = (getattr(self, "_stage_hashers", None) or {}).get(stage)
        if hasher is None:
            return list(keys)
        return [hasher(key) for key in keys]

    def _refresh_hla_state_group_ids(self) -> None:
        manager = getattr(self, "group_manager", None)
        if manager is None:
            return
        self._state_group_ids = {
            group.group_id for group in getattr(manager, "state_groups", ())
        }

    def _ensure_hla_dcp_shard_hashers(self) -> dict[int, RequestHasher]:
        hashers = getattr(self, "_dcp_shard_hashers", None)
        if hashers is None:
            hashers = self._dcp_shard_hashers = {}
        dcp_world_size = int(getattr(self, "dcp_world_size", 1) or 1)
        for dcp_rank in range(1, dcp_world_size):
            hashers.setdefault(dcp_rank, RequestHasher(f"dcp_rank={dcp_rank}"))
        return hashers

    def _hla_dcp_fa_keys(self, stage_fa_keys: list[bytes]) -> list[bytes]:
        keys = list(stage_fa_keys)
        hashers = self._ensure_hla_dcp_shard_hashers()
        for dcp_rank in range(1, int(getattr(self, "dcp_world_size", 1) or 1)):
            shard_hasher = hashers[dcp_rank]
            keys.extend(shard_hasher(key) for key in stage_fa_keys)
        return keys

    def _hla_rank_hashers_for_stage(self) -> list:
        hashers = list(getattr(self, "_other_rank_hashers", []) or [])
        if not getattr(self, "_is_pp", False):
            return hashers
        # PP setup appends stage hashers after the TP/PCP rank shards.
        # Stage expansion already re-keys the Scheduler hashes, so only
        # those original rank shards are applied to stage-scoped keys.
        # TP=1+PCP stores PCP hashers in this prefix; tp_size-1 would be 0.
        tp_size = int(getattr(self, "tp_size", 1) or 1)
        if tp_size > 1:
            rank_shards = tp_size - 1
        else:
            rank_shards = max(int(getattr(self, "pcp_world_size", 1) or 1) - 1, 0)
        return hashers[:rank_shards]

    def _expand_dump_keys_for_all_ranks(
        self,
        dump_keys: list[bytes],
        dump_full_attn_count: int = 0,
        dump_group_ids: Optional[list[int]] = None,
    ) -> list[tuple[str, bytes]]:
        if not dump_keys:
            return []
        fa_keys, state_keys = self._split_hla_dump_keys(
            dump_keys, dump_full_attn_count, dump_group_ids
        )
        fa_shared = self._hla_fa_keys_are_shared()
        pp_size = int(getattr(self, "pp_size", 1) or 1)
        expanded: list[tuple[str, bytes]] = []
        seen: set[tuple[str, bytes]] = set()

        def add(rank: str, key: bytes) -> None:
            item = (rank, key)
            if item in seen:
                return
            seen.add(item)
            expanded.append(item)

        def add_per_rank(keys: list[bytes]) -> None:
            rank_hashers = self._hla_rank_hashers_for_stage()
            for key in keys:
                add("0", key)
                for rank, hasher in enumerate(rank_hashers, start=1):
                    add(str(rank), hasher(key))

        for stage in range(pp_size):
            stage_fa = self._hla_dcp_fa_keys(self._hla_stage_dump_keys(stage, fa_keys))
            stage_state = self._hla_stage_dump_keys(stage, state_keys)
            if fa_shared:
                for key in stage_fa:
                    add("shared", key)
            else:
                add_per_rank(stage_fa)
            add_per_rank(stage_state)
        return expanded

    def _record_step_dump_keys(
        self,
        request_id: str,
        dump_keys: list[bytes],
        dump_full_attn_count: int = 0,
        dump_group_ids: Optional[list[int]] = None,
    ) -> None:
        if not dump_keys:
            return
        recorded = getattr(self, "_step_dump_keys", None)
        if recorded is None:
            recorded = self._step_dump_keys = {}
        super()._record_step_dump_keys(
            request_id, dump_keys, dump_full_attn_count, dump_group_ids
        )

    def _lookup_all_stages(
        self,
        num_computed_tokens: int,
        group_block_ids: list[list[bytes]],
        request_id: str,
    ) -> tuple[int, int, list[bytes], int]:
        """Dispatch to non-PP or PP-wide common-state lookup."""
        if not self._is_pp:
            return self.group_manager.lookup_external_hit_tokens(
                num_computed_tokens,
                group_block_ids,
                lambda block_ids: self._rank_consistency.lookup_on_prefix(
                    self.store, block_ids
                ),
                lambda hashes: self._rank_consistency.lookup_all(self.store, hashes),
            )
        cache = self._stage_id_cache.setdefault(request_id, {})
        return self.group_manager.lookup_external_hit_tokens_pp(
            num_computed_tokens,
            group_block_ids,
            lambda stage, block_ids: self._stage_ids(stage, block_ids, cache),
            lambda block_ids: self._rank_consistency.lookup_on_prefix(
                self.store, block_ids
            ),
            lambda hashes: self._rank_consistency.lookup_all(self.store, hashes),
        )

    def _lookup_all_stages_for_partial_block(
        self,
        request: "Request",
        num_computed_tokens: int,
        base_external_tokens: int,
        recompute_tokens: int,
        group_block_ids: list[list[bytes]],
    ) -> tuple[int, dict[int, bytes], list[bytes]]:
        def lookup_all(block_ids):
            return self._rank_consistency.lookup_all(self.store, block_ids)

        if not self._is_pp:
            return self.group_manager.lookup_external_partial_hit(
                request,
                num_computed_tokens,
                base_external_tokens,
                group_block_ids,
                lookup_all,
                recompute_tokens=recompute_tokens,
            )
        cache = self._stage_id_cache.setdefault(request.request_id, {})
        return self.group_manager.lookup_external_partial_hit(
            request,
            num_computed_tokens,
            base_external_tokens,
            group_block_ids,
            lookup_all,
            recompute_tokens=recompute_tokens,
            stage_ids=lambda stage, block_ids: self._stage_ids(stage, block_ids, cache),
        )

    def get_block_size(self) -> int:
        if self.group_manager is not None:
            return self.group_manager.lcm_block_size
        return self.block_size

    def get_handshake_metadata(self) -> Optional[dict]:
        """Tell the scheduler this stage's store geometry and the groups it owns.

        Without it the scheduler only knows stage 0: it cannot size the shared
        store, tell a group's role on other stages, or know which stage to
        query for a group.
        """
        if not self._is_pp or self._role != KVConnectorRole.WORKER:
            return None
        cfg = self._kv_cache_config
        role_by_name = is_cuda_blnhc_layout(cfg) or is_npu_layer_major_blnhc(cfg)
        return {
            "block_size": self._store_block_size,
            "groups": {
                gid: (
                    blnhc_group_role(cfg.kv_cache_groups[gid].layer_names)
                    if role_by_name
                    else ""
                )
                for gid in sorted(self._owned_group_ids)
            },
        }

    def set_xfer_handshake_metadata_pp_aware(self, metadata: dict) -> None:
        """Build the scheduler-side view of every PP stage from the workers.

        Store geometry is averaged over the stages that hold cache layers:
        GC turns the block size into a file count, and every stage writes one
        file per token block. Group roles are merged over the stages, since
        the scheduler's own ``kv_cache_config`` is stage 0's.
        """
        if not self._is_pp or self._role != KVConnectorRole.SCHEDULER:
            return
        if self.store is not None:
            logger.info("Ignore repeated PP handshake; stage stores already exist.")
            return

        by_stage: dict[int, list[dict]] = defaultdict(list)
        for key, payload in metadata.items():
            if (
                not isinstance(key, tuple)
                or not key
                or not isinstance(key[0], int)
                or not 0 <= key[0] < self.pp_size
            ):
                raise ValueError(f"Unsupported PP handshake key: {key!r}")
            by_stage[key[0]].append(payload)

        block_sizes: list[int] = []
        owner_stages: dict[int, list[int]] = defaultdict(list)
        roles: dict[int, set[str]] = defaultdict(set)
        for pp_rank in range(self.pp_size):
            payloads = by_stage.get(pp_rank)
            if not payloads:
                raise ValueError(f"Missing handshake metadata for PP stage {pp_rank}.")
            first = payloads[0]
            if any(payload != first for payload in payloads):
                raise ValueError(
                    f"PP stage {pp_rank} reports heterogeneous KV geometry."
                )
            if first["block_size"] > 0:
                block_sizes.append(first["block_size"])
            for gid, role in first["groups"].items():
                owner_stages[gid].append(pp_rank)
                roles[gid].add(role)

        self.group_manager = KVCacheGroupManager(
            self._kv_cache_config,
            getattr(self, "_vllm_config", None),
            self.request_hasher,
            self._seed,
            context=SchedulerContext(
                role_by_gid={
                    gid: ("" if len(values) > 1 else next(iter(values)))
                    for gid, values in roles.items()
                },
                owner_stages=owner_stages,
                pp_size=self.pp_size,
            ),
            block_hash_cache_size=getattr(self, "block_hash_cache_size", 0),
        )
        self._refresh_hla_state_group_ids()
        lcm_block_size = self.group_manager.lcm_block_size
        self.block_size = lcm_block_size
        self.hash_block_size = lcm_block_size
        self._bind_request_block_hasher()
        self.store = self._create_store(
            None,
            block_size_override=sum(block_sizes) // len(block_sizes),
        )

    def _update_hit_key_hotness(
        self,
        group_block_ids: list[list[bytes]],
        total_hit_tokens: int,
        state_keys: list[bytes],
        group_load_keys: dict[int, bytes],
    ) -> None:
        """Refresh the GC hotness of every rank's keys over the hit range.

        The scheduler lookup only reads the stage-0 rank-0 keys from the first
        block outside local HBM onward. Everything else in the hit range is
        refreshed here so the store GC keeps the blocks the connector still
        trusts: the HBM prefix, the other TP/PCP ranks, the other PP stages
        and the other DCP shards.

        The base update takes the keys shared by every TP rank as they are
        and derives the other TP/PCP ranks and PP stages for the keys that
        have a per-rank namespace: state, and non-MLA full attention. MLA
        full attention is shared, so only its stage and DCP shard keys are
        added.
        """
        full_attn_group_ids = {
            group.group_id for group in self.group_manager.full_attn_groups
        }
        full_attn_keys = [
            key for gid, key in group_load_keys.items() if gid in full_attn_group_ids
        ]
        for group in self.group_manager.full_attn_groups:
            ids = group_block_ids[group.group_id]
            hit_blocks = math.ceil(total_hit_tokens / group.block_size)
            full_attn_keys.extend(ids[:hit_blocks])

        shared_keys: list[bytes] = []
        per_rank_keys = list(state_keys)
        if not self.is_mla:
            per_rank_keys.extend(full_attn_keys)
        for pp_rank in range(self.pp_size):
            stage_hasher = self._stage_hashers.get(pp_rank)
            stage_keys = (
                full_attn_keys
                if stage_hasher is None
                else [stage_hasher(key) for key in full_attn_keys]
            )
            target = shared_keys if self.is_mla else per_rank_keys
            if self.is_mla:
                target.extend(stage_keys)
            for dcp_rank in range(1, self.dcp_world_size):
                shard_hasher = RequestHasher(f"dcp_rank={dcp_rank}")
                target.extend(shard_hasher(key) for key in stage_keys)
        self._prefetch_direct_hit_key_hotness(shared_keys, per_rank_keys)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        self._pending_async_load_dispatches.pop(request.request_id, None)
        self._async_load_req_ids.discard(request.request_id)
        if request.status == RequestStatus.PREEMPTED:
            # The scheduler may re-admit this request either through
            # scheduled_cached_reqs (older vLLM) or scheduled_new_reqs (newer,
            # where CachedRequestData has no resume field). Remember the
            # preemption edge until that step arrives.
            resumed_req_ids = getattr(self, "_resumed_req_ids", None)
            if resumed_req_ids is None:
                resumed_req_ids = self._resumed_req_ids = set()
            resumed_req_ids.add(request.request_id)
        if self._skip_failed_load(request.request_id):
            return 0, False
        assert self.group_manager is not None, (
            "get_num_new_matched_tokens must be called on the scheduler-side "
            "connector, where the group manager is initialized."
        )

        lcm_block_size = self.group_manager.lcm_block_size
        assert num_computed_tokens % lcm_block_size == 0, (
            f"num_computed_tokens={num_computed_tokens} is not aligned to "
            f"lcm_block_size={lcm_block_size}"
        )
        hbm_hit_block_num = num_computed_tokens // lcm_block_size

        if self.persist_token_threshold > request.num_tokens:
            logger.info_once(
                f"Skip persistence: req {request.request_id}, "
                f"input tokens ({request.num_tokens}) < threshold "
                f"({self.persist_token_threshold})."
            )
            return 0, False

        try:
            group_ucm_block_ids = self.group_manager.compute_all_group_block_ids(
                request
            )
            group_partial_block_ids = [{} for _ in range(self.group_manager.num_groups)]
            if self.group_manager.enable_partial:
                group_partial_block_ids = (
                    self.group_manager.compute_partial_tail_hashes(
                        request, group_ucm_block_ids
                    )
                )
        except Exception as e:
            logger.error(
                f"request {request.request_id} hash error. " f"{type(e).__name__}: {e}"
            )
            return 0, False
        primary_full_attn = self.group_manager.full_attn_groups[0]
        primary_block_ids = group_ucm_block_ids[primary_full_attn.group_id]

        # Pre-lookup reduction: leave at least recompute_tokens for vLLM to
        # recompute (avoids dispatching the batch as uniform decode into
        # FULL cudagraph; for hybrid also avoids the last blocks whose
        # mamba state may not be valid in HBM at dump time).
        recompute_tokens = self._get_full_hit_recompute_tokens()
        max_hit_lcm_blocks = max(
            0, (request.num_tokens - recompute_tokens) // lcm_block_size
        )
        total_lcm_blocks = request.num_tokens // lcm_block_size

        if max_hit_lcm_blocks < total_lcm_blocks:
            lookup_block_ids = []
            for gid, group in enumerate(self.group_manager.groups_by_id):
                ids = group_ucm_block_ids[gid]
                group_max = max_hit_lcm_blocks * (lcm_block_size // group.block_size)
                lookup_block_ids.append(ids[:group_max])
        else:
            lookup_block_ids = group_ucm_block_ids

        (
            external_hit_tokens,
            external_hit_lcm_blocks,
            mamba_prefetch_hashes,
            fa_cap_tokens,
        ) = self._lookup_all_stages(
            num_computed_tokens, lookup_block_ids, request.request_id
        )
        resume_tokens = num_computed_tokens + external_hit_tokens
        group_load_keys: dict[int, bytes] = {}
        if self.group_manager.enable_partial:
            verified_hit_tokens = external_hit_tokens
            (
                external_hit_tokens,
                group_load_keys,
                selected_state_keys,
            ) = self._lookup_all_stages_for_partial_block(
                request,
                num_computed_tokens,
                verified_hit_tokens,
                recompute_tokens,
                group_ucm_block_ids,
            )
            if not group_load_keys and fa_cap_tokens > verified_hit_tokens:
                (
                    external_hit_tokens,
                    group_load_keys,
                    selected_state_keys,
                ) = self._lookup_all_stages_for_partial_block(
                    request,
                    num_computed_tokens,
                    fa_cap_tokens,
                    recompute_tokens,
                    group_ucm_block_ids,
                )
            if not group_load_keys:
                external_hit_tokens = verified_hit_tokens
            if group_load_keys:
                resume_tokens = num_computed_tokens + external_hit_tokens
                external_hit_lcm_blocks = (
                    math.ceil(resume_tokens / lcm_block_size) - hbm_hit_block_num
                )
                mamba_prefetch_hashes = [
                    *mamba_prefetch_hashes,
                    *selected_state_keys,
                ]

        if (
            self.enable_record_traces
            and request.request_id not in self.requests_meta
            and len(primary_block_ids) > 0
        ):
            hex_block_ids = [b.hex() for b in primary_block_ids]
            logger.info_once(
                f"timestamp: {time.perf_counter()}, "
                f"input_length: {request.num_tokens}, "
                f"output_length: {request.max_tokens}, "
                f"ucm_block_ids: {hex_block_ids}"
            )

        total_hit_block_num = hbm_hit_block_num + external_hit_lcm_blocks

        # GC heat update for every rank's keys over the whole hit range.
        self._update_hit_key_hotness(
            group_ucm_block_ids,
            resume_tokens,
            mamba_prefetch_hashes,
            group_load_keys,
        )

        # No post-lookup workaround needed: pre-lookup truncation already
        # ensures the mamba state at total_hit_tokens is verified.
        num_total_hit_tokens = resume_tokens
        external_hit_block_num = (
            str(external_hit_tokens // lcm_block_size)
            if external_hit_tokens % lcm_block_size == 0
            else f"{external_hit_tokens / lcm_block_size:.2f}"
        )

        logger.info_once(
            f"request_id: {request.request_id}, "
            f"total_tokens: {len(request.all_token_ids)}, "
            f"total_lcm_blocks: {request.num_tokens // lcm_block_size}, "
            f"hit hbm: {hbm_hit_block_num}, "
            f"hit external: {external_hit_block_num}"
        )

        self.requests_meta[request.request_id] = HLARequestMeta(
            ucm_block_ids=primary_block_ids,
            hbm_hit_block_num=hbm_hit_block_num,
            total_hit_block_num=total_hit_block_num,
            num_token_ids=len(request.all_token_ids),
            token_processed=num_total_hit_tokens,
            request=request if self.use_decode_offload else None,
            next_dump_block=total_hit_block_num,
            group_ucm_block_ids=group_ucm_block_ids,
            group_vllm_block_ids=[[] for _ in range(self.group_manager.num_groups)],
            group_next_dump_block=[
                num_total_hit_tokens // group.block_size
                for group in self.group_manager.groups_by_id
            ],
            group_partial_block_ids=group_partial_block_ids,
            group_load_keys=group_load_keys,
        )

        return external_hit_tokens, (
            self.use_prefetch and not self.use_layerwise and external_hit_tokens > 0
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        req_meta = self.requests_meta.get(request.request_id)
        if req_meta is None:
            return
        assert isinstance(req_meta, HLARequestMeta)
        block_ids = blocks.get_block_ids()
        if self.group_manager is not None:
            assert len(block_ids) == self.group_manager.num_groups, (
                f"allocated block group count {len(block_ids)} does not match "
                f"HLA group count {self.group_manager.num_groups}"
            )
        req_meta.group_vllm_block_ids = [list(group) for group in block_ids]
        # Truncate a rejected lookup's residue; skip on the promotion call
        # (0 external tokens after the load completes), which must keep the
        # loaded prefix's dump position.
        if request.request_id not in self._async_load_req_ids:
            accepted_blocks = req_meta.hbm_hit_block_num + (
                math.ceil(num_external_tokens / self.group_manager.lcm_block_size)
            )
            if req_meta.total_hit_block_num > accepted_blocks:
                req_meta.total_hit_block_num = accepted_blocks
                accepted_tokens = accepted_blocks * self.group_manager.lcm_block_size
                req_meta.token_processed = accepted_tokens
                req_meta.next_dump_block = accepted_blocks
                req_meta.group_next_dump_block = [
                    accepted_tokens // group.block_size
                    for group in self.group_manager.groups_by_id
                ]
                req_meta.pending_state_boundary = 0
                req_meta.group_load_keys = {}
        if self.use_layerwise or not self.use_prefetch or num_external_tokens <= 0:
            return

        # Async allocation schedules no tokens, so the state table ends at
        # the external-hit blocks: restore the checkpoint slot only
        # (new_tokens=0 degenerates the running seed onto it). The
        # promotion-step mamba copy seeds the running slot, and no copy
        # runs while the request waits in WAITING_FOR_REMOTE_KVS.
        dispatch = self._generate_hla_dispatch_meta(
            req_meta,
            0,
            tuple([] for _ in block_ids),
            need_load=True,
            need_dump=False,
            request_id=request.request_id,
        )
        dispatch.load_async = True
        self._pending_async_load_dispatches[request.request_id] = dispatch
        self._async_load_req_ids.add(request.request_id)

    def _reconcile_retained_hbm_partial_hit(
        self, req_meta: "HLARequestMeta", engine_hit_tokens: int
    ) -> None:
        """Use an aligned engine boundary when it keeps a local partial hit."""
        if (
            not getattr(self.group_manager, "enable_partial", False)
            or req_meta.token_processed == engine_hit_tokens
            or engine_hit_tokens % self.group_manager.prefix_match_unit != 0
        ):
            return
        lcm_block_size = self.group_manager.lcm_block_size
        hbm_hit_tokens = req_meta.hbm_hit_block_num * lcm_block_size
        if not hbm_hit_tokens < engine_hit_tokens < hbm_hit_tokens + lcm_block_size:
            return
        req_meta.token_processed = engine_hit_tokens
        req_meta.total_hit_block_num = req_meta.hbm_hit_block_num
        req_meta.group_load_keys = {}

    def _append_mamba_align_state_block(
        self,
        dst_ucm_block_ids: list[bytes],
        dst_vllm_block_ids: list[int],
        dst_group_ids: list[int],
        req_meta: "HLARequestMeta",
        request_id: str,
        gid: int,
        seq_len: int,
        reason: str,
        num_scheduled_tokens: int = 0,
    ) -> None:
        group = self.group_manager.groups_by_id[gid]
        state_idx = max((seq_len - 1) // group.block_size, 0)
        state_indices = [state_idx]
        if reason == "load":
            # External-hit restoration: restore the checkpoint slot for
            # later prefix reuse and seed the worker-selected running slot
            # for the upcoming computation (do not pick speculative or
            # over-allocated table-tail slots).
            running_state_idx = max(
                (seq_len + num_scheduled_tokens - 1) // group.block_size, 0
            )
            # Match the worker's running position; table-tail blocks may be
            # speculative scratch slots or left over from over-allocation.
            state_indices.append(running_state_idx)

        block_ids = req_meta.group_vllm_block_ids[gid]
        vllm_block_ids: list[int] = []
        for vllm_state_idx in state_indices:
            try:
                vllm_block_id = block_ids[vllm_state_idx]
            except IndexError:
                # The checkpoint slot carries the reusable state; keep the
                # restore alive when only the running-seed slot is missing.
                logger.error(
                    "HLA mamba-align state vLLM block missing: "
                    f"request_id={request_id}, group_id={gid}, reason={reason}, "
                    f"seq_len={seq_len}, state_idx={state_idx}, "
                    f"vllm_state_idx={vllm_state_idx}, "
                    f"num_vllm_blocks={len(block_ids)}"
                )
                continue
            if vllm_block_id != 0 and vllm_block_id not in vllm_block_ids:
                vllm_block_ids.append(vllm_block_id)
        if not vllm_block_ids:
            return

        ucm_block_id = req_meta.group_load_keys.get(gid) if reason == "load" else None
        if ucm_block_id is None:
            ucm_block_id = self.group_manager.compute_mamba_align_state_hash(
                group, seq_len, req_meta.group_ucm_block_ids
            )
        if ucm_block_id is None:
            if not self.group_manager.primary_hash_available(
                seq_len, req_meta.group_ucm_block_ids
            ):
                return  # lookahead tail: no reproducible key yet
            logger.error(
                "HLA mamba-align state hash missing: "
                f"request_id={request_id}, group_id={gid}, reason={reason}, "
                f"seq_len={seq_len}, state_idx={state_idx}"
            )
            return
        for vllm_block_id in vllm_block_ids:
            dst_ucm_block_ids.append(ucm_block_id)
            dst_vllm_block_ids.append(vllm_block_id)
            dst_group_ids.append(gid)

    def _on_missing_load_fallback(self, req_meta: RequestMeta) -> None:
        """Reset HLA per-group dump cursors when missing-block fallback recomputes."""
        if not isinstance(req_meta, HLARequestMeta):
            return
        if self.group_manager is not None:
            req_meta.group_next_dump_block = [
                req_meta.token_processed // group.block_size
                for group in self.group_manager.groups_by_id
            ]
        req_meta.pending_state_boundary = 0
        req_meta.group_load_keys = {}
        req_meta.last_dumped_state_boundary.clear()

    def _append_partial_tail_attention_dump(
        self,
        dst_ucm_block_ids: list[bytes],
        dst_vllm_block_ids: list[int],
        dst_group_ids: list[int],
        req_meta: "HLARequestMeta",
        dump_tok_start: int,
        dump_tok_end: int,
    ) -> None:
        """Append FA records using the chunk's actual, hash-aligned stop."""
        boundary = dump_tok_end
        if (
            not getattr(self.group_manager, "enable_partial", False)
            or boundary <= 0
            or boundary % self.group_manager.prefix_match_unit != 0
            or dump_tok_start >= dump_tok_end
        ):
            return
        for group in self.group_manager.full_attn_groups:
            if boundary % group.block_size == 0:
                continue
            key = req_meta.group_partial_block_ids[group.group_id].get(boundary)
            block_index = boundary // group.block_size
            block_ids = req_meta.group_vllm_block_ids[group.group_id]
            if not key or block_index >= len(block_ids):
                continue
            extend_non_null(
                dst_ucm_block_ids,
                dst_vllm_block_ids,
                dst_group_ids,
                [key],
                [block_ids[block_index]],
                group.group_id,
            )

    def _generate_hla_dispatch_meta(
        self,
        req_meta: "HLARequestMeta",
        new_tokens: int,
        new_vllm_block_ids_per_group: tuple[list[int], ...],
        need_load: bool = True,
        need_dump: bool = True,
        request_id: str = "",
        incoming_block_ids_are_full: bool = False,
        use_boundary_state_offloads: bool = False,
        engine_offered_boundaries: frozenset[tuple[int, int]] = frozenset(),
        computed_tokens: Optional[int] = None,
    ) -> HLARequestDispatchMeta:
        """Build a flat (ucm, vllm) block id pair list across all groups."""
        assert self.group_manager is not None
        groups_by_id = self.group_manager.groups_by_id
        num_groups = self.group_manager.num_groups
        lcm_block_size = self.group_manager.lcm_block_size

        assert len(new_vllm_block_ids_per_group) == num_groups, (
            f"new_vllm_block_ids_per_group length "
            f"{len(new_vllm_block_ids_per_group)} does not match "
            f"num_groups {num_groups}"
        )
        for gid in range(num_groups):
            incoming_vllm_block_ids = list(new_vllm_block_ids_per_group[gid])
            existing_vllm_block_ids = req_meta.group_vllm_block_ids[gid]
            if incoming_block_ids_are_full:
                req_meta.group_vllm_block_ids[gid] = incoming_vllm_block_ids
            elif not existing_vllm_block_ids:
                req_meta.group_vllm_block_ids[gid] = incoming_vllm_block_ids
            elif incoming_vllm_block_ids:
                suffix_len = len(incoming_vllm_block_ids)
                if (
                    all(block_id == 0 for block_id in incoming_vllm_block_ids)
                    or existing_vllm_block_ids[-suffix_len:] != incoming_vllm_block_ids
                ):
                    existing_vllm_block_ids.extend(incoming_vllm_block_ids)

        load_ucm_block_ids: list[bytes] = []
        load_vllm_block_ids: list[int] = []
        load_group_ids: list[int] = []
        dump_ucm_block_ids: list[bytes] = []
        dump_vllm_block_ids: list[int] = []
        dump_group_ids: list[int] = []

        external_hit_lcm_blocks = (
            req_meta.total_hit_block_num - req_meta.hbm_hit_block_num
        )
        hbm_hit_tokens = req_meta.hbm_hit_block_num * lcm_block_size
        # The load plan is always built before the first forward advances
        # ``token_processed``, so it still equals the (possibly sub-block)
        # hit length here.
        total_hit_tokens = req_meta.token_processed

        if need_load and external_hit_lcm_blocks > 0:
            # Pass 1: full-attention blocks first (for MLA rank-0-only dump)
            for gid, group in enumerate(groups_by_id):
                if not group.is_full_attention:
                    continue
                load_tok_start = hbm_hit_tokens
                load_tok_end = total_hit_tokens
                start_blk = load_tok_start // group.block_size
                end_blk = math.ceil(load_tok_end / group.block_size)
                if start_blk >= end_blk:
                    continue
                load_keys = list(req_meta.group_ucm_block_ids[gid][start_blk:end_blk])
                load_blocks = list(
                    req_meta.group_vllm_block_ids[gid][start_blk:end_blk]
                )
                selected_key = req_meta.group_load_keys.get(gid)
                tail_index = load_tok_end // group.block_size
                if (
                    selected_key is not None
                    and start_blk <= tail_index < end_blk
                    and load_blocks
                ):
                    key_index = tail_index - start_blk
                    if key_index < len(load_keys):
                        load_keys[key_index] = selected_key
                    elif key_index == len(load_keys):
                        load_keys.append(selected_key)
                extend_non_null(
                    load_ucm_block_ids,
                    load_vllm_block_ids,
                    load_group_ids,
                    load_keys,
                    load_blocks,
                    gid,
                )
            load_full_attn_count = len(load_ucm_block_ids) if self.is_mla else 0
            # Pass 2: mamba and PLE state blocks
            for gid, group in enumerate(groups_by_id):
                if not group.is_state_hash:
                    continue
                self._append_mamba_align_state_block(
                    load_ucm_block_ids,
                    load_vllm_block_ids,
                    load_group_ids,
                    req_meta,
                    request_id,
                    gid,
                    total_hit_tokens,
                    "load",
                    num_scheduled_tokens=new_tokens,
                )
        else:
            load_full_attn_count = 0

        if not need_dump:
            dump_full_attn_count = 0
        elif self.use_decode_offload and req_meta.request is not None:
            request = req_meta.request
            total_req_tokens = len(request.all_token_ids)
            if any(
                (group.is_full_attention or group.is_state_hash)
                and total_req_tokens
                >= (len(req_meta.group_ucm_block_ids[gid]) + 1) * group.block_size
                for gid, group in enumerate(groups_by_id)
            ):
                try:
                    new_group_hashes = self.group_manager.compute_all_group_block_ids(
                        request, req_meta.group_ucm_block_ids
                    )
                    for gid, new_hashes in enumerate(new_group_hashes):
                        req_meta.group_ucm_block_ids[gid].extend(new_hashes)
                except Exception as e:
                    logger.error(
                        f"request {request.request_id} hash error, stop "
                        f"offloading its decode blocks. {type(e).__name__}: {e}"
                    )
                    req_meta.request = None

            # Sync with vLLM's num_computed_tokens so speculative-decode / MTP
            # rejections do not leave token_processed or LCM boundaries drifted.
            if computed_tokens is None:
                computed_tokens = getattr(request, "num_computed_tokens", None)
            prev_processed = (
                req_meta.token_processed if computed_tokens is None else computed_tokens
            )
            new_processed = prev_processed + new_tokens
            if len(req_meta.group_next_dump_block) != num_groups:
                req_meta.group_next_dump_block = [
                    prev_processed // group.block_size for group in groups_by_id
                ]

            # Pass 1: full-attention blocks first. A block is dumped once it is
            # both computed and hashed (async scheduling may lag hashing by one step).
            for gid, group in enumerate(groups_by_id):
                if not group.is_full_attention:
                    continue
                start_blk = req_meta.group_next_dump_block[gid]
                end_blk = min(
                    new_processed // group.block_size,
                    len(req_meta.group_ucm_block_ids[gid]),
                )
                if start_blk >= end_blk:
                    continue
                extend_non_null(
                    dump_ucm_block_ids,
                    dump_vllm_block_ids,
                    dump_group_ids,
                    req_meta.group_ucm_block_ids[gid][start_blk:end_blk],
                    req_meta.group_vllm_block_ids[gid][start_blk:end_blk],
                    gid,
                )
                req_meta.group_next_dump_block[gid] = end_blk
            if prev_processed < req_meta.num_token_ids:
                self._append_partial_tail_attention_dump(
                    dump_ucm_block_ids,
                    dump_vllm_block_ids,
                    dump_group_ids,
                    req_meta,
                    prev_processed,
                    min(new_processed, req_meta.num_token_ids),
                )
            dump_full_attn_count = len(dump_ucm_block_ids) if self.is_mla else 0

            # Pass 2: Mamba and PLE state at an LCM boundary. With async
            # scheduling the token hash may arrive one step after crossing,
            # while MambaManager still keeps the boundary block alive. On
            # vLLM >= 0.35 (engine_keeps_decode_state=True), decode Mamba
            # boundaries are deferred to request_finished_all_groups; on older
            # vLLM (incl. v0.34 where retention_interval=0 suppresses decode
            # boundary_state_offloads), dump each crossed decode boundary now.
            crossed_boundary = (
                (new_processed // lcm_block_size) * lcm_block_size
                if lcm_block_size > 0
                else 0
            )
            if crossed_boundary > prev_processed:
                req_meta.pending_state_boundary = crossed_boundary
            state_boundary = req_meta.pending_state_boundary
            if state_boundary > 0:
                if state_boundary > new_processed:
                    req_meta.pending_state_boundary = 0
                elif (
                    new_processed == state_boundary or prev_processed >= state_boundary
                ):
                    primary = self.group_manager.full_attn_groups[0]
                    hashed_tokens = (
                        len(req_meta.group_ucm_block_ids[primary.group_id])
                        * primary.block_size
                    )
                    if hashed_tokens >= state_boundary:
                        is_decode_boundary = state_boundary > req_meta.num_token_ids
                        engine_keeps_decode = getattr(
                            self, "_engine_keeps_decode_state", False
                        )
                        for gid, group in enumerate(groups_by_id):
                            if not group.is_state_hash:
                                continue
                            if (
                                use_boundary_state_offloads
                                and group.is_mamba_align
                                and not is_decode_boundary
                            ):
                                continue
                            if (
                                engine_keeps_decode
                                and group.is_mamba_align
                                and is_decode_boundary
                            ):
                                continue
                            min_dumped = max(
                                req_meta.last_dumped_state_boundary.get(gid, 0),
                                req_meta.total_hit_block_num * lcm_block_size,
                            )
                            if state_boundary <= min_dumped:
                                continue
                            before_len = len(dump_ucm_block_ids)
                            self._append_mamba_align_state_block(
                                dump_ucm_block_ids,
                                dump_vllm_block_ids,
                                dump_group_ids,
                                req_meta,
                                request_id,
                                gid,
                                state_boundary,
                                "dump",
                            )
                            if len(dump_ucm_block_ids) > before_len:
                                req_meta.last_dumped_state_boundary[gid] = (
                                    state_boundary
                                )
                        req_meta.next_dump_block = max(
                            req_meta.next_dump_block, state_boundary // lcm_block_size
                        )
                        req_meta.pending_state_boundary = 0
                    elif prev_processed > state_boundary:
                        req_meta.pending_state_boundary = 0
            req_meta.token_processed = new_processed
        elif req_meta.token_processed < req_meta.num_token_ids:
            dump_tok_start = req_meta.token_processed
            dump_tok_end = min(
                req_meta.token_processed + new_tokens, req_meta.num_token_ids
            )
            first_lcm_b = (dump_tok_start // lcm_block_size + 1) * lcm_block_size
            last_lcm_b = (dump_tok_end // lcm_block_size) * lcm_block_size

            # Pass 1: full-attention blocks first
            for gid, group in enumerate(groups_by_id):
                if not group.is_full_attention:
                    continue
                start_blk = dump_tok_start // group.block_size
                end_blk = dump_tok_end // group.block_size
                if start_blk >= end_blk:
                    continue
                extend_non_null(
                    dump_ucm_block_ids,
                    dump_vllm_block_ids,
                    dump_group_ids,
                    req_meta.group_ucm_block_ids[gid][start_blk:end_blk],
                    req_meta.group_vllm_block_ids[gid][start_blk:end_blk],
                    gid,
                )
            self._append_partial_tail_attention_dump(
                dump_ucm_block_ids,
                dump_vllm_block_ids,
                dump_group_ids,
                req_meta,
                dump_tok_start,
                dump_tok_end,
            )
            dump_full_attn_count = len(dump_ucm_block_ids) if self.is_mla else 0
            # The state at last_lcm_b is the running state only when this step
            # ends exactly on an LCM boundary. Engine boundary_state_offloads
            # cover just the retained replay boundaries, so mamba-align groups
            # are dumped here too, except where the engine offers the boundary.
            if dump_tok_end == last_lcm_b and last_lcm_b >= first_lcm_b:
                for gid, group in enumerate(groups_by_id):
                    if not group.is_state_hash:
                        continue
                    if last_lcm_b <= req_meta.last_dumped_state_boundary.get(gid, 0):
                        continue
                    if (gid, last_lcm_b) in engine_offered_boundaries:
                        continue  # the engine's own checkpoint block wins
                    before_len = len(dump_ucm_block_ids)
                    self._append_mamba_align_state_block(
                        dump_ucm_block_ids,
                        dump_vllm_block_ids,
                        dump_group_ids,
                        req_meta,
                        request_id,
                        gid,
                        last_lcm_b,
                        "dump",
                    )
                    if len(dump_ucm_block_ids) > before_len:
                        req_meta.last_dumped_state_boundary[gid] = max(
                            req_meta.last_dumped_state_boundary.get(gid, 0),
                            last_lcm_b,
                        )
            req_meta.token_processed += new_tokens
        else:
            dump_full_attn_count = 0
            req_meta.token_processed += new_tokens

        return HLARequestDispatchMeta(
            load_block_ids=(load_ucm_block_ids, load_vllm_block_ids),
            dump_block_ids=(dump_ucm_block_ids, dump_vllm_block_ids),
            load_full_attn_count=load_full_attn_count,
            dump_full_attn_count=dump_full_attn_count,
            load_group_ids=load_group_ids,
            dump_group_ids=dump_group_ids,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.group_manager is not None
        num_groups = self.group_manager.num_groups
        empty_per_group: tuple[list[int], ...] = tuple([] for _ in range(num_groups))

        requests_dispatch_meta: dict[str, HLARequestDispatchMeta] = {}
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        boundary_offloads = getattr(block_state, "boundary_state_offloads", None)
        resolve_block_ids = getattr(block_state, "resolve_block_ids", None)
        use_boundary_state_offloads = boundary_offloads is not None
        self._use_boundary_state_offloads = use_boundary_state_offloads
        offered_boundaries = {
            req_id: frozenset((gid, boundary) for gid, _block_id, boundary in offers)
            for req_id, offers in (boundary_offloads or {}).items()
        }
        dumped_before_step: dict[str, dict[int, int]] = {}

        preempted_req_ids, resumed_req_ids = self._record_meta_preemptions(
            scheduler_output
        )
        use_decode_offload = getattr(self, "use_decode_offload", False)
        engine_keeps_decode = getattr(self, "_engine_keeps_decode_state", False)

        for request in scheduler_output.scheduled_new_reqs:
            request_id = request.req_id
            resumed_req_ids.discard(request_id)
            req_meta = self.requests_meta.get(request_id)
            if req_meta is None:
                continue
            assert isinstance(req_meta, HLARequestMeta)
            engine_hit_tokens = getattr(
                request, "num_computed_tokens", req_meta.token_processed
            )
            self._reconcile_retained_hbm_partial_hit(req_meta, engine_hit_tokens)
            dumped_before_step[request_id] = dict(req_meta.last_dumped_state_boundary)
            dispatch = self._generate_hla_dispatch_meta(
                req_meta,
                scheduler_output.num_scheduled_tokens[request_id],
                request.block_ids,
                need_load=request_id not in self._async_load_req_ids,
                request_id=request_id,
                incoming_block_ids_are_full=True,
                use_boundary_state_offloads=use_boundary_state_offloads,
                engine_offered_boundaries=offered_boundaries.get(
                    request_id, frozenset()
                ),
                computed_tokens=getattr(request, "num_computed_tokens", None),
            )
            if (
                not use_decode_offload
                or dispatch.load_block_ids[0]
                or dispatch.dump_block_ids[0]
            ):
                requests_dispatch_meta[request_id] = dispatch

        pending_final = getattr(self, "_pending_final_dump_dispatches", None)
        defer_fa_decode_dumps = self._should_defer_decode_dump(pending_final) and (
            engine_keeps_decode or not boundary_offloads
        )
        has_non_mamba_state = any(
            not g.is_mamba_align
            for g in getattr(self.group_manager, "state_groups", ())
        )
        groups_by_id = self.group_manager.groups_by_id
        full_attn_groups = getattr(self.group_manager, "full_attn_groups", None)
        if full_attn_groups is None:
            full_attn_groups = [g for g in groups_by_id if g.is_full_attention]
        lcm_block_size = getattr(self.group_manager, "lcm_block_size", 0)
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for (
            request_id,
            resumed_from_preemption,
            raw_new_block_ids,
            computed,
        ) in _iter_cached_reqs(scheduler_output.scheduled_cached_reqs, resumed_req_ids):
            req_meta = self.requests_meta.get(request_id)
            if req_meta is None:
                continue
            assert isinstance(req_meta, HLARequestMeta)
            new_tokens = num_scheduled_tokens[request_id]
            incoming_block_ids_are_full = resumed_from_preemption
            if not resumed_from_preemption:
                if raw_new_block_ids is not None:
                    for gid in range(num_groups):
                        incoming = (
                            raw_new_block_ids[gid]
                            if gid < len(raw_new_block_ids)
                            else None
                        )
                        if not incoming:
                            continue
                        existing = req_meta.group_vllm_block_ids[gid]
                        suffix_len = len(incoming)
                        if all(block_id == 0 for block_id in incoming) or existing[
                            -suffix_len:
                        ] != list(incoming):
                            existing.extend(incoming)
                new_block_ids = empty_per_group
                if not use_decode_offload:
                    if req_meta.token_processed >= req_meta.num_token_ids:
                        req_meta.token_processed += new_tokens
                        continue
                elif req_meta.request is not None:
                    computed_start = (
                        computed
                        if computed is not None
                        else getattr(req_meta.request, "num_computed_tokens", None)
                    )
                    if computed_start is None:
                        computed_start = req_meta.token_processed
                    computed_end = computed_start + new_tokens
                    is_prefill_chunk = computed_start < req_meta.num_token_ids
                    need_state_steps = (
                        (not engine_keeps_decode)
                        or has_non_mamba_state
                        or (is_prefill_chunk and not use_boundary_state_offloads)
                    )
                    has_state_work = need_state_steps and (
                        req_meta.pending_state_boundary > 0
                        or (
                            lcm_block_size > 0
                            and computed_end // lcm_block_size
                            > computed_start // lcm_block_size
                        )
                    )
                    has_partial_prompt_tail = (
                        getattr(self.group_manager, "enable_partial", False)
                        and is_prefill_chunk
                        and min(computed_end, req_meta.num_token_ids)
                        % self.group_manager.prefix_match_unit
                        == 0
                    )
                    if not has_state_work and not has_partial_prompt_tail:
                        next_dump_blocks = req_meta.group_next_dump_block
                        if (
                            defer_fa_decode_dumps
                            and not is_prefill_chunk
                            and len(next_dump_blocks) == num_groups
                        ):
                            req_meta.token_processed = computed_end
                            continue
                        total_req_tokens = len(req_meta.request.all_token_ids)
                        if len(next_dump_blocks) == num_groups and not any(
                            total_req_tokens
                            >= (len(req_meta.group_ucm_block_ids[g.group_id]) + 1)
                            * g.block_size
                            or min(
                                computed_end // g.block_size,
                                len(req_meta.group_ucm_block_ids[g.group_id]),
                            )
                            > next_dump_blocks[g.group_id]
                            for g in full_attn_groups
                        ):
                            req_meta.token_processed = computed_end
                            continue
                    if has_state_work and resolve_block_ids is not None:
                        resolved = resolve_block_ids(request_id)
                        if resolved is not None and len(resolved) == num_groups:
                            new_block_ids = resolved
                            incoming_block_ids_are_full = True
            else:
                new_block_ids = (
                    empty_per_group if raw_new_block_ids is None else raw_new_block_ids
                )
            dumped_before_step[request_id] = dict(req_meta.last_dumped_state_boundary)
            dispatch = self._generate_hla_dispatch_meta(
                req_meta,
                new_tokens,
                new_block_ids,
                resumed_from_preemption and request_id not in self._async_load_req_ids,
                request_id=request_id,
                incoming_block_ids_are_full=incoming_block_ids_are_full,
                use_boundary_state_offloads=use_boundary_state_offloads,
                engine_offered_boundaries=offered_boundaries.get(
                    request_id, frozenset()
                ),
                computed_tokens=computed,
            )
            if (
                not use_decode_offload
                or dispatch.load_block_ids[0]
                or dispatch.dump_block_ids[0]
            ):
                requests_dispatch_meta[request_id] = dispatch

        requests_dispatch_meta.update(self._pending_async_load_dispatches)
        self._pending_async_load_dispatches = {}

        final_req_ids: set[str] = set()
        if pending_final:
            for req_id, dispatch in pending_final.items():
                final_req_ids.add(req_id)
                requests_dispatch_meta.setdefault(req_id, dispatch)
            pending_final.clear()

        finished_req_ids = scheduler_output.finished_req_ids
        for request_id, offloads in (boundary_offloads or {}).items():
            req_meta = self.requests_meta.get(request_id)
            if req_meta is None:
                continue
            # Dedup against the watermark from before this step: the per-step
            # dump may have raised it for a larger boundary, which must not
            # swallow a smaller offer from the same step.
            prev_dumped = dumped_before_step.get(
                request_id, req_meta.last_dumped_state_boundary
            )
            # Multiple offers for one prefix share a Store key. Use the last
            # snapshot and preserve the full-attention prefix of the dump list.
            checkpoints = {
                (gid, boundary): block_id
                for gid, block_id, boundary in offloads
                if block_id > 0 and 0 <= gid < num_groups
            }
            for (gid, boundary), block_id in checkpoints.items():
                group = self.group_manager.groups_by_id[gid]
                # Mamba-align and PLE key their boundary state the same way,
                # and the engine offers both through boundary_state_offloads.
                if not group.is_state_hash or (
                    not self.use_decode_offload and boundary > req_meta.num_token_ids
                ):
                    continue
                if (
                    lcm_block_size > 0
                    and boundary % lcm_block_size == 0
                    and boundary <= prev_dumped.get(gid, 0)
                ):
                    continue
                if boundary % self.group_manager.lcm_block_size != 0:
                    key = self.group_manager.compute_mamba_align_state_hash_at_boundary(
                        group,
                        boundary,
                        req_meta.group_ucm_block_ids,
                        req_meta.group_partial_block_ids,
                    )
                else:
                    key = self.group_manager.compute_mamba_align_state_hash(
                        group, boundary, req_meta.group_ucm_block_ids
                    )
                if key is None:
                    continue
                if request_id not in requests_dispatch_meta:
                    requests_dispatch_meta[request_id] = HLARequestDispatchMeta(
                        load_block_ids=([], []), dump_block_ids=([], [])
                    )
                dispatch = requests_dispatch_meta[request_id]
                dump_keys, dump_blocks = dispatch.dump_block_ids
                if any(
                    existing_key == key and existing_gid == gid
                    for existing_key, existing_gid in zip(
                        dump_keys, dispatch.dump_group_ids
                    )
                ):
                    continue
                dump_keys.append(key)
                dump_blocks.append(block_id)
                dispatch.dump_group_ids.append(gid)
                if lcm_block_size > 0 and boundary % lcm_block_size == 0:
                    req_meta.last_dumped_state_boundary[gid] = max(
                        req_meta.last_dumped_state_boundary.get(gid, 0), boundary
                    )

        for request_id in finished_req_ids:
            self._retire_finished_req_id(request_id, resumed_req_ids)
            self._stage_id_cache.pop(request_id, None)

        self._async_dump_req_ids.update(
            request_id
            for request_id, dispatch in requests_dispatch_meta.items()
            if request_id not in finished_req_ids
            and request_id not in final_req_ids
            and dispatch.dump_block_ids[0]
        )

        state_block_ids = [
            vllm_block_id
            for dispatch in requests_dispatch_meta.values()
            for vllm_block_id, gid in zip(
                dispatch.dump_block_ids[1], dispatch.dump_group_ids
            )
            if groups_by_id[gid].is_state_hash
        ]
        self._update_decode_dump_cooldown(
            defer_fa_decode_dumps,
            not state_block_ids
            and any(
                dispatch.dump_block_ids[0]
                for dispatch in requests_dispatch_meta.values()
            ),
        )

        dump_batch_id = (
            self._pin_dump_blocks(state_block_ids) if state_block_ids else None
        )

        step_id = self._begin_step_dump_keys()
        for request_id, dispatch in requests_dispatch_meta.items():
            if self._should_record_step_dump_keys(request_id, dispatch):
                self._record_step_dump_keys(
                    request_id,
                    dispatch.dump_block_ids[0],
                    getattr(dispatch, "dump_full_attn_count", 0),
                    getattr(dispatch, "dump_group_ids", []),
                )

        return UCMConnectorMetadata(
            requests_dispatch_meta,
            preempted_req_ids,
            dump_batch_id=dump_batch_id,
            step_id=step_id,
        )

    def _scope_blocks(self, ucm_ids, vllm_ids, group_ids, full_attn_count, is_dump):
        """Rank-scope block IDs for dump or load, after the PP stage mapping.

        Returns this stage's TP0 hashes for rank-consistency reporting, the
        rank-scoped Store keys, and their vLLM block/group IDs. Under PP,
        keeping both sides in the stage's TP0 namespace lets the Scheduler
        filter a missing block reported by any rank of that stage.

        Only the Store keys carry the dcp shard. Rank consistency keeps the
        pre-shard stage ids: the Scheduler looks up dcp rank 0's keys, so a
        shard missing on any dcp rank has to mark the logical block, or the
        next lookup hits it again and reloads the missing shard.

        Under PCP, dumps and loads alike delegate to ``_scope_blocks_pcp``:
        the state keys carry this rank's pcp namespace, which the TP-only
        scoping cannot derive.
        """
        if self._stage_hasher is None:
            stage_ids = ucm_ids
        else:
            stage_ids = [self._stage_hasher(block_id) for block_id in ucm_ids]
        if getattr(self, "pcp_world_size", 1) > 1:
            scope = self._scope_blocks_pcp
        else:
            scope = self._scope_blocks_tp
        dcp_ids = self._scope_blocks_dcp(stage_ids, group_ids)
        context_ids, scoped, scoped_vllm, scoped_groups = scope(
            dcp_ids, vllm_ids, group_ids, full_attn_count, is_dump
        )
        if dcp_ids is not stage_ids:
            # The scoping slices both id lists identically, so one more pass
            # over the pre-shard ids gives the matching context ids.
            context_ids = scope(
                stage_ids, vllm_ids, group_ids, full_attn_count, is_dump
            )[0]
        return context_ids, scoped, scoped_vllm, scoped_groups

    def _scope_blocks_dcp(
        self, stage_ids: list[bytes], group_ids: list[int]
    ) -> list[bytes]:
        """Re-key full-attention entries into this rank's dcp namespace.

        The scheduler's key is dcp rank 0's key; every other dcp rank derives
        its own from it, so one logical block has one file per dcp rank. State
        entries are not sharded by DCP and keep the TP/PCP keys.
        """
        hasher = getattr(self, "_dcp_shard_hasher", None)
        if hasher is None:
            return stage_ids
        if len(group_ids) != len(stage_ids):
            raise RuntimeError(
                "DCP scoping needs one group id per block id: "
                f"blocks={len(stage_ids)}, groups={len(group_ids)}"
            )
        state_ids = getattr(self, "_state_group_ids", None) or set()
        return [
            block_id if gid in state_ids else hasher(block_id)
            for block_id, gid in zip(stage_ids, group_ids)
        ]

    def _scope_blocks_tp(self, ucm_ids, vllm_ids, group_ids, full_attn_count, is_dump):
        """Rank-scope block IDs by TP rank.

        MLA latent is TP-replicated under the shared rank-0 hash, so for
        dumps each rank writes a proportional contiguous slice of the MLA
        blocks; KDA state is per-rank sharded (rank0 shared / non-rank0
        per-rank hashing). Loads are unchanged: every rank reads all of its
        MLA blocks plus its own KDA blocks.
        """
        is_rank0 = self.tp_rank % self.tp_size == 0
        if not self.is_mla:
            scoped = ucm_ids if is_rank0 else [self.request_hasher(b) for b in ucm_ids]
            return ucm_ids, scoped, vllm_ids, group_ids

        n = int(full_attn_count) if full_attn_count else 0
        mla_ucm, kda_ucm = ucm_ids[:n], ucm_ids[n:]
        mla_vllm, kda_vllm = vllm_ids[:n], vllm_ids[n:]
        mla_groups, kda_groups = group_ids[:n], group_ids[n:]
        # MLA: shared hash for all ranks; KDA: rank0 shared, non-rank0 per-rank hash
        if is_rank0:
            kda_scoped = kda_ucm
        else:
            kda_scoped = [self.request_hasher(b) for b in kda_ucm]
        if is_dump and n:
            # Spread the replicated MLA dump across the ranks that hold
            # identical bytes; slices are disjoint and their union is the
            # whole MLA block list. DCP borrows TP ranks, so those replicas
            # are the TP ranks of one dcp position, not every TP rank.
            dcp = getattr(self, "dcp_world_size", 1)
            replica = self.tp_rank % self.tp_size // dcp
            replica_count = self.tp_size // dcp
            if replica_count > 1:
                start = n * replica // replica_count
                end = n * (replica + 1) // replica_count
                mla_ucm = mla_ucm[start:end]
                mla_vllm = mla_vllm[start:end]
                mla_groups = mla_groups[start:end]
        return (
            mla_ucm + kda_ucm,
            mla_ucm + kda_scoped,
            mla_vllm + kda_vllm,
            mla_groups + kda_groups,
        )

    def _pcp_scope_state_ids(self, tp_scoped: list[bytes]) -> list[bytes]:
        """Re-key TP-scoped state ids into this rank's pcp namespace.

        PCP rank 0 keeps the TP key: it is the key the scheduler looks up to
        decide a hit. Every other pcp rank owns a section of its own, so it
        hashes on top of the TP key and reads or writes the whole section
        there, dump and load alike.
        """
        if getattr(self, "pcp_rank", 0) == 0:
            return tp_scoped
        shard_hasher = getattr(self, "_pcp_shard_hasher", None)
        if shard_hasher is None:
            raise RuntimeError(
                "PCP state scoping requires _pcp_shard_hasher on pcp ranks above 0"
            )
        return [shard_hasher(block_id) for block_id in tp_scoped]

    def _scope_blocks_pcp(self, ucm_ids, vllm_ids, group_ids, full_attn_count, is_dump):
        """Rank-scope block IDs under PCP (entered from ``_scope_blocks``).

        PCP replicates the gathered full-attention caches across ranks, so
        their keys and loads match the non-CP path and only dump
        responsibility changes: replicated content spreads across the PCP
        axis (MLA over the ``tp_size * pcp_world_size`` grid; non-MLA full
        attention over each TP position's PCP ranks).

        State entries are never sliced. Every rank stores its full section
        under its own (tp, pcp) namespace, dump and load alike -- correct
        whether the engine head-shards the state over the TP x PCP grid or
        replicates it. The namespace stacks on the TP key, which is the
        scheduler's own id at TP=1: pcp rank 0 keeps it, the other pcp ranks
        hash on top of it.

        Under DCP the full-attention entries already carry this rank's dcp
        shard key, so their only replicas are the TP ranks of one dcp
        position (DCP == PCP) or none (DCP == tp_size * pcp_world_size).
        State entries are not dcp-sharded.
        """
        pcp_world_size = getattr(self, "pcp_world_size", 1)
        pcp_rank = getattr(self, "pcp_rank", 0)
        dcp_world_size = getattr(self, "dcp_world_size", 1)
        is_rank0 = self.tp_rank % self.tp_size == 0
        # TP does not change the policy: every cache is per-TP namespaced (at
        # TP=1 that is the scheduler's own ids), full attention is
        # PCP-replicated, and state is sharded over the TP x PCP grid.
        if not self.is_mla:
            # Full attention is PCP-replicated, so dumps spread it across
            # this TP position's PCP ranks (DCP shards it first, which leaves
            # one writer per key). State keeps a full section per rank under
            # its own (tp, pcp) namespace, dump and load alike.
            if len(group_ids) != len(ucm_ids):
                raise RuntimeError(
                    "PCP state scoping needs one group id per block id: "
                    f"blocks={len(ucm_ids)}, groups={len(group_ids)}"
                )
            state_ids = getattr(self, "_state_group_ids", None) or set()
            tp_scoped = (
                ucm_ids if is_rank0 else [self.request_hasher(b) for b in ucm_ids]
            )
            fa_index = [i for i, gid in enumerate(group_ids) if gid not in state_ids]
            st_index = [i for i, gid in enumerate(group_ids) if gid in state_ids]
            if is_dump and dcp_world_size == 1:
                count = len(fa_index)
                start = count * pcp_rank // pcp_world_size
                end = count * (pcp_rank + 1) // pcp_world_size
                fa_index = fa_index[start:end]
            st_scoped = self._pcp_scope_state_ids([tp_scoped[i] for i in st_index])
            return (
                [ucm_ids[i] for i in fa_index] + [ucm_ids[i] for i in st_index],
                [tp_scoped[i] for i in fa_index] + st_scoped,
                [vllm_ids[i] for i in fa_index] + [vllm_ids[i] for i in st_index],
                [group_ids[i] for i in fa_index] + [group_ids[i] for i in st_index],
            )
        n = int(full_attn_count) if full_attn_count else 0
        mla_ucm, kda_ucm = ucm_ids[:n], ucm_ids[n:]
        mla_vllm, kda_vllm = vllm_ids[:n], vllm_ids[n:]
        mla_groups, kda_groups = group_ids[:n], group_ids[n:]
        # KDA is sharded over the TP x PCP grid, so every rank owns a distinct
        # section. It takes its own (tp, pcp) namespace and is never sliced:
        # dump and load scope identically.
        if is_rank0:
            kda_tp_scoped = kda_ucm
        else:
            kda_tp_scoped = [self.request_hasher(b) for b in kda_ucm]
        kda_scoped = self._pcp_scope_state_ids(kda_tp_scoped)
        if is_dump and n:
            # Spread the replicated MLA dump over the ranks that hold the same
            # latent content; slices are disjoint and their union is the whole
            # MLA block list. Without DCP that is the tp x pcp grid. With
            # DCP == PCP one dcp position is replicated across the TP ranks
            # only; with DCP == tp * pcp every rank is its own dcp position.
            if dcp_world_size == 1:
                grid = self.tp_size * pcp_world_size
                rank = pcp_rank * self.tp_size + self.tp_rank % self.tp_size
            elif dcp_world_size == pcp_world_size:
                grid = self.tp_size
                rank = self.tp_rank % self.tp_size
            else:
                grid = 1
                rank = 0
            start = n * rank // grid
            end = n * (rank + 1) // grid
            mla_ucm = mla_ucm[start:end]
            mla_vllm = mla_vllm[start:end]
            mla_groups = mla_groups[start:end]
        return (
            mla_ucm + kda_ucm,
            mla_ucm + kda_scoped,
            mla_vllm + kda_vllm,
            mla_groups + kda_groups,
        )

    def _create_store(
        self,
        kv_cache_layout: Optional[KVCacheLayout],
        cpu_affinity_cores: Optional[list[int]] = None,
        tensor_size_list_override: Optional[list[int]] = None,
        shard_size_override: Optional[int] = None,
        block_size_override: Optional[int] = None,
        unique_id_suffix: str = "",
    ) -> UcmKVStoreBaseV1:
        if len(self.connector_configs) != 1:
            raise RuntimeError(
                f"Expected exactly one connector config, "
                f"but got {len(self.connector_configs)}: "
                f"{self.connector_configs}"
            )

        name = self.connector_configs[0]["ucm_connector_name"]
        module_path = self.connector_configs[0].get("ucm_connector_module_path", None)
        config = copy.deepcopy(self.connector_configs[0]["ucm_connector_config"])
        config.setdefault("share_buffer_enable", self.is_mla)
        config["local_rank_size"] = self._get_world_size()
        config["unique_id"] = f"{self.unique_id}{unique_id_suffix}"
        self._configure_numa_placement(config)
        config["device_id"] = (
            self.device_id if self._role == KVConnectorRole.WORKER else -1
        )
        if self._role == KVConnectorRole.WORKER and getattr(self, "_is_pp", False):
            self._configure_host_cache_for_stage(config)
        else:
            self._set_default_shm_buffer_capacity(config)
        if "storage_backends" in config:
            backends = [path for path in config["storage_backends"].split(":")]
            config["storage_backends"] = backends
        if self._role == KVConnectorRole.WORKER:
            tensor_size_list = _normalize_tensor_size_list(
                tensor_size_list_override
                if tensor_size_list_override is not None
                else kv_cache_layout.tensor_size_list
            )
            config["tensor_size_list"] = tensor_size_list * self.blocks_per_chunk
            shard_size = (
                shard_size_override
                if shard_size_override is not None
                else kv_cache_layout.shard_size
            )
            block_size = (
                block_size_override
                if block_size_override is not None
                else kv_cache_layout.block_size
            )
            config["shard_size"] = shard_size * self.blocks_per_chunk
            config["block_size"] = block_size * self.blocks_per_chunk
            gc_block_size = config["block_size"]
            if uses_packed_hla_layout(self._kv_cache_config):
                config["shard_size"], config["block_size"] = _get_store_io_sizes(
                    config["shard_size"], config["block_size"]
                )
                gc_block_size = _get_store_gc_block_size(
                    str(config.get("store_pipeline", "")),
                    config["tensor_size_list"],
                    config["shard_size"],
                    config["block_size"],
                )
            self._store_block_size = gc_block_size
            if not getattr(self, "_is_pp", False):
                self._publish_block_size(gc_block_size)
            buffer_addrs = kv_cache_layout.base_ptrs.reshape(-1).tolist()
            buffer_sizes = kv_cache_layout.buffer_sizes.reshape(-1).tolist()
            gpu_kv_buffer_set = set()
            gpu_kv_buffer_addrs = []
            gpu_kv_buffer_sizes = []
            for addr, size in zip(buffer_addrs, buffer_sizes):
                # Layerwise padding is store metadata only. Never register a
                # ghost (nullptr, zero-sized) slot as a real device buffer.
                if int(addr) == 0 or int(size) == 0:
                    continue
                key = (int(addr), int(size))
                if key in gpu_kv_buffer_set:
                    continue
                gpu_kv_buffer_set.add(key)
                gpu_kv_buffer_addrs.append(key[0])
                gpu_kv_buffer_sizes.append(key[1])
            config["gpu_kv_buffer_addrs"] = gpu_kv_buffer_addrs
            config["gpu_kv_buffer_sizes"] = gpu_kv_buffer_sizes
            if cpu_affinity_cores:
                config["cpu_affinity_cores"] = list(cpu_affinity_cores)
        elif getattr(self, "_is_pp", False):
            config["block_size"] = block_size_override
            config["store_pipeline"] = "Posix"
        elif self._gc_owner:
            bs = _scheduler_read_block_size()
            if bs is None:
                config_base = self.block_size * self.element_size * self.head_size
                bs = (
                    config_base
                    * self.num_layers
                    * (1 if self.is_mla else self.num_head * 2)
                    * self.blocks_per_chunk
                )
                logger.warning(f"Falling back to manual block_size estimate: {bs}")
            config["block_size"] = bs
        config["posix_gc_enable"] = self._gc_owner
        logger.info(f"create {name} with config: {config}")
        store = UcmConnectorFactoryV1.create_connector(name, config, module_path)
        if self._role == KVConnectorRole.WORKER and kv_cache_layout is not None:
            export_kv_cache_metadata(self, "HLA", config, kv_cache_layout)
        return store

    def _configure_host_cache_for_stage(self, config: dict) -> None:
        """Give this PP stage its own host-cache domain.

        Stages share one storage directory and differ by key, but their host
        caches cannot: each stage holds a different layer set, so block sizes
        differ, and a re-partition must not reuse the buffers of the previous
        layer set. Each stage gets the budget of its local workers.
        """
        config["unique_id"] = f"{self.unique_id}_pp{self.pp_rank}"
        config["local_rank_size"] = cache_stage_rank_count(
            self._vllm_config.parallel_config, self.pp_rank
        )
        configure_cache_capacity(config)

    def _register_common(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> tuple[HybridLinearAttentionLayout, Optional[list[int]], Optional[list[int]]]:
        """Shared registration: layout, layer maps, device, affinity cores.

        Returns ``(layout, worker_cores, store_cores)``; the store itself is
        mode-specific and created by each subclass's ``register_kv_caches``.
        """
        # Block-first whole-page copy overruns the last block. CUDA BLNHC
        # copies one block_stride segment per column. NPU layer-major BLNHC
        # stores each layer's blocks contiguously and uses the same copy.
        layout_name = kv_cache_layout_name(self._kv_cache_config)
        packed_layout = uses_packed_hla_layout(self._kv_cache_config)
        if (
            layout_name.startswith("B")
            and not is_cuda_blnhc_layout(self._kv_cache_config)
            and not (packed_layout and not self.use_layerwise)
            and not is_npu_layer_major_blnhc(self._kv_cache_config)
        ):
            raise ValueError(
                f"Block-first KV cache layout '{layout_name}' is not supported"
            )
        if has_ucm_sparse() and os.getenv("VLLM_HASH_ATTENTION") == "1":
            for layer_name, value in kv_caches.items():
                kv_cache, _ = value
                self.kv_caches[layer_name] = kv_cache
        else:
            self.kv_caches = kv_caches

        launch_config = self.launch_config
        if not self.use_layerwise and (
            packed_layout or is_npu_layer_major_blnhc(self._kv_cache_config)
        ):
            # The layout defaults to layerwise even on the direct connector.
            launch_config = copy.deepcopy(self.launch_config)
            launch_config["use_layerwise"] = False
        self.kv_cache_layout = HybridLinearAttentionLayout(
            self.kv_caches, launch_config, self._vllm_config, self._kv_cache_config
        )
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        # Groups with layers on this stage; the rest sit on other stages under PP.
        self._owned_group_ids = set(layout.group_pairs)
        self.layer_name_to_id = layout.layer_name_to_id
        self.layer_ids = sorted(set(self.layer_name_to_id.values()))
        self.first_layer_id = self.layer_ids[0]

        self.layer_to_group = layout.layer_name_to_group
        self.layer_to_slot = layout.layer_name_to_slot
        # Model execution order: ascending layer index over cacheable layers.
        self.layer_order = sorted(
            layout.layer_anchors.keys(),
            key=lambda name: (layout.layer_name_to_id[name], name),
        )
        self.layer_pos = {name: pos for pos, name in enumerate(self.layer_order)}
        if not self.layer_order:
            raise RuntimeError("Hybrid per-layer layout has no cache layers.")

        self.device = create_device()
        enable_affinity = _use_ucm_connector_cpu_affinity()
        worker_cores, store_cores = (
            self.device.split_cores(self.device_id) if enable_affinity else (None, None)
        )
        return layout, worker_cores, store_cores

    def _create_store_bound(
        self,
        layout: HybridLinearAttentionLayout,
        tensor_size_list: list[int],
        shard_size: int,
        block_size: int,
        worker_cores: Optional[list[int]],
        store_cores: Optional[list[int]],
    ) -> None:
        """Create the store with the mode's geometry and bind worker cores."""
        self.store = self._create_store(
            kv_cache_layout=layout,
            cpu_affinity_cores=store_cores,
            tensor_size_list_override=tensor_size_list,
            shard_size_override=shard_size,
            block_size_override=block_size,
        )
        if worker_cores:
            try:
                os.sched_setaffinity(0, worker_cores)
                logger.info(f"[VLLM CPU Affinity] Worker bound to cores {worker_cores}")
            except Exception as e:
                logger.warning(f"Failed to bind worker: {e}")

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Direct registration: whole-block store — one shard per block.

        ``shard_size`` is the full per-block cost and ``block_size ==
        shard_size``: a single task per block covers every pair.
        """
        layout, worker_cores, store_cores = self._register_common(kv_caches)
        tensor_size_list, shard_size, block_size = layout.direct_store_config()
        self.block_data_size = shard_size
        self._create_store_bound(
            layout,
            tensor_size_list,
            shard_size,
            block_size,
            worker_cores,
            store_cores,
        )

    def _mark_load_failed(
        self,
        metadata: "UCMConnectorMetadata",
        request_id: str,
    ) -> None:
        request_meta = metadata.request_meta.get(request_id)
        if request_meta is not None:
            self._invalid_block_ids.update(request_meta.load_block_ids[1])
        self._failure_req_ids.add(request_id)
        self._dump_plan = None
        self._connector_worker_meta.mark_failed(request_id)

    def _reset_transfer_state(self) -> None:
        """Per-step reset of the worker-side load/dump transfer state."""
        self.load_tasks.clear()
        ple_load_ids = getattr(self, "_ple_load_ids", None)
        if ple_load_ids is not None:
            ple_load_ids.clear()
        self._load_bytes_by_pair.clear()
        self.request_data.clear()
        self._failure_req_ids.clear()
        self._submitted_positions.clear()
        self._waited_layers.clear()
        self.need_load = False
        self._load_bytes_total = 0
        self._load_bytes_recorded = False
        # Dump state must survive a post-forward start_load_kv: with no sync
        # loads in the step, vLLM defers start_load_kv to AFTER the forward,
        # i.e. after the save hooks already submitted dump tasks. Clearing
        # here would orphan them (finish_dump raises "still pending");
        # wait_for_save owns clearing once they complete.
        if (
            self._dump_tasks
            or self._dumped_layers
            or self._dumped_group_slots
            or self._dump_plan is not None
            or self.is_save
        ):
            logger.debug(
                "start_load_kv arrived after save hooks (post-forward "
                "load order); keeping %d in-flight dump task(s)",
                len(self._dump_tasks),
            )
            return
        self._dump_tasks.clear()
        step_dumped = getattr(self, "_step_dumped_req_ids", None)
        if step_dumped is not None:
            step_dumped.clear()
        self._step_dumped_state = False
        self._dump_plan = None
        self._dumped_layers.clear()
        self._dumped_group_slots.clear()
        self._submitted_group_slots.clear()
        self._waited_group_slots.clear()
        self.is_save = False
        self._save_bytes_total = 0

    def _keep_owned(
        self,
        context_ucm: list[bytes],
        scoped_ucm: list[bytes],
        scoped_vllm: list[int],
        scoped_groups: list[int],
    ) -> tuple[list[bytes], list[bytes], list[int], list[int]]:
        """Drop the plan entries of groups this stage does not own.

        Under PP another stage holds those layers and transfers them itself.
        Order is kept, so the shared MLA keys still come before the
        rank-scoped state keys.
        """
        owned = self._owned_group_ids
        keep = [i for i, gid in enumerate(scoped_groups) if gid in owned]
        if len(keep) == len(scoped_groups):
            return context_ucm, scoped_ucm, scoped_vllm, scoped_groups
        return (
            [context_ucm[i] for i in keep],
            [scoped_ucm[i] for i in keep],
            [scoped_vllm[i] for i in keep],
            [scoped_groups[i] for i in keep],
        )

    def _prepare_load_plan(self, metadata: "UCMConnectorMetadata") -> None:
        """Rank-scope every request's load blocks into ``request_data``."""
        for request_id, request in metadata.request_meta.items():
            if len(request.load_block_ids[0]) == 0:
                continue
            context_ucm, scoped_ucm, scoped_vllm, scoped_groups = self._scope_blocks(
                request.load_block_ids[0],
                request.load_block_ids[1],
                getattr(request, "load_group_ids", []),
                getattr(request, "load_full_attn_count", 0),
                is_dump=False,
            )
            if not scoped_ucm:
                continue
            context_ucm, scoped_ucm, scoped_vllm, scoped_groups = self._keep_owned(
                context_ucm, scoped_ucm, scoped_vllm, scoped_groups
            )
            if not scoped_ucm:
                # Nothing of this load lives on this stage.
                continue
            self.need_load = True
            self.request_data.append(
                (
                    request_id,
                    context_ucm,
                    scoped_ucm,
                    scoped_vllm,
                    scoped_groups,
                )
            )

    def _ensure_dump_plan(self, *, target_req_ids: Optional[set[str]] = None):
        """Lazily collect rank-scoped dump blocks for the current batch."""
        scoped = target_req_ids is not None
        if not scoped and self._dump_plan is not None:
            return self._dump_plan
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        scoped_ucm_ids: list[bytes] = []
        scoped_vllm_ids: list[int] = []
        scoped_group_ids: list[int] = []
        dump_request_ids: set[str] = set()
        block_ids_by_request: dict[str, set[bytes]] = {}
        failed_reqs = getattr(self, "_failure_req_ids", ())
        flushed = getattr(self, "_flushed_final_dump_req_ids", ())
        for request_id, request in metadata.request_meta.items():
            if (
                request_id in failed_reqs
                or len(request.dump_block_ids[0]) == 0
                or (
                    request_id not in target_req_ids
                    if scoped
                    else request_id in flushed
                )
            ):
                continue
            dump_request_ids.add(request_id)
            n = getattr(request, "dump_full_attn_count", 0)
            context_ucm, s_ucm, s_vllm, s_groups = self._scope_blocks(
                request.dump_block_ids[0],
                request.dump_block_ids[1],
                getattr(request, "dump_group_ids", []),
                n,
                is_dump=True,
            )
            context_ucm, s_ucm, s_vllm, s_groups = self._keep_owned(
                context_ucm, s_ucm, s_vllm, s_groups
            )
            if not s_ucm:
                continue
            block_ids_by_request[request_id] = set(context_ucm)
            scoped_ucm_ids.extend(s_ucm)
            scoped_vllm_ids.extend(s_vllm)
            scoped_group_ids.extend(s_groups)
        plan = (
            scoped_ucm_ids,
            scoped_vllm_ids,
            scoped_group_ids,
            dump_request_ids,
            block_ids_by_request,
        )
        if not scoped:
            self._dump_plan = plan
        return plan

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Submit whole-block loads described by the scheduler."""
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        self._reset_transfer_state()
        if not metadata.request_meta:
            return
        self._prepare_load_plan(metadata)

        # The direct scheduler emits load-only metadata for async requests.
        if any(request.load_async for request in metadata.request_meta.values()):
            self._start_load_kv_async(forward_context, **kwargs)
            return

        if not self.need_load or not self.layer_order:
            return

        # Ensure do_mamba_copy_block (preprocess_mamba, compute stream) has
        # completed before load DMA (store stream) can overwrite the state
        # it copies.
        self.device.synchronize()
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        load_start_time = time.perf_counter() * 1000
        num_loaded_block = 0
        request_tasks: list[tuple[str, Task, int]] = []
        for (
            request_id,
            unscoped_ucm,
            scoped_ucm,
            scoped_vllm,
            scoped_groups,
        ) in self.request_data:
            if request_id in self._failure_req_ids:
                continue
            # _keep_owned may have dropped groups, so recount from the plan.
            mla_count = 0
            if self.is_mla:
                while (
                    mla_count < len(scoped_groups)
                    and scoped_groups[mla_count] not in self._state_group_ids
                ):
                    mla_count += 1
            # Load metadata puts shared MLA keys before rank-scoped state keys.
            # A task with private keys cannot assign fills to other ranks. DCP
            # re-keys full attention per dcp rank, so those keys are private
            # too and every rank must fill its own shard.
            for start, end, distribute_load in (
                (0, mla_count, self.dcp_world_size == 1),
                (mla_count, len(scoped_ucm), False),
            ):
                if start == end:
                    continue
                try:
                    ptrs = layout.extract_block_addrs(
                        scoped_vllm[start:end], scoped_groups[start:end]
                    )
                    task = self._rank_consistency.submit_load(
                        self.store,
                        {request_id: unscoped_ucm[start:end]},
                        scoped_ucm[start:end],
                        [0] * (end - start),
                        ptrs,
                        distribute_backend_load=distribute_load,
                    )
                    request_tasks.append((request_id, task, end - start))
                    num_loaded_block += end - start
                    self._load_bytes_total += sum(
                        layout.direct_group_bytes.get(gid, 0)
                        for gid in scoped_groups[start:end]
                    )
                except Exception as e:
                    logger.error(
                        f"request {request_id} submit direct load task error. "
                        f"{type(e).__name__}: {e}"
                    )
                    self._mark_load_failed(metadata, request_id)
                    break

        for request_id, task, n_blocks in request_tasks:
            try:
                self._rank_consistency.wait_load(task)
            except Exception as e:
                logger.error(
                    f"request {request_id} wait direct load task error. "
                    f"{type(e).__name__}: {e}"
                )
                self._mark_load_failed(metadata, request_id)
                num_loaded_block -= n_blocks

        load_end_time = time.perf_counter() * 1000
        load_duration_ms = load_end_time - load_start_time
        load_speed = self._load_bytes_total / max(load_duration_ms, 1) / 1024 / 1024
        ucmmetrics.update_stats(
            {
                "load_requests_num": len(
                    {request_id for request_id, _, _ in request_tasks}
                    - self._failure_req_ids
                ),
                "load_blocks_num": num_loaded_block,
                "load_duration": load_duration_ms,
                "load_speed": load_speed,
                "load_bytes_total": self._load_bytes_total,
            }
        )
        self._load_bytes_total = 0

    def _start_load_kv_async(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Submit asynchronous direct loads without waiting for Store I/O.

        Takes over ``start_load_kv``'s parameters: the forward context is
        part of the hook contract (e.g. for future stream/event handles).
        """
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        # Ranks whose scoping produced no plan must still report completion,
        # or the request never leaves WAITING_FOR_REMOTE_KVS.
        async_load_req_ids = {
            request_id
            for request_id, request_meta in metadata.request_meta.items()
            if getattr(request_meta, "load_async", False)
        }
        planned_req_ids = {data[0] for data in self.request_data}
        self._finished_async_load_req_ids.update(async_load_req_ids - planned_req_ids)
        if not self.need_load or not self.layer_order:
            return

        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        for (
            request_id,
            unscoped_ucm,
            scoped_ucm,
            scoped_vllm,
            scoped_groups,
        ) in self.request_data:
            if request_id in self._failure_req_ids:
                continue
            if request_id in self._pending_hla_loads:
                logger.warning(
                    "Ignore duplicate async HLA load metadata for request %s.",
                    request_id,
                )
                continue
            pending = HLAPendingLoad(request_id)
            # _keep_owned may have dropped groups, so recount from the plan.
            mla_count = 0
            if self.is_mla:
                while (
                    mla_count < len(scoped_groups)
                    and scoped_groups[mla_count] not in self._state_group_ids
                ):
                    mla_count += 1
            # Load metadata puts shared MLA keys before rank-scoped state keys.
            # A task with private keys cannot assign fills to other ranks. DCP
            # re-keys full attention per dcp rank, so those keys are private
            # too and every rank must fill its own shard.
            for start, end, distribute_load in (
                (0, mla_count, self.dcp_world_size == 1),
                (mla_count, len(scoped_ucm), False),
            ):
                if start == end:
                    continue
                try:
                    if not pending.tasks and getattr(
                        self._kv_cache_config, "needs_kv_cache_zeroing", False
                    ):
                        pending.event_handle = self._acquire_async_load_event()
                    ptrs = layout.extract_block_addrs(
                        scoped_vllm[start:end], scoped_groups[start:end]
                    )
                    task = self._rank_consistency.submit_load(
                        self.store,
                        {request_id: unscoped_ucm[start:end]},
                        scoped_ucm[start:end],
                        [0] * (end - start),
                        ptrs,
                        distribute_backend_load=distribute_load,
                        event_handle=pending.event_handle,
                    )
                    pending.tasks.append(
                        PendingLoadTask(
                            task=task,
                            request_id=request_id,
                            vllm_block_ids=list(scoped_vllm[start:end]),
                            submitted_at=time.monotonic(),
                        )
                    )
                    pending.load_bytes += sum(
                        layout.direct_group_bytes.get(gid, 0)
                        for gid in scoped_groups[start:end]
                    )
                except Exception as e:
                    logger.error(
                        f"request {request_id} submit direct load task error. "
                        f"{type(e).__name__}: {e}"
                    )
                    pending.failed = True
                    _record_counter("connector_load_submit_errors_total")
                    break

            if pending.tasks:
                pending.num_blocks = sum(
                    len(task.vllm_block_ids) for task in pending.tasks
                )
                self._pending_hla_loads[request_id] = pending
            else:
                if pending.event_handle:
                    self._release_async_load_event(pending.event_handle)
                self._finished_async_load_req_ids.add(request_id)
                if pending.failed:
                    self._failed_hla_loads.add(request_id)
                    self._connector_worker_meta.mark_failed(request_id)

    def _poll_pending_hla_loads(self, *, wait_all: bool = False) -> set[str]:
        finished = set(self._finished_async_load_req_ids)
        self._finished_async_load_req_ids.clear()
        for request_id, pending in list(self._pending_hla_loads.items()):
            remaining = []
            for load_task in pending.tasks:
                try:
                    if not self._poll_load_task(
                        load_task.task,
                        load_task.submitted_at,
                        request_id,
                        wait_all=wait_all,
                    ):
                        remaining.append(load_task)
                except Exception as e:
                    pending.failed = True
                    _record_counter("connector_load_wait_errors_total")
                    logger.error(
                        f"request {request_id} wait direct load task error. "
                        f"{type(e).__name__}: {e}"
                    )
            pending.tasks = remaining
            if remaining:
                continue

            self._pending_hla_loads.pop(request_id, None)
            if pending.event_handle:
                self._release_async_load_event(pending.event_handle)
            finished.add(request_id)
            if pending.failed:
                self._failed_hla_loads.add(request_id)
                self._connector_worker_meta.mark_failed(request_id)
            else:
                ucmmetrics.update_stats(
                    {
                        "load_bytes_total": pending.load_bytes,
                        "load_blocks_num": pending.num_blocks,
                        "load_requests_num": 1,
                    }
                )
        return finished

    def handle_preemptions(
        self, kv_connector_metadata: KVConnectorMetadata | set[str]
    ) -> None:
        # Worker side method: drain preempted requests, or all unpinned batches
        # whose state blocks may be recycled silently on the next step.
        self._handle_pinned_preemptions(kv_connector_metadata)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if (
            not finished_req_ids
            and not getattr(self, "_pending_hla_loads", None)
            and not getattr(self, "_finished_async_load_req_ids", None)
            and not getattr(self, "_failed_hla_loads", None)
            and not getattr(self, "_dump_batches", None)
            and not getattr(self, "_finished_dumping_req_ids", None)
            and not getattr(self, "_async_dump_req_ids", None)
        ):
            self._dump_batches_reaped_this_step = False
            return None, None
        if (
            getattr(self, "use_decode_offload", False)
            and not getattr(self, "_wait_for_save_called", True)
            and getattr(self, "_connector_metadata", None) is not None
            and finished_req_ids
        ):
            metadata = self._get_connector_metadata()
            if isinstance(metadata, UCMConnectorMetadata):
                flushed = getattr(self, "_flushed_final_dump_req_ids", ())
                final_dump_req_ids = {
                    req_id
                    for req_id, req in metadata.request_meta.items()
                    if req_id in finished_req_ids
                    and req_id not in flushed
                    and len(req.dump_block_ids[0]) > 0
                }
                if final_dump_req_ids:
                    self._flush_finished_req_dumps(metadata, final_dump_req_ids)

        # A cancelled request's load may still be in flight; its blocks stay
        # held by the scheduler's delay_free until all Store tasks have
        # drained and the poll reports finished_recving. Capture this before
        # polling so a request completing load here does not also report send.
        pending_async_loads = set(getattr(self, "_pending_hla_loads", {}))
        finished_recving = self._poll_pending_hla_loads()
        if KVConnectorTransferResults is None and self._failed_hla_loads:
            # Legacy engines lack failed_recving and cannot identify failed
            # multi-group requests; fail closed after draining.
            raise RuntimeError(f"Async load failed: {sorted(self._failed_hla_loads)}")
        skip_reap = (
            getattr(self, "_dump_batches_reaped_this_step", False)
            and not finished_req_ids
            and not getattr(self, "_finished_dumping_req_ids", None)
        )
        self._dump_batches_reaped_this_step = False
        finished_dumps = self._collect_finished_dump_reqs(
            finished_req_ids, reap_batches=not skip_reap
        )
        finished_sending = finished_dumps - pending_async_loads - finished_recving
        return finished_sending or None, finished_recving or None

    def get_transfer_results(self, finished_req_ids: set[str]):
        sending, recving = self.get_finished(finished_req_ids)
        failed = self._failed_hla_loads.intersection(recving or set())
        self._failed_hla_loads.difference_update(failed)
        # Legacy engines never call this override (they call get_finished).
        return KVConnectorTransferResults(
            finished_sending=sending or set(),
            finished_recving=recving or set(),
            failed_recving=failed,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """No-op in direct mode: synchronous loads finish in start_load_kv."""

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        """No-op in direct mode: dumps happen in wait_for_save."""

    def _submit_direct_dump_plan(
        self,
        plan,
        dump_batch_id: Optional[int],
        *,
        has_unpinned_recyclable_blocks: Optional[bool] = None,
        defer_batch_completion: bool = False,
    ) -> None:
        (
            scoped_ucm_ids,
            scoped_vllm_ids,
            scoped_group_ids,
            dump_request_ids,
            block_ids_by_request,
        ) = plan

        dump_tasks: list[DumpBatchTask] = []
        if scoped_ucm_ids:
            layout = self.kv_cache_layout
            assert isinstance(layout, HybridLinearAttentionLayout)
            save_bytes = sum(
                layout.direct_group_bytes.get(gid, 0) for gid in scoped_group_ids
            )
            event_handle = 0
            try:
                ptrs = layout.extract_block_addrs(scoped_vllm_ids, scoped_group_ids)
                event_handle = self._get_event_handle()
                task = self._rank_consistency.submit_dump(
                    self.store,
                    block_ids_by_request,
                    scoped_ucm_ids,
                    [0] * len(scoped_ucm_ids),
                    ptrs,
                    event_handle,
                )
                dump_tasks.append(
                    DumpBatchTask(
                        store=self.store,
                        task=task,
                        event_handle=event_handle,
                        label="HLA",
                        key_count=len(scoped_ucm_ids),
                    )
                )
                ucmmetrics.update_stats({"save_bytes_total": save_bytes})
            except Exception as e:
                logger.error(f"dump kv cache failed. {type(e).__name__}: {e}")
                if event_handle and self.device is not None:
                    self.device.destroy_event_handle(event_handle)
                self._record_counter("connector_dump_submit_errors_total")

        if has_unpinned_recyclable_blocks is not None:
            self._register_dump_batch(
                tuple(dump_request_ids),
                dump_tasks,
                dump_batch_id,
                has_unpinned_recyclable_blocks=has_unpinned_recyclable_blocks,
                defer_batch_completion=defer_batch_completion,
            )
            return

        state_gids = getattr(self, "_state_group_ids", None)
        has_state_dumps = (
            any(gid in state_gids for gid in scoped_group_ids)
            if state_gids is not None
            else True
        )
        if dump_tasks and dump_batch_id is None and not has_state_dumps:
            self._register_dump_batch(
                tuple(dump_request_ids),
                dump_tasks,
                dump_batch_id,
                has_unpinned_recyclable_blocks=False,
                defer_batch_completion=defer_batch_completion,
            )
        else:
            self._register_dump_batch(
                tuple(dump_request_ids),
                dump_tasks,
                dump_batch_id,
                defer_batch_completion=defer_batch_completion,
            )

    def _flush_finished_req_dumps(
        self,
        metadata: "UCMConnectorMetadata",
        target_req_ids: set[str],
    ) -> None:
        """Flush final dumps only for already-finished requests.

        Leaves ``_wait_for_save_called`` False so active requests are not dumped
        before ``speculator.propose()`` finishes under ``defer_kv_finalize=True``.
        """
        flushed = getattr(self, "_flushed_final_dump_req_ids", None)
        if flushed is None:
            flushed = self._flushed_final_dump_req_ids = set()
        flushed.update(target_req_ids)
        self._async_dump_req_ids.update(target_req_ids)
        self._dump_plan = None
        has_remaining_dumps = any(
            req_id not in flushed and len(req.dump_block_ids[0]) > 0
            for req_id, req in metadata.request_meta.items()
        )
        raw_batch_id = (
            None
            if getattr(self, "_reported_dump_batch_id", False)
            else getattr(metadata, "dump_batch_id", None)
        )
        if raw_batch_id is not None and not has_remaining_dumps:
            self._reported_dump_batch_id = True
        plan = self._ensure_dump_plan(target_req_ids=target_req_ids)
        self._submit_direct_dump_plan(
            plan,
            raw_batch_id,
            has_unpinned_recyclable_blocks=False,
            defer_batch_completion=has_remaining_dumps,
        )

    def wait_for_save(self) -> None:
        """Direct dump: submit ONE whole-block async task for the batch.

        Every block file has a single shard, so the commit fires when this
        task's writes land — no deferred commit layers, no per-layer catch-up.
        """
        self._wait_for_save_called = True
        if getattr(self, "_dump_batches", None):
            self._reap_dump_batches()
        self._dump_batches_reaped_this_step = True
        metadata = self._connector_metadata
        has_request_meta = (
            bool(metadata.request_meta)
            if hasattr(metadata, "request_meta")
            else bool(metadata)
        )
        if not metadata or (
            not has_request_meta and getattr(metadata, "dump_batch_id", None) is None
        ):
            self._dump_plan = None
            return
        try:
            metadata = self._get_connector_metadata()
            effective_batch_id = (
                None
                if getattr(self, "_reported_dump_batch_id", False)
                else getattr(metadata, "dump_batch_id", None)
            )
            flushed = getattr(self, "_flushed_final_dump_req_ids", ())
            scheduled_dump_req_ids = {
                request_id
                for request_id, request in metadata.request_meta.items()
                if request_id not in flushed and len(request.dump_block_ids[0]) > 0
            }
            self._async_dump_req_ids.update(scheduled_dump_req_ids)
            plan = self._ensure_dump_plan()
            if effective_batch_id is not None:
                self._reported_dump_batch_id = True
            self._submit_direct_dump_plan(plan, effective_batch_id)
        finally:
            self._dump_tasks.clear()
            self._dump_plan = None
            self._dumped_layers.clear()
            self._dumped_group_slots.clear()
            self._submitted_group_slots.clear()
            self._waited_group_slots.clear()
            self.is_save = False

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        self._clear_load_failure(request.request_id)
        already_async = request.request_id in self._async_dump_req_ids
        if already_async:
            self._async_dump_req_ids.discard(request.request_id)

        if (
            getattr(self, "use_decode_offload", False)
            and self.group_manager is not None
        ):
            req_meta = self.requests_meta.get(request.request_id)
            if req_meta is not None and req_meta.request is not None:
                groups_by_id = self.group_manager.groups_by_id
                num_groups = self.group_manager.num_groups
                lcm_block_size = self.group_manager.lcm_block_size
                total_req_tokens = len(request.all_token_ids)
                if any(
                    (group.is_full_attention or group.is_state_hash)
                    and total_req_tokens
                    >= (len(req_meta.group_ucm_block_ids[gid]) + 1) * group.block_size
                    for gid, group in enumerate(groups_by_id)
                ):
                    try:
                        new_group_hashes = (
                            self.group_manager.compute_all_group_block_ids(
                                request, req_meta.group_ucm_block_ids
                            )
                        )
                        for gid, new_hashes in enumerate(new_group_hashes):
                            req_meta.group_ucm_block_ids[gid].extend(new_hashes)
                    except Exception as e:
                        logger.error(
                            f"request {request.request_id} hash error, stop "
                            f"offloading its decode blocks. {type(e).__name__}: {e}"
                        )
                        req_meta.request = None

                prompt_tokens = getattr(
                    request, "num_prompt_tokens", req_meta.num_token_ids
                )
                safe_tokens = _finished_decode_offload_tokens(
                    request, prompt_tokens, req_meta.token_processed
                )
                if len(req_meta.group_next_dump_block) != num_groups:
                    req_meta.group_next_dump_block = [
                        req_meta.token_processed // group.block_size
                        for group in groups_by_id
                    ]

                dump_ucm_block_ids: list[bytes] = []
                dump_vllm_block_ids: list[int] = []
                dump_group_ids: list[int] = []
                for gid, group in enumerate(groups_by_id):
                    if not group.is_full_attention:
                        continue
                    start_blk = req_meta.group_next_dump_block[gid]
                    end_blk = min(
                        safe_tokens // group.block_size,
                        len(req_meta.group_ucm_block_ids[gid]),
                    )
                    if start_blk >= end_blk:
                        continue
                    source_blocks = (
                        block_ids[gid]
                        if gid < len(block_ids) and len(block_ids[gid]) >= end_blk
                        else req_meta.group_vllm_block_ids[gid]
                    )
                    if len(source_blocks) < end_blk:
                        continue
                    extend_non_null(
                        dump_ucm_block_ids,
                        dump_vllm_block_ids,
                        dump_group_ids,
                        req_meta.group_ucm_block_ids[gid][start_blk:end_blk],
                        source_blocks[start_blk:end_blk],
                        gid,
                    )
                    req_meta.group_next_dump_block[gid] = end_blk
                dump_full_attn_count = len(dump_ucm_block_ids) if self.is_mla else 0

                latest_state_boundary = (
                    (safe_tokens // lcm_block_size) * lcm_block_size
                    if lcm_block_size > 0
                    else 0
                )
                engine_keeps_decode = getattr(self, "_engine_keeps_decode_state", False)
                if latest_state_boundary > 0:
                    primary = self.group_manager.full_attn_groups[0]
                    hashed_tokens = (
                        len(req_meta.group_ucm_block_ids[primary.group_id])
                        * primary.block_size
                    )
                    if hashed_tokens >= latest_state_boundary:
                        for gid, group in enumerate(groups_by_id):
                            if not group.is_state_hash:
                                continue
                            min_dumped = max(
                                req_meta.last_dumped_state_boundary.get(gid, 0),
                                req_meta.total_hit_block_num * lcm_block_size,
                            )
                            if latest_state_boundary <= min_dumped:
                                continue
                            state_idx = latest_state_boundary // group.block_size - 1
                            can_dump_from_block_ids = (
                                latest_state_boundary == safe_tokens
                                or (
                                    engine_keeps_decode
                                    and group.is_mamba_align
                                    and state_idx >= prompt_tokens // group.block_size
                                )
                                or (
                                    latest_state_boundary
                                    == req_meta.pending_state_boundary
                                    and latest_state_boundary > prompt_tokens
                                )
                            )
                            if not can_dump_from_block_ids:
                                continue
                            if (
                                gid >= len(block_ids)
                                or state_idx < 0
                                or state_idx >= len(block_ids[gid])
                            ):
                                continue
                            vllm_block_id = block_ids[gid][state_idx]
                            if vllm_block_id <= 0:
                                continue
                            key = self.group_manager.compute_mamba_align_state_hash(
                                group,
                                latest_state_boundary,
                                req_meta.group_ucm_block_ids,
                            )
                            if key is None:
                                continue
                            dump_ucm_block_ids.append(key)
                            dump_vllm_block_ids.append(vllm_block_id)
                            dump_group_ids.append(gid)
                            req_meta.last_dumped_state_boundary[gid] = (
                                latest_state_boundary
                            )
                            req_meta.next_dump_block = max(
                                req_meta.next_dump_block,
                                latest_state_boundary // lcm_block_size,
                            )
                req_meta.pending_state_boundary = 0

                if dump_ucm_block_ids:
                    self._queue_final_dump_dispatch(
                        request.request_id,
                        HLARequestDispatchMeta(
                            load_block_ids=([], []),
                            dump_block_ids=(dump_ucm_block_ids, dump_vllm_block_ids),
                            load_full_attn_count=0,
                            dump_full_attn_count=dump_full_attn_count,
                            load_group_ids=[],
                            dump_group_ids=dump_group_ids,
                        ),
                    )
                    return True, None

        if already_async:
            self._queue_final_dump_dispatch(request.request_id)
            return True, None
        return False, None

    def shutdown(self) -> None:
        if self._pending_hla_loads:
            self._poll_pending_hla_loads(wait_all=True)
        self._reap_dump_batches(wait_all=True)
        self._release_bound_async_load_event()
        if self.group_manager is not None:
            self.group_manager.shutdown()


class UCMHybridLinearAttentionLayerWiseConnector(UCMHybridLinearAttentionConnector):
    """Per-layer loads with checkpoint-window dumps on Ascend.

    Loads use each layer's native prefix and pipeline with depth 2. A dump
    window ends at a full-attention checkpoint and contains the preceding
    linear-attention layers, whose empty save-hook names are not needed.
    ``wait_for_save`` backfills the tail and handles the max-pair commit.
    """

    supports_failed_recving = False

    @classmethod
    def layerwise_engine_config_error(cls, vllm_config) -> Optional[str]:
        """Return the fallback log, or None when layerwise is allowed.

        Layerwise HLA transfers rely on per-layer native hooks that only the
        Ascend backends provide end to end; on CUDA-like platforms every
        architecture falls back to direct mode.
        """
        if not current_platform.is_cuda_alike():
            return None
        platform = getattr(current_platform, "device_type", "unknown").upper()
        return (
            "Layerwise mode is not supported on "
            f"{platform}; falling back to direct mode."
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if is_cuda_blnhc_layout(kv_cache_config):
            raise ValueError(
                "CUDA BLNHC does not support layerwise. "
                "Use UCMHybridLinearAttentionConnector."
            )
        self.launch_config = copy.deepcopy(self.launch_config)
        self.launch_config["use_layerwise"] = True
        self.use_layerwise = True
        self.checkpoint_windows: list[list[str]] = []
        self._checkpoint_to_window: dict[str, int] = {}
        # Deferred-commit plan (filled by register_kv_caches).
        self._max_slot = 0
        self._deferred_dump_layers: set[str] = set()
        self._group_commit_layer: dict[int, str] = {}
        self._ple_load_ids: dict[tuple[int, int], dict[str, list[int]]] = defaultdict(
            dict
        )
        self._state_group_ids = state_group_ids(kv_cache_config)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Layerwise registration: per-pair store + deferred commit plan.

        One shard per (block, pair); the posix layer commits a block file
        when its highest shard dump lands — hence the deferred commit plan.
        """
        layout, worker_cores, store_cores = self._register_common(kv_caches)
        self.block_data_size = layout.slot_shard_size
        self._create_store_bound(
            layout,
            list(layout.tensor_size_list),
            layout.slot_shard_size,
            layout.slot_shard_size * layout.num_slots,
            worker_cores,
            store_cores,
        )
        # Draft layers run last despite their independent layer-id space, so
        # they move to the end of ``layer_order``. Only true draft layers may
        # move: an embedded MTP draft shares the target's composite group, and
        # a stage that does not own the draft layer still inherits the group's
        # eagle flag. Moving such a group as a whole would reorder target
        # layers, and the checkpoint windows built below assume ``layer_order``
        # is the execution order. A layout without draft metadata falls back to
        # the old behaviour and moves a flag-only group as a whole.
        specs = layer_name_to_kv_cache_spec(self._kv_cache_config)
        num_hidden_layers = getattr(layout, "num_hidden_layers", 0)
        eagle_layers: set[str] = set()
        compilation = getattr(
            getattr(self, "_vllm_config", None), "compilation_config", None
        )
        modules = getattr(compilation, "static_forward_context", None) or {}
        draft_groups = set(
            getattr(self._kv_cache_config, "dspark_draft_only_group_ids", ()) or ()
        )
        for gid, cache_group in enumerate(self._kv_cache_config.kv_cache_groups):
            if gid in draft_groups:
                eagle_layers.update(cache_group.layer_names)
                continue
            draft_layers = {
                name
                for name in cache_group.layer_names
                if any(
                    getattr(spec, "is_draft", False)
                    or getattr(spec, "non_causal_multi_token_decode", False)
                    for spec in specs.get(name, [])
                )
                or getattr(modules.get(name), "is_draft_layer", False)
                or _is_embedded_mtp_layer(layout, name, num_hidden_layers)
            }
            if draft_layers:
                eagle_layers |= draft_layers
            elif not num_hidden_layers and getattr(
                cache_group, "is_eagle_group", False
            ):
                # Old-style flag-only draft group: the layout carries no draft
                # metadata, so the whole group moves, as it did before.
                eagle_layers |= set(cache_group.layer_names)
        ordered_layers = sorted(
            layout.layer_anchors,
            key=lambda name: (layout.layer_name_to_id[name], name),
        )
        self.layer_order = [
            name for name in ordered_layers if name not in eagle_layers
        ] + [name for name in ordered_layers if name in eagle_layers]
        self.layer_pos = {name: pos for pos, name in enumerate(self.layer_order)}
        # Max-pair layers defer their dump to the commit task.
        self._max_slot = layout.num_slots - 1
        self._deferred_dump_layers = {
            name
            for name in self.layer_order
            if layout.layer_name_to_slot[name] == self._max_slot
        }
        self._group_commit_layer = {}
        for name in self._deferred_dump_layers:
            gid = self.layer_to_group[name]
            existing = self._group_commit_layer.get(gid)
            if (
                existing is None
                or layout.layer_name_to_id[name] > layout.layer_name_to_id[existing]
            ):
                self._group_commit_layer[gid] = name
        self._build_checkpoint_windows()

    def _build_checkpoint_windows(self) -> None:
        specs = layer_name_to_kv_cache_spec(self._kv_cache_config)
        checkpoint_layers = {
            name
            for name in self.layer_order
            if any(
                (
                    isinstance(spec, FullAttentionSpec)
                    or getattr(spec, "is_full_attention", False)
                )
                and participates_in_prefix_caching(spec)
                and not is_mamba_align_kv_cache_spec(spec)
                and (
                    getattr(spec, "is_index_group_leader", True)
                    or getattr(spec, "tokens_per_state", 1) == 1
                )
                for spec in specs.get(name, [])
            )
        }
        self.checkpoint_windows = []
        self._checkpoint_to_window = {}
        start = 0
        for end, layer_name in enumerate(self.layer_order):
            if layer_name not in checkpoint_layers:
                continue
            self._checkpoint_to_window[layer_name] = len(self.checkpoint_windows)
            self.checkpoint_windows.append(self.layer_order[start : end + 1])
            start = end + 1
        if start < len(self.layer_order) and self.checkpoint_windows:
            self.checkpoint_windows.append(self.layer_order[start:])

    def _submit_layer_load(self, pos: int) -> None:
        """Submit load tasks for the layer at execution position ``pos``."""
        if pos < 0 or pos >= len(self.layer_order) or pos in self._submitted_positions:
            return
        layer_name = self.layer_order[pos]
        gid = self.layer_to_group[layer_name]
        slot = self.layer_to_slot[layer_name]
        pair_key = (gid, slot)
        if pair_key in self._submitted_group_slots:
            # A same-(group, pair) layer already submitted these blocks
            # (e.g. GLM's MLA + indexer pair) — nothing left to load.
            self._submitted_positions.add(pos)
            return
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        if layer_name == getattr(layout, "ple_layer_name", None):
            ple_block_ids: list[int] = []
            for (
                request_id,
                _unscoped_ucm,
                _scoped_ucm,
                scoped_vllm,
                scoped_groups,
            ) in self.request_data:
                if request_id in self._failure_req_ids:
                    continue
                ple_block_ids.extend(
                    block_id
                    for block_id, group_id in zip(scoped_vllm, scoped_groups)
                    if group_id == gid
                )
            layout._bind_ple_stage(ple_block_ids)
        for (
            request_id,
            unscoped_ucm,
            scoped_ucm,
            scoped_vllm,
            scoped_groups,
        ) in self.request_data:
            if request_id in self._failure_req_ids:
                continue
            selected = [
                i for i, group_id in enumerate(scoped_groups) if group_id == gid
            ]
            if not selected:
                continue
            sel_vllm = [scoped_vllm[i] for i in selected]
            sel_scoped = [scoped_ucm[i] for i in selected]
            sel_unscoped = [unscoped_ucm[i] for i in selected]
            try:
                ptrs = layout.extract_layer_addrs(layer_name, sel_vllm)
                task = self._rank_consistency.submit_load(
                    self.store,
                    {request_id: sel_unscoped},
                    sel_scoped,
                    [slot] * len(sel_scoped),
                    ptrs,
                    # DCP re-keys full attention per dcp rank, so those keys
                    # are private and every rank must fill its own shard.
                    distribute_backend_load=(
                        self.is_mla
                        and gid not in self._state_group_ids
                        and self.dcp_world_size == 1
                    ),
                )
                self.load_tasks[pair_key][request_id] = task
                if layer_name == getattr(layout, "ple_layer_name", None):
                    self._ple_load_ids[pair_key][request_id] = list(sel_vllm)
                self._load_bytes_by_pair[pair_key] += (
                    len(sel_scoped) * layout.layer_column_bytes[layer_name]
                )
            except Exception as e:
                logger.error(
                    f"request {request_id} submit layer load task for "
                    f"{layer_name} failed. {type(e).__name__}: {e}"
                )
                self._mark_load_failed(metadata, request_id)
        self._submitted_positions.add(pos)
        self._submitted_group_slots.add(pair_key)

    def _wait_layer_load_pair(self, pair_key: tuple[int, int]) -> None:
        """Wait and drop one (group, pair)'s per-request load tasks.

        Tasks are keyed by pair, not by layer position: several layers can
        share a pair (GLM's indexer + MLA) and only one of them may ever
        fire a wait hook, so the wait must find the task regardless of
        which position submitted it.
        """
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        for request_id, task in self.load_tasks.pop(pair_key, {}).items():
            try:
                self._rank_consistency.wait_load(task)
            except Exception as e:
                logger.error(
                    f"request {request_id} wait layer load failed for "
                    f"group={pair_key[0]} pair={pair_key[1]}. "
                    f"{type(e).__name__}: {e}"
                )
                self._mark_load_failed(metadata, request_id)
            else:
                ple_ids = self._ple_load_ids.get(pair_key, {}).pop(request_id, None)
                if ple_ids:
                    layout = self.kv_cache_layout
                    assert isinstance(layout, HybridLinearAttentionLayout)
                    layout.unpack_ple_blocks(ple_ids)
        self._load_bytes_total += self._load_bytes_by_pair.pop(pair_key, 0)

    def _record_load_bytes(self) -> None:
        if self._load_bytes_recorded:
            return
        if self._load_bytes_total > 0:
            ucmmetrics.update_stats({"load_bytes_total": self._load_bytes_total})
        self._load_bytes_recorded = True

    def _acquire_dump_event_handle(self) -> tuple[int, bool]:
        shared = getattr(self, "_shared_dump_event_handle", None)
        if shared is not None:
            return shared, True
        return self._get_event_handle(), False

    def _track_dump_event_ref(self, event_handle: int, is_shared: bool) -> None:
        if is_shared and event_handle:
            event_refs = getattr(self, "_dump_event_refs", None)
            if event_refs is None:
                event_refs = self._dump_event_refs = {}
            event_refs[event_handle] = event_refs.get(event_handle, 0) + 1

    def _submit_layer_dump(
        self,
        layer_name: str,
        *,
        plan=None,
        dumped_group_slots: Optional[set[tuple[int, int]]] = None,
        dump_tasks: Optional[list[DumpBatchTask]] = None,
    ) -> None:
        """Dump one layer's group-owned blocks into its pair's shard.

        Multiple layers of one group can share a pair (GLM's MLA layer and
        indexer layer of the same repeating unit) and would dump identical
        bytes; only the first submission per (group, pair) goes through.
        """
        scoped = plan is not None
        if not scoped:
            self._dumped_layers.add(layer_name)
        group_slots = (
            self._dumped_group_slots
            if dumped_group_slots is None
            else dumped_group_slots
        )
        pair_key = (
            self.layer_to_group[layer_name],
            self.layer_to_slot[layer_name],
        )
        if pair_key in group_slots:
            return
        active_plan = self._ensure_dump_plan() if plan is None else plan
        (
            scoped_ucm_ids,
            scoped_vllm_ids,
            scoped_group_ids,
            dump_request_ids,
            block_ids_by_request,
        ) = active_plan
        if not scoped_ucm_ids:
            group_slots.add(pair_key)
            return
        gid = self.layer_to_group[layer_name]
        selected = [i for i, group_id in enumerate(scoped_group_ids) if group_id == gid]
        if not selected:
            group_slots.add(pair_key)
            return
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        sel_vllm = [scoped_vllm_ids[i] for i in selected]
        sel_ucm = [scoped_ucm_ids[i] for i in selected]
        slot = self.layer_to_slot[layer_name]
        target_tasks = self._dump_tasks if dump_tasks is None else dump_tasks
        event_handle = 0
        is_shared_event = False
        try:
            ple_stage = (
                layout.pack_ple_blocks(sel_vllm)
                if layer_name == getattr(layout, "ple_layer_name", None)
                else None
            )
            ptrs = layout.extract_layer_addrs(layer_name, sel_vllm)
            # pack_ple_blocks enqueues zero_()/copy_() on the compute stream
            # after any pre-loop shared event, so record a fresh event for PLE.
            if ple_stage is not None:
                event_handle, is_shared_event = self._get_event_handle(), False
            else:
                event_handle, is_shared_event = self._acquire_dump_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store,
                block_ids_by_request,
                sel_ucm,
                [slot] * len(sel_ucm),
                ptrs,
                event_handle,
            )
            self._track_dump_event_ref(event_handle, is_shared_event)
            target_tasks.append(
                DumpBatchTask(
                    store=self.store,
                    task=task,
                    event_handle=event_handle,
                    label=layer_name,
                    key_count=len(sel_ucm),
                    keepalive=(ple_stage,) if ple_stage is not None else (),
                )
            )
            self._save_bytes_total += (
                len(sel_ucm) * layout.layer_column_bytes[layer_name]
            )
            if not scoped:
                self.is_save = True
                step_dumped = getattr(self, "_step_dumped_req_ids", None)
                if step_dumped is not None:
                    step_dumped.update(dump_request_ids)
                state_gids = getattr(self, "_state_group_ids", None)
                if state_gids is None or gid in state_gids:
                    self._step_dumped_state = True
            group_slots.add(pair_key)
        except Exception as e:
            if event_handle and not is_shared_event and self.device is not None:
                self.device.destroy_event_handle(event_handle)
            self._record_counter("connector_dump_submit_errors_total")
            logger.error(
                f"submit layer dump task for {layer_name} failed. "
                f"{type(e).__name__}: {e}"
            )

    def _submit_unowned_slot_dumps(
        self,
        *,
        plan=None,
        dump_tasks: Optional[list[DumpBatchTask]] = None,
    ) -> None:
        """Null-fill shard indexes a group never writes.

        Posix archives a block only after every shard is marked done.
        PLE owns slot 0 only, so slots ``1 .. num_slots-2`` reuse that
        same block id with a zero address matrix. Slot ``num_slots-1``
        stays on the commit task.
        """
        scoped = plan is not None
        active_plan = self._dump_plan if plan is None else plan
        if active_plan is None or self._max_slot <= 0:
            return
        (
            scoped_ucm_ids,
            _scoped_vllm_ids,
            scoped_group_ids,
            dump_request_ids,
            block_ids_by_request,
        ) = active_plan
        if not scoped_ucm_ids:
            return
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        owned = getattr(layout, "group_pairs", None) or {}
        hole_ids: list[bytes] = []
        hole_slots: list[int] = []
        group_ids_np = np.asarray(scoped_group_ids, dtype=np.int64)
        for gid_raw in np.unique(group_ids_np):
            gid = int(gid_raw)
            if gid not in owned:
                continue
            missing = [slot for slot in range(self._max_slot) if slot not in owned[gid]]
            if not missing:
                continue
            selected = [
                scoped_ucm_ids[i] for i in np.flatnonzero(group_ids_np == gid).tolist()
            ]
            for slot in missing:
                hole_ids.extend(selected)
                hole_slots.extend([slot] * len(selected))
        if not hole_ids:
            return
        addrs = np.zeros((len(hole_ids), layout.width), dtype=np.uint64)
        target_tasks = self._dump_tasks if dump_tasks is None else dump_tasks
        event_handle = 0
        is_shared_event = False
        try:
            event_handle, is_shared_event = self._acquire_dump_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store,
                block_ids_by_request,
                hole_ids,
                hole_slots,
                addrs,
                event_handle,
            )
            self._track_dump_event_ref(event_handle, is_shared_event)
            target_tasks.append(
                DumpBatchTask(
                    store=self.store,
                    task=task,
                    event_handle=event_handle,
                    label="HLA_UNOWNED",
                    key_count=len(hole_ids),
                )
            )
            if not scoped:
                self.is_save = True
                step_dumped = getattr(self, "_step_dumped_req_ids", None)
                if step_dumped is not None:
                    step_dumped.update(dump_request_ids)
        except Exception as e:
            if event_handle and not is_shared_event and self.device is not None:
                self.device.destroy_event_handle(event_handle)
            self._record_counter("connector_dump_submit_errors_total")
            logger.error(
                f"submit unowned slot dump task failed. {type(e).__name__}: {e}"
            )

    def _submit_commit_dump(
        self,
        *,
        plan=None,
        dump_tasks: Optional[list[DumpBatchTask]] = None,
    ) -> None:
        """One ordered write of the max-pair shard for every dumped block.

        Blocks whose group owns a max-pair layer get that layer's real
        component addresses; blocks of groups without a max-pair layer get
        null rows. PLE's middle shards are padded first, so this shard is
        the last MarkDone the block needs.
        """
        scoped = plan is not None
        active_plan = self._dump_plan if plan is None else plan
        if active_plan is None:
            return
        (
            scoped_ucm_ids,
            scoped_vllm_ids,
            scoped_group_ids,
            dump_request_ids,
            block_ids_by_request,
        ) = active_plan
        if not scoped_ucm_ids:
            return
        layout = self.kv_cache_layout
        assert isinstance(layout, HybridLinearAttentionLayout)
        addrs = np.zeros((len(scoped_vllm_ids), layout.width), dtype=np.uint64)
        save_bytes = 0
        group_ids_np = np.asarray(scoped_group_ids, dtype=np.int64)
        for gid in np.unique(group_ids_np):
            commit_layer = self._group_commit_layer.get(int(gid))
            if commit_layer is None:
                continue
            selected = np.flatnonzero(group_ids_np == gid).tolist()
            sel_vllm = [scoped_vllm_ids[i] for i in selected]
            addrs[selected] = layout.extract_layer_addrs(commit_layer, sel_vllm)
            save_bytes += len(selected) * layout.layer_column_bytes[commit_layer]
        target_tasks = self._dump_tasks if dump_tasks is None else dump_tasks
        event_handle = 0
        is_shared_event = False
        try:
            event_handle, is_shared_event = self._acquire_dump_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store,
                block_ids_by_request,
                scoped_ucm_ids,
                [self._max_slot] * len(scoped_ucm_ids),
                np.ascontiguousarray(addrs),
                event_handle,
            )
            self._track_dump_event_ref(event_handle, is_shared_event)
            target_tasks.append(
                DumpBatchTask(
                    store=self.store,
                    task=task,
                    event_handle=event_handle,
                    label="HLA_COMMIT",
                    key_count=len(scoped_ucm_ids),
                )
            )
            self._save_bytes_total += save_bytes
            if not scoped:
                self.is_save = True
                step_dumped = getattr(self, "_step_dumped_req_ids", None)
                if step_dumped is not None:
                    step_dumped.update(dump_request_ids)
        except Exception as e:
            if event_handle and not is_shared_event and self.device is not None:
                self.device.destroy_event_handle(event_handle)
            self._record_counter("connector_dump_submit_errors_total")
            logger.error(f"submit commit dump task failed. {type(e).__name__}: {e}")

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        self._reset_transfer_state()
        self._prepare_load_plan(metadata)

        if not self.need_load or not self.layer_order:
            return

        # Ensure do_mamba_copy_block (preprocess_mamba, compute stream)
        # has completed before load DMA (store stream) can overwrite the
        # state it copies.
        self.device.synchronize()
        # Depth-2 pipeline: submit the first two layers only; each layer's
        # wait_for_layer_load hook then waits its own layer and submits the
        # layer two positions ahead.
        self._submit_layer_load(0)
        self._submit_layer_load(1)

    def _wait_ple_on_same_layer(self, layer_name: str) -> None:
        """Wait PLE when this model layer's hook fired but PLE's did not.

        PLE lives on one layer that also has linear attention. The linear
        hook is what vLLM calls; unpack still has to run before that layer
        reads the PLE tensor.
        """
        layout = self.kv_cache_layout
        ple_name = getattr(layout, "ple_layer_name", None)
        if (
            not ple_name
            or ple_name == layer_name
            or ple_name not in self.layer_pos
            or ple_name in self._waited_layers
        ):
            return
        if self.layer_name_to_id.get(ple_name) != self.layer_name_to_id.get(layer_name):
            return
        self._waited_layers.add(ple_name)
        self._submit_layer_load(self.layer_pos[ple_name])
        pair_key = (self.layer_to_group[ple_name], self.layer_to_slot[ple_name])
        if pair_key in self._waited_group_slots:
            return
        self._waited_group_slots.add(pair_key)
        self._wait_layer_load_pair(pair_key)

    def _drain_unwaited_loads(self) -> None:
        """Finish load tasks whose layer hook never ran."""
        pending = [
            pair_key
            for pair_key in list(self.load_tasks)
            if pair_key not in self._waited_group_slots
        ]
        if pending:
            logger.warning(
                "HLA layerwise load drain: unwaited pairs=%s",
                pending,
            )
        for pair_key in pending:
            self._waited_group_slots.add(pair_key)
            self._wait_layer_load_pair(pair_key)
        ple_load_ids = getattr(self, "_ple_load_ids", None)
        if not ple_load_ids:
            return
        leftover = [pair_key for pair_key, ids in ple_load_ids.items() if ids]
        if leftover:
            logger.warning(
                "HLA layerwise PLE load was not unpacked: pairs=%s",
                leftover,
            )
        ple_load_ids.clear()

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._connector_metadata or not self.need_load:
            return
        # Entry dedup on the layer's own name: repeated calls (e.g. the GLM
        # entry hook firing again inside the MLA op's own
        # @maybe_transfer_kv_layer) short-circuit here.
        if layer_name not in self.layer_pos or layer_name in self._waited_layers:
            return
        self._waited_layers.add(layer_name)
        pos = self.layer_pos[layer_name]
        # Wait by (group, pair), not by position: a pair's load task may sit
        # at a partner layer's position (GLM's indexer sorts before its MLA
        # and submits the pair), and only one of the two may fire a hook.
        pair_key = (
            self.layer_to_group[layer_name],
            self.layer_to_slot[layer_name],
        )
        if pair_key not in self._waited_group_slots:
            # Idempotent; a hook-order gap can leave this pair unsubmitted.
            self._submit_layer_load(pos)
            self._waited_group_slots.add(pair_key)
            self._wait_layer_load_pair(pair_key)
            if pos == len(self.layer_order) - 1:
                self._record_load_bytes()
        self._wait_ple_on_same_layer(layer_name)
        # Keep at most two layers in flight: the next position was normally
        # submitted two waits ago; resubmitting is a no-op and covers a gap
        # where an earlier layer's wait hook never fired.
        self._submit_layer_load(pos + 1)
        self._submit_layer_load(pos + 2)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        metadata = self._connector_metadata
        if (
            not metadata
            or (hasattr(metadata, "request_meta") and not metadata.request_meta)
            or layer_name in self._dumped_layers
        ):
            return
        window_id = getattr(self, "_checkpoint_to_window", {}).get(layer_name)
        if window_id is None:
            return
        pending_layers = [
            name
            for name in self.checkpoint_windows[window_id]
            if name not in self._dumped_layers
            and name not in self._deferred_dump_layers
        ]
        if not pending_layers:
            return
        use_shared_event = (
            len(pending_layers) > 1 and getattr(self, "device", None) is not None
        )
        shared_event = self._get_event_handle() if use_shared_event else 0
        if use_shared_event:
            self._shared_dump_event_handle = shared_event
        try:
            for name in pending_layers:
                self._submit_layer_dump(name)
        finally:
            if use_shared_event:
                self._shared_dump_event_handle = None
                if shared_event and not getattr(self, "_dump_event_refs", {}).get(
                    shared_event
                ):
                    self.device.destroy_event_handle(shared_event)

    def _flush_finished_req_dumps(
        self,
        metadata: "UCMConnectorMetadata",
        target_req_ids: set[str],
    ) -> None:
        """Flush undumped layers only for already-finished requests.

        Leaves ``_wait_for_save_called``, ``_dumped_layers``,
        ``_dumped_group_slots``, and ``_dump_tasks`` unchanged so active
        requests still dump after ``speculator.propose()`` and already
        submitted target-forward tasks finish before releasing HBM blocks.
        """
        flushed = getattr(self, "_flushed_final_dump_req_ids", None)
        if flushed is None:
            flushed = self._flushed_final_dump_req_ids = set()
        flushed.update(target_req_ids)
        self._async_dump_req_ids.update(target_req_ids)
        self._dump_plan = None
        has_remaining_dumps = any(
            req_id not in flushed and len(req.dump_block_ids[0]) > 0
            for req_id, req in metadata.request_meta.items()
        )
        has_remaining_work = has_remaining_dumps or bool(self._dump_tasks)
        raw_batch_id = (
            None
            if getattr(self, "_reported_dump_batch_id", False)
            else getattr(metadata, "dump_batch_id", None)
        )
        if raw_batch_id is not None and not has_remaining_work:
            self._reported_dump_batch_id = True
        flush_plan = self._ensure_dump_plan(target_req_ids=target_req_ids)
        flush_tasks: list[DumpBatchTask] = []
        bytes_before = getattr(self, "_save_bytes_total", 0)
        if flush_plan[0]:
            use_shared_event = getattr(self, "device", None) is not None
            shared_event = self._get_event_handle() if use_shared_event else 0
            if use_shared_event:
                self._shared_dump_event_handle = shared_event
            flush_group_slots = set(self._dumped_group_slots)
            try:
                for layer_name in self.layer_order:
                    if (
                        layer_name in self._dumped_layers
                        or layer_name in self._deferred_dump_layers
                    ):
                        continue
                    self._submit_layer_dump(
                        layer_name,
                        plan=flush_plan,
                        dumped_group_slots=flush_group_slots,
                        dump_tasks=flush_tasks,
                    )
                self._submit_unowned_slot_dumps(plan=flush_plan, dump_tasks=flush_tasks)
                self._submit_commit_dump(plan=flush_plan, dump_tasks=flush_tasks)
            finally:
                if use_shared_event:
                    self._shared_dump_event_handle = None
                    if shared_event and not getattr(self, "_dump_event_refs", {}).get(
                        shared_event
                    ):
                        self.device.destroy_event_handle(shared_event)
        flush_bytes = getattr(self, "_save_bytes_total", 0) - bytes_before
        if flush_bytes > 0:
            ucmmetrics.update_stats({"save_bytes_total": flush_bytes})
            self._save_bytes_total = bytes_before
        self._register_dump_batch(
            tuple(flush_plan[3]),
            flush_tasks,
            raw_batch_id,
            has_unpinned_recyclable_blocks=False,
            defer_batch_completion=has_remaining_work,
        )

    def wait_for_save(self) -> None:
        """Layerwise dump: catch up undumped layers, submit commit, register batch."""
        self._wait_for_save_called = True
        self._reap_dump_batches()
        self._dump_batches_reaped_this_step = True
        if getattr(self, "need_load", False):
            self._drain_unwaited_loads()
        metadata = self._connector_metadata
        has_request_meta = (
            bool(metadata.request_meta)
            if hasattr(metadata, "request_meta")
            else bool(metadata)
        )
        effective_batch_id = (
            None
            if getattr(self, "_reported_dump_batch_id", False)
            else getattr(metadata, "dump_batch_id", None)
        )
        has_dump_batch = effective_batch_id is not None
        if not metadata or (
            not has_request_meta
            and not has_dump_batch
            and self._dump_plan is None
            and not self._dump_tasks
        ):
            if hasattr(self, "_record_load_bytes"):
                self._record_load_bytes()
            if (
                getattr(self, "is_save", False)
                and getattr(self, "_save_bytes_total", 0) > 0
            ):
                ucmmetrics.update_stats({"save_bytes_total": self._save_bytes_total})
                self._save_bytes_total = 0
            if getattr(self, "_dump_tasks", None):
                self._dump_tasks.clear()
            step_dumped = getattr(self, "_step_dumped_req_ids", None)
            if step_dumped is not None:
                step_dumped.clear()
            self._step_dumped_state = False
            self._dump_plan = None
            if getattr(self, "_dumped_layers", None):
                self._dumped_layers.clear()
            if getattr(self, "_dumped_group_slots", None):
                self._dumped_group_slots.clear()
            if getattr(self, "_submitted_group_slots", None):
                self._submitted_group_slots.clear()
            if getattr(self, "_waited_group_slots", None):
                self._waited_group_slots.clear()
            self.is_save = False
            return
        has_dump_work = False
        if has_request_meta or self._dump_plan is not None:
            plan = self._ensure_dump_plan()
            has_dump_work = plan is None or bool(plan[0])
        if has_dump_work:
            use_shared_event = getattr(self, "device", None) is not None
            shared_event = self._get_event_handle() if use_shared_event else 0
            if use_shared_event:
                self._shared_dump_event_handle = shared_event
            try:
                # Dump every layer not yet dumped (hooks that never fired,
                # e.g. full-graph decode steps).
                for layer_name in self.layer_order:
                    if layer_name in self._dumped_layers:
                        continue
                    if layer_name in self._deferred_dump_layers:
                        self._dumped_layers.add(layer_name)
                        continue
                    self._submit_layer_dump(layer_name)
                if self._dump_plan is not None and self._dump_plan[0]:
                    self._submit_unowned_slot_dumps()
                    self._submit_commit_dump()
            finally:
                if use_shared_event:
                    self._shared_dump_event_handle = None
                    if shared_event and not getattr(self, "_dump_event_refs", {}).get(
                        shared_event
                    ):
                        self.device.destroy_event_handle(shared_event)

        if hasattr(metadata, "request_meta"):
            flushed = getattr(self, "_flushed_final_dump_req_ids", ())
            self._async_dump_req_ids.update(
                request_id
                for request_id, request in metadata.request_meta.items()
                if request_id not in flushed and len(request.dump_block_ids[0]) > 0
            )
        step_dumped = getattr(self, "_step_dumped_req_ids", None)
        if step_dumped:
            dump_request_ids = tuple(step_dumped)
        elif self._dump_tasks and self._dump_plan is not None:
            dump_request_ids = tuple(self._dump_plan[3])
        else:
            dump_request_ids = ()
        state_gids = getattr(self, "_state_group_ids", None)
        scoped_group_ids = self._dump_plan[2] if self._dump_plan is not None else ()
        has_state_dumps = getattr(self, "_step_dumped_state", False) or (
            any(gid in state_gids for gid in scoped_group_ids)
            if state_gids is not None
            else True
        )
        if effective_batch_id is not None:
            self._reported_dump_batch_id = True
        if self._dump_tasks and effective_batch_id is None and not has_state_dumps:
            self._register_dump_batch(
                dump_request_ids,
                list(self._dump_tasks),
                effective_batch_id,
                has_unpinned_recyclable_blocks=False,
            )
        else:
            self._register_dump_batch(
                dump_request_ids, list(self._dump_tasks), effective_batch_id
            )

        self._record_load_bytes()
        if self.is_save and self._save_bytes_total > 0:
            ucmmetrics.update_stats({"save_bytes_total": self._save_bytes_total})
            self._save_bytes_total = 0

        # Clear the per-step dedup sets here (mirroring direct mode): with
        # the post-forward load order, start_load_kv no longer clears them
        # between steps.
        self._dump_tasks.clear()
        if step_dumped is not None:
            step_dumped.clear()
        self._step_dumped_state = False
        self._dump_plan = None
        self._dumped_layers.clear()
        self._dumped_group_slots.clear()
        self._submitted_group_slots.clear()
        self._waited_group_slots.clear()
        self.is_save = False


class UCMHLALiteConnector(UCMLiteConnector, SupportsHMA):
    """UCM Lite connector for full-attention + linear-attention hybrids.

    A thin subclass of :class:`UCMLiteConnector` that only adds a
    :class:`KVCacheGroupManager`, so the startup ``KVCacheGroupManager
    initialized:`` line records the HLA topology for the offline hit-rate
    simulator. Logs only the prefix chain per request (the simulator
    derives mamba state keys from it).
    """

    @staticmethod
    def is_glm53_flash_architecture(vllm_config: "VllmConfig") -> bool:
        architectures = (
            getattr(vllm_config.model_config.hf_config, "architectures", None) or []
        )
        return "Glm5NextForConditionalGeneration" in architectures

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        if kv_cache_config is None:
            raise RuntimeError("UCMHLALiteConnector requires kv_cache_config.")
        super().__init__(vllm_config, role, kv_cache_config)
        self.group_manager = KVCacheGroupManager(
            kv_cache_config,
            vllm_config,
            self.request_hasher,
            self._seed,
        )
        self.block_size = self.group_manager.lcm_block_size
        self.hash_block_size = self.group_manager.lcm_block_size
        self.trace_hash_block_size = self.hash_block_size
        is_mla = getattr(vllm_config.model_config, "is_deepseek_mla", False)
        hbm_data_size = self._compute_hla_block_data_size(
            vllm_config, kv_cache_config, is_mla
        )
        logger.info(
            f"UCMTraceMeta: type=mamba, "
            f"is_mla={is_mla}, "
            f"vllm_hash_block_size={self.hash_block_size}, "
            f"trace_hash_block_size={self.trace_hash_block_size}, "
            f"hbm_block_data_size={hbm_data_size}, "
            f"lcm_block_size={self.group_manager.lcm_block_size}, "
            f"mamba_groups={len(self.group_manager.state_groups)}"
        )
        logger.info("Init UCMHLALiteConnector.")

    @staticmethod
    def _compute_hla_block_data_size(
        vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig", is_mla: bool
    ) -> int:
        """Per-rank HBM bytes per vLLM block id, for the trace hit-rate
        simulator's HBM BlockPool sizing.

        Prefers the exact figure from the planned ``kv_cache_tensors``
        (per-slot descriptors sum; group-packed descriptors share one
        backing). Falls back to a model-config derivation: page = block_size
        × attn_per_token, block_size aligned so the page also covers
        mamba_total (alignment 16 for GQA hybrids, 128 for MLA hybrids).
        """
        tensors = list(getattr(kv_cache_config, "kv_cache_tensors", None) or [])
        num_blocks = int(getattr(kv_cache_config, "num_blocks", 0) or 0)
        if tensors and num_blocks > 0:
            sizes = [int(getattr(t, "size", 0) or 0) for t in tensors]
            if all(int(getattr(t, "layer_stride", 0) or 0) == 0 for t in tensors):
                total = sum(sizes)  # one descriptor per physical slot
            else:
                # Group-packed descriptors alias one shared backing.
                total = max(sizes)
            if total > 0 and total % num_blocks == 0:
                return total // num_blocks

        mc = vllm_config.model_config
        hf = mc.hf_text_config
        tp = vllm_config.parallel_config.tensor_parallel_size

        num_full = getattr(hf, "num_full_attn_layers", None)
        num_linear = getattr(hf, "num_linear_layers", None)
        if num_full is None or num_linear is None:
            layer_types = getattr(hf, "layer_types", None)
            if layer_types and isinstance(layer_types, list):
                num_full = sum(1 for t in layer_types if t == "full_attention")
                num_linear = sum(1 for t in layer_types if t != "full_attention")
            else:
                return 0

        has_mtp = (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.num_speculative_tokens > 0
        )
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens if has_mtp else 0
        )
        num_full_eff = num_full + (1 if has_mtp else 0)
        num_tensors = min(num_full_eff, num_linear)
        if num_tensors <= 0:
            return 0

        dt_map = {"bfloat16": 2, "float16": 2, "float32": 4, "int8": 1}
        model_dt = dt_map.get(str(getattr(mc, "dtype", "bfloat16")), 2)
        ssm_dt = dt_map.get(
            str(getattr(hf, "mamba_ssm_dtype", getattr(mc, "dtype", "float32"))), 4
        )

        lin_kh = getattr(hf, "linear_num_key_heads", 0)
        lin_vh = getattr(hf, "linear_num_value_heads", 0)
        lin_kd = getattr(hf, "linear_key_head_dim", 0)
        lin_vd = getattr(hf, "linear_value_head_dim", 0)
        conv_k = getattr(hf, "linear_conv_kernel_dim", 4)

        v_heads_per_rank = lin_vh / tp if tp else lin_vh
        ssm_size = int(v_heads_per_rank * lin_vd * lin_kd * ssm_dt)
        conv_dim = lin_kd * lin_kh * 2 + lin_vd * lin_vh
        conv_dim_per_rank = conv_dim / tp if tp else conv_dim
        conv_size = int((conv_k - 1 + num_spec) * conv_dim_per_rank * model_dt)
        mamba_total = conv_size + ssm_size

        if is_mla:
            kv_lora = getattr(hf, "kv_lora_rank", 0)
            qk_rope = getattr(hf, "qk_rope_head_dim", 0)
            attn_per_tok = (kv_lora + qk_rope) * 1 * model_dt
        else:
            head_dim = getattr(hf, "head_dim", 0) or (
                getattr(hf, "hidden_size", 0)
                // max(getattr(hf, "num_attention_heads", 1), 1)
            )
            kv_heads = getattr(
                hf, "num_key_value_heads", getattr(hf, "num_attention_heads", 0)
            )
            # GQA KV heads are divided by TP, replicated (min 1 per rank)
            # when there are fewer heads than ranks — mirrors vLLM's
            # ModelConfig.get_num_kv_heads.
            kv_heads_per_rank = max(1, kv_heads // tp) if tp else kv_heads
            attn_per_tok = 2 * head_dim * int(kv_heads_per_rank) * model_dt

        if not attn_per_tok:
            return 0

        bs = 0
        for g in kv_cache_config.kv_cache_groups:
            bs = max(bs, block_size_from_kv_cache_spec(g.kv_cache_spec))

        if not bs:
            # Derive block_size so the attention page also covers the mamba
            # state (vLLM 0.30 pads conv+ssm into the attention page). The
            # alignment kernel follows the attention type, not the platform.
            kernel = 128 if is_mla else 16
            ratio = -(-mamba_total // (kernel * attn_per_tok)) if attn_per_tok else 1
            bs = kernel * ratio

        if UCMHLALiteConnector.is_glm53_flash_architecture(vllm_config):
            # GLM-5.3-Flash: one block id spans two physical page families.
            # Main slots hold the MLA latent / KDA state page; small slots
            # (one per MLA layer) hold the indexer compressed K — entries =
            # bs / index_kpool, 132 B per entry on CUDA, 256 B on Ascend.
            # Main slot count follows the mamba grouping: CUDA round-robins
            # KDA into 4 groups over 11 per-layer slots; Ascend run-strides
            # into 3 groups (12/11/11) over 12 per-slot backings.
            is_ascend = current_platform.device_type == "npu"
            index_head_dim = int(getattr(hf, "index_head_dim", 0) or 0)
            index_kpool = int(getattr(hf, "index_kpool", 0) or 0)
            main_page = bs * attn_per_tok
            if index_head_dim and index_kpool and bs % index_kpool == 0:
                entries = bs // index_kpool
                entry_bytes = index_head_dim * 2 if is_ascend else index_head_dim + 4
                small_page = entries * entry_bytes
            else:
                small_page = 0
            main_slots = -(-num_linear // 3) if is_ascend else num_full_eff
            return main_slots * main_page + num_full_eff * small_page

        page_size = bs * attn_per_tok

        return num_tensors * page_size

    def get_block_size(self) -> int:
        return self.group_manager.lcm_block_size

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        self.requests_meta.pop(request.request_id, None)
        return False, None
