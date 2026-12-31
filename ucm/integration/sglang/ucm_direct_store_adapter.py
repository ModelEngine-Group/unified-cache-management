# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UCM Store V1 adapter used by SGLang's L1 external-cache linker."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import yaml

from ucm.integration.cache_slots import CacheSlots, SlotBounds
from ucm.integration.sglang.metrics import (
    _record_interface_duration,
    record_metrics,
)
from ucm.store.factory_v1 import UcmConnectorFactoryV1
from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1

logger = logging.getLogger(__name__)

_GIB = 1 << 30
_DEFAULT_CACHE_CAPACITY_GIB_PER_RANK = {
    "A2": 20,
    "A3": 10,
    "A5": 40,
    "CUDA": 30,
}
_DEFAULT_CACHE_FALLBACK_GIB_PER_RANK = 20


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _classify_ascend_device_family(value: object) -> str | None:
    if type(value) is int:
        if 220 <= value <= 225:
            return "A2"
        if 250 <= value <= 256:
            return "A3"
        if value == 260:
            return "A5"
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if "ascend950" in normalized or "950" in normalized:
            return "A5"
        if "910_93" in normalized or "910c" in normalized:
            return "A3"
        if "910b" in normalized:
            return "A2"
        if normalized in ("a2", "a3", "a5"):
            return normalized.upper()
    return None


def _get_cache_device_family(device_id: int = 0) -> str:
    """Detect the accelerator family using SGLang/PyTorch runtime info only."""
    sglang_is_npu = False
    sglang_is_cuda = False
    try:
        from sglang.srt.utils import is_cuda, is_npu

        sglang_is_npu = bool(is_npu())
        sglang_is_cuda = bool(is_cuda())
    except Exception:
        pass

    npu_mod = None
    try:
        import torch_npu  # type: ignore[import-not-found]

        candidate = getattr(torch_npu, "npu", None)
        if candidate is not None and (
            sglang_is_npu or getattr(candidate, "is_available", lambda: True)()
        ):
            npu_mod = candidate
    except Exception:
        pass
    if npu_mod is None:
        try:
            import torch

            candidate = getattr(torch, "npu", None)
            if candidate is not None and (
                sglang_is_npu or getattr(candidate, "is_available", lambda: False)()
            ):
                npu_mod = candidate
        except Exception:
            pass

    if npu_mod is not None or sglang_is_npu:
        if npu_mod is not None:
            for getter in (
                lambda: npu_mod.get_soc_version(),
                lambda: npu_mod.get_device_name(device_id),
                lambda: npu_mod.get_device_name(),
            ):
                try:
                    family = _classify_ascend_device_family(getter())
                    if family is not None:
                        return family
                except Exception:
                    continue
        return "unknown"

    if sglang_is_cuda:
        return "CUDA"

    try:
        import torch

        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            return "CUDA"
    except Exception:
        pass

    return "unknown"


@dataclass(frozen=True)
class _PreparedGroupRegistration:
    group: str
    members: tuple[UcmPoolMetadata, ...]
    page_size: int
    schema: tuple[tuple[int, int], ...]
    device_buffers: tuple[tuple[int, int], ...]
    layer_tensor_size_list: tuple[int, ...]
    layer_shard_size: int


@dataclass(frozen=True)
class _GroupCachePlan:
    device_family: str
    source: str
    per_rank_gib: int
    local_rank_size: int
    capacity_gib: int
    slot_bounds: SlotBounds
    registration_hint: str


@dataclass(frozen=True)
class UcmPoolMetadata:
    name: str
    pool_name: str
    source_pool: str
    store_group: str
    page_size: int
    layer_schemas: tuple[tuple[int, tuple[tuple[int, int], ...]], ...]
    device_buffers: tuple[tuple[int, int], ...]
    capacity_pages: int = 0


@dataclass(frozen=True)
class UcmLayerTransfer:
    store_group: str
    source_pool: str
    pools: tuple[str, ...]
    layers: tuple[int, ...]
    shard_size: int
    tensor_size_list: tuple[int, ...]
    page_keys: tuple[str, ...]
    # Eager I/O uses a contiguous (layer, page, fragment) uint64 array.
    # Loads can instead build one layer on submission; lookup needs no pointers.
    addresses: np.ndarray | None
    fragments: tuple[tuple[int, int], ...]
    hit_policy: str = "all_pages"
    address_builder: Callable[[int], np.ndarray] | None = None


@dataclass(frozen=True)
class _StoreTask:
    store: UcmKVStoreBaseV1
    task: Task
    # Keep address arrays alive until the native task is reaped.
    addresses: np.ndarray
    stats: dict | None = None


@dataclass(frozen=True)
class _PreparedPipelineTransfer:
    """SGLang-local fast path for the stock PipelineStore.

    IDs are encoded once per transfer. Native Load/Dump copy the submission
    descriptors before returning; address arrays and events are retained by
    the linker until tasks are reaped. Other Stores use their public methods.
    """

    store: Any
    ids: np.ndarray
    page_count: int
    task_type: type[Task]
    distribute_backend_load: bool

    def load_data(
        self, shard_index: int, addresses: np.ndarray, prerequisite_handle: int = 0
    ) -> Task:
        indexes = np.full(self.page_count, shard_index, dtype=np.uint64)
        return self.task_type(
            self.store.Load(
                self.ids,
                indexes,
                addresses,
                prerequisite_handle,
                self.distribute_backend_load,
            )
        )

    def dump_data(
        self,
        addresses: np.ndarray,
        shard_indexes: tuple[int, ...],
        prerequisite_handle: int = 0,
    ) -> Task:
        # Address rows are grouped by local shard, then page.
        rows = np.arange(len(addresses), dtype=np.uint64)
        indexes = np.asarray(shard_indexes, dtype=np.uint64)[rows // self.page_count]
        ids = self.ids.reshape(self.page_count, -1)[rows % self.page_count].reshape(-1)
        return self.task_type(
            self.store.Dump(ids, indexes, addresses, prerequisite_handle)
        )

    def dump_layer(
        self, shard_index: int, addresses: np.ndarray, prerequisite_handle: int
    ) -> Task:
        indexes = np.full(self.page_count, shard_index, dtype=np.uint64)
        return self.task_type(
            self.store.Dump(self.ids, indexes, addresses, prerequisite_handle)
        )


@dataclass(frozen=True)
class _PreparedStoreTransfer:
    transfer: UcmLayerTransfer
    store: UcmKVStoreBaseV1
    block_ids: list[bytes]
    shards_by_layer: dict[int, tuple[int, ...]]
    shard_indexes: tuple[int, ...]
    prepared_io: _PreparedPipelineTransfer | None = None


@dataclass(frozen=True)
class _TransferLayout:
    signature: tuple[object, ...]
    store: UcmKVStoreBaseV1
    tensor_count: int
    shards_by_layer: dict[int, tuple[int, ...]]


def _safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value))


class UcmDirectStoreAdapter:
    """Map SGLang device-address rows to UCM Store V1 operations.

    One Store is created during device-pool registration for each linker-selected
    ``store_group``. A Store block holds every fixed fragment for one page across
    the group's full logical-layer range.
    """

    def __init__(
        self,
        *,
        connector_name: str,
        module_path: str | None,
        store_config: dict[str, Any],
        identity: dict[str, Any],
    ) -> None:
        self._connector_name = connector_name
        self.metrics_enabled = False
        self.launch_config: dict[str, Any] = {}
        self._module_path = module_path
        self._identity = dict(identity)
        self._block_identity_prefix = self._identity_suffix()
        self._store_config = copy.deepcopy(store_config)
        self.store_pipeline = (
            store_config.get("store_pipeline")
            if connector_name == "UcmPipelineStore" and not module_path
            else None
        )
        self._layer_split_enabled = self._identity.get("layer_split_enabled", False)
        # Forward GPU events only for the stock Cache|Posix pipeline. Custom
        # Stores and other pipelines use the CPU-wait fallback.
        self.supports_transfer_prerequisite = (
            connector_name == "UcmPipelineStore"
            and not module_path
            and self._store_config.get("store_pipeline") == "Cache|Posix"
        )
        # Accepted for compatibility; loads now submit beyond the old window.
        self._store_config.pop("sglang_load_prefetch_layers", None)
        self._stores: dict[str, UcmKVStoreBaseV1] = {}
        self._lookup_store_signatures: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._schemas: dict[str, tuple[tuple[int, int], ...]] = {}
        self._transfer_layouts: dict[str, _TransferLayout] = {}
        self._pool_metadata: dict[str, UcmPoolMetadata] = {}
        self._backend_paths_by_group: dict[str, list[str]] = {}
        self._gc_capacity_by_group: dict[str, int] = {}
        self._cache_capacity_by_group: dict[str, int] = {}
        self._cache_plan_by_group: dict[str, _GroupCachePlan] = {}
        self._store_lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        identity: dict[str, Any],
    ) -> "UcmDirectStoreAdapter":
        config_file = config.get("UCM_CONFIG_FILE")
        if not config_file:
            if "config_file" in config:
                raise ValueError(
                    "linker_extra_config.config_file has been renamed to "
                    "linker_extra_config.UCM_CONFIG_FILE; update the linker config."
                )
            raise ValueError(
                "SGLang UCM linker requires linker_extra_config.UCM_CONFIG_FILE."
            )
        path = Path(config_file)
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream) or {}
        if not isinstance(document, dict):
            raise ValueError("UCM configuration YAML root must be a mapping.")
        connectors = document.get("ucm_connectors")
        if not isinstance(connectors, list) or len(connectors) != 1:
            raise ValueError(
                "SGLang UCM direct linker requires exactly one ucm_connectors entry."
            )
        connector = connectors[0]
        if not isinstance(connector, dict):
            raise ValueError("UCM connector entry must be a mapping.")
        name = connector.get("ucm_connector_name")
        store_config = connector.get("ucm_connector_config")
        if not isinstance(name, str) or not name:
            raise ValueError("UCM connector entry is missing ucm_connector_name.")
        if not isinstance(store_config, dict):
            raise ValueError("UCM connector entry is missing ucm_connector_config.")
        adapter = cls(
            connector_name=name,
            module_path=connector.get("ucm_connector_module_path"),
            store_config=store_config,
            identity=identity,
        )
        # Metrics options live beside ucm_connectors, never in a Store config.
        # Explicit linker options override the YAML, including false values.
        adapter.launch_config = {
            key: config.get(key, document.get(key))
            for key in ("enable_metrics", "metrics_config_path")
            if key in config or key in document
        }
        return adapter

    def _uses_stock_cache_pipeline(self) -> bool:
        if self._connector_name != "UcmPipelineStore" or self._module_path:
            return False
        pipeline = self._store_config.get("store_pipeline")
        return isinstance(pipeline, str) and "Cache" in pipeline.split("|")

    def _cache_local_rank_size(self) -> int:
        if self._identity.get("rank_replicated", False):
            raw = self._identity.get("cache_local_rank_size")
            if raw is None:
                raw = self._identity.get("tp_size", 1)
            rank_count = int(raw)
        else:
            rank_count = 1
        if rank_count <= 0:
            raise ValueError(f"Invalid Cache local_rank_size={rank_count}.")
        return rank_count

    def _resolve_cache_per_rank_capacity(self) -> tuple[int, str, str]:
        device_id = int(self._identity.get("device_id", 0))
        device_family = _get_cache_device_family(device_id)
        configured = self._store_config.get("cache_rank_capacity_gb", None)
        if configured is None:
            capacity = _DEFAULT_CACHE_CAPACITY_GIB_PER_RANK.get(
                device_family, _DEFAULT_CACHE_FALLBACK_GIB_PER_RANK
            )
            return capacity, "default", device_family
        if type(configured) is not int or configured < 1:
            raise ValueError(
                "cache_rank_capacity_gb must be a positive integer, "
                f"got {configured!r}."
            )
        return configured, "configured", device_family

    @staticmethod
    def _group_weights(by_group: dict[str, list[UcmPoolMetadata]]) -> dict[str, int]:
        weights: dict[str, int] = {}
        for group, members in sorted(by_group.items()):
            ordered_members = sorted(
                members, key=lambda item: getattr(item, "name", "")
            )
            pages = ordered_members[0].capacity_pages
            block_bytes = sum(
                int(size)
                for member in ordered_members
                for _, schema in member.layer_schemas
                for size, _ in schema
            )
            weights[group] = pages * block_bytes
        return weights

    @staticmethod
    def _allocate_weighted_budget(
        total: int, weights: dict[str, int], *, budget_name: str
    ) -> dict[str, int]:
        weight_total = sum(weights.values())
        if weight_total <= 0 or any(weight < 0 for weight in weights.values()):
            raise ValueError(
                f"Cannot split {budget_name}: Store groups have no positive "
                "estimated pool capacity. Check pool capacity_pages and layer_schemas."
            )
        capacities = {
            group: total * weight // weight_total for group, weight in weights.items()
        }
        leftover = total - sum(capacities.values())
        order = sorted(weights, key=lambda g: (-(total * weights[g] % weight_total), g))
        for group in order[:leftover]:
            capacities[group] += 1
        return capacities

    def _estimate_gc_capacities(
        self, by_group: dict[str, list[UcmPoolMetadata]]
    ) -> dict[str, int]:
        """Split the configured total GiB by logical pages and block bytes."""
        configured = self._store_config.get("posix_capacity_gb", 0)
        total = int(configured or 0)
        if total < 0:
            raise ValueError("posix_capacity_gb must be non-negative")
        if not total or not by_group:
            return {}

        weights = self._group_weights(by_group)
        capacities = self._allocate_weighted_budget(
            total, weights, budget_name="posix_capacity_gb"
        )
        for group in weights:
            logger.info(
                "SGLang UCM GC capacity group=%s estimated_bytes=%d capacity_gb=%d",
                group,
                weights[group],
                capacities[group],
            )
        return capacities

    @staticmethod
    def _store_suffix(
        pool_names: set[str], tensor_size_list: tuple[int, ...]
    ) -> str | None:
        if pool_names == {"swa"}:
            return f"swa{len(tensor_size_list)}"
        if "deepseek_v4_c1" in pool_names:
            return "c1"
        if "deepseek_v4_c2" in pool_names:
            return "c2"
        return None

    def _cache_slot_bounds(self, pool: UcmPoolMetadata, ranks: int) -> SlotBounds:
        if CacheSlots.is_memory_only(self._store_config):
            return CacheSlots(0, 0).bounds(self._store_config, ranks)

        # Load submits one task per layer shard. Direct save batches the local
        # layer shards of a page, including the auxiliary pools of a tail owner.
        page = pool.page_size
        context = max(0, self._identity.get("context_tokens", 0))
        step = max(0, self._identity.get("step_tokens", 0))
        pages = _ceil_div(context, page)
        step_pages = _ceil_div(step, page)
        source = pool.source_pool.rsplit(".", 1)[-1].lower()
        if source == "swa":
            window = self._identity.get("window_tokens", 0)
            if window <= 0:
                logger.warning(
                    "Cache2: unknown SWA window for %s, cannot size the full tail.",
                    pool.store_group,
                )
            pages = _ceil_div(max(0, window), page)
        elif source == "mamba":
            pages = 1

        layerwise = self._identity.get("layerwise_save", False)
        writers = ranks if source == "kv" and not layerwise else 1
        slots = CacheSlots.estimate(pages, step_pages, ranks, dump_ranks=writers)
        return slots.bounds(self._store_config, ranks, len(pool.layer_schemas))

    def _plan_cache_capacities(
        self,
        by_group: dict[str, list[UcmPoolMetadata]],
        shard_sizes_by_group: dict[str, int],
    ) -> tuple[dict[str, int], dict[str, _GroupCachePlan]]:
        """Plan per-group Cache2 domain capacities from the worker's per-rank budget."""
        if not self._uses_stock_cache_pipeline() or not by_group:
            return {}, {}

        per_rank_gib, source, device_family = self._resolve_cache_per_rank_capacity()
        if self._store_config.get("cache_buffer_capacity_gb") is not None:
            logger.warning(
                "cache_buffer_capacity_gb is deprecated and ignored; configure "
                "per-rank capacity with cache_rank_capacity_gb instead "
                "(using %dGiB(%s) per rank).",
                per_rank_gib,
                source,
            )
        rank_count = self._cache_local_rank_size()
        domain_budget = per_rank_gib * rank_count
        if not CacheSlots.is_memory_only(self._store_config) and (
            not self._identity.get("context_tokens")
            or not self._identity.get("step_tokens")
        ):
            logger.warning(
                "Incomplete SGLang Cache2 sizing hints: context_tokens=%s step_tokens=%s. "
                "Only known slot requirements will be checked.",
                self._identity.get("context_tokens"),
                self._identity.get("step_tokens"),
            )
        bounds_by_group = {}
        min_by_group: dict[str, int] = {}
        load_by_group: dict[str, int] = {}
        for group in sorted(by_group):
            shard_size = shard_sizes_by_group[group]
            if shard_size <= 0:
                raise ValueError(f"UCM store group {group} has no valid fragments.")
            bounds = self._cache_slot_bounds(by_group[group][0], rank_count)
            bounds_by_group[group] = bounds
            slot_bytes = rank_count * shard_size
            min_by_group[group] = _ceil_div(bounds.minimum * slot_bytes, _GIB)
            load_by_group[group] = _ceil_div(
                max(bounds.minimum, bounds.load) * slot_bytes, _GIB
            )

        min_total = sum(min_by_group.values())
        if domain_budget < min_total:
            required_per_rank = _ceil_div(min_total, rank_count)
            group_mins = ", ".join(
                f"{group}={min_gib} GiB" for group, min_gib in min_by_group.items()
            )
            raise ValueError(
                f"Cache domain budget {domain_budget} GiB "
                f"(cache_rank_capacity_gb={per_rank_gib}, "
                f"local_rank_size={rank_count}) is smaller than the minimum "
                f"required total {min_total} GiB across Store groups "
                f"({group_mins}). Set cache_rank_capacity_gb to at "
                f"least {required_per_rank} GiB."
            )

        # Preserve the existing split when every group can fit its longest Load.
        # Otherwise reserve only the physical floors before weighting the rest.
        load_total = sum(load_by_group.values())
        base = load_by_group if domain_budget >= load_total else min_by_group
        weights = self._group_weights(by_group)
        remaining = domain_budget - sum(base.values())
        if remaining == 0:
            capacities = dict(base)
        else:
            extra = self._allocate_weighted_budget(
                remaining,
                weights,
                budget_name="cache_rank_capacity_gb",
            )
            capacities = {group: base[group] + extra[group] for group in base}

        # Express both estimates in the user's single per-rank budget. After
        # funding Loads, each group gets its weighted share of the remainder.
        # Round up so the estimate does not depend on winning a remainder tie.
        hint = ""
        if all(bounds.load for bounds in bounds_by_group.values()):
            recommended_gib = None
            if self._identity.get("step_tokens") and all(
                w > 0 for w in weights.values()
            ):
                total_weight = sum(weights.values())
                extra_needed = 0
                for group, bounds in bounds_by_group.items():
                    target = _ceil_div(
                        bounds.recommended * rank_count * shard_sizes_by_group[group],
                        _GIB,
                    )
                    extra_needed = max(
                        extra_needed,
                        _ceil_div(
                            (target - load_by_group[group]) * total_weight,
                            weights[group],
                        ),
                    )
                recommended_gib = _ceil_div(load_total + extra_needed, rank_count)
            hint = CacheSlots.capacity_hint(
                "all Store groups", _ceil_div(load_total, rank_count), recommended_gib
            )

        for group, bounds in bounds_by_group.items():
            shard_size = shard_sizes_by_group[group]
            available = capacities[group] * _GIB // rank_count // shard_size
            if available < bounds.load:
                logger.warning(
                    "Cache2 %s has %d slots/rank, below the estimated %d for a single Load. "
                    "Long cache-hit requests may time out waiting for slots.%s",
                    group,
                    available,
                    bounds.load,
                    hint or " Consider increasing cache_rank_capacity_gb.",
                )
            elif available < bounds.recommended:
                logger.warning(
                    "Cache2 %s has %d slots/rank, below the recommended minimum of %d "
                    "for Load plus 8 Dump steps (max_prefill_tokens=%s). "
                    "Slow writes may delay Load.",
                    group,
                    available,
                    bounds.recommended,
                    self._identity.get("step_tokens"),
                )

        plans = {
            group: _GroupCachePlan(
                device_family=device_family,
                source=source,
                per_rank_gib=per_rank_gib,
                local_rank_size=rank_count,
                capacity_gib=capacities[group],
                slot_bounds=bounds_by_group[group],
                registration_hint=hint,
            )
            for group in min_by_group
        }
        return capacities, plans

    @staticmethod
    def _prepare_group_registration(
        group: str, members: list[UcmPoolMetadata]
    ) -> _PreparedGroupRegistration:
        ordered_members = tuple(sorted(members, key=lambda item: item.name))
        schemas_by_member = {
            member.name: dict(member.layer_schemas) for member in ordered_members
        }
        layer_sets = {tuple(schemas) for schemas in schemas_by_member.values()}
        if len(layer_sets) != 1:
            raise ValueError("inconsistent logical layers")
        layers = next(iter(layer_sets), ())
        if not layers:
            raise ValueError("no logical layers")
        page_sizes = {member.page_size for member in ordered_members}
        if len(page_sizes) != 1:
            raise ValueError(f"inconsistent page sizes: {sorted(page_sizes)}")
        schema = tuple(
            (int(size), 0)
            for layer in layers
            for member in ordered_members
            for size, _ in schemas_by_member[member.name][layer]
        )
        device_buffers = tuple(
            dict.fromkeys(
                buffer for member in ordered_members for buffer in member.device_buffers
            )
        )
        if not device_buffers:
            raise ValueError("no device buffers")
        layer_tensor_size_list = tuple(
            int(size)
            for member in ordered_members
            for size, _ in schemas_by_member[member.name][layers[0]]
        )
        layer_shard_size = sum(layer_tensor_size_list)
        return _PreparedGroupRegistration(
            group=group,
            members=ordered_members,
            page_size=next(iter(page_sizes)),
            schema=schema,
            device_buffers=device_buffers,
            layer_tensor_size_list=layer_tensor_size_list,
            layer_shard_size=layer_shard_size,
        )

    @_record_interface_duration
    def register_device_pools(self, pools: list[UcmPoolMetadata]) -> None:
        for pool in pools:
            previous = self._pool_metadata.get(pool.name)
            if previous is not None and previous != pool:
                raise ValueError(
                    f"Conflicting UCM metadata for device pool {pool.name}."
                )
            self._pool_metadata[pool.name] = pool
        by_group: dict[str, list[UcmPoolMetadata]] = {}
        for pool in self._pool_metadata.values():
            by_group.setdefault(pool.store_group, []).append(pool)
        suffixes: set[str] = set()
        prepared_groups: list[_PreparedGroupRegistration] = []
        shard_sizes_by_group: dict[str, int] = {}
        for group, members in by_group.items():
            try:
                prepared = self._prepare_group_registration(group, members)
            except Exception as exc:
                logger.exception(
                    "Failed to register UCM pool group=%s source=%s pools=%s error=%r",
                    group,
                    members[0].source_pool,
                    [member.pool_name for member in members],
                    exc,
                )
                raise
            prepared_groups.append(prepared)
            shard_sizes_by_group[group] = prepared.layer_shard_size

        self._gc_capacity_by_group = self._estimate_gc_capacities(by_group)
        self._cache_capacity_by_group, self._cache_plan_by_group = (
            self._plan_cache_capacities(by_group, shard_sizes_by_group)
        )
        self._backend_paths_by_group = self._prepare_backend_paths(by_group)

        for prepared in prepared_groups:
            group = prepared.group
            members = prepared.members
            try:
                logger.info(
                    "UCM register pool group=%s source=%s pools=%s page_size=%d "
                    "tensors=%d page_block_bytes=%d buffers=%d "
                    "buffer_bytes=%d.",
                    group,
                    members[0].source_pool,
                    [member.pool_name for member in members],
                    prepared.page_size,
                    len(prepared.schema),
                    sum(size for size, _ in prepared.schema),
                    len(prepared.device_buffers),
                    sum(size for _, size in prepared.device_buffers),
                )
                pool_names = {member.pool_name for member in members}
                suffix = self._store_suffix(pool_names, prepared.layer_tensor_size_list)
                if suffix is not None:
                    if suffix in suffixes:
                        raise ValueError(f"Duplicate Store suffix {suffix} for {group}")
                    suffixes.add(suffix)
                self._ensure_store_schema(
                    group,
                    prepared.schema,
                    prepared.device_buffers,
                    shard_size=prepared.layer_shard_size,
                    tensor_size_list=prepared.layer_tensor_size_list,
                    suffix=suffix,
                )
            except Exception as exc:
                logger.exception(
                    "Failed to register UCM pool group=%s source=%s pools=%s error=%r",
                    group,
                    members[0].source_pool,
                    [member.pool_name for member in members],
                    exc,
                )
                raise

    def _identity_suffix(self) -> str:
        model = str(self._identity.get("model") or "model")
        model_slug = _safe_name(model).strip("._-")[:48] or "model"
        model_fingerprint = hashlib.sha256(model.encode("utf-8")).hexdigest()[:16]
        parts = [
            f"{model_slug}-{model_fingerprint}",
            f"pp{int(self._identity.get('pp_rank', 0))}",
        ]
        if not self._identity.get("rank_replicated", False):
            parts.append(f"tp{int(self._identity.get('tp_rank', 0))}")
        return "_".join(parts)

    def _store_unique_id(
        self,
        store_group: str,
        *,
        schema: tuple[tuple[int, int], ...],
        shard_size: int,
        tensor_size_list: tuple[int, ...],
        block_size: int,
    ) -> str:
        """Return a bounded, deterministic ID for Cache/Fake shm objects.

        The C++ backends prepend ``uc_shm_cache_`` or ``uc_shm_fake_`` to this
        value. Hash the sharing identity and tensor layout together with
        ``store_group``: its base name contains the shortest pool name, shard
        bytes and shard count. Only colliding base names gain a layout suffix;
        the full tensor layout is always included in this ID.
        """
        identity = {
            "model": str(self._identity.get("model") or "model"),
            "pp_rank": int(self._identity.get("pp_rank", 0)),
            "pp_size": int(self._identity.get("pp_size", 1)),
            "cp_rank": int(self._identity.get("attn_cp_rank", 0)),
            "cp_size": int(self._identity.get("attn_cp_size", 1)),
            "tp_size": int(self._identity.get("tp_size", 1)),
            "dp_rank": int(self._identity.get("dp_rank", 0)),
            "attn_dp_rank": int(self._identity.get("attn_dp_rank", 0)),
            "rank_replicated": bool(self._identity.get("rank_replicated", False)),
        }
        # Replicated TP ranks intentionally share one shm object.  Non-
        # replicated ranks require separate namespaces, matching _identity_suffix.
        if not identity["rank_replicated"]:
            identity["tp_rank"] = int(self._identity.get("tp_rank", 0))
        layout = {
            "store_group": str(store_group),
            "schema": [[int(size), int(offset)] for size, offset in schema],
            "shard_size": int(shard_size),
            "tensor_size_list": [int(size) for size in tensor_size_list],
            "block_size": int(block_size),
        }
        canonical = json.dumps(
            {"identity": identity, "layout": layout},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _schema(transfer: UcmLayerTransfer) -> tuple[tuple[int, int], ...]:
        raw_schema = tuple(
            (int(size), int(offset)) for size, offset in transfer.fragments
        )
        # Tensor sizes are validated centrally when creating the Store.
        # Offsets are discarded below, so check them before normalization.
        if any(offset < 0 for _, offset in raw_schema):
            raise ValueError(
                f"UCM transfer {transfer.store_group} has an invalid fragment schema."
            )
        # Range offsets select each source layer in SGLang's packed pool. The
        # UCM block represents one full page, so its fixed tensor layout is the
        # ordered fragments for every layer in the page.
        return tuple((size, 0) for size, _ in raw_schema)

    def _prepare_backend_paths(self, groups: Iterable[str]) -> dict[str, list[str]]:
        configured = self._store_config.get("storage_backends")
        if isinstance(configured, str):
            roots = [item for item in configured.split(":") if item]
        elif isinstance(configured, (list, tuple)):
            roots = [str(item) for item in configured]
        else:
            raise ValueError("UCM connector config requires storage_backends.")
        if not roots:
            raise ValueError("UCM connector config has no storage_backends.")
        return {
            group: [str(Path(root) / "sglang_linker" / group) for root in roots]
            for group in groups
        }

    def _ensure_store_schema(
        self,
        store_group: str,
        schema: tuple[tuple[int, int], ...],
        device_buffers: tuple[tuple[int, int], ...] = (),
        *,
        shard_size: int,
        tensor_size_list: tuple[int, ...],
        suffix: str | None = None,
    ) -> UcmKVStoreBaseV1:
        with self._store_lock:
            existing_schema = self._schemas.get(store_group)
            if existing_schema is not None and existing_schema != schema:
                raise ValueError(
                    "One UCM store group must have a fixed page/layer schema: "
                    f"group={store_group}."
                )
            existing = self._stores.get(store_group)
            if existing is not None:
                return existing

            if not schema or any(size <= 0 for size, _ in schema):
                raise ValueError(
                    f"UCM store group {store_group} has no valid fragments."
                )
            self._schemas[store_group] = schema

            tensor_size_list = [int(size) for size in tensor_size_list]
            payload_size = sum(size for size, _ in schema)
            if not tensor_size_list or sum(tensor_size_list) != shard_size:
                raise ValueError(
                    "Store tensor_size_list must describe exactly one shard: "
                    f"group={store_group} tensor_size_list={tensor_size_list} "
                    f"shard_size={shard_size}."
                )
            if shard_size <= 0 or payload_size % shard_size:
                raise ValueError(
                    "Store block_size must be an integer number of shards: "
                    f"group={store_group} shard_size={shard_size} "
                    f"block_size={payload_size}."
                )
            if self._layer_split_enabled:
                shared_block_size = self._identity["num_layers"] * shard_size
                if (
                    tuple(tensor_size_list) != self._identity["tensor_size_list"]
                    or payload_size > shared_block_size
                ):
                    raise ValueError(
                        f"Invalid shared DSA page schema for {store_group}."
                    )
                payload_size = shared_block_size
            store_config = copy.deepcopy(self._store_config)
            if store_group in self._gc_capacity_by_group:
                store_config["posix_capacity_gb"] = self._gc_capacity_by_group[
                    store_group
                ]
            cache_plan = self._cache_plan_by_group.get(store_group)
            if store_group in self._cache_capacity_by_group:
                store_config.pop("cache_rank_capacity_gb", None)
                store_config["cache_buffer_capacity_gb"] = (
                    self._cache_capacity_by_group[store_group]
                )
            store_config["storage_backends"] = list(
                self._backend_paths_by_group[store_group]
            )
            for backend in store_config["storage_backends"]:
                Path(backend).mkdir(parents=True, exist_ok=True)
            # ``unique_id`` is used in Cache/Fake POSIX shared-memory names.
            # Keep it bounded and include the actual layout so incompatible
            # Stores cannot accidentally attach to the same shared buffer.
            store_config["unique_id"] = self._store_unique_id(
                store_group,
                schema=schema,
                shard_size=shard_size,
                tensor_size_list=tuple(tensor_size_list),
                block_size=payload_size,
            )
            if suffix is not None:
                store_config["unique_id"] += f"_{suffix}"
            store_config["tensor_layout"] = "sglang_l1"
            store_config["tensor_size_list"] = tensor_size_list
            # CacheStore treats a scalar tensor_size as higher priority than
            # tensor_size_list. Do not collapse a composite DSA payload such
            # as [indexer_bytes, kv_bytes] into one contiguous tensor here.
            # Pipeline backends that need a scalar set it on their private
            # downstream configuration (for example, Posix uses shard_size).
            store_config["shard_size"] = shard_size
            store_config["block_size"] = payload_size
            store_config["device_id"] = int(self._identity.get("device_id", 0))
            # Nominate DP0 / attention-DP0 / TP0 as the GC contender.
            # Posix's directory lease coordinates contenders across PP/CP
            # groups and other processes sharing the backend.
            gc_enabled = store_config.get("posix_gc_enable", True)
            if not isinstance(gc_enabled, bool):
                raise ValueError("posix_gc_enable must be a boolean")
            gc_owner = (
                int(self._identity.get("dp_rank", 0)) == 0
                and int(self._identity.get("attn_dp_rank", 0)) == 0
                and int(self._identity.get("tp_rank", 0)) == 0
            )
            store_config["posix_gc_enable"] = gc_enabled and gc_owner
            # For now, only the GC owner tracks Posix lookup hotness. Other
            # lookup owners may access different files or storage backends.
            store_config["posix_hotness_enable"] = (
                store_config["posix_gc_enable"]
                and int(store_config.get("posix_capacity_gb", 0) or 0) > 0
            )
            store_config["gpu_kv_buffer_addrs"] = [
                address for address, _ in device_buffers
            ]
            store_config["gpu_kv_buffer_sizes"] = [size for _, size in device_buffers]
            store_config["local_rank_size"] = (
                cache_plan.local_rank_size
                if cache_plan is not None
                else self._cache_local_rank_size()
            )
            if cache_plan is not None:
                if cache_plan.registration_hint:
                    store_config["cache_registration_hint"] = (
                        cache_plan.registration_hint
                    )
                logger.info(
                    "Cache capacity: platform=%s per_rank=%dGiB(%s) local_ranks=%d "
                    "store=%s capacity=%dGiB %s",
                    cache_plan.device_family,
                    cache_plan.per_rank_gib,
                    cache_plan.source,
                    cache_plan.local_rank_size,
                    store_group,
                    cache_plan.capacity_gib,
                    cache_plan.slot_bounds.log_fields(
                        cache_plan.capacity_gib
                        * _GIB
                        // shard_size
                        // cache_plan.local_rank_size
                    ),
                )
            logger.info(
                "Creating SGLang UCM Store group=%s fragments=%d "
                "page_shard_bytes=%d page_block_bytes=%d layers=%d buffers=%d.",
                store_group,
                len(tensor_size_list),
                shard_size,
                payload_size,
                payload_size // shard_size,
                len(device_buffers),
            )
            logger.info(
                "SGLang UCM Posix GC group=%s enabled=%s capacity_gb=%s "
                "dp_rank=%d attn_dp_rank=%d tp_rank=%d",
                store_group,
                store_config["posix_gc_enable"],
                store_config.get("posix_capacity_gb", 0),
                int(self._identity.get("dp_rank", 0)),
                int(self._identity.get("attn_dp_rank", 0)),
                int(self._identity.get("tp_rank", 0)),
            )
            store = UcmConnectorFactoryV1.create_connector(
                self._connector_name, store_config, self._module_path
            )
            self._stores[store_group] = store
            self._lookup_store_signatures[store_group] = (
                store_config["unique_id"],
                tuple(store_config["storage_backends"]),
            )
            return store

    def _block_ids(
        self, transfer: UcmLayerTransfer, page_keys: Iterable[str] | None = None
    ) -> list[bytes]:
        keys = transfer.page_keys if page_keys is None else page_keys
        prefix = f"{self._block_identity_prefix}|{transfer.store_group}|"
        return [hashlib.md5(f"{prefix}{key}".encode("utf-8")).digest() for key in keys]

    @staticmethod
    def _is_trailing(transfer: UcmLayerTransfer) -> bool:
        return str(transfer.hit_policy) == "trailing_pages"

    @staticmethod
    def _apply_trailing_hit_policy(
        candidates: list[int], exists: list[bool], transfer: UcmLayerTransfer
    ) -> list[int]:
        prefix = [0]
        for present in exists:
            prefix.append(prefix[-1] + int(bool(present)))
        trailing = max(1, len(transfer.page_keys))
        return [
            end
            for end in candidates
            if prefix[end] - prefix[max(0, end - trailing)]
            == end - max(0, end - trailing)
        ]

    def lookup(
        self,
        transfers: list[UcmLayerTransfer],
        page_keys: list[str],
        *,
        resume_from_pages: int = 0,
    ) -> list[int]:
        if not transfers or not page_keys:
            return []
        candidates = list(range(1, len(page_keys) + 1))
        for transfer in transfers:
            try:
                store = self._transfer_layout(transfer).store
                keys = page_keys[: candidates[-1]]
                # ALL_PAGES rechecks the last jointly hit page, then probes
                # the tail.
                # TRAILING_PAGES can have sparse valid boundaries and must
                # still inspect its complete candidate range.
                if self._is_trailing(transfer):
                    exists = [
                        bool(value)
                        for value in store.lookup(self._block_ids(transfer, keys))
                    ]
                    if len(exists) != len(keys):
                        raise RuntimeError(f"expected={len(keys)} actual={len(exists)}")
                    candidates = self._apply_trailing_hit_policy(
                        candidates, exists, transfer
                    )
                else:
                    # Resume assumes the earlier hit pages remain present.
                    # If Posix GC evicts an earlier page while the last hit
                    # page survives, this check can overestimate the restorable
                    # prefix and a later load can fail at the layer wait.
                    # SGLang 0.5.20/0.5.21 have no request-level load-failure path.
                    # A miss on the checked boundary still triggers a full
                    # prefix lookup below; earlier holes are not detected here.
                    start = (
                        resume_from_pages - 1
                        if 0 < resume_from_pages <= len(keys)
                        else 0
                    )
                    query_keys = keys[start:]
                    # ALL_PAGES needs only the contiguous hit length. Native
                    # stores can stop at the first miss without returning a
                    # bool for every page.
                    found = (
                        store.lookup_on_prefix(self._block_ids(transfer, query_keys))
                        + 1
                    )
                    if not 0 <= found <= len(query_keys):
                        raise RuntimeError(
                            f"invalid prefix hit count={found} pages={len(query_keys)}"
                        )
                    if start and found == 0:
                        if self.metrics_enabled:
                            record_metrics({"linker_lookup_fallback_total": 1})
                        # The previous boundary vanished; rebuild from page 0.
                        found = (
                            store.lookup_on_prefix(self._block_ids(transfer, keys)) + 1
                        )
                        if not 0 <= found <= len(keys):
                            raise RuntimeError(
                                f"invalid prefix hit count={found} pages={len(keys)}"
                            )
                        start = 0
                    boundary = start + found
                    candidates = [end for end in candidates if end <= boundary]
                if not candidates:
                    return []
            except Exception as exc:
                logger.exception(
                    "UCM lookup failed: group=%s source=%s layers=%s pools=%s "
                    "pages=%d error=%r",
                    transfer.store_group,
                    transfer.source_pool,
                    transfer.layers,
                    transfer.pools,
                    len(page_keys),
                    exc,
                )
                raise
        return candidates

    def _transfer_layout(self, transfer: UcmLayerTransfer) -> _TransferLayout:
        signature = (
            transfer.layers,
            transfer.fragments,
            transfer.tensor_size_list,
            transfer.shard_size,
        )
        with self._store_lock:
            cached = self._transfer_layouts.get(transfer.store_group)
        if cached is not None:
            if cached.signature != signature:
                raise ValueError(
                    f"UCM group {transfer.store_group} changed its layout."
                )
            return cached

        schema = self._schema(transfer)
        tensor_count = len(transfer.tensor_size_list)
        if not tensor_count or len(schema) != len(transfer.layers) * tensor_count:
            raise ValueError("layer count/address schema mismatch")
        if transfer.shard_size != sum(transfer.tensor_size_list):
            raise ValueError("tensor sizes do not match shard size")
        shard_indices: dict[int, list[int]] = {}
        for index, layer in enumerate(transfer.layers):
            start = index * tensor_count
            sizes = tuple(size for size, _ in schema[start : start + tensor_count])
            if sizes != transfer.tensor_size_list:
                raise ValueError(
                    f"UCM group {transfer.store_group} layer={layer} "
                    "does not match the Store shard schema."
                )
            shard_indices.setdefault(layer, []).append(index)
        layout = _TransferLayout(
            signature=signature,
            store=self._ensure_store_schema(
                transfer.store_group,
                schema,
                shard_size=transfer.shard_size,
                tensor_size_list=transfer.tensor_size_list,
            ),
            tensor_count=tensor_count,
            shards_by_layer={
                layer: tuple(indices) for layer, indices in shard_indices.items()
            },
        )
        with self._store_lock:
            cached = self._transfer_layouts.setdefault(transfer.store_group, layout)
        if cached.signature != signature:
            raise ValueError(f"UCM group {transfer.store_group} changed its layout.")
        return cached

    def _prepare_pipeline_io(
        self, store: UcmKVStoreBaseV1, block_ids: list[bytes]
    ) -> _PreparedPipelineTransfer | None:
        if self._connector_name != "UcmPipelineStore" or self._module_path:
            return None
        # Do not bypass public methods of custom Stores or subclasses.
        from ucm.store.pipeline.connector import (
            UcmPipelineStore,
            UcmPipelineStoreTransTask,
        )

        if type(store) is not UcmPipelineStore:
            return None
        return _PreparedPipelineTransfer(
            store.store_,
            np.frombuffer(b"".join(block_ids), dtype=np.uint8),
            len(block_ids),
            UcmPipelineStoreTransTask,
            bool(self._identity.get("rank_replicated", False)),
        )

    def _prepare_transfers(
        self, transfers: list[UcmLayerTransfer], *, is_offload: bool
    ) -> list[_PreparedStoreTransfer]:
        prepared: list[_PreparedStoreTransfer] = []
        for transfer in transfers:
            try:
                layout = self._transfer_layout(transfer)
                addresses = transfer.addresses
                if addresses is None:
                    if transfer.address_builder is None:
                        raise ValueError("address/schema mismatch")
                elif (
                    not isinstance(addresses, np.ndarray)
                    or addresses.shape
                    != (
                        len(transfer.layers),
                        len(transfer.page_keys),
                        layout.tensor_count,
                    )
                    or addresses.dtype != np.uint64
                    or not addresses.flags.c_contiguous
                ):
                    raise ValueError("address/schema mismatch")
                block_ids = self._block_ids(transfer)
                if not self._layer_split_enabled:
                    shard_indexes = tuple(range(len(transfer.layers)))
                else:
                    shard_indexes = transfer.layers
                    layer_count = self._identity["num_layers"]
                    if any(not 0 <= layer < layer_count for layer in shard_indexes):
                        raise ValueError("DSA layer is outside the shared ASU page.")
                prepared.append(
                    _PreparedStoreTransfer(
                        transfer=transfer,
                        store=layout.store,
                        block_ids=block_ids,
                        shards_by_layer=layout.shards_by_layer,
                        shard_indexes=shard_indexes,
                        prepared_io=self._prepare_pipeline_io(layout.store, block_ids),
                    )
                )
            except Exception as exc:
                logger.exception(
                    "UCM %s prepare failed: group=%s source=%s layers=%s pools=%s "
                    "pages=%d error=%r",
                    "offload" if is_offload else "load",
                    transfer.store_group,
                    transfer.source_pool,
                    transfer.layers,
                    transfer.pools,
                    len(transfer.page_keys),
                    exc,
                )
                raise
        return prepared

    def _prepare_layer_transfers(
        self, transfers: list[UcmLayerTransfer], *, is_offload: bool
    ) -> dict[int, list[_PreparedStoreTransfer]]:
        by_layer: dict[int, list[_PreparedStoreTransfer]] = {}
        for item in self._prepare_transfers(transfers, is_offload=is_offload):
            for layer in item.shards_by_layer:
                by_layer.setdefault(layer, []).append(item)
        return by_layer

    @_record_interface_duration
    def prepare_load(
        self, transfers: list[UcmLayerTransfer]
    ) -> dict[int, list[_PreparedStoreTransfer]]:
        return self._prepare_layer_transfers(transfers, is_offload=False)

    def prepare_offload(
        self, transfers: list[UcmLayerTransfer]
    ) -> dict[int, list[_PreparedStoreTransfer]]:
        return self._prepare_layer_transfers(transfers, is_offload=True)

    def submit_prepared_offload_layer(
        self,
        prepared: dict[int, list[_PreparedStoreTransfer]],
        logical_layer: int,
        prerequisite_handle: int = 0,
    ) -> tuple[list[_StoreTask], Exception | None]:
        tasks = []
        for item in prepared.get(logical_layer, ()):
            transfer = item.transfer
            try:
                for shard in item.shards_by_layer[logical_layer]:
                    addresses = (
                        transfer.address_builder(shard)
                        if transfer.address_builder is not None
                        else transfer.addresses[shard]
                    )
                    remote_shard = item.shard_indexes[shard]
                    if item.prepared_io is not None:
                        task = item.prepared_io.dump_layer(
                            remote_shard, addresses, prerequisite_handle
                        )
                    else:
                        options = (
                            {"prerequisite_handle": prerequisite_handle}
                            if prerequisite_handle
                            else {}
                        )
                        task = item.store.dump_data(
                            item.block_ids,
                            [remote_shard] * len(item.block_ids),
                            addresses,
                            **options,
                        )
                    tasks.append(_StoreTask(item.store, task, addresses))
            except Exception as error:  # noqa: BLE001
                # The waiter owns any handles already submitted for this layer.
                return tasks, error
        return tasks, None

    def _submit_dump(
        self,
        item: _PreparedStoreTransfer,
        tasks: list[_StoreTask],
        prerequisite_handle: int,
    ) -> None:
        transfer = item.transfer
        addresses = transfer.addresses.reshape(-1, len(transfer.tensor_size_list))
        if not len(addresses):
            return
        # One task writes every layer shard of each page. Pages count page keys;
        # only the byte count scales with the number of Store shards.
        stats = self._io_stats(
            True,
            len(transfer.page_keys),
            len(addresses) * transfer.shard_size,
        )
        try:
            if item.prepared_io is not None:
                task = item.prepared_io.dump_data(
                    addresses, item.shard_indexes, prerequisite_handle
                )
            else:
                # Keep custom Stores on their public interface. Native Pipeline
                # consumes these descriptors before returning the task handle.
                page_count = len(item.block_ids)
                rows = range(len(addresses))
                block_ids = [item.block_ids[row % page_count] for row in rows]
                indexes = [item.shard_indexes[row // page_count] for row in rows]
                task = (
                    item.store.dump_data(
                        block_ids,
                        indexes,
                        addresses,
                        prerequisite_handle=prerequisite_handle,
                    )
                    if prerequisite_handle
                    else item.store.dump_data(block_ids, indexes, addresses)
                )
            tasks.append(_StoreTask(item.store, task, addresses, stats))
        except BaseException:
            self._finish_io_stats(stats, "submit")
            raise

    def _submit_prepared(
        self,
        prepared: list[_PreparedStoreTransfer],
        *,
        is_offload: bool,
        logical_layer: int | None = None,
        prerequisite_handle: int = 0,
    ) -> list[_StoreTask]:
        tasks: list[_StoreTask] = []
        for item in prepared:
            transfer = item.transfer
            try:
                if is_offload:
                    # Submit one task per node/group; Cache owns buffer management.
                    self._submit_dump(item, tasks, prerequisite_handle)
                    continue
                target = (
                    item.prepared_io if item.prepared_io is not None else item.store
                )
                operation = target.load_data
                transfer_options: dict[str, Any] = {}
                if prerequisite_handle:
                    transfer_options["prerequisite_handle"] = prerequisite_handle
                if item.prepared_io is None and getattr(
                    item.store, "supports_distributed_backend_load", False
                ):
                    transfer_options["distribute_backend_load"] = bool(
                        self._identity.get("rank_replicated", False)
                    )
                shard_indices = item.shards_by_layer.get(logical_layer, ())
                for shard_index in shard_indices:
                    addresses = (
                        transfer.address_builder(shard_index)
                        if transfer.address_builder is not None
                        else transfer.addresses[shard_index]
                    )
                    remote_shard = item.shard_indexes[shard_index]
                    args = (
                        (remote_shard, addresses)
                        if item.prepared_io is not None
                        else (
                            item.block_ids,
                            [remote_shard] * len(item.block_ids),
                            addresses,
                        )
                    )
                    stats = self._io_stats(
                        False,
                        len(transfer.page_keys),
                        len(transfer.page_keys) * transfer.shard_size,
                    )
                    try:
                        task = operation(*args, **transfer_options)
                    except BaseException:
                        self._finish_io_stats(stats, "submit")
                        raise
                    tasks.append(_StoreTask(item.store, task, addresses, stats))
            except BaseException as exc:
                # A later layer, batch or group can fail after earlier tasks
                # started. Reap those handles before their device buffers can
                # be reused by the caller.
                try:
                    self.wait(tasks)
                except Exception as drain_error:
                    logger.exception(
                        "UCM partially submitted transfer failed while draining error=%r",
                        drain_error,
                    )
                logger.exception(
                    "UCM %s submit failed: group=%s source=%s layers=%s pools=%s "
                    "pages=%d error=%r",
                    "offload" if is_offload else "load",
                    transfer.store_group,
                    transfer.source_pool,
                    transfer.layers,
                    transfer.pools,
                    len(transfer.page_keys),
                    exc,
                )
                raise
        return tasks

    @_record_interface_duration
    def submit_prepared_load_layer(
        self,
        prepared: dict[int, list[_PreparedStoreTransfer]],
        logical_layer: int,
        prerequisite_handle: int = 0,
    ) -> list[_StoreTask]:
        return self._submit_prepared(
            prepared.get(logical_layer, []),
            is_offload=False,
            logical_layer=logical_layer,
            prerequisite_handle=prerequisite_handle,
        )

    @_record_interface_duration
    def submit_offload(
        self, transfers: list[UcmLayerTransfer], prerequisite_handle: int = 0
    ) -> list[_StoreTask]:
        return self._submit_prepared(
            self._prepare_transfers(transfers, is_offload=True),
            is_offload=True,
            prerequisite_handle=prerequisite_handle,
        )

    def wait(self, tasks: list[_StoreTask]) -> None:
        # Wait consumes task handles; do not Check them again after this call.
        first_error: BaseException | None = None
        for item in tasks:
            failed = False
            try:
                item.store.wait(item.task)
            except BaseException as error:
                failed = True
                if first_error is None:
                    first_error = error
            finally:
                self._finish_io_stats(item.stats, "wait" if failed else None)
        if first_error is not None:
            raise first_error

    def check(self, task: _StoreTask) -> bool:
        try:
            return bool(task.store.check(task.task))
        except BaseException:
            if task.stats is not None and not task.stats.get("check_failed"):
                task.stats["check_failed"] = True
                record_metrics(
                    {f"linker_{task.stats['operation']}_check_errors_total": 1}
                )
            raise

    def _io_stats(self, is_dump, pages, byte_count):
        if not self.metrics_enabled or not pages:
            return None
        return {
            "operation": "dump" if is_dump else "load",
            "pages": pages,
            "bytes": byte_count,
        }

    @staticmethod
    def _finish_io_stats(stats, error=None):
        if stats is None or stats.get("finished"):
            return
        stats["finished"] = True
        prefix = f"linker_adapter_{stats['operation']}"
        values = {f"{prefix}_requests_total": 1}
        if error:
            values[f"{prefix}_{error}_errors_total"] = 1
        elif not stats.get("check_failed"):
            values[f"{prefix}_bytes_total"] = stats["bytes"]
            values[f"{prefix}_pages"] = stats["pages"]
        record_metrics(values)

    def close(self) -> None:
        with self._store_lock:
            stores = tuple(self._stores.values())
            self._stores.clear()
            self._transfer_layouts.clear()
            self._lookup_store_signatures.clear()
        for store in stores:
            close = getattr(store, "close", None)
            if callable(close):
                close()
