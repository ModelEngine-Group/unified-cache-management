# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import hashlib
import logging
import re
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from sglang.srt.distributed.parallel_state import get_world_group

from ucm.integration.sglang.metrics import measure_io
from ucm.store.factory_v1 import UcmConnectorFactoryV1

try:
    from sglang.srt.runtime_context import get_parallel
except ImportError:  # Older SGLang releases have no runtime context.
    from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank

    get_parallel = None

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorageConfig,
        HiCacheStorageExtraInfo,
        PoolTransfer,
    )
    from sglang.srt.mem_cache.memory_pool_host import HostKVCache

logger = logging.getLogger(__name__)


def _load_extra_config_from_yaml(config_file: str) -> Dict[str, Any]:
    with Path(config_file).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(
            f"UCM configuration YAML root must be a dict, got {type(data)}"
        )
    return data


@dataclass
class UnifiedCacheStoreConfig:
    module_path: str
    name: str
    config: Dict[str, Any]
    launch_config: Optional[Dict[str, Any]] = None
    split_sizes: Optional[tuple[int, ...]] = None

    @staticmethod
    def _allocate_weighted_budget(
        total: int, weights: Dict[str, int]
    ) -> Dict[str, int]:
        """Divide the GC budget by segment size, breaking remainder ties by index key."""
        weight_total = sum(weights.values())
        if weight_total <= 0 or any(weight < 0 for weight in weights.values()):
            raise ValueError("Invalid split KV segment sizes for GC allocation")
        capacities = {
            segment: total * weight // weight_total
            for segment, weight in weights.items()
        }
        leftover = total - sum(capacities.values())
        order = sorted(weights, key=lambda s: (-(total * weights[s] % weight_total), s))
        for segment in order[:leftover]:
            capacities[segment] += 1
        return capacities

    def split_gc_capacities(self) -> Dict[str, int]:
        """Share one Posix GC budget across the non-empty segments of a KV page."""
        total = int(self.config.get("posix_capacity_gb") or 0)
        if (
            not self.split_sizes
            or not total
            or not self.config.get("posix_gc_enable", True)
        ):
            return {}
        weights = {str(i): size for i, size in enumerate(self.split_sizes) if size}
        if total < len(weights):
            raise ValueError(
                f"Split KV GC requires posix_capacity_gb >= {len(weights)} "
                "to allocate at least 1 GiB per non-empty segment"
            )
        capacities = self._allocate_weighted_budget(total, weights)
        # A zero allocation disables Posix GC. Borrow one GiB from the
        # largest allocation for each segment rounded down to zero.
        for segment, capacity in capacities.items():
            if not capacity:
                largest = max(capacities, key=capacities.get)
                capacities[largest] -= 1
                capacities[segment] = 1
        return capacities

    def split_store_configs(self) -> List[Dict[str, Any]]:
        """Build one store config per non-empty segment in host page order."""
        capacities = self.split_gc_capacities()
        configs = []
        for index, size in enumerate(self.split_sizes or ()):
            if not size:
                continue
            cfg = self.fixed_size_config(f"kv_split_{index}_{size}", size)
            # Segment addresses and lengths may not meet O_DIRECT alignment.
            cfg.setdefault("io_direct", False)
            if capacities:
                cfg["posix_capacity_gb"] = capacities[str(index)]
            configs.append(cfg)
        return configs

    def fixed_size_config(
        self, namespace: str, tensor_size: int, tensors_per_block: int = 1
    ) -> Dict[str, Any]:
        """Build an isolated fixed-size Posix configuration for one pool or segment."""
        cfg = dict(self.config)
        safe_namespace = re.sub(r"[^A-Za-z0-9_.-]", "_", namespace)
        storage_backends = []
        for path in self.config["storage_backends"]:
            component_path = Path(path) / "sglang_v2" / safe_namespace
            # PosixStore creates its data directories but expects the configured
            # storage root itself to exist.
            component_path.mkdir(parents=True, exist_ok=True)
            storage_backends.append(str(component_path))
        cfg["storage_backends"] = storage_backends
        cfg["tensor_size"] = tensor_size
        block_size = tensor_size * tensors_per_block
        cfg["shard_size"] = block_size
        cfg["block_size"] = block_size
        return cfg

    @staticmethod
    def load_from_config(
        storage_config: "HiCacheStorageConfig", mem_pool_host: "HostKVCache"
    ) -> "UnifiedCacheStoreConfig":
        extra = dict(getattr(storage_config, "extra_config", None) or {})
        kvc = extra.get("kv_connector_extra_config")
        if kvc is None:
            raise ValueError(
                "Missing config: extra_config['kv_connector_extra_config']"
            )
        if "UCM_CONFIG_FILE" in kvc:
            kvc = _load_extra_config_from_yaml(kvc["UCM_CONFIG_FILE"])
            # Keep existing YAML files wrapping the legacy single-store config.
            kvc = kvc.get("kv_connector_extra_config", kvc)
            if not isinstance(kvc, dict):
                raise ValueError(
                    "kv_connector_extra_config in UCM YAML must be a mapping."
                )
        launch_config = kvc
        if "ucm_connectors" in kvc:
            connectors = kvc["ucm_connectors"]
            if not isinstance(connectors, list) or len(connectors) != 1:
                raise ValueError(
                    "SGLang UCM HiCache requires exactly one ucm_connectors entry."
                )
            if not isinstance(connectors[0], dict):
                raise ValueError("UCM connector entry must be a mapping.")
            kvc = connectors[0]

        split_sizes = None
        is_logical_pool = getattr(mem_pool_host, "kv_buffer", None) is None
        if is_logical_pool:
            # DeepSeek V4 uses a LogicalHostPool as its KV anchor. It owns only
            # allocation indices; physical data and sizes arrive later through
            # register_mem_host_pool_v2(). These placeholders are never passed
            # to a store factory and are overwritten by fixed_size_config().
            tensor_size = 0
            block_size = 0
        elif getattr(mem_pool_host, "layout", None) == "page_first_kv_split":
            indices = torch.arange(mem_pool_host.page_size, dtype=torch.int64)
            _, sizes = mem_pool_host.get_page_buffer_meta(indices)
            split_sizes = tuple(sizes)
            tensor_size = block_size = sum(sizes)
            if not sizes or min(sizes) < 0 or block_size <= 0:
                raise ValueError(f"Invalid split MLA page sizes: {sizes}")
        else:
            page_size = mem_pool_host.page_size
            page_bytes = page_size * mem_pool_host.get_size_per_token()
            tensor_size = page_bytes if storage_config.is_mla_model else page_bytes // 2
            block_size = tensor_size * (1 if storage_config.is_mla_model else 2)

        ucm_cfg = kvc.get("ucm_connector_config")
        name = kvc.get("ucm_connector_name")
        module_path = kvc.get("ucm_connector_module_path")
        if ucm_cfg is None:
            raise ValueError(
                "Missing config: kv_connector_extra_config['ucm_connector_config']"
            )
        if name is None:
            raise ValueError(
                "Missing config: kv_connector_extra_config['ucm_connector_name']"
            )

        cfg = dict(ucm_cfg)
        store_pipeline = cfg.setdefault("store_pipeline", "Posix")
        if store_pipeline != "Posix":
            logger.warning(
                "SGLang UCM HiCache is configured with store_pipeline=%r; "
                "pipelines other than 'Posix' may be incompatible and cause "
                "startup to fail.",
                store_pipeline,
            )
        storage_backends = [path for path in cfg["storage_backends"].split(":") if path]
        pp_rank = int(getattr(storage_config, "pp_rank", 0))
        pp_size = int(getattr(storage_config, "pp_size", 1))
        if pp_size > 1:
            scoped_backends = []
            for path in storage_backends:
                stage_path = Path(path) / "sglang_pp" / f"pp_{pp_rank}_{pp_size}"
                stage_path.mkdir(parents=True, exist_ok=True)
                scoped_backends.append(str(stage_path))
            storage_backends = scoped_backends
        cfg["storage_backends"] = storage_backends
        cfg["device_id"] = get_world_group().local_rank
        cfg["tensor_size"] = tensor_size
        cfg["shard_size"] = block_size
        cfg["block_size"] = block_size
        cfg["stream_number"] = 8

        # Each PP stage has its own storage root. Runtime TP spans attention
        # TP/CP/DP, while HiCache's dp_rank only identifies attention DP.
        if get_parallel is None:
            tp_rank = get_tensor_model_parallel_rank()
            dp_rank = getattr(storage_config, "dp_rank", 0) or 0
        else:
            parallel = get_parallel()
            tp_rank = parallel.tp_rank
            dp_rank = getattr(parallel, "dp_rank", None) or 0
        gc_enabled = cfg.get("posix_gc_enable", True)
        if not isinstance(gc_enabled, bool):
            raise ValueError("posix_gc_enable must be a boolean")
        cfg["posix_gc_enable"] = gc_enabled and tp_rank == 0 and dp_rank == 0
        cfg["posix_hotness_enable"] = (
            cfg["posix_gc_enable"] and int(cfg.get("posix_capacity_gb") or 0) > 0
        )
        logger.info(
            "SGLang HiCache Posix GC enabled=%s tp_rank=%d dp_rank=%d pp_rank=%d",
            cfg["posix_gc_enable"],
            tp_rank,
            dp_rank,
            pp_rank,
        )

        # Honor legacy metrics options inside the Store when the launch config omits them.
        launch_config = dict(launch_config)
        for key in ("enable_metrics", "metrics_config_path"):
            if key in ucm_cfg:
                launch_config.setdefault(key, ucm_cfg[key])
        return UnifiedCacheStoreConfig(
            module_path=module_path,
            name=name,
            config=cfg,
            launch_config=launch_config,
            split_sizes=split_sizes,
        )


class SglangUcmConnector:
    def __init__(
        self,
        store,
        mem_pool_host: "HostKVCache",
        storage_config: "HiCacheStorageConfig",
        storage_backends: List[str],
        split_sizes: Optional[tuple[int, ...]] = None,
    ):
        self.store = store
        # A connector may serve concurrent prefetch operations.
        self.request_log_context = ContextVar("hicache_request", default=None)
        self.metrics_enabled = False
        self.mem_pool_host = mem_pool_host
        self.storage_backends = storage_backends

        self.dtype = mem_pool_host.dtype
        self.page_size = mem_pool_host.page_size
        self.model = storage_config.model_name
        self.is_mla = storage_config.is_mla_model
        self.cache_nums = 1 if self.is_mla else 2
        self.tp_rank = storage_config.tp_rank
        self.tp_size = storage_config.tp_size
        # PP stages own disjoint layer ranges for the same logical prefix. The
        # storage root is stage-scoped in load_from_config().
        self.pp_rank = int(getattr(storage_config, "pp_rank", 0))
        self.pp_size = int(getattr(storage_config, "pp_size", 1))
        if self.pp_size <= 0 or not 0 <= self.pp_rank < self.pp_size:
            raise ValueError(
                "Invalid pipeline-parallel topology: "
                f"pp_rank={self.pp_rank}, pp_size={self.pp_size}"
            )

        self.config_suffix = self._build_config_suffix()
        self.split_sizes = split_sizes
        if split_sizes is not None:
            self.config_suffix += "_mla_split_" + "_".join(map(str, split_sizes))
        self.ucm_store_config: Optional[UnifiedCacheStoreConfig] = None
        self.registered_pools: Dict[Any, Any] = {}
        self.pool_components: Dict[Any, List[tuple[Any, int]]] = {}
        self.pool_component_sizes: Dict[Any, List[int]] = {}
        self.flattened_pools: set[Any] = set()
        self._pool_key_info: Dict[Any, tuple[str, bool]] = {}

    @classmethod
    def from_hicache(
        cls,
        storage_config: "HiCacheStorageConfig",
        mem_pool_host: "HostKVCache",
        ucm_store_config: Optional[UnifiedCacheStoreConfig] = None,
    ) -> "SglangUcmConnector":
        if mem_pool_host is None:
            raise ValueError("mem_pool_host must be provided for UnifiedCache")
        if ucm_store_config is None:
            ucm_store_config = UnifiedCacheStoreConfig.load_from_config(
                storage_config, mem_pool_host
            )
        connector = cls(
            None,
            mem_pool_host,
            storage_config,
            ucm_store_config.config["storage_backends"],
            split_sizes=ucm_store_config.split_sizes,
        )
        connector.ucm_store_config = ucm_store_config
        if connector.split_sizes is not None:
            connector.registered_pools["kv"] = mem_pool_host
            configs = ucm_store_config.split_store_configs()
            connector._register_components(
                "kv", configs, [cfg["tensor_size"] for cfg in configs]
            )
        elif getattr(mem_pool_host, "kv_buffer", None) is not None:
            connector.store = UcmConnectorFactoryV1.create_connector(
                ucm_store_config.name,
                ucm_store_config.config,
                ucm_store_config.module_path,
            )
        return connector

    @staticmethod
    def _pool_value(pool_name: Any) -> str:
        return str(getattr(pool_name, "value", pool_name))

    @staticmethod
    def _flatten_page_meta(
        ptr_list: Sequence[Any], size_list: Sequence[Any], page_count: int
    ) -> tuple[List[List[int]], List[List[int]]]:
        """Normalize HostKVCache metadata into one component list per page."""
        if page_count == 0:
            return [], []
        if (
            len(ptr_list) == page_count
            and ptr_list
            and isinstance(ptr_list[0], (list, tuple))
        ):
            page_ptrs = [list(values) for values in ptr_list]
            page_sizes = [list(values) for values in size_list]
        else:
            if len(ptr_list) % page_count != 0:
                raise ValueError(
                    f"Host pool returned {len(ptr_list)} buffers for {page_count} pages"
                )
            width = len(ptr_list) // page_count
            page_ptrs = [
                list(ptr_list[i * width : (i + 1) * width]) for i in range(page_count)
            ]
            page_sizes = [
                list(size_list[i * width : (i + 1) * width]) for i in range(page_count)
            ]
        if any(len(p) != len(s) for p, s in zip(page_ptrs, page_sizes)):
            raise ValueError("Host pool returned mismatched pointer and size metadata")
        widths = {len(values) for values in page_ptrs}
        if len(widths) != 1:
            raise ValueError("Host pool component count must be stable across pages")
        return page_ptrs, page_sizes

    def register_pool_v2(self, host_pool: "HostKVCache", pool_name: Any) -> None:
        """Register an arbitrary hybrid pool and provision fixed-size stores lazily."""
        self.registered_pools[pool_name] = host_pool
        if self.ucm_store_config is None:
            raise RuntimeError("UCM connector configuration is not initialized")
        page_size = int(getattr(host_pool, "page_size", 1) or 1)
        probe_indices = torch.arange(page_size, dtype=torch.int64)
        ptrs, sizes = host_pool.get_page_buffer_meta(probe_indices)
        _, page_sizes = self._flatten_page_meta(ptrs, sizes, 1)
        pool_value = self._pool_value(pool_name)
        self._pool_key_info[pool_name] = self._build_pool_key_info(pool_name)
        if pool_value == "mamba":
            # Mamba owns heterogeneous temporal/SSM and convolution buffers.
            # Store one fixed-size flattened page instead of provisioning one
            # PosixStore per component. This deliberately trades an L2 copy for
            # fewer stores and page-level storage atomicity.
            total_size = sum(int(size) for size in page_sizes[0] if int(size) > 0)
            if total_size <= 0:
                raise ValueError("Mamba hybrid pool has no non-empty components")
            namespace = f"{pool_value}_flat_{total_size}"
            cfg = self.ucm_store_config.fixed_size_config(namespace, total_size)
            self._register_components(pool_name, [cfg], [total_size])
            self.flattened_pools.add(pool_name)
            return

        component_sizes = [int(size) for size in page_sizes[0] if int(size) > 0]
        if not component_sizes:
            raise ValueError(f"Hybrid pool {pool_value!r} has no non-empty components")
        if len(set(component_sizes)) != 1:
            raise ValueError(
                f"Hybrid pool {pool_value!r} contains unequal component sizes "
                f"{component_sizes}; asymmetric pools are not supported"
            )

        component_size = component_sizes[0]
        component_count = len(component_sizes)
        namespace = f"{pool_value}_{component_size}x{component_count}"
        cfg = self.ucm_store_config.fixed_size_config(
            namespace, component_size, component_count
        )
        self._register_components(pool_name, [cfg], component_sizes)

    def _register_components(self, pool_name, configs, component_sizes):
        """Publish the pool only after all fixed-size stores are ready."""
        config = self.ucm_store_config
        components = []
        with ExitStack() as cleanup:
            for cfg in configs:
                size = cfg["tensor_size"]
                store = UcmConnectorFactoryV1.create_connector(
                    config.name, cfg, config.module_path
                )
                components.append((store, size))
                close = getattr(store, "close", None)
                if callable(close):
                    cleanup.callback(close)
            cleanup.pop_all()
        self.pool_components[pool_name] = components
        self.pool_component_sizes[pool_name] = component_sizes

    def _pool_is_replicated(self, pool_name: Any) -> bool:
        if not self.is_mla:
            return False
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        should_backup = getattr(HybridCacheController, "should_backup", None)
        if not callable(should_backup):
            raise ValueError(
                "SGLang does not expose the hybrid side-pool writer policy"
            )
        # Ask which sidecars still need a per-rank write when MLA backup is
        # skipped. This preserves sharded state without model-name rules.
        from ucm.integration.sglang.unifiedcache_store import UnifiedCacheStore

        policy = SimpleNamespace(
            backup_skip=True,
            storage_backend_type="unifiedcache",
            storage_backend=UnifiedCacheStore,
        )
        return not should_backup(policy, SimpleNamespace(name=pool_name))

    def _build_pool_key_info(self, pool_name: Any) -> tuple[str, bool]:
        # Key scope and writer selection must follow the same TP policy.
        replicated = self._pool_is_replicated(pool_name)
        tp_suffix = "" if replicated else f"__v2_tp_{self.tp_rank}_{self.tp_size}"
        suffix = (
            f"{self.config_suffix}{tp_suffix}"
            f"__pool_{self._pool_value(pool_name)}__component_0"
        )
        return suffix, replicated

    def _transfer_meta(self, pool_name, keys, host_indices):
        host_pool = self.registered_pools.get(pool_name)
        if host_pool is None:
            raise ValueError(f"Unregistered UCM hybrid pool: {pool_name}")
        keys = list(keys or [])
        if not keys:
            return keys, [], []
        page_size = int(getattr(host_pool, "page_size", 1) or 1)
        if host_indices is None or len(host_indices) != (len(keys) * page_size):
            raise ValueError(
                f"Hybrid pool {pool_name} expects {len(keys) * page_size} host indices"
            )
        ptrs, sizes = host_pool.get_page_buffer_meta(host_indices)
        if len(ptrs) != len(sizes):
            raise ValueError("Host pool returned mismatched pointer and size metadata")
        page_ptrs, page_sizes = self._flatten_page_meta(ptrs, sizes, len(keys))
        expected = self.pool_component_sizes[pool_name]
        for sizes_for_page in page_sizes:
            actual = [int(size) for size in sizes_for_page if int(size) > 0]
            if actual != expected:
                raise ValueError(
                    f"Hybrid pool {pool_name} component sizes changed: "
                    f"expected {expected}, got {actual}"
                )
        page_ptrs = [
            [ptr for ptr, size in zip(ptrs_for_page, sizes_for_page) if int(size) > 0]
            for ptrs_for_page, sizes_for_page in zip(page_ptrs, page_sizes)
        ]
        return keys, page_ptrs, page_sizes

    @staticmethod
    def _pool_io(stores, keys, shards, page_ptrs, is_set, io):
        if len(stores) == 1:
            store = stores[0]
            submit = store.dump_data if is_set else store.load_data
            task = submit(keys, shards, page_ptrs)
            io.submitted = True
            store.wait(task)
            return

        # The native Store reads dense rows without consulting NumPy strides.
        # Pack once so every segment owns a contiguous run of page addresses.
        segments = np.ascontiguousarray(page_ptrs.T)
        # Drain all submitted segments even if a later submission or wait fails.
        with ExitStack() as pending:
            for i, store in enumerate(stores):
                submit = store.dump_data if is_set else store.load_data
                task = submit(keys, shards, segments[i].reshape(-1, 1))
                pending.callback(store.wait, task)
            io.submitted = True

    def batch_io_v2(
        self, transfers: List["PoolTransfer"], is_set: bool
    ) -> Dict[str, List[bool]]:
        results: Dict[str, List[bool]] = {}
        if is_set:
            prefix, controller_logs_traceback = "UnifiedCache dump failed", False
        else:
            prefix, controller_logs_traceback = self.request_log_context.get(
                ("UnifiedCache load failed", False)
            )
        for transfer in transfers:
            try:
                if transfer.name not in self.pool_components:
                    raise ValueError(f"Unregistered UCM hybrid pool: {transfer.name}")
                suffix, replicated = self._pool_key_info[transfer.name]
                if is_set and self.tp_rank != 0 and replicated:
                    results[transfer.name] = [True] * len(transfer.keys or [])
                    continue
            except Exception as exc:
                logger.exception(
                    "%s pool=%s stage=prepare error=%r",
                    prefix,
                    transfer.name,
                    exc,
                    exc_info=not controller_logs_traceback,
                )
                raise

            if transfer.name in self.flattened_pools:
                page_results = self._batch_io_flattened_pool(
                    transfer, is_set, suffix
                )
                results[transfer.name] = page_results
                continue
            try:
                keys, page_ptrs, page_sizes = self._transfer_meta(
                    transfer.name, transfer.keys, transfer.host_indices
                )
                page_results = [True] * len(keys)
                stores = [store for store, _ in self.pool_components[transfer.name]]
                encoded = self._encode_keys(keys, suffix)
            except Exception as exc:
                logger.exception(
                    "%s pool=%s stage=prepare error=%r",
                    prefix,
                    transfer.name,
                    exc,
                    exc_info=not controller_logs_traceback,
                )
                raise

            io = None
            try:
                with measure_io(
                    self.metrics_enabled,
                    is_set,
                    len(keys),
                    lambda: sum(sum(page) for page in page_sizes),
                ) as io:
                    self._pool_io(
                        stores, encoded, [0] * len(keys), page_ptrs, is_set, io
                    )
            except Exception as exc:
                handled = isinstance(exc, RuntimeError)
                logger.exception(
                    "%s pool=%s stage=%s error=%r",
                    prefix,
                    transfer.name,
                    "wait" if io and io.submitted else "submit",
                    exc,
                    exc_info=handled or not controller_logs_traceback,
                )
                if not handled:
                    raise
                page_results = [False] * len(keys)
            results[transfer.name] = page_results
        return results

    def _batch_io_flattened_pool(
        self, transfer: "PoolTransfer", is_set: bool, suffix: str
    ) -> List[bool]:
        """Transfer a heterogeneous pool as one contiguous page per key."""
        if is_set:
            prefix, controller_logs_traceback = "UnifiedCache dump failed", False
        else:
            prefix, controller_logs_traceback = self.request_log_context.get(
                ("UnifiedCache load failed", False)
            )
        try:
            host_pool = self.registered_pools[transfer.name]
            keys = list(transfer.keys or [])
            if not keys:
                return []
            page_size = int(getattr(host_pool, "page_size", 1) or 1)
            host_indices = transfer.host_indices
            if host_indices is None or len(host_indices) != len(keys) * page_size:
                raise ValueError(
                    f"Hybrid pool {transfer.name} expects "
                    f"{len(keys) * page_size} host indices"
                )

            page_offsets = [
                int(host_indices[index * page_size].item())
                for index in range(len(keys))
            ]
            if is_set:
                staging_pages = [
                    host_pool.get_data_page(offset, flat=True)
                    for offset in page_offsets
                ]
            else:
                staging_pages = [
                    host_pool.get_dummy_flat_data_page() for _ in page_offsets
                ]

            store, expected_size = self.pool_components[transfer.name][0]
            actual_sizes = [
                page.numel() * page.element_size() for page in staging_pages
            ]
            if any(size != expected_size for size in actual_sizes):
                raise ValueError(
                    f"Hybrid pool {transfer.name} flattened page size changed: "
                    f"expected {expected_size}, got {actual_sizes}"
                )

            encoded = self._encode_keys(keys, suffix)
            pointers = np.fromiter(
                (page.data_ptr() for page in staging_pages),
                dtype=np.uint64,
                count=len(keys),
            ).reshape(-1, 1)
        except Exception as exc:
            logger.exception(
                "%s pool=%s stage=prepare error=%r",
                prefix,
                transfer.name,
                exc,
                exc_info=not controller_logs_traceback,
            )
            raise

        io = None
        try:
            with measure_io(
                self.metrics_enabled, is_set, len(keys), lambda: sum(actual_sizes)
            ) as io:
                self._pool_io([store], encoded, [0] * len(keys), pointers, is_set, io)
        except Exception as exc:
            handled = isinstance(exc, RuntimeError)
            logger.exception(
                "%s pool=%s stage=%s error=%r",
                prefix,
                transfer.name,
                "wait" if io and io.submitted else "submit",
                exc,
                exc_info=handled or not controller_logs_traceback,
            )
            if not handled:
                raise
            return [False] * len(keys)

        if not is_set:
            try:
                for offset, page in zip(page_offsets, staging_pages):
                    host_pool.set_from_flat_data_page(offset, page)
            except Exception as exc:
                logger.exception(
                    "%s pool=%s stage=restore error=%r",
                    prefix,
                    transfer.name,
                    exc,
                    exc_info=not controller_logs_traceback,
                )
                raise

        return [True] * len(keys)

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        from sglang.srt.mem_cache.hicache_storage import (
            PoolHitPolicy,
            PoolTransferResult,
        )

        # Some hybrid layouts (notably DeepSeek V4) use a logical KV anchor;
        # all physical payloads live in v2 pools in that case.
        kv_pages = (
            len(keys)
            if getattr(self.mem_pool_host, "kv_buffer", None) is None
            else self.batch_exists(keys, extra_info)
        )
        hit_counts = {"kv": kv_pages} if kv_pages else {}
        # Retain every valid stop point: a trailing state window can make a
        # shorter prefix restorable even when a longer one is not.
        restorable = list(range(1, kv_pages + 1))

        for transfer in pool_transfers or []:
            if not restorable:
                break
            try:
                components = self.pool_components.get(transfer.name)
                if components is None:
                    raise ValueError(f"Unregistered UCM hybrid pool: {transfer.name}")
                store, _ = components[0]
                suffix, _ = self._pool_key_info[transfer.name]
                encoded = self._encode_keys(keys[:kv_pages], suffix)
                if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                    boundary = store.lookup_on_prefix(encoded) + 1
                    pool_restorable = list(range(1, boundary + 1))
                elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                    # Trailing pools are sparse: an object marks a candidate
                    # prefix end instead of contributing to a contiguous prefix.
                    # Lookup returns an independent existence bit for every
                    # candidate, so all legal trailing windows can be validated in
                    # one request. Placeholder values carry only the window size
                    # and are never storage keys.
                    trailing = max(1, len(transfer.keys or []))
                    pool_restorable = []
                    boundary = 0
                    page_exists = [bool(value) for value in store.lookup(encoded)]
                    for prefix_len in range(kv_pages, 0, -1):
                        window_start = max(0, prefix_len - trailing)
                        if not all(page_exists[window_start:prefix_len]):
                            continue
                        pool_restorable.append(prefix_len)
                        if boundary == 0:
                            boundary = prefix_len
                else:
                    raise ValueError(
                        f"Unsupported pool hit policy: {transfer.hit_policy}"
                    )
            except Exception as exc:
                prefix, controller_logs_traceback = self.request_log_context.get(
                    ("UnifiedCache lookup failed", False)
                )
                logger.exception(
                    "%s pool=%s stage=lookup error=%r",
                    prefix,
                    transfer.name,
                    exc,
                    exc_info=not controller_logs_traceback,
                )
                raise

            if boundary:
                hit_counts[transfer.name] = boundary
            allowed = set(pool_restorable)
            restorable = [value for value in restorable if value in allowed]
        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(final_pages, hit_counts, restorable)

    def close(self) -> None:
        seen = set()
        for store in [self.store] + [
            store
            for components in self.pool_components.values()
            for store, _ in components
        ]:
            if id(store) in seen:
                continue
            seen.add(id(store))
            close = getattr(store, "close", None)
            if callable(close):
                close()

    def _encode_key(self, key: str) -> bytes:
        return hashlib.md5(key.encode("utf-8")).digest()

    def _encode_keys(self, keys: List[str], suffix: str = "") -> List[bytes]:
        return [self._encode_key(key + suffix) for key in keys]

    def _build_config_suffix(self) -> str:
        model_name = "-".join(self.model.split("/")) if self.model else ""
        if self.is_mla:
            return f"_{model_name}"
        return f"_{model_name}_{self.tp_rank}_{self.tp_size}"

    def _get_physical_key(self, logical_key: str) -> str:
        return logical_key + self.config_suffix

    def _get_physical_keys(self, logical_keys: List[str]) -> List[str]:
        return [self._get_physical_key(key) for key in logical_keys]

    def _is_logical_anchor(self) -> bool:
        return (
            self.store is None
            and getattr(self.mem_pool_host, "kv_buffer", None) is None
        )

    def _primary_stores(self):
        if self.split_sizes is not None:
            return [store for store, _ in self.pool_components["kv"]]
        if self.store is None:
            raise RuntimeError("UnifiedCache primary KV store is not initialized")
        return [self.store]

    def _generate_task(
        self,
        encoded_keys: List[bytes],
        host_indices: torch.Tensor,
    ):
        if not encoded_keys:
            return [], [], []

        page_count = len(encoded_keys)
        if self.split_sizes is None:
            ptrs, _ = self.mem_pool_host.get_page_buffer_meta(host_indices)
            addresses = np.asarray(ptrs, dtype=np.uint64, order="C").reshape(
                page_count, self.cache_nums
            )
        else:
            addresses = self._split_mla_addresses(host_indices, page_count)
        return encoded_keys, [0] * page_count, addresses

    def _split_mla_addresses(self, host_indices, page_count: int) -> np.ndarray:
        expected_indices = page_count * self.mem_pool_host.page_size
        if host_indices is None or len(host_indices) != expected_indices:
            raise ValueError(f"Hybrid pool kv expects {expected_indices} host indices")

        ptrs, sizes = self.mem_pool_host.get_page_buffer_meta(host_indices)
        shape = (page_count, len(self.split_sizes))
        flat_shape = (page_count * shape[1],)
        page_sizes = np.asarray(sizes)
        if page_sizes.shape not in (shape, flat_shape) or not np.all(
            page_sizes.reshape(shape) == self.split_sizes
        ):
            raise ValueError("Split MLA page metadata changed after registration")
        addresses = np.asarray(ptrs, dtype=np.uint64, order="C")
        if addresses.shape not in (shape, flat_shape):
            raise ValueError("Host pool returned mismatched pointer and size metadata")
        addresses = addresses.reshape(shape)
        if 0 in self.split_sizes:
            addresses = addresses[:, np.asarray(self.split_sizes) > 0]
        if not addresses.all():
            raise ValueError("Missing buffer for non-empty split MLA segment")
        return addresses

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional["HiCacheStorageExtraInfo"] = None,
    ) -> List[bool]:
        if not keys:
            return []
        if self._is_logical_anchor():
            # DeepSeek V4's KV anchor contains indices only. Physical payloads
            # are restored by the accompanying batch_get_v2() transfers.
            return [True] * len(keys)

        prefix, controller_logs_traceback = self.request_log_context.get(
            ("UnifiedCache load failed", False)
        )
        try:
            encoded_keys = self._encode_keys(self._get_physical_keys(keys))
            key_list, shard_index_list, ptr_list = self._generate_task(
                encoded_keys, host_indices
            )

            stores = self._primary_stores()
        except Exception as exc:
            logger.exception(
                "%s pool=kv stage=prepare error=%r",
                prefix,
                exc,
                exc_info=not controller_logs_traceback,
            )
            raise

        with measure_io(
            self.metrics_enabled,
            False,
            len(key_list),
            lambda: (
                len(key_list) * sum(self.split_sizes)
                if self.split_sizes is not None
                else len(key_list)
                * self.mem_pool_host.page_size
                * self.mem_pool_host.get_size_per_token()
            ),
        ) as io:
            try:
                self._pool_io(stores, key_list, shard_index_list, ptr_list, False, io)
            except Exception as exc:
                handled = isinstance(exc, RuntimeError) and (
                    io.submitted or self.split_sizes is not None
                )
                logger.exception(
                    "%s pool=kv stage=%s error=%r",
                    prefix,
                    "wait" if io.submitted else "submit",
                    exc,
                    exc_info=handled or not controller_logs_traceback,
                )
                if not handled:
                    raise
                io.failed = True
                return [False] * len(keys)

        return [True] * len(keys)

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional["HiCacheStorageExtraInfo"] = None,
    ) -> List[bool]:
        if not keys:
            return []
        if self._is_logical_anchor():
            # HybridCacheController still invokes the primary v1 path after
            # writing v2 sidecars. The logical anchor has no bytes to persist.
            return [True] * len(keys)

        encoded_keys = self._encode_keys(self._get_physical_keys(keys))
        key_list, shard_index_list, ptr_list = self._generate_task(
            encoded_keys, host_indices
        )

        stores = self._primary_stores()
        with measure_io(
            self.metrics_enabled,
            True,
            len(key_list),
            lambda: (
                len(key_list) * sum(self.split_sizes)
                if self.split_sizes is not None
                else len(key_list)
                * self.mem_pool_host.page_size
                * self.mem_pool_host.get_size_per_token()
            ),
        ) as io:
            try:
                self._pool_io(stores, key_list, shard_index_list, ptr_list, True, io)
            except RuntimeError as exc:
                # Backup operations have no prefetch request context.
                logger.exception(
                    "UnifiedCache dump failed pool=kv stage=%s error=%r",
                    "wait" if io.submitted else "submit",
                    exc,
                )
                if not io.submitted and self.split_sizes is None:
                    raise
                io.failed = True
                return [False] * len(keys)

        return [True] * len(keys)

    def exists(self, key: str) -> bool:
        if self._is_logical_anchor():
            return True
        if self.is_mla and self.tp_rank != 0:
            return True

        encoded = self._encode_keys([self._get_physical_key(key)])
        return all(store.lookup(encoded)[0] == 1 for store in self._primary_stores())

    def batch_exists(
        self, keys: List[str], extra_info: Optional["HiCacheStorageExtraInfo"] = None
    ) -> int:
        if not keys:
            return 0
        if self._is_logical_anchor():
            return len(keys)
        if self.is_mla and self.tp_rank != 0:
            return len(keys)

        try:
            encoded_keys = self._encode_keys(self._get_physical_keys(keys))
            return (
                min(
                    store.lookup_on_prefix(encoded_keys)
                    for store in self._primary_stores()
                )
                + 1
            )
        except Exception as exc:
            prefix, controller_logs_traceback = self.request_log_context.get(
                ("UnifiedCache lookup failed", False)
            )
            logger.exception(
                "%s pool=kv stage=lookup error=%r",
                prefix,
                exc,
                exc_info=not controller_logs_traceback,
            )
            raise

    def get_stats(self):
        return None
