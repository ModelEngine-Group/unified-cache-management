# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UCM implementation of SGLang's direct L1 external-cache linker.

This module owns the SGLang side only: it materializes device-pool views,
converts ``PoolTransfer`` objects to neutral UCM records, and drives SGLang's
layer-ready and completion queues. Store setup and I/O stay in the adapter.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from queue import Empty, Queue
from typing import Any

import numpy as np
import torch
from sglang.srt import runtime_context
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import freeze_gc, get_device_module

from ucm.integration.sglang.metrics import (
    LinkerOperation,
    _record_interface_duration,
    create_metrics_logger,
    finish_timing,
    record_metrics,
    shutdown_metrics_logger,
    start_timing,
)
from ucm.integration.sglang.ucm_direct_store_adapter import (
    UcmDirectStoreAdapter,
    UcmLayerTransfer,
    UcmPoolMetadata,
)

logger = logging.getLogger(__name__)
device_module = get_device_module()
_LOOKUP_PROGRESS_MAX_REQUESTS = 128
_OFFLOAD_POLL_INTERVAL_S = 0.005
_LAYERWISE_POLL_INTERVAL_S = 0.001


def _pool_group_name(pools: tuple[str, ...], shard_bytes: int, shard_count: int) -> str:
    """Build the Store group base name from the shortest pool and shard geometry."""
    name = min(pools, key=lambda value: (len(value), value))
    return f"{name}_{shard_bytes}x{shard_count}"


@dataclass(frozen=True)
class _PoolBundle:
    """Physical pools persisted together as one UCM block payload.

    A bundle is deliberately stricter than ``indices_from_pool`` alone: its
    entries must also cover the same logical-layer set.  DSA's KV and INDEXER
    entries satisfy this, so one page/layer becomes one composite Store block.
    """

    name: str
    source_pool: PoolName
    layers: tuple[int, ...]
    entries: tuple[DevicePoolEntry, ...]
    fragments: tuple[tuple[int, int], ...]
    tensor_size_list: tuple[int, ...]
    shard_size: int


@dataclass(frozen=True)
class _LookupProgress:
    page_keys: tuple[str, ...]
    transfer_keys: tuple[tuple[object, ...], ...]
    hit_pages: int


@dataclass(frozen=True)
class _LayerPointerLayout:
    """Fixed buffer addresses, strides and fragment schema for one pool layer."""

    bases: np.ndarray
    strides: np.ndarray
    schema: tuple[tuple[int, int], ...]


@dataclass
class _PendingOffload:
    sequence: int
    tasks: list[Any]
    transfers: list[UcmLayerTransfer]
    ready_events: list[object]
    result: bool | None = None
    observation: LinkerOperation | None = None
    timings: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _NodeAck:
    receipt: Future[bool]


@dataclass(frozen=True)
class _LayerPut:
    save_index: int
    layer_id: int
    ready_event: object


@dataclass
class _PrefetchLoad:
    transfers: list[PoolTransfer]
    ready_events: list[object]
    future: Future[bool]
    observation: LinkerOperation | None = None


class UcmDirectLinker(UnifiedCacheLinker):
    """Link SGLang's L1 cache pools to a UCM Store adapter.

    ``adapter`` is injectable for focused tests. In a normal process it is
    created from the UCM configuration.
    """

    _attn_cp_rank = 0

    _layer_split_enabled = False
    _owned_layers: tuple[int, ...]

    def __init__(
        self,
        server_args: Any,
        params: CacheInitParams,
        *,
        components,
        extra_config: dict[str, Any] | None = None,
        forward_stream: Any = None,
        adapter: UcmDirectStoreAdapter | None = None,
    ):
        del server_args
        self._metrics_logger = None
        self._metrics_enabled = False
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        self._kv_allocator = params.token_to_kv_pool_allocator
        kvcache = self._kv_allocator.get_kvcache()
        self._kv_cache = kvcache
        self._layer_split_enabled = bool(getattr(kvcache, "layer_shard_enabled", False))
        if self._layer_split_enabled:
            from ucm.integration.sglang.dsa_layer_split import build_device_pool_group

            if kvcache.start_layer != 0:
                raise ValueError(
                    "UCM DSA layer split requires zero-based model layers."
                )
            if getattr(params, "mtp_draft_device_pools", ()):
                raise ValueError("UCM DSA layer split cannot transfer MTP draft pools.")
            start, end = kvcache._owned_local_layer_range()
            self._owned_layers = tuple(range(start, end))
            self.pool_group = build_device_pool_group(
                kvcache, self.page_size, self._owned_layers
            )
        else:
            self.pool_group = resolve_hybrid_device_pool_group(
                kvcache=kvcache,
                page_size=self.page_size,
                params=params,
                components=components,
            )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        self._bundles = self._build_pool_bundles()
        self._layer_pointer_layouts = self._build_layer_pointer_layouts()
        self._closed = False
        self._gc_frozen = False
        # Scheduler-owned state; workers receive batches through _load_queue.
        self._pending_loads: dict[str, list[PoolTransfer]] = {}
        self._load_queue: Queue[
            tuple[
                int, dict[str, list[PoolTransfer]], list[object], LinkerOperation | None
            ]
            | _PrefetchLoad
            | None
        ] = Queue()
        self._completed_loads: Queue[list[str]] = Queue()
        self._requires_load_finish = hasattr(
            UnifiedCacheLinker, "finish_layer_wise_loading"
        )
        self._load_results: dict[int, Future[bool]] = {}
        self._offload_queue: Queue[
            tuple[list[PoolTransfer], list[object], LinkerOperation | None]
            | _LayerPut
            | _NodeAck
            | None
        ] = Queue()
        self._offload_results = Queue()
        self._lookup_progress: OrderedDict[str, _LookupProgress] = OrderedDict()
        self._lookup_queue: Queue[
            tuple[Future[list[int]], str, list[PoolTransfer]] | None
        ] = Queue()
        self._lookup_thread: threading.Thread | None = None

        self._tp_rank = 0
        parallel = get_parallel()
        self._tp_size = parallel.tp_size
        self._dp_rank = int(getattr(parallel, "dp_rank", None) or 0)
        self._attn_dp_rank = int(getattr(parallel, "attn_dp_rank", None) or 0)
        self._attn_cp_rank = params.attn_cp_rank
        self._attn_cp_size = params.attn_cp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self._tp_rank = torch.distributed.get_rank(group=tp_group)
            self._tp_size = torch.distributed.get_world_size(group=tp_group)
        self._lookup_owner = True
        self._dump_ranks = (0,) if self.pool_group.rank_replicated else (self._tp_rank,)
        self._log_pool_topology()
        try:
            self.adapter = adapter or self._create_adapter(params, extra_config)
            self._init_metrics(params, extra_config)
            self.adapter.register_device_pools(self._pool_metadata())
            self._select_store_ranks(tp_group, self._attn_cp_size)
            if not self._layer_split_enabled:
                self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)
            else:
                from ucm.integration.sglang.dsa_layer_split import (
                    DsaLayerSplitLoadCounter,
                )

                self.layer_done_counter = DsaLayerSplitLoadCounter(
                    kvcache, self._owned_layers
                )
                logger.info(
                    "UCM DSA layer split: cp_rank=%d/%d owned_layers=%s",
                    params.attn_cp_rank,
                    params.attn_cp_size,
                    self._owned_layers,
                )
            if PoolName.MAMBA in self.pools:
                register = getattr(
                    params.req_to_token_pool, "register_layer_transfer_counter", None
                )
                if callable(register):
                    register(self.layer_done_counter)
                elif not callable(
                    getattr(self._kv_cache, "register_layer_transfer_counter", None)
                ):
                    raise RuntimeError(
                        "SGLang provides no layer transfer counter registration"
                    )
                # New SGLang registers the KV pool in its cache registry after
                # constructing the linker, including Mamba layer-router setup.

            self._load_thread = threading.Thread(
                target=self._load_worker,
                daemon=True,
                name=f"ucm-load-tp{self._tp_rank}",
            )
            self._offload_thread = threading.Thread(
                target=self._offload_worker,
                daemon=True,
                name=f"ucm-offload-tp{self._tp_rank}",
            )
            if self._async_lookup_enabled():
                self._lookup_thread = threading.Thread(
                    target=self._lookup_worker,
                    daemon=True,
                    name=f"ucm-lookup-tp{self._tp_rank}",
                )
                self._lookup_thread.start()
            self._load_thread.start()
            self._offload_thread.start()
        except Exception as exc:
            for thread_name, queue in (
                ("_lookup_thread", self._lookup_queue),
                ("_load_thread", self._load_queue),
                ("_offload_thread", self._offload_queue),
            ):
                thread = getattr(self, thread_name, None)
                if thread is not None and thread.is_alive():
                    queue.put(None)
                    thread.join()
            try:
                if hasattr(self, "adapter"):
                    self.adapter.close()
            finally:
                shutdown_metrics_logger(self._metrics_logger)
            logger.exception(
                "UCM linker initialization failed: layers=%d tp=%d/%d replicated=%s error=%r",
                self.num_layers,
                self._tp_rank,
                self._tp_size,
                self.pool_group.rank_replicated,
                exc,
            )
            raise

    def _async_lookup_enabled(self) -> bool:
        # Older SGLang releases lack the async option and its config helpers.
        if not hasattr(UnifiedCacheLinker, "prefetch_async_lookup"):
            return False

        from sglang.srt.mem_cache.unified_cache.linker_config import (
            parse_linker_load_options,
        )
        from sglang.srt.mem_cache.unified_cache.linker_factory import (
            get_startup_linker_config,
        )

        # The dynamic factory assigns these options only after construction.
        load_mode, _, async_lookup, _ = parse_linker_load_options(
            get_startup_linker_config()
        )
        if load_mode is None:
            load_mode = self.load_mode
        if async_lookup is None:
            async_lookup = self.prefetch_async_lookup
        return load_mode == "prefetch" and async_lookup

    def _init_metrics(self, params, extra_config):
        launch_config = dict(getattr(self.adapter, "launch_config", {}))
        for key in ("enable_metrics", "metrics_config_path"):
            if key in (extra_config or {}):
                launch_config[key] = extra_config[key]
        parallel = get_parallel()
        dp_attention = getattr(parallel, "enable_dp_attention", False)
        self._metrics_logger = create_metrics_logger(
            enabled=getattr(params, "enable_metrics", False),
            integration="linker",
            store_pipeline=getattr(self.adapter, "store_pipeline", None),
            model_name=getattr(get_model(), "model_path", ""),
            rank_labels={
                # Attention DP ranks name the cache replica; plain DP keeps the
                # worker rank, matching UnifiedCacheStore and SGLang metrics.
                "dp_rank": self._attn_dp_rank if dp_attention else self._dp_rank,
                "tp_rank": parallel.attn_tp_rank if dp_attention else parallel.tp_rank,
                "pp_rank": parallel.pp_rank,
            },
            launch_config=launch_config,
        )
        self._metrics_enabled = self._metrics_logger is not None
        self.adapter.metrics_enabled = self._metrics_enabled
        if self._metrics_enabled:
            # Initialize counter series so queue-depth differences and zero-error
            # rates exist before the first completion, without fabricating samples.
            record_metrics(
                {
                    item["name"]: 0
                    for item in self._metrics_logger.config.get("counter", [])
                    if item["name"].startswith("linker_")
                }
            )

    def _record_metrics(self, **values):
        if self._metrics_enabled:
            record_metrics({f"linker_{key}": value for key, value in values.items()})

    def _select_store_ranks(self, tp_group: Any, attn_cp_size: int) -> None:
        """Find shared-Cache peers for lookup deduplication and dump partitioning."""
        if (
            not self.pool_group.rank_replicated
            or attn_cp_size != 1
            or tp_group is None
            or self._tp_size <= 1
            or not torch.distributed.is_initialized()
        ):
            return

        # Ranks on one host are assumed to share /dev/shm. Keep separate
        # readers for different hosts or Store identities.
        config = getattr(self.adapter, "_store_config", {})
        shared_cache = (
            getattr(self.adapter, "_connector_name", None) == "UcmPipelineStore"
            and str(config.get("store_pipeline", "")).startswith("Cache|")
            and config.get("share_buffer_enable", True) is True
        )
        store_signatures = getattr(self.adapter, "_lookup_store_signatures", {})
        cache_identity = None
        if shared_cache and store_signatures:
            try:
                with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
                    boot_id = f.read().strip()
                if boot_id:
                    cache_identity = (
                        boot_id,
                        tuple(sorted(store_signatures.items())),
                    )
            except OSError:
                pass
        identities: list[Any] = [None] * self._tp_size
        torch.distributed.all_gather_object(identities, cache_identity, group=tp_group)
        if cache_identity is not None:
            self._dump_ranks = tuple(
                rank
                for rank, identity in enumerate(identities)
                if identity == cache_identity
            )
            self._lookup_owner = self._tp_rank == self._dump_ranks[0]
        if self._lookup_owner:
            logger.info(
                "UCM linker lookup owner dp_rank=%d tp_rank=%d tp_size=%d "
                "shared_cache_identified=%s dump_ranks=%s",
                self._dp_rank,
                self._tp_rank,
                self._tp_size,
                cache_identity is not None,
                self._dump_ranks,
            )

    def _create_adapter(
        self, params: CacheInitParams, extra_config: dict[str, Any] | None
    ) -> UcmDirectStoreAdapter:
        parallel = get_parallel()
        # Like vLLM: derive node-local workers from the launch world and node count,
        # then limit the Cache domain to its attention TP group.
        world_size = self._tp_size
        local_world_size = parallel.tp_size * parallel.pp_size // parallel.nnodes
        local_count = min(world_size, local_world_size)
        model = get_model()
        get_schedule = getattr(runtime_context, "get_schedule", None)
        try:
            schedule = get_schedule() if get_schedule else None
        except Exception:
            # Some versions expose the getter before the schedule is initialized.
            # Its token budget is advisory and must not block Store creation.
            schedule = None
        context = (
            getattr(getattr(params, "model_config", None), "context_len", None)
            or getattr(model, "context_length", None)
            or getattr(
                getattr(params, "req_to_token_pool", None), "max_context_len", None
            )
        )
        identity = {
            "model": getattr(model, "model_path", None),
            "tp_rank": self._tp_rank,
            "tp_size": self._tp_size,
            "cache_local_rank_size": local_count,
            # Used only for capacity planning, not for the shared Store ID.
            "context_tokens": int(context or 0),
            "step_tokens": int(getattr(schedule, "max_prefill_tokens", None) or 0),
            "window_tokens": int(getattr(params, "sliding_window_size", None) or 0),
            "layerwise_save": isinstance(self, UcmLayerWiseLinker),
            "dp_rank": self._dp_rank,
            "attn_dp_rank": self._attn_dp_rank,
            "pp_rank": params.pp_rank,
            "pp_size": params.pp_size,
            "attn_cp_rank": params.attn_cp_rank,
            "attn_cp_size": params.attn_cp_size,
            "rank_replicated": self.pool_group.rank_replicated,
            "device_id": int(device_module.current_device()),
            "layer_split_enabled": self._layer_split_enabled,
        }
        if self._layer_split_enabled:
            if (
                set(self.pools) != {PoolName.KV, PoolName.INDEXER}
                or len(self._bundles) != 1
                or len(self._bundles[0].tensor_size_list) != 2
            ):
                raise ValueError(
                    "UCM DSA layer split requires uniform KV and Indexer shards."
                )
            bundle = self._bundles[0]
            identity["num_layers"] = self.num_layers
            identity["tensor_size_list"] = bundle.tensor_size_list
        return UcmDirectStoreAdapter.from_config(extra_config or {}, identity)

    def _pool_metadata(self) -> list[UcmPoolMetadata]:
        metadata = []
        for bundle in self._bundles:
            for entry in bundle.entries:
                if bundle.source_pool == PoolName.KV:
                    tokens = getattr(self._kv_allocator, "size_full", None)
                    if tokens is None:
                        tokens = getattr(self._kv_allocator, "size", None)
                    if tokens is None:
                        tokens = getattr(self._kv_cache, "size", None)
                elif bundle.source_pool == PoolName.SWA:
                    tokens = getattr(self._kv_allocator, "size_swa", None)
                    if tokens is None:
                        tokens = getattr(self._kv_cache, "swa_size", None)
                else:
                    tokens = None
                if tokens is not None and int(tokens) > 0:
                    capacity_pages = (
                        int(tokens) + entry.page_size - 1
                    ) // entry.page_size
                else:
                    # Pool rows are already in page units when _row_span is 1.
                    capacity_pages = int(entry._row_count) // int(entry._row_span)
                layer_schemas = tuple(
                    (layer, self._entry_layer_schema(entry, layer))
                    for layer in bundle.layers
                )
                metadata.append(
                    UcmPoolMetadata(
                        name=f"{bundle.name}:{entry.name}",
                        pool_name=str(entry.name),
                        source_pool=str(bundle.source_pool),
                        store_group=bundle.name,
                        page_size=entry.page_size,
                        capacity_pages=capacity_pages,
                        layer_schemas=layer_schemas,
                        device_buffers=tuple(
                            (int(buffer.data_ptr()), int(buffer.nbytes))
                            for buffer in entry.kv_buffer
                            if buffer.data_ptr() and buffer.nbytes
                        ),
                    )
                )
        return metadata

    def _build_pool_bundles(self) -> tuple[_PoolBundle, ...]:
        """Group entries that can share one page/layer Store block schema."""
        grouped: dict[
            tuple[PoolName, tuple[tuple[int, int | tuple[int, ...]], ...]],
            list[DevicePoolEntry],
        ] = {}
        for entry in self.pools.values():
            mapping = tuple(
                (layer, mapped if isinstance(mapped, int) else tuple(mapped))
                for layer, mapped in sorted(entry.layer_mapping.items())
            )
            layers = tuple(layer for layer, _ in mapping)
            if not layers:
                continue
            if any(layer < 0 or layer >= self.num_layers for layer in layers):
                raise ValueError(
                    f"UCM pool {entry.name} has out-of-range layers {layers}."
                )
            grouped.setdefault((entry.indices_from_pool, mapping), []).append(entry)

        bundles = []
        for (source_pool, mapping), entries in grouped.items():
            layers = tuple(layer for layer, _ in mapping)
            ordered = tuple(sorted(entries, key=lambda entry: str(entry.name)))
            pool_names = tuple(str(entry.name) for entry in ordered)
            by_schema: dict[tuple[int, ...], list[int]] = {}
            for layer in layers:
                schema = tuple(
                    size
                    for entry in ordered
                    for size, _ in self._entry_layer_schema(entry, layer)
                )
                if not schema:
                    raise ValueError(
                        f"UCM pool group {source_pool} has no fragments at layer {layer}."
                    )
                by_schema.setdefault(schema, []).append(layer)
            for tensor_sizes, schema_layers in sorted(by_schema.items()):
                shard_size = sum(tensor_sizes)
                # LayerSplit ranks share a full-model block but register local layers.
                shard_count = (
                    self.num_layers if self._layer_split_enabled else len(schema_layers)
                )
                name = _pool_group_name(pool_names, shard_size, shard_count)
                bundles.append(
                    _PoolBundle(
                        name,
                        source_pool,
                        tuple(schema_layers),
                        ordered,
                        tuple(
                            fragment
                            for layer in schema_layers
                            for entry in ordered
                            for fragment in self._entry_layer_schema(entry, layer)
                        ),
                        tensor_sizes,
                        shard_size,
                    )
                )
        name_counts: dict[str, int] = {}
        for bundle in bundles:
            name_counts[bundle.name] = name_counts.get(bundle.name, 0) + 1
        if any(count > 1 for count in name_counts.values()):
            # Keep short names unless distinct bundles have the same shortest
            # pool name, total shard bytes, and layer count.
            disambiguated = []
            for bundle in bundles:
                if name_counts[bundle.name] > 1:
                    layout = (
                        str(bundle.source_pool),
                        tuple(str(entry.name) for entry in bundle.entries),
                        bundle.layers,
                        bundle.tensor_size_list,
                        bundle.fragments,
                    )
                    suffix = hashlib.sha256(repr(layout).encode("utf-8")).hexdigest()[
                        :10
                    ]
                    bundle = replace(bundle, name=f"{bundle.name}__h{suffix}")
                disambiguated.append(bundle)
            bundles = disambiguated
        names = [bundle.name for bundle in bundles]
        if len(names) != len(set(names)):
            raise ValueError(
                "UCM Store group names remain ambiguous after layout hashing."
            )
        return tuple(bundles)

    def _log_pool_topology(self) -> None:
        logger.info(
            "UCM device-pool topology: linker=%s layers=%d page_size=%d pools=%d "
            "bundles=%d tp=%d/%d cp=%d/%d replicated=%s.",
            type(self).__name__,
            self.num_layers,
            self.page_size,
            len(self.pools),
            len(self._bundles),
            self._tp_rank,
            self._tp_size,
            self._attn_cp_rank,
            self._attn_cp_size,
            self.pool_group.rank_replicated,
        )
        for bundle in self._bundles:
            logger.info(
                "UCM pool bundle=%s source=%s pools=%s "
                "page_block_tensors=%d page_block_bytes=%d.",
                bundle.name,
                bundle.source_pool,
                [str(entry.name) for entry in bundle.entries],
                len(bundle.fragments),
                bundle.shard_size * len(bundle.layers),
            )

    @staticmethod
    def _entry_layer_schema(
        entry: DevicePoolEntry, layer: int
    ) -> tuple[tuple[int, int], ...]:
        mapped = entry.layer_mapping.get(layer)
        if mapped is None:
            return ()
        buffer_indices = (mapped,) if isinstance(mapped, int) else tuple(mapped)
        return tuple(
            (int(component[index][2]), int(offsets[index]))
            for component, offsets in zip(entry.buffer_meta, entry._component_offsets)
            for index in buffer_indices
        )

    def _build_layer_pointer_layouts(
        self,
    ) -> dict[tuple[PoolName, int], _LayerPointerLayout]:
        layouts: dict[tuple[PoolName, int], _LayerPointerLayout] = {}
        for bundle in self._bundles:
            for entry in bundle.entries:
                for layer in bundle.layers:
                    key = (entry.name, layer)
                    if key in layouts:
                        continue
                    mapped = entry.layer_mapping[layer]
                    buffer_indices = (
                        (mapped,) if isinstance(mapped, int) else tuple(mapped)
                    )
                    # Match DevicePoolEntry.get_prepared_layer_range_meta's
                    # component-then-buffer order exactly.
                    items = [
                        (*component[index], offsets[index])
                        for component, offsets in zip(
                            entry.buffer_meta, entry._component_offsets
                        )
                        for index in buffer_indices
                    ]
                    if not items or (not entry.packed and len(items) != 1):
                        raise ValueError(
                            f"UCM pool {entry.name} layer={layer} has an unsupported "
                            f"address layout: fragments={len(items)} packed={entry.packed}."
                        )
                    bases = np.asarray([item[0] for item in items], dtype=np.uint64)
                    strides = np.asarray([item[1] for item in items], dtype=np.uint64)
                    bases.setflags(write=False)
                    strides.setflags(write=False)
                    layouts[key] = _LayerPointerLayout(
                        bases=bases,
                        strides=strides,
                        schema=tuple((int(item[2]), int(item[3])) for item in items),
                    )
        return layouts

    def _entry_layer_rows(
        self,
        entry: DevicePoolEntry,
        layer: int,
        locations: np.ndarray,
    ) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
        layout = self._layer_pointer_layouts[(entry.name, layer)]
        # Only the page rows change per transfer. Compute the address matrix
        # without rebuilding a Python size/offset list for every page.
        pointer_matrix = (
            locations[:, None] * layout.strides[None, :] + layout.bases[None, :]
        )
        return pointer_matrix, layout.schema

    def _page_transfers(
        self,
        transfers: list[PoolTransfer],
        *,
        for_io: bool,
        lazy_addresses: bool = False,
    ) -> list[UcmLayerTransfer]:
        by_name = {transfer.name: transfer for transfer in transfers}
        result: list[UcmLayerTransfer] = []
        locations_by_pool: dict[PoolName, np.ndarray] = {}
        cpu_indices: dict[int, torch.Tensor] = {}
        for bundle in self._bundles:
            members = [(entry, by_name.get(entry.name)) for entry in bundle.entries]
            if any(transfer is None or not transfer.keys for _, transfer in members):
                continue
            page_keys = tuple(members[0][1].keys)
            hit_policy = members[0][1].hit_policy
            if any(
                tuple(transfer.keys) != page_keys or transfer.hit_policy != hit_policy
                for _, transfer in members[1:]
            ):
                raise ValueError(
                    f"UCM store bundle {bundle.name} has inconsistent source transfer metadata."
                )

            addresses = None
            address_builder = None
            if for_io:
                prepared_locations = []
                for entry, transfer in members:
                    if transfer.host_indices is None:
                        raise ValueError(
                            f"UCM {entry.name} transfer has no device indices."
                        )
                    if entry.name not in locations_by_pool:
                        # KV and sidecar pools can share one source tensor.
                        # Snapshot it once, but preserve each pool's row geometry.
                        indices = transfer.host_indices
                        source_id = id(indices)
                        if source_id not in cpu_indices:
                            cpu_indices[source_id] = indices.detach().cpu()
                        locations_by_pool[entry.name] = np.asarray(
                            entry.prepare_locations(cpu_indices[source_id]),
                            dtype=np.uint64,
                        )
                    prepared_locations.append(locations_by_pool[entry.name])

                page_count = len(page_keys)

                def build_addresses(
                    layer_index,
                    rows=None,
                    bundle=bundle,
                    locations=tuple(prepared_locations),
                    page_count=page_count,
                ):
                    layer = bundle.layers[layer_index]
                    if rows is None:
                        rows = np.empty(
                            (page_count, len(bundle.tensor_size_list)), dtype=np.uint64
                        )
                    column = 0
                    for entry, pool_locations in zip(bundle.entries, locations):
                        entry_rows, schema = self._entry_layer_rows(
                            entry, layer, pool_locations
                        )
                        if entry_rows.shape != (page_count, len(schema)):
                            raise ValueError(
                                f"UCM bundle {bundle.name} is missing "
                                f"{entry.name} layer={layer}."
                            )
                        next_column = column + len(schema)
                        rows[:, column:next_column] = entry_rows
                        column = next_column
                    return rows

                if lazy_addresses:
                    address_builder = build_addresses
                else:
                    addresses = np.empty(
                        (
                            len(bundle.layers),
                            page_count,
                            len(bundle.tensor_size_list),
                        ),
                        dtype=np.uint64,
                    )
                    for i in range(len(bundle.layers)):
                        build_addresses(i, rows=addresses[i])
            result.append(
                UcmLayerTransfer(
                    store_group=bundle.name,
                    source_pool=str(bundle.source_pool),
                    pools=tuple(str(entry.name) for entry in bundle.entries),
                    layers=bundle.layers,
                    shard_size=bundle.shard_size,
                    tensor_size_list=bundle.tensor_size_list,
                    page_keys=page_keys,
                    addresses=addresses,
                    address_builder=address_builder,
                    fragments=bundle.fragments,
                    hit_policy=str(getattr(hit_policy, "value", hit_policy)),
                )
            )
        return result

    def _expand(self, transfers: list[PoolTransfer], **kwargs) -> list[PoolTransfer]:
        return self.pool_group.resolve_transfers(transfers, **kwargs)

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer], peer_hint: object | None = None
    ) -> Future[list[int]] | None:
        """Probe the configured UCM store. Peer routing hints are ignored."""
        if self._closed or self._lookup_thread is None:
            return None
        if not self._lookup_thread.is_alive():
            return None
        future: Future[list[int]] = Future()
        self._lookup_queue.put((future, rid, list(transfers)))
        return future

    def _lookup_worker(self) -> None:
        while True:
            task = self._lookup_queue.get()
            try:
                if task is None:
                    return
                future, rid, transfers = task
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    # Only the scheduler owns incremental lookup progress.
                    result = self.lookup(rid, transfers, track_progress=False)
                    future.set_result(result)
                except BaseException as error:
                    future.set_exception(error)
            finally:
                self._lookup_queue.task_done()

    @_record_interface_duration
    def lookup(
        self, rid: str, transfers: list[PoolTransfer], *, track_progress: bool = True
    ) -> list[int]:
        expanded = self._expand(transfers)
        if not expanded:
            return []
        kv_transfer = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV),
            None,
        )
        page_keys = list(kv_transfer.keys or ()) if kv_transfer is not None else []
        if not page_keys:
            return []
        if not self._lookup_owner:
            # SGLang intersects each rank's restorable-boundary set. Supplying
            # every boundary is neutral while the local host owner probes its
            # shared Cache/Posix view.
            self._record_metrics(lookup_skipped_total=1)
            return list(range(1, len(page_keys) + 1))
        lookup_transfers = self._page_transfers(expanded, for_io=False)
        if not lookup_transfers:
            return []
        transfer_keys = tuple(
            (
                transfer.store_group,
                transfer.source_pool,
                transfer.pools,
                transfer.layers,
                transfer.hit_policy,
                transfer.page_keys,
            )
            for transfer in lookup_transfers
        )
        previous = self._lookup_progress.get(rid) if track_progress else None
        resume_from_pages = 0
        if (
            previous is not None
            and previous.hit_pages <= len(page_keys)
            and previous.page_keys == tuple(page_keys[: len(previous.page_keys)])
            and len(previous.transfer_keys) == len(transfer_keys)
            and all(
                old[:-1] == new[:-1] and old[-1] == new[-1][: len(old[-1])]
                for old, new in zip(previous.transfer_keys, transfer_keys)
            )
        ):
            resume_from_pages = previous.hit_pages
        lookup_succeeded = False
        try:
            result = self.adapter.lookup(
                lookup_transfers,
                page_keys,
                resume_from_pages=resume_from_pages,
            )
            lookup_succeeded = True
        except Exception as exc:
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLookup] lookup_failed request_id=%s external_query_tokens=%d error=%r",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
                len(page_keys) * self.page_size,
                exc,
            )
            raise
        finally:
            if self._metrics_enabled:
                values = {
                    "lookup_requests_total": 1,
                    "lookup_resumed_total": int(resume_from_pages > 0),
                }
                if lookup_succeeded:
                    # Local restorable boundary, not final cross-rank token reuse.
                    values["lookup_query_pages_total"] = len(page_keys)
                    values["lookup_hit_pages_total"] = result[-1] if result else 0
                else:
                    values["lookup_errors_total"] = 1
                self._record_metrics(**values)
        if not track_progress:
            return result
        self._lookup_progress[rid] = _LookupProgress(
            tuple(page_keys), transfer_keys, result[-1] if result else 0
        )
        self._lookup_progress.move_to_end(rid)
        if len(self._lookup_progress) > _LOOKUP_PROGRESS_MAX_REQUESTS:
            self._lookup_progress.popitem(last=False)
        return result

    @_record_interface_duration
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        self._lookup_progress.pop(rid, None)
        try:
            expanded = self._expand(
                transfers, allow_partial=True, allow_missing_kv=True
            )
        except Exception as exc:
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] load_failed request_id=%s error=%r",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
                exc,
            )
            raise
        if not expanded:
            return False
        if rid in self._pending_loads:
            logger.error(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] load_rejected request_id=%s reason=already_queued",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
            )
            raise RuntimeError(f"UCM load for rid={rid} is already queued.")
        self._pending_loads[rid] = expanded
        self._record_metrics(load_requests_total=1)
        return True

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Queue all-layer restoration; completion means device writes stopped."""
        if self._closed or not self._load_thread.is_alive():
            return None
        expanded = self._expand(transfers, allow_partial=True, allow_missing_kv=True)
        if not expanded:
            return None
        self._freeze_gc_once()
        ready_events = self._record_transfer_events()
        future: Future[bool] = Future()
        observation = LinkerOperation.begin(self._metrics_enabled, "prefetch")
        self._load_queue.put(_PrefetchLoad(expanded, ready_events, future, observation))
        return future

    def cancel_queued_load(self, rid: str) -> bool:
        cancelled = self._pending_loads.pop(rid, None) is not None
        if cancelled:
            self._record_metrics(load_cancelled_requests_total=1)
        return cancelled

    def num_completed_loads(self) -> int:
        return self._completed_loads.qsize()

    def pop_completed_load(self) -> list[str]:
        return self._completed_loads.get_nowait()

    def _freeze_gc_once(self) -> None:
        if not self._gc_frozen:
            freeze_gc("UCM direct linker")
            self._gc_frozen = True

    def _record_transfer_events(self) -> list[object]:
        record_ready = getattr(self, "record_transfer_ready", None)
        if record_ready is not None:
            ready = record_ready()
            if hasattr(ready, "indices_ready"):
                events = [ready.indices_ready]
                if ready.forward_done is not None:
                    events.append(ready.forward_done)
                return events
            return ready.events

        # Fall back when this SGLang build has no record_transfer_ready helper.
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            forward_done = device_module.Event()
            forward_done.record(self.forward_stream)
            events.append(forward_done)
        return events

    def _wait_transfer_events(
        self, events: list[object], *, measure_load_indices: bool = False
    ) -> int:
        # Address preparation reads indices on CPU. Only the dependency on
        # earlier device-page use can be delegated to Cache's copy streams.
        timings = {}
        start_timing(
            timings,
            "load_indices_sync_duration_ms",
            measure_load_indices and self._metrics_enabled,
        )
        try:
            events[0].synchronize()
        finally:
            finish_timing(timings, "load_indices_sync_duration_ms")
        if len(events) == 1:
            return 0
        forward_done = events[1]
        if getattr(self.adapter, "supports_transfer_prerequisite", False):
            handle = int(getattr(forward_done, "cuda_event", 0) or 0)
            if handle:
                return handle
        forward_done.synchronize()
        return 0

    @_record_interface_duration
    def start_layer_wise_loading(self) -> int:
        if not self._pending_loads:
            return -1
        pending = self._pending_loads
        self._pending_loads = {}
        self._freeze_gc_once()
        counter_index = self.layer_done_counter.update_producer()
        if self._requires_load_finish:
            self._load_results[counter_index] = Future()
        ready_events = self._record_transfer_events()
        observation = LinkerOperation.begin(self._metrics_enabled, "load")
        self._load_queue.put((counter_index, pending, ready_events, observation))
        return counter_index

    @_record_interface_duration
    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        if counter_index < 0:
            return True
        result = self._load_results[counter_index]
        try:
            landed = result.result()
            return self.layer_done_counter.finish(counter_index) and landed
        finally:
            self._load_results.pop(counter_index, None)

    def _load_worker(self) -> None:
        layer_split = self._layer_split_enabled
        while True:
            task = self._load_queue.get()
            try:
                if task is None:
                    return
                prefetch = isinstance(task, _PrefetchLoad)
                if prefetch:
                    if not task.future.set_running_or_notify_cancel():
                        continue
                    counter_index = -1
                    pending = {"prefetch": task.transfers}
                    ready_events = task.ready_events
                    observation = task.observation
                else:
                    counter_index, pending, ready_events, observation = task
                if observation is not None:
                    observation.start()
                landed = True
                active_layer = -1
                timings = {}
                prepare_metric = (
                    "prefetch_prepare_duration_ms"
                    if prefetch
                    else "load_prepare_duration_ms"
                )
                try:
                    start_timing(timings, prepare_metric, self._metrics_enabled)
                    prerequisite_handle = self._wait_transfer_events(
                        ready_events, measure_load_indices=True
                    )
                    page_transfers = [
                        transfer
                        for request in pending.values()
                        for transfer in self._page_transfers(
                            request, for_io=True, lazy_addresses=True
                        )
                    ]
                    prepared_transfers = self.adapter.prepare_load(page_transfers)
                    finish_timing(timings, prepare_metric)
                    # Keep submitting without blocking on an earlier layer.
                    # Reap ready layers between submissions so the first layer
                    # can start computing before the entire batch is submitted.
                    in_flight: dict[int, list[Any]] = {}
                    next_complete = 0

                    def complete_layer(layer):
                        self.adapter.wait(in_flight.pop(layer))
                        finish_timing(
                            timings,
                            "load_layer_duration_ms",
                            timing_key=layer,
                        )
                        if not prefetch:
                            self.layer_done_counter.complete(counter_index, layer)
                            self._record_metrics(load_ready_layers_total=1)

                    try:
                        layers = (
                            self._owned_layers
                            if layer_split
                            else range(self.num_layers)
                        )
                        for layer in layers:
                            active_layer = layer
                            start_timing(
                                timings,
                                layer,
                                self._metrics_enabled,
                            )
                            in_flight[layer] = self.adapter.submit_prepared_load_layer(
                                prepared_transfers,
                                layer,
                                prerequisite_handle=prerequisite_handle,
                            )
                            if layer_split:
                                # Submit all owned layers before waiting in model order.
                                continue
                            while next_complete <= layer:
                                # complete_layer() pops the layer before
                                # waiting; tracking it here lets the cleanup
                                # below finish its timing if that wait raises.
                                active_layer = next_complete
                                tasks = in_flight[next_complete]
                                if not all(self.adapter.check(t) for t in tasks):
                                    break
                                complete_layer(next_complete)
                                next_complete += 1

                        while in_flight:
                            active_layer = next(iter(in_flight))
                            complete_layer(active_layer)
                    finally:
                        # A failed submit or wait must not leave prefetched
                        # tasks writing into device slots after this batch ends.
                        if active_layer not in in_flight:
                            finish_timing(
                                timings,
                                "load_layer_duration_ms",
                                timing_key=active_layer,
                            )
                        for drain_layer, tasks in in_flight.items():
                            try:
                                self.adapter.wait(tasks)
                            except Exception as drain_error:
                                logger.exception(
                                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                                    "[CacheLoad] cleanup_failed request_ids=%s "
                                    "load_batch_id=%d layer=%d error=%r",
                                    self._dp_rank,
                                    self._attn_dp_rank,
                                    self._tp_rank,
                                    list(pending),
                                    counter_index,
                                    drain_layer,
                                    drain_error,
                                )
                            finally:
                                finish_timing(
                                    timings,
                                    "load_layer_duration_ms",
                                    timing_key=drain_layer,
                                )
                except BaseException as error:
                    landed = False
                    if not prefetch:
                        self.layer_done_counter.fail(counter_index, error)
                    logger.exception(
                        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                        "[CacheLoad] load_failed load_batch_id=%d "
                        "layer=%d requests=%d request_ids=%s error=%r",
                        self._dp_rank,
                        self._attn_dp_rank,
                        self._tp_rank,
                        counter_index,
                        active_layer,
                        len(pending),
                        list(pending),
                        error,
                    )
                finally:
                    finish_timing(timings, prepare_metric)
                    if observation is not None:
                        observation.finish(landed)
                    if prefetch:
                        task.future.set_result(landed)
                    elif self._requires_load_finish:
                        self._load_results[counter_index].set_result(landed)
                    elif landed or not layer_split:
                        self._completed_loads.put(list(pending))
            finally:
                self._load_queue.task_done()

    def _partition_offload(self, expanded: list[PoolTransfer]) -> list[PoolTransfer]:
        # Empty transfers cannot be dumped or supply a tail key for owner selection.
        if not all(transfer.keys for transfer in expanded):
            expanded = [transfer for transfer in expanded if transfer.keys]
        if not expanded:
            return []
        if len(self._dump_ranks) == 1:
            return expanded if self._tp_rank == self._dump_ranks[0] else []

        rank_index = self._dump_ranks.index(self._tp_rank)
        rank_count = len(self._dump_ranks)
        selected = []
        index_views: dict[tuple[int, int, int], torch.Tensor] = {}
        tail_owner = None
        for transfer in expanded:
            entry = self.pools[transfer.name]
            if entry.indices_from_pool != PoolName.KV:
                if tail_owner is None:
                    # Keep every auxiliary pool at a node boundary together.
                    # Prefer a nonempty KV tail key; otherwise use an auxiliary
                    # tail key. The choice is independent of local GPU addresses.
                    key_transfer = min(
                        expanded,
                        key=lambda t: (
                            self.pools[t.name].indices_from_pool != PoolName.KV,
                            str(t.name),
                        ),
                    )
                    digest = hashlib.sha256(
                        key_transfer.keys[-1].encode("utf-8")
                    ).digest()
                    tail_owner = self._dump_ranks[
                        int.from_bytes(digest[:8], "little") % rank_count
                    ]
                if self._tp_rank == tail_owner:
                    selected.append(transfer)
                continue

            pages = len(transfer.keys)
            start = pages * rank_index // rank_count
            end = pages * (rank_index + 1) // rank_count
            if start == end:
                continue
            if start == 0 and end == pages:
                selected.append(transfer)
                continue
            # Slice complete physical pages before any CPU snapshot. Reuse the
            # view when KV/indexer pools share the same source and page range.
            indices = transfer.host_indices
            first, last = start * entry.page_size, end * entry.page_size
            view_key = (id(indices), first, last)
            if view_key not in index_views:
                index_views[view_key] = indices.reshape(-1)[first:last]
            selected.append(
                replace(
                    transfer,
                    keys=transfer.keys[start:end],
                    host_indices=index_views[view_key],
                )
            )
        return selected

    @_record_interface_duration
    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        # Newer SGLang passes session ownership for optional backend
        # attribution. UCM block identities are independent of that hint.
        del session_id
        expanded = self._expand(transfers, allow_partial=True)
        if not expanded:
            return False
        self._freeze_gc_once()
        selected = self._partition_offload(expanded)
        if not selected:
            self._record_metrics(offload_skipped_total=1)
            # Empty ranks still occupy their position in the node-result FIFO.
            self._offload_queue.put(([], [], None))
            return True
        ready_events = self._record_transfer_events()
        observation = LinkerOperation.begin(self._metrics_enabled, "offload")
        self._offload_queue.put((selected, ready_events, observation))
        return True

    def _submit_node_offload(
        self,
        pending: _PendingOffload,
        expanded: list[PoolTransfer],
        ready_events: list[object],
        observation: LinkerOperation | None,
    ) -> None:
        if not expanded:
            pending.result = True
            return
        pending.observation = observation
        if observation is not None:
            observation.start()
        timings = pending.timings
        try:
            start_timing(timings, "offload_prepare_duration_ms", self._metrics_enabled)
            prerequisite_handle = self._wait_transfer_events(ready_events)
            pending.transfers = self._page_transfers(expanded, for_io=True)
            finish_timing(timings, "offload_prepare_duration_ms")
            start_timing(timings, "offload_io_duration_ms", self._metrics_enabled)
            pending.tasks = self.adapter.submit_offload(
                pending.transfers, prerequisite_handle=prerequisite_handle
            )
        except BaseException as exc:
            finish_timing(timings, "offload_prepare_duration_ms")
            finish_timing(timings, "offload_io_duration_ms")
            if observation is not None:
                observation.finish(False)
            logger.exception(
                "UCM offload submit failed tp_rank=%d node=%d error=%r",
                self._tp_rank,
                pending.sequence,
                exc,
            )
            pending.result = False
        else:
            # Keep address arrays and events alive until the tasks are reaped.
            pending.ready_events = ready_events

    def _poll_node_offload(self, pending: _PendingOffload) -> None:
        try:
            completed = all(self.adapter.check(t) for t in pending.tasks)
        except BaseException as exc:
            logger.exception(
                "UCM offload check failed tp_rank=%d node=%d error=%r",
                self._tp_rank,
                pending.sequence,
                exc,
            )
            # An error may leave native tasks active. Wait reaps
            # every handle before tree locks are released.
            pending.result = False
            completed = True
        if not completed:
            return
        if pending.result is None:
            pending.result = True
        try:
            # Check does not consume a task handle. Wait obtains its
            # final status and releases it after Check reports done.
            self.adapter.wait(pending.tasks)
        except BaseException as exc:
            logger.exception(
                "UCM offload failed tp_rank=%d node=%d error=%r",
                self._tp_rank,
                pending.sequence,
                exc,
            )
            pending.result = False
        finish_timing(pending.timings, "offload_io_duration_ms")
        if pending.observation is not None:
            pending.observation.finish(pending.result)
        pending.tasks = []
        pending.transfers = []
        pending.ready_events = []

    def _offload_worker(self) -> None:
        in_flight: deque[_PendingOffload] = deque()
        no_task = object()
        next_poll_at = 0.0
        sequence = 0

        while True:
            try:
                task = (
                    self._offload_queue.get(
                        timeout=max(0.0, next_poll_at - time.perf_counter())
                    )
                    if in_flight
                    else self._offload_queue.get()
                )
            except Empty:
                task = no_task
            if task is None:
                # close() enqueues the sentinel after reset() drains work.
                self._offload_queue.task_done()
                return

            if task is not no_task:
                sequence += 1
                pending = _PendingOffload(sequence, [], [], [])
                in_flight.append(pending)
                self._submit_node_offload(pending, *task)

            if in_flight and time.perf_counter() >= next_poll_at:
                for pending in in_flight:
                    if pending.result is None:
                        self._poll_node_offload(pending)
                next_poll_at = time.perf_counter() + _OFFLOAD_POLL_INTERVAL_S

            while in_flight and in_flight[0].result is not None:
                pending = in_flight.popleft()
                self._offload_results.put(pending.result)
                self._offload_queue.task_done()
            if not in_flight:
                next_poll_at = 0.0

    def num_completed_offloads(self) -> int:
        return self._offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self._offload_results.get_nowait()

    @staticmethod
    def _drain(queue: Queue) -> None:
        while True:
            try:
                queue.get_nowait()
            except Empty:
                return

    def reset(self) -> None:
        self._lookup_queue.join()
        self._lookup_progress.clear()
        self._record_metrics(load_cancelled_requests_total=len(self._pending_loads))
        self._pending_loads.clear()
        self._load_queue.join()
        self._load_results.clear()
        self._offload_queue.join()
        self._drain(self._completed_loads)
        self._drain(self._offload_results)
        self.layer_done_counter.reset()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.reset()
        self._stop_workers()
        try:
            self.adapter.close()
        finally:
            shutdown_metrics_logger(self._metrics_logger)
            if self._layer_split_enabled:
                self.layer_done_counter.close()

    def _stop_workers(self) -> None:
        if self._lookup_thread is not None:
            self._lookup_queue.put(None)
            self._lookup_thread.join()
        self._load_queue.put(None)
        self._offload_queue.put(None)
        self._load_thread.join()
        self._offload_thread.join()


@dataclass
class _SavePlan:
    transfers: list[PoolTransfer]
    page_ids: set[int]
    completion: Future[bool]
    queued_layers: set[int] = field(default_factory=set)
    pending_layer_count: int = 0
    forward_success: bool | None = None
    failed: bool = False
    settled: bool = False
    prepared: dict | None = None


class LayerwiseSaver:
    def __init__(self, linker: UcmLayerWiseLinker):
        self._linker = linker
        self.producer_index = -1
        self.consumer_index = -1

    def save_layer(self, layer_id: int) -> None:
        self._linker._enqueue_save_layer(self.consumer_index, layer_id)


class UcmLayerWiseLinker(UcmDirectLinker):
    def __init__(self, *args, **kwargs):
        self.saver = LayerwiseSaver(self)
        self.save_plans: dict[int, _SavePlan] = {}
        self._save_lock = threading.Lock()
        self.put_wait_queue = Queue()
        # Source-page bookkeeping is accessed only by the cache-owning thread.
        self._page_receipts: dict[int, tuple[str, Future[bool]]] = {}
        self._pinned_pages: set[int] = set()
        self._deferred_free: set[int] = set()
        self.release_source_pages = None
        self._accept_saves = True
        super().__init__(*args, **kwargs)
        self._save_owner = self._tp_rank == self._dump_ranks[0]
        self._save_layers = frozenset(
            layer for bundle in self._bundles for layer in bundle.layers
        )
        self.put_wait_thread = threading.Thread(
            target=self._put_wait_worker,
            daemon=True,
            name=f"ucm-put-wait-tp{self._tp_rank}",
        )
        self.put_wait_thread.start()

    def begin_layerwise_save(self, transfers: list[PoolTransfer]) -> int:
        if not self._accept_saves:
            return -1
        completion = Future()
        page_keys = {}
        by_pool: dict[PoolName, list[PoolTransfer]] = {}
        for transfer in transfers:
            slots = transfer.device_indices.reshape(-1, self.page_size)
            page_ids = (slots[:, 0] // self.page_size).tolist()
            page_keys.update(zip(page_ids, transfer.keys, strict=True))
            if self._save_owner:
                for item in self._expand([transfer]):
                    by_pool.setdefault(item.name, []).append(item)

        expanded = []
        merged_indices = {}
        for items in by_pool.values():
            if len(items) == 1:
                expanded.append(items[0])
                continue
            # DSA KV and Indexer often refer to the same request slot tensors.
            sources = tuple(id(item.host_indices) for item in items)
            if sources not in merged_indices:
                merged_indices[sources] = torch.cat(
                    [item.host_indices for item in items]
                )
            expanded.append(
                replace(
                    items[0],
                    keys=[key for item in items for key in item.keys],
                    host_indices=merged_indices[sources],
                )
            )
        if not page_keys:
            return -1
        new_pages = set(page_keys)
        for page_id, key in page_keys.items():
            self._page_receipts[page_id] = (key, completion)
        self._pinned_pages.update(new_pages)
        self.saver.producer_index += 1
        index = self.saver.producer_index
        self.save_plans[index] = _SavePlan(expanded, new_pages, completion)
        return index

    def _enqueue_save_layer(self, index: int, layer_id: int) -> None:
        if index < 0 or layer_id not in self._save_layers:
            return
        plan = self.save_plans[index]
        event = None
        if self._save_owner:
            event = device_module.Event()
            event.record()
        with self._save_lock:
            plan.queued_layers.add(layer_id)
            plan.pending_layer_count += 1
        self._offload_queue.put(_LayerPut(index, layer_id, event))

    def finish_forward(self, save_index: int, success: bool) -> None:
        with self._save_lock:
            plan = self.save_plans[save_index]
            plan.forward_success = success
            result = self._save_result(plan)
        if result is not None:
            plan.completion.set_result(result)

    def _save_result(self, plan: _SavePlan) -> bool | None:
        # Called with the state lock held. Future callbacks run outside it.
        if plan.settled or plan.forward_success is None or plan.pending_layer_count:
            return None
        plan.settled = True
        return (
            plan.forward_success
            and not plan.failed
            and plan.queued_layers == self._save_layers
        )

    def _finish_save_layer(self, index: int, success: bool) -> None:
        with self._save_lock:
            plan = self.save_plans[index]
            plan.failed |= not success
            plan.pending_layer_count -= 1
            result = self._save_result(plan)
        if result is not None:
            plan.completion.set_result(result)

    def _try_submit_layer(self, work: _LayerPut) -> bool:
        if not self._save_owner:
            self._finish_save_layer(work.save_index, True)
            return True
        plan = self.save_plans[work.save_index]
        event = work.ready_event
        if plan.prepared is None:
            try:
                transfers = self._page_transfers(
                    plan.transfers, for_io=True, lazy_addresses=True
                )
                plan.prepared = self.adapter.prepare_offload(transfers)
            except Exception as exc:
                logger.exception(
                    "UCM layerwise address preparation failed batch=%d error=%r",
                    work.save_index,
                    exc,
                )
                plan.prepared = {}
        if work.layer_id not in plan.prepared:
            self._finish_save_layer(work.save_index, False)
            return True
        try:
            handle = 0
            if self.adapter.supports_transfer_prerequisite:
                handle = int(getattr(event, "cuda_event", 0) or 0)
            if not handle and not event.query():
                return False
            tasks, error = self.adapter.submit_prepared_offload_layer(
                plan.prepared, work.layer_id, prerequisite_handle=handle
            )
        except Exception as exc:
            logger.exception(
                "UCM layerwise PUT failed batch=%d layer=%d error=%r",
                work.save_index,
                work.layer_id,
                exc,
            )
            self._finish_save_layer(work.save_index, False)
            return True
        if error is not None:
            logger.error(
                "UCM layerwise PUT submit failed batch=%d layer=%d error=%r",
                work.save_index,
                work.layer_id,
                error,
                exc_info=error,
            )
        if tasks:
            self.put_wait_queue.put((work, tasks, error is None))
        else:
            self._finish_save_layer(work.save_index, False)
        return True

    def _offload_worker(self) -> None:
        in_flight: deque[_PendingOffload | _NodeAck] = deque()
        deferred_layer_puts: deque[_LayerPut] = deque()
        no_task = object()
        next_poll_at = 0.0
        sequence = 0

        def submit_or_defer_layer(work: _LayerPut) -> bool:
            if not self._try_submit_layer(work):
                deferred_layer_puts.append(work)
                return False
            self._offload_queue.task_done()
            return True

        while True:
            try:
                task = (
                    self._offload_queue.get(
                        timeout=max(0.0, next_poll_at - time.perf_counter())
                    )
                    if in_flight or deferred_layer_puts
                    else self._offload_queue.get()
                )
            except Empty:
                task = no_task
            if task is None:
                self._offload_queue.task_done()
                return

            if isinstance(task, _LayerPut):
                if not submit_or_defer_layer(task):
                    next_poll_at = min(
                        next_poll_at, time.perf_counter() + _LAYERWISE_POLL_INTERVAL_S
                    )
            elif task is not no_task:
                sequence += 1
                if isinstance(task, _NodeAck):
                    in_flight.append(task)
                else:
                    pending = _PendingOffload(sequence, [], [], [])
                    in_flight.append(pending)
                    self._submit_node_offload(pending, *task)

            now = time.perf_counter()
            if (in_flight or deferred_layer_puts) and now >= next_poll_at:
                for _ in range(len(deferred_layer_puts)):
                    submit_or_defer_layer(deferred_layer_puts.popleft())
                for pending in in_flight:
                    if isinstance(pending, _PendingOffload) and pending.result is None:
                        self._poll_node_offload(pending)
                next_poll_at = time.perf_counter() + (
                    _LAYERWISE_POLL_INTERVAL_S
                    if deferred_layer_puts
                    else _OFFLOAD_POLL_INTERVAL_S
                )

            while in_flight:
                pending = in_flight[0]
                if isinstance(pending, _NodeAck):
                    if not pending.receipt.done():
                        break
                    receipt = pending.receipt
                    result = receipt.result()
                else:
                    if pending.result is None:
                        break
                    receipt = None
                    result = pending.result
                in_flight.popleft()
                self._offload_results.put((result, receipt))
                self._offload_queue.task_done()
            if not in_flight and not deferred_layer_puts:
                next_poll_at = 0.0

    def _put_wait_worker(self) -> None:
        while (item := self.put_wait_queue.get()) is not None:
            work, tasks, success = item
            try:
                self.adapter.wait(tasks)
            except Exception as exc:
                logger.exception(
                    "UCM layerwise PUT wait failed batch=%d layer=%d error=%r",
                    work.save_index,
                    work.layer_id,
                    exc,
                )
                success = False
            self._finish_save_layer(work.save_index, success)
            self.put_wait_queue.task_done()
            del item, work, tasks
        self.put_wait_queue.task_done()

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        if not self._accept_saves:
            return False
        kv = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV), None
        )
        if kv is None or not kv.keys or not self._page_receipts:
            return super().offload(transfers, session_id)
        slots = kv.device_indices.reshape(-1, self.page_size)
        page_ids = (slots[:, 0] // self.page_size).tolist()
        receipt: Future[bool] | None = None
        matched = 0
        for key, page_id in zip(kv.keys, page_ids, strict=True):
            entry = self._page_receipts.get(page_id)
            if entry is None or entry[0] != key:
                continue
            if receipt is None:
                receipt = entry[1]
            elif receipt is not entry[1]:
                return False
            matched += 1
        if receipt is None:
            return super().offload(transfers, session_id)
        if matched != len(kv.keys):
            return False
        self._freeze_gc_once()
        self._offload_queue.put(_NodeAck(receipt))
        return True

    def pop_completed_offload(self) -> bool:
        return self._offload_results.get_nowait()[0]

    def take_offload_results(
        self, count: int
    ) -> list[tuple[bool, Future[bool] | None]]:
        return [self._offload_results.get_nowait() for _ in range(count)]

    def invalidate_failed_receipts(
        self,
        successes: list[bool],
        receipts: tuple[Future[bool] | None, ...],
    ) -> None:
        if all(successes):
            return

        failed = {
            receipt
            for success, receipt in zip(successes, receipts, strict=True)
            if not success and receipt is not None
        }
        if not failed:
            return

        self._page_receipts = {
            page: entry
            for page, entry in self._page_receipts.items()
            if entry[1] not in failed
        }

    def filter_free_pages(self, page_ids: list[int]) -> list[int]:
        released = []
        for page_id in page_ids:
            if page_id in self._pinned_pages:
                self._deferred_free.add(page_id)
                continue
            self._page_receipts.pop(page_id, None)
            released.append(page_id)
        return released

    def has_saved_pages(self) -> bool:
        return bool(self._page_receipts or self._pinned_pages)

    def deferred_source_tokens(self) -> int:
        return len(self._deferred_free) * self.page_size

    def num_completed_saves(self) -> int:
        count = 0
        for plan in self.save_plans.values():
            if not plan.completion.done():
                break
            count += 1
        return count

    def commit_completed_saves(self, count: int) -> None:
        released = set()
        for index in list(self.save_plans)[:count]:
            plan = self.save_plans.pop(index)
            self._pinned_pages.difference_update(plan.page_ids)
            released.update(plan.page_ids & self._deferred_free)
        if released:
            self._deferred_free.difference_update(released)
            self.release_source_pages(self.filter_free_pages(sorted(released)))

    def reset(self) -> None:
        self._accept_saves = False
        for index, plan in self.save_plans.items():
            if plan.forward_success is None:
                self.finish_forward(index, False)
        super().reset()
        self.put_wait_queue.join()
        self.commit_completed_saves(len(self.save_plans))
        self._page_receipts.clear()
        self._accept_saves = not self._closed

    def _stop_workers(self) -> None:
        super()._stop_workers()
        self.put_wait_queue.put(None)
        self.put_wait_thread.join()
