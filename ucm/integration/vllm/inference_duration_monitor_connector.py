# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Time forwards and estimate V2 DRAM-to-HBM loads without submitting I/O.

Enable use_inference_duration_monitor on UCMConnector. All monitor options
are top-level settings. No Store configuration or client is needed.

When inference_duration_monitor_enable_io is enabled, report per-rank
bytes and compare layer n's load with layer n-1's compute window.
Also report per-node H2D load summaries grouped by worker host and, for
multi-worker DP instances, combined DP-wide load demand.

Node rates assume concurrent loads. The node timestamps span the earliest
start through the latest end. Use the per-rank windows to reconstruct overlap
across workers or DP instances on the same host.
"""

import math
import socket
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorWorkerMetadata,
    )
except ImportError:
    KVConnectorWorkerMetadata = object

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from ucm.integration.vllm.device import Device, create_device
from ucm.logger import init_logger
from ucm.utils import Config

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def inference_duration_monitor_enabled(extra_config: dict[str, Any]) -> bool:
    """Resolve the monitor switch from inline or YAML-backed UCM config."""
    kv_transfer_config = SimpleNamespace(kv_connector_extra_config=extra_config)
    launch_config = Config(kv_transfer_config).get_config() or {}
    return bool(launch_config.get("use_inference_duration_monitor", False))


@dataclass
class InferenceDurationMonitorMetadata(KVConnectorMetadata):
    """Scheduler-to-worker metadata for a no-I/O monitor step."""

    preempted_req_ids: set[str] = field(default_factory=set)
    scheduled_reqs: int = 0
    new_reqs: int = 0
    new_reqs_with_computed_tokens: int = 0
    scheduled_tokens: int = 0
    total_num_computed_tokens: int = 0
    fake_hit: int = 0
    dp_rank: int = 0
    scheduler_iteration_id: int = -1
    forward_id: int = -1
    # KV group ID -> load records for this step. None disables I/O estimates.
    # An empty mapping still requests timing for a step with no loads.
    load_counts: Optional[dict[int, int]] = None

    @property
    def should_collect_duration(self) -> bool:
        """Sample new requests by default and all nonempty steps in I/O mode."""
        return self.scheduled_tokens > 0 and (
            self.load_counts is not None or self.new_reqs > 0
        )


@dataclass
class _ForwardIO:
    """One rank's copy volume and compute windows, before timing aggregation."""

    layer_bytes: dict[int, Optional[int]]
    unattributed_bytes: int
    forward_ms: float
    layer_ms: dict[int, float]
    host: str = ""
    forward_start_ts_ms: Optional[float] = None
    forward_end_ts_ms: Optional[float] = None
    layer_window_ts_ms: dict[int, tuple[float, float]] = field(default_factory=dict)

    @property
    def forward_load_bytes(self) -> int:
        """Include shared pages once even if their per-layer sizes are unknown."""
        return (
            sum(size or 0 for size in self.layer_bytes.values())
            + self.unattributed_bytes
        )


@dataclass
class _LayerLoadSummary:
    """Concurrent load demand across workers reporting this layer in one DP step."""

    workers: int = 0
    unavailable_workers: int = 0
    missing_window_workers: int = 0
    total_load_bytes: Optional[int] = 0
    total_gbps: float = 0.0
    max_gbps: float = 0.0
    window_start_ts_ms: Optional[float] = None
    window_end_ts_ms: Optional[float] = None

    def add(
        self,
        load_bytes: Optional[int],
        rate: Optional[float],
        window_ts_ms: Optional[tuple[float, float]] = None,
    ) -> None:
        """Accumulate rank-local estimates and flag incomplete bandwidth totals."""
        self.workers += 1
        if load_bytes is None:
            self.total_load_bytes = None
        elif self.total_load_bytes is not None:
            self.total_load_bytes += load_bytes
        if rate is None:
            self.unavailable_workers += 1
        else:
            self.total_gbps += rate
            self.max_gbps = max(self.max_gbps, rate)
        # A rank without a load must not widen the node's transfer window.
        if not load_bytes:
            return
        if window_ts_ms is None:
            self.missing_window_workers += 1
            self.window_start_ts_ms = self.window_end_ts_ms = None
        elif not self.missing_window_workers:
            start_ms, end_ms = window_ts_ms
            if self.window_start_ts_ms is None or start_ms < self.window_start_ts_ms:
                self.window_start_ts_ms = start_ms
            if self.window_end_ts_ms is None or end_ms > self.window_end_ts_ms:
                self.window_end_ts_ms = end_ms


@dataclass
class _UnattributedGroup:
    """A shared transfer whose total size is known only at group level."""

    bytes_per_record: int
    layer_ids: set[int]


def _build_monitor_layout(context, kv_cache_config, caches, *, num_hidden_layers):
    """Return the PP-resolved spec and per-group sizes for one local load target.

    Each group reports bytes by layer, indivisible bytes and affected layer IDs.
    A State checkpoint restored to two targets counts as two loads of this size.
    """
    from .v2.kv_cache_layout import UCMKVCacheLayout

    if context.rank is None:
        raise ValueError("Monitor layout registration requires a worker rank")
    layout = UCMKVCacheLayout(
        context.spec,
        caches,
        kv_cache_config=kv_cache_config,
        num_hidden_layers=num_hidden_layers,
        shared_layer_names=context.shared_kv_cache_layers,
    )
    requested = context.launch_config.get("chunk_size")
    layout.build_store_layouts(
        context.parallel_topology,
        context.rank,
        chunk_size=int(requested) if requested is not None else None,
        state_shard_ranks=context.state_shard_ranks,
    )

    sizes = {}
    for group_id, store in layout.store_layouts.items():
        group = store.group_layout
        if group is None or store.shard is None:
            continue
        # Store keys span PP stages. Only this stage's selected segments reach
        # local HBM. Replica striping applies to dumps, never to loads.
        segments = store.local_segment_bytes
        layers = {layer.layer_index for layer in group.layer_specs}
        if group.segment_layer_ids is None and len(layers) > 1:
            sizes[group_id] = ({}, int(segments.sum()), layers)
            continue
        per_layer = {}
        for layer_id in layers:
            mask = group.segment_mask(layer_id) if len(layers) > 1 else None
            per_layer[layer_id] = int(
                segments.sum() if mask is None else segments[:, mask].sum()
            )
        sizes[group_id] = (per_layer, 0, set())
    return layout.spec, sizes


def _monitor_context(config, vllm_config, kv_cache_config, role):
    """Resolve V2 placement and chunk geometry without the Store launch parser."""
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    from .v2.engine_compat import (
        num_attn_modules,
        resolve_state_shard_ranks,
        shared_kv_cache_layers,
    )
    from .v2.kv_cache_spec import parse_kv_cache_config
    from .v2.runtime import ParallelTopology, _worker_parallel_ranks

    topology = ParallelTopology.from_config(vllm_config)
    worker = role == KVConnectorRole.WORKER
    device = vllm_config.device_config.device_type
    model = vllm_config.model_config
    block_size, _ = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    chunk_size = config.get("chunk_size")
    spec = parse_kv_cache_config(
        kv_cache_config,
        scheduler_block_size=block_size,
        hf_text_config=model.hf_text_config,
        chunk_size=int(chunk_size) if chunk_size is not None else None,
        dcp_size=topology.dcp_size,
        device_type=device,
        defer_chunk_size=topology.pp_size > 1,
        num_attn_module=num_attn_modules(model.hf_config),
    )
    return SimpleNamespace(
        spec=spec,
        launch_config=config,
        parallel_topology=topology,
        rank=_worker_parallel_ranks(topology) if worker else None,
        num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        shared_kv_cache_layers=(
            shared_kv_cache_layers(vllm_config) if worker else frozenset()
        ),
        state_shard_ranks=(
            resolve_state_shard_ranks(
                kv_cache_config, spec, topology, device_type=device
            )
            if worker
            else {}
        ),
    )


class _KVLoadEstimator:
    """Mirror the V2 synchronous restore plan without looking up any keys."""

    def __init__(self, config, vllm_config, kv_cache_config, role):
        if kv_cache_config is None:
            raise ValueError("V2 inference IO monitoring requires KVCacheConfig.")
        try:
            self.context = _monitor_context(config, vllm_config, kv_cache_config, role)
        except ValueError as exc:
            if str(exc) != "connector v2 requires Mamba prefix checkpoints":
                raise
            raise ValueError(
                "V2 monitoring cannot simulate Mamba loads without prefix checkpoints. "
                "For timing only, keep prefix caching disabled and set "
                "inference_duration_monitor_enable_io=false and "
                "inference_duration_monitor_fake_hit_ratio=0."
            ) from exc
        self._cache_config = kv_cache_config
        self._num_hidden_layers = (
            vllm_config.model_config.hf_text_config.num_hidden_layers
        )
        self.spec = self.context.spec
        self._threshold = max(
            int(self.context.launch_config.get("load_tokens_threshold", 0)), 0
        )
        self._record_bytes_by_group = {}
        self._unattributed_groups = {}

    @property
    def block_size(self):
        return self.spec.chunk_size

    def match_tokens(self, total_tokens: int, candidate_tokens: int) -> int:
        if not any(g.restore_policy is not None for g in self.spec.groups):
            return 0
        # With PIECEWISE/eager the V2 scheduler recomputes at least one
        # token. Lookahead tokens can complete a hash but cannot start one.
        available = total_tokens - max(1, self.context.num_hash_lookahead_tokens)
        chunks = max(0, min(candidate_tokens, available)) // self.block_size
        hit = chunks * self.block_size
        return hit if hit > self._threshold else 0

    def count_loads_by_group(self, external_tokens: int) -> dict[int, int]:
        from .v2.kv_cache_spec import RestorePolicy

        # dispatch_planner.build_dispatch_plans loads all FA chunks, the last
        # WA tail, and both running and checkpoint destinations for State.
        chunks = external_tokens // self.block_size
        if not chunks:
            return {}
        counts = {RestorePolicy.FA: chunks, RestorePolicy.WA: 1, RestorePolicy.STATE: 2}
        return {
            group.group_id: counts[group.restore_policy]
            for group in self.spec.groups
            if group.restore_policy is not None
        }

    def register_kv_caches(self, caches):
        self.spec, groups = _build_monitor_layout(
            self.context,
            self._cache_config,
            caches,
            num_hidden_layers=self._num_hidden_layers,
        )
        self._record_bytes_by_group = {
            gid: sizes for gid, (sizes, _, _) in groups.items()
        }
        self._unattributed_groups = {
            gid: _UnattributedGroup(shared, layers)
            for gid, (_, shared, layers) in groups.items()
            if shared
        }

    def estimate_load_bytes(
        self, counts: dict[int, int]
    ) -> tuple[dict[int, Optional[int]], int]:
        """Convert group counts to per-layer bytes and a separate shared total.

        Zero means no load. None means shared pages prevent exact attribution.
        Each transferred byte contributes to the forward total exactly once.
        """
        layer_bytes: dict[int, Optional[int]] = {}
        for group_id, record_bytes in self._record_bytes_by_group.items():
            load_count = counts.get(group_id, 0)
            for layer_id, bytes_per_record in record_bytes.items():
                previous_bytes = layer_bytes.get(layer_id) or 0
                layer_bytes[layer_id] = previous_bytes + bytes_per_record * load_count

        unattributed_bytes = 0
        for group_id, group in self._unattributed_groups.items():
            load_count = counts.get(group_id, 0)
            unattributed_bytes += group.bytes_per_record * load_count
            for layer_id in group.layer_ids:
                if load_count:
                    # Move any known contribution from other groups to the total.
                    unattributed_bytes += layer_bytes.get(layer_id) or 0
                    layer_bytes[layer_id] = None
                else:
                    layer_bytes.setdefault(layer_id, 0)
        return layer_bytes, unattributed_bytes


@dataclass
class DurationStats:
    """Mergeable duration summary in milliseconds."""

    count: int = 0
    sum_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0

    def observe(self, value_ms: float) -> None:
        value_ms = float(value_ms)
        self.count += 1
        self.sum_ms += value_ms
        self.min_ms = min(self.min_ms, value_ms)
        self.max_ms = max(self.max_ms, value_ms)

    def aggregate(self, other: "DurationStats") -> None:
        if other.count == 0:
            return
        self.count += other.count
        self.sum_ms += other.sum_ms
        self.min_ms = min(self.min_ms, other.min_ms)
        self.max_ms = max(self.max_ms, other.max_ms)

    @property
    def avg_ms(self) -> float:
        return self.sum_ms / self.count if self.count else 0.0


@dataclass
class InferenceDurationMonitorWorkerMetadata(KVConnectorWorkerMetadata):
    """Per-forward timing data aggregated across one DP engine's workers."""

    duration_stats: dict[str, DurationStats] = field(default_factory=dict)
    worker_ranks: set[int] = field(default_factory=set)
    fake_hit: int = 0
    dp_rank: int = 0
    scheduler_iteration_id: int = -1
    forward_id: int = -1
    io_by_rank: dict[int, _ForwardIO] = field(default_factory=dict)

    def aggregate(self, other: Any) -> Any:
        assert isinstance(other, InferenceDurationMonitorWorkerMetadata)
        assert self.dp_rank == other.dp_rank
        assert self.scheduler_iteration_id == other.scheduler_iteration_id
        assert self.forward_id == other.forward_id
        for name, other_stats in other.duration_stats.items():
            self.duration_stats.setdefault(name, DurationStats()).aggregate(other_stats)
        self.worker_ranks.update(other.worker_ranks)
        self.io_by_rank.update(other.io_by_rank)
        self.fake_hit = other.fake_hit
        return self


class UCMInferenceDurationMonitorConnector(KVConnectorBase_V1, SupportsHMA):
    """Measure forward and per-layer block windows without performing KV I/O.

    Each per-layer window starts immediately before one attention invocation
    and ends immediately before the next layer's attention invocation. It thus
    approximates a complete transformer-block compute window.
    """

    supports_composite_kv_loads = True
    supports_composite_kv_saves = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "UCM inference duration monitoring does not support speculative "
                "decoding because its timing hooks do not isolate the target model "
                "forward. Disable speculative decoding before enabling the monitor."
            )
        if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
            raise ValueError(
                "UCM inference duration monitoring requires HBM prefix caching to "
                "be disabled so computed tokens represent simulated external KV "
                "hits only. Disable prefix caching before enabling the monitor."
            )
        if (
            getattr(vllm_config.kv_transfer_config, "kv_load_failure_policy", "fail")
            != "fail"
        ):
            raise ValueError(
                "Inference monitoring requires kv_load_failure_policy='fail'"
            )
        super().__init__(vllm_config, role, kv_cache_config)
        from .v2.engine_compat import num_attn_modules, resolve_layer_index

        self._resolve_layer_index = resolve_layer_index
        self._num_hidden_layers = (
            vllm_config.model_config.hf_text_config.num_hidden_layers
        )
        self._num_attn_modules = num_attn_modules(vllm_config.model_config.hf_config)
        self._device_type = vllm_config.device_config.device_type
        parallel_config = vllm_config.parallel_config
        # Non-MoE independent DP resets data_parallel_rank to 0 on every replica;
        # data_parallel_index preserves the global DP rank.
        dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_rank", 0)
        self._dp_rank = int(dp_rank)
        self._model_rank = int(getattr(parallel_config, "rank", 0))
        self._host = socket.gethostname()
        launch_config = Config(vllm_config.kv_transfer_config).get_config() or {}
        self._fake_hit_ratio = float(
            launch_config.get("inference_duration_monitor_fake_hit_ratio", 0.0)
        )
        if not 0 <= self._fake_hit_ratio <= 1:
            raise ValueError(
                "inference_duration_monitor_fake_hit_ratio must be in [0, 1]"
            )
        self._current_fake_hit: int = 0
        enable_io = launch_config.get("inference_duration_monitor_enable_io", False)
        self._match_estimator = (
            _KVLoadEstimator(launch_config, vllm_config, kv_cache_config, role)
            if enable_io or self._fake_hit_ratio > 0
            else None
        )
        self._load_estimator = self._match_estimator if enable_io else None
        # UCMConnector forwards the worker spec handshake only for PP.
        self._is_pp = (
            self._match_estimator is not None
            and self._match_estimator.context.parallel_topology.pp_size > 1
        )
        self._pending_loads_by_request: dict[str, int] = {}
        self._layer_load_bytes: dict[int, Optional[int]] = {}
        self._unattributed_bytes = 0
        self._scheduler_iteration_id: int = 0
        self._current_dp_rank: int = self._dp_rank
        self._current_scheduler_iteration_id: int = -1
        self._next_forward_id: int = 0
        self._current_forward_id: int = -1
        self._device: Optional[Device] = None
        self._collect_current_forward = False
        self._inference_start_time: Optional[float] = None
        self._inference_start_ts_ms: Optional[float] = None
        self._forward_start_event: Any = None
        self._active_attention_events: dict[str, Any] = {}
        self._timed_layer_ids: set[int] = set()
        self._pending_attention_events: list[tuple[str, Any]] = []
        self._duration_stats: dict[str, DurationStats] = {}
        self._pending_worker_metadata: Optional[
            InferenceDurationMonitorWorkerMetadata
        ] = None
        logger.info(
            "Init UCMInferenceDurationMonitorConnector (no KV I/O, "
            "fake_hit_ratio=%.2f).",
            self._fake_hit_ratio,
        )

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        del extra_config
        return True

    @classmethod
    def supports_lookahead_block_hashes(cls, kv_transfer_config):
        return True

    @property
    def requires_kv_delivery(self):
        return False

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._load_estimator is not None or self._is_pp:
            self._match_estimator.register_kv_caches(kv_caches)
        self._device = self._create_device()

    def _extract_layer_index(self, layer_name):
        estimator = self._match_estimator
        if (
            estimator is not None
            and layer_name in estimator.context.shared_kv_cache_layers
        ):
            return None
        try:
            return self._resolve_layer_index(
                layer_name,
                self._device_type,
                self._num_hidden_layers,
                self._num_attn_modules,
            )
        except (AssertionError, ValueError, IndexError):
            return None

    def get_block_size(self) -> int:
        if self._match_estimator is not None:
            return self._match_estimator.block_size
        return self._vllm_config.cache_config.block_size

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        if request.skip_reading_external_kv:
            return 0, False
        request_tokens = getattr(request, "num_tokens", None)
        if request_tokens is None:
            request_tokens = len(getattr(request, "all_token_ids", ()))
        total = max(int(request_tokens), 0)
        local_hit = max(int(num_computed_tokens), 0)
        fake_hit = min(int(total * self._fake_hit_ratio), max(total - local_hit, 0))
        if self._match_estimator is not None:
            fake_hit = self._match_estimator.match_tokens(total, fake_hit)
        if fake_hit <= 0:
            return 0, False
        return fake_hit, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if self._load_estimator is None:
            return
        req_id = request.request_id
        if num_external_tokens <= 0:
            self._pending_loads_by_request.pop(req_id, None)
            return
        self._pending_loads_by_request[req_id] = num_external_tokens

    def _take_load_counts(self, output: SchedulerOutput) -> Optional[dict[int, int]]:
        """Consume this step's allocations and count only requests sent to workers."""
        if self._load_estimator is None:
            return None
        counts: Counter[int] = Counter()
        # This monitor never requests async loading. An allocation belongs
        # only to this step, even if its request is preempted before dispatch.
        pending_loads = self._pending_loads_by_request
        self._pending_loads_by_request = {}
        for req_id, load in pending_loads.items():
            scheduled_tokens = output.num_scheduled_tokens.get(req_id, 0)
            if scheduled_tokens > 0 and req_id not in (output.preempted_req_ids or ()):
                counts.update(self._load_estimator.count_loads_by_group(load))
        return dict(counts)

    @staticmethod
    def _scheduled_request_ids(scheduler_output: SchedulerOutput) -> list[str]:
        request_ids = [
            request.req_id for request in scheduler_output.scheduled_new_reqs
        ]
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if isinstance(cached_reqs, list):
            request_ids.extend(request.req_id for request in cached_reqs)
        else:
            request_ids.extend(getattr(cached_reqs, "req_ids", ()))
        return request_ids

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        scheduler_iteration_id = self._scheduler_iteration_id
        self._scheduler_iteration_id += 1
        scheduled_request_ids = list(
            getattr(scheduler_output, "num_scheduled_tokens", {}).keys()
        )
        if not scheduled_request_ids:
            scheduled_request_ids = self._scheduled_request_ids(scheduler_output)
        new_requests = scheduler_output.scheduled_new_reqs
        new_request_num_computed_tokens = [
            max(
                int(
                    getattr(
                        request,
                        "num_computed_tokens",
                        0,
                    )
                ),
                0,
            )
            for request in new_requests
        ]
        new_reqs_with_computed_tokens = sum(
            num_computed_tokens > 0
            for num_computed_tokens in new_request_num_computed_tokens
        )
        total_num_computed_tokens = sum(new_request_num_computed_tokens)
        scheduled_tokens = sum(
            int(tokens)
            for tokens in getattr(scheduler_output, "num_scheduled_tokens", {}).values()
        )
        forward_id = -1
        if scheduled_tokens > 0:
            forward_id = self._next_forward_id
            self._next_forward_id += 1
        logger.info(
            "Inference duration scheduler stats: dp_rank=%d, "
            "scheduler_iteration_id=%d, forward_id=%d, rank=%d, "
            "scheduled_reqs=%d, new_reqs=%d, "
            "scheduled_tokens=%d",
            self._dp_rank,
            scheduler_iteration_id,
            forward_id,
            self._model_rank,
            len(scheduled_request_ids),
            len(new_requests),
            scheduled_tokens,
        )
        metadata = InferenceDurationMonitorMetadata(
            preempted_req_ids=scheduler_output.preempted_req_ids or set(),
            scheduled_reqs=len(scheduled_request_ids),
            new_reqs=len(new_requests),
            new_reqs_with_computed_tokens=new_reqs_with_computed_tokens,
            scheduled_tokens=scheduled_tokens,
            total_num_computed_tokens=total_num_computed_tokens,
            fake_hit=total_num_computed_tokens,
            load_counts=self._take_load_counts(scheduler_output),
            dp_rank=self._dp_rank,
            scheduler_iteration_id=scheduler_iteration_id,
            forward_id=forward_id,
        )

        # MRv2 otherwise defers start_load_kv until after model execution
        # on zero-hit and decode steps. Never clear another connector's flag.
        if metadata.should_collect_duration:
            scheduler_output.has_sync_kv_loads = True
        return metadata

    @staticmethod
    def _create_device() -> Device:
        device = create_device()
        if device is None:
            raise RuntimeError(
                "Unsupported device platform for inference duration monitoring."
            )
        return device

    def _get_device(self) -> Device:
        if self._device is None:
            self._device = self._create_device()
        return self._device

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        del forward_context, kwargs
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, InferenceDurationMonitorMetadata)
        self._collect_current_forward = metadata.should_collect_duration
        self._current_fake_hit = metadata.fake_hit
        self._current_dp_rank = metadata.dp_rank
        self._current_scheduler_iteration_id = metadata.scheduler_iteration_id
        self._current_forward_id = metadata.forward_id
        self._inference_start_time = None
        self._inference_start_ts_ms = None
        self._forward_start_event = None
        self._timed_layer_ids.clear()
        self._active_attention_events.clear()
        self._pending_attention_events.clear()
        self._duration_stats.clear()
        if not self._collect_current_forward:
            return
        if self._load_estimator is not None:
            self._layer_load_bytes, self._unattributed_bytes = (
                self._load_estimator.estimate_load_bytes(metadata.load_counts or {})
            )
        device = self._get_device()
        device.synchronize()
        self._inference_start_time = time.perf_counter()
        self._inference_start_ts_ms = time.time() * 1000.0
        if self._load_estimator is not None:
            try:
                self._forward_start_event = device.record_timing_event()
            except Exception as error:
                logger.warning("Failed to record forward start event: %s", error)
                self._forward_start_event = None

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._collect_current_forward:
            return
        try:
            if self._load_estimator is not None:
                # Indexer and attention may share a model layer. Preserve
                # entry order even for nested hooks or missing save callbacks.
                layer_id = self._extract_layer_index(layer_name)
                if layer_id is None or layer_id in self._timed_layer_ids:
                    return
                event = self._get_device().record_timing_event()
                self._pending_attention_events.append((layer_name, event))
                self._timed_layer_ids.add(layer_id)
                return
            self._active_attention_events[layer_name] = (
                self._get_device().record_timing_event()
            )
        except Exception as error:
            logger.warning(
                "Failed to record attention start event for %s: %s",
                layer_name,
                error,
            )

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        del kv_layer, attn_metadata, kwargs
        if not self._collect_current_forward or self._load_estimator is not None:
            return
        start_event = self._active_attention_events.pop(layer_name, None)
        if start_event is None:
            return
        self._pending_attention_events.append((layer_name, start_event))

    def _observe_duration(self, name: str, value_ms: float) -> None:
        self._duration_stats.setdefault(name, DurationStats()).observe(value_ms)

    def wait_for_save(self) -> None:
        if self._inference_start_time is None:
            self._collect_current_forward = False
            return
        device = self._get_device()

        block_end_event = None
        if self._pending_attention_events:
            try:
                block_end_event = device.record_timing_event()
            except Exception as error:
                logger.warning(
                    "Failed to record block end event: %s",
                    error,
                )

        device.synchronize()
        elapsed_ms = (time.perf_counter() - self._inference_start_time) * 1000
        forward_start_ts_ms = self._inference_start_ts_ms
        forward_end_ts_ms = (
            forward_start_ts_ms + elapsed_ms
            if forward_start_ts_ms is not None
            else None
        )
        forward_start_event = self._forward_start_event
        self._inference_start_time = None
        self._inference_start_ts_ms = None
        self._forward_start_event = None
        self._collect_current_forward = False
        self._observe_duration("forward", elapsed_ms)

        if not self._pending_attention_events:
            logger.warning_once(
                "Inference duration monitor observed no attention hooks. "
                "Per-layer block-window timing is unavailable when the active model "
                "execution path bypasses KV connector layer hooks."
            )

        events = self._pending_attention_events
        estimate_loads = self._load_estimator is not None
        layer_ms = {}
        layer_window_ts_ms: dict[int, tuple[float, float]] = {}
        num_events = len(events)
        for i in range(num_events):
            layer_name, start_event = events[i]
            layer_idx = self._extract_layer_index(layer_name)
            try:
                if i < num_events - 1:
                    next_name, next_start_event = events[i + 1]
                    # A missing hook would stretch the window across several layers.
                    if (
                        estimate_loads
                        and self._extract_layer_index(next_name) != layer_idx + 1
                    ):
                        continue
                    block_ms = device.elapsed_time_ms(start_event, next_start_event)
                elif block_end_event is not None:
                    if estimate_loads and layer_idx < max(
                        self._layer_load_bytes, default=-1
                    ):
                        continue
                    block_ms = device.elapsed_time_ms(start_event, block_end_event)
                else:
                    continue
            except Exception as error:
                logger.warning(
                    "Failed to read block duration for %s: %s",
                    layer_name,
                    error,
                )
                continue
            if estimate_loads:
                layer_ms[layer_idx] = float(block_ms)
                if forward_start_ts_ms is not None and forward_start_event is not None:
                    try:
                        offset_ms = float(
                            device.elapsed_time_ms(forward_start_event, start_event)
                        )
                        if not math.isfinite(offset_ms) or offset_ms < 0:
                            raise ValueError(f"invalid device offset {offset_ms} ms")
                        start_ts = forward_start_ts_ms + offset_ms
                        layer_window_ts_ms[layer_idx] = (
                            start_ts,
                            start_ts + float(block_ms),
                        )
                    except Exception as error:
                        # Device duration remains usable without a wall-clock offset.
                        logger.warning(
                            "Failed to read layer time offset for %s on rank %d: %s",
                            layer_name,
                            self._model_rank,
                            error,
                            extra={"ucm_rate_limit": True},
                        )
            scope_name = str(layer_idx) if layer_idx is not None else layer_name
            self._observe_duration(f"block_layer:{scope_name}", block_ms)

        self._active_attention_events.clear()
        self._pending_attention_events.clear()
        io_by_rank = {}
        if estimate_loads:
            io_by_rank[self._model_rank] = _ForwardIO(
                layer_bytes=self._layer_load_bytes,
                unattributed_bytes=self._unattributed_bytes,
                forward_ms=elapsed_ms,
                layer_ms=layer_ms,
                host=self._host,
                forward_start_ts_ms=forward_start_ts_ms,
                forward_end_ts_ms=forward_end_ts_ms,
                layer_window_ts_ms=layer_window_ts_ms,
            )
        self._pending_worker_metadata = InferenceDurationMonitorWorkerMetadata(
            duration_stats=self._duration_stats,
            worker_ranks={self._model_rank},
            io_by_rank=io_by_rank,
            fake_hit=self._current_fake_hit,
            dp_rank=self._current_dp_rank,
            scheduler_iteration_id=self._current_scheduler_iteration_id,
            forward_id=self._current_forward_id,
        )
        self._duration_stats = {}

    def build_connector_worker_meta(
        self,
    ) -> Optional[InferenceDurationMonitorWorkerMetadata]:
        metadata = self._pending_worker_metadata
        self._pending_worker_metadata = None
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        metadata = getattr(connector_output, "kv_connector_worker_meta", None)
        if not isinstance(metadata, InferenceDurationMonitorWorkerMetadata):
            return
        layer_totals = (
            defaultdict(_LayerLoadSummary) if len(metadata.io_by_rank) > 1 else None
        )
        node_samples: defaultdict[str, list[_ForwardIO]] = defaultdict(list)
        node_layer_totals: defaultdict[str, defaultdict[int, _LayerLoadSummary]] = (
            defaultdict(lambda: defaultdict(_LayerLoadSummary))
        )
        for rank, sample in sorted(metadata.io_by_rank.items()):
            host_totals = node_layer_totals[sample.host] if sample.host else None
            if sample.host:
                node_samples[sample.host].append(sample)
            self._log_load_estimates(metadata, rank, sample, layer_totals, host_totals)
        if layer_totals is not None:
            self._log_load_summary(
                metadata,
                metadata.io_by_rank.values(),
                layer_totals,
            )
        for host, samples in sorted(node_samples.items()):
            self._log_load_summary(
                metadata,
                samples,
                node_layer_totals[host],
                host=host,
            )
        for name in sorted(metadata.duration_stats):
            stats = metadata.duration_stats[name]
            if stats.count == 0:
                continue
            logger.info(
                "Inference duration aggregate: dp_rank=%d, "
                "scheduler_iteration_id=%d, forward_id=%d, workers=%d, "
                "scope=%s, fake_hit=%d, count=%d, avg_ms=%.3f, "
                "min_ms=%.3f, max_ms=%.3f",
                metadata.dp_rank,
                metadata.scheduler_iteration_id,
                metadata.forward_id,
                len(metadata.worker_ranks),
                name,
                metadata.fake_hit,
                stats.count,
                stats.avg_ms,
                stats.min_ms,
                stats.max_ms,
            )

    @staticmethod
    def _required_bandwidth(
        load_bytes: Optional[int],
        window_layer_id: Optional[int],
        window_ms: Optional[float],
    ) -> tuple[Optional[float], str]:
        """Keep decimal GB/s unrounded until all worker rates have been summed."""
        if load_bytes is None:
            return None, "unattributed_bytes"
        if not load_bytes:
            return 0.0, "no_load"
        if window_layer_id is None:
            return None, "no_prev_layer"
        if window_ms is None or not math.isfinite(window_ms) or window_ms <= 0:
            return None, "invalid_window"
        return load_bytes / (window_ms * 1_000_000), "ok"

    @staticmethod
    def _format_gbps(rate: Optional[float]) -> str:
        """Preserve the distinction between no load and an unknown bandwidth."""
        if rate is None:
            return "null"
        return f"{rate:.6f}" if rate else "0"

    @staticmethod
    def _format_ts_ms(ts_ms: Optional[float]) -> str:
        """Format a wall-clock epoch timestamp in milliseconds for offline alignment."""
        return f"{ts_ms:.3f}" if ts_ms is not None else "null"

    @staticmethod
    def _valid_window(start_ms: Optional[float], end_ms: Optional[float]) -> bool:
        """Require both endpoints before using a window for cross-rank alignment."""
        return (
            start_ms is not None
            and end_ms is not None
            and math.isfinite(start_ms)
            and math.isfinite(end_ms)
            and 0 <= start_ms < end_ms
        )

    @classmethod
    def _log_load_estimates(
        cls,
        metadata: InferenceDurationMonitorWorkerMetadata,
        rank: int,
        sample: _ForwardIO,
        layer_totals: Optional[defaultdict[int, _LayerLoadSummary]] = None,
        node_layer_totals: Optional[defaultdict[int, _LayerLoadSummary]] = None,
    ) -> None:
        """Log one worker and contribute its own timing windows to summaries."""
        context = (
            f"dp_rank={metadata.dp_rank}, rank={rank}, "
            f"scheduler_iteration_id={metadata.scheduler_iteration_id}, "
            f"forward_id={metadata.forward_id}, host={sample.host or 'null'}"
        )
        start_ms, end_ms = sample.forward_start_ts_ms, sample.forward_end_ts_ms
        if not cls._valid_window(start_ms, end_ms):
            start_ms = end_ms = None
        logger.info(
            "Inference IO forward: %s, forward_load_bytes=%d, "
            "forward_duration_ms=%.3f, unattributed_bytes=%d, "
            "start_ts_ms=%s, end_ts_ms=%s",
            context,
            sample.forward_load_bytes,
            sample.forward_ms,
            sample.unattributed_bytes,
            cls._format_ts_ms(start_ms),
            cls._format_ts_ms(end_ms),
        )
        missing_windows = []
        layer_ids = sample.layer_bytes.keys() | sample.layer_ms.keys()
        for layer_id in sorted(layer_ids):
            load_bytes = sample.layer_bytes.get(layer_id, 0)
            duration_ms = sample.layer_ms.get(layer_id)
            # Compare layer n's estimated load with layer n-1's compute window.
            window_layer_id = layer_id - 1 if layer_id - 1 in layer_ids else None
            window_ms = sample.layer_ms.get(layer_id - 1)
            window_ts = (
                sample.layer_window_ts_ms.get(window_layer_id)
                if window_layer_id is not None
                else None
            )
            if window_ts is not None and not cls._valid_window(*window_ts):
                window_ts = None
            bandwidth, reason = cls._required_bandwidth(
                load_bytes, window_layer_id, window_ms
            )
            if load_bytes and window_layer_id is not None and window_ts is None:
                missing_windows.append(layer_id)
            if layer_totals is not None:
                layer_totals[layer_id].add(load_bytes, bandwidth, window_ts)
            if node_layer_totals is not None:
                node_layer_totals[layer_id].add(load_bytes, bandwidth, window_ts)
            logger.info(
                "Inference IO layer: %s, load_layer_id=%d, layer_load_bytes=%s, "
                "layer_duration_ms=%s, window_layer_id=%s, window_ms=%s, "
                "required_GBps=%s, reason=%s, window_start_ts_ms=%s, "
                "window_end_ts_ms=%s",
                context,
                layer_id,
                load_bytes if load_bytes is not None else "null",
                f"{duration_ms:.6f}" if duration_ms is not None else "null",
                window_layer_id if window_layer_id is not None else "null",
                f"{window_ms:.6f}" if window_ms is not None else "null",
                cls._format_gbps(bandwidth),
                reason,
                cls._format_ts_ms(window_ts[0] if window_ts else None),
                cls._format_ts_ms(window_ts[1] if window_ts else None),
            )
        if missing_windows:
            logger.warning(
                "Missing or invalid window timestamps: %s, load_layer_ids=%s",
                context,
                missing_windows,
                extra={"ucm_rate_limit": True},
            )

    @classmethod
    def _log_load_summary(
        cls,
        metadata: InferenceDurationMonitorWorkerMetadata,
        samples: Iterable[_ForwardIO],
        layer_totals: dict[int, _LayerLoadSummary],
        *,
        host: Optional[str] = None,
    ) -> None:
        """Report simultaneous H2D demand for one DP instance or one host node."""
        sample_list = list(samples)
        if host is None:
            context = (
                f"dp_rank={metadata.dp_rank}, "
                f"scheduler_iteration_id={metadata.scheduler_iteration_id}, "
                f"forward_id={metadata.forward_id}"
            )
            logger.info(
                "Inference IO forward aggregate: %s, workers=%d, forward_load_bytes=%d, "
                "unattributed_bytes=%d",
                context,
                len(sample_list),
                sum(sample.forward_load_bytes for sample in sample_list),
                sum(sample.unattributed_bytes for sample in sample_list),
            )
            for layer_id, totals in sorted(layer_totals.items()):
                # A partial sum would understate the capacity needed by this layer.
                complete = totals.unavailable_workers == 0
                logger.info(
                    "Inference IO layer aggregate: %s, workers=%d, load_layer_id=%d, "
                    "total_load_bytes=%s, total_required_GBps=%s, max_required_GBps=%s, "
                    "unavailable_workers=%d",
                    context,
                    totals.workers,
                    layer_id,
                    (
                        totals.total_load_bytes
                        if totals.total_load_bytes is not None
                        else "null"
                    ),
                    cls._format_gbps(totals.total_gbps if complete else None),
                    cls._format_gbps(totals.max_gbps if complete else None),
                    totals.unavailable_workers,
                )
            return

        context = (
            f"dp_rank={metadata.dp_rank}, host={host}, "
            f"scheduler_iteration_id={metadata.scheduler_iteration_id}, "
            f"forward_id={metadata.forward_id}"
        )
        # Never combine a partial set of timestamps with the full node volume.
        windows = []
        for sample in sample_list:
            start_ms, end_ms = sample.forward_start_ts_ms, sample.forward_end_ts_ms
            if cls._valid_window(start_ms, end_ms):
                windows.append((start_ms, end_ms))
            elif sample.forward_load_bytes:
                windows.clear()
                logger.warning(
                    "Incomplete forward timestamps: %s",
                    context,
                    extra={"ucm_rate_limit": True},
                )
                break
        logger.info(
            "Inference IO forward node: %s, workers=%d, forward_load_bytes=%d, "
            "unattributed_bytes=%d, start_ts_ms=%s, end_ts_ms=%s",
            context,
            len(sample_list),
            sum(sample.forward_load_bytes for sample in sample_list),
            sum(sample.unattributed_bytes for sample in sample_list),
            cls._format_ts_ms(min((start for start, _ in windows), default=None)),
            cls._format_ts_ms(max((end for _, end in windows), default=None)),
        )
        for layer_id, totals in sorted(layer_totals.items()):
            # A partial sum would understate the capacity needed by this layer.
            complete = totals.unavailable_workers == 0
            logger.info(
                "Inference IO layer node: %s, workers=%d, load_layer_id=%d, "
                "total_load_bytes=%s, total_required_GBps=%s, max_required_GBps=%s, "
                "unavailable_workers=%d, missing_window_workers=%d, "
                "window_start_ts_ms=%s, window_end_ts_ms=%s",
                context,
                totals.workers,
                layer_id,
                (
                    totals.total_load_bytes
                    if totals.total_load_bytes is not None
                    else "null"
                ),
                cls._format_gbps(totals.total_gbps if complete else None),
                cls._format_gbps(totals.max_gbps if complete else None),
                totals.unavailable_workers,
                totals.missing_window_workers,
                cls._format_ts_ms(totals.window_start_ts_ms if complete else None),
                cls._format_ts_ms(totals.window_end_ts_ms if complete else None),
            )

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._load_estimator is not None:
            self._pending_loads_by_request.pop(request.request_id, None)
        return False, None

    def get_handshake_metadata(self):
        estimator = self._match_estimator
        if estimator is None or estimator.context.parallel_topology.pp_size == 1:
            return None
        rank = estimator.context.rank
        if rank.pcp_rank != 0:
            return None
        # V2 resolves the global chunk size only after PP layout exchange.
        from .v2.runtime import UCMStorageHandshake

        return UCMStorageHandshake(rank=rank, cache_block_size=0, spec=estimator.spec)

    def set_xfer_handshake_metadata(self, metadata):
        if self._match_estimator is None:
            return
        for worker in metadata.values():
            if worker.spec is not None:
                self._match_estimator.spec = worker.spec
                break

    def set_xfer_handshake_metadata_pp_aware(self, metadata):
        self.set_xfer_handshake_metadata(metadata)
