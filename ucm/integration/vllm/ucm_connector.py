# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import copy
import glob
import math
import os
import re
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np
import torch
from vllm.config import VllmConfig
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

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )
except ImportError:
    KVConnectorTransferResults = None

from vllm.distributed.parallel_state import get_pp_group, get_world_group
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

import ucm.integration.vllm.request_hasher as request_hasher_module
from ucm.integration.vllm.cache_config import (
    cache_dp_index,
    cache_rank_count,
    cache_stage_rank_count,
    configure_cache_capacity,
    configure_cache_numa,
)
from ucm.integration.vllm.device import (
    create_device,
    get_current_device_id,
    get_ucm_worker_torch_device,
)
from ucm.integration.vllm.failed_dump_keys import FailedDumpKeySet
from ucm.integration.vllm.kv_cache_metadata import export_kv_cache_metadata
from ucm.integration.vllm.metrics import (
    UCM_HAS_PROM_METRICS,
    UCMConnectorStats,
    UCMPromMetrics,
)
from ucm.integration.vllm.pd_compat import (
    resolve_pd_role,
    validate_pd_peer_topology,
)
from ucm.integration.vllm.rank_consistency import RankConsistencyManager
from ucm.integration.vllm.request_hasher import (
    RequestHasher,
    build_prompt_hash_transfer_params,
    resolve_peer_prompt_dump_blocks,
    restore_prompt_hashes_from_transfer_params,
)
from ucm.logger import init_logger
from ucm.metrics_config import (
    MULTIPROC_CONSUMER,
    VLLM_CONNECTOR_CONSUMER,
    consumer_enabled,
    dynamic_label_bases,
    get_vllm_connector_metric_definitions,
    load_launch_metrics_config,
    setup_ucm_metrics,
)
from ucm.metrics_dispatcher import get_metrics_dispatcher
from ucm.observability import PrometheusStatsLogger
from ucm.runtime_mode import (
    UCMRuntimeMode,
    mode_gauge_value,
    resolve_runtime_mode_setting,
)
from ucm.shared.metrics import ucmmetrics
from ucm.store.factory_v1 import UcmConnectorFactoryV1
from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1
from ucm.utils import Config

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

from ucm.sparse.state import has_ucm_sparse

logger = init_logger(__name__)


def _has_layer_component(layer_name: str, components: set[str]) -> bool:
    """Match complete path components, ignoring case and avoiding substrings."""
    return not components.isdisjoint(layer_name.lower().split("."))


def _apply_cuda_indexer_io_config(
    launch_config: dict, kv_cache_config, vllm_config=None
) -> None:
    """Resolve IO mode before connector selection and cache layout creation."""
    if not current_platform.is_cuda() or kv_cache_config is None:
        return
    stage_has_indexer = any(
        _has_layer_component(name, {"indexer", "index_cache"})
        for group in kv_cache_config.kv_cache_groups
        for name in (
            getattr(group, "layer_names", None)
            or getattr(group, "kv_cache_specs", None)
            or {}
        )
    )
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    fields = getattr(hf_config, "to_dict", None)
    model_has_indexer = callable(fields) and any(
        key.startswith(("index_", "indexer_")) or key == "sparse_attention_config"
        for key in fields()
    )
    if not (stage_has_indexer or model_has_indexer):
        return
    launch_config["use_layerwise"] = False
    logger.warning(
        "CUDA indexer KV cache requires whole-block loading; "
        "disabling use_layerwise."
    )


def _reject_unsupported_prefix_cache_config(
    vllm_config: "VllmConfig", kv_cache_config
) -> None:
    """Reject prefix caching disabled for mamba layouts on Ascend (#2103).

    UCM's hybrid linear-attention connectors need an aligned Mamba group,
    which vLLM only provides while prefix caching is on. Without it the
    combination is unsupported: the generic layerwise connector fails with a
    misleading layout error and use_layerwise: false leaves UCM idle.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if (
        getattr(current_platform, "device_type", None) != "npu"
        or cache_config is None
        or cache_config.enable_prefix_caching
        or kv_cache_config is None
        or not kv_cache_config.has_mamba_layers
    ):
        return
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or []
    model_name = ", ".join(str(name) for name in architectures) or (
        "Hybrid linear-attention models"
    )
    raise ValueError(
        f"UCM does not support {model_name} on Ascend with prefix caching "
        "disabled: remove --no-enable-prefix-caching (or pass "
        "--enable-prefix-caching) and restart."
    )


def _get_sparse_c8_flags(vllm_config: "VllmConfig") -> tuple[bool, bool]:
    """Resolve cache quantization independently of weight quantization.

    Newer Ascend engines derive C8 from the cache dtypes. Keep accepting the
    additional-config switches used by older engines as well.
    """
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    cache_config = getattr(vllm_config, "cache_config", None)
    attention_config = getattr(vllm_config, "attention_config", None)
    sfa_c8 = getattr(cache_config, "cache_dtype", None) in ("int8", "fp8") or bool(
        additional_config.get("enable_sparse_sfa_c8", False)
    )
    li_c8 = getattr(attention_config, "indexer_kv_dtype", None) in (
        "int8",
        "fp8",
    ) or bool(additional_config.get("enable_sparse_li_c8", False))
    return sfa_c8, li_c8


def build_kv_hash_meta(vllm_config: "VllmConfig", rank_id: int) -> str:
    """Build the KV namespace with DCP and layout compatibility isolation."""
    speculative_config = getattr(vllm_config, "speculative_config", None)
    spec_info = ""
    if speculative_config is not None:
        spec_method = getattr(speculative_config, "method", "") or ""
        spec_tokens = getattr(speculative_config, "num_speculative_tokens", 0)
        spec_info = f":{spec_method}:{spec_tokens}"
        draft_kv_dtype = getattr(speculative_config, "kv_cache_dtype", None)
        if draft_kv_dtype is not None:
            spec_info += f":draft_kv_dtype={draft_kv_dtype}"
    sparse_sfa_c8, sparse_li_c8 = _get_sparse_c8_flags(vllm_config)
    sparse_c8_info = f":sfa_c8={int(sparse_sfa_c8)}:li_c8={int(sparse_li_c8)}"
    cache_config = getattr(vllm_config, "cache_config", None)
    kv_dtype = getattr(cache_config, "cache_dtype", None)
    if kv_dtype in (None, "auto"):
        kv_dtype = vllm_config.model_config.dtype
    kv_dtype = str(kv_dtype).removeprefix("torch.")
    skip_layers = getattr(cache_config, "kv_cache_dtype_skip_layers", None)
    if skip_layers:
        kv_dtype += f":kv_cache_dtype_skip_layers={sorted(set(skip_layers))}"
    model_name = vllm_config.model_config.model.rstrip("/").split("/")[-1]
    is_mla = bool(getattr(vllm_config.model_config, "is_deepseek_mla", False))
    dcp_size = getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)
    dcp_info = f":dcp={dcp_size}"
    pcp_size = getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
    # MLA latent KV is replicated across TP and pure-PCP (DCP=1) ranks, so keep
    # those axes out of the MLA namespace for heterogeneous P/D cache sharing.
    if pcp_size > 1 and not (is_mla and dcp_size == 1):
        # Never reuse objects written with the old PCP*DCP ownership scheme.
        dcp_info += f":cp_v2:pcp={pcp_size}"
    if dcp_size > 1 or (pcp_size > 1 and not is_mla):
        interleave = getattr(
            vllm_config.parallel_config, "cp_kv_cache_interleave_size", 1
        )
        dcp_info += f":interleave={interleave}"
    if dcp_size > 1:
        dcp_info += ":logical_block_v1"
    tp_namespace = 1 if is_mla else vllm_config.parallel_config.tensor_parallel_size
    layout_info = f":layout={request_hasher_module._layout_source_digest()}"
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    extra_config = getattr(transfer_config, "kv_connector_extra_config", None) or {}
    use_layerwise = extra_config.get("use_layerwise", True)
    transfer_info = "" if use_layerwise else ":use_layerwise=0"
    return (
        f"{model_name}:"
        f"{tp_namespace}:"
        f"{vllm_config.model_config.dtype}:{rank_id}"
        f"{kv_dtype}{spec_info}{sparse_c8_info}{dcp_info}{layout_info}{transfer_info}"
    )


def _has_shared_indexer_layers(vllm_config: "VllmConfig") -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    configs = (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
        getattr(getattr(model_config, "hf_config", None), "text_config", None),
    )
    for config in configs:
        indexer_types = getattr(config, "indexer_types", None)
        if isinstance(indexer_types, (list, tuple)) and any(
            isinstance(indexer_type, str) and indexer_type.lower() == "shared"
            for indexer_type in indexer_types
        ):
            return True
    return False


def _is_minimax_m3(vllm_config: "VllmConfig") -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    configs = (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
        getattr(getattr(model_config, "hf_config", None), "text_config", None),
    )
    for config in configs:
        model_type = str(getattr(config, "model_type", "")).lower()
        if model_type.startswith("minimax_m3"):
            return True
    return False


def _short_list(values: list[int], limit: int = 12) -> list[int]:
    return values[:limit]


def _get_store_io_sizes(
    logical_shard_size: int,
    logical_block_size: int,
    alignment: int = 4096,
) -> tuple[int, int]:
    """Return aligned physical Store sizes."""
    if alignment <= 0:
        raise ValueError(f"Store I/O alignment must be positive, got {alignment}.")
    if logical_shard_size <= 0 or logical_block_size <= 0:
        raise ValueError(
            "Store shard_size and block_size must be positive, "
            f"got shard_size={logical_shard_size}, "
            f"block_size={logical_block_size}."
        )
    shard_count, remainder = divmod(logical_block_size, logical_shard_size)
    if remainder:
        raise ValueError(
            "Store block_size must be divisible by shard_size, "
            f"got shard_size={logical_shard_size}, "
            f"block_size={logical_block_size}."
        )

    physical_shard_size = (logical_shard_size + alignment - 1) // alignment * alignment
    return physical_shard_size, physical_shard_size * shard_count


def _get_store_gc_block_size(
    store_pipeline: str,
    tensor_size_list: list[int],
    store_shard_size: int,
    store_block_size: int,
) -> int:
    """Return the persisted file size used by scheduler-side Posix GC."""
    if store_pipeline != "YuanRong|Posix":
        return store_block_size
    shard_count, remainder = divmod(store_block_size, store_shard_size)
    if remainder:
        raise ValueError(
            "Store block_size must be divisible by shard_size, "
            f"got shard_size={store_shard_size}, block_size={store_block_size}."
        )
    object_size = sum(int(size) for size in tensor_size_list)
    if object_size <= 0:
        raise ValueError("tensor_size_list is required for YuanRong|Posix")
    return object_size * shard_count


_SHM_DIR = "/dev/shm"


def _iter_cached_reqs(
    scheduled_cached_reqs: Any,
    resumed_req_ids: set[str],
) -> Iterable[tuple[str, bool, Any, Optional[int]]]:
    """Normalize vLLM cached-request batches across list and CachedRequestData."""
    if isinstance(scheduled_cached_reqs, list):
        for request in scheduled_cached_reqs:
            yield (
                request.req_id,
                request.resumed_from_preemption,
                request.new_block_ids,
                getattr(request, "num_computed_tokens", None),
            )
        return
    req_ids = scheduled_cached_reqs.req_ids
    if not req_ids:
        return
    resume_flags = getattr(scheduled_cached_reqs, "resumed_from_preemption", None)
    resumed_set = getattr(scheduled_cached_reqs, "resumed_req_ids", None)
    has_any_resumed = bool(
        (resume_flags is not None and any(resume_flags))
        or resumed_set
        or resumed_req_ids
    )
    cached_computed_tokens = getattr(scheduled_cached_reqs, "num_computed_tokens", None)
    cached_new_blocks = scheduled_cached_reqs.new_block_ids
    for i, request_id in enumerate(req_ids):
        if has_any_resumed:
            if resume_flags is not None:
                resumed = resume_flags[i]
            elif resumed_set is not None:
                resumed = request_id in resumed_set
            else:
                resumed = request_id in resumed_req_ids
            if resumed_req_ids:
                resumed_req_ids.discard(request_id)
        else:
            resumed = False
        yield (
            request_id,
            resumed,
            cached_new_blocks[i],
            cached_computed_tokens[i] if cached_computed_tokens is not None else None,
        )


def _drop_null_vllm_blocks(
    ucm_block_ids: list[bytes],
    vllm_block_ids: list[int],
    context: str,
) -> tuple[list[bytes], list[int]]:
    if not ucm_block_ids or not vllm_block_ids:
        return ucm_block_ids, vllm_block_ids

    filtered_ucm_block_ids: list[bytes] = []
    filtered_vllm_block_ids: list[int] = []
    skipped = 0
    for ucm_block_id, vllm_block_id in zip(ucm_block_ids, vllm_block_ids):
        if vllm_block_id == 0:
            skipped += 1
            continue
        filtered_ucm_block_ids.append(ucm_block_id)
        filtered_vllm_block_ids.append(vllm_block_id)

    if skipped:
        logger.info(
            f"{context}: skipped {skipped} null vLLM block(s), "
            f"kept_vllm={_short_list(filtered_vllm_block_ids)}"
        )
    return filtered_ucm_block_ids, filtered_vllm_block_ids


def _record_counter(name: str, value: float = 1.0) -> None:
    ucmmetrics.update_stats({name: value})


def _noop_wait_for_layer_load(layer_name: str) -> None:
    return None


def _noop_save_kv_layer(
    layer_name: str,
    kv_layer: torch.Tensor,
    attn_metadata: "AttentionMetadata",
    **kwargs,
) -> None:
    return None


def _record_connector_interface_duration(func):
    metric_name = f"connector_{func.__name__}_duration_ms"

    @wraps(func)
    def wrapper(*args, **kwargs):
        if args and not getattr(args[0], "_metrics_enabled", True):
            return func(*args, **kwargs)
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            duration_ms = (time.perf_counter() - start) * 1e3
            ucmmetrics.update_stats({metric_name: duration_ms})

    return wrapper


def _use_ucm_connector_cpu_affinity() -> bool:
    return (
        os.getenv("VLLM_CPU_AFFINITY") == "1"
        and getattr(current_platform, "device_type", None) != "npu"
    )


def _worker_generate_unique_id(prefix: str = "ucm") -> str:
    """Worker-side: broadcast a uuid and write to a per-instance file.

    The file slot is keyed by parent pid under ``prefix`` so parallel
    connectors in one engine (KV and EC) never overwrite each other's id.
    """
    world_group = get_world_group()
    if world_group.rank_in_group == 0:
        now = time.time()
        for f in glob.glob(f"/dev/shm/{prefix}_uniqueid_*"):
            try:
                if now - os.path.getmtime(f) > 600:
                    os.remove(f)
            except OSError:
                pass
        local_uid = uuid.uuid4().hex
    else:
        local_uid = None
    uid = world_group.broadcast_object(local_uid, src=0)
    path = f"/dev/shm/{prefix}_uniqueid_{os.getppid()}"
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(uid)
    os.replace(tmp, path)
    return uid


def _scheduler_read_unique_id(prefix: str = "ucm") -> str:
    """Scheduler-side: read the uuid from the per-instance file."""
    for pid in (os.getpid(), os.getppid()):
        path = f"/dev/shm/{prefix}_uniqueid_{pid}"
        try:
            with open(path) as f:
                uid = f.read().strip()
            if uid:
                return uid
        except FileNotFoundError:
            continue
    raise RuntimeError(
        "scheduler-side UCM initialization failed: unique_id file not found"
    )


def _worker_publish_block_size(
    block_size: int,
    dp_rank: int,
    store_suffix: str = "",
) -> None:
    if dp_rank != 0 or get_world_group().rank_in_group != 0:
        return

    now = time.time()
    for stale in glob.glob(os.path.join(_SHM_DIR, "ucm_blocksize_*")):
        try:
            if now - os.path.getmtime(stale) > 600:
                os.remove(stale)
        except OSError:
            pass

    suffix_part = f"_{store_suffix}" if store_suffix else ""
    path = os.path.join(_SHM_DIR, f"ucm_blocksize_{os.getppid()}{suffix_part}")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(str(int(block_size)))
    os.replace(tmp, path)
    logger.info(
        f"Published store block_size {block_size} to {path} "
        f"(pid={os.getpid()}, ppid={os.getppid()})."
    )


def _finished_decode_offload_tokens(
    request: "Request",
    prompt_tokens: int,
    fallback_computed: int,
) -> int:
    """Return the highest token count whose KV slots are committed on finish.

    For a normal finish (EOS / max_tokens), the final sampled token never ran
    through a forward pass (and under spec decode its slot may hold a rejected
    draft's KV), so clamp to ``max(prompt_tokens, len(all_token_ids) - 1)``.
    """
    num_tokens = len(request.all_token_ids)
    raw_computed = getattr(request, "num_computed_tokens", None)
    if raw_computed is None:
        committed = fallback_computed
    else:
        placeholders = getattr(request, "num_output_placeholders", 0) or 0
        committed = max(0, raw_computed - placeholders)
    status = getattr(request, "status", None)
    aborted_status = getattr(RequestStatus, "FINISHED_ABORTED", None)
    is_aborted = (aborted_status is not None and status == aborted_status) or getattr(
        status, "name", None
    ) == "FINISHED_ABORTED"
    if is_aborted:
        return min(committed, num_tokens)
    return min(committed, max(prompt_tokens, num_tokens - 1))


def _scheduler_read_block_size(store_suffix: str = "") -> int | None:
    suffix_part = f"_{store_suffix}" if store_suffix else ""
    paths = [
        os.path.join(_SHM_DIR, f"ucm_blocksize_{pid}{suffix_part}")
        for pid in (os.getpid(), os.getppid())
    ]
    for path in paths:
        try:
            with open(path) as f:
                content = f.read().strip()
        except (FileNotFoundError, OSError):
            continue
        try:
            block_size = int(content)
        except ValueError:
            logger.warning(
                f"block_size file {path} holds a non-integer value {content!r}."
            )
            return None
        if block_size <= 0:
            logger.warning(
                f"block_size file {path} holds a non-positive value {block_size}."
            )
            return None
        logger.info(
            f"Read worker-published store block_size {block_size} from {path} "
            f"(pid={os.getpid()}, ppid={os.getppid()})."
        )
        return block_size
    logger.warning(f"block_size file not found (looked for {' and '.join(paths)}).")
    return None


@dataclass
class RequestMeta:
    ucm_block_ids: list[bytes] = field(default_factory=list)
    hbm_hit_block_num: int = 0
    # local_computed_block + external_computed_block
    total_hit_block_num: int = 0
    num_token_ids: int = 0
    vllm_block_ids: list[int] = field(default_factory=list)
    token_processed: int = 0
    # Decode offload only: the live request, to hash blocks filled by output tokens.
    request: Optional["Request"] = None
    # Decode offload only: the first block that has not been sent to dump yet.
    next_dump_block: int = 0


@dataclass
class RequestDispatchMeta:
    load_block_ids: tuple[
        list[bytes], list[int]
    ]  # [0] mean ucm_block_ids, [1] means vllm_block_ids
    dump_block_ids: tuple[list[bytes], list[int]]
    dump_block_start: int = field(default=0, kw_only=True)
    # Keep this keyword-only so adding the optional async flag does not change
    # positional constructor semantics for connector-specific subclasses.
    load_async: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class KVCacheTensorInfo:
    ptr: int
    bytes_per_block: int
    buffer_size: int
    block_stride: int
    physical_blocks: int


@dataclass(frozen=True)
class SharedIndexerLayerInfo:
    layer_id: int
    sfa_tensors: tuple[KVCacheTensorInfo, ...]
    indexer: Optional[KVCacheTensorInfo]
    scale: Optional[KVCacheTensorInfo]


@dataclass(frozen=True)
class KVCacheSegment:
    ptr: int
    copy_size: int
    block_stride: int
    buffer_size: int


class KVCacheLayout:
    def __init__(
        self,
        kvcaches,
        ucm_config: dict,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # Direct mode stores only real tensors in flat arrays. Generic
        # layerwise mode intentionally supports regular tensor matrices only;
        # model families with checkpoint-level shared indexers use the
        # dedicated SharedIndexerKVCacheLayout below.
        self.base_ptrs: np.ndarray
        self.buffer_sizes: np.ndarray
        self.tensor_size_lists: np.ndarray
        self.block_stride_lists: np.ndarray
        self.use_layerwise = ucm_config.get("use_layerwise", True)
        self.kv_cache_config = kv_cache_config
        self.vllm_config = vllm_config
        self.pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        self.num_hidden_layers = getattr(
            self.vllm_config.model_config.hf_text_config, "num_hidden_layers", 0
        )
        if self.pp_size > 1 and self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be > 0 when pp_size > 1")
        self.layer_name_to_id = {
            name: extract_layer_index(name) for name in kvcaches.keys()
        }
        self.first_layer_id = next(iter(self.layer_name_to_id.values()))
        self.num_blocks = self.kv_cache_config.num_blocks
        self._build_layout(kvcaches)

    def _tensor_infos(
        self,
        layer_name: str,
        kv_layer,
    ) -> tuple[KVCacheTensorInfo, ...]:
        """Describe tensor components in one vLLM KV-cache entry."""
        tensor_infos = []

        def handle_tensor(tensor: torch.Tensor) -> None:
            bytes_per_block = math.prod(int(dim) for dim in tensor.shape[1:]) * int(
                tensor.element_size()
            )
            # A page may use any dense inner dimension order (HND/NHD), but
            # copying one contiguous segment cannot represent holes inside it.
            packing = sorted(
                (int(tensor.stride(dim)), int(tensor.shape[dim]))
                for dim in range(1, tensor.dim())
                if int(tensor.shape[dim]) > 1
            )
            expected_stride = 1
            for stride, size in packing:
                if stride != expected_stride:
                    raise ValueError(
                        f"KV cache block is not a dense page: {layer_name}"
                    )
                expected_stride *= size
            block_stride = int(tensor.stride(0)) * int(tensor.element_size())
            if block_stride < bytes_per_block:
                raise ValueError(f"Overlapping KV cache blocks: {layer_name}")
            physical_blocks = int(tensor.shape[0])
            tensor_infos.append(
                KVCacheTensorInfo(
                    ptr=int(tensor[0].data_ptr()),
                    bytes_per_block=bytes_per_block,
                    # K/V views can interleave: the span includes the gaps,
                    # but must not extend beyond the final component's bytes.
                    buffer_size=(physical_blocks - 1) * block_stride + bytes_per_block,
                    block_stride=block_stride,
                    physical_blocks=physical_blocks,
                )
            )

        if isinstance(kv_layer, torch.Tensor):
            if kv_layer.dim() == 5 and kv_layer.shape[0] == 2:
                if kv_layer.shape[1] == 2 and kv_layer.shape[1] >= self.num_blocks:
                    logger.warning(
                        "Ambiguous KV cache layout with two leading dimensions "
                        "of size 2; treating it as K/V-first: layer=%s, "
                        "shape=%s, num_blocks=%s.",
                        layer_name,
                        tuple(kv_layer.shape),
                        self.num_blocks,
                    )
                # Legacy K/V-first layout: [2, physical_blocks, ...].
                handle_tensor(kv_layer[0])
                handle_tensor(kv_layer[1])
            else:
                # A block-first tensor stores one complete page per row.
                handle_tensor(kv_layer)
        elif isinstance(kv_layer, (tuple, list)):
            for tensor in kv_layer:
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        "KV cache component must be a tensor: "
                        f"layer={layer_name}, type={type(tensor)}."
                    )
                handle_tensor(tensor)
        else:
            raise TypeError(
                f"Unsupported KV cache type: layer={layer_name}, "
                f"type={type(kv_layer)}."
            )
        return tuple(tensor_infos)

    def _collect_tensor_rows(self, kvcaches):
        num_rows = len(set(self.layer_name_to_id.values()))
        tensor_rows = [[] for _ in range(num_rows)]
        row_layer_ids = [None for _ in range(num_rows)]

        for layer_name, kv_layer in kvcaches.items():
            local_layer_id = self.layer_name_to_id[layer_name] - self.first_layer_id
            row_layer_ids[local_layer_id] = self.layer_name_to_id[layer_name]
            tensor_rows[local_layer_id].extend(self._tensor_infos(layer_name, kv_layer))

        return tensor_rows, row_layer_ids

    @staticmethod
    def _unpack_tensor_rows(tensor_rows):
        ptr_rows = [[tensor.ptr for tensor in row] for row in tensor_rows]
        stride_rows = [
            [tensor.bytes_per_block for tensor in row] for row in tensor_rows
        ]
        buffer_size_rows = [
            [tensor.buffer_size for tensor in row] for row in tensor_rows
        ]
        return ptr_rows, stride_rows, buffer_size_rows

    def _dcp_replicated_scale(self, tensor: KVCacheTensorInfo) -> int:
        """Return how many physical rows one vllm block spans in this tensor.

        DCP-replicated caches (e.g., the SFA indexer) are allocated with
        num_blocks × dcp_size rows, so one logical vllm block spans
        dcp_size physical rows; both copy size and block stride must be
        scaled accordingly. DCP-sharded caches (MLA latent, one row per
        block per rank) and the dcp_size == 1 case scale by 1.
        """
        dcp_size = getattr(
            self.vllm_config.parallel_config,
            "decode_context_parallel_size",
            1,
        )
        if dcp_size <= 1 or tensor.bytes_per_block == 0:
            return 1
        if tensor.physical_blocks == self.num_blocks * dcp_size:
            if tensor.block_stride != tensor.bytes_per_block:
                raise ValueError(
                    "DCP-replicated KV rows must be contiguous to combine them "
                    "in one transfer segment"
                )
            return dcp_size
        return 1

    def _build_layout(self, kvcaches):
        tensor_rows, row_layer_ids = self._collect_tensor_rows(kvcaches)
        raw_ptr_rows, stride_rows, buffer_size_rows = self._unpack_tensor_rows(
            tensor_rows
        )

        if not self.use_layerwise:
            # A direct transfer copies one whole KV-cache block. Keep only real
            # tensors and flatten all layers into that block; padding would add
            # fake tensors to the store metadata and copy path.
            flat_tensors = [info for row in tensor_rows for info in row]
            self.base_ptrs = np.asarray(
                [info.ptr for info in flat_tensors], dtype=np.uint64
            )
            self.tensor_size_lists = np.asarray(
                [
                    info.bytes_per_block * self._dcp_replicated_scale(info)
                    for info in flat_tensors
                ],
                dtype=np.uint64,
            )
            self.buffer_sizes = np.asarray(
                [info.buffer_size for info in flat_tensors], dtype=np.uint64
            )
            self.block_stride_lists = np.asarray(
                [
                    info.block_stride * self._dcp_replicated_scale(info)
                    for info in flat_tensors
                ],
                dtype=np.uint64,
            )
            logger.info(
                f"base_ptrs: {self.base_ptrs.shape}, "
                f"tensor_size_lists: {self.tensor_size_lists.shape}"
            )
            return

        if not tensor_rows or not tensor_rows[0]:
            raise ValueError("KV cache layout must contain at least one tensor")

        expected_strides = stride_rows[0]
        incompatible_rows = {
            row_layer_ids[row_id]: row
            for row_id, row in enumerate(stride_rows)
            if row != expected_strides
        }
        if incompatible_rows:
            raise ValueError(
                "Invalid generic KV cache layout for `use_layerwise: true` in "
                "ucm_config.yaml: every layer must have the same tensor count "
                "and per-block tensor sizes. "
                f"expected={expected_strides} from layer {row_layer_ids[0]}, "
                f"incompatible_layers={incompatible_rows}. Models with "
                "checkpoint-level shared indexers require "
                "SharedIndexerKVCacheLayout; otherwise set `use_layerwise: false`."
            )

        # DCP-replicated tensors (e.g., the SFA indexer) span dcp_size rows
        # per vllm block: scale copy size and block stride so one block
        # stores all of them, mirroring the handling in
        # SharedIndexerKVCacheLayout._build_segment_rows.
        self.base_ptrs = np.asarray(raw_ptr_rows, dtype=np.uint64)
        self.tensor_size_lists = np.asarray(
            [
                [
                    stride * self._dcp_replicated_scale(tensor)
                    for stride, tensor in zip(stride_row, tensor_row)
                ]
                for stride_row, tensor_row in zip(stride_rows, tensor_rows)
            ],
            dtype=np.uint64,
        )
        self.buffer_sizes = np.asarray(buffer_size_rows, dtype=np.uint64)
        self.block_stride_lists = np.asarray(
            [
                [
                    tensor.block_stride * self._dcp_replicated_scale(tensor)
                    for tensor in row
                ]
                for row in tensor_rows
            ],
            dtype=np.uint64,
        )

        logger.info(
            f"base_ptrs: {self.base_ptrs.shape}, tensor_size_lists: {self.tensor_size_lists.shape}"
        )

    def extract_block_addrs(
        self, vllm_block_ids: List[int], layer_first: bool = False
    ) -> np.ndarray:
        vllm_block_ids_np = np.array(vllm_block_ids, np.uint64)
        if not self.use_layerwise:
            if layer_first:
                raise ValueError(
                    "layer_first=True requires a layerwise KV cache layout"
                )
            return (
                vllm_block_ids_np[:, None] * self.block_stride_lists[None, :]
                + self.base_ptrs[None, :]
            )

        if layer_first:
            # (n_layers, num_blocks, n_ptrs)
            return (
                self.block_stride_lists[:, None, :] * vllm_block_ids_np[None, :, None]
                + self.base_ptrs[:, None, :]
            )
        return (
            vllm_block_ids_np[:, None, None] * self.block_stride_lists[None, :, :]
            + self.base_ptrs[None, :, :]
        )  # (num_blocks, n_layers, n_ptrs)

    @property
    def tensor_size_list(self) -> list[int]:
        return (
            self.tensor_size_lists.reshape(-1).tolist()
            if not self.use_layerwise
            else self.tensor_size_lists[0].tolist()
        )

    @property
    def shard_size(self) -> int:
        return int(
            self.tensor_size_lists.sum()
            if not self.use_layerwise
            else self.tensor_size_lists[0].sum()
        )

    @property
    def block_size(self) -> int:
        # Registered tensors include only this worker's layers, including MTP.
        return int(self.tensor_size_lists.sum())


class SharedIndexerKVCacheLayout(KVCacheLayout):
    """Layerwise layout for checkpoint-level shared Indexer models.

    Missing semantic slots use ``base_ptr=0`` and ``block_stride=0``. This keeps
    their computed device address at nullptr for every block without adding
    mask behavior to the generic KV cache layout.
    """

    TENSOR_ROLE_PATTERNS = {
        "indexer": (
            re.compile(
                r"(?:^|\.)indexer(?:\.|$)",
                re.IGNORECASE,
            ),
        ),
    }
    DEFAULT_TENSOR_ROLE = "attention"

    @classmethod
    def supports(cls, vllm_config: "VllmConfig", ucm_config: dict) -> bool:
        device_type = getattr(current_platform, "device_type", None)
        return (
            bool(ucm_config.get("use_layerwise", True))
            and device_type in ("npu", "cuda")
            and _has_shared_indexer_layers(vllm_config)
        )

    @staticmethod
    def _ghost_segment(slot_size: int) -> KVCacheSegment:
        return KVCacheSegment(
            ptr=0,
            copy_size=int(slot_size),
            block_stride=0,
            buffer_size=0,
        )

    @staticmethod
    def _real_segment(
        ptr: int,
        copy_size: int,
        block_stride: int,
        buffer_size: int,
    ) -> KVCacheSegment:
        return KVCacheSegment(
            ptr=int(ptr),
            copy_size=int(copy_size),
            block_stride=int(block_stride),
            buffer_size=int(buffer_size),
        )

    @staticmethod
    def _whole_tensor_segment(tensor: KVCacheTensorInfo) -> KVCacheSegment:
        return KVCacheSegment(
            ptr=tensor.ptr,
            copy_size=tensor.bytes_per_block,
            block_stride=tensor.block_stride,
            buffer_size=tensor.buffer_size,
        )

    @staticmethod
    def _validate_uniform_sizes(
        values: list[int], description: str, row_layer_ids: list[int]
    ) -> int:
        unique_values = sorted(set(values))
        if len(unique_values) != 1:
            raise ValueError(
                f"Shared Indexer KV cache layout requires one {description}, "
                f"but got {unique_values}; layers={row_layer_ids}."
            )
        return unique_values[0]

    @staticmethod
    def _layer_type(layer: SharedIndexerLayerInfo) -> str:
        if layer.scale is not None:
            return "li_c8"
        if layer.indexer is not None:
            return "bf16"
        return "shared"

    @classmethod
    def _cache_role(cls, layer_name: str) -> str:
        """Classify an attention or Indexer cache independently of platform."""
        path_components = [
            component for component in layer_name.lower().split(".") if component
        ]
        for index, component in enumerate(path_components[:-1]):
            if component == "layers" and path_components[index + 1].isdigit():
                path_components = path_components[index + 2 :]
                break
        semantic_name = ".".join(path_components)
        for role, patterns in cls.TENSOR_ROLE_PATTERNS.items():
            if any(pattern.search(semantic_name) for pattern in patterns):
                return role
        return cls.DEFAULT_TENSOR_ROLE

    def _collect_role_tensors(self, kvcaches, tensor_infos):
        """Group cache entries by layer and semantic role."""
        layer_tensors: dict[int, dict[str, Optional[tuple[KVCacheTensorInfo, ...]]]] = (
            {}
        )
        for layer_name, kv_layer in kvcaches.items():
            layer_id = self.layer_name_to_id[layer_name]
            layer = layer_tensors.setdefault(
                layer_id, {"attention": None, "indexer": None}
            )
            slot = self._cache_role(layer_name)
            if layer[slot] is not None:
                raise ValueError(
                    f"Duplicate Shared Indexer {slot} cache for "
                    f"layer {layer_id}: {layer_name}."
                )
            layer[slot] = tensor_infos(layer_name, kv_layer)
        return layer_tensors

    def _build_segment_rows(
        self,
        layers: list[SharedIndexerLayerInfo],
        layout_mode: str,
        *,
        indexer_size: int = 0,
        index_chunk_size: int = 0,
        scale_size: int = 0,
    ) -> list[list[KVCacheSegment]]:
        """Build fixed-width rows shared by CUDA and Ascend layouts."""
        # Ascend SFA allocates the indexer/scale caches DCP-replicated with
        # num_blocks × dcp_size rows, so each logical vllm_block_id spans
        # dcp_size physical rows: copy_size and block_stride must be scaled
        # so one vllm_block stores all dcp_size rows (the full 512-token
        # indexer) in a single file. CUDA (vllm) instead shards the indexer
        # cache like the MLA cache (num_blocks rows, one per block), which
        # must NOT be scaled. Detect replication from the tensor shape so
        # both platforms share this builder, mirroring
        # KVCacheLayout._dcp_replicated_scale.
        dcp_size = getattr(
            self.vllm_config.parallel_config,
            "decode_context_parallel_size",
            1,
        )
        indexer_replicated = dcp_size > 1 and any(
            layer.indexer is not None
            and self._dcp_replicated_scale(layer.indexer) == dcp_size
            for layer in layers
        )
        segment_rows = []
        for layer in layers:
            segments = [
                self._whole_tensor_segment(tensor) for tensor in layer.sfa_tensors
            ]

            if layout_mode == "bf16":
                if layer.indexer is not None:
                    seg = self._whole_tensor_segment(layer.indexer)
                    if indexer_replicated:
                        seg = KVCacheSegment(
                            ptr=seg.ptr,
                            copy_size=seg.copy_size * dcp_size,
                            block_stride=seg.block_stride * dcp_size,
                            buffer_size=seg.buffer_size,
                        )
                    segments.append(seg)
                else:
                    ghost = self._ghost_segment(indexer_size)
                    if indexer_replicated:
                        ghost = KVCacheSegment(
                            ptr=0,
                            copy_size=ghost.copy_size * dcp_size,
                            block_stride=0,
                            buffer_size=0,
                        )
                    segments.append(ghost)
            elif layout_mode == "li_c8":
                if layer.scale is not None:
                    idx_seg = self._whole_tensor_segment(layer.indexer)
                    scale_seg = self._whole_tensor_segment(layer.scale)
                    if indexer_replicated:
                        idx_seg = KVCacheSegment(
                            ptr=idx_seg.ptr,
                            copy_size=idx_seg.copy_size * dcp_size,
                            block_stride=idx_seg.block_stride * dcp_size,
                            buffer_size=idx_seg.buffer_size,
                        )
                        scale_seg = KVCacheSegment(
                            ptr=scale_seg.ptr,
                            copy_size=scale_seg.copy_size * dcp_size,
                            block_stride=scale_seg.block_stride * dcp_size,
                            buffer_size=scale_seg.buffer_size,
                        )
                    segments.extend(
                        [
                            idx_seg,
                            scale_seg,
                        ]
                    )
                else:
                    g1 = self._ghost_segment(index_chunk_size)
                    g2 = self._ghost_segment(scale_size)
                    if indexer_replicated:
                        g1 = KVCacheSegment(
                            ptr=0,
                            copy_size=g1.copy_size * dcp_size,
                            block_stride=0,
                            buffer_size=0,
                        )
                        g2 = KVCacheSegment(
                            ptr=0,
                            copy_size=g2.copy_size * dcp_size,
                            block_stride=0,
                            buffer_size=0,
                        )
                    segments.extend([g1, g2])
            elif layout_mode == "mixed" and layer.scale is not None:
                idx_stride = layer.indexer.bytes_per_block
                idx_copy = index_chunk_size
                if indexer_replicated:
                    idx_stride *= dcp_size
                    idx_copy *= dcp_size
                scale_seg = self._whole_tensor_segment(layer.scale)
                if indexer_replicated:
                    scale_seg = KVCacheSegment(
                        ptr=scale_seg.ptr,
                        copy_size=scale_seg.copy_size * dcp_size,
                        block_stride=scale_seg.block_stride * dcp_size,
                        buffer_size=scale_seg.buffer_size,
                    )
                ghost = self._ghost_segment(index_chunk_size)
                if indexer_replicated:
                    ghost = KVCacheSegment(
                        ptr=0,
                        copy_size=ghost.copy_size * dcp_size,
                        block_stride=0,
                        buffer_size=0,
                    )
                segments.extend(
                    [
                        self._real_segment(
                            ptr=layer.indexer.ptr,
                            copy_size=idx_copy,
                            block_stride=idx_stride,
                            buffer_size=layer.indexer.buffer_size,
                        ),
                        ghost,
                        scale_seg,
                    ]
                )
            elif layout_mode == "mixed" and layer.indexer is not None:
                if layer.indexer.bytes_per_block != 2 * index_chunk_size:
                    raise ValueError(
                        "Cannot split BF16 Indexer tensor into two C8-sized "
                        f"segments: bf16_size={layer.indexer.bytes_per_block}, "
                        f"c8_size={index_chunk_size}."
                    )
                idx_stride = layer.indexer.bytes_per_block
                idx_copy = index_chunk_size
                if indexer_replicated:
                    idx_stride *= dcp_size
                    idx_copy *= dcp_size
                ghost = self._ghost_segment(scale_size)
                if indexer_replicated:
                    ghost = KVCacheSegment(
                        ptr=0,
                        copy_size=ghost.copy_size * dcp_size,
                        block_stride=0,
                        buffer_size=0,
                    )
                segments.extend(
                    [
                        self._real_segment(
                            ptr=layer.indexer.ptr,
                            copy_size=idx_copy,
                            block_stride=idx_stride,
                            buffer_size=layer.indexer.buffer_size,
                        ),
                        self._real_segment(
                            ptr=layer.indexer.ptr + idx_copy,
                            copy_size=idx_copy,
                            block_stride=idx_stride,
                            buffer_size=0,
                        ),
                        ghost,
                    ]
                )
            elif layout_mode == "mixed":
                g1 = self._ghost_segment(index_chunk_size)
                g2 = self._ghost_segment(index_chunk_size)
                g3 = self._ghost_segment(scale_size)
                if indexer_replicated:
                    g1 = KVCacheSegment(
                        ptr=0,
                        copy_size=g1.copy_size * dcp_size,
                        block_stride=0,
                        buffer_size=0,
                    )
                    g2 = KVCacheSegment(
                        ptr=0,
                        copy_size=g2.copy_size * dcp_size,
                        block_stride=0,
                        buffer_size=0,
                    )
                    g3 = KVCacheSegment(
                        ptr=0,
                        copy_size=g3.copy_size * dcp_size,
                        block_stride=0,
                        buffer_size=0,
                    )
                segments.extend([g1, g2, g3])
            else:
                raise ValueError(
                    f"Unsupported Shared Indexer layout mode: {layout_mode}."
                )
            segment_rows.append(segments)
        return segment_rows

    def _set_segment_rows(self, segment_rows: list[list[KVCacheSegment]]) -> None:
        """Materialize segment metadata in the arrays consumed by the Store."""
        self.base_ptrs = np.asarray(
            [[segment.ptr for segment in row] for row in segment_rows],
            dtype=np.uint64,
        )
        self.tensor_size_lists = np.asarray(
            [[segment.copy_size for segment in row] for row in segment_rows],
            dtype=np.uint64,
        )
        self.block_stride_lists = np.asarray(
            [[segment.block_stride for segment in row] for row in segment_rows],
            dtype=np.uint64,
        )
        self.buffer_sizes = np.asarray(
            [[segment.buffer_size for segment in row] for row in segment_rows],
            dtype=np.uint64,
        )

    def _build_layout(self, kvcaches):
        """Dispatch platform-specific collection into the shared row builder."""
        if not self.use_layerwise:
            super()._build_layout(kvcaches)
            return

        if getattr(current_platform, "device_type", None) == "cuda":
            self._build_cuda_layout(kvcaches)
        else:
            self._build_ascend_layout(kvcaches)

    def _build_cuda_layout(self, kvcaches) -> None:
        """Build CUDA rows as fixed ``[Attention, Indexer]`` shards.

        Layers without an independent Indexer keep the same copy schema by
        receiving a metadata-only ghost segment in the Indexer slot.
        """
        layer_tensors = self._collect_role_tensors(kvcaches, self._tensor_infos)

        row_layer_ids = sorted(layer_tensors)
        self.first_layer_id = row_layer_ids[0]

        layers = []
        for layer_id in row_layer_ids:
            attention = layer_tensors[layer_id]["attention"]
            if attention is None:
                raise ValueError(
                    "CUDA Shared Indexer KV cache layer has no Attention "
                    f"tensor: layer={layer_id}."
                )
            indexer_tensors = layer_tensors[layer_id]["indexer"]
            if indexer_tensors is not None and len(indexer_tensors) != 1:
                raise ValueError(
                    "CUDA Shared Indexer layer must have one Indexer tensor: "
                    f"layer={layer_id}, count={len(indexer_tensors)}."
                )
            layers.append(
                SharedIndexerLayerInfo(
                    layer_id=layer_id,
                    sfa_tensors=attention,
                    indexer=indexer_tensors[0] if indexer_tensors else None,
                    scale=None,
                )
            )

        attention_sizes = [tensor.bytes_per_block for tensor in layers[0].sfa_tensors]
        incompatible_attention_layers = {}
        for layer in layers[1:]:
            current_attention_sizes = [
                tensor.bytes_per_block for tensor in layer.sfa_tensors
            ]
            if current_attention_sizes != attention_sizes:
                incompatible_attention_layers[layer.layer_id] = current_attention_sizes
        if incompatible_attention_layers:
            raise ValueError(
                "CUDA Shared Indexer layers must have the same Attention slot "
                "count and per-block sizes: "
                f"expected={attention_sizes} from layer {layers[0].layer_id}, "
                f"incompatible_layers={incompatible_attention_layers}."
            )

        indexer_layers = [layer for layer in layers if layer.indexer is not None]
        if not indexer_layers:
            raise ValueError(
                "CUDA Shared Indexer KV cache layout did not find any "
                "independent Indexer layer."
            )
        indexer_size = self._validate_uniform_sizes(
            [layer.indexer.bytes_per_block for layer in indexer_layers],
            "CUDA Indexer block size",
            [layer.layer_id for layer in indexer_layers],
        )

        segment_rows = self._build_segment_rows(
            layers, layout_mode="bf16", indexer_size=indexer_size
        )
        self._set_segment_rows(segment_rows)
        logger.info(
            "CUDA Shared Indexer layerwise KV cache layout: "
            f"slot_sizes={attention_sizes + [indexer_size]}, "
            f"layer_types={[self._layer_type(layer) for layer in layers]}"
        )

    def _build_ascend_layout(self, kvcaches) -> None:
        """Build Ascend SFA C8/BF16/mixed layerwise layout by cache role.

        vLLM-Ascend used to append an optional Indexer cache after the MLA
        cache in one tuple. Newer versions register it under an independent
        ``*.indexer.*`` cache entry. Grouping only by numeric layer id makes
        the latter dependent on dictionary insertion order, so classify the
        entries before assembling the fixed UCM slot order.
        """

        sfa_c8, li_c8 = _get_sparse_c8_flags(self.vllm_config)
        base_tensor_count = 1 if sfa_c8 else 2
        max_extra_count = 2 if li_c8 else 1

        layer_tensors = self._collect_role_tensors(kvcaches, self._tensor_infos)

        if not layer_tensors:
            raise ValueError("KV cache layout must contain at least one tensor")

        row_layer_ids = sorted(layer_tensors)
        self.first_layer_id = row_layer_ids[0]
        layers = []
        for layer_id in row_layer_ids:
            attention = layer_tensors[layer_id]["attention"]
            if attention is None or len(attention) < base_tensor_count:
                count = 0 if attention is None else len(attention)
                raise ValueError(
                    "Ascend Shared Indexer layer has insufficient SFA base "
                    f"tensors: layer={layer_id}, expected={base_tensor_count}, "
                    f"actual={count}."
                )

            # Legacy versions keep Indexer/scale after the base SFA tensors in
            # the attention tuple. Newer versions expose them in an independent
            # Indexer entry. Seeing both would be ambiguous and must not result
            # in a silent duplicate store segment.
            legacy_extras = attention[base_tensor_count:]
            separate_indexer = layer_tensors[layer_id]["indexer"]
            if legacy_extras and separate_indexer is not None:
                raise ValueError(
                    "Ascend Shared Indexer layer exposes both legacy and "
                    f"separate Indexer caches: layer={layer_id}."
                )
            extras = separate_indexer if separate_indexer is not None else legacy_extras
            if len(extras) > max_extra_count:
                raise ValueError(
                    "Unsupported Ascend Shared Indexer cache components: "
                    f"layer={layer_id}, count={len(extras)}."
                )
            layers.append(
                SharedIndexerLayerInfo(
                    layer_id=layer_id,
                    sfa_tensors=tuple(attention[:base_tensor_count]),
                    indexer=extras[0] if extras else None,
                    scale=extras[1] if len(extras) == 2 else None,
                )
            )

        base_sizes = [tensor.bytes_per_block for tensor in layers[0].sfa_tensors]
        for layer in layers:
            current_sizes = [tensor.bytes_per_block for tensor in layer.sfa_tensors]
            if current_sizes != base_sizes:
                raise ValueError(
                    "Shared Indexer layers must have identical SFA base tensors: "
                    f"expected={base_sizes}, layer={layer.layer_id}, "
                    f"actual={current_sizes}."
                )

        c8_layers = [layer for layer in layers if layer.scale is not None]
        bf16_layers = [
            layer
            for layer in layers
            if layer.indexer is not None and layer.scale is None
        ]

        if c8_layers and bf16_layers:
            layout_mode = "mixed"
        elif c8_layers:
            layout_mode = "li_c8"
        elif bf16_layers:
            layout_mode = "bf16"
        else:
            raise ValueError(
                "Shared Indexer KV cache layout did not find any full " "Indexer layer."
            )

        indexer_size = 0
        index_chunk_size = 0
        scale_size = 0
        if c8_layers:
            index_chunk_size = self._validate_uniform_sizes(
                [layer.indexer.bytes_per_block for layer in c8_layers],
                "C8 Indexer block size",
                row_layer_ids,
            )
            scale_size = self._validate_uniform_sizes(
                [layer.scale.bytes_per_block for layer in c8_layers],
                "LI C8 scale block size",
                row_layer_ids,
            )
        if layout_mode == "mixed":
            slot_sizes = base_sizes + [
                index_chunk_size,
                index_chunk_size,
                scale_size,
            ]
        elif layout_mode == "li_c8":
            slot_sizes = base_sizes + [index_chunk_size, scale_size]
        else:
            indexer_size = self._validate_uniform_sizes(
                [layer.indexer.bytes_per_block for layer in bf16_layers],
                "BF16 Indexer block size",
                row_layer_ids,
            )
            slot_sizes = base_sizes + [indexer_size]

        segment_rows = self._build_segment_rows(
            layers,
            layout_mode,
            indexer_size=indexer_size,
            index_chunk_size=index_chunk_size,
            scale_size=scale_size,
        )
        self._set_segment_rows(segment_rows)

        logger.info(
            "Shared Indexer layerwise KV cache layout: "
            f"sfa_c8={sfa_c8}, li_c8={li_c8}, "
            f"layout_mode={layout_mode}, "
            f"slot_sizes={slot_sizes}, "
            f"layer_types={[self._layer_type(layer) for layer in layers]}"
        )


class MiniMaxM3KVCacheLayout(KVCacheLayout):
    """Describe the MiniMax M3 KV cache exposed to UCM.

    MiniMax M3 has two independently allocated cache roles per transformer
    layer. Every layer has an Attention cache, while only sparse-attention
    layers have an Indexer cache. In the released M3 configuration, layers
    0-2 are dense and layers 3-59 are sparse; in MiniMax-M3.1-Flash all 60 layers are
    sparse, so no ghost Indexer slots appear. vLLM passes both roles through
    the connector's ``kvcaches`` mapping as separate entries. The
    ``index_cache`` path component is the stable discriminator between them.

    The Attention entry differs by backend and vLLM generation:

    * CUDA v0.24 uses one block-first 5D tensor with logical shape
      ``[num_blocks, 2, ...]``. K and V are adjacent inside each block, so the
      complete page is one UCM segment rather than two independent segments.
    * Newer CUDA vLLM packs K and V into the final content dimension and
      exposes one block-first 4D tensor. HND and NHD may have different inner
      strides, but both still expose one contiguous page per block.
    * vLLM-Ascend hands the connector ``(K, V)`` as two block-first 4D
      tensors, so UCM must describe two segments for every Attention page.

    The Indexer entry is a block-first 3D tensor (M3) or 4D tensor with a
    per-rank index-head axis (MiniMax-M3.1-Flash). CUDA exposes the tensor
    directly; vLLM-Ascend wraps it in a singleton tuple. The Indexer remains a
    separate UCM segment because it has its own allocation and block stride.

    Layerwise UCM operations require a rectangular ``[layer, slot]`` metadata
    matrix. Dense layers have no physical Indexer allocation, so their Indexer
    slot is represented by a ghost segment: a null pointer and zero stride,
    but the same logical copy size as a real sparse-layer Indexer. Direct mode
    flattens only real segments and therefore drops those ghost entries.

    Pages are dense internally, but their physical stride can exceed their
    copy length, for example when Ascend interleaves Dense Attention K/V
    pages or exposes a padded draft KV view.
    """

    @classmethod
    def supports(cls, vllm_config: "VllmConfig") -> bool:
        return getattr(current_platform, "device_type", None) in (
            "cuda",
            "npu",
        ) and _is_minimax_m3(vllm_config)

    @staticmethod
    def _is_indexer(layer_name: str) -> bool:
        # Match a complete path component instead of a substring so an unrelated
        # module whose name merely contains "index_cache" cannot be misclassified.
        return _has_layer_component(layer_name, {"index_cache"})

    def _segment(self, layer_name: str, tensor: torch.Tensor) -> KVCacheSegment:
        # All supported M3 tensors are block-first. Dimension zero is therefore
        # both the number of physically allocated pages and the dimension UCM
        # advances when selecting page i.
        num_blocks = int(tensor.shape[0])
        if num_blocks < self.num_blocks:
            raise ValueError(
                "MiniMax M3 KV cache has fewer physical blocks than configured: "
                f"layer={layer_name}, minimum={self.num_blocks}, "
                f"actual={num_blocks}, shape={tuple(tensor.shape)}."
            )
        element_size = int(tensor.element_size())
        # The logical page contains every element below dimension zero. Inner
        # HND/NHD order does not change this product, so no backend-specific
        # shape decoding is needed to obtain the bytes UCM should copy.
        copy_size = math.prod(int(value) for value in tensor.shape[1:]) * element_size
        block_stride = int(tensor.stride(0)) * element_size
        inner_dims = sorted(
            (int(tensor.stride(dim)), int(size))
            for dim, size in enumerate(tensor.shape[1:], start=1)
            if size > 1
        )
        packed_stride = 1
        for stride, size in inner_dims:
            if stride != packed_stride:
                raise ValueError(f"MiniMax M3 KV page is not dense: {layer_name}.")
            packed_stride *= size
        if copy_size <= 0 or block_stride < copy_size:
            raise ValueError(f"MiniMax M3 KV block stride is invalid: {layer_name}.")
        # Use the physical block count here rather than kv_cache_config.num_blocks.
        # vLLM may expose an allocation with spare pages; UCM must keep the whole
        # addressable span valid even if the current cache configuration uses less.
        return KVCacheSegment(
            ptr=int(tensor.data_ptr()),
            copy_size=copy_size,
            block_stride=block_stride,
            buffer_size=(num_blocks - 1) * block_stride + copy_size,
        )

    @staticmethod
    def _require_tensor(layer_name: str, value) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                "Unsupported MiniMax M3 KV cache value: "
                f"layer={layer_name}, type={type(value)}."
            )
        return value

    def _attention_segments(self, layer_name: str, value) -> tuple[KVCacheSegment, ...]:
        device_type = getattr(current_platform, "device_type", None)
        if device_type == "cuda":
            # CUDA owns one allocation per layer in both supported generations.
            # Do not split the legacy [N, 2, ...] tensor into K and V: axis 1 is
            # inside each page, and splitting would produce the wrong block stride.
            tensor = self._require_tensor(layer_name, value)
            if tensor.dim() == 5 and int(tensor.shape[1]) != 2:
                raise ValueError(
                    "MiniMax M3 CUDA 5D KV cache must use [num_blocks, 2, ...]: "
                    f"layer={layer_name}, shape={tuple(tensor.shape)}."
                )
            if tensor.dim() not in (4, 5):
                raise ValueError(
                    "MiniMax M3 CUDA KV cache must be a block-first 4D or 5D "
                    f"tensor: layer={layer_name}, shape={tuple(tensor.shape)}."
                )
            return (self._segment(layer_name, tensor),)

        # Ascend's model runner splits its internal K/V storage before invoking
        # the connector. Consequently the connector contract here is exactly a
        # two-tensor tuple, with one independently addressable UCM segment each.
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError(
                "MiniMax M3 Ascend KV cache must contain separate K and V tensors: "
                f"layer={layer_name}, type={type(value)}."
            )
        segments = []
        for tensor in value:
            tensor = self._require_tensor(layer_name, tensor)
            if tensor.dim() != 4:
                raise ValueError(
                    "MiniMax M3 Ascend K and V caches must be 4D: "
                    f"layer={layer_name}, shape={tuple(tensor.shape)}."
                )
            segments.append(self._segment(layer_name, tensor))
        return tuple(segments)

    def _indexer_segment(self, layer_name: str, value) -> KVCacheSegment:
        if getattr(current_platform, "device_type", None) == "npu":
            # vLLM-Ascend keeps the general multi-tensor cache-entry interface
            # even though an M3 Indexer entry contains exactly one tensor.
            if not isinstance(value, tuple) or len(value) != 1:
                raise ValueError(
                    "MiniMax M3 Ascend Indexer cache must contain one tensor: "
                    f"layer={layer_name}, type={type(value)}."
                )
            value = value[0]
        tensor = self._require_tensor(layer_name, value)
        if tensor.dim() not in (3, 4):
            raise ValueError(
                "MiniMax M3 Indexer cache must be a block-first 3D or 4D tensor: "
                f"layer={layer_name}, shape={tuple(tensor.shape)}."
            )
        return self._segment(layer_name, tensor)

    def _collect_layers(self, kvcaches):
        # Attention and Indexer arrive as separate mapping entries but share the
        # same transformer layer id. Group them before building the rectangular
        # layerwise matrix so dictionary iteration order is irrelevant.
        layers: dict[int, dict[str, Optional[tuple[KVCacheSegment, ...]]]] = {}
        for layer_name, value in kvcaches.items():
            layer_id = self.layer_name_to_id[layer_name]
            role = "indexer" if self._is_indexer(layer_name) else "attention"
            layer = layers.setdefault(layer_id, {"attention": None, "indexer": None})
            if layer[role] is not None:
                raise ValueError(
                    f"Duplicate MiniMax M3 {role} cache for layer {layer_id}."
                )
            layer[role] = (
                (self._indexer_segment(layer_name, value),)
                if role == "indexer"
                else self._attention_segments(layer_name, value)
            )
        return layers

    @staticmethod
    def _ghost(size: int) -> KVCacheSegment:
        # The non-zero copy_size preserves a uniform logical slot schema across
        # layers. A null pointer plus zero stride ensures every block address for
        # this absent slot remains null and no backing allocation is claimed.
        return KVCacheSegment(ptr=0, copy_size=size, block_stride=0, buffer_size=0)

    def _build_layout(self, kvcaches) -> None:
        collected = self._collect_layers(kvcaches)
        layer_ids = sorted(collected)
        if not layer_ids:
            raise ValueError("MiniMax M3 KV cache layout is empty.")
        self.first_layer_id = layer_ids[0]
        layers = []
        for layer_id in layer_ids:
            attention = collected[layer_id]["attention"]
            if not attention:
                raise ValueError(
                    f"MiniMax M3 layer {layer_id} has no Attention KV cache."
                )
            indexer = collected[layer_id]["indexer"]
            layers.append((attention, indexer[0] if indexer else None))

        # Every shard uses the same column widths. Split a wider page at
        # smaller page boundaries and leave absent segments as null columns.
        attention_columns = []
        for slot in range(len(layers[0][0])):
            ends = sorted({attention[slot].copy_size for attention, _ in layers})
            attention_columns.append(list(zip([0, *ends[:-1]], ends)))

        indexers = [indexer for _, indexer in layers if indexer is not None]
        indexer_size = None
        if self.use_layerwise:
            if not indexers:
                raise ValueError(
                    "MiniMax M3 KV cache layout did not find an Indexer cache."
                )
            indexer_sizes = {indexer.copy_size for indexer in indexers}
            if len(indexer_sizes) != 1:
                raise ValueError(
                    f"MiniMax M3 Indexer block sizes differ: {sorted(indexer_sizes)}. "
                    "Set use_layerwise: false to use Direct mode."
                )
            indexer_size = indexers[0].copy_size

        rows = []
        for attention, indexer in layers:
            row = list(attention)
            if self.use_layerwise:
                row = []
                for segment, columns in zip(attention, attention_columns):
                    for start, end in columns:
                        size = end - start
                        row.append(
                            KVCacheSegment(
                                ptr=segment.ptr + start,
                                copy_size=size,
                                block_stride=segment.block_stride,
                                buffer_size=segment.buffer_size
                                - segment.copy_size
                                + size,
                            )
                            if end <= segment.copy_size
                            else self._ghost(size)
                        )
            if indexer_size is not None:
                # Sparse layers contribute their real Indexer; dense layers get
                # a same-sized ghost so every row has the same slot positions.
                row.append(indexer or self._ghost(indexer_size))
            elif indexer is not None:
                row.append(indexer)
            rows.append(row)
        if self.use_layerwise:
            # Preserve the two-dimensional [layer, slot] form consumed by
            # layerwise address extraction. Ghost slots intentionally remain.
            self.base_ptrs = np.asarray(
                [[segment.ptr for segment in row] for row in rows], dtype=np.uint64
            )
            self.tensor_size_lists = np.asarray(
                [[segment.copy_size for segment in row] for row in rows],
                dtype=np.uint64,
            )
            self.block_stride_lists = np.asarray(
                [[segment.block_stride for segment in row] for row in rows],
                dtype=np.uint64,
            )
            self.buffer_sizes = np.asarray(
                [[segment.buffer_size for segment in row] for row in rows],
                dtype=np.uint64,
            )
        else:
            # Direct operations treat all real per-layer allocations as one
            # flat shard. Ghosts must be omitted because they are schema padding,
            # not memory that should participate in a direct transfer.
            segments = [segment for row in rows for segment in row if segment.ptr]
            self.base_ptrs = np.asarray(
                [segment.ptr for segment in segments], dtype=np.uint64
            )
            self.tensor_size_lists = np.asarray(
                [segment.copy_size for segment in segments], dtype=np.uint64
            )
            self.block_stride_lists = np.asarray(
                [segment.block_stride for segment in segments], dtype=np.uint64
            )
            self.buffer_sizes = np.asarray(
                [segment.buffer_size for segment in segments], dtype=np.uint64
            )
        logger.info(
            "MiniMax M3 KV cache layout: device=%s, slot_sizes=%s, "
            "indexer_layers=%s/%s",
            getattr(current_platform, "device_type", None),
            self.tensor_size_list,
            len(indexers),
            len(layers),
        )


@dataclass
class UCMConnectorMetadata(KVConnectorMetadata):
    request_meta: dict[str, RequestDispatchMeta] = field(default_factory=dict)
    preempted_req_ids: set[str] = field(default_factory=set)
    # Set when the scheduler holds a block-pool reference on recyclable blocks
    # this step dumps. Each worker reports the id once its dumps finish.
    dump_batch_id: Optional[int] = None
    # Scheduler step that recorded this batch of dump keys.
    step_id: int = 0


@dataclass
class PendingDumpTask:
    task: Task
    request_ids: set[str]
    event_handle: int = 0
    wait_for_save_start_ms: float = 0.0


@dataclass
class DumpBatchTask:
    """One submitted async dump task tracked inside a per-step DumpBatch."""

    store: UcmKVStoreBaseV1
    task: Task
    event_handle: int = 0
    label: str = ""
    key_count: int = 0
    keepalive: tuple[Any, ...] = ()


@dataclass
class DumpBatch:
    """Async dump tasks submitted for one scheduler step on this worker."""

    request_ids: tuple[str, ...]
    tasks: list[Any]
    dump_batch_id: Optional[int] = None
    # True only when this batch dumps recyclable blocks (FAWA window / HLA state)
    # without block-pool pinning, so handle_preemptions must host-wait before
    # vLLM can recycle those blocks on the next step. FA-only batches leave this
    # False so they stay fully async unless explicitly preempted.
    has_unpinned_recyclable_blocks: bool = False


@dataclass
class PendingLoadTask:
    task: Task
    request_id: str
    vllm_block_ids: list[int]
    submitted_at: float
    event_handle: int = 0


@dataclass
class UCMWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker-to-scheduler metadata for load failures and Dump success."""

    is_mla: bool = False
    # PP stage that produced this metadata; dump success aggregates per stage.
    pp_rank: int = 0
    load_failed_reqs: set[str] = field(default_factory=set)
    missing_reqs: set[str] = field(default_factory=set)
    missing_blocks: set[bytes] = field(default_factory=set)
    dump_succeeded_blocks: set[bytes] = field(default_factory=set)
    dump_failed_blocks: set[bytes] = field(default_factory=set)
    dump_key_step_id: int = 0
    # Per-stage dump success while aggregating: a flat set cannot fold per stage.
    dump_succeeded_by_stage: dict[int, set[bytes]] = field(default_factory=dict)
    # Dump batch id -> number of workers that finished the batch's dumps.
    completed_dump_batches: dict[int, int] = field(default_factory=dict)
    # Pipeline layer IDs (e.g. "pipeline/0:PosixStore") locally unhealthy on any worker.
    unhealthy_layers: set[str] = field(default_factory=set)

    def mark_failed(self, req_id: str) -> None:
        """Record a failed load request from this worker."""
        self.load_failed_reqs.add(req_id)

    def mark_missing(self, req_id: str, rank0_block_ids: list[bytes]) -> None:
        self.missing_reqs.add(req_id)
        self.missing_blocks.update(rank0_block_ids)

    def fresh(self) -> "UCMWorkerMetadata":
        return type(self)(is_mla=self.is_mla)

    def _merge_dump_key_step_id(self, other: "UCMWorkerMetadata") -> None:
        other_id = int(getattr(other, "dump_key_step_id", 0) or 0)
        self_id = int(getattr(self, "dump_key_step_id", 0) or 0)
        present_ids = [step_id for step_id in (self_id, other_id) if step_id]
        if not present_ids:
            return
        kept_id = min(present_ids)
        if self_id and other_id and self_id != other_id:
            logger.warning(
                "Mismatched dump_key_step_id across ranks: kept=%s other=%s",
                kept_id,
                other_id if kept_id == self_id else self_id,
            )
        self.dump_key_step_id = kept_id

    def aggregate(self, other: Any) -> Any:
        assert isinstance(other, UCMWorkerMetadata)
        assert self.is_mla == other.is_mla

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
        # Every PP stage reports the same keys (data is isolated by directory),
        # so each rule below spans all stages. Stages that dump disjoint keys
        # aggregate in their own subclass (HLAWorkerMetadata).
        if not self.is_mla:
            # blocks should be dumped by all ranks
            self.dump_succeeded_blocks.intersection_update(other.dump_succeeded_blocks)
            return self
        # Each rank dumps a slice of the blocks, so a stage is the union of its
        # ranks, while every stage holds its own layers of a block: intersect.
        by_stage = self.dump_succeeded_by_stage
        if not by_stage:
            by_stage[self.pp_rank] = set(self.dump_succeeded_blocks)
        by_stage.setdefault(other.pp_rank, set()).update(other.dump_succeeded_blocks)
        self.dump_succeeded_blocks = set.intersection(*by_stage.values())
        return self


class UCMDirectConnector(KVConnectorBase_V1):
    """
    Load external KV asynchronously before the request runs its forward pass.

    Store operations that participate in rank consistency must use
    RankConsistencyManager. It owns StoreNotFoundError classification and
    cross-rank consistency metadata.
    """

    supports_failed_recving = False
    use_decode_offload = False

    @classmethod
    def _supports_decode_offload(cls) -> bool:
        return cls in (UCMDirectConnector, UCMLayerWiseConnector)

    # The scheduler-side facade (UCMConnector) owns runtime mode control and
    # gates its inner connector before lookup. Subclasses that override the
    # scheduling entry point still go through that gate; the flag only
    # describes whether disabling is supported for this connector family.
    supports_runtime_mode_control = True

    @staticmethod
    def _consistency_manager_enabled(launch_config: dict, is_mla: bool) -> bool:
        return launch_config.get("use_consistency_manager", True)

    @staticmethod
    def _resolve_use_prefetch(launch_config: dict, connector_cls: type) -> bool:
        """
        Resolve use_prefetch; an explicit config value always wins.
        """
        if "use_prefetch" in launch_config:
            return bool(launch_config["use_prefetch"])

        # Lazy: hla_connector imports this module at module scope.
        from ucm.integration.vllm.hla_connector import (
            UCMHybridLinearAttentionConnector,
        )

        if connector_cls in (
            UCMDirectConnector,
            UCMMockConnector,
            UCMHybridLinearAttentionConnector,
        ):
            return True
        return connector_cls is UCMCPConnector and not launch_config.get(
            "use_layerwise", True
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self.use_layerwise = False
        self._is_pp = vllm_config.parallel_config.pipeline_parallel_size > 1
        if self._is_pp:
            # Worker geometry determines each stage's store; create scheduler
            # stores only after the workers' handshake supplies it.
            self._defer_scheduler_store = True
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.local_rank = (
            -1 if role == KVConnectorRole.SCHEDULER else get_world_group().local_rank
        )
        self.device_id = (
            -1 if role == KVConnectorRole.SCHEDULER else get_current_device_id()
        )
        if role != KVConnectorRole.SCHEDULER:
            logger.info(
                "UCM worker device mapping: local_rank=%s, device_id=%s",
                self.local_rank,
                self.device_id,
            )
        self.tp_rank = self._vllm_config.parallel_config.rank
        self.block_size = self._vllm_config.cache_config.block_size
        self.is_mla = self._vllm_config.model_config.is_deepseek_mla
        self.num_layers = self._vllm_config.model_config.get_num_layers(
            self._vllm_config.parallel_config
        )
        self.tp_size = self._vllm_config.parallel_config.tensor_parallel_size
        self.kv_cache_dtype: torch.dtype = None
        self.num_head = vllm_config.model_config.get_num_kv_heads(
            vllm_config.parallel_config
        )
        self.head_size = vllm_config.model_config.get_head_size()
        self.element_size = vllm_config.model_config.dtype.itemsize
        self.use_compress = hasattr(
            self._vllm_config.model_config.hf_config, "compress_ratios"
        )
        self._kv_cache_config = kv_cache_config

        if self.device_id >= 0:
            self.device = get_ucm_worker_torch_device(self.device_id)

        self.store: UcmKVStoreBaseV1
        self.rope_store: Optional[UcmKVStoreBaseV1] = None

        # save block info, avoid hash request twice, and track them until request finished
        self.requests_meta: dict[str, RequestMeta] = {}

        ucm_config = Config(vllm_config.kv_transfer_config)
        self.engine_id = vllm_config.kv_transfer_config.engine_id
        self.launch_config = ucm_config.get_config()
        self.connector_configs = self.launch_config.get("ucm_connectors", [])
        assert len(self.connector_configs) > 0, "no storage connector name in config."
        store_config = self.connector_configs[0].get("ucm_connector_config", {})
        if (
            self.connector_configs[0].get("ucm_connector_name") == "UcmPipelineStore"
            and store_config.get("store_pipeline") in ("Cache|Posix", "Posix")
            and store_config.get("posix_capacity_gb") in (None, "")
        ):
            raise ValueError(
                "Set posix_capacity_gb in ucm_connector_config to the maximum "
                "filesystem capacity available to UCM (GiB). By default, garbage "
                "collection starts when estimated KV cache usage reaches 70% "
                "of this value. For remote storage, we recommend dedicating the "
                "filesystem to UCM KV cache and using its full usable capacity."
            )
        self._async_load_timeout_s = (
            float(store_config.get("timeout_ms", 30_000)) / 1000
        )
        self.unique_id = self.engine_id
        self.enable_event_sync = self.launch_config.get("enable_event_sync", True)
        self.enable_pin_blocks = self.launch_config.get("enable_pin_blocks", True)
        self.enable_record_traces = self.launch_config.get(
            "enable_record_traces", False
        )
        # Scheduler side: dump batch id -> (pinned blocks, workers yet to report).
        self._gpu_block_pool: Optional["BlockPool"] = None
        self._next_dump_batch_id = 0
        self._pinned_dump_batches: dict[int, tuple[list["KVCacheBlock"], int]] = {}
        self._num_workers = vllm_config.parallel_config.world_size
        # Worker side: batches with unfinished dumps, and finished requests
        # held until their dump batches finish.
        self._dump_batches: list[DumpBatch] = []
        self._finished_dumping_req_ids: set[str] = set()
        self._skip_null_vllm_blocks = False

        self.chunk_size = self.block_size
        self.blocks_per_chunk = self.chunk_size // self.block_size
        self._other_rank_hashers: list[RequestHasher] = []
        self._pd_role = resolve_pd_role(vllm_config)
        self._is_kv_consumer = self._pd_role == "kv_consumer"

        defer_scheduler_store = getattr(self, "_defer_scheduler_store", False)
        if role == KVConnectorRole.SCHEDULER:
            self.request_hasher = RequestHasher(build_kv_hash_meta(vllm_config, 0))
            self._other_rank_hashers = self._make_other_rank_hashers(vllm_config)
            self._seed = self.request_hasher.seed
            # init scheduler-side connector
            if not defer_scheduler_store:
                self.store = self._create_store(None)
        else:
            self.request_hasher = RequestHasher(
                build_kv_hash_meta(vllm_config, self.tp_rank % self.tp_size)
            )
            self._connector_worker_meta = UCMWorkerMetadata(is_mla=self.is_mla)

        # Decode nodes (kv_consumer) never perform external lookups or loads, so
        # cross-rank missing-block tracking and worker->scheduler dump_succeeded
        # reporting are unused overhead on D.
        self._rank_consistency = RankConsistencyManager(
            is_scheduler=role == KVConnectorRole.SCHEDULER,
            use_consistency_manager=(
                not self._is_kv_consumer
                and self._consistency_manager_enabled(self.launch_config, self.is_mla)
            ),
        )
        if role == KVConnectorRole.SCHEDULER:
            self._failed_dump_keys = FailedDumpKeySet()
            self._rank_consistency.bind_failed_dump_keys(self._failed_dump_keys)

        self.persist_token_threshold = self.launch_config.get(
            "persist_token_threshold", 0
        )
        self.block_hash_cache_size = max(
            0, int(self.launch_config.get("block_hash_cache_size", 32768))
        )
        decode_offload_configured = bool(
            self.launch_config.get("use_decode_offload", False)
        )
        self.use_decode_offload = (
            decode_offload_configured and self._supports_decode_offload()
        )
        self.decode_dump_step_interval = max(
            1,
            int(
                self.launch_config.get(
                    "decode_dump_step_interval",
                    8 if self.use_decode_offload else 1,
                )
            ),
        )
        self._decode_dump_cooldown = 0
        self.decode_dump_state_on_finish_only = bool(
            self.launch_config.get("decode_dump_state_on_finish_only", True)
        )
        if decode_offload_configured and not self.use_decode_offload:
            logger.warning(
                "Decode offload is not supported by %s; disabling it.",
                type(self).__name__,
            )
        if self._is_kv_consumer and role == KVConnectorRole.SCHEDULER:
            if self.use_decode_offload:
                logger.info(
                    "%s running in kv_consumer decode-offload mode: skipping "
                    "external lookup/load and offloading post-prompt decode blocks.",
                    type(self).__name__,
                )
            else:
                logger.info(
                    "%s running in kv_consumer mode with use_decode_offload=False: "
                    "skipping external lookup/load and decode offloading.",
                    type(self).__name__,
                )

        # invalid block ids due to load errors
        self._invalid_block_ids: set[int] = set()
        self._failure_req_ids: set[str] = set()
        self._async_dump_req_ids: set[str] = set()
        self._delay_free_req_ids: set[str] = set()
        self._pending_dump_tasks: list[PendingDumpTask] = []
        self._last_reported_unhealthy_layers: set[str] = set()
        self._bypassed_layers: set[str] = set()
        # use_prefetch gates request-level async loading (submit KV loads
        # right after HBM allocation, resume the request once loads finish).
        self.use_prefetch = self._resolve_use_prefetch(self.launch_config, type(self))
        # Scheduler-side plans waiting to be included in connector metadata.
        self._pending_async_load_dispatches: dict[str, RequestDispatchMeta] = {}
        self._pending_final_dump_dispatches: dict[str, RequestDispatchMeta] = {}
        # Scheduler-side requests whose external load has already been dispatched.
        self._async_load_req_ids: set[str] = set()
        self._load_failed_req_ids: set[str] = set()
        # Worker-side tasks that outlive the metadata step that submitted them.
        self._pending_load_tasks: dict[str, PendingLoadTask] = {}
        self._wait_for_save_called: bool = False
        self._flushed_final_dump_req_ids: set[str] = set()
        self._reported_dump_batch_id: bool = False
        self._open_dump_batch_ids: set[int] = set()
        self._bound_async_load_event = 0
        self._async_load_event_refs: dict[int, int] = {}
        self._finished_async_load_req_ids: set[str] = set()
        self.cp_world_size = 1
        self.hash_block_size = self.block_size
        self.block_size *= self.cp_world_size
        self.request_block_hasher = None
        self._bind_request_block_hasher()

    def _runtime_mode_bypass_request(self, request) -> None:
        """Drop scheduler-side plans for a request bypassed by disabled mode.

        Returning a miss while stale RequestMeta from an earlier lookup (or a
        preempted attempt) remains would let ``build_connector_meta`` plan a
        load/dump that the scheduler did not account for. The async-load
        bookkeeping is request-scoped as well and must be cleared together.

        Dump/release bookkeeping is deliberately not cleared here: final-dump
        and delayed-free entries are created only by ``request_finished()``
        for a request that will not look up again, preemption already removes
        the id from ``_async_dump_req_ids``, and the remaining worker-side
        sets are not touched by the scheduler. ``_invalid_block_ids`` is
        vLLM block-id scoped, not request-scoped.

        Subclasses that inherit this method (HLA, FAWA, CP, layer-wise) keep
        their scheduler-side request state in ``requests_meta`` and the two
        async-load containers cleared above. Their own ``_pending_*_loads`` /
        ``_failed_*_loads`` containers are written and polled only by the
        worker-side ``start_load_kv()`` / ``get_finished()`` paths, which have
        no runtime-mode gate, so the scheduler-side bypass leaves them alone.
        A subclass that adds scheduler-side request bookkeeping must override
        this method and clear it after calling ``super()``.
        """
        request_id = request.request_id
        self._pending_async_load_dispatches.pop(request_id, None)
        self._async_load_req_ids.discard(request_id)
        # A load-failed marker would otherwise make a later enabled lookup
        # skip external loading for the rest of this request's lifetime after
        # requests_meta was dropped here.
        self._load_failed_req_ids.discard(request_id)
        self.requests_meta.pop(request_id, None)

    def get_block_size(self) -> int:
        return self.block_size

    def _get_full_hit_recompute_tokens(self) -> int:
        cached = getattr(self, "_recompute_tokens", None)
        if cached is not None:
            return cached
        if not self.use_layerwise:
            cached = 1
        else:
            speculative_config = getattr(self._vllm_config, "speculative_config", None)
            if speculative_config is None:
                cached = 2
            else:
                spec_token_num = getattr(
                    speculative_config, "num_speculative_tokens", 0
                )
                try:
                    spec_token_num = int(spec_token_num)
                except (TypeError, ValueError):
                    spec_token_num = 0
                cached = max(spec_token_num, 0) + 2
        self._recompute_tokens = cached
        return cached

    @staticmethod
    def _record_counter(name: str, value: float = 1.0) -> None:
        _record_counter(name, value)

    def _make_other_rank_hashers(self, vllm_config) -> list[RequestHasher]:
        if self.is_mla:
            return []
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return [
            RequestHasher(build_kv_hash_meta(vllm_config, rank_id))
            for rank_id in range(1, tp_size)
        ]

    def _record_load_error(self, metric_name: str, block_ids: Any) -> None:
        invalid_blocks = set(block_ids)
        new_invalid_blocks = invalid_blocks - self._invalid_block_ids
        self._invalid_block_ids.update(invalid_blocks)
        ucmmetrics.update_stats(
            {
                metric_name: 1.0,
                "connector_load_invalid_requests_total": 1.0,
                "connector_load_invalid_blocks_total": float(len(new_invalid_blocks)),
            }
        )

    def _bind_request_block_hasher(self) -> None:
        if self._role == KVConnectorRole.SCHEDULER:
            self.request_block_hasher = self.request_hasher.make_request_block_hasher(
                self.hash_block_size,
                self._seed,
                cache_size=getattr(self, "block_hash_cache_size", 0),
            )

    def _set_default_shm_buffer_capacity(self, config: dict[str, Any]) -> None:
        configure_cache_capacity(config)

    def _get_world_size(self) -> int:
        return cache_rank_count(self._vllm_config.parallel_config)

    def _configure_numa_placement(self, config: dict[str, Any]) -> None:
        if self._role == KVConnectorRole.WORKER:
            configure_cache_numa(config, self.device, self.device_id)

    def _get_mla_dump_slice(self, dump_block_start: int = 0) -> slice:
        """Select this TP rank's MLA records by absolute block position (#1551)."""
        rank = self.tp_rank % self.tp_size
        first_index = (rank - dump_block_start) % self.tp_size
        return slice(first_index, None, self.tp_size)

    def _select_mla_dump_blocks(
        self,
        ucm_block_ids: list[bytes],
        vllm_block_ids: list[int],
        dump_block_start: int = 0,
    ) -> tuple[list[bytes], list[int]]:
        key_slice = self._get_mla_dump_slice(dump_block_start)
        return ucm_block_ids[key_slice], vllm_block_ids[key_slice]

    def _get_rank_dump_blocks(self, request):
        keys, blocks = request.dump_block_ids
        if self.is_mla:
            keys, blocks = self._select_mla_dump_blocks(
                keys, blocks, getattr(request, "dump_block_start", 0)
            )
        if getattr(self, "_skip_null_vllm_blocks", False):
            keys, blocks = _drop_null_vllm_blocks(keys, blocks, "UCM rank dump")
        return keys, blocks

    def _rank_store_block_ids(self, ucm_block_ids: list[bytes]) -> list[bytes]:
        if self.is_mla or self.tp_rank % getattr(self, "tp_size", 1) == 0:
            return ucm_block_ids
        return [self.request_hasher(block_id) for block_id in ucm_block_ids]

    def _expand_dump_keys_for_all_ranks(
        self,
        dump_keys: list[bytes],
        dump_full_attn_count: int = 0,
        dump_group_ids: Optional[list[int]] = None,
    ) -> list[tuple[str, bytes]]:
        if not dump_keys:
            return []
        dcp_size = int(getattr(self, "cp_world_size", 1) or 1)
        if getattr(self, "is_mla", False) and dcp_size == 1:
            return [("shared", key) for key in dump_keys]
        # Direct / LayerWise Scheduler lookup only queries these dump keys,
        # including DCP shards already present in the Scheduler key list.
        return [("0", key) for key in dump_keys]

    def _prepare_step_dump_keys(self) -> None:
        self._step_dump_keys = {}

    def _commit_step_dump_keys(self) -> int:
        recorded = getattr(self, "_step_dump_keys", None)
        if not recorded:
            self._step_dump_keys = {}
            return 0
        pending = getattr(self, "_pending_step_dump_keys", None)
        if not isinstance(pending, dict):
            pending = self._pending_step_dump_keys = {}
        step_id = int(getattr(self, "_dump_key_step_seq", 0)) + 1
        self._dump_key_step_seq = step_id
        self._current_dump_key_step_id = step_id
        pending[step_id] = recorded
        return step_id

    def _begin_step_dump_keys(self) -> int:
        self._prepare_step_dump_keys()
        pending = getattr(self, "_pending_step_dump_keys", None)
        if not isinstance(pending, dict):
            pending = self._pending_step_dump_keys = {}
        step_id = int(getattr(self, "_dump_key_step_seq", 0)) + 1
        self._dump_key_step_seq = step_id
        self._current_dump_key_step_id = step_id
        pending[step_id] = self._step_dump_keys
        return step_id

    def _dispatch_dump_keys(self, dispatch) -> list[bytes]:
        dump_keys = getattr(dispatch, "dump_keys", None)
        if dump_keys is not None:
            return list(dump_keys)
        dump_block_ids = getattr(dispatch, "dump_block_ids", ([], []))
        return list(dump_block_ids[0])

    def _dispatch_has_load(self, dispatch) -> bool:
        load_keys = getattr(dispatch, "load_keys", None)
        if load_keys is not None:
            return bool(load_keys)
        load_block_ids = getattr(dispatch, "load_block_ids", ([], []))
        return bool(load_block_ids[0])

    def _should_record_step_dump_keys(self, request_id: str, dispatch) -> bool:
        if not self._dispatch_dump_keys(dispatch):
            return False
        if request_id in getattr(self, "_async_load_req_ids", ()):
            return True
        return self._dispatch_has_load(dispatch)

    def _step_dump_key_maps_for_mask(self) -> list[dict]:
        pending = getattr(self, "_pending_step_dump_keys", None) or {}
        if isinstance(pending, dict):
            maps = [pending[step_id] for step_id in sorted(pending)]
        else:
            maps = list(pending)
        current = getattr(self, "_step_dump_keys", None)
        # Existing tests inject _step_dump_keys and skip build_connector_meta().
        if current and all(current is not recorded for recorded in maps):
            maps.append(current)
        return maps

    def _retire_step_dump_keys(self, step_id: Optional[int] = None) -> None:
        pending = getattr(self, "_pending_step_dump_keys", None)
        if not pending:
            self._step_dump_keys = {}
            return
        if not step_id:
            logger.warning(
                "Skip dump-key draft retire because dump_key_step_id is missing."
            )
            return
        if isinstance(pending, dict):
            for old_id in [key for key in pending if key <= step_id]:
                pending.pop(old_id, None)
            self._step_dump_keys = pending[max(pending)] if pending else {}
            return
        logger.warning(
            "Skip dump-key draft retire because pending dump keys are not keyed by step_id."
        )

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
        recorded[request_id] = {
            "dump_keys": list(dump_keys),
            "dump_full_attn_count": int(dump_full_attn_count or 0),
            "dump_group_ids": list(dump_group_ids or []),
        }

    def _expand_recorded_dump_keys(self, record) -> list[tuple[str, bytes]]:
        if isinstance(record, dict):
            return self._expand_dump_keys_for_all_ranks(
                record.get("dump_keys") or [],
                record.get("dump_full_attn_count") or 0,
                record.get("dump_group_ids") or [],
            )
        return list(record or [])

    def _resume_range_has_failed_dump_key(
        self,
        ucm_block_ids: list[bytes],
        hbm_hit_block_num: int,
        total_hit_block_num: int,
    ) -> bool:
        failed = getattr(self, "_failed_dump_keys", None)
        if failed is None:
            return False
        cp_world_size = int(getattr(self, "cp_world_size", 1) or 1)
        start = hbm_hit_block_num * cp_world_size
        end = max(total_hit_block_num - 1, hbm_hit_block_num) * cp_world_size
        return any(key in failed for key in ucm_block_ids[start:end])

    def _mask_failed_dump_keys(self, failed_req_ids) -> None:
        failed_dump_keys = getattr(self, "_failed_dump_keys", None)
        if failed_dump_keys is None:
            return
        recorded_maps = self._step_dump_key_maps_for_mask()
        for req_id in failed_req_ids:
            ranked_keys = []
            for recorded in recorded_maps:
                record = recorded.get(req_id) if recorded else None
                if record:
                    ranked_keys.extend(self._expand_recorded_dump_keys(record))
            if not ranked_keys:
                logger.warning(
                    "Load failure for request %s has no recorded dump keys; "
                    "skip dump-key mask.",
                    req_id,
                )
                continue
            failed_dump_keys.add(req_id, ranked_keys)

    def _create_store(
        self,
        kv_cache_layout: Optional[KVCacheLayout],
        cpu_affinity_cores: Optional[list[int]] = None,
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
        self._configure_numa_placement(config)
        if "storage_backends" in config:
            backends = [path for path in config["storage_backends"].split(":")]
            config["storage_backends"] = backends
        config["unique_id"] = f"{self.unique_id}"
        config["tensor_layout"] = "mla" if self.is_mla else "gqa"
        config["device_id"] = (
            self.device_id if self._role == KVConnectorRole.WORKER else -1
        )
        if self._role == KVConnectorRole.WORKER:
            tensor_size_list = kv_cache_layout.tensor_size_list * self.blocks_per_chunk
            logical_shard_size = kv_cache_layout.shard_size * self.blocks_per_chunk
            logical_block_size = kv_cache_layout.block_size * self.blocks_per_chunk
            store_shard_size, store_block_size = _get_store_io_sizes(
                logical_shard_size,
                logical_block_size,
            )
            config["tensor_size_list"] = tensor_size_list
            config["shard_size"] = store_shard_size
            config["block_size"] = store_block_size
            gc_block_size = _get_store_gc_block_size(
                str(config.get("store_pipeline", "")),
                tensor_size_list,
                store_shard_size,
                store_block_size,
            )
            if not getattr(self, "_is_pp", False):
                self._publish_block_size(gc_block_size)
            if store_shard_size != logical_shard_size:
                logger.info(
                    "Pad Store sizes for I/O alignment: "
                    f"logical_shard_size={logical_shard_size}, "
                    f"store_shard_size={store_shard_size}, "
                    f"logical_block_size={logical_block_size}, "
                    f"store_block_size={store_block_size}."
                )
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
        if getattr(self, "_is_pp", False):
            layer_start = self.first_layer_id
            layer_count = len(self.layer_ids)
            self._configure_pp_store(
                config, get_pp_group().rank_in_group, layer_start, layer_count
            )
            # The scheduler has no KV cache layout, so publish the layer
            # allocation with the geometry it needs to name the same directory.
            self._pp_store_sizes = {
                "block_size": config["block_size"],
                "shard_size": config["shard_size"],
                "layer_start": layer_start,
                "layer_count": layer_count,
            }
        else:
            self._set_default_shm_buffer_capacity(config)
        logger.info(f"create {name} with config: {config}")
        store = UcmConnectorFactoryV1.create_connector(name, config, module_path)
        if self._role == KVConnectorRole.WORKER and kv_cache_layout is not None:
            export_kv_cache_metadata(
                self,
                "UCMDirect",
                config,
                kv_cache_layout,
                split_kv_first=not isinstance(kv_cache_layout, MiniMaxM3KVCacheLayout),
            )
        return store

    @property
    def _dp_rank(self) -> int:
        return self._vllm_config.parallel_config.data_parallel_rank

    @property
    def _gc_owner(self) -> bool:
        """Whether this connector's store runs block GC.

        Only the DP0 scheduler on non-consumer nodes runs GC, which is also the
        only side that needs a real block_size.
        """
        return (
            self._role == KVConnectorRole.SCHEDULER
            and cache_dp_index(self._vllm_config.parallel_config) == 0
            and not getattr(self, "_is_kv_consumer", False)
        )

    def _publish_block_size(self, block_size: int, store_suffix: str = "") -> None:
        _worker_publish_block_size(block_size, self._dp_rank, store_suffix)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        if has_ucm_sparse() and os.getenv("VLLM_HASH_ATTENTION") == "1":
            for layer_name, value in kv_caches.items():
                kv_cache, k_hash = value
                self.kv_caches[layer_name] = kv_cache
        else:
            self.kv_caches = kv_caches
        sample_kv_layer = next(iter(self.kv_caches.values()))
        if self.kv_cache_dtype is None:
            self.kv_cache_dtype = sample_kv_layer[0].dtype
        if isinstance(sample_kv_layer, torch.Tensor):
            logger.info(f"kv cache shape {sample_kv_layer.shape}")
        elif isinstance(sample_kv_layer, Tuple):
            # vllm_ascend >= 0.10.0 uses Tuple for kvcaches
            for i, tensor in enumerate(sample_kv_layer):
                logger.info(f"kv cache shape {i}: {tensor.shape}")
        if MiniMaxM3KVCacheLayout.supports(self._vllm_config):
            layout_cls = MiniMaxM3KVCacheLayout
        elif SharedIndexerKVCacheLayout.supports(self._vllm_config, self.launch_config):
            layout_cls = SharedIndexerKVCacheLayout
        else:
            layout_cls = KVCacheLayout
        self.kv_cache_layout = layout_cls(
            self.kv_caches,
            self.launch_config,
            self._vllm_config,
            self._kv_cache_config,
        )
        self.block_data_size = self.kv_cache_layout.block_size
        self.layer_name_to_id = self.kv_cache_layout.layer_name_to_id
        self.layer_ids = sorted(set(self.layer_name_to_id.values()))
        self.first_layer_id = self.layer_ids[0]

        self.device = create_device()

        enable_affinity = _use_ucm_connector_cpu_affinity()
        worker_cores, store_cores = (
            self.device.split_cores(self.device_id) if enable_affinity else (None, None)
        )

        self.store = self._create_store(
            kv_cache_layout=self.kv_cache_layout,
            cpu_affinity_cores=store_cores,
        )

        if worker_cores:
            try:
                os.sched_setaffinity(0, worker_cores)
                logger.info(f"[VLLM CPU Affinity] Worker bound to cores {worker_cores}")
            except Exception as e:
                logger.warning(f"Failed to bind worker: {e}")

        if self.device is None:
            raise RuntimeError(f"Unsupported device platform for UCMDirectConnector.")

    def _prefetch_store(self, block_ids: list[bytes]) -> None:
        for store in getattr(self, "_pp_stores", [self.store]):
            store.prefetch(block_ids)

    @staticmethod
    def _pp_stage_name(pp_rank: int, layer_start: int, layer_count: int) -> str:
        return f"pp_{pp_rank}_l{layer_start}-{layer_count}"

    @staticmethod
    def _pp_stage_paths(
        backends: str | list[str],
        rank: int,
        layer_start: int,
        layer_count: int,
    ) -> list[str]:
        roots = backends.split(":") if isinstance(backends, str) else list(backends)
        if not roots or any(not root for root in roots):
            raise ValueError("PP stage storage requires nonempty shared Posix roots")
        name = UCMDirectConnector._pp_stage_name(rank, layer_start, layer_count)
        paths = []
        for root in roots:
            if not os.path.isdir(root):
                raise FileNotFoundError(f"Storage backend path does not exist: {root}")
            path = os.path.join(root, name)
            os.makedirs(path, exist_ok=True)
            paths.append(path)
        return paths

    def _configure_pp_store(
        self,
        config: dict[str, Any],
        pp_rank: int,
        layer_start: int,
        layer_count: int,
    ) -> None:
        parallel = self._vllm_config.parallel_config
        pp_size = parallel.pipeline_parallel_size
        if "storage_backends" not in config:
            raise ValueError(
                "PP stages require a shared Posix backend: set storage_backends "
                "in ucm_connector_config so every stage has a reachable store."
            )
        stage_name = self._pp_stage_name(pp_rank, layer_start, layer_count)
        config["storage_backends"] = self._pp_stage_paths(
            config["storage_backends"], pp_rank, layer_start, layer_count
        )
        # Same signature in the Cache id, so a re-partition cannot reuse the
        # host buffers of the previous layer set.
        config["unique_id"] = f"{self.unique_id}_{stage_name}"
        config["local_rank_size"] = cache_stage_rank_count(parallel, pp_rank)
        configure_cache_capacity(config)
        if config.get("posix_capacity_gb", 0):
            capacity = int(config["posix_capacity_gb"]) // pp_size
            if capacity < 1:
                raise ValueError(
                    f"posix_capacity_gb={config['posix_capacity_gb']} is too small "
                    f"for pipeline_parallel_size={pp_size}; set at least {pp_size}GB."
                )
            config["posix_capacity_gb"] = capacity

    def get_handshake_metadata(self) -> Optional[dict]:
        if getattr(self, "_is_pp", False):
            return getattr(self, "_pp_store_sizes", None)
        return None

    def set_xfer_handshake_metadata_pp_aware(self, metadata: dict) -> None:
        if not getattr(self, "_is_pp", False):
            return
        if getattr(self, "_pp_stores", None) is not None:
            logger.info(
                "Ignore repeated PP handshake metadata; stage stores already exist."
            )
            return
        name = self.connector_configs[0]["ucm_connector_name"]
        module_path = self.connector_configs[0].get("ucm_connector_module_path", None)
        stores = []
        for pp_rank in range(self._vllm_config.parallel_config.pipeline_parallel_size):
            config = copy.deepcopy(self.connector_configs[0]["ucm_connector_config"])
            config.setdefault("share_buffer_enable", self.is_mla)
            config["tensor_layout"] = "mla" if self.is_mla else "gqa"
            # vLLM versions publish either (PP, flattened worker rank)
            # or (PP, PCP, TP). Select the all-zero worker coordinates in
            # this stage, without collapsing the other workers' metadata.
            stage_meta = None
            for key, candidate in metadata.items():
                if not isinstance(key, tuple) or len(key) not in (2, 3):
                    raise ValueError(f"Unsupported PP handshake key: {key!r}")
                if key[0] == pp_rank and all(rank == 0 for rank in key[1:]):
                    if stage_meta is not None and stage_meta != candidate:
                        raise ValueError(
                            f"Conflicting representative metadata for PP stage {pp_rank}"
                        )
                    stage_meta = candidate
            if stage_meta is None:
                raise ValueError(
                    f"Missing handshake metadata for PP stage {pp_rank}, "
                    "worker coordinates zero; expected (PP, 0) or (PP, 0, 0); "
                    f"received keys: {list(metadata)}."
                )
            stage_meta = dict(stage_meta)
            geometry_keys = ("block_size", "shard_size", "layer_start", "layer_count")
            for key, candidate in metadata.items():
                if key[0] != pp_rank:
                    continue
                missing = [
                    field for field in geometry_keys if candidate.get(field) is None
                ]
                if missing:
                    raise ValueError(
                        f"PP stage {pp_rank} handshake metadata at {key} "
                        f"is missing required fields: {missing}"
                    )
            for key, candidate in metadata.items():
                if key[0] == pp_rank and any(
                    candidate[field] != stage_meta[field] for field in geometry_keys
                ):
                    raise ValueError(
                        f"PP stage {pp_rank} has heterogeneous KV geometry at {key}; "
                        "UCM requires uniform geometry within each stage"
                    )
            layer_start = stage_meta.pop("layer_start")
            layer_count = stage_meta.pop("layer_count")
            config["device_id"] = -1
            self._configure_pp_store(config, pp_rank, layer_start, layer_count)
            config.update(stage_meta)
            config.update(
                device_id=-1,
                posix_gc_enable=self._gc_owner,
            )
            # Other stages are queried through shared Posix so a cache miss
            # in one stage cannot be hidden by PP0's host-cache contents.
            if pp_rank != 0:
                config["store_pipeline"] = "Posix"
            stores.append(
                UcmConnectorFactoryV1.create_connector(name, config, module_path)
            )
        self._pp_stores = stores
        self.store = stores[0]

    def _lookup_all_stages(self, block_ids: list[bytes]) -> int:
        """Return the last prefix hit every PP stage can serve (-1 = none).

        Only a full miss on PP0 settles the answer early; the rest run in parallel.
        """
        if getattr(self, "_is_pp", False) and not getattr(self, "_pp_stores", None):
            # No stage geometry yet: report a cache miss, never a partial hit.
            return -1
        stores = getattr(self, "_pp_stores", None) or [self.store]
        if len(stores) == 1:
            return self._lookup_one_stage(stores[0], block_ids)

        hit = self._lookup_one_stage(stores[0], block_ids)
        if hit < 0:
            return hit

        pool = self._get_lookup_pool(len(stores))
        futures = [
            pool.submit(self._lookup_one_stage, store, block_ids)
            for store in stores[1:]
        ]
        try:
            stage_hits = [future.result() for future in futures]
        except BaseException:
            # Running C++ calls cannot be cancelled; stop waiting on them.
            for future in futures:
                future.cancel()
            raise
        return min([hit, *stage_hits])

    def _get_lookup_pool(self, workers: int) -> ThreadPoolExecutor:
        """Create the lookup pool once; per-lookup threads would leak metrics slots."""
        pool = getattr(self, "_lookup_pool", None)
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="ucm-pp-lookup"
            )
            self._lookup_pool = pool
        return pool

    def _lookup_one_stage(self, store, block_ids: list[bytes]) -> int:
        return self._rank_consistency.lookup_on_prefix(store, block_ids)

    def _prefetch_all_rank_hashes(self, rank0_block_ids: list[bytes]) -> None:
        if not rank0_block_ids:
            return
        self._prefetch_store(rank0_block_ids)

        if not self._other_rank_hashers:
            return
        other_rank_block_ids = [
            rank_hasher(block_id)
            for rank_hasher in self._other_rank_hashers
            for block_id in rank0_block_ids
        ]

        if other_rank_block_ids:
            self._prefetch_store(other_rank_block_ids)

    def _prefetch_direct_hit_key_hotness(
        self,
        hbm_hit_block_ids: list[bytes],
        all_hit_block_ids: list[bytes],
    ) -> None:
        """Best-effort GC hotness update for keys skipped by scheduler lookup.

        The resume lookup only touches rank-0 keys from its start block onward,
        and the local-HBM prefix is never part of it, while other TP ranks do
        not perform scheduler-side lookup at all. Refresh the full hit range
        on every rank so GC keeps blocks the connector still trusts.
        """

        if hbm_hit_block_ids:
            try:
                self._prefetch_store(hbm_hit_block_ids)
            except Exception as e:
                logger.warning(
                    "UCM rank-0 HBM hotness update failed. " f"{type(e).__name__}: {e}"
                )

        if all_hit_block_ids:
            try:
                self._prefetch_all_rank_hashes(all_hit_block_ids)
            except Exception as e:
                # Prefetch is only a GC hotness hint. A failure must not turn a
                # valid cache hit into a scheduler-side miss.
                logger.warning(
                    "UCM all-rank hotness update failed. " f"{type(e).__name__}: {e}"
                )

    def _skip_failed_load(self, request_id: str) -> bool:
        return request_id in getattr(self, "_load_failed_req_ids", ())

    def _clear_load_failure(self, request_id: str) -> None:
        getattr(self, "_load_failed_req_ids", set()).discard(request_id)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        # A request can be queried again after preemption. Drop scheduler-side
        # state from its previous load attempt before recording a new one.
        self._pending_async_load_dispatches.pop(request.request_id, None)
        self._async_load_req_ids.discard(request.request_id)
        assert num_computed_tokens % self.block_size == 0
        hbm_hit_block_num = num_computed_tokens // self.block_size
        if getattr(self, "_is_kv_consumer", False):
            prev_meta = None
            if request.status == RequestStatus.PREEMPTED:
                prev_meta = self.requests_meta.pop(request.request_id, None)
                resumed_req_ids = getattr(self, "_resumed_req_ids", None)
                if resumed_req_ids is None:
                    resumed_req_ids = self._resumed_req_ids = set()
                resumed_req_ids.add(request.request_id)
            if not self.use_decode_offload:
                return 0, False
            if self.persist_token_threshold > request.num_tokens:
                return 0, False
            if request.request_id not in self.requests_meta:
                assert self.request_block_hasher is not None
                ucm_block_ids = (
                    restore_prompt_hashes_from_transfer_params(
                        request,
                        self.block_size,
                        getattr(self, "request_hasher", None),
                    )
                    if getattr(self, "cp_world_size", 1) == 1
                    else None
                )
                try:
                    if ucm_block_ids is None:
                        ucm_block_ids = self.request_block_hasher(request)
                    elif (
                        len(request.all_token_ids)
                        >= (len(ucm_block_ids) + 1) * self.block_size
                    ):
                        ucm_block_ids.extend(
                            self.request_block_hasher(request, ucm_block_ids)
                        )
                except Exception as e:
                    logger.error(
                        f"request {request.request_id} hash error. "
                        f"{type(e).__name__}: {e}"
                    )
                    return 0, False
                prompt_tokens = getattr(
                    request, "num_prompt_tokens", len(request.all_token_ids)
                )
                prompt_full_blocks = min(
                    prompt_tokens // self.block_size,
                    len(ucm_block_ids) // self.cp_world_size,
                )
                peer_prompt_blocks = (
                    resolve_peer_prompt_dump_blocks(
                        request, self.block_size, prompt_full_blocks
                    )
                    if getattr(self, "cp_world_size", 1) == 1
                    else prompt_full_blocks
                )
                next_dump_block = peer_prompt_blocks
                if prev_meta is not None:
                    next_dump_block = max(next_dump_block, prev_meta.next_dump_block)
                self.requests_meta[request.request_id] = RequestMeta(
                    ucm_block_ids=ucm_block_ids,
                    hbm_hit_block_num=0,
                    total_hit_block_num=0,
                    num_token_ids=prompt_tokens,
                    token_processed=max(
                        num_computed_tokens, peer_prompt_blocks * self.block_size
                    ),
                    request=request,
                    next_dump_block=next_dump_block,
                )
            return 0, False

        skip_load = self._skip_failed_load(request.request_id)
        if request.status == RequestStatus.PREEMPTED:
            if not skip_load:
                self.requests_meta.pop(request.request_id, None)
            resumed_req_ids = getattr(self, "_resumed_req_ids", None)
            if resumed_req_ids is None:
                resumed_req_ids = self._resumed_req_ids = set()
            resumed_req_ids.add(request.request_id)

        if skip_load:
            # Missing blocks can still be repaired by dumping the recomputed KV.
            repair = self.requests_meta.get(request.request_id)
            if repair is not None:
                repair.hbm_hit_block_num = hbm_hit_block_num
                repair.total_hit_block_num = hbm_hit_block_num
                repair.token_processed = num_computed_tokens
                # Re-admission supplies a full block table. Old IDs may be reused.
                repair.vllm_block_ids = []
            return 0, False

        if request.request_id not in self.requests_meta:
            assert self.request_block_hasher is not None
            try:
                ucm_block_ids = self.request_block_hasher(request)
            except Exception as e:
                logger.error(
                    f"request {request.request_id} hash error. {type(e).__name__}: {e}"
                )
                return 0, False
        else:
            request_meta = self.requests_meta[request.request_id]
            ucm_block_ids = request_meta.ucm_block_ids

        if (
            self.enable_record_traces
            and request.request_id not in self.requests_meta
            and len(ucm_block_ids) > 0
        ):
            hex_ucm_block_ids = [id.hex() for id in ucm_block_ids]
            logger.info_once(
                f"timestamp: {time.perf_counter()}, "
                f"input_length: {request.num_tokens}, "
                f"output_length: {request.max_tokens}, "
                f"ucm_block_ids: {hex_ucm_block_ids}"
            )

        # Skip persistence if token count is below the threshold
        if self.persist_token_threshold > request.num_tokens:
            logger.info_once(
                f"Skip persistence: req {request.request_id}, "
                f"input tokens ({request.num_tokens}) < threshold ({self.persist_token_threshold})."
            )
            return 0, False

        # Waiting-queue requests are re-checked often. Resume from the last
        # previously-hit block only when this request is already in
        # requests_meta AND hbm_hit_block_num did not decrease. Otherwise (first
        # lookup, or HBM hit boundary moved) do a full prefix lookup from
        # hbm_hit_block_num. If the last previously-hit block is no longer
        # fully present (a partial cross-rank hit cannot be loaded either),
        # fall back to that same full lookup.
        lookup_start_block_num = hbm_hit_block_num
        resume_from_last_hit = False
        if request.request_id in self.requests_meta:
            req_meta = self.requests_meta[request.request_id]
            if (
                req_meta.hbm_hit_block_num <= hbm_hit_block_num
                and req_meta.total_hit_block_num > hbm_hit_block_num
            ):
                if self._resume_range_has_failed_dump_key(
                    ucm_block_ids,
                    hbm_hit_block_num,
                    req_meta.total_hit_block_num,
                ):
                    resume_from_last_hit = False
                    lookup_start_block_num = hbm_hit_block_num
                else:
                    lookup_start_block_num = req_meta.total_hit_block_num - 1
                    resume_from_last_hit = True

        external_block_ids = ucm_block_ids[
            lookup_start_block_num * self.cp_world_size :
        ]
        external_hit_blocks = 0
        if external_block_ids:
            try:
                external_hit_hashes = self._lookup_all_stages(external_block_ids) + 1
                found_blocks = external_hit_hashes // self.cp_world_size
                if resume_from_last_hit and found_blocks == 0:
                    lookup_start_block_num = hbm_hit_block_num
                    external_block_ids = ucm_block_ids[
                        hbm_hit_block_num * self.cp_world_size :
                    ]
                    if external_block_ids:
                        external_hit_hashes = (
                            self._lookup_all_stages(external_block_ids) + 1
                        )
                    else:
                        external_hit_hashes = 0
                    found_blocks = external_hit_hashes // self.cp_world_size
                external_hit_blocks = (
                    lookup_start_block_num - hbm_hit_block_num
                ) + found_blocks
            except Exception as e:
                logger.error(
                    f"request {request.request_id} look up error. {type(e).__name__}: {e}"
                )
                self._record_counter("connector_lookup_errors_total")

        hbm_hit_hashes = hbm_hit_block_num * self.cp_world_size
        total_hit_hashes = (
            hbm_hit_block_num + external_hit_blocks
        ) * self.cp_world_size
        self._prefetch_direct_hit_key_hotness(
            ucm_block_ids[:hbm_hit_hashes],
            ucm_block_ids[:total_hit_hashes],
        )

        logger.info_once(
            f"request_id: {request.request_id}, "
            f"total_blocks_num: {len(ucm_block_ids)}, "
            f"hit hbm: {hbm_hit_block_num * self.cp_world_size}, "
            f"hit external: {external_hit_blocks * self.cp_world_size}, "
            f"total tokens: {len(request.all_token_ids)}"
        )

        if not external_block_ids:
            use_decode_offload = getattr(self, "use_decode_offload", False)
            kv_params = getattr(request, "kv_transfer_params", None)
            is_remote_decode = (
                getattr(self, "cp_world_size", 1) == 1
                and isinstance(kv_params, dict)
                and bool(kv_params.get("do_remote_decode"))
            )
            if use_decode_offload or is_remote_decode:
                # The prompt has no block to look up, but decode can still
                # fill blocks that need to be dumped, or a PD prefill peer
                # still needs prompt hashes for request_finished handoff.
                self.requests_meta[request.request_id] = RequestMeta(
                    ucm_block_ids=ucm_block_ids,
                    hbm_hit_block_num=hbm_hit_block_num,
                    total_hit_block_num=hbm_hit_block_num,
                    num_token_ids=len(request.all_token_ids),
                    token_processed=hbm_hit_block_num * self.block_size,
                    request=request if use_decode_offload else None,
                    next_dump_block=hbm_hit_block_num,
                )
            return 0, False

        total_hit_block_num = hbm_hit_block_num + external_hit_blocks

        external_hit_tokens = external_hit_blocks * self.block_size

        # Ensure vLLM recomputes enough tokens to avoid FULL cudagraph
        # (which skips layerwise hooks). To be removed when vLLM scheduler
        # handles this natively.
        num_total_hit_tokens = total_hit_block_num * self.block_size
        recompute_tokens = self._get_full_hit_recompute_tokens()
        actual_recompute_tokens = request.num_tokens - num_total_hit_tokens
        if actual_recompute_tokens < recompute_tokens:
            deficit = recompute_tokens - actual_recompute_tokens
            if external_hit_tokens < deficit:
                logger.error(
                    f"Full UCM cache hit fallback would make external hit tokens negative: "
                    f"request_id: {request.request_id}, "
                    f"external_hit_tokens: {external_hit_tokens}, "
                    f"recompute_tokens: {recompute_tokens}, "
                    f"num_total_hit_tokens: {num_total_hit_tokens}, "
                    f"request_tokens: {request.num_tokens}"
                )
            external_hit_tokens = max(0, external_hit_tokens - deficit)

        self.requests_meta[request.request_id] = RequestMeta(
            ucm_block_ids=ucm_block_ids,
            hbm_hit_block_num=hbm_hit_block_num,
            total_hit_block_num=total_hit_block_num,
            num_token_ids=len(request.all_token_ids),
            token_processed=hbm_hit_block_num * self.block_size + external_hit_tokens,
            request=request,
            next_dump_block=hbm_hit_block_num + external_hit_tokens // self.block_size,
        )

        load_async = (
            self.use_prefetch and not self.use_layerwise and external_hit_tokens > 0
        )
        return external_hit_tokens, load_async

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if getattr(self, "_is_kv_consumer", False):
            return
        if self.use_layerwise:
            return

        request_id = request.request_id
        req_meta = self.requests_meta.get(request_id)
        if num_external_tokens <= 0:
            # A lookup may be rejected during allocation. Keep the loaded
            # prefix when this is the promotion after a completed async load.
            if (
                req_meta is not None
                and request_id not in self._async_load_req_ids
                and req_meta.total_hit_block_num > req_meta.hbm_hit_block_num
            ):
                req_meta.total_hit_block_num = req_meta.hbm_hit_block_num
                req_meta.token_processed = req_meta.hbm_hit_block_num * self.block_size
                req_meta.next_dump_block = req_meta.hbm_hit_block_num
            return
        if not self.use_prefetch:
            # Sync loads follow the regular scheduling path; only the
            # rejected-lookup bookkeeping above is needed here.
            return
        if req_meta is None:
            raise RuntimeError(
                f"Request {request_id} has external tokens but no UCM metadata."
            )

        block_ids_by_group = blocks.get_block_ids()
        if not block_ids_by_group:
            raise RuntimeError(f"Request {request_id} has no allocated KV blocks.")

        # The direct connector uses the first KV cache group.
        vllm_block_ids = block_ids_by_group[0]
        external_start = req_meta.hbm_hit_block_num
        num_external_blocks = math.ceil(num_external_tokens / self.block_size)
        external_end = external_start + num_external_blocks
        load_vllm_block_ids = list(vllm_block_ids[external_start:external_end])
        load_ucm_block_ids = list(
            req_meta.ucm_block_ids[
                external_start * self.cp_world_size : external_end * self.cp_world_size
            ]
        )

        if len(load_vllm_block_ids) != num_external_blocks:
            raise RuntimeError(
                f"Request {request_id} allocated {len(load_vllm_block_ids)} "
                f"external blocks, expected {num_external_blocks}."
            )
        expected_ucm_blocks = num_external_blocks * self.cp_world_size
        if len(load_ucm_block_ids) != expected_ucm_blocks:
            raise RuntimeError(
                f"Request {request_id} has {len(load_ucm_block_ids)} UCM blocks, "
                f"expected {expected_ucm_blocks}."
            )

        self._pending_async_load_dispatches[request_id] = RequestDispatchMeta(
            load_block_ids=(load_ucm_block_ids, load_vllm_block_ids),
            dump_block_ids=([], []),
            load_async=True,
        )
        self._async_load_req_ids.add(request_id)

    def _generate_dispatch_meta(
        self,
        req_meta: RequestMeta,
        new_tokens: int,
        vllm_block_ids: list[int],
        need_load: bool = True,
        computed_tokens: Optional[int] = None,
    ) -> RequestDispatchMeta:
        """
        Request Blocks layout:
        ----------------------------------------------------------------------------------------------------
        | local_computed_block(HBM hit) | external_computed_block(external hit) | new_block(need to dump)  |
        ----------------------------------------------------------------------------------------------------
        |      hbm_hit_block_num        |                 LOAD                  |     new_blocks_num       |
        ----------------------------------------------------------------------------------------------------
        |                              total_hit_block_num                      |
        ----------------------------------------------------------------------------------------------------
        |                                         scheduled_block_num                                      |
        """

        hbm_hit_block_num = req_meta.hbm_hit_block_num
        total_hit_block_num = req_meta.total_hit_block_num
        ucm_block_ids = req_meta.ucm_block_ids
        req_meta.vllm_block_ids.extend(vllm_block_ids)

        load_ucm_block_ids, load_vllm_block_ids = [], []
        dump_ucm_block_ids, dump_vllm_block_ids = [], []
        dump_block_start = 0
        if need_load:
            load_ucm_block_ids = ucm_block_ids[
                hbm_hit_block_num
                * self.cp_world_size : total_hit_block_num
                * self.cp_world_size
            ]
            load_vllm_block_ids = vllm_block_ids[hbm_hit_block_num:total_hit_block_num]

        if getattr(self, "use_decode_offload", False) and req_meta.request is not None:
            request = req_meta.request
            next_hash_tokens = (
                len(ucm_block_ids) // self.cp_world_size + 1
            ) * self.block_size
            if len(request.all_token_ids) >= next_hash_tokens:
                try:
                    ucm_block_ids.extend(
                        self.request_block_hasher(request, ucm_block_ids)
                    )
                except Exception as e:
                    logger.error(
                        f"request {request.request_id} hash error, stop "
                        f"offloading its decode blocks. {type(e).__name__}: {e}"
                    )
                    req_meta.request = None
            # Sync with vLLM's num_computed_tokens so speculative-decode / MTP
            # rejections do not leave token_processed ahead of real KV slots.
            if computed_tokens is None:
                computed_tokens = getattr(request, "num_computed_tokens", None)
            prev_processed = (
                req_meta.token_processed if computed_tokens is None else computed_tokens
            )
            req_meta.token_processed = prev_processed + new_tokens
            # A block is dumped once it is both computed and hashed. With
            # async scheduling the newest output token is not visible here
            # yet, so hashing can be a step behind the computed tokens.
            start_idx = req_meta.next_dump_block
            end_idx = min(
                req_meta.token_processed // self.block_size,
                len(ucm_block_ids) // self.cp_world_size,
            )
            if end_idx > start_idx:
                dump_block_start = start_idx
                dump_ucm_block_ids = ucm_block_ids[
                    start_idx * self.cp_world_size : end_idx * self.cp_world_size
                ]
                dump_vllm_block_ids = req_meta.vllm_block_ids[start_idx:end_idx]
                req_meta.next_dump_block = end_idx
        elif req_meta.token_processed < req_meta.num_token_ids:
            start_idx = req_meta.token_processed // self.block_size
            dump_block_start = start_idx
            # Lookahead hashes stop one block early when the prompt tail cannot
            # complete a key; keep the key and block slices on the same end.
            end_idx = min(
                (req_meta.token_processed + new_tokens) // self.block_size,
                len(ucm_block_ids) // self.cp_world_size,
            )
            dump_ucm_block_ids = ucm_block_ids[
                start_idx * self.cp_world_size : end_idx * self.cp_world_size
            ]
            dump_vllm_block_ids = req_meta.vllm_block_ids[start_idx:end_idx]
            req_meta.token_processed += new_tokens
            if req_meta.token_processed > req_meta.num_token_ids:
                logger.warning(
                    f"Processed tokens "
                    f"({req_meta.token_processed}) exceed total tokens "
                    f"({req_meta.num_token_ids}). Truncating dump_vllm_block_ids "
                    f"to the length of dump_ucm_block_ids."
                )
                dump_vllm_block_ids = dump_vllm_block_ids[: len(dump_ucm_block_ids)]

        return RequestDispatchMeta(
            (load_ucm_block_ids, load_vllm_block_ids),
            (dump_ucm_block_ids, dump_vllm_block_ids),
            dump_block_start=dump_block_start,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        preempted_req_ids, resumed_req_ids = self._record_meta_preemptions(
            scheduler_output, exclude_finished=False
        )

        requests_dispatch_meta = {}
        # for new request, we need to load and dump
        for request in scheduler_output.scheduled_new_reqs:
            request_id, vllm_block_ids = request.req_id, request.block_ids[0]
            resumed_req_ids.discard(request_id)
            req_meta = self.requests_meta.get(request_id)
            if req_meta:
                req_meta.vllm_block_ids = []
                dispatch = self._generate_dispatch_meta(
                    req_meta,
                    scheduler_output.num_scheduled_tokens[request_id],
                    vllm_block_ids,
                    need_load=(
                        not getattr(self, "_is_kv_consumer", False)
                        and request_id not in self._async_load_req_ids
                    ),
                    computed_tokens=getattr(request, "num_computed_tokens", None),
                )
                if dispatch.load_block_ids[0] or dispatch.dump_block_ids[0]:
                    requests_dispatch_meta[request_id] = dispatch

        is_kv_consumer = getattr(self, "_is_kv_consumer", False)
        use_decode_offload = getattr(self, "use_decode_offload", False)
        block_size = getattr(self, "block_size", 0)
        cp_world_size = getattr(self, "cp_world_size", 1)
        num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", None)
        requests_meta_get = self.requests_meta.get
        pending_final = getattr(self, "_pending_final_dump_dispatches", None)
        defer_decode_dumps = self._should_defer_decode_dump(pending_final)

        for (
            request_id,
            resumed_from_preemption,
            raw_new,
            computed,
        ) in _iter_cached_reqs(scheduler_output.scheduled_cached_reqs, resumed_req_ids):
            req_meta = requests_meta_get(request_id)
            if req_meta is None:
                continue
            new_block_ids = raw_new[0] if raw_new is not None else None
            if not resumed_from_preemption:
                req_obj = req_meta.request if use_decode_offload else None
                if req_obj is None:
                    if req_meta.token_processed >= req_meta.num_token_ids:
                        if new_block_ids:
                            req_meta.vllm_block_ids.extend(new_block_ids)
                        continue
                else:
                    c_tokens = (
                        computed
                        if computed is not None
                        else getattr(req_obj, "num_computed_tokens", None)
                    )
                    prev_processed = (
                        req_meta.token_processed if c_tokens is None else c_tokens
                    )
                    next_processed = prev_processed + num_scheduled_tokens[request_id]
                    if defer_decode_dumps and prev_processed >= req_meta.num_token_ids:
                        if new_block_ids:
                            req_meta.vllm_block_ids.extend(new_block_ids)
                        req_meta.token_processed = next_processed
                        continue
                    hashed_blocks = len(req_meta.ucm_block_ids) // cp_world_size
                    if (
                        len(req_obj.all_token_ids) < (hashed_blocks + 1) * block_size
                        and min(next_processed // block_size, hashed_blocks)
                        <= req_meta.next_dump_block
                    ):
                        if new_block_ids:
                            req_meta.vllm_block_ids.extend(new_block_ids)
                        req_meta.token_processed = next_processed
                        continue
            else:
                req_meta.vllm_block_ids = []
            dispatch = self._generate_dispatch_meta(
                req_meta,
                num_scheduled_tokens[request_id],
                new_block_ids if new_block_ids is not None else [],
                not is_kv_consumer
                and resumed_from_preemption
                and request_id not in self._async_load_req_ids,
                computed_tokens=computed,
            )
            if dispatch.load_block_ids[0] or dispatch.dump_block_ids[0]:
                requests_dispatch_meta[request_id] = dispatch

        for request_id in scheduler_output.finished_req_ids:
            self._retire_finished_req_id(request_id, resumed_req_ids)

        # Async loads are intentionally absent from scheduled request lists.
        # Dispatch their transfer plans independently of model-forward work.
        requests_dispatch_meta.update(self._pending_async_load_dispatches)
        self._pending_async_load_dispatches = {}

        self._track_async_dump_requests(requests_dispatch_meta)

        if pending_final:
            # Final dumps were already registered with delay_free_blocks=True in
            # request_finished(); merge after _track_async_dump_requests so the
            # scheduler-side _async_dump_req_ids set does not retain them.
            for req_id, dispatch in pending_final.items():
                requests_dispatch_meta.setdefault(req_id, dispatch)
            pending_final.clear()

        self._update_decode_dump_cooldown(
            defer_decode_dumps,
            any(
                dispatch.dump_block_ids[0]
                for dispatch in requests_dispatch_meta.values()
            ),
        )

        self._prepare_step_dump_keys()
        for request_id, dispatch in requests_dispatch_meta.items():
            if self._should_record_step_dump_keys(request_id, dispatch):
                self._record_step_dump_keys(request_id, dispatch.dump_block_ids[0])
        step_id = self._commit_step_dump_keys()

        return UCMConnectorMetadata(
            requests_dispatch_meta, preempted_req_ids, step_id=step_id
        )

    def _record_meta_preemptions(
        self,
        scheduler_output: SchedulerOutput,
        *,
        exclude_finished: bool = True,
    ) -> tuple[set[str], set[str]]:
        preempted_req_ids = set(scheduler_output.preempted_req_ids or ())
        if exclude_finished:
            preempted_req_ids.difference_update(scheduler_output.finished_req_ids)
        self._async_dump_req_ids.difference_update(preempted_req_ids)
        resumed_req_ids = getattr(self, "_resumed_req_ids", None)
        if resumed_req_ids is None:
            resumed_req_ids = self._resumed_req_ids = set()
        resumed_req_ids.update(preempted_req_ids)
        return preempted_req_ids, resumed_req_ids

    def _retire_finished_req_id(
        self, request_id: str, resumed_req_ids: set[str]
    ) -> Optional[RequestMeta]:
        self._clear_load_failure(request_id)
        req_meta = self.requests_meta.pop(request_id, None)
        self._pending_async_load_dispatches.pop(request_id, None)
        self._async_load_req_ids.discard(request_id)
        resumed_req_ids.discard(request_id)
        return req_meta

    def _queue_final_dump_dispatch(self, request_id: str, dispatch: Any = None) -> None:
        if dispatch is not None:
            pending_final = getattr(self, "_pending_final_dump_dispatches", None)
            if pending_final is None:
                pending_final = self._pending_final_dump_dispatches = {}
            pending_final[request_id] = dispatch
        delay_free_reqs = getattr(self, "_delay_free_req_ids", None)
        if delay_free_reqs is None:
            delay_free_reqs = self._delay_free_req_ids = set()
        delay_free_reqs.add(request_id)

    def _should_defer_decode_dump(self, pending_final: Any) -> bool:
        """Whether pure-decode dumps should wait out the step-coalescing cooldown."""
        return (
            getattr(self, "use_decode_offload", False)
            and getattr(self, "decode_dump_step_interval", 1) > 1
            and getattr(self, "_decode_dump_cooldown", 0) > 0
            and not pending_final
        )

    def _update_decode_dump_cooldown(self, deferred: bool, emitted_dump: bool) -> None:
        step_interval = getattr(self, "decode_dump_step_interval", 1)
        if not getattr(self, "use_decode_offload", False) or step_interval <= 1:
            return
        if deferred:
            self._decode_dump_cooldown = getattr(self, "_decode_dump_cooldown", 0) - 1
        elif emitted_dump:
            self._decode_dump_cooldown = step_interval - 1

    def _track_async_dump_requests(
        self,
        requests_dispatch_meta: dict[str, RequestDispatchMeta],
    ) -> None:
        self._async_dump_req_ids.update(
            request_id
            for request_id, dispatch_meta in requests_dispatch_meta.items()
            if len(dispatch_meta.dump_block_ids[0]) > 0
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        if not metadata.request_meta:
            return

        request_to_task: dict[str, Task] = {}
        is_load = False
        num_loaded_block = 0
        request_to_load_blocks: dict[str, int] = {}
        # Share one compute-stream event across all sync loads in this step.
        # Do not gate on needs_kv_cache_zeroing: under MRV2 and --async-scheduling,
        # the compute stream may still have in-flight block zeroing, non-zeroing KV
        # writes (e.g. copy_kv_cache_blocks_inplace), or prior-step reads/writes on
        # newly recycled physical blocks (cross-stream WAR/WAW).
        sync_load_event_handle = 0
        sync_load_event_acquired = False
        for request_id, request in metadata.request_meta.items():
            if len(request.load_block_ids[0]) == 0:
                continue
            sync_load = not request.load_async
            if sync_load:
                is_load = True
                num_loaded_block += len(request.load_block_ids[0])

            ucm_block_ids, vllm_block_ids = request.load_block_ids
            if self._skip_null_vllm_blocks:
                ucm_block_ids, vllm_block_ids = _drop_null_vllm_blocks(
                    ucm_block_ids,
                    vllm_block_ids,
                    f"UCM load request {request_id}",
                )
                if len(ucm_block_ids) == 0:
                    if sync_load:
                        num_loaded_block -= len(request.load_block_ids[0])
                    if request.load_async:
                        self._finished_async_load_req_ids.add(request_id)
                    continue
                if sync_load:
                    num_loaded_block -= len(request.load_block_ids[0]) - len(
                        ucm_block_ids
                    )
            store_block_ids = self._rank_store_block_ids(ucm_block_ids)
            if request.load_async and request_id in self._pending_load_tasks:
                logger.warning(
                    "Ignore duplicate async load metadata for request %s.",
                    request_id,
                )
                continue
            event_handle = 0
            try:
                total_ptrs = self.kv_cache_layout.extract_block_addrs(vllm_block_ids)
                total_ptrs = total_ptrs.reshape(total_ptrs.shape[0], -1)
                shard_indexs = [0] * len(ucm_block_ids)
                if request.load_async:
                    if getattr(self._kv_cache_config, "needs_kv_cache_zeroing", False):
                        event_handle = self._acquire_async_load_event()
                else:
                    if not sync_load_event_acquired:
                        sync_load_event_handle = self._get_event_handle()
                        sync_load_event_acquired = True
                    event_handle = sync_load_event_handle
                task = self._rank_consistency.submit_load(
                    self.store,
                    {request_id: ucm_block_ids},
                    store_block_ids,
                    shard_indexs,
                    total_ptrs,
                    # DCP workers request different key lists. Cache2's index-based
                    # filler selection requires every rank to request the same keys.
                    distribute_backend_load=self.is_mla and self.cp_world_size == 1,
                    event_handle=event_handle,
                )
                if request.load_async:
                    self._pending_load_tasks[request_id] = PendingLoadTask(
                        task=task,
                        request_id=request_id,
                        vllm_block_ids=list(vllm_block_ids),
                        submitted_at=time.monotonic(),
                        event_handle=event_handle,
                    )
                else:
                    request_to_task[request_id] = task
                    request_to_load_blocks[request_id] = len(ucm_block_ids)
            except Exception as e:
                if request.load_async and event_handle:
                    self._release_async_load_event(event_handle)
                logger.error(
                    f"request {request_id} submit load task error. "
                    f"{type(e).__name__}: {e}"
                )
                self._record_load_error(
                    "connector_load_submit_errors_total",
                    metadata.request_meta[request_id].load_block_ids[1]
                    + metadata.request_meta[request_id].dump_block_ids[1],
                )
                self._connector_worker_meta.mark_failed(request_id)
                failure_req_ids = getattr(self, "_failure_req_ids", None)
                if failure_req_ids is not None:
                    failure_req_ids.add(request_id)
                if sync_load:
                    num_loaded_block -= len(ucm_block_ids)
                if request.load_async:
                    self._finished_async_load_req_ids.add(request_id)

        for request_id, task in request_to_task.items():
            try:
                self._rank_consistency.wait_load(task)
            except Exception as e:
                logger.error(
                    f"request {request_id} wait load task error. "
                    f"{type(e).__name__}: {e}"
                )
                self._record_load_error(
                    "connector_load_wait_errors_total",
                    metadata.request_meta[request_id].load_block_ids[1]
                    + metadata.request_meta[request_id].dump_block_ids[1],
                )
                self._connector_worker_meta.mark_failed(request_id)
                failure_req_ids = getattr(self, "_failure_req_ids", None)
                if failure_req_ids is not None:
                    failure_req_ids.add(request_id)
                num_loaded_block -= request_to_load_blocks.get(request_id, 0)
        if sync_load_event_handle:
            self.device.destroy_event_handle(sync_load_event_handle)

        load_bytes = num_loaded_block * self.block_data_size
        if is_load:
            ucmmetrics.update_stats({"load_bytes_total": load_bytes})

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def _get_event_handle(self) -> int:
        if not self.enable_event_sync:
            self.device.synchronize()
            return 0

        event_handle = self.device.get_event_handle()
        if event_handle == 0:
            self.device.synchronize()
        return event_handle

    def _needs_async_load_event(self, metadata: KVConnectorMetadata) -> bool:
        return (
            isinstance(metadata, UCMConnectorMetadata)
            and getattr(self._kv_cache_config, "needs_kv_cache_zeroing", False)
            and any(
                request.load_async and len(request.load_block_ids[0]) > 0
                for request in metadata.request_meta.values()
            )
        )

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        self._release_bound_async_load_event()
        self._wait_for_save_called = False
        self._flushed_final_dump_req_ids = set()
        self._reported_dump_batch_id = False
        self._dump_batches_reaped_this_step = False
        if getattr(self, "_failure_req_ids", None):
            self._failure_req_ids.clear()
        super().bind_connector_metadata(connector_metadata)
        self._dump_key_step_id = int(getattr(connector_metadata, "step_id", 0) or 0)
        if self._needs_async_load_event(connector_metadata) and self.enable_event_sync:
            # Record after KV block initialization, before MRV2 enqueues forward.
            # If recording fails, leave the synchronization fallback at submission.
            event_handle = self.device.get_event_handle()
            if event_handle:
                self._bound_async_load_event = event_handle
                self._async_load_event_refs[event_handle] = 1

    def _acquire_async_load_event(self) -> int:
        event_handle = getattr(self, "_bound_async_load_event", 0)
        if not event_handle:
            return self._get_event_handle()
        self._async_load_event_refs[event_handle] += 1
        return event_handle

    def _release_async_load_event(self, event_handle: int) -> None:
        event_refs = getattr(self, "_async_load_event_refs", {})
        if event_refs.get(event_handle, 1) > 1:
            event_refs[event_handle] -= 1
        else:
            event_refs.pop(event_handle, None)
            self.device.destroy_event_handle(event_handle)

    def _release_bound_async_load_event(self) -> None:
        event_handle = getattr(self, "_bound_async_load_event", 0)
        if event_handle:
            self._bound_async_load_event = 0
            self._release_async_load_event(event_handle)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        pass

    def _wait_pending_dump_task(self, pending_dump_task: PendingDumpTask) -> None:
        wait_start_ms = time.perf_counter() * 1000
        try:
            self._rank_consistency.wait_dump(pending_dump_task.task)
            wait_end_ms = time.perf_counter() * 1000
            stats = {}
            if pending_dump_task.wait_for_save_start_ms > 0:
                stats["save_duration"] = self._non_negative_ms(
                    wait_end_ms - pending_dump_task.wait_for_save_start_ms
                )
            stats["save_completion_wait_duration"] = self._non_negative_ms(
                wait_end_ms - wait_start_ms
            )
            if stats:
                ucmmetrics.update_stats(stats)
        finally:
            self._release_dump_event_handle(pending_dump_task)

    def _release_dump_event_handle(self, pending_dump_task: Any) -> None:
        event_handle = pending_dump_task.event_handle
        if event_handle and self.device is not None:
            pending_dump_task.event_handle = 0
            event_refs = getattr(self, "_dump_event_refs", None)
            if event_refs and event_handle in event_refs:
                if event_refs[event_handle] > 1:
                    event_refs[event_handle] -= 1
                    return
                event_refs.pop(event_handle, None)
            self.device.destroy_event_handle(event_handle)

    def _poll_pending_dump_tasks(self) -> None:
        remaining_tasks: list[PendingDumpTask] = []
        for pending_dump_task in self._pending_dump_tasks:
            try:
                if not self.store.check(pending_dump_task.task):
                    remaining_tasks.append(pending_dump_task)
                    continue
            except Exception as e:
                logger.error(f"check dump kv cache failed. {type(e).__name__}: {e}")
                remaining_tasks.append(pending_dump_task)
                continue

            try:
                # Check does not consume the task handle. Wait is non-blocking
                # after completion and removes the task from the store.
                self._wait_pending_dump_task(pending_dump_task)
            except Exception as e:
                logger.error_limit(
                    f"wait for dump kv cache failed. {type(e).__name__}: {e}"
                )

        self._pending_dump_tasks = remaining_tasks

    def _flush_pending_dump_tasks(self, request_ids: Optional[set[str]] = None) -> None:
        pending_dump_tasks = self._pending_dump_tasks
        self._pending_dump_tasks = []
        remaining_tasks: list[PendingDumpTask] = []
        for pending_dump_task in pending_dump_tasks:
            if request_ids is not None and not (
                pending_dump_task.request_ids & request_ids
            ):
                remaining_tasks.append(pending_dump_task)
                continue
            try:
                self._wait_pending_dump_task(pending_dump_task)
            except Exception as e:
                logger.error_limit(
                    f"wait for dump kv cache failed. {type(e).__name__}: {e}"
                )
        self._pending_dump_tasks = remaining_tasks

    def handle_preemptions(
        self,
        kv_connector_metadata: KVConnectorMetadata | set[str],
    ) -> None:
        preempted_req_ids = (
            kv_connector_metadata
            if isinstance(kv_connector_metadata, set)
            else getattr(kv_connector_metadata, "preempted_req_ids", None)
        )
        if preempted_req_ids:
            self._flush_pending_dump_tasks(preempted_req_ids)
            # These saves no longer need a request-finished notification. Keep
            # this in sync with build_connector_meta on the scheduler, otherwise
            # a resumed async load can report both receive and send completion.
            self._rank_consistency.finish_dump(preempted_req_ids)
            self._async_dump_req_ids.difference_update(preempted_req_ids)

    def _submit_dump_requests(
        self,
        req_items: list[tuple[str, "RequestDispatchMeta"]],
        wait_for_save_start_ms: float,
    ) -> None:
        is_save = False
        num_saved_block = 0
        total_ucm_block_ids, total_vllm_block_ids = [], []
        dump_request_ids: set[str] = set()
        block_ids_by_request: dict[str, set[bytes]] = {}
        failed_reqs = getattr(self, "_failure_req_ids", ())
        for request_id, request in req_items:
            if request_id in failed_reqs or len(request.dump_block_ids[0]) == 0:
                continue

            ucm_block_ids, vllm_block_ids = self._get_rank_dump_blocks(request)
            if not ucm_block_ids:
                continue
            is_save = True
            dump_request_ids.add(request_id)
            block_ids_by_request[request_id] = set(ucm_block_ids)
            num_saved_block += len(ucm_block_ids)
            store_block_ids = self._rank_store_block_ids(ucm_block_ids)
            total_ucm_block_ids.extend(store_block_ids)
            total_vllm_block_ids.extend(vllm_block_ids)

        if not is_save:
            return

        event_handle = 0
        try:
            total_ptrs = self.kv_cache_layout.extract_block_addrs(total_vllm_block_ids)
            total_ptrs = total_ptrs.reshape(total_ptrs.shape[0], -1)
            shard_indexs = [0] * len(total_ucm_block_ids)
            event_handle = self._get_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store,
                block_ids_by_request,
                total_ucm_block_ids,
                shard_indexs,
                total_ptrs,
                event_handle,
            )
        except Exception as e:
            logger.error(f"dump kv cache failed. {type(e).__name__}: {e}")
            if self.enable_event_sync and event_handle and self.device is not None:
                self.device.destroy_event_handle(event_handle)
            return

        save_bytes = num_saved_block * self.block_data_size
        ucmmetrics.update_stats({"save_bytes_total": save_bytes})
        self._pending_dump_tasks.append(
            PendingDumpTask(
                task=task,
                request_ids=set(dump_request_ids),
                event_handle=event_handle,
                wait_for_save_start_ms=wait_for_save_start_ms,
            )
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
        self._flushed_final_dump_req_ids.update(target_req_ids)
        self._async_dump_req_ids.update(target_req_ids)
        req_items = [
            (req_id, req)
            for req_id, req in metadata.request_meta.items()
            if req_id in target_req_ids
        ]
        self._submit_dump_requests(req_items, time.perf_counter() * 1000)

    def wait_for_save(self) -> None:
        self._wait_for_save_called = True
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UCMConnectorMetadata)
        if not self._pending_dump_tasks and not metadata.request_meta:
            return
        wait_for_save_start_ms = time.perf_counter() * 1000
        if self._pending_dump_tasks:
            self._poll_pending_dump_tasks()
        if not metadata.request_meta:
            return
        req_items = [
            (req_id, req)
            for req_id, req in metadata.request_meta.items()
            if req_id not in self._flushed_final_dump_req_ids
        ]
        self._async_dump_req_ids.update(
            req_id for req_id, req in req_items if len(req.dump_block_ids[0]) > 0
        )
        self._submit_dump_requests(req_items, wait_for_save_start_ms)

    @staticmethod
    def _non_negative_ms(value: float) -> float:
        value = float(value)
        if not math.isfinite(value):
            return 0.0
        return max(value, 0.0)

    def clear_connector_metadata(self) -> None:
        self._release_bound_async_load_event()
        open_ids = getattr(self, "_open_dump_batch_ids", None)
        if open_ids:
            in_flight_batch_ids = {
                batch.dump_batch_id
                for batch in getattr(self, "_dump_batches", ())
                if batch.dump_batch_id is not None
            }
            for batch_id in open_ids:
                if batch_id not in in_flight_batch_ids:
                    self._connector_worker_meta.completed_dump_batches[batch_id] = 1
            open_ids.clear()
        super().clear_connector_metadata()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.
        """
        res = self._invalid_block_ids
        self._invalid_block_ids = set()
        return res

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        """Bind vLLM's block pool so recyclable blocks can be pinned while dumping."""
        if self.enable_pin_blocks:
            self._gpu_block_pool = gpu_block_pool
            logger.info(
                "%s dump blocks are pinned until their dumps finish.",
                type(self).__name__,
            )
        else:
            logger.info(
                "%s block pinning is disabled; dumps are host-waited before "
                "blocks are reused.",
                type(self).__name__,
            )

    def has_pending_push_work(self) -> bool:
        """Keep the engine stepping until every pinned or final dump is released."""
        return bool(self._pinned_dump_batches) or bool(
            getattr(self, "_pending_final_dump_dispatches", None)
        )

    def has_pending_block_frees(self) -> bool:
        """Report async block frees in flight so the scheduler avoids premature preemption."""
        return (
            any(blocks for blocks, _ in self._pinned_dump_batches.values())
            or bool(getattr(self, "_delay_free_req_ids", None))
            or bool(getattr(self, "_pending_final_dump_dispatches", None))
        )

    def _pin_dump_blocks(self, block_ids: Iterable[int]) -> Optional[int]:
        """Pin recyclable vLLM blocks for one step's async dumps.

        Returns a batch id even when ``block_ids`` has no pinnable blocks so
        workers know pinning is active for this step and do not host-wait
        non-preempted dumps.
        """
        if self._gpu_block_pool is None:
            return None
        newly_pinned: list["KVCacheBlock"] = []
        pinned_blocks: list["KVCacheBlock"] = []
        seen: set[int] = set()
        for block_id in block_ids:
            if block_id in seen:
                continue
            seen.add(block_id)
            block = self._gpu_block_pool.blocks[block_id]
            if not block.is_null:
                newly_pinned.append(block)
                pinned_blocks.append(block)
        if newly_pinned:
            self._gpu_block_pool.touch(newly_pinned)
            ucmmetrics.update_stats(
                {"connector_dump_pinned_blocks_total": float(len(newly_pinned))}
            )
        dump_batch_id = self._next_dump_batch_id
        self._next_dump_batch_id += 1
        self._pinned_dump_batches[dump_batch_id] = (
            pinned_blocks,
            self._num_workers,
        )
        return dump_batch_id

    def _register_dump_batch(
        self,
        request_ids: tuple[str, ...],
        tasks: list[Any],
        dump_batch_id: Optional[int],
        *,
        has_unpinned_recyclable_blocks: Optional[bool] = None,
        defer_batch_completion: bool = False,
    ) -> None:
        """Track a step's submitted async dump tasks on the worker.

        ``defer_batch_completion=True`` keeps ``dump_batch_id`` open when a
        step splits dumps across flush and ``wait_for_save`` so completion is
        reported only after the final submission closes it and all tasks under
        that id finish.
        """
        if dump_batch_id is not None:
            open_ids = getattr(self, "_open_dump_batch_ids", None)
            if defer_batch_completion:
                if open_ids is None:
                    open_ids = self._open_dump_batch_ids = set()
                open_ids.add(dump_batch_id)
            elif open_ids is not None:
                open_ids.discard(dump_batch_id)
        if not tasks:
            if (
                dump_batch_id is not None
                and not defer_batch_completion
                and not any(
                    batch.dump_batch_id == dump_batch_id for batch in self._dump_batches
                )
            ):
                self._connector_worker_meta.completed_dump_batches[dump_batch_id] = 1
            return
        unpinned_recyclable = (
            dump_batch_id is None
            if has_unpinned_recyclable_blocks is None
            else has_unpinned_recyclable_blocks
        )
        self._dump_batches.append(
            DumpBatch(
                request_ids,
                tasks,
                dump_batch_id,
                unpinned_recyclable,
            )
        )

    def _reap_dump_batches(
        self,
        preempted_req_ids: Optional[set[str]] = None,
        *,
        wait_all: bool = False,
    ) -> None:
        """Finish completed dump tasks and report batches with none left.

        Batches are polled unless ``wait_all`` is True or ``preempted_req_ids``
        is given. The preemption hook passes it right before vLLM may reuse
        freed blocks, so a batch is host-waited there if it holds a preempted
        request, whose blocks are freed at once, or if it holds unpinned
        recyclable blocks. Dump failures are logged and counted instead of raised.
        """
        in_flight_batches: list[DumpBatch] = []
        completed_batch_ids: set[int] = set()
        for batch in self._dump_batches:
            host_wait = wait_all or (
                preempted_req_ids is not None
                and (
                    getattr(batch, "has_unpinned_recyclable_blocks", True)
                    or not preempted_req_ids.isdisjoint(batch.request_ids)
                )
            )
            in_flight_tasks: list[Any] = []
            for dump_task in batch.tasks:
                if host_wait:
                    task_done = True
                else:
                    try:
                        task_done = dump_task.store.check(dump_task.task)
                    except Exception as e:
                        # Nothing else ends a pinned task, so end it here or
                        # its blocks stay pinned. The wait below can block if
                        # the task is in fact still running.
                        logger.error(
                            "Check dump task failed; external cache may miss. "
                            f"label={dump_task.label}, keys={dump_task.key_count}, "
                            f"{type(e).__name__}: {e}"
                        )
                        task_done = True

                if task_done:
                    try:
                        self._rank_consistency.wait_dump(dump_task.task)
                    except Exception as e:
                        logger.error(
                            "Best-effort dump task failed; external cache may miss. "
                            f"label={dump_task.label}, keys={dump_task.key_count}, "
                            f"{type(e).__name__}: {e}"
                        )
                        self._record_counter("connector_dump_wait_errors_total")
                    finally:
                        self._release_dump_event_handle(dump_task)
                else:
                    in_flight_tasks.append(dump_task)

            batch.tasks = in_flight_tasks
            if in_flight_tasks:
                in_flight_batches.append(batch)
            elif batch.dump_batch_id is not None:
                completed_batch_ids.add(batch.dump_batch_id)
        self._dump_batches = in_flight_batches
        if completed_batch_ids:
            in_flight_batch_ids = {
                batch.dump_batch_id
                for batch in in_flight_batches
                if batch.dump_batch_id is not None
            }
            open_batch_ids = getattr(self, "_open_dump_batch_ids", ())
            for batch_id in completed_batch_ids:
                if (
                    batch_id not in in_flight_batch_ids
                    and batch_id not in open_batch_ids
                ):
                    self._connector_worker_meta.completed_dump_batches[batch_id] = 1

    def _handle_pinned_preemptions(
        self,
        kv_connector_metadata: KVConnectorMetadata | set[str],
    ) -> None:
        """Drain preempted (or unpinned) dump batches and retire their tracking."""
        preempted_req_ids = (
            kv_connector_metadata
            if isinstance(kv_connector_metadata, set)
            else getattr(kv_connector_metadata, "preempted_req_ids", None)
        )
        self._reap_dump_batches(preempted_req_ids or set())
        if preempted_req_ids:
            self._rank_consistency.finish_dump(preempted_req_ids)
            self._async_dump_req_ids.difference_update(preempted_req_ids)
            self._finished_dumping_req_ids.difference_update(preempted_req_ids)

    def _collect_finished_dump_reqs(
        self, finished_req_ids: set[str], *, reap_batches: bool = True
    ) -> set[str]:
        """Reap completed dumps and return finished requests whose dumps ended."""
        if reap_batches:
            self._reap_dump_batches()
        tracked_finished = finished_req_ids & self._async_dump_req_ids
        self._finished_dumping_req_ids.update(tracked_finished)
        if not self._finished_dumping_req_ids:
            return set()
        dumping_req_ids = {
            request_id
            for batch in self._dump_batches
            for request_id in batch.request_ids
        }
        if getattr(self, "_dump_tasks", None):
            step_dumped = getattr(self, "_step_dumped_req_ids", None)
            if step_dumped:
                dumping_req_ids.update(step_dumped)
            elif getattr(self, "_dump_plan", None) is not None:
                dumping_req_ids.update(self._dump_plan[3])
        dump_done_req_ids = self._finished_dumping_req_ids - dumping_req_ids
        self._finished_dumping_req_ids -= dump_done_req_ids
        self._async_dump_req_ids.difference_update(dump_done_req_ids)
        if dump_done_req_ids:
            self._rank_consistency.finish_dump(dump_done_req_ids)
        return dump_done_req_ids

    def _get_stores(self) -> list[UcmKVStoreBaseV1]:
        """Return all store instances owned by this connector."""
        pp_stores = getattr(self, "_pp_stores", None)
        if pp_stores:
            return list(pp_stores)
        store = getattr(self, "store", None)
        return [store] if store is not None else []

    def build_connector_worker_meta(self) -> UCMWorkerMetadata | None:
        """Return worker events accumulated since the last call."""
        unhealthy_layers: set[str] = set()
        for store in self._get_stores():
            unhealthy_layers.update(store.get_unhealthy_layers())
        # Keep reporting while unhealthy (level-triggered) and once more on
        # recovery (non-empty -> empty) so the scheduler always re-enables
        # bypassed layers even when rank consistency is disabled.
        has_health_update = bool(unhealthy_layers) or bool(
            getattr(self, "_last_reported_unhealthy_layers", None)
        )
        has_rc_updates = (
            self._rank_consistency.has_pending_updates()
            if hasattr(self._rank_consistency, "has_pending_updates")
            else self._rank_consistency.enabled
        )
        step_id = int(getattr(self, "_dump_key_step_id", 0) or 0)
        if (
            not has_rc_updates
            and not self._connector_worker_meta.load_failed_reqs
            and not self._connector_worker_meta.completed_dump_batches
            and not has_health_update
            and not step_id
        ):
            return None
        self._last_reported_unhealthy_layers = set(unhealthy_layers)
        self._connector_worker_meta.unhealthy_layers = unhealthy_layers
        self._rank_consistency.update_worker_meta(self._connector_worker_meta)
        meta = self._connector_worker_meta
        self._connector_worker_meta = meta.fresh()
        meta.pp_rank = get_pp_group().rank_in_group
        meta.dump_key_step_id = step_id
        self._dump_key_step_id = 0
        return meta

    def update_connector_output(self, connector_output: KVConnectorOutput):
        finished_sending = getattr(connector_output, "finished_sending", None)
        if finished_sending:
            delay_free = getattr(self, "_delay_free_req_ids", None)
            if delay_free:
                delay_free.difference_update(finished_sending)
        meta = getattr(connector_output, "kv_connector_worker_meta", None)
        if not getattr(self, "use_layerwise", False):
            failed = set(getattr(connector_output, "failed_recving", None) or ())
            failed.update(getattr(meta, "load_failed_reqs", None) or ())
            if failed:
                # Mask before later cleanup pops requests_meta.
                self._mask_failed_dump_keys(failed)
                # A cancelled request can report failure after finished cleanup.
                # Duplicate reports must not clear an existing recovery marker.
                if not hasattr(self, "_load_failed_req_ids"):
                    self._load_failed_req_ids = set()
                self._load_failed_req_ids.update(
                    failed.intersection(self.requests_meta)
                )
                for req_id in failed:
                    self._pending_async_load_dispatches.pop(req_id, None)
                    self._async_load_req_ids.discard(req_id)
                    if (
                        self.supports_failed_recving
                        or not isinstance(meta, UCMWorkerMetadata)
                        or req_id not in meta.load_failed_reqs
                    ):
                        self.requests_meta.pop(req_id, None)
        dump_key_step_id = int(getattr(meta, "dump_key_step_id", 0) or 0)
        if not isinstance(meta, UCMWorkerMetadata):
            if getattr(self, "_failed_dump_keys", None) is not None:
                self._retire_step_dump_keys(dump_key_step_id)
            return
        # LayerWise skips the failed_recving branch above. Mask metadata load
        # failures here. Direct already masked failed_recving ∪ load_failed_reqs.
        if getattr(self, "use_layerwise", False):
            self._mask_failed_dump_keys(getattr(meta, "load_failed_reqs", None) or ())
        unhealthy_layers = getattr(meta, "unhealthy_layers", None)
        if unhealthy_layers is not None and unhealthy_layers != getattr(
            self, "_bypassed_layers", set()
        ):
            layer_ids = sorted(unhealthy_layers)
            for store in self._get_stores():
                store.set_bypassed_layers(layer_ids)
            if layer_ids:
                logger.warning(
                    "Scheduler bypassed lookup for unhealthy worker store layers: %s",
                    layer_ids,
                )
            else:
                logger.info(
                    "Scheduler re-enabled lookup for previously bypassed store layers."
                )
            self._bypassed_layers = set(unhealthy_layers)
        self._rank_consistency.apply_worker_meta(meta)
        for req_id in meta.load_failed_reqs:
            req_meta = self.requests_meta.get(req_id)
            if req_id in meta.missing_reqs and req_meta is not None:
                # for block missing, try to fall back to recompute and continue dump to fix it
                logger.info(
                    f"Request {req_id} loaded an incomplete UCM block; "
                    "recompute and dump it."
                )
                req_meta.total_hit_block_num = req_meta.hbm_hit_block_num
                req_meta.token_processed = (
                    req_meta.hbm_hit_block_num * self.get_block_size()
                )
                req_meta.next_dump_block = req_meta.hbm_hit_block_num
                on_missing = getattr(self, "_on_missing_load_fallback", None)
                if on_missing is not None:
                    on_missing(req_meta)
            else:
                # for other failure, pop metadata so won't dump for the request
                logger.info(f"Request {req_id} failed to load, skip caching.")
                self.requests_meta.pop(req_id, None)
        for dump_batch_id, num_reports in meta.completed_dump_batches.items():
            batch = self._pinned_dump_batches.get(dump_batch_id)
            if batch is None:
                continue
            pinned_blocks, num_pending_workers = batch
            num_pending_workers -= num_reports
            if num_pending_workers > 0:
                self._pinned_dump_batches[dump_batch_id] = (
                    pinned_blocks,
                    num_pending_workers,
                )
            else:
                del self._pinned_dump_batches[dump_batch_id]
                if pinned_blocks:
                    self._gpu_block_pool.free_blocks(pinned_blocks)
                    ucmmetrics.update_stats(
                        {
                            "connector_dump_unpinned_blocks_total": float(
                                len(pinned_blocks)
                            )
                        }
                    )
        if getattr(self, "_failed_dump_keys", None) is not None:
            self._retire_step_dump_keys(dump_key_step_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._clear_load_failure(request.request_id)
        already_async = request.request_id in self._async_dump_req_ids
        if already_async:
            self._async_dump_req_ids.discard(request.request_id)

        kv_transfer_params = None
        if (
            not getattr(self, "_is_kv_consumer", False)
            and getattr(self, "cp_world_size", 1) == 1
        ):
            req_meta_for_handoff = self.requests_meta.get(request.request_id)
            kv_transfer_params = build_prompt_hash_transfer_params(
                request,
                (
                    req_meta_for_handoff.ucm_block_ids
                    if req_meta_for_handoff is not None
                    else ()
                ),
                self.block_size,
                getattr(self, "request_hasher", None),
            )

        if getattr(self, "use_decode_offload", False):
            req_meta = self.requests_meta.get(request.request_id)
            if req_meta is not None and req_meta.request is not None:
                ucm_block_ids = req_meta.ucm_block_ids
                next_hash_tokens = (
                    len(ucm_block_ids) // self.cp_world_size + 1
                ) * self.block_size
                if len(request.all_token_ids) >= next_hash_tokens:
                    try:
                        ucm_block_ids.extend(
                            self.request_block_hasher(request, ucm_block_ids)
                        )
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
                start_idx = req_meta.next_dump_block
                end_idx = min(
                    safe_tokens // self.block_size,
                    len(ucm_block_ids) // self.cp_world_size,
                )
                if end_idx > start_idx:
                    source_blocks = (
                        block_ids
                        if len(block_ids) >= end_idx
                        else req_meta.vllm_block_ids
                    )
                    dump_vllm_block_ids = list(source_blocks[start_idx:end_idx])
                    if len(dump_vllm_block_ids) == end_idx - start_idx:
                        dump_ucm_block_ids = ucm_block_ids[
                            start_idx
                            * self.cp_world_size : end_idx
                            * self.cp_world_size
                        ]
                        req_meta.next_dump_block = end_idx
                        self._queue_final_dump_dispatch(
                            request.request_id,
                            RequestDispatchMeta(
                                ([], []),
                                (dump_ucm_block_ids, dump_vllm_block_ids),
                                dump_block_start=start_idx,
                            ),
                        )
                        return True, kv_transfer_params

        if already_async:
            self._queue_final_dump_dispatch(request.request_id)
            return True, kv_transfer_params
        return False, kv_transfer_params

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        if block_ids:
            return self.request_finished(request, block_ids[0])
        return self.request_finished(request, [])

    def _poll_load_task(
        self,
        task: Task,
        submitted_at: float,
        request_id: str,
        *,
        wait_all: bool = False,
    ) -> bool:
        """Reap completed loads and let the Store drain overdue loads."""
        if not wait_all and not self._rank_consistency.check_load(task):
            timeout = self._async_load_timeout_s
            if timeout <= 0 or time.monotonic() - submitted_at < timeout:
                return False
            logger.warning(
                "Async KV load for request %s is still pending after %g s; "
                "waiting for Store I/O to drain.",
                request_id,
                timeout,
            )
        self._rank_consistency.wait_load(task)
        return True

    def _poll_pending_load_tasks(self, *, wait_all: bool = False) -> set[str]:
        finished_recving = set(getattr(self, "_finished_async_load_req_ids", set()))
        if hasattr(self, "_finished_async_load_req_ids"):
            self._finished_async_load_req_ids.clear()

        pending_load_tasks = getattr(self, "_pending_load_tasks", {})
        for request_id, pending in list(pending_load_tasks.items()):
            try:
                if not self._poll_load_task(
                    pending.task, pending.submitted_at, request_id, wait_all=wait_all
                ):
                    continue
            except Exception as e:
                logger.error(
                    f"request {request_id} async load task failed. "
                    f"{type(e).__name__}: {e}"
                )
                self._record_load_error(
                    "connector_load_wait_errors_total",
                    pending.vllm_block_ids,
                )
                self._connector_worker_meta.mark_failed(request_id)
            else:
                ucmmetrics.update_stats(
                    {
                        "load_bytes_total": len(pending.vllm_block_ids)
                        * self.block_data_size
                    }
                )
            pending_load_tasks.pop(request_id)
            if pending.event_handle:
                self._release_async_load_event(pending.event_handle)
            # Failed loads also report completion so vLLM can leave
            # WAITING_FOR_REMOTE_KVS and recompute or fail.
            finished_recving.add(request_id)

        return finished_recving

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        if (
            not finished_req_ids
            and not self._pending_dump_tasks
            and not getattr(self, "_pending_load_tasks", None)
            and not getattr(self, "_finished_async_load_req_ids", None)
        ):
            return None, None
        if (
            getattr(self, "use_decode_offload", False)
            and not getattr(self, "_wait_for_save_called", True)
            and getattr(self, "_connector_metadata", None) is not None
            and finished_req_ids
        ):
            # Both V1 kv_connector_no_forward and V2 post_forward(..., defer_finalize=True)
            # call get_finished() before wait_for_save(). Flush only already-finished
            # requests so active requests are not dumped before speculator.propose().
            metadata = self._get_connector_metadata()
            if isinstance(metadata, UCMConnectorMetadata):
                final_dump_req_ids = {
                    req_id
                    for req_id, req in metadata.request_meta.items()
                    if req_id in finished_req_ids
                    and req_id not in self._flushed_final_dump_req_ids
                    and len(req.dump_block_ids[0]) > 0
                }
                if final_dump_req_ids:
                    self._flush_finished_req_dumps(metadata, final_dump_req_ids)

        finished_recving = self._poll_pending_load_tasks()
        async_finished_req_ids = (
            finished_req_ids & self._async_dump_req_ids if finished_req_ids else set()
        )

        if async_finished_req_ids:
            remaining_tasks: list[PendingDumpTask] = []
            for pending_dump_task in self._pending_dump_tasks:
                if pending_dump_task.request_ids & async_finished_req_ids:
                    try:
                        self._wait_pending_dump_task(pending_dump_task)
                    except Exception as e:
                        logger.error_limit(
                            f"wait for dump kv cache failed. {type(e).__name__}: {e}"
                        )
                else:
                    remaining_tasks.append(pending_dump_task)
            self._pending_dump_tasks = remaining_tasks

            self._rank_consistency.finish_dump(async_finished_req_ids)
            self._async_dump_req_ids.difference_update(async_finished_req_ids)

        return async_finished_req_ids or None, finished_recving or None

    def shutdown(self) -> None:
        if getattr(self, "_pending_load_tasks", None):
            self._poll_pending_load_tasks(wait_all=True)
        self._release_bound_async_load_event()
        # Release the lookup pool so process exit cannot block on it.
        pool = getattr(self, "_lookup_pool", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
            self._lookup_pool = None


class UCMLayerWiseConnector(UCMDirectConnector):
    """
    This Connector means overlap:
    load l0 -> forward l0 -> save l0
               load l1    -> forward l1 -> save l1
                             load l2    -> forward l2 -> save l2
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        # {layer_id: {request_id: Task}}
        self.load_tasks: dict[int, dict[str, Task]] = defaultdict(dict)
        self.use_layerwise = True
        self.need_load = False
        self.dump_total_ptrs: np.ndarray | None = None
        self.request_data: list[tuple[str, list, list, np.ndarray]] = []
        # A layer can be visited more than once in one model-runner batch
        # (for example by speculative decoding). Persist the first visit only.
        # This state is reset at the start of every connector batch.
        self._dumped_layer_ids: set[int] = set()
        self._layerwise_load_start_by_layer: dict[int, float] = {}
        self._layerwise_load_event_handle: int = 0
        self._layerwise_layer_load_duration_sum_ms = 0.0
        self._layerwise_layer_load_wait_duration_sum_ms = 0.0
        self._layerwise_load_bytes = 0
        self._layerwise_save_bytes = 0
        logger.info("Init UCMLayerWiseConnector.")

    def _record_layerwise_load_duration(self, layer_id: int, load_end: float) -> bool:
        if layer_id not in self._layerwise_load_start_by_layer:
            return False
        load_start = self._layerwise_load_start_by_layer.pop(layer_id)
        duration_ms = self._non_negative_ms((load_end - load_start) * 1000)
        self._layerwise_layer_load_duration_sum_ms += duration_ms
        return True

    def _get_step_dump_plan(
        self,
        metadata: "UCMConnectorMetadata",
        *,
        target_req_ids: set[str] | None = None,
    ) -> tuple[list[bytes], list[int], set[str], dict[str, set[bytes]]] | tuple[()]:
        """Build and cache this rank's layerwise dump plan once per step."""
        failed_reqs = self._failure_req_ids
        use_cache = target_req_ids is None and not failed_reqs
        if use_cache:
            cached = getattr(self, "_step_dump_plan", None)
            if cached is not None:
                return cached
        if not metadata.request_meta:
            if use_cache:
                self._step_dump_plan = ()
            return ()
        total_ucm_block_ids: list[bytes] = []
        total_vllm_block_ids: list[int] = []
        dump_request_ids: set[str] = set()
        block_ids_by_request: dict[str, set[bytes]] = {}
        need_rank_hash = (
            not self.is_mla and self.tp_rank % getattr(self, "tp_size", 1) != 0
        )
        for request_id, request in metadata.request_meta.items():
            if (
                request_id in failed_reqs
                or not request.dump_block_ids[0]
                or (
                    request_id not in target_req_ids
                    if target_req_ids is not None
                    else request_id in self._flushed_final_dump_req_ids
                )
            ):
                continue
            ucm_block_ids, vllm_block_ids = self._get_rank_dump_blocks(request)
            if not ucm_block_ids:
                continue
            dump_request_ids.add(request_id)
            block_ids_by_request[request_id] = set(ucm_block_ids)
            store_block_ids = (
                [self.request_hasher(block_id) for block_id in ucm_block_ids]
                if need_rank_hash
                else ucm_block_ids
            )
            total_ucm_block_ids.extend(store_block_ids)
            total_vllm_block_ids.extend(vllm_block_ids)
        plan: (
            tuple[list[bytes], list[int], set[str], dict[str, set[bytes]]] | tuple[()]
        ) = (
            (
                total_ucm_block_ids,
                total_vllm_block_ids,
                dump_request_ids,
                block_ids_by_request,
            )
            if dump_request_ids
            else ()
        )
        if target_req_ids is None:
            self._step_dump_plan = plan if use_cache else None
        return plan

    def _submit_layerwise_dump_task(
        self,
        layer_id: int,
        total_ucm_block_ids: list[bytes],
        total_vllm_block_ids: list[int],
        dump_request_ids: set[str],
        block_ids_by_request: dict[str, set[bytes]],
    ) -> bool:
        """Submit a layerwise dump and attach it to the existing async lifecycle."""
        if not dump_request_ids:
            return False

        local_layer_id = layer_id - self.first_layer_id
        # Failed requests change the batch address order after earlier layers saved.
        if self._failure_req_ids:
            self.dump_total_ptrs = None
        if self.dump_total_ptrs is None:
            self.dump_total_ptrs = self.kv_cache_layout.extract_block_addrs(
                total_vllm_block_ids, layer_first=True
            )

        shared_event_handle = getattr(self, "_shared_dump_event_handle", None)
        event_handle = 0
        owns_shared_ref = False
        try:
            layer_ptrs = np.ascontiguousarray(self.dump_total_ptrs[local_layer_id])
            shard_id = local_layer_id if self._is_pp else layer_id
            shard_indexs = [shard_id] * len(total_ucm_block_ids)
            if shared_event_handle is not None:
                event_handle = shared_event_handle
                if event_handle:
                    event_refs = getattr(self, "_dump_event_refs", None)
                    if event_refs is None:
                        event_refs = self._dump_event_refs = {}
                    event_refs[event_handle] = event_refs.get(event_handle, 0) + 1
                    owns_shared_ref = True
            else:
                event_handle = self._get_event_handle()
            task = self._rank_consistency.submit_dump(
                self.store,
                block_ids_by_request,
                total_ucm_block_ids,
                shard_indexs,
                layer_ptrs,
                event_handle,
            )
            self._pending_dump_tasks.append(
                PendingDumpTask(
                    task=task,
                    request_ids=set(dump_request_ids),
                    event_handle=event_handle,
                )
            )
            self._layerwise_save_bytes += (
                len(total_ucm_block_ids) * self.kv_cache_layout.shard_size
            )
            return True
        except Exception as e:
            logger.error(
                f"submit dump task for layer {layer_id} failed. {type(e).__name__}: {e}"
            )
            self._record_counter("connector_dump_submit_errors_total")
            if (
                getattr(self, "enable_event_sync", False)
                and event_handle
                and getattr(self, "device", None) is not None
            ):
                if owns_shared_ref:
                    event_refs = getattr(self, "_dump_event_refs", None)
                    if event_refs and event_refs.get(event_handle, 1) > 1:
                        event_refs[event_handle] -= 1
                    else:
                        if event_refs:
                            event_refs.pop(event_handle, None)
                        self.device.destroy_event_handle(event_handle)
                else:
                    self.device.destroy_event_handle(event_handle)
            return False

    def _release_layerwise_load_event(self, *, drain_loads: bool = False) -> None:
        if drain_loads and self.load_tasks:
            for layer_id in list(self.load_tasks):
                layer_tasks = self.load_tasks.pop(layer_id, {})
                for request_id, task in layer_tasks.items():
                    try:
                        self._rank_consistency.wait_load(task)
                    except Exception as e:
                        logger.error(
                            f"request {request_id} drain load task for layer "
                            f"{layer_id} failed. {type(e).__name__}: {e}"
                        )
        if self._layerwise_load_event_handle:
            event_handle = self._layerwise_load_event_handle
            self._layerwise_load_event_handle = 0
            self.device.destroy_event_handle(event_handle)

    def _submit_request_load_tasks_for_layer(
        self,
        layer_id: int,
        local_row: int,
        metadata: "UCMConnectorMetadata",
        load_start: Optional[float] = None,
    ) -> None:
        if load_start is None:
            load_start = time.perf_counter()
        submitted = False
        event_handle = self._layerwise_load_event_handle
        for (
            request_id,
            ucm_block_ids,
            store_block_ids,
            total_ptrs,
        ) in self.request_data:
            if request_id in self._failure_req_ids:
                continue
            try:
                shard_id = local_row if self._is_pp else layer_id
                shard_indexs = [shard_id] * len(ucm_block_ids)
                layer_ptrs = total_ptrs[local_row]
                task = self._rank_consistency.submit_load(
                    self.store,
                    {request_id: ucm_block_ids},
                    store_block_ids,
                    shard_indexs,
                    layer_ptrs,
                    # DCP workers request different key lists. Cache2's index-based
                    # filler selection requires every rank to request the same keys.
                    distribute_backend_load=self.is_mla and self.cp_world_size == 1,
                    event_handle=event_handle,
                )
                self.load_tasks[layer_id][request_id] = task
                submitted = True
            except Exception as e:
                logger.error(
                    f"request {request_id} submit load task for layer {layer_id} "
                    f"error. {type(e).__name__}: {e}"
                )
                self._record_load_error(
                    "connector_load_submit_errors_total",
                    metadata.request_meta[request_id].load_block_ids[1]
                    + metadata.request_meta[request_id].dump_block_ids[1],
                )
                self._failure_req_ids.add(request_id)
                self._connector_worker_meta.mark_failed(request_id)
        if submitted:
            self._layerwise_load_start_by_layer[layer_id] = load_start

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        if self._layerwise_load_event_handle or self.load_tasks:
            self._release_layerwise_load_event(drain_loads=True)
        super().bind_connector_metadata(connector_metadata)
        # vLLM may defer start_load_kv until after forward on steps without
        # synchronous loads. Reset batch state before any attention hooks run.
        if self._dumped_layer_ids:
            self._dumped_layer_ids.clear()
        if self.load_tasks:
            self.load_tasks.clear()
        if self.request_data:
            self.request_data.clear()
        self.need_load = False
        if self._layerwise_load_start_by_layer:
            self._layerwise_load_start_by_layer.clear()
        self._layerwise_layer_load_duration_sum_ms = 0.0
        self._layerwise_layer_load_wait_duration_sum_ms = 0.0
        self._layerwise_load_bytes = 0
        self._layerwise_save_bytes = 0
        self.dump_total_ptrs = None
        self._step_dump_plan = None

    def clear_connector_metadata(self) -> None:
        self._release_layerwise_load_event(drain_loads=True)
        super().clear_connector_metadata()

    def shutdown(self) -> None:
        self._release_layerwise_load_event(drain_loads=True)
        super().shutdown()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        metadata = self._get_connector_metadata()
        if not metadata.request_meta:
            return
        first_layer_load_start = time.perf_counter()
        for request_id, request in metadata.request_meta.items():
            if len(request.load_block_ids[0]) == 0:
                continue

            self.need_load = True
            ucm_block_ids = list(request.load_block_ids[0])
            vllm_block_ids = list(request.load_block_ids[1])
            store_block_ids = ucm_block_ids
            if self.tp_rank % self.tp_size != 0 and not self.is_mla:
                store_block_ids = [
                    self.request_hasher(block_id) for block_id in ucm_block_ids
                ]
            total_ptrs = self.kv_cache_layout.extract_block_addrs(
                vllm_block_ids, layer_first=True
            )
            self.request_data.append(
                (request_id, ucm_block_ids, store_block_ids, total_ptrs)
            )

        if self.need_load:
            if self._layerwise_load_event_handle:
                self._release_layerwise_load_event(drain_loads=True)
            # Unconditionally fence the first layer's H2D load behind prior
            # compute-stream work (block zeroing, in-place KV writes, and
            # cross-step reused blocks under --async-scheduling).
            self._layerwise_load_event_handle = self._get_event_handle()
            self._submit_request_load_tasks_for_layer(
                self.first_layer_id,
                0,
                metadata,
                first_layer_load_start,
            )
            if (
                not self.load_tasks.get(self.first_layer_id)
                and self._layerwise_load_event_handle
            ):
                self._release_layerwise_load_event()

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._connector_metadata:
            return
        if not self.need_load:
            return
        metadata = self._get_connector_metadata()
        current_layer_id = self.layer_name_to_id[layer_name]

        # Pop before wait so MTP / rollback paths that revisit the same layer_name
        # do not call store.wait() again on already-completed handles.
        layer_tasks = self.load_tasks.pop(current_layer_id, {})
        if not layer_tasks:
            # A repeated hook must not resubmit and replace next-layer tasks.
            return
        wait_start = time.perf_counter()
        for request_id, task in layer_tasks.items():
            try:
                self._rank_consistency.wait_load(task)
            except Exception as e:
                logger.error(
                    f"request {request_id} wait {layer_name} load failed. {type(e).__name__}: {e}"
                )
                self._record_load_error(
                    "connector_load_wait_errors_total",
                    metadata.request_meta[request_id].load_block_ids[1]
                    + metadata.request_meta[request_id].dump_block_ids[1],
                )
                self._connector_worker_meta.mark_failed(request_id)
                self._failure_req_ids.add(request_id)
            else:
                self._layerwise_load_bytes += (
                    len(metadata.request_meta[request_id].load_block_ids[0])
                    * self.kv_cache_layout.shard_size
                )

        # All first-layer tasks have finished waiting (so MRV2 zeroing ordered
        # before the event has completed and no task still references the handle).
        if self._layerwise_load_event_handle:
            self._release_layerwise_load_event()

        wait_end = time.perf_counter()
        self._layerwise_layer_load_wait_duration_sum_ms += self._non_negative_ms(
            (wait_end - wait_start) * 1000
        )
        load_duration_recorded = self._record_layerwise_load_duration(
            current_layer_id, wait_end
        )

        next_layer_id = current_layer_id + 1
        has_next = next_layer_id in self.layer_ids
        if has_next:
            next_local_row = next_layer_id - self.first_layer_id
            self._submit_request_load_tasks_for_layer(
                next_layer_id, next_local_row, metadata
            )
        elif load_duration_recorded:
            duration_sum_ms = self._layerwise_layer_load_duration_sum_ms
            wait_duration_sum_ms = self._layerwise_layer_load_wait_duration_sum_ms
            ucmmetrics.update_stats(
                {
                    "layerwise_batch_load_duration_sum_ms": duration_sum_ms,
                    "layerwise_batch_load_wait_duration_sum_ms": wait_duration_sum_ms,
                    "load_bytes_total": self._layerwise_load_bytes,
                }
            )
            self._layerwise_layer_load_duration_sum_ms = 0.0
            self._layerwise_layer_load_wait_duration_sum_ms = 0.0
            self._layerwise_load_bytes = 0

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        if not self._connector_metadata:
            return
        metadata = self._get_connector_metadata()
        if not metadata.request_meta:
            return

        layer_id = self.layer_name_to_id[layer_name]
        if layer_id in self._dumped_layer_ids:
            logger.debug(
                f"Skip duplicate layerwise dump in the same batch: "
                f"layer_name={layer_name}, layer_id={layer_id}"
            )
            return

        plan = self._get_step_dump_plan(metadata)
        if plan:
            (
                total_ucm_block_ids,
                total_vllm_block_ids,
                dump_request_ids,
                block_ids_by_request,
            ) = plan
            submitted = self._submit_layerwise_dump_task(
                layer_id,
                total_ucm_block_ids,
                total_vllm_block_ids,
                dump_request_ids,
                block_ids_by_request,
            )
            if submitted:
                self._dumped_layer_ids.add(layer_id)

    def _dspark_draft_layers(self) -> dict[int, str]:
        speculative = getattr(self._vllm_config, "speculative_config", None)
        if getattr(speculative, "method", None) != "dspark" or not isinstance(
            self.kv_cache_layout, MiniMaxM3KVCacheLayout
        ):
            return {}
        target_layers = self.kv_cache_layout.num_hidden_layers
        return {
            layer_id: name
            for name, layer_id in self.layer_name_to_id.items()
            if layer_id >= target_layers
        }

    def finish_forward(self) -> None:
        super().finish_forward()
        # Draft context KV updates bypass attention hooks. Complete their loads
        # before the drafter consumes the restored prefix.
        for layer_id, name in sorted(self._dspark_draft_layers().items()):
            if self.load_tasks.get(layer_id):
                self.wait_for_layer_load(name)

    def _flush_undumped_layers(
        self,
        plan: tuple[list[bytes], list[int], set[str], dict[str, set[bytes]]],
        *,
        mark_dumped: bool,
    ) -> None:
        """Submit all undumped layers for ``plan`` using one shared stream event."""
        total_ucm, total_vllm, dump_reqs, req_blocks = plan
        undumped_layer_ids = sorted(
            {
                layer_id
                for layer_id in self.layer_name_to_id.values()
                if layer_id not in self._dumped_layer_ids
            }
        )
        if not undumped_layer_ids:
            return
        # Share one stream event across all catch-up layers (decode-only
        # graph replay or scoped final-dump flush on defer_finalize).
        shared_event = self._get_event_handle()
        event_refs = None
        if shared_event:
            event_refs = getattr(self, "_dump_event_refs", None)
            if event_refs is None:
                event_refs = self._dump_event_refs = {}
            event_refs[shared_event] = event_refs.get(shared_event, 0) + 1
        self._shared_dump_event_handle = shared_event
        try:
            for layer_id in undumped_layer_ids:
                submitted = self._submit_layerwise_dump_task(
                    layer_id,
                    total_ucm,
                    total_vllm,
                    dump_reqs,
                    req_blocks,
                )
                if mark_dumped and submitted:
                    self._dumped_layer_ids.add(layer_id)
        finally:
            self._shared_dump_event_handle = None
            if shared_event and event_refs is not None:
                remaining = event_refs.get(shared_event, 1) - 1
                if remaining > 0:
                    event_refs[shared_event] = remaining
                else:
                    event_refs.pop(shared_event, None)
                    if getattr(self, "device", None) is not None:
                        self.device.destroy_event_handle(shared_event)

    def _flush_finished_req_dumps(
        self,
        metadata: "UCMConnectorMetadata",
        target_req_ids: set[str],
    ) -> None:
        """Flush undumped layers only for already-finished requests.

        Leaves ``_wait_for_save_called`` False and ``_dumped_layer_ids``
        unchanged so active requests still run their own ``save_kv_layer``
        hooks (e.g. MTP layers during ``speculator.propose()``).
        """
        self._flushed_final_dump_req_ids.update(target_req_ids)
        self._async_dump_req_ids.update(target_req_ids)
        # Force active requests to rebuild their dump plan/ptrs without target_req_ids.
        self._step_dump_plan = None
        self.dump_total_ptrs = None
        flush_start_ms = time.perf_counter() * 1000
        plan = self._get_step_dump_plan(metadata, target_req_ids=target_req_ids)
        if plan:
            try:
                self._flush_undumped_layers(plan, mark_dumped=False)
            finally:
                self.dump_total_ptrs = None
        for pending_dump_task in self._pending_dump_tasks:
            if (
                pending_dump_task.wait_for_save_start_ms <= 0
                and pending_dump_task.request_ids & target_req_ids
            ):
                pending_dump_task.wait_for_save_start_ms = flush_start_ms
        if self._layerwise_save_bytes > 0:
            ucmmetrics.update_stats({"save_bytes_total": self._layerwise_save_bytes})
            self._layerwise_save_bytes = 0

    def wait_for_save(self) -> None:
        self._wait_for_save_called = True
        metadata = self._get_connector_metadata() if self._connector_metadata else None
        has_request_meta = bool(metadata and metadata.request_meta)
        if (
            not has_request_meta
            and not self._pending_dump_tasks
            and self._layerwise_save_bytes == 0
            and self.dump_total_ptrs is None
        ):
            return
        if self.use_decode_offload and has_request_meta:
            plan = self._get_step_dump_plan(metadata)
            if plan:
                self._flush_undumped_layers(plan, mark_dumped=True)
        elif has_request_meta:
            # ModelRunner V2 defers final saves until after DSpark has populated its
            # context KV. These layers have no save_kv_layer attention hooks.
            for layer_id, name in sorted(self._dspark_draft_layers().items()):
                if layer_id not in self._dumped_layer_ids:
                    self.save_kv_layer(name, None, None)

        if self._pending_dump_tasks:
            wait_for_save_start_ms = time.perf_counter() * 1000
            for pending_dump_task in self._pending_dump_tasks:
                if pending_dump_task.wait_for_save_start_ms <= 0:
                    pending_dump_task.wait_for_save_start_ms = wait_for_save_start_ms
            self._poll_pending_dump_tasks()
        if self._layerwise_save_bytes > 0:
            ucmmetrics.update_stats({"save_bytes_total": self._layerwise_save_bytes})
            self._layerwise_save_bytes = 0
        if has_request_meta:
            # Mirror the scheduler's completion tracking even when a load failed.
            # _get_step_dump_plan skips failed writes; get_finished still drains
            # any earlier layer writes before acknowledging the request.
            if self._flushed_final_dump_req_ids:
                self._track_async_dump_requests(
                    {
                        req_id: req
                        for req_id, req in metadata.request_meta.items()
                        if req_id not in self._flushed_final_dump_req_ids
                    }
                )
            else:
                self._track_async_dump_requests(metadata.request_meta)

        self.dump_total_ptrs = None


@dataclass(frozen=True)
class CPTopology:
    """Map the TP/PCP worker grid to KV content and replica coordinates.

    DCP partitions sequence KV within this grid; PCP is not an additional
    sequence partition axis. Non-MLA KV also has head partitions, whereas
    MLA latent KV is shared by TP replicas. For every key, exactly one writer
    is selected per (head partition, DCP content partition), consistently
    across all layers. PP stage isolation is handled by the connector.
    """

    tp_size: int
    pcp_size: int
    dcp_size: int
    is_mla: bool

    def __post_init__(self):
        if min(self.tp_size, self.pcp_size, self.dcp_size) < 1:
            raise ValueError(
                f"TP, PCP and DCP must be positive; got "
                f"TP={self.tp_size}, PCP={self.pcp_size}, DCP={self.dcp_size}"
            )
        if self.pcp_size == 1:
            valid = self.tp_size % self.dcp_size == 0
        else:
            valid = self.dcp_size in (1, self.pcp_size, self.tp_size * self.pcp_size)
        if not valid:
            rule = (
                f"DCP must divide TP={self.tp_size} when PCP=1"
                if self.pcp_size == 1
                else f"DCP must be one of {sorted({1, self.pcp_size, self.tp_size * self.pcp_size})}"
            )
            raise ValueError(
                f"Unsupported UCM topology: TP={self.tp_size}, "
                f"PCP={self.pcp_size}, DCP={self.dcp_size}; {rule}"
            )

    @property
    def head_partition_count(self):
        if self.is_mla:
            return 1
        if self.pcp_size == 1:
            return self.tp_size // self.dcp_size
        if self.dcp_size == self.tp_size * self.pcp_size:
            return 1
        return self.tp_size

    def head_partition(self, tp_rank):
        if not 0 <= tp_rank < self.tp_size:
            raise ValueError("TP rank outside TP group")
        if self.is_mla or self.head_partition_count == 1:
            return 0
        if self.pcp_size == 1:
            return tp_rank // self.dcp_size
        return tp_rank

    def dump_replica(self, tp_rank: int, pcp_rank: int) -> tuple[int, int]:
        """Return replica index/count for identical (head, DCP) cache content."""
        if not 0 <= tp_rank < self.tp_size or not 0 <= pcp_rank < self.pcp_size:
            raise ValueError("Dump replica coordinates outside TP/PCP grid")
        if self.dcp_size == 1:
            # Without sequence partitioning, MLA replicates across the whole
            # grid; non-MLA replicates only across PCP for each head key.
            if self.is_mla:
                return pcp_rank * self.tp_size + tp_rank, self.tp_size * self.pcp_size
            return pcp_rank, self.pcp_size
        if self.is_mla:
            if self.pcp_size == 1:
                # Each TP/DCP group repeats the same latent DCP content.
                return tp_rank // self.dcp_size, self.tp_size // self.dcp_size
            if self.dcp_size == self.pcp_size:
                # PCP supplies the DCP coordinate; TP repeats latent content.
                return tp_rank, self.tp_size
        # Full-grid DCP has no replicas. Non-MLA head partitions already
        # have separate keys, so they must never be deduplicated together.
        return 0, 1

    def owns_dump_key(self, key: bytes, tp_rank: int, pcp_rank: int) -> bool:
        replica, count = self.dump_replica(tp_rank, pcp_rank)
        return int.from_bytes(key, "big") % count == replica

    def local_keys(self, keys, dcp_rank, physical_blocks):
        if not 0 <= dcp_rank < self.dcp_size:
            raise ValueError("DCP rank outside DCP group")
        if len(keys) != len(physical_blocks) * self.dcp_size:
            raise ValueError(
                "UCM CP metadata must contain DCP keys per physical block: "
                f"keys={len(keys)}, blocks={len(physical_blocks)}, DCP={self.dcp_size}"
            )
        return keys[dcp_rank :: self.dcp_size]


class UCMCPConnector(UCMLayerWiseConnector):
    _defer_scheduler_store = True

    @classmethod
    def _supports_decode_offload(cls) -> bool:
        return cls is UCMCPConnector

    @staticmethod
    def _consistency_manager_enabled(launch_config: dict, is_mla: bool) -> bool:
        if launch_config.get("use_consistency_manager", False):
            raise ValueError(
                "Rank consistency manager is not supported by UCMCPConnector."
            )
        return False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self.use_layerwise = self.launch_config.get("use_layerwise", True)

        try:
            from vllm.distributed import get_dcp_group, get_pcp_group
        except ImportError as e:
            raise ImportError(
                "Please check if the current vLLM version supports DCP and PCP features."
            ) from e

        try:
            self.pcp_world_size = get_pcp_group().world_size
            self.pcp_rank = (
                get_pcp_group().rank_in_group if self.pcp_world_size > 1 else 0
            )
            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0
            self.pcp_world_size = 1
            self.pcp_rank = 0
        import copy

        parallel = vllm_config.parallel_config
        self.cp_topology = CPTopology(
            parallel.tensor_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
            self.is_mla,
        )
        self.cp_world_size = self.cp_topology.dcp_size
        self.current_rank = self.dcp_rank
        if role == KVConnectorRole.WORKER and (
            self.dcp_world_size != self.cp_world_size
            or self.pcp_world_size != self.cp_topology.pcp_size
        ):
            raise ValueError("UCM CP configuration disagrees with initialized groups")
        if self.cp_topology.pcp_size > 1 and self.cp_world_size > 1:
            interleave = getattr(parallel, "cp_kv_cache_interleave_size", 1)
            if interleave != vllm_config.cache_config.block_size:
                raise ValueError(
                    "UCM PCP+DCP requires cp_kv_cache_interleave_size=block_size"
                )
        logger.info(
            f"pcp_world_size: {self.pcp_world_size}, pcp_rank: {self.pcp_rank}, dcp_world_size: {self.dcp_world_size}, dcp_rank: {self.dcp_rank}"
        )

        # Preserve physical TP coordinates before replacing tp_rank with
        # the hash namespace (MLA namespaces collapse to zero).
        self._dump_tp_rank = self.tp_rank % self.tp_size
        self.tp_rank = self.cp_topology.head_partition(self.tp_rank % self.tp_size)
        # Hash a private config view: DCP spanning PCP is not TP // DCP.
        hash_config = copy.copy(vllm_config)
        hash_config.parallel_config = copy.copy(parallel)
        if not self.is_mla:
            hash_config.parallel_config.tensor_parallel_size = (
                self.cp_topology.head_partition_count
            )

        if role == KVConnectorRole.SCHEDULER:
            self.request_hasher = RequestHasher(build_kv_hash_meta(hash_config, 0))
            self._other_rank_hashers = self._make_other_rank_hashers(hash_config)
            self._seed = self.request_hasher.seed
            # PP stores need worker layer geometry; create them at handshake.
            if not self._is_pp:
                self.store = self._create_store(None)
        else:
            self.request_hasher = RequestHasher(
                build_kv_hash_meta(hash_config, self.tp_rank)
            )
        self._logical_block_hashes: dict[str, list[bytes]] = {}
        self.block_size *= self.cp_world_size
        self._bind_request_block_hasher()
        logger.info("Init UCMCPConnector.")

    def _bind_request_block_hasher(self) -> None:
        if self.cp_world_size == 1:
            return super()._bind_request_block_hasher()
        if self._role != KVConnectorRole.SCHEDULER:
            return
        # Replicated indexer data covers the whole logical block. Every shard
        # key must depend on all its tokens, including later DCP partitions.
        logical_hasher = self.request_hasher.make_request_block_hasher(
            self.block_size,
            self._seed,
            cache_size=getattr(self, "block_hash_cache_size", 0),
        )
        shard_count = self.cp_world_size
        hasher = self.request_hasher
        logical_cache = self._logical_block_hashes = {}

        def hash_request(
            request: "Request",
            prev_block_hashes: Optional[list[bytes]] = None,
        ) -> list[bytes]:
            req_id = getattr(request, "request_id", None)
            prev_logical = None
            if prev_block_hashes is not None and req_id is not None:
                cached = logical_cache.get(req_id)
                if cached is not None and len(cached) * shard_count == len(
                    prev_block_hashes
                ):
                    prev_logical = cached
            if prev_logical is None:
                new_logical = logical_hasher(request)
                if req_id is not None:
                    logical_cache[req_id] = list(new_logical)
                if prev_block_hashes:
                    new_logical = new_logical[len(prev_block_hashes) // shard_count :]
            else:
                new_logical = logical_hasher(request, prev_logical)
                prev_logical.extend(new_logical)
            return [
                hasher(("dcp_shard_v1", logical_hash, shard))
                for logical_hash in new_logical
                for shard in range(shard_count)
            ]

        self.request_block_hasher = hash_request

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = super().build_connector_meta(scheduler_output)
        for request_id in scheduler_output.finished_req_ids:
            self._logical_block_hashes.pop(request_id, None)
        return meta

    def update_connector_output(self, connector_output: KVConnectorOutput):
        super().update_connector_output(connector_output)
        for request_id in list(self._logical_block_hashes):
            if request_id not in self.requests_meta:
                self._logical_block_hashes.pop(request_id, None)

    def _get_mla_dump_slice(self, dump_block_start: int = 0) -> slice:
        # DCP keys have already been mapped locally. Deduplicate whole
        # objects across identical replicas below, not TP-position slices.
        return slice(None)

    def _get_rank_dump_blocks(self, request):
        keys, blocks = super()._get_rank_dump_blocks(request)
        if len(keys) != len(blocks):
            raise ValueError(
                "UCM CP dump keys and physical blocks must have equal lengths"
            )
        selected = [
            (key, block)
            for key, block in zip(keys, blocks)
            if self.cp_topology.owns_dump_key(key, self._dump_tp_rank, self.pcp_rank)
        ]
        # Key-based ownership is stable across layers, batches and block-ID
        # allocation. Every shard reaches the same process-local tracker.
        return ([key for key, _ in selected], [block for _, block in selected])

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        import copy

        # Metadata may be reused by workers/steps. Never slice shared plans in-place.
        connector_metadata = copy.copy(connector_metadata)
        connector_metadata.request_meta = {
            request_id: copy.copy(request)
            for request_id, request in connector_metadata.request_meta.items()
        }
        # PCP contributes compute replicas, not another sequence shard axis.
        for _, request in connector_metadata.request_meta.items():
            if len(request.load_block_ids[0]) > 0:
                ucm_block_ids, vllm_block_ids = request.load_block_ids
                ucm_block_ids = self.cp_topology.local_keys(
                    ucm_block_ids, self.current_rank, vllm_block_ids
                )
                request.load_block_ids = (ucm_block_ids, vllm_block_ids)

            if len(request.dump_block_ids[0]) > 0:
                ucm_block_ids, vllm_block_ids = request.dump_block_ids
                ucm_block_ids = self.cp_topology.local_keys(
                    ucm_block_ids, self.current_rank, vllm_block_ids
                )
                request.dump_block_ids = (ucm_block_ids, vllm_block_ids)
        super().bind_connector_metadata(connector_metadata)

    def _expand_dump_keys_for_all_ranks(
        self,
        dump_keys: list[bytes],
        dump_full_attn_count: int = 0,
        dump_group_ids: Optional[list[int]] = None,
    ) -> list[tuple[str, bytes]]:
        if not dump_keys:
            return []
        dcp_size = int(getattr(self, "cp_world_size", 1) or 1)
        if getattr(self, "is_mla", False) and dcp_size == 1:
            return [("shared", key) for key in dump_keys]
        # CP Scheduler lookup queries every head partition, so mask those keys.
        expanded = [("0", key) for key in dump_keys]
        for rank, hasher in enumerate(
            getattr(self, "_other_rank_hashers", []), start=1
        ):
            expanded.extend((str(rank), hasher(key)) for key in dump_keys)
        return expanded

    def _lookup_one_stage(self, store, block_ids: list[bytes]) -> int:
        # A hit must exist for every head partition, not just rank zero.
        hit = super()._lookup_one_stage(store, block_ids)
        for hasher in self._other_rank_hashers:
            if hit < 0:
                break
            hashed_keys = [hasher(key) for key in block_ids[: hit + 1]]
            hit = min(
                hit,
                self._rank_consistency.lookup_on_prefix(store, hashed_keys),
            )
        return hit

    def start_load_kv(self, forward_context, **kwargs):
        if self.use_layerwise:
            super().start_load_kv(forward_context, **kwargs)
        else:
            super(UCMLayerWiseConnector, self).start_load_kv(forward_context, **kwargs)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.use_layerwise:
            super().wait_for_layer_load(layer_name)
        else:
            pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self.use_layerwise:
            super().save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)
        else:
            pass

    def _flush_finished_req_dumps(self, metadata, target_req_ids):
        if self.use_layerwise:
            super()._flush_finished_req_dumps(metadata, target_req_ids)
        else:
            super(UCMLayerWiseConnector, self)._flush_finished_req_dumps(
                metadata, target_req_ids
            )

    def wait_for_save(self):
        if self.use_layerwise:
            super().wait_for_save()
        else:
            super(UCMLayerWiseConnector, self).wait_for_save()


class UCMPDConnector(UCMDirectConnector):
    """
    This Connector means overlap (especially for Decode Instance):
    step (req0,1,2) forward -> step (req0,1,2,3) forward
    load req3               -> load req4
    """

    # This placeholder connector's lookup/finished entry points are not
    # implemented, so online runtime mode control does not apply to it.
    supports_runtime_mode_control = False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        raise NotImplementedError

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """
        raise NotImplementedError


class UCMMockConnector(UCMDirectConnector):
    """
    This Connector can control hit ratio, for example: if your hit ratio is 100%,
    you can set "hit_ratio" by config or env_vars, then get_num_new_matched_tokens()
    will reduce hit_tokens under the hit_ratio you set.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self._hit_ratio = float(self.launch_config["hit_ratio"])
        logger.info(f"hit_ratio: {self._hit_ratio}")

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        hit_tokens, load_async = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        expect_hit_tokens = int(self._hit_ratio * request.num_prompt_tokens)
        if hit_tokens <= expect_hit_tokens:
            return hit_tokens, load_async
        expect_hit_block_num = max(0, expect_hit_tokens // self.block_size)
        request_meta = self.requests_meta[request.request_id]
        request_meta.total_hit_block_num = (
            request_meta.hbm_hit_block_num + expect_hit_block_num
        )
        request_meta.token_processed = (
            request_meta.total_hit_block_num * self.block_size
        )

        logger.info(
            "Hijacked By MockConnector,"
            f"request_id: {request.request_id}, "
            f"total_blocks_num: {len(request_meta.ucm_block_ids)}, "
            f"hit hbm: {request_meta.hbm_hit_block_num}, "
            f"hit external: {request_meta.total_hit_block_num - request_meta.hbm_hit_block_num}"
        )

        return (
            expect_hit_block_num * self.block_size,
            self.use_prefetch and expect_hit_block_num > 0,
        )


class UCMLiteConnector(KVConnectorBase_V1):
    def __init__(
        self,
        vllm_config,
        role,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        self.block_size = vllm_config.cache_config.block_size
        self.hash_block_size = self.block_size
        self.trace_hash_block_size = max(512, self.hash_block_size)
        self.requests_meta: dict[str, RequestMeta] = {}
        self.total_block_nums = 0

        self.request_hasher = RequestHasher(build_kv_hash_meta(vllm_config, 0))
        self._seed = self.request_hasher.seed
        self.request_block_hasher = self.request_hasher.make_request_block_hasher(
            self.hash_block_size, self._seed
        )

        super().__init__(vllm_config, role, kv_cache_config)

        if type(self) is not UCMLiteConnector:
            return

        is_mla = getattr(vllm_config.model_config, "is_deepseek_mla", False)
        hbm_data_size = self._compute_block_data_size(vllm_config)
        logger.info(
            f"UCMTraceMeta: type=standard, "
            f"is_mla={is_mla}, "
            f"vllm_hash_block_size={self.hash_block_size}, "
            f"trace_hash_block_size={self.trace_hash_block_size}, "
            f"hbm_block_data_size={hbm_data_size}"
        )
        logger.info("Init UCMLiteConnector.")

    @staticmethod
    def _compute_block_data_size(vllm_config) -> int:
        """Compute hbm_block_data_size from model config (standard models)."""
        mc = vllm_config.model_config
        hf = mc.hf_text_config
        bs = vllm_config.cache_config.block_size
        num_layers = getattr(hf, "num_hidden_layers", 0)
        dtype_map = {"bfloat16": 2, "float16": 2, "float32": 4, "int8": 1}
        dt = dtype_map.get(getattr(mc, "dtype", "bfloat16"), 2)

        kv_lora = getattr(hf, "kv_lora_rank", None)
        qk_rope = getattr(hf, "qk_rope_head_dim", None)
        index_hd = getattr(hf, "index_head_dim", None)

        if kv_lora and qk_rope and index_hd:
            per_tok = (kv_lora + qk_rope + index_hd) * dt
        elif kv_lora and qk_rope:
            per_tok = (kv_lora + qk_rope) * dt
        else:
            kv_heads = getattr(
                hf, "num_key_value_heads", getattr(hf, "num_attention_heads", 0)
            )
            tp = vllm_config.parallel_config.tensor_parallel_size
            head_dim = getattr(hf, "head_dim", 0) or (
                getattr(hf, "hidden_size", 0)
                // max(getattr(hf, "num_attention_heads", 1), 1)
            )
            per_tok = 2 * head_dim * (kv_heads // tp) * dt

        return num_layers * bs * per_tok

    def get_block_size(self) -> int:
        return self.block_size

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        req_blocks_num = len(request.all_token_ids) // self.trace_hash_block_size
        if req_blocks_num < 1:
            return 0, False
        if request.request_id not in self.requests_meta:
            hash_start = time.perf_counter()
            ucm_block_ids = self.generate_hash(
                self.trace_hash_block_size, request.all_token_ids, self._seed
            )
            hash_end = time.perf_counter()
            hash_time_ms = (hash_end - hash_start) * 1000.0

            print_start = time.perf_counter()
            hex_ucm_block_ids = [b.hex() for b in ucm_block_ids]
            logger.info(
                f"UCMTrace: timestamp: {time.perf_counter()}, "
                f"request_id: {request.request_id}, "
                f"input_length: {request.num_tokens}, "
                f"output_length: {request.max_tokens}, "
                f"block_hashes: {hex_ucm_block_ids}"
            )
            print_time_ms = (time.perf_counter() - print_start) * 1000.0
            logger.info(
                f"request_id: {request.request_id}, "
                f"hash_time_ms: {hash_time_ms:.3f}, "
                f"print_time_ms: {print_time_ms:.3f}"
            )

            # store minimal RequestMeta for scheduler bookkeeping
            self.requests_meta[request.request_id] = RequestMeta(
                ucm_block_ids=ucm_block_ids,
                hbm_hit_block_num=0,
                total_hit_block_num=0,
                num_token_ids=len(request.all_token_ids),
                token_processed=0,
            )

            self.total_block_nums += req_blocks_num

        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        pass

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        for request_id in scheduler_output.finished_req_ids:
            self.requests_meta.pop(request_id, None)
        return UCMConnectorMetadata()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        self.requests_meta.pop(request.request_id, None)
        return False, None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self):
        pass


class UCMConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        from ucm.integration.vllm.inference_duration_monitor_connector import (
            inference_duration_monitor_enabled,
        )

        return inference_duration_monitor_enabled(extra_config)

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        """UCM keys the trailing block by the drafter's lookahead tokens too."""
        return True

    @staticmethod
    def _validate_recompute(
        vllm_config, kv_cache_config, *, load_async=False, request_level=False
    ):
        if (
            getattr(vllm_config.kv_transfer_config, "kv_load_failure_policy", "fail")
            != "recompute"
        ):
            return
        if not load_async:
            raise RuntimeError(
                "kv_load_failure_policy='recompute' requires async KV loading "
                "(set use_prefetch=true). "
                "Use kv_load_failure_policy='fail' for LayerWise, Lite or monitor mode."
            )

        # Block IDs alone cannot identify failed requests across KV groups.
        groups = getattr(kv_cache_config, "kv_cache_groups", None)
        if (
            groups
            and len(groups) > 1
            and not (
                request_level
                and "failed_recving"
                in getattr(KVConnectorTransferResults, "__dataclass_fields__", {})
            )
        ):
            raise RuntimeError(
                "Multi-group KV cache recompute requires FAWA or HLA Direct "
                "with request-level failed_recving support. "
                "Use the default kv_load_failure_policy='fail'."
            )

    def _warn_ignored_transfer_options(self, family: str) -> None:
        """Warn when Lite/monitor paths bypass the shared admission checks.

        Lite and monitor connectors do not run ``UCMDirectConnector.__init__``
        and have a fixed whole-block mode, so both transfer options are
        unsupported there.
        """
        launch_config = self.launch_config or {}
        if launch_config.get("use_layerwise"):
            logger.warning(
                "Layerwise transfer is not supported by %s; "
                "ignoring use_layerwise=true.",
                family,
            )
        if launch_config.get("use_prefetch"):
            logger.warning(
                "use_prefetch is not supported by %s; ignoring use_prefetch=true.",
                family,
            )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        # vLLM 0.34+ resolves the drafter's hash lookahead from this connector's
        # capability, so bind it before any inner connector builds its hashers.
        RequestHasher.configure(getattr(vllm_config, "num_hash_lookahead_tokens", 0))
        enable_ucm_patch = os.getenv("ENABLE_UCM_PATCH")
        vllm_cpu_affinity = os.getenv("VLLM_CPU_AFFINITY")
        if enable_ucm_patch is None or vllm_cpu_affinity is None:
            logger.warning(
                f"[UCM ENV CHECK] ENABLE_UCM_PATCH={enable_ucm_patch!r}, "
                f"VLLM_CPU_AFFINITY={vllm_cpu_affinity!r}, "
                f"device_type={getattr(current_platform, 'device_type', None)!r}, "
                f"role={role}, pid={os.getpid()}"
            )
        self.connector: KVConnectorBase_V1
        ucm_config = Config(vllm_config.kv_transfer_config)
        self.engine_id = vllm_config.kv_transfer_config.engine_id.rsplit("_dp", 1)[0]
        self.launch_config = ucm_config.get_config()
        self._worker_rank = (
            get_world_group().rank
            if role == KVConnectorRole.WORKER
            else "scheduler" if role == KVConnectorRole.SCHEDULER else None
        )
        if role == KVConnectorRole.WORKER and self._worker_rank == 0:
            logger.info(f"UCM worker rank 0 KV cache config: {kv_cache_config!r}")
        self._setup_ucm_metrics(vllm_config, role)
        logger.info(f"self.launch_config: {self.launch_config}")

        from ucm.integration.vllm.kv_cache_compat import connector_cache_config

        kv_cache_config = connector_cache_config(kv_cache_config)
        use_lite = (
            self.launch_config.get("use_lite", False)
            if self.launch_config is not None
            else False
        )

        if use_lite:
            # Lite connectors still need the aligned mamba groups.
            _reject_unsupported_prefix_cache_config(vllm_config, kv_cache_config)
            self._validate_recompute(vllm_config, kv_cache_config)
            from ucm.integration.vllm.hla_connector import (
                UCMHLALiteConnector,
                UCMHybridLinearAttentionConnector,
            )
            from ucm.integration.vllm.hma_connector import (
                UCMFAWAConnector,
                UCMFAWALiteConnector,
            )

            if UCMFAWAConnector.can_handle_kv_cache_config(kv_cache_config):
                self.connector = UCMFAWALiteConnector(
                    vllm_config, role, kv_cache_config
                )
            elif UCMHybridLinearAttentionConnector.supports_kv_cache_layout(
                kv_cache_config
            ):
                self.connector = UCMHLALiteConnector(vllm_config, role, kv_cache_config)
            else:
                self.connector = UCMLiteConnector(vllm_config, role, kv_cache_config)
            self._warn_ignored_transfer_options("Lite connectors")
            self._setup_runtime_mode_control(role)
            return

        use_inference_duration_monitor = (
            self.launch_config.get("use_inference_duration_monitor", False)
            if self.launch_config is not None
            else False
        )
        if use_inference_duration_monitor:
            self._validate_recompute(vllm_config, kv_cache_config)
            from ucm.integration.vllm.inference_duration_monitor_connector import (
                UCMInferenceDurationMonitorConnector,
            )

            self.connector = UCMInferenceDurationMonitorConnector(
                vllm_config, role, kv_cache_config
            )
            self._warn_ignored_transfer_options("the inference duration monitor")
            self._setup_runtime_mode_control(role)
            return

        # The monitor branch above does no KV I/O and needs prefix caching off;
        # only the regular connectors below are guarded for mamba layouts.
        _reject_unsupported_prefix_cache_config(vllm_config, kv_cache_config)

        from ucm.integration.vllm.hla_connector import (
            UCMHybridLinearAttentionConnector,
            UCMHybridLinearAttentionLayerWiseConnector,
            uses_packed_hla_layout,
        )
        from ucm.integration.vllm.hma_connector import UCMFAWAConnector

        is_fawa = UCMFAWAConnector.can_handle_kv_cache_config(kv_cache_config)
        use_hybrid_linear_attention = False
        if not is_fawa:
            use_hybrid_linear_attention = (
                UCMHybridLinearAttentionConnector.supports_kv_cache_layout(
                    kv_cache_config
                )
            )

        if not use_hybrid_linear_attention:
            _apply_cuda_indexer_io_config(
                self.launch_config, kv_cache_config, vllm_config
            )
        vllm_config.kv_transfer_config.kv_connector_extra_config = self.launch_config

        use_layerwise = (
            self.launch_config.get("use_layerwise", True)
            if self.launch_config is not None
            else False
        )

        use_ratio_rate = (
            self.launch_config is not None and "hit_ratio" in self.launch_config
        )

        use_cp_parallel = (
            hasattr(self._vllm_config.parallel_config, "prefill_context_parallel_size")
            and hasattr(
                self._vllm_config.parallel_config, "decode_context_parallel_size"
            )
            and self._vllm_config.parallel_config.prefill_context_parallel_size
            * self._vllm_config.parallel_config.decode_context_parallel_size
            > 1
        )

        use_hybrid_linear_attention_layerwise = (
            use_hybrid_linear_attention
            and use_layerwise
            and self.launch_config.get("hybrid_linear_attention_layerwise", True)
        )
        if use_hybrid_linear_attention and uses_packed_hla_layout(kv_cache_config):
            if use_hybrid_linear_attention_layerwise:
                logger.warning("Packed block-first HLA uses whole-block transfers.")
                use_hybrid_linear_attention_layerwise = False
        if use_hybrid_linear_attention_layerwise:
            layerwise_fallback_log = UCMHybridLinearAttentionLayerWiseConnector.layerwise_engine_config_error(
                vllm_config
            )
            if layerwise_fallback_log:
                logger.warning(layerwise_fallback_log)
                use_hybrid_linear_attention_layerwise = False

        if is_fawa:
            connector_cls = UCMFAWAConnector
        elif use_ratio_rate:
            connector_cls = UCMMockConnector
        elif use_hybrid_linear_attention_layerwise:
            connector_cls = UCMHybridLinearAttentionLayerWiseConnector
        elif use_hybrid_linear_attention:
            connector_cls = UCMHybridLinearAttentionConnector
        elif use_cp_parallel:
            connector_cls = UCMCPConnector
        elif use_layerwise:
            connector_cls = UCMLayerWiseConnector
        else:
            connector_cls = UCMDirectConnector

        launch_config = self.launch_config or {}
        use_prefetch = UCMDirectConnector._resolve_use_prefetch(
            launch_config, connector_cls
        )

        self._validate_recompute(
            vllm_config,
            kv_cache_config,
            load_async=use_prefetch
            and (
                connector_cls
                in (
                    UCMDirectConnector,
                    UCMMockConnector,
                    UCMFAWAConnector,
                    UCMHybridLinearAttentionConnector,
                )
                or (connector_cls is UCMCPConnector and not use_layerwise)
            ),
            request_level=getattr(connector_cls, "supports_failed_recving", False),
        )
        self.connector = connector_cls(vllm_config, role, kv_cache_config)
        if launch_config.get("use_layerwise") and connector_cls in (
            UCMFAWAConnector,
            UCMMockConnector,
        ):
            logger.warning(
                "Layerwise transfer is not supported by %s; "
                "ignoring use_layerwise=true.",
                connector_cls.__name__,
            )
        if launch_config.get("use_prefetch") and getattr(
            self.connector, "use_layerwise", False
        ):
            logger.warning(
                "use_prefetch is not supported in layerwise mode; "
                "ignoring use_prefetch=true.",
            )

        # Bypass per-layer timing wrappers when the selected connector does not
        # implement layerwise hooks (avoids ~100 empty perf_counter + stats calls
        # per decode step on FAWA / Direct / CP / non-layerwise HLA).
        if (
            getattr(type(self.connector), "wait_for_layer_load", None)
            is UCMDirectConnector.wait_for_layer_load
        ):
            self.wait_for_layer_load = _noop_wait_for_layer_load  # type: ignore[method-assign]
        if (
            getattr(type(self.connector), "save_kv_layer", None)
            is UCMDirectConnector.save_kv_layer
        ):
            self.save_kv_layer = _noop_save_kv_layer  # type: ignore[method-assign]

        if (
            getattr(self.connector, "_is_kv_consumer", False)
            and getattr(self.connector, "use_decode_offload", False)
            and type(self.connector)
            in (
                UCMDirectConnector,
                UCMLayerWiseConnector,
                UCMCPConnector,
                UCMFAWAConnector,
            )
        ):
            validate_pd_peer_topology(vllm_config, self.connector._pd_role)

        self._setup_runtime_mode_control(role)

    def _setup_runtime_mode_control(self, role: KVConnectorRole) -> None:
        """Initialize the scheduler-side in-memory runtime mode switch.

        The switch lives in this process and is changed through the
        EngineCore utility RPC exposed by the HTTP API. Workers keep the
        normal metadata-driven behavior and do not need a switch.
        """
        self._runtime_mode_supported = bool(
            getattr(self.connector, "supports_runtime_mode_control", False)
        )
        self._runtime_mode = UCMRuntimeMode.ENABLED
        # Set when ``runtime_mode`` was present but invalid, so the state API
        # can distinguish "fell back to enabled" from "configured enabled".
        self._runtime_mode_config_error: Optional[str] = None
        self._runtime_mode_bypassed_request_ids: set[str] = set()
        if role != KVConnectorRole.SCHEDULER:
            return
        if not self._runtime_mode_supported:
            logger.warning(
                "Online runtime mode control is not supported by %s; "
                "the runtime switch will report supported=false.",
                type(self.connector).__name__,
            )
            return
        try:
            self._runtime_mode = resolve_runtime_mode_setting(self.launch_config)
        except ValueError as exc:
            self._runtime_mode_config_error = str(exc)
            logger.warning(
                "Invalid UCM runtime_mode configuration (%s); keeping UCM enabled.",
                exc,
            )
        self._report_runtime_mode_metric()

    def _report_runtime_mode_metric(self) -> None:
        ucmmetrics.update_stats(
            {"connector_runtime_mode": mode_gauge_value(self._runtime_mode)}
        )

    def _runtime_mode_dp_rank(self) -> Optional[int]:
        vllm_config = getattr(self, "_vllm_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        if parallel is None:
            return None
        try:
            return int(cache_dp_index(parallel))
        except (AttributeError, TypeError, ValueError):
            return None

    def get_runtime_mode_state(self) -> dict:
        """Return the scheduler-side runtime switch state for EngineCore RPC."""
        connector = getattr(self, "connector", None)
        mode = getattr(self, "_runtime_mode", UCMRuntimeMode.ENABLED)
        return {
            "engine_id": getattr(self, "engine_id", None),
            "dp_rank": self._runtime_mode_dp_rank(),
            "mode": mode.value,
            "enabled": mode is UCMRuntimeMode.ENABLED,
            "supported": bool(getattr(self, "_runtime_mode_supported", False)),
            "connector": type(connector).__name__ if connector is not None else None,
            "config_error": getattr(self, "_runtime_mode_config_error", None),
        }

    def set_runtime_mode(self, enabled: bool) -> dict:
        """Update the in-memory runtime mode and return the resulting state.

        This runs on the EngineCore scheduler thread (utility RPC handler) and
        has no ``await``, so the update is atomic there. Do not call it from
        another thread without adding synchronization.
        """
        if not isinstance(enabled, bool):
            raise ValueError("'enabled' must be a boolean")
        state = self.get_runtime_mode_state()
        if not state["supported"]:
            state.update(
                {
                    "applied": False,
                    "detail": "the UCM connector on this engine does not "
                    "support online runtime mode control",
                }
            )
            return state
        previous = self._runtime_mode
        new_mode = UCMRuntimeMode.ENABLED if enabled else UCMRuntimeMode.DISABLED
        changed = new_mode is not previous
        self._runtime_mode = new_mode
        if changed:
            logger.info(
                "UCM runtime mode switched %s -> %s", previous.name, new_mode.name
            )
            ucmmetrics.update_stats({"connector_runtime_mode_transitions_total": 1.0})
        self._report_runtime_mode_metric()
        state = self.get_runtime_mode_state()
        state.update(
            {
                "applied": True,
                "changed": changed,
                "previous_mode": previous.value,
            }
        )
        return state

    @property
    def requires_kv_delivery(self) -> bool:
        """UCM is a best-effort cache, not a P/D disaggregation producer.

        Returning False keeps drop_stale_output=False so preempted requests
        are protected by the stale-output guard in the scheduler, which
        prevents the deadlock under async_scheduling + defer_block_free
        where all running requests get preempted into deferred_frees and
        no non-empty batch is ever produced to drain them.
        """
        return False

    @_record_connector_interface_duration
    def get_block_size(self) -> int:
        return self.connector.get_block_size()

    def _setup_ucm_metrics(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        self._metrics_enabled = False
        self._vllm_metrics_enabled = False
        self._vllm_metric_definitions = []
        self._vllm_metric_defs_by_name = {}
        self._vllm_metric_dynamic_bases = []
        self._metrics_dispatcher = None
        self._stats_flush_interval_s = max(
            float(self.launch_config.get("metrics_flush_interval_s", 1.0)), 0.0
        )
        self._last_stats_flush_s: Optional[float] = None
        self._force_next_stats_flush = False

        metrics_config_path = self.launch_config.get("metrics_config_path", "")
        self.metrics_config = load_launch_metrics_config(self.launch_config)
        if self.metrics_config and (
            consumer_enabled(self.metrics_config, MULTIPROC_CONSUMER)
            or consumer_enabled(self.metrics_config, VLLM_CONNECTOR_CONSUMER)
        ):
            self._metrics_enabled = True
            setup_ucm_metrics(self.metrics_config)
            self._metrics_dispatcher = get_metrics_dispatcher(self.metrics_config)
        if (
            metrics_config_path
            and self.metrics_config
            and consumer_enabled(self.metrics_config, MULTIPROC_CONSUMER)
        ):
            worker_id = (
                f"{self.engine_id}_{get_world_group().rank}"
                if role == KVConnectorRole.WORKER
                else self.engine_id
            )
            self.stats_logger = PrometheusStatsLogger(
                vllm_config.model_config.served_model_name,
                worker_id,
                metrics_config_path,
            )
            logger.info(
                f"metrics_config_path: {metrics_config_path}, set worker_id: {worker_id}"
            )
        if self.metrics_config and consumer_enabled(
            self.metrics_config, VLLM_CONNECTOR_CONSUMER
        ):
            self._vllm_metric_definitions = get_vllm_connector_metric_definitions(
                self.metrics_config
            )
            self._vllm_metric_defs_by_name = {
                definition.name: definition
                for definition in self._vllm_metric_definitions
            }
            self._vllm_metric_dynamic_bases = dynamic_label_bases(
                self._vllm_metric_definitions
            )
            self._vllm_metrics_enabled = bool(self._vllm_metric_definitions)

    @_record_connector_interface_duration
    def get_kv_connector_stats(self) -> Optional["KVConnectorStats"]:
        if not self._vllm_metrics_enabled:
            return None
        if self._metrics_dispatcher is None:
            return None
        flush_interval_s = getattr(self, "_stats_flush_interval_s", 0.0)
        if flush_interval_s > 0.0:
            last_flush = getattr(self, "_last_stats_flush_s", None)
            force_flush = getattr(self, "_force_next_stats_flush", False)
            now = time.monotonic()
            if (
                last_flush is not None
                and not force_flush
                and (now - last_flush) < flush_interval_s
            ):
                return None
            self._last_stats_flush_s = now
            self._force_next_stats_flush = False
        self._metrics_dispatcher.drain_to_consumers()
        counter_stats, gauge_stats, histogram_stats = (
            self._metrics_dispatcher.get_stats_and_clear(VLLM_CONNECTOR_CONSUMER)
        )
        if not counter_stats and not gauge_stats and not histogram_stats:
            return None
        stats = UCMConnectorStats.from_ucm_snapshot(
            counter_stats,
            gauge_stats,
            histogram_stats,
            worker_rank=self._worker_rank,
            metric_definitions=self._vllm_metric_definitions,
            definitions_by_name=getattr(self, "_vllm_metric_defs_by_name", None),
            dynamic_bases=getattr(self, "_vllm_metric_dynamic_bases", None),
        )
        return None if stats.is_empty() else stats

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> Optional["KVConnectorStats"]:
        return UCMConnectorStats(data=data) if data is not None else UCMConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> Optional["KVConnectorPromMetrics"]:
        if not UCM_HAS_PROM_METRICS:
            return None
        config = load_launch_metrics_config(
            Config(vllm_config.kv_transfer_config).get_config()
        )
        if not config or not consumer_enabled(config, VLLM_CONNECTOR_CONSUMER):
            return None
        if not get_vllm_connector_metric_definitions(config):
            return None
        return UCMPromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

    @_record_connector_interface_duration
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        if (
            getattr(self, "_runtime_mode_supported", False)
            and getattr(self, "_runtime_mode", UCMRuntimeMode.ENABLED)
            is UCMRuntimeMode.DISABLED
        ):
            # Online bypass: answer as a full external miss so vLLM keeps its
            # normal compute path. Drop scheduler-side plans left by an earlier
            # lookup/preemption for this request before returning the miss.
            bypass = getattr(self.connector, "_runtime_mode_bypass_request", None)
            if callable(bypass):
                bypass(request)
            if request.request_id not in self._runtime_mode_bypassed_request_ids:
                self._runtime_mode_bypassed_request_ids.add(request.request_id)
                ucmmetrics.update_stats(
                    {"connector_runtime_mode_bypassed_requests_total": 1.0}
                )
            logger.info_once(
                "UCM runtime mode is disabled; bypassing external cache lookup."
            )
            return 0, False
        external_hit_tokens, need_load = self.connector.get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if not getattr(self.connector, "_is_kv_consumer", False):
            self._record_prefix_cache_token_metrics(
                request,
                num_computed_tokens,
                external_hit_tokens,
            )
        return external_hit_tokens, need_load

    def _record_prefix_cache_token_metrics(
        self,
        request: "Request",
        num_computed_tokens: int,
        external_hit_tokens: int,
    ) -> None:
        total_tokens = getattr(request, "num_tokens", None)
        if total_tokens is None:
            total_tokens = len(getattr(request, "all_token_ids", ()))

        total_tokens = max(int(total_tokens), 0)
        gpu_hbm_hit_tokens = min(max(int(num_computed_tokens), 0), total_tokens)
        ucm_hit_tokens = min(
            max(int(external_hit_tokens), 0),
            max(total_tokens - gpu_hbm_hit_tokens, 0),
        )
        block_size = max(int(self.get_block_size()), 1)
        ucmmetrics.update_stats(
            {
                "total_prefix_query_tokens_total": total_tokens,
                "gpu_hbm_hit_tokens_total": gpu_hbm_hit_tokens,
                "ucm_hit_tokens_total": ucm_hit_tokens,
                "total_prefix_query_blocks_total": total_tokens // block_size,
                "gpu_hbm_hit_blocks_total": gpu_hbm_hit_tokens // block_size,
            }
        )

    @_record_connector_interface_duration
    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.
        """
        self.connector.update_state_after_alloc(request, blocks, num_external_tokens)

    @_record_connector_interface_duration
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args: kv_caches:
            dictionary of layer names, kv cache
        """
        self.connector.register_kv_caches(kv_caches)

    @_record_connector_interface_duration
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """
        Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        finished_req_ids = getattr(scheduler_output, "finished_req_ids", None)
        if finished_req_ids:
            self._force_next_stats_flush = True
            self._runtime_mode_bypassed_request_ids.difference_update(finished_req_ids)
        return self.connector.build_connector_meta(scheduler_output)

    @_record_connector_interface_duration
    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Set the connector metadata from the scheduler.

        This function should be called by the model runner every time
        before the model execution. The metadata will be used for runtime
        KV cache loading and saving.

        Args:
            connector_metadata (dict): the connector metadata.
        """
        self.connector.bind_connector_metadata(connector_metadata)

    @_record_connector_interface_duration
    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        self.connector.handle_preemptions(kv_connector_metadata)

    @_record_connector_interface_duration
    def has_connector_metadata(self) -> bool:
        """Check whether the connector metadata is currently set.

        Returns:
            bool: True if connector metadata exists, False otherwise.
        """
        return self.connector.has_connector_metadata()

    @_record_connector_interface_duration
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """
        Start loading the KV cache from the connector to vLLM's paged
        KV buffer. This is called from the forward context before the
        forward pass to enable async loading during model execution.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        self.connector.start_load_kv(forward_context, **kwargs)

    @_record_connector_interface_duration
    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        self.connector.wait_for_layer_load(layer_name)

    @_record_connector_interface_duration
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        """
        Start saving the a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        self.connector.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    def finish_forward(self) -> None:
        self.connector.finish_forward()

    @_record_connector_interface_duration
    def wait_for_save(self) -> None:
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        self.connector.wait_for_save()

    @_record_connector_interface_duration
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        if isinstance(self.connector, SupportsHMA):
            return self.connector.request_finished_all_groups(request, block_ids)
        if block_ids:
            return self.connector.request_finished(request, block_ids[0])
        return self.connector.request_finished(request, [])

    @_record_connector_interface_duration
    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, object] | None]:
        return self.connector.request_finished(request, block_ids)

    @_record_connector_interface_duration
    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        if finished_req_ids:
            self._force_next_stats_flush = True
        return self.connector.get_finished(finished_req_ids)

    def get_transfer_results(self, finished_req_ids: set[str]):
        if finished_req_ids:
            self._force_next_stats_flush = True
        return self.connector.get_transfer_results(finished_req_ids)

    def shutdown(self) -> None:
        shutdown = getattr(self.connector, "shutdown", None)
        if shutdown is not None:
            shutdown()

    @_record_connector_interface_duration
    def build_connector_worker_meta(self):
        return self.connector.build_connector_worker_meta()

    @_record_connector_interface_duration
    def update_connector_output(self, connector_output: KVConnectorOutput):
        return self.connector.update_connector_output(connector_output)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        bind = getattr(self.connector, "bind_gpu_block_pool", None)
        if bind is not None:
            bind(gpu_block_pool)

    def has_pending_push_work(self) -> bool:
        has_pending = getattr(self.connector, "has_pending_push_work", None)
        return bool(has_pending()) if has_pending is not None else False

    def has_pending_block_frees(self) -> bool:
        has_pending = getattr(self.connector, "has_pending_block_frees", None)
        return bool(has_pending()) if has_pending is not None else False

    @_record_connector_interface_duration
    def clear_connector_metadata(self) -> None:
        """Clear the connector metadata.

        This function should be called by the model runner every time
        after the model execution.
        """
        self.connector.clear_connector_metadata()

    @_record_connector_interface_duration
    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.
        """
        return self.connector.get_block_ids_with_load_errors()

    @_record_connector_interface_duration
    def get_handshake_metadata(self) -> Optional[dict]:
        if getattr(self.connector, "_is_pp", False):
            return self.connector.get_handshake_metadata()
        return None

    @_record_connector_interface_duration
    def set_xfer_handshake_metadata_pp_aware(self, metadata: dict) -> None:
        if getattr(self.connector, "_is_pp", False):
            return self.connector.set_xfer_handshake_metadata_pp_aware(metadata)
        logger.info(
            "UCMConnector ignores PP-disaggregated handshake metadata: %s",
            list(metadata.keys()),
        )
        return
