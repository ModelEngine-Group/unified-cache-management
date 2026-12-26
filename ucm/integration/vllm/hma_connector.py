# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import copy
import math
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

try:
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
except ImportError:  # Older vLLM versions do not expose this helper.
    resolve_kv_cache_block_sizes = None

from ucm.integration.vllm.cache_config import configure_cache_capacity
from ucm.integration.vllm.device import create_device
from ucm.integration.vllm.kv_cache_metadata import export_kv_cache_metadata
from ucm.integration.vllm.request_hasher import (
    RequestHasher,
    build_prompt_hash_transfer_params,
    restore_prompt_hashes_from_transfer_params,
)
from ucm.integration.vllm.ucm_connector import (
    KVConnectorTransferResults,
    UCMDirectConnector,
    UCMLiteConnector,
    _finished_decode_offload_tokens,
    _get_store_gc_block_size,
    _iter_cached_reqs,
    _scheduler_read_block_size,
    _use_ucm_connector_cpu_affinity,
    build_kv_hash_meta,
)
from ucm.logger import init_logger
from ucm.shared.metrics import ucmmetrics
from ucm.sparse.utils import round_up
from ucm.store.factory_v1 import UcmConnectorFactoryV1
from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _get_compress_ratios(config) -> tuple[int, ...]:
    """Read legacy ratios or derive them from the upstream DeepSeek V4 config."""
    ratios = getattr(config, "compress_ratios", None)
    if ratios is not None:
        return tuple(int(ratio) for ratio in ratios)

    rates = getattr(config, "compress_rates", None)
    layer_types = getattr(config, "layer_types", None)
    if rates is None or not layer_types:
        return ()
    num_mtp_layers = getattr(config, "num_nextn_predict_layers", 0) or 0
    return (
        tuple(int(rates.get(layer_type, 0)) for layer_type in layer_types)
        + (0,) * num_mtp_layers
    )


def _ascend_fawa_hash_suffix(
    vllm_config, kv_cache_config, group_metas, whole_page_sizes
) -> str:
    """Hash physical metadata retained by scheduler spec flattening.

    Use the same representative as generate_scheduler_kv_cache_config, not
    worker-only per-layer specs. Bump the format tag for incompatible encoding
    changes not represented here, including non-representative components.
    Package versions and upstream source text are deliberately excluded.
    """
    cache = vllm_config.cache_config
    ratios = _get_compress_ratios(vllm_config.model_config.hf_config)
    excluded_layers: set[str] = set()
    groups = []
    for group_id, meta in sorted(group_metas.items()):
        group = kv_cache_config.kv_cache_groups[group_id]
        spec = group.kv_cache_spec
        nested = getattr(spec, "kv_cache_specs", None)
        spec = next(iter(nested.values())) if nested else spec
        # Keep the FA hash independent of SWA bounded-replay settings: bounded
        # replay toggles SWA between transient and persistent WA without
        # changing FA page bytes.
        if not meta.tail_tokens or getattr(spec, "sliding_window", None) is not None:
            excluded_layers.update(group.layer_names)
            continue
        scale_dim = getattr(spec, "scale_dim", 0)
        groups.append(
            (
                tuple(group.layer_names),
                meta.token_block_size,
                meta.tail_blocks,
                meta.tail_tokens,
                getattr(spec, "num_kv_heads", 1),
                spec.head_size,
                str(spec.dtype),
                scale_dim,
                str(spec.scale_dtype) if scale_dim else None,
                getattr(spec, "cache_dtype_str", None),
                getattr(spec, "cache_sparse_sfa_c8", False),
                getattr(spec, "cache_sparse_sfa_turboquant", False),
                getattr(spec, "cache_sparse_li_c8", False),
                getattr(spec, "cache_sparse_li_c4", False),
            )
        )
    groups.sort(key=lambda entry: entry[0])
    pages = tuple(
        sorted(
            (name, size)
            for name, size in whole_page_sizes.items()
            if name not in excluded_layers
        )
    )
    return (
        ":ascend_fawa=v3"
        f":cache_dtype={cache.cache_dtype}:block_size={cache.block_size}"
        f":compress_ratios={ratios!r}:groups={tuple(groups)!r}:pages={pages!r}"
    )


def select_transfer_views(tensors):
    """Replace the A5 (K, scale, full) alias triple with its full-page view.

    Do not change the original runner tensors. The full view reinterprets the
    page's planar K/scale bytes, so it is only valid for complete-page
    transfers; callers must not request sub-page segments for groups whose
    views were packed this way.
    """
    tensors = tuple(tensors)
    if len(tensors) != 3:
        return tensors
    key, scale, full = tensors
    if key.dim() != 4 or scale.dim() != 4 or full.dim() != 4:
        return tensors
    if key.data_ptr() != full.data_ptr():
        return tensors
    page_bytes = [t[0].numel() * t.element_size() for t in tensors]
    strides = [t.stride(0) * t.element_size() for t in tensors]
    same_storage = (
        len({(str(t.device), t.untyped_storage().data_ptr()) for t in tensors}) == 1
    )
    if not (
        same_storage
        and key.shape[:3] == scale.shape[:3] == full.shape[:3]
        and all(t[0].is_contiguous() for t in tensors)
        and len(set(strides)) == 1
        and strides[0] >= page_bytes[2]
        and scale.data_ptr() == key.data_ptr() + page_bytes[0]
        and page_bytes[0] + page_bytes[1] == page_bytes[2]
    ):
        raise ValueError("Invalid overlapping Ascend K/scale/full cache views.")
    return (full,)


def _is_ascend_v41_shared_pool(tensors) -> bool:
    """Return True for vLLM-Ascend #21083 per-layer shared-pool descriptors.

    Legacy Ascend V4.1 descriptors use ``layer_stride == 0`` and ``offset == 0``
    on independent allocations. Shared-pool descriptors publish one layer per
    descriptor with a positive slot span ``layer_stride == num_blocks * block_stride``.
    """
    return bool(tensors) and all(
        len(getattr(t, "layers", ())) == 1
        and getattr(t, "block_stride", 0) > 0
        and getattr(t, "layer_stride", 0) > 0
        and getattr(t, "layer_stride", 0) % getattr(t, "block_stride", 1) == 0
        and getattr(t, "offset", -1) >= 0
        for t in tensors
    )


def _ascend_v41_shared_pool_placement(
    tensors,
) -> tuple[tuple[str, int, int, int], ...]:
    """Build a capacity-independent layout signature for Ascend shared-pool descriptors.

    vLLM-Ascend #21083 sets ``layer_stride = num_blocks * block_stride`` and
    advances subsequent slot offsets by ``layer_stride``. Recording each
    descriptor's slot index, page size (``block_stride``), and intra-page
    relative offset in descriptor order keeps keys stable when ``num_blocks``
    changes across restarts.
    """
    indexed = sorted(enumerate(tensors), key=lambda item: (item[1].offset, item[0]))
    slot_info: dict[int, tuple[int, int]] = {}
    slot_idx = -1
    slot_base = 0
    slot_block_stride = 0
    for idx, tensor in indexed:
        if slot_idx < 0 or tensor.offset >= slot_base + slot_block_stride:
            slot_idx += 1
            slot_base = tensor.offset
            slot_block_stride = tensor.block_stride
        slot_info[idx] = (slot_idx, tensor.offset - slot_base)
    return tuple(
        (
            tensor.layers[0],
            slot_info[idx][0],
            tensor.block_stride,
            slot_info[idx][1],
        )
        for idx, tensor in enumerate(tensors)
    )


def _build_v41_hash_meta(
    vllm_config: "VllmConfig", rank_id: int, kv_cache_config: "KVCacheConfig"
) -> str:
    """Extend the common KV namespace with the resolved V4.1 transfer layout."""
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    compress_ratios = _get_compress_ratios(hf_config)
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None:
        raise ValueError("DeepSeek V4.1 cache namespace needs cache_config.")
    ratios = ",".join(str(int(ratio)) for ratio in compress_ratios or ())
    layout_info = (
        ":kv_layout=v41_packed_v3"
        f":cache_dtype={cache_config.cache_dtype}"
        f":block_size={cache_config.block_size}"
        f":compress_ratios={ratios}"
    )
    # The Ascend adapter transfers one aliased physical page per
    # owner, not the CUDA value/scale segments. Never reuse files
    # written by the old Ascend C4 adapter or a GPU deployment.
    is_ascend_v41 = any(
        type(getattr(inner, "source", inner)).__name__.startswith("Ascend")
        and getattr(inner, "model_version", None) == "deepseek_v41"
        for group in kv_cache_config.kv_cache_groups
        for inner in (
            getattr(group.kv_cache_spec, "kv_cache_specs", None)
            or {"": group.kv_cache_spec}
        ).values()
    )
    if is_ascend_v41:
        layout_info += ":ascend_v41_page_transfer=v1"
    tensors = getattr(kv_cache_config, "kv_cache_tensors", ())
    fa_groups = []
    fa_layer_names: set[str] = set()
    for group in kv_cache_config.kv_cache_groups:
        if not getattr(group, "enable_kv_transfer", True):
            continue
        spec = group.kv_cache_spec
        nested = getattr(spec, "kv_cache_specs", None)
        specs = list(nested.values()) if nested else [spec]
        # Exclude transient compressor rings and SWA groups so FA keys depend
        # only on persistent FA page geometry, not SWA bounded-replay policy.
        if not all(getattr(s, "prefix_cacheable", True) for s in specs):
            continue
        if any(getattr(s, "sliding_window", None) is not None for s in specs):
            continue
        fa_groups.append((group, spec, nested))
        fa_layer_names.update(group.layer_names)
    fa_tensors = [
        t
        for t in tensors
        if not fa_layer_names or any(layer in fa_layer_names for layer in t.layers)
    ]
    has_placement = bool(fa_tensors) and hasattr(fa_tensors[0], "layer_stride")
    groups = []
    for group, spec, nested in fa_groups:
        layers = []
        for name in sorted(group.layer_names):
            if has_placement:
                layers.append(name)
                continue
            inner = nested[name] if nested else spec
            layers.append(
                (
                    name,
                    getattr(inner, "tokens_per_state", 1),
                    getattr(inner, "state_content_size_bytes", None),
                    str(getattr(inner, "dtype", None)),
                    str(getattr(inner, "kv_quant_mode", None)),
                )
            )
        groups.append((spec.block_size, tuple(layers)))
    layout_info += f":transfer_layout=v5:{tuple(groups)!r}"
    if has_placement:
        if is_ascend_v41 and _is_ascend_v41_shared_pool(fa_tensors):
            placement = _ascend_v41_shared_pool_placement(fa_tensors)
            layout_info += f":placement=shared_pool_v1:{placement!r}"
        else:
            placement = tuple(
                (tuple(t.layers), t.layer_stride, t.block_stride, t.offset)
                for t in fa_tensors
            )
            layout_info += f":placement={placement!r}"
    return build_kv_hash_meta(vllm_config, rank_id) + layout_info


@dataclass(frozen=True)
class KVCacheGroupMeta:
    """Logical storage shape for one vLLM KV-cache group."""

    group_id: int
    token_block_size: int
    tail_blocks: int
    tail_tokens: int


class KVCacheGroupLayout:
    """Flat pointer layout for one vLLM KV cache group.

    The cache views belonging to one KV group are not necessarily contiguous by
    layer id, so this layout flattens all registered tensors in a deterministic
    order and records enough stride metadata to address arbitrary block rows.
    """

    def __init__(
        self,
        kvcaches: dict[str, torch.Tensor],
        *,
        is_ascend_layout: bool = False,
        expected_block_size: Optional[int] = None,
        standardized_layout: bool = False,
        expected_tokens_per_state: int = 1,
        expected_tokens_per_state_by_layer: Optional[dict[str, int]] = None,
        physical_layout_by_layer: Optional[dict[str, tuple[int, int]]] = None,
        whole_page_sizes_by_layer: Optional[dict[str, int]] = None,
    ) -> None:
        self.kvcaches = dict(sorted(kvcaches.items(), key=self._sort_key))
        self.is_ascend_layout = is_ascend_layout
        self.expected_block_size = expected_block_size
        self.standardized_layout = standardized_layout
        if standardized_layout and (
            expected_block_size is None or expected_block_size <= 0
        ):
            raise ValueError(
                "Standardized KV cache layout requires a positive block size."
            )
        if standardized_layout and expected_tokens_per_state <= 0:
            raise ValueError(
                "Standardized KV cache layout requires positive "
                f"tokens_per_state, got {expected_tokens_per_state}."
            )
        if standardized_layout and expected_block_size % expected_tokens_per_state:
            raise ValueError(
                "Standardized KV cache block size must be divisible by "
                f"tokens_per_state: block_size={expected_block_size}, "
                f"tokens_per_state={expected_tokens_per_state}."
            )
        self.expected_tokens_per_state = expected_tokens_per_state
        self.expected_tokens_per_state_by_layer = dict(
            expected_tokens_per_state_by_layer or {}
        )
        self.physical_layout_by_layer = dict(physical_layout_by_layer or {})
        self.whole_page_sizes_by_layer = dict(whole_page_sizes_by_layer or {})
        if standardized_layout and expected_tokens_per_state_by_layer is not None:
            cache_layers = set(self.kvcaches)
            mapped_layers = set(self.expected_tokens_per_state_by_layer)
            if mapped_layers != cache_layers:
                raise ValueError(
                    "Standardized KV cache layer/tokens_per_state mismatch: "
                    f"missing={sorted(cache_layers - mapped_layers)!r}, "
                    f"extra={sorted(mapped_layers - cache_layers)!r}."
                )
        self.base_ptrs: np.ndarray
        self.block_strides: np.ndarray
        self.tensor_token_strides: np.ndarray
        self.tensor_sizes_per_token: np.ndarray
        self.tensor_block_sizes: np.ndarray
        self._build_layout()

    @staticmethod
    def _sort_key(item: tuple[str, torch.Tensor]) -> tuple[int, str]:
        name, _ = item
        return (extract_layer_index(name), name)

    def _is_combined_kv_4d(
        self,
        shape: Sequence[int],
        layer_name: str,
    ) -> bool:
        """Classify a 4-D cache without confusing block_size=2 with K/V."""

        if self.is_ascend_layout:
            if (
                self.expected_block_size is not None
                and shape[1] != self.expected_block_size
            ):
                raise ValueError(
                    f"Ascend KV cache tensor block size mismatch for {layer_name}: "
                    f"shape={tuple(shape)}, expected={self.expected_block_size}."
                )
            return False

        is_combined_kv = shape[1] == 2
        token_dim = 2 if is_combined_kv else 1
        if (
            self.expected_block_size is not None
            and shape[token_dim] != self.expected_block_size
        ):
            raise ValueError(
                f"GPU KV cache tensor block size mismatch for {layer_name}: "
                f"shape={tuple(shape)}, expected={self.expected_block_size}."
            )
        return is_combined_kv

    def _build_layout(self) -> None:
        """Flatten registered KV tensors into store-compatible pointer rows."""

        ptrs: list[int] = []
        strides: list[int] = []
        tensor_token_strides: list[int] = []
        tensor_sizes_per_token: list[int] = []
        tensor_block_sizes: list[int] = []
        view_meta: list[tuple[str, tuple[int, ...], tuple[int, ...], str, int]] = []

        def handle_tensor(
            t: torch.Tensor,
            size_dims: Sequence[int],
            layer_name: str,
        ) -> None:
            ptrs.append(t[0].data_ptr())
            strides.append(t.stride(0) * t.element_size())
            tensor_size = math.prod([t.shape[i] for i in size_dims]) * t.element_size()
            token_dim = 1
            tensor_block_size = int(t.shape[token_dim])
            tensor_token_strides.append(t.stride(token_dim) * t.element_size())
            tensor_sizes_per_token.append(tensor_size // tensor_block_size)
            tensor_block_sizes.append(tensor_block_size)
            view_meta.append(
                (
                    layer_name,
                    tuple(t.shape),
                    tuple(t.stride()),
                    str(t.dtype),
                    tensor_block_size,
                )
            )

        def handle_kv_layer_tensor(tensor: torch.Tensor, layer_name: str) -> None:
            if self.is_ascend_layout and self.whole_page_sizes_by_layer:
                # Ascend V4.1 aliases MLA, indexer and state/window groups on
                # page-strided allocations. Only the page-origin owner is
                # registered here; its page includes the indexer's scale plane.
                page_bytes = self.whole_page_sizes_by_layer[layer_name]
                if (
                    tensor.dim() != 4
                    or tensor.stride(0) * tensor.element_size() != page_bytes
                ):
                    raise ValueError(
                        f"Ascend V4.1 page stride mismatch for {layer_name}: "
                        f"shape={tuple(tensor.shape)}, expected={page_bytes}."
                    )
                ptrs.append(tensor[0].data_ptr())
                strides.append(page_bytes)
                tensor_token_strides.append(0)
                tensor_sizes_per_token.append(page_bytes)
                tensor_block_sizes.append(1)
                view_meta.append(
                    (
                        layer_name,
                        tuple(tensor.shape),
                        tuple(tensor.stride()),
                        str(tensor.dtype),
                        1,
                    )
                )
                return
            if tensor.dim() == 5:
                # [2, num_blocks, block_size, num_head, head_dim]
                handle_tensor(tensor[0], (-3, -2, -1), layer_name)
                handle_tensor(tensor[1], (-3, -2, -1), layer_name)
            elif tensor.dim() == 4:
                if self.standardized_layout:
                    # Current vLLM unified views are [B, H, N, C]. N is the
                    # number of physical states, not the logical token block.
                    if (
                        tensor.shape[1] != 1
                        or tensor.stride(3) != 1
                        or tensor.stride(2) != tensor.shape[3]
                    ):
                        raise ValueError(
                            "Standardized V4.1 KV layout requires a contiguous "
                            "single-head [B, 1, N, C] view for transfer: "
                            f"{layer_name} shape={tuple(tensor.shape)}, "
                            f"strides={tuple(tensor.stride())}."
                        )
                    physical_states = int(tensor.shape[2])
                    if self.expected_tokens_per_state_by_layer:
                        tokens_per_state = self.expected_tokens_per_state_by_layer[
                            layer_name
                        ]
                    else:
                        tokens_per_state = self.expected_tokens_per_state
                    if not isinstance(tokens_per_state, int) or tokens_per_state <= 0:
                        raise ValueError(
                            f"Invalid tokens_per_state for {layer_name}: "
                            f"{tokens_per_state!r}."
                        )
                    if self.expected_block_size % tokens_per_state:
                        raise ValueError(
                            f"Block size {self.expected_block_size} is not divisible "
                            f"by tokens_per_state={tokens_per_state} for {layer_name}."
                        )
                    expected_states = self.expected_block_size // tokens_per_state
                    if physical_states != expected_states:
                        raise ValueError(
                            f"Standardized KV cache state count mismatch for "
                            f"{layer_name}: N={physical_states}, expected "
                            f"{expected_states} from block_size="
                            f"{self.expected_block_size} and "
                            f"tokens_per_state={tokens_per_state}."
                        )
                    page_stride = tensor.stride(0) * tensor.element_size()
                    physical_layout = self.physical_layout_by_layer.get(layer_name)
                    whole_page_size = self.whole_page_sizes_by_layer.get(layer_name)
                    if whole_page_size is not None:
                        if whole_page_size % physical_states:
                            raise ValueError("Whole KV page size must divide by N.")
                        descriptors = ((0, 0, whole_page_size // physical_states),)
                    elif physical_layout is None:
                        descriptors = (
                            (
                                0,
                                tensor.stride(2) * tensor.element_size(),
                                tensor.shape[3] * tensor.element_size(),
                            ),
                        )
                    else:
                        value_bytes, scale_bytes = physical_layout
                        if value_bytes <= 0 or scale_bytes <= 0:
                            raise ValueError(
                                f"Invalid physical KV layout for {layer_name}: "
                                f"{physical_layout!r}."
                            )
                        device = getattr(tensor, "device", None)
                        if (
                            getattr(device, "type", None) == "cuda"
                            and "indexer.k_cache" in layer_name
                        ):
                            # ROCm's block_size > 1 indexer cache is tiled in the
                            # value region.  A partial hash segment cannot be
                            # represented by contiguous descriptors safely.
                            if getattr(getattr(torch, "version", None), "hip", None):
                                raise NotImplementedError(
                                    "UCM does not support partial transfers of "
                                    "the ROCm tiled indexer KV layout."
                                )
                        if value_bytes + scale_bytes != (
                            tensor.shape[3] * tensor.element_size()
                        ):
                            raise ValueError(
                                f"Physical KV layout for {layer_name} does not "
                                f"match C={tensor.shape[3]}: {physical_layout!r}."
                            )
                        descriptors = (
                            (0, value_bytes, value_bytes),
                            (physical_states * value_bytes, scale_bytes, scale_bytes),
                        )
                    page_payload = sum(
                        bytes_per_state * physical_states
                        for _, _, bytes_per_state in descriptors
                    )
                    if page_stride < page_payload:
                        raise ValueError(
                            f"Standardized KV page stride is smaller than its "
                            f"payload for {layer_name}: stride={page_stride}, "
                            f"payload={page_payload}."
                        )
                    for base_offset, token_stride, bytes_per_state in descriptors:
                        ptrs.append(tensor[0].data_ptr() + base_offset)
                        strides.append(page_stride)
                        tensor_token_strides.append(token_stride)
                        tensor_sizes_per_token.append(bytes_per_state)
                        tensor_block_sizes.append(physical_states)
                        view_meta.append(
                            (
                                layer_name,
                                tuple(tensor.shape),
                                tuple(tensor.stride()),
                                str(tensor.dtype),
                                physical_states,
                            )
                        )
                    return
                if self._is_combined_kv_4d(tensor.shape, layer_name):
                    # GPU kernels may register [num_blocks, 2, block_size, ...];
                    # split the K/V axis before reading the token dimension.
                    handle_tensor(tensor[:, 0], (-2, -1), layer_name)
                    handle_tensor(tensor[:, 1], (-2, -1), layer_name)
                else:
                    # Ascend registers split KV/state tensors as
                    # [num_blocks, block_size, num_head, head_dim].
                    handle_tensor(tensor, (-3, -2, -1), layer_name)
            elif tensor.dim() == 3:
                # [num_blocks, block_size, head_dim]. Some DeepSeek V4 caches
                # use block_size=2 here and share a group with larger pages.
                handle_tensor(tensor, (-2, -1), layer_name)
            else:
                raise ValueError(
                    f"Unsupported KV cache tensor shape for "
                    f"{layer_name}: {tensor.shape}"
                )

        for layer_name, kv_layer in self.kvcaches.items():
            if isinstance(kv_layer, torch.Tensor):
                handle_kv_layer_tensor(kv_layer, layer_name)
            elif isinstance(kv_layer, Tuple):
                selected = (
                    select_transfer_views(kv_layer)
                    if self.is_ascend_layout
                    else kv_layer
                )
                for tensor in selected:
                    handle_kv_layer_tensor(tensor, layer_name)
            else:
                raise TypeError(
                    f"Unsupported KV cache type for " f"{layer_name}: {type(kv_layer)}"
                )

        if not ptrs:
            raise ValueError("KV cache group layout is empty.")

        self.base_ptrs = np.asarray(ptrs, dtype=np.uint64)
        self.block_strides = np.asarray(strides, dtype=np.uint64)
        self.tensor_token_strides = np.asarray(tensor_token_strides, dtype=np.uint64)
        self.tensor_sizes_per_token = np.asarray(
            tensor_sizes_per_token, dtype=np.uint64
        )
        self.tensor_block_sizes = np.asarray(tensor_block_sizes, dtype=np.uint64)
        self.view_meta = [
            {
                "name": name,
                "shape": shape,
                "stride": stride,
                "dtype": dtype,
                "tensor_block_size": tensor_block_size,
            }
            for name, shape, stride, dtype, tensor_block_size in view_meta
        ]
        logger.info(
            f"KV cache group layout: views={len(self.kvcaches)}, "
            f"ptrs={len(ptrs)}, "
            f"tensor_block_sizes={sorted(set(tensor_block_sizes))}"
        )

    def extract_addrs_with_offsets(
        self,
        block_ids: np.ndarray,
        group_token_block_size: int,
        offsets: np.ndarray,
    ) -> np.ndarray:
        """Return per-view addresses for logical blocks with token offsets."""

        if self.whole_page_sizes_by_layer and np.any(offsets):
            raise ValueError("Whole-page KV transfers cannot start inside a page.")
        physical_token_offsets = (
            offsets[:, None]
            * self.tensor_block_sizes[None, :]
            // group_token_block_size
        )

        return (
            block_ids[:, None] * self.block_strides[None, :]
            + physical_token_offsets * self.tensor_token_strides[None, :]
            + self.base_ptrs[None, :]
        ).astype(np.uint64, copy=False)

    def extract_addrs(
        self,
        block_ids: np.ndarray,
    ) -> np.ndarray:
        """Return per-view base addresses for complete tensor blocks."""

        return (
            block_ids[:, None] * self.block_strides[None, :] + self.base_ptrs[None, :]
        ).astype(np.uint64, copy=False)

    def segment_tensor_size_list(
        self,
        logical_tokens: int,
        group_token_block_size: int,
    ) -> list[int]:
        """Return byte sizes for one logical segment across all tensor views."""

        if self.whole_page_sizes_by_layer and logical_tokens != group_token_block_size:
            raise ValueError("Whole-page KV transfers require a complete group block.")
        tensor_tokens = (
            self.tensor_block_sizes * logical_tokens // group_token_block_size
        )
        return (self.tensor_sizes_per_token * tensor_tokens).tolist()

    @property
    def tensor_block_size(self) -> int:
        if len(set(self.tensor_block_sizes.tolist())) != 1:
            raise ValueError(
                "KV cache group layout has mixed view tensor block sizes: "
                f"{self.tensor_block_sizes.tolist()}"
            )
        return int(self.tensor_block_sizes[0])


def _group_tokens_per_state_by_layer(group_spec) -> dict[str, int]:
    spec = group_spec.kv_cache_spec
    nested = getattr(spec, "kv_cache_specs", None)
    if nested:
        expected = set(group_spec.layer_names)
        actual = set(nested)
        if actual != expected:
            raise ValueError(
                "Uniform KV cache group layer/spec mismatch: "
                f"missing={sorted(expected - actual)!r}, "
                f"extra={sorted(actual - expected)!r}."
            )
        source = nested
    else:
        source = {name: spec for name in group_spec.layer_names}
    result = {}
    for name, inner in source.items():
        value = getattr(inner, "tokens_per_state", 1)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"Standardized KV cache requires positive integer "
                f"tokens_per_state for {name}, got {value!r}."
            )
        result[name] = value
    return result


def _v41_whole_page_sizes(kv_cache_config) -> dict[str, int]:
    """Read padded layer-page sizes without relying on scheduler's merged spec."""
    layout = getattr(kv_cache_config, "kv_cache_layout", None)
    tensors = getattr(kv_cache_config, "kv_cache_tensors", ())
    if layout is None or not tensors:
        return {}
    if layout not in ("BLHNC", "BLNHC"):
        raise ValueError(
            "UCM V4.1 whole-page transfer requires BLHNC or BLNHC KV layout."
        )
    sizes = {name: tensor.layer_stride for tensor in tensors for name in tensor.layers}
    if any(size <= 0 for size in sizes.values()):
        raise ValueError("UCM V4.1 requires positive layer-page sizes.")
    return sizes


def _ascend_v41_whole_page_sizes(kv_cache_config) -> dict[str, int]:
    """Select page-origin owners for legacy and shared-pool Ascend layouts."""
    sizes = {}
    tensors = getattr(kv_cache_config, "kv_cache_tensors", ())
    if not tensors:
        raise ValueError("Ascend V4.1 requires physical KV page descriptors.")

    # Ascend #21083 publishes one backing and one descriptor per layer with
    # positive slot span layer_stride = num_blocks * block_stride. Legacy
    # independent allocations use layer_stride == 0 and offset == 0.
    shared_pool = _is_ascend_v41_shared_pool(tensors)
    descriptors = {t.layers[0]: t for t in tensors} if shared_pool else {}

    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        nested = getattr(spec, "kv_cache_specs", None)
        specs = list(nested.values()) if nested else [spec]
        if not all(getattr(s, "prefix_cacheable", True) for s in specs):
            if not all(
                getattr(s, "is_circular", False)
                or getattr(s, "rebuilt_by_replay", False)
                or any(cls.__name__ == "CircularBufferSpec" for cls in type(s).__mro__)
                or (
                    getattr(s, "sliding_window", None) is not None
                    and not getattr(s, "prefix_cacheable", True)
                    and getattr(s, "prefix_replay_tokens", 0) > 0
                )
                for s in specs
            ):
                raise ValueError(
                    "Ascend V4.1 UCM supports only compressor-ring and SWA "
                    "bounded-replay transient groups."
                )
            continue
        if not getattr(group, "enable_kv_transfer", True):
            raise ValueError("Ascend V4.1 cannot omit a persistent KV group.")

        remaining = set(group.layer_names)
        if shared_pool:
            if getattr(specs[0], "sliding_window", None) is None:
                remaining = {
                    name for name in remaining if name.endswith(".long_kv_cache")
                }
            sizes.update((name, descriptors[name].block_stride) for name in remaining)
            continue

        for tensor in tensors:
            members = remaining.intersection(tensor.layers)
            if not members:
                continue
            if (
                tensor.layer_stride != 0
                or tensor.offset != 0
                or tensor.block_stride <= 0
            ):
                raise ValueError("Unsupported Ascend V4.1 physical page placement.")
            if getattr(specs[0], "sliding_window", None) is not None:
                if len(members) != 1:
                    raise ValueError(
                        "Ascend V4.1 SWA groups must use distinct page slots."
                    )
                owner = next(iter(members))
            else:
                owners = [name for name in members if name.endswith(".long_kv_cache")]
                if len(owners) != 1:
                    raise ValueError("Ascend V4.1 FA page needs one long KV owner.")
                owner = owners[0]
                indexer = owner.removesuffix(".long_kv_cache") + ".indexer.k_cache"
                folded = indexer + "_folded"
                if members not in ({owner, indexer}, {owner, indexer, folded}):
                    raise ValueError("Unsupported Ascend V4.1 FA page contents.")
            sizes[owner] = tensor.block_stride
            remaining.difference_update(members)
        if remaining:
            raise ValueError(
                f"Missing Ascend V4.1 page descriptors: {sorted(remaining)}"
            )
    return sizes


def _group_physical_layout_by_layer(
    group_spec,
) -> dict[str, tuple[int, int]]:
    """Return ``(value_bytes, scale_bytes)`` for packed V4.1 cache pages."""
    spec = group_spec.kv_cache_spec
    nested = getattr(spec, "kv_cache_specs", None)
    source = nested if nested else {name: spec for name in group_spec.layer_names}
    layouts: dict[str, tuple[int, int]] = {}
    for name in group_spec.layer_names:
        inner = source[name]
        total = getattr(inner, "state_content_size_bytes", None)
        cache_dtype = getattr(inner, "cache_dtype_str", None)
        if "indexer.k_cache" in name:
            if total not in (68, 132):
                raise ValueError(
                    f"Unsupported V4.1 indexer cache width for {name}: {total!r}."
                )
            layouts[name] = (int(total) - 4, 4)
        elif cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla") or total == 584:
            packed_records = {584: (576, 8), 528: (512, 16), 288: (256, 32)}
            if total not in packed_records:
                raise ValueError(
                    f"Unsupported V4.1 main KV cache width for {name}: {total!r}."
                )
            layouts[name] = packed_records[total]
    return layouts


@dataclass
class FAWARequestMeta:
    """Scheduler-side state accumulated for one request."""

    ucm_block_ids: list[bytes] = field(default_factory=list)
    hbm_hit_block_num: int = 0
    total_hit_block_num: int = 0
    num_token_ids: int = 0
    vllm_block_ids: tuple[list[int], ...] = field(default_factory=tuple)
    token_processed: int = 0
    # Decode offload only: the live request, to hash blocks filled by output tokens.
    request: Optional["Request"] = None
    # Decode offload only: the first canonical block not yet sent to dump.
    next_dump_block: int = 0
    # False on kv_consumer when the prefill peer uses bounded replay (FA-only).
    dump_wa: bool = True
    # Highest canonical block index whose WA snapshot has already been dumped.
    last_wa_dump_block: int = 0
    # Rolling pin for the latest completed decode block's WA tail so
    # SlidingWindowManager eviction before request_finished cannot lose it.
    pinned_wa_block_end: int = 0
    pinned_wa_slices: dict[int, list[int]] = field(default_factory=dict)
    pinned_wa_blocks: list[Any] = field(default_factory=list)


@dataclass
class FAWARequestDispatchMeta:
    """Per-step load and dump plan sent from scheduler to workers."""

    load_keys: list[bytes] = field(default_factory=list)
    load_hash_start: int = 0
    load_hash_end: int = 0
    load_vllm_block_ids: tuple[list[int], ...] = field(default_factory=tuple)
    dump_keys: list[bytes] = field(default_factory=list)
    dump_hash_start: int = 0
    dump_hash_end: int = 0
    dump_vllm_block_ids: tuple[list[int], ...] = field(default_factory=tuple)
    load_async: bool = field(default=False, kw_only=True)
    dump_wa: bool = field(default=True, kw_only=True)
    dump_fa: bool = field(default=True, kw_only=True)
    dump_wa_tail_only: bool = field(default=False, kw_only=True)


@dataclass
class UCMFAWAConnectorMetadata(KVConnectorMetadata):
    """Connector metadata carrying FAWA dispatch plans for this step."""

    request_meta: dict[str, FAWARequestDispatchMeta] = field(default_factory=dict)
    # Preempted requests whose old dump notification can be retired.
    preempted_req_ids: set[str] = field(default_factory=set)
    # Set when the scheduler holds a block-pool reference on the window blocks
    # this step dumps. Each worker must report the id once its dumps finish.
    dump_batch_id: Optional[int] = None


@dataclass
class FAWALoadTask:
    """One FA/WA Store transfer."""

    request_id: str
    label: str
    task: Task
    key_count: int
    submitted_at: float


@dataclass
class FAWAPendingLoad:
    """Request-level async load, spanning the FA and WA store tasks."""

    request_id: str
    tasks: list[FAWALoadTask] = field(default_factory=list)
    failed: bool = False
    successful_bytes: int = 0
    event_handle: int = 0


@dataclass
class FAWADumpTask:
    """Outstanding FAWA dump task submitted to one backing store."""

    label: str
    store: UcmKVStoreBaseV1
    task: Task
    key_count: int
    event_handle: int


@dataclass(frozen=True)
class BlockGeometry:
    logical: int
    physical: int


@lru_cache(maxsize=None)
def _ascend_block_size_is_logical() -> bool:
    """Detect the logical-block convention in older Ascend releases.

    Ascend releases before the native num_states API exposed
    get_storage_block_size when their runner used logical block sizes.
    """
    try:
        from vllm_ascend.core.kv_cache_interface import (  # noqa: F401
            get_storage_block_size,
        )
    except ImportError:
        is_logical = False
    else:
        is_logical = True
    logger.info(f"Legacy Ascend get_storage_block_size helper available: {is_logical}.")
    return is_logical


class UCMFAWAConnector(UCMDirectConnector, SupportsHMA):
    """UCM connector for mixed full-attention and window KV cache groups.

    Full-attention groups are stored once per reusable prefix block and are
    loaded for every external prefix hit. WA groups store the tail blocks
    needed at each prefix boundary, and only the final matched boundary is
    loaded.
    """

    supports_failed_recving = True

    DEFAULT_HASH_BLOCK_SIZE = 256
    ASCEND_SUPPORTED_VLLM_BLOCK_SIZES = frozenset({32, 64, 128})
    ASCEND_C4_COMPRESS_RATIO = 4

    @classmethod
    def _supports_decode_offload(cls) -> bool:
        return cls is UCMFAWAConnector

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        # The FA and WA stores are not partitioned by stage: every stage would
        # write the same keys into one namespace and overwrite the others.
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "Pipeline parallelism is not supported for the current "
                "model. Set pipeline_parallel_size=1."
            )
        self._defer_scheduler_store = True
        super().__init__(vllm_config, role, kv_cache_config)
        self.hash_block_size = self.DEFAULT_HASH_BLOCK_SIZE
        self.group_layouts: dict[int, KVCacheGroupLayout] = {}
        if self._kv_cache_config is None:
            raise RuntimeError("FAWA connector requires kv_cache_config.")

        self.is_ascend_layout = False
        self.ascend_base_block_size: Optional[int] = None
        self.fa_group_ids, self.window_group_ids = [], []
        self.resume_token_alignment = 1
        self.group_metas: dict[int, KVCacheGroupMeta] = {}
        self.file_size = {}
        self._pending_fawa_loads: dict[str, FAWAPendingLoad] = {}
        self._failed_fawa_loads: set[str] = set()

        # The maximum token block size across all groups, used for aligning the number of computed tokens in the scheduler.
        self.max_token_block_size = 0
        self._init_group_metas()
        self._init_fawa_request_hasher(vllm_config, role)
        self._bind_request_block_hasher()
        self.fa_store: Optional[UcmKVStoreBaseV1] = None
        self.wa_store: Optional[UcmKVStoreBaseV1] = None
        self.requests_meta: dict[str, FAWARequestMeta] = {}
        self.wa_dump_block_wise = self.launch_config.get("wa_dump_block_wise", True)

        # PCP expands the dump-ownership domain: with PCP>1 and DCP=1 every
        # PCP peer holds a full KV replica after the step's PCP gather, so
        # exactly one of the TP*PCP workers must dump each block (same idea
        # as the TP-only dedup, spanning the PCP axis too). DCP>1 shards the
        # KV cache, so the PCP axis must not be merged there.
        self.pcp_world_size = 1
        self.pcp_rank = 0
        if (
            role == KVConnectorRole.WORKER
            and getattr(
                self._vllm_config.parallel_config,
                "prefill_context_parallel_size",
                1,
            )
            > 1
        ):
            try:
                from vllm.distributed import get_dcp_group, get_pcp_group

                if get_dcp_group().world_size == 1:
                    self.pcp_world_size = get_pcp_group().world_size
                    self.pcp_rank = get_pcp_group().rank_in_group
                else:
                    logger.warning(
                        "FAWA dump dedup keeps the TP-only domain because "
                        "DCP>1 shards the KV cache across ranks."
                    )
            except (ImportError, AssertionError):
                logger.warning(
                    "FAWA dump dedup keeps the TP-only domain because the "
                    "PCP process group is unavailable."
                )
        self.dump_owner_size = self.tp_size * self.pcp_world_size
        self.dump_owner_rank = (
            self.tp_rank % self.tp_size
        ) + self.tp_size * self.pcp_rank
        logger.info(
            "FAWA dump ownership: tp_rank=%s, pcp_rank=%s, " "dump_owner_rank=%s/%s",
            self.tp_rank,
            self.pcp_rank,
            self.dump_owner_rank,
            self.dump_owner_size,
        )

        # If the number of external hit blocks is small, it's possible that the load overhead is larger than the compute of a few blocks.
        # In that case, we can skip loading and directly compute the missed blocks, which can be faster.
        # This threshold can be tuned based on the performance characteristics of the system.
        self.load_tokens_threshold = self.launch_config.get(
            "load_tokens_threshold", 2048
        )

        if role == KVConnectorRole.SCHEDULER:
            self.fa_store = self._create_fa_store(None)
            self.wa_store = self._create_wa_store(None)

        group_meta_summary = tuple(
            {
                "group_id": meta.group_id,
                "token_block_size": meta.token_block_size,
                "tail_blocks": meta.tail_blocks,
                "tail_tokens": meta.tail_tokens,
            }
            for _, meta in sorted(self.group_metas.items())
        )
        logger.info(
            f"FAWA KV group config: fa_groups={self.fa_group_ids}, "
            f"window_groups={self.window_group_ids}, "
            f"hash_block_size={self.hash_block_size}, "
            f"transient_group_ids={sorted(self.transient_group_ids)}, "
            f"decode_dump_step_interval={self.decode_dump_step_interval}, "
            f"block_hash_cache_size={self.block_hash_cache_size}, "
            f"is_v41_layout={self.is_v41_layout}, "
            f"is_ascend_v41_layout={self.is_ascend_v41_layout}, "
            f"ascend_base_block_size={self.ascend_base_block_size}, "
            f"is_ascend_layout={self.is_ascend_layout}, "
            f"group_metas={group_meta_summary}"
        )
        logger.info("Init UCM FAWA connector.")

    def _init_fawa_request_hasher(self, vllm_config, role) -> None:
        """Keep scheduler and worker keys compatible with the upstream layout."""
        if self.is_v41_layout or self.is_ascend_layout:
            if self.is_ascend_layout:
                # EngineCore rewrites cache_config.block_size to the smallest
                # group after worker initialization. Hash the stable size
                # derived from KV groups without mutating either role's config.
                vllm_config = copy.copy(vllm_config)
                vllm_config.cache_config = copy.copy(vllm_config.cache_config)
                vllm_config.cache_config.block_size = self.ascend_base_block_size
            rank_id = (
                0
                if role == KVConnectorRole.SCHEDULER or self.is_mla
                else self.tp_rank % self.tp_size
            )
            hash_meta = (
                _build_v41_hash_meta(vllm_config, rank_id, self._kv_cache_config)
                if self.is_v41_layout
                else build_kv_hash_meta(vllm_config, rank_id)
            )
            if self.is_ascend_layout:
                hash_meta += _ascend_fawa_hash_suffix(
                    vllm_config,
                    self._kv_cache_config,
                    self.group_metas,
                    self.whole_page_sizes,
                )
            self.request_hasher = RequestHasher(hash_meta)
            if role == KVConnectorRole.SCHEDULER:
                self._seed = self.request_hasher.seed

    def get_block_size(self) -> int:
        return self.hash_block_size

    def _get_mla_dump_slice(self, dump_block_start: int = 0) -> slice:
        """Select this worker's MLA records across the TP*PCP replica domain.

        The base implementation selects by absolute block position modulo
        tp_size only. With PCP>1 (DCP=1) both PCP peers share a tp_rank, so
        both would dump the same keys into the shared store concurrently.
        The ownership domain here is TP*PCP; with PCP=1 this is identical
        to the upstream TP-only slice.
        """
        first_index = (self.dump_owner_rank - dump_block_start) % self.dump_owner_size
        return slice(first_index, None, self.dump_owner_size)

    @staticmethod
    def ascend_compression_ratio(spec) -> int:
        """Read the MLA ratio from the current or legacy Ascend spec API."""
        ratio = getattr(spec, "tokens_per_state", None)
        if ratio is None:
            ratio = getattr(spec, "compress_ratio", 1)
        return int(ratio)

    @classmethod
    def ascend_block_geometry(
        cls, spec, *, block_size_is_logical: bool | None = None
    ) -> BlockGeometry:
        """Resolve the token span and stored rows of an Ascend KV cache block.

        Current runners use num_states with tokens_per_state. Older runners
        use the Ascend storage-block helper for logical specs or report the
        physical row count directly. An explicit convention takes precedence.
        """
        nested = getattr(spec, "kv_cache_specs", None)
        if not nested and getattr(spec, "routing_specs", ()):
            nested = dict(enumerate(spec.routing_specs))
        if nested:
            layers_by_geometry: dict[BlockGeometry, list[str]] = {}
            for layer_name, member in nested.items():
                geometry = cls.ascend_block_geometry(
                    member, block_size_is_logical=block_size_is_logical
                )
                layers_by_geometry.setdefault(geometry, []).append(layer_name)
            if len(layers_by_geometry) != 1:
                details = {
                    f"(logical={g.logical}, physical={g.physical})": (
                        f"{len(names)} layers, e.g. {names[0]}"
                    )
                    for g, names in layers_by_geometry.items()
                }
                raise ValueError(
                    "All layers in one Ascend KV cache group must share one "
                    "block geometry (block_size_is_logical="
                    f"{block_size_is_logical}); got {details}."
                )
            return next(iter(layers_by_geometry))

        size = int(spec.block_size)
        ratio = cls.ascend_compression_ratio(spec)
        if min(size, ratio) <= 0:
            raise ValueError("Ascend block size and compress ratio must be positive.")
        if block_size_is_logical is None:
            if getattr(spec, "tokens_per_state", None) is not None:
                num_states = getattr(spec, "num_states", None)
                if num_states is not None:
                    if num_states <= 0 or num_states * ratio != size:
                        raise ValueError(
                            f"Inconsistent Ascend block geometry for "
                            f"{type(spec).__name__}: block_size={size}, "
                            f"tokens_per_state={ratio}, num_states={num_states}."
                        )
                    return BlockGeometry(size, int(num_states))
            block_size_is_logical = _ascend_block_size_is_logical()
        if block_size_is_logical:
            if size % ratio:
                raise ValueError(
                    "Logical block size must be divisible by compress ratio."
                )
            return BlockGeometry(size, size // ratio)
        return BlockGeometry(size * ratio, size)

    @classmethod
    def can_handle_kv_cache_config(
        cls, kv_cache_config: Optional["KVCacheConfig"]
    ) -> bool:
        """Return whether this connector supports the given hybrid KV layout."""

        if kv_cache_config is None:
            return False

        kv_cache_groups = kv_cache_config.kv_cache_groups
        spec_names = {
            type(spec).__name__
            for group in kv_cache_groups
            for spec in cls._specs_for_group(group, global_layout=True)
        }
        # HY V4 Flash also combines MLA with a sliding-window manager. Only
        # DeepSeek's compressed window layout belongs to the FAWA connector.
        DS_V4_REQUIRED_SPECS = frozenset({"SlidingWindowMLASpec"})
        gpu_support = DS_V4_REQUIRED_SPECS.issubset(spec_names) or any(
            getattr(spec, "is_window_mla", False)
            and getattr(spec, "model_version", None) in ("deepseek_v4", "deepseek_v41")
            for group in kv_cache_groups
            for spec in cls._specs_for_group(group, global_layout=True)
        )
        if gpu_support:
            return True
        return cls.can_handle_ascend_kv_cache_config(kv_cache_config)

    @classmethod
    def can_handle_ascend_kv_cache_config(
        cls, kv_cache_config: Optional["KVCacheConfig"]
    ) -> bool:
        """Return whether the KV config matches the supported Ascend FAWA layout."""

        if kv_cache_config is None:
            return False
        kv_cache_groups = kv_cache_config.kv_cache_groups
        spec_names = {
            type(spec).__name__
            for group in kv_cache_groups
            for spec in cls._specs_for_group(group, global_layout=True)
        }
        ASCEND_REQUIRED_SPECS = frozenset({"AscendSlidingWindowMLASpec"})
        npu_support = ASCEND_REQUIRED_SPECS.issubset(spec_names) or any(
            getattr(spec, "is_window_mla", False)
            and getattr(spec, "model_version", None) in ("deepseek_v4", "deepseek_v41")
            and type(getattr(spec, "source", spec)).__name__.startswith("Ascend")
            for group in kv_cache_groups
            for spec in cls._specs_for_group(group, global_layout=True)
        )
        return npu_support

    @classmethod
    def _get_ascend_base_block_size(cls, kv_cache_config: "KVCacheConfig") -> int:
        """Read the user-scale block size from the Ascend C4 FA group.

        The scheduler mutates ``vllm_config.cache_config.block_size`` to the
        smallest hybrid-group block size, while workers retain the configured
        value. The C4 full-attention group is present in both roles and keeps
        the original 32/64/128 block size, so it is the stable source here.
        """

        c4_block_sizes = set()
        for group in kv_cache_config.kv_cache_groups:
            kv_cache_spec = group.kv_cache_spec
            for spec in cls._specs_for_group(group, global_layout=True):
                if (
                    getattr(spec, "sliding_window", None) is None
                    and cls.ascend_compression_ratio(spec)
                    == cls.ASCEND_C4_COMPRESS_RATIO
                ):
                    c4_block_sizes.add(
                        cls.ascend_block_geometry(kv_cache_spec).physical
                    )

        if len(c4_block_sizes) != 1:
            raise ValueError(
                "Expected exactly one Ascend C4 full-attention block size, "
                f"got {sorted(c4_block_sizes)}."
            )
        block_size = c4_block_sizes.pop()

        if block_size not in cls.ASCEND_SUPPORTED_VLLM_BLOCK_SIZES:
            supported = sorted(cls.ASCEND_SUPPORTED_VLLM_BLOCK_SIZES)
            raise ValueError(
                f"Unsupported DeepSeek V4 Ascend block size {block_size}; "
                f"expected one of {supported}."
            )
        return block_size

    def _init_group_metas(self) -> None:
        """Classify FA/WA groups and compute their logical segment sizes."""

        groups = self._kv_cache_config.kv_cache_groups
        self.is_ascend_v41_layout = self.can_handle_ascend_kv_cache_config(
            self._kv_cache_config
        ) and any(
            getattr(spec, "model_version", None) == "deepseek_v41"
            for group in groups
            for spec in self._specs_for_group(group, global_layout=True)
        )
        if self.can_handle_ascend_kv_cache_config(self._kv_cache_config):
            self.is_ascend_layout = True
            if not self.is_ascend_v41_layout:
                self.ascend_base_block_size = self._get_ascend_base_block_size(
                    self._kv_cache_config
                )
                self.hash_block_size = (
                    self.ascend_base_block_size * self.ASCEND_C4_COMPRESS_RATIO
                )

        self.transient_group_ids = {
            group_id
            for group_id, group in enumerate(groups)
            if not getattr(group, "enable_kv_transfer", True)
            or not getattr(group.kv_cache_spec, "prefix_cacheable", True)
        }
        self.prefix_replay_tokens = max(
            (
                getattr(group.kv_cache_spec, "prefix_replay_tokens", 0)
                for group in groups
            ),
            default=0,
        )
        hf_config = self._vllm_config.model_config.hf_config
        self.is_v41_layout = bool(
            self.is_ascend_v41_layout
            or getattr(hf_config, "kv_source_layer_ids", None)
            or getattr(hf_config, "index_source_layer_ids", None)
        )
        self.fa_group_ids, self.window_group_ids = [], []
        layer_compress_ratios = _get_compress_ratios(hf_config)
        if not layer_compress_ratios:
            raise ValueError("FAWA requires DeepSeek V4 KV cache compression ratios.")
        compressed_ratios = {int(ratio) for ratio in layer_compress_ratios}
        self.is_v41_layout |= compressed_ratios.issubset({0, 1, 2}) and bool(
            compressed_ratios & {1, 2}
        )
        if self.is_ascend_v41_layout:
            parallel = getattr(self._vllm_config, "parallel_config", None)
            if any(
                getattr(parallel, name, 1) != 1
                for name in (
                    "pipeline_parallel_size",
                    "decode_context_parallel_size",
                )
            ):
                # PCP>1 is allowed here: after the step's PCP gather every PCP
                # peer holds a full KV replica and FAWA dump ownership already
                # spans TP*PCP (see dump_owner_size), so each block is stored
                # once. DCP shards the KV cache, so DCP>1 stays rejected.
                raise ValueError("Ascend V4.1 UCM currently requires PP=DCP=1.")
            self.whole_page_sizes = _ascend_v41_whole_page_sizes(self._kv_cache_config)
            # Ascend already expresses block_size in original tokens. Use a
            # complete logical page, even when the engine hashes finer chunks.
            block_sizes = {
                group.kv_cache_spec.block_size
                for group in groups
                if any(name.endswith(".long_kv_cache") for name in group.layer_names)
            }
            if len(block_sizes) != 1 or next(iter(block_sizes)) <= 0:
                raise ValueError(
                    "Ascend V4.1 needs one positive logical FA block size."
                )
            self.hash_block_size = self.ascend_base_block_size = block_sizes.pop()
            for group_id, group in enumerate(groups):
                replay_tokens = max(
                    getattr(spec, "prefix_replay_tokens", 0)
                    for spec in [group.kv_cache_spec, *self._specs_for_group(group)]
                )
                if not replay_tokens:
                    continue
                if group_id not in self.transient_group_ids:
                    raise ValueError(
                        "Ascend V4.1 replay groups must not be prefix-cacheable."
                    )
                self.prefix_replay_tokens = max(
                    self.prefix_replay_tokens, replay_tokens
                )
                replay_block = group.kv_cache_spec.block_size
                if replay_block <= 0 or self.hash_block_size % replay_block:
                    raise ValueError(
                        "Ascend V4.1 bounded replay needs UCM hits aligned to "
                        f"the replayed SWA block: hash_block_size="
                        f"{self.hash_block_size}, swa_block_size={replay_block}."
                    )
        else:
            self.whole_page_sizes = (
                _v41_whole_page_sizes(self._kv_cache_config)
                if self.is_v41_layout
                else {}
            )
        if self.is_v41_layout and not self.is_ascend_v41_layout:
            if resolve_kv_cache_block_sizes is None:
                raise RuntimeError(
                    "DeepSeek V4.1 requires vLLM's "
                    "resolve_kv_cache_block_sizes helper."
                )
            try:
                resolved = resolve_kv_cache_block_sizes(
                    self._kv_cache_config, self._vllm_config
                )
                if not (
                    isinstance(resolved, tuple)
                    and len(resolved) == 2
                    and all(isinstance(size, int) and size > 0 for size in resolved)
                ):
                    raise TypeError(
                        "expected (scheduler_block_size, hash_block_size), "
                        f"got {resolved!r}"
                    )
                # Whole-page transfer uses scheduler alignment, not finer hashes.
                self.hash_block_size = int(
                    resolved[0] if self.whole_page_sizes else resolved[1]
                )
            except Exception as exc:
                raise RuntimeError(
                    "Unable to resolve DeepSeek V4.1 scheduler hash block size "
                    "with resolve_kv_cache_block_sizes."
                ) from exc
        for group_id, group in enumerate(groups):
            kv_cache_spec = group.kv_cache_spec
            # Use the representative spec when vLLM wraps multiple layer specs.
            nested_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
            spec = next(iter(nested_specs.values())) if nested_specs else kv_cache_spec
            if group_id in self.transient_group_ids:
                # Keep a metadata entry so scheduler/worker tuples retain the
                # vLLM group index, but never put the transient ring in a store.
                self.group_metas[group_id] = KVCacheGroupMeta(
                    group_id, kv_cache_spec.block_size, 0, 0
                )
                continue
            window_size = getattr(spec, "sliding_window", None)
            token_block_size = kv_cache_spec.block_size
            if self.is_ascend_layout and not self.is_ascend_v41_layout:
                # Ascend compressed groups expose a logical block span scaled by
                # the compression ratio.
                geometry = self.ascend_block_geometry(kv_cache_spec)
                token_block_size = geometry.logical
                logger.info(
                    f"FAWA Ascend group {group_id} block geometry: "
                    f"spec.block_size={kv_cache_spec.block_size}, "
                    f"logical={geometry.logical}, physical={geometry.physical}"
                )

            if window_size is None:
                if self.whole_page_sizes and token_block_size != self.hash_block_size:
                    raise ValueError(
                        "UCM V4.1 whole-page transfer requires FA group blocks "
                        "to match the scheduler alignment."
                    )
                # FA groups store one canonical hash block per row.
                tail_tokens = self.hash_block_size
                self.fa_group_ids.append(group_id)
            else:
                tensor_name = group.layer_names[0]
                if self.is_ascend_v41_layout or tensor_name.split(".")[-1] in [
                    "swa_cache"
                ]:
                    # SWA caches keep the full sliding-window tail.
                    tail_tokens = window_size
                else:
                    # Compressor state caches keep only the uncompressed tail.
                    layer_index = extract_layer_index(tensor_name)
                    tail_tokens = window_size - layer_compress_ratios[layer_index]

                self.window_group_ids.append(group_id)

            if self.is_ascend_v41_layout and window_size is not None:
                tail_tokens = round_up(tail_tokens, token_block_size)
            tail_blocks = max(tail_tokens // token_block_size, 1)
            if self.is_ascend_v41_layout and self.hash_block_size % token_block_size:
                raise ValueError(
                    "Ascend V4.1 hits must align to every persistent group."
                )
            self.max_token_block_size = max(self.max_token_block_size, token_block_size)
            self.group_metas[group_id] = KVCacheGroupMeta(
                group_id=group_id,
                token_block_size=token_block_size,
                tail_blocks=tail_blocks,
                tail_tokens=tail_tokens,
            )
        logger.info_once(
            f"max token_block_size of all groups: {self.max_token_block_size}"
        )
        if (
            self.max_token_block_size
            and self.max_token_block_size % self.hash_block_size != 0
        ):
            raise ValueError(
                f"Maximum token block size {self.max_token_block_size} must be "
                f"divisible by hash block size {self.hash_block_size}."
            )
        if self.is_v41_layout:
            # The transient compressor state is deliberately not persisted.
            # A request resumed from an external FAWA hit must therefore start
            # at a complete compression group so the first new token does not
            # consume a missing predecessor from that ring.
            compression_granularities = (
                [r for r in compressed_ratios if r > 0]
                if self.is_ascend_v41_layout
                else []
            )
            for group in groups:
                for spec in self._specs_for_group(group):
                    granularity = getattr(spec, "tokens_per_state", None)
                    if granularity is None:
                        granularity = getattr(spec, "compress_ratio", 1)
                    if isinstance(granularity, int) and granularity > 0:
                        compression_granularities.append(granularity)
            self.resume_token_alignment = math.lcm(*compression_granularities)
            if self.hash_block_size % self.resume_token_alignment:
                raise ValueError(
                    "DeepSeek V4.1 hash block size must be divisible by the "
                    "KV compression group size: "
                    f"hash_block_size={self.hash_block_size}, "
                    f"compression_group_size={self.resume_token_alignment}."
                )
            if (
                self.is_ascend_v41_layout
                and self.prefix_replay_tokens % self.resume_token_alignment
            ):
                raise ValueError(
                    "DeepSeek V4.1 bounded replay window must be divisible by "
                    "the KV compression group size: "
                    f"prefix_replay_tokens={self.prefix_replay_tokens}, "
                    f"compression_group_size={self.resume_token_alignment}."
                )
        # Ascend V4 and V4.1 use runtime page payloads, including FP8 and
        # TurboQuant. Worker-published sizes remain authoritative for GC when
        # the scheduler has only representative (flattened) layer specs.
        if self.is_v41_layout or self.is_ascend_layout:
            self.file_size = self._derive_v41_file_sizes(groups)
            logger.info(
                "FAWA UCM groups: excluded=%s, windows=%s, replay_tokens=%s",
                sorted(self.transient_group_ids),
                self.window_group_ids,
                self.prefix_replay_tokens,
            )
            return

        # get file size for block gc
        if len(layer_compress_ratios) < 61:
            # for dsv4 flash
            num_c4a_layers = 21
            num_c128a_layers = 20
            # TODO only support for dp tp
            num_total_layers = 43
        else:
            # for dsv4 pro
            num_c4a_layers = 30
            num_c128a_layers = 31
            num_total_layers = 61

        if (
            self._vllm_config.speculative_config is not None
            and self._vllm_config.speculative_config.num_speculative_tokens > 0
        ):
            num_total_layers += 1

        # TODO we should get file size in worker thread
        self.file_size["FA"] = (37376 + 8448) * num_c4a_layers + 1168 * num_c128a_layers
        self.file_size["WA"] = (37376 * 2) * num_total_layers + (
            8192 + 32768
        ) * num_c4a_layers
        self.file_size["FA"] = round_up(self.file_size["FA"], 4096)
        self.file_size["WA"] = round_up(self.file_size["WA"], 4096)

    @staticmethod
    def _specs_for_group(group, *, global_layout=False) -> list[object]:
        spec = group.kv_cache_spec
        if global_layout and hasattr(spec, "routing_specs"):
            return list(spec.routing_specs)
        nested = getattr(spec, "kv_cache_specs", None)
        if nested:
            missing = [name for name in group.layer_names if name not in nested]
            if missing:
                raise ValueError(
                    f"KV cache group is missing specs for layers {missing!r}."
                )
            return [nested[name] for name in group.layer_names]
        return [spec] * len(group.layer_names)

    def _derive_v41_file_sizes(self, groups) -> dict[str, int]:
        """Estimate FAWA record sizes from layer specs, not model layer counts."""
        sizes = {"FA": 0, "WA": 0}
        for group_id, group in enumerate(groups):
            if group_id in self.transient_group_ids:
                continue
            if group_id in self.fa_group_ids:
                label = "FA"
            elif group_id in self.window_group_ids:
                label = "WA"
            else:
                raise ValueError(
                    f"FAWA persistent group {group_id} is neither FA nor WA."
                )
            payload = 0
            meta = self.group_metas[group_id]
            if meta.tail_tokens == 0:
                continue
            if meta.tail_blocks <= 0:
                raise ValueError(
                    f"FAWA group {group_id} has invalid tail metadata: {meta}"
                )
            segment_tokens = meta.tail_tokens // meta.tail_blocks
            if segment_tokens <= 0 or meta.tail_tokens % meta.tail_blocks:
                raise ValueError(
                    f"FAWA group {group_id} has invalid tail metadata: {meta}"
                )
            if getattr(self, "whole_page_sizes", None):
                if segment_tokens != meta.token_block_size:
                    raise ValueError("UCM FAWA cannot store a partial padded page.")
                payload = sum(
                    self.whole_page_sizes[name]
                    for name in group.layer_names
                    if not getattr(self, "is_ascend_v41_layout", False)
                    or name in self.whole_page_sizes
                )
                sizes[label] += payload * meta.tail_blocks
                continue
            for spec in self._specs_for_group(group):
                # Ascend indexer specs include scales in real_page_size_bytes;
                # the inherited unpadded property may describe only K values.
                page_attributes = (
                    (
                        "real_page_size_bytes",
                        "unpadded_page_size_bytes",
                        "page_size_bytes",
                    )
                    if getattr(self, "is_ascend_layout", False)
                    else (
                        "unpadded_page_size_bytes",
                        "real_page_size_bytes",
                        "page_size_bytes",
                    )
                )
                page_size = next(
                    (
                        getattr(spec, name, None)
                        for name in page_attributes
                        if getattr(spec, name, None) is not None
                    ),
                    None,
                )
                if page_size is None:
                    raise ValueError(
                        f"FAWA group {group_id} layer spec {type(spec).__name__} "
                        "has no page-size byte attribute."
                    )
                spec_block_size = getattr(spec, "block_size", None)
                if getattr(self, "is_ascend_layout", False) and not getattr(
                    self, "is_ascend_v41_layout", False
                ):
                    spec_block_size = self.ascend_block_geometry(spec).logical
                if not isinstance(spec_block_size, int) or spec_block_size <= 0:
                    raise ValueError(
                        f"FAWA group {group_id} has invalid spec block size "
                        f"{spec_block_size!r}."
                    )
                numerator = int(page_size) * segment_tokens
                if numerator % spec_block_size:
                    raise ValueError(
                        f"FAWA group {group_id} page payload {page_size} does "
                        f"not scale evenly for segment_tokens={segment_tokens} "
                        f"and spec.block_size={spec_block_size}."
                    )
                payload += numerator // spec_block_size
            sizes[label] += payload * meta.tail_blocks
        return {label: round_up(size, 4096) for label, size in sizes.items()}

    def _create_fa_store(
        self,
        group_layouts: Optional[dict[int, KVCacheGroupLayout]],
        cpu_affinity_cores: Optional[list[int]] = None,
    ) -> UcmKVStoreBaseV1:
        """Create the backing store used for full-attention rows."""

        tensor_size_list = None
        if self._role == KVConnectorRole.WORKER:
            if group_layouts is None:
                raise RuntimeError("Worker FA store needs layouts.")
            tensor_size_list = self._store_tensor_size_list(
                group_layouts,
                self.fa_group_ids,
            )
        return self._create_store(
            label="FA",
            store_suffix="fa",
            tensor_size_list=tensor_size_list,
            cpu_affinity_cores=cpu_affinity_cores,
        )

    def _create_wa_store(
        self,
        group_layouts: Optional[dict[int, KVCacheGroupLayout]],
        cpu_affinity_cores: Optional[list[int]] = None,
    ) -> Optional[UcmKVStoreBaseV1]:
        """Create the backing store used for window-tail rows."""

        if not self.window_group_ids:
            return None
        tensor_size_list = None
        if self._role == KVConnectorRole.WORKER:
            if group_layouts is None:
                raise RuntimeError("Worker WA store needs layouts.")
            tensor_size_list = self._store_tensor_size_list(
                group_layouts,
                self.window_group_ids,
            )
        return self._create_store(
            label="WA",
            store_suffix="wa",
            tensor_size_list=tensor_size_list,
            cpu_affinity_cores=cpu_affinity_cores,
        )

    def _base_store_config(
        self,
        store_suffix: str,
    ) -> tuple[str, Optional[str], dict[str, object]]:
        """Build a namespaced UCM store config for either FA or WA data."""

        if len(self.connector_configs) != 1:
            raise RuntimeError(
                f"Expected exactly one connector config, "
                f"but got {len(self.connector_configs)}: "
                f"{self.connector_configs}"
            )

        name = self.connector_configs[0]["ucm_connector_name"]
        module_path = self.connector_configs[0].get("ucm_connector_module_path", None)
        config = copy.deepcopy(self.connector_configs[0]["ucm_connector_config"])
        config.setdefault("store_pipeline", "Cache|Empty")
        config["tensor_layout"] = "hma"
        config.setdefault("share_buffer_enable", self.is_mla)
        if isinstance(config.get("storage_backends"), str):
            config["storage_backends"] = [
                path for path in config["storage_backends"].split(":")
            ]
        config["unique_id"] = f"{self.unique_id}_fawa_{store_suffix}"
        self._namespace_storage_backends(config, store_suffix)
        config["posix_gc_enable"] = self._gc_owner
        if config.get("posix_capacity_gb", None) is not None:
            config["posix_capacity_gb"] = int(config["posix_capacity_gb"]) // (
                2 if getattr(self, "window_group_ids", (0,)) else 1
            )
        return name, module_path, config

    @staticmethod
    def _namespace_storage_backends(
        config: dict[str, object],
        store_suffix: str,
    ) -> None:
        """Place FA and WA store files in separate backend subdirectories."""

        backends = config.get("storage_backends")
        if not isinstance(backends, list):
            return
        namespaced_backends: list[str] = []
        for backend in backends:
            if not os.path.isdir(str(backend)):
                raise FileNotFoundError(
                    f"Storage backend path does not exist: {backend}"
                )
            backend_path = os.path.join(str(backend), f"fawa_{store_suffix}")
            os.makedirs(backend_path, exist_ok=True)
            namespaced_backends.append(backend_path)
        config["storage_backends"] = namespaced_backends

    def _store_gpu_buffers(
        self, group_ids: tuple[int, ...]
    ) -> tuple[list[int], list[int]]:
        """Register backing allocations, including padding and aliased page views."""

        regions: dict[int, int] = {}
        for group_id in group_ids:
            layout = self.group_layouts.get(group_id)
            if layout is None:
                continue
            for cache in layout.kvcaches.values():
                tensors = (cache,) if isinstance(cache, torch.Tensor) else cache
                for tensor in tensors:
                    # numel() omits page-stride gaps and view offsets. The storage
                    # contains every physical byte addressed by these KV views.
                    storage = tensor.untyped_storage()
                    addr, size = int(storage.data_ptr()), int(storage.nbytes())
                    if addr and size:
                        regions[addr] = max(regions.get(addr, 0), size)
        return list(regions), list(regions.values())

    def _create_store(
        self,
        label: str,
        store_suffix: str,
        tensor_size_list: Optional[list[int]],
        cpu_affinity_cores: Optional[list[int]] = None,
    ) -> UcmKVStoreBaseV1:
        """Instantiate one UCM store with worker tensor layout metadata."""

        name, module_path, config = self._base_store_config(store_suffix)
        config["local_rank_size"] = self._get_world_size()
        self._configure_numa_placement(config)
        config["device_id"] = (
            self.device_id if self._role == KVConnectorRole.WORKER else -1
        )
        if label == "WA":
            # WA loads one boundary snapshot per request.
            config.setdefault("cache_load_exclusive_buffer_number", 512)
        configure_cache_capacity(
            config, store=label, wa_store=bool(self.window_group_ids)
        )
        if label == "FA":
            config.setdefault("cache_io_aggregation", True)
        else:
            config["cache_io_aggregation"] = False
        if self._role == KVConnectorRole.WORKER:
            if tensor_size_list is None:
                raise RuntimeError(f"Worker FAWA {label} store needs tensor sizes.")
            group_ids = self.fa_group_ids if label == "FA" else self.window_group_ids
            buffer_addrs, buffer_sizes = self._store_gpu_buffers(group_ids)
            config["gpu_kv_buffer_addrs"] = buffer_addrs
            config["gpu_kv_buffer_sizes"] = buffer_sizes
            if self.is_v41_layout:
                # CacheStore prefers a scalar tensor_size over tensor_size_list.
                # Packed V4.1 pages need their per-segment sizes preserved.
                config.pop("tensor_size", None)
            config["tensor_size_list"] = tensor_size_list
            # io_direct requires shard and block sizes to be 4KB aligned.
            aligned_size = 4096
            padded_size = round_up(sum(tensor_size_list), aligned_size)
            config["shard_size"] = padded_size
            config["block_size"] = padded_size
            if self.file_size[label] != padded_size and self.is_v41_layout:
                raise ValueError(
                    f"V4.1 FAWA {label} payload mismatch: scheduler derived "
                    f"{self.file_size[label]} bytes, worker layout padded to "
                    f"{padded_size} bytes from tensor_size_list={tensor_size_list}."
                )
            if self.file_size[label] != padded_size and not self.is_v41_layout:
                logger.info_once(
                    f"GC file size of {label} does not match real file size. "
                    f"Worker: {padded_size}, Scheduler: {self.file_size[label]}"
                )
            gc_size = _get_store_gc_block_size(
                str(config.get("store_pipeline", "")),
                tensor_size_list,
                padded_size,
                padded_size,
            )
            # Count load/save metrics with the same per-record size as GC.
            self.file_size[label] = gc_size
            self._publish_block_size(gc_size, store_suffix=store_suffix)
            if cpu_affinity_cores:
                config["cpu_affinity_cores"] = list(cpu_affinity_cores)
        else:
            if self._gc_owner:
                # EngineCore finishes worker KV cache registration (which
                # publishes this size) synchronously before it creates the
                # scheduler. The file is keyed by the worker's ppid, which
                # equals the EngineCore pid only for the multiproc executor;
                # Ray and external_launcher keep the layer-count estimate.
                size = _scheduler_read_block_size(
                    store_suffix=store_suffix,
                )
                if size is not None:
                    self.file_size[label] = size
                else:
                    logger.warning(
                        f"FAWA {label} worker-published record size not found "
                        "(expected with Ray or external_launcher); falling "
                        f"back to estimated block_size {self.file_size[label]}."
                    )
            config["block_size"] = self.file_size[label]
        logger.info(
            f"create FAWA {label} {name} with config: "
            f"{self._summarize_store_config(config)}"
        )
        store = UcmConnectorFactoryV1.create_connector(name, config, module_path)
        if self._role == KVConnectorRole.WORKER:
            export_kv_cache_metadata(self, label, config)
        return store

    def _get_stores(self) -> list[UcmKVStoreBaseV1]:
        return [
            s
            for s in (getattr(self, "fa_store", None), getattr(self, "wa_store", None))
            if s is not None
        ]

    @staticmethod
    def _summarize_store_config(config: dict[str, object]) -> dict[str, object]:
        """Return a log-friendly store config without dumping large size lists."""

        summary = dict(config)
        # CacheStore initialization logs the runtime IO aggregation configuration.
        summary.pop("cache_io_aggregation", None)
        tensor_size_list = summary.pop("tensor_size_list", None)
        if tensor_size_list is not None:
            tensor_sizes = [int(size) for size in tensor_size_list]
            summary["tensor_count"] = len(tensor_sizes)
            summary["tensor_bytes"] = sum(tensor_sizes)
        return summary

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        self.kv_caches = kv_caches
        self.device = create_device()

        enable_affinity = _use_ucm_connector_cpu_affinity()
        worker_cores, store_cores = (
            self.device.split_cores(self.device_id) if enable_affinity else (None, None)
        )

        standardized_layers = {
            layer
            for raw_tensor in self._kv_cache_config.kv_cache_tensors
            for layer in (getattr(raw_tensor, "layers", None) or ())
        }
        for group_id, group_spec in enumerate(self._kv_cache_config.kv_cache_groups):
            if group_id in self.transient_group_ids:
                continue
            group_caches: dict[str, torch.Tensor] = {}
            for layer_name in group_spec.layer_names:
                if (
                    self.is_ascend_v41_layout
                    and layer_name not in self.whole_page_sizes
                ):
                    continue
                if isinstance(kv_caches[layer_name], torch.Tensor):
                    group_caches[layer_name] = kv_caches[layer_name]
                else:
                    group_caches[layer_name] = tuple(kv_caches[layer_name])
            # Ascend DSV4 keeps native [B, N, H, C] views (including separate
            # indexer value/scale views), even with descriptor.layers present.
            # GPU unified views use the standardized [B, H, N, C] path below.
            standardized_layout = not self.is_ascend_layout and any(
                layer_name in standardized_layers
                for layer_name in group_spec.layer_names
            )
            layout = KVCacheGroupLayout(
                group_caches,
                is_ascend_layout=self.is_ascend_layout,
                expected_block_size=(
                    self.ascend_block_geometry(group_spec.kv_cache_spec).physical
                    if self.is_ascend_layout and not self.is_ascend_v41_layout
                    else group_spec.kv_cache_spec.block_size
                ),
                standardized_layout=standardized_layout,
                expected_tokens_per_state=1,
                expected_tokens_per_state_by_layer=(
                    _group_tokens_per_state_by_layer(group_spec)
                    if standardized_layout
                    else None
                ),
                physical_layout_by_layer=(
                    _group_physical_layout_by_layer(group_spec)
                    if standardized_layout
                    else None
                ),
                whole_page_sizes_by_layer=(
                    {name: self.whole_page_sizes[name] for name in group_caches}
                    if self.whole_page_sizes
                    else None
                ),
            )
            self.group_layouts[group_id] = layout

        self.store = self._create_fa_store(self.group_layouts, store_cores)
        self.fa_store = self.store
        self.wa_store = self._create_wa_store(self.group_layouts, store_cores)

        if worker_cores:
            try:
                os.sched_setaffinity(0, worker_cores)
                logger.info(f"[VLLM CPU Affinity] Worker bound to cores {worker_cores}")
            except Exception as e:
                logger.warning(f"Failed to bind worker: {e}")

    def _store_tensor_size_list(
        self,
        group_layouts: dict[int, KVCacheGroupLayout],
        group_ids: tuple[int, ...],
    ) -> list[int]:
        """Build the per-tensor byte-size vector expected by UCM stores."""

        tensor_size_list: list[int] = []
        for group_id in group_ids:
            layout = group_layouts.get(group_id)
            if layout is None:
                continue
            meta = self.group_metas[group_id]

            if not meta.tail_tokens:
                continue

            segment_tokens = meta.tail_tokens // meta.tail_blocks

            for _ in range(meta.tail_blocks):
                segment_sizes = layout.segment_tensor_size_list(
                    segment_tokens,
                    meta.token_block_size,
                )
                tensor_size_list.extend(segment_sizes)
        if not tensor_size_list:
            group_label = (
                "FA"
                if group_ids == self.fa_group_ids
                else "WA" if group_ids == self.window_group_ids else str(group_ids)
            )
            raise RuntimeError(f"Worker FAWA {group_label} layout is empty.")
        return tensor_size_list

    def _lookup_external_hit_blocks(self, external_keys: list[bytes]) -> int:
        """Find the longest reusable prefix present in both FA and WA stores."""

        if self.fa_store is None:
            raise RuntimeError("FA store is not initialized.")
        if self.window_group_ids and self.wa_store is None:
            raise RuntimeError("WA store is not initialized.")
        fa_hit_blocks = (
            self._rank_consistency.lookup_on_prefix(self.fa_store, external_keys) + 1
        )
        if fa_hit_blocks <= 0:
            return 0
        if not self.window_group_ids:
            return fa_hit_blocks

        # WA rows represent window boundary state, so they are not required to
        # form a prefix. Search only inside the FA-contiguous hit range and use
        # the latest boundary that exists.
        wa_keys = external_keys[:fa_hit_blocks]
        reverse_idx = self._rank_consistency.lookup_on_reverse(self.wa_store, wa_keys)
        if reverse_idx < 0:
            return 0
        return reverse_idx + 1

    def _prefetch_hit_key_hotness(
        self,
        fa_hbm_hit_keys: list[bytes],
        all_hit_keys: list[bytes],
    ) -> None:
        """Best-effort GC hotness update for FAWA's two backing stores.

        External FA keys are already touched by ``lookup_on_prefix``, so the
        FA store only needs the local-HBM prefix that lookup did not inspect.
        WA uses ``lookup_on_reverse``, which touches only the selected boundary;
        update every reusable boundary key so sparse WA snapshots age together
        with the corresponding FA prefix. Missing sparse WA files are harmless:
        store ``prefetch`` is a hint and Posix simply ignores a failed ``utime``.
        """

        if self.fa_store is None:
            raise RuntimeError("FA store is not initialized.")
        if self.window_group_ids and self.wa_store is None:
            raise RuntimeError("WA store is not initialized.")

        updates = (
            ("FA", self.fa_store, fa_hbm_hit_keys),
            ("WA", self.wa_store, all_hit_keys),
        )
        for label, store, keys in updates:
            if store is None or not keys:
                continue
            try:
                store.prefetch(keys)
            except Exception as e:
                # Prefetch is only a GC hotness hint. A failure must not turn a
                # valid cache hit into a scheduler-side miss.
                logger.warning(
                    f"FAWA {label} hotness update failed. " f"{type(e).__name__}: {e}"
                )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        # A fresh lookup follows preemption/rescheduling; the previous
        # allocation's one-shot async dispatch must not suppress this attempt.
        self._pending_async_load_dispatches.pop(request.request_id, None)
        self._async_load_req_ids.discard(request.request_id)
        if getattr(self, "_is_kv_consumer", False):
            prev_meta = self.requests_meta.pop(request.request_id, None)
            self._release_pinned_wa_tail(prev_meta)
            kv_params = getattr(request, "kv_transfer_params", None)
            peer_dump_wa = (
                kv_params.get("ucm_dump_wa") if isinstance(kv_params, dict) else None
            )
            dump_wa = bool(self.window_group_ids) and (
                bool(peer_dump_wa) if peer_dump_wa is not None else True
            )
            if request.status == RequestStatus.PREEMPTED:
                resumed_req_ids = getattr(self, "_resumed_req_ids", None)
                if resumed_req_ids is None:
                    resumed_req_ids = self._resumed_req_ids = set()
                resumed_req_ids.add(request.request_id)
            if (
                not self.use_decode_offload
                or request.num_tokens <= self.persist_token_threshold
            ):
                return 0, False
            assert self.request_block_hasher is not None
            canonical_hashes = restore_prompt_hashes_from_transfer_params(
                request,
                self.hash_block_size,
                getattr(self, "request_hasher", None),
            )
            try:
                if canonical_hashes is None:
                    canonical_hashes = self.request_block_hasher(request)
                elif (
                    len(request.all_token_ids)
                    >= (len(canonical_hashes) + 1) * self.hash_block_size
                ):
                    canonical_hashes.extend(
                        self.request_block_hasher(request, canonical_hashes)
                    )
            except Exception as e:
                logger.error(
                    f"request {request.request_id} hash error. "
                    f"{type(e).__name__}: {e}"
                )
                return 0, False
            prompt_tokens = getattr(request, "num_prompt_tokens", request.num_tokens)
            prompt_full_blocks = min(
                prompt_tokens // self.hash_block_size,
                len(canonical_hashes),
            )
            next_dump_block = prompt_full_blocks
            last_wa_dump_block = prompt_full_blocks
            if isinstance(prev_meta, FAWARequestMeta):
                next_dump_block = max(next_dump_block, prev_meta.next_dump_block)
                last_wa_dump_block = max(
                    last_wa_dump_block, getattr(prev_meta, "last_wa_dump_block", 0)
                )
                dump_wa = dump_wa and prev_meta.dump_wa
            self.requests_meta[request.request_id] = FAWARequestMeta(
                ucm_block_ids=canonical_hashes,
                hbm_hit_block_num=0,
                total_hit_block_num=0,
                num_token_ids=prompt_tokens,
                token_processed=max(
                    num_computed_tokens, prompt_full_blocks * self.hash_block_size
                ),
                request=request,
                next_dump_block=next_dump_block,
                dump_wa=dump_wa,
                last_wa_dump_block=last_wa_dump_block,
            )
            logger.info_once(
                "FAWA kv_consumer decode offload active: dump_wa=%s, "
                "window_groups=%s, decode_dump_step_interval=%s, "
                "block_hash_cache_size=%s",
                dump_wa,
                tuple(self.window_group_ids),
                getattr(self, "decode_dump_step_interval", 1),
                getattr(self, "block_hash_cache_size", 0),
            )
            return 0, False
        if request.request_id in self.requests_meta:
            self._release_pinned_wa_tail(self.requests_meta.pop(request.request_id))
        if request.status == RequestStatus.PREEMPTED:
            # Remember the preemption edge: older vLLM re-admits the request
            # through scheduled_cached_reqs, newer releases through
            # scheduled_new_reqs and no longer flag it on CachedRequestData.
            resumed_req_ids = getattr(self, "_resumed_req_ids", None)
            if resumed_req_ids is None:
                resumed_req_ids = self._resumed_req_ids = set()
            resumed_req_ids.add(request.request_id)
        if self._skip_failed_load(request.request_id):
            return 0, False
        wa_hbm_hit_block_num = num_computed_tokens // self.hash_block_size
        wa_computed_tokens = wa_hbm_hit_block_num * self.hash_block_size

        if request.num_tokens <= self.persist_token_threshold:
            return 0, False
        skip_external_load = request.num_tokens <= (
            wa_computed_tokens + self.load_tokens_threshold
        )
        use_decode_offload = getattr(self, "use_decode_offload", False)
        if skip_external_load and not use_decode_offload and wa_hbm_hit_block_num <= 0:
            return 0, False

        assert self.request_block_hasher is not None
        try:
            canonical_hashes = self.request_block_hasher(request)
        except Exception as e:
            logger.error(
                f"request {request.request_id} hash error. " f"{type(e).__name__}: {e}"
            )
            return 0, False
        fa_hbm_hit_keys = canonical_hashes[:wa_hbm_hit_block_num]

        # A full prompt hit must leave its final complete hash block for the
        # model to compute.  The corresponding WA row is a snapshot *after*
        # that block; loading it and resuming inside the block would require
        # the transient compressor ring state that is intentionally not
        # persisted.  For a partial final block, every canonical hash ends
        # strictly before EOS and remains eligible for reuse.
        eligible_block_count = (
            (request.num_tokens - 1) // self.hash_block_size
            if self.is_v41_layout
            else len(canonical_hashes)
        )
        external_keys = (
            []
            if skip_external_load
            else canonical_hashes[wa_hbm_hit_block_num:eligible_block_count]
        )
        # Even when no external load is worthwhile, the local-HBM prefix is a
        # cache hit and should remain hot in both FAWA backing stores.
        if not external_keys:
            self._prefetch_hit_key_hotness(fa_hbm_hit_keys, fa_hbm_hit_keys)
            if self.use_decode_offload:
                self.requests_meta[request.request_id] = FAWARequestMeta(
                    ucm_block_ids=canonical_hashes,
                    hbm_hit_block_num=wa_hbm_hit_block_num,
                    total_hit_block_num=wa_hbm_hit_block_num,
                    num_token_ids=request.num_tokens,
                    token_processed=num_computed_tokens,
                    request=request,
                    next_dump_block=wa_hbm_hit_block_num,
                    last_wa_dump_block=wa_hbm_hit_block_num,
                )
            return 0, False

        external_hit_blocks = 0
        if external_keys:
            try:
                external_hit_blocks = self._lookup_external_hit_blocks(external_keys)
            except Exception as e:
                logger.error(
                    f"request {request.request_id} FAWA lookup error. "
                    f"{type(e).__name__}: {e}"
                )
                self._record_counter("connector_lookup_errors_total")

        total_hit_block_num = wa_hbm_hit_block_num + external_hit_blocks
        if (
            getattr(self, "prefix_replay_tokens", 0)
            and total_hit_block_num * self.hash_block_size <= self.prefix_replay_tokens
        ):
            # The scheduler discards hits that would be replayed in full.
            wa_hbm_hit_block_num = external_hit_blocks = total_hit_block_num = 0
            wa_computed_tokens = 0
        self._prefetch_hit_key_hotness(
            fa_hbm_hit_keys,
            canonical_hashes[:total_hit_block_num],
        )
        num_total_hit_tokens = (
            external_hit_blocks * self.hash_block_size + wa_computed_tokens
        )
        external_hit_tokens = max(0, num_total_hit_tokens - num_computed_tokens)
        if not self.is_v41_layout and num_total_hit_tokens == request.num_tokens:
            external_hit_tokens = max(0, external_hit_tokens - 1)

        if external_hit_blocks * self.hash_block_size <= self.load_tokens_threshold:
            external_hit_tokens = 0
            num_total_hit_tokens = num_computed_tokens
            # let wa_hbm_hit_block_num equal to total_hit_block_num,so no need to load external blocks
            wa_hbm_hit_block_num += external_hit_blocks

        # TODO :for HMA, vllm should offer all kv group's prefix block hits，so that more FA blocks can be reused
        self.requests_meta[request.request_id] = FAWARequestMeta(
            ucm_block_ids=canonical_hashes,
            hbm_hit_block_num=wa_hbm_hit_block_num,
            total_hit_block_num=total_hit_block_num,
            num_token_ids=request.num_tokens,
            token_processed=num_total_hit_tokens,
            request=request if getattr(self, "use_decode_offload", False) else None,
            next_dump_block=total_hit_block_num,
            last_wa_dump_block=total_hit_block_num,
        )
        logger.info_once(
            f"FAWA request_id: {request.request_id}, "
            f"total tokens: {request.num_tokens}, "
            f"hit hbm tokens: {num_computed_tokens}, "
            f"hit external tokens: {external_hit_tokens}, "
            f"load blocks: {total_hit_block_num - wa_hbm_hit_block_num}, "
            f"dump blocks: {len(canonical_hashes) - total_hit_block_num}, "
        )
        return external_hit_tokens, self.use_prefetch and external_hit_tokens > 0

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if getattr(self, "_is_kv_consumer", False):
            return
        req_meta = self.requests_meta.get(request.request_id)
        if not isinstance(req_meta, FAWARequestMeta):
            return
        if num_external_tokens <= 0:
            # Drop a rejected lookup and keep the prefix of a promoted load.
            if (
                request.request_id not in self._async_load_req_ids
                and req_meta.total_hit_block_num > req_meta.hbm_hit_block_num
            ):
                req_meta.total_hit_block_num = req_meta.hbm_hit_block_num
                req_meta.token_processed = (
                    req_meta.hbm_hit_block_num * self.hash_block_size
                )
                req_meta.next_dump_block = req_meta.hbm_hit_block_num
            return
        block_ids = tuple(list(group) for group in blocks.get_block_ids())
        if len(block_ids) != len(self.group_metas):
            raise RuntimeError(
                f"FAWA allocated {len(block_ids)} groups, expected {len(self.group_metas)}"
            )
        # Seed the accumulated rows without appending them twice when the
        # load-only metadata is generated below.
        req_meta.vllm_block_ids = block_ids
        if not self.use_prefetch:
            # Sync loads follow the regular scheduling path; the seeding and
            # the rejected-lookup bookkeeping above are all that is needed.
            return
        async_meta = self._generate_dispatch_meta(
            req_meta,
            0,
            tuple([] for _ in block_ids),
            need_load=True,
        )
        async_meta.load_async = True
        self._pending_async_load_dispatches[request.request_id] = async_meta
        self._async_load_req_ids.add(request.request_id)

    def _slice_group_block_ids(
        self,
        group_id: int,
        group_block_ids: list[int],
        window_boundary_token_idx: np.ndarray,
        fetch_wa_block_wise: bool,
    ) -> list[int]:
        """Select the physical group blocks needed for FA or WA store rows."""

        is_window_group = group_id in self.window_group_ids
        if group_id in self.transient_group_ids:
            return []
        group_meta = self.group_metas[group_id]
        if is_window_group:
            if not group_meta.tail_tokens:
                return []
            if fetch_wa_block_wise:
                # Block-wise WA stores one tail row for each canonical boundary.
                boundary_block_indices = (
                    window_boundary_token_idx // group_meta.token_block_size
                )
                offsets = np.arange(group_meta.tail_blocks - 1, -1, -1, dtype=np.int64)
                boundary_block_indices = (
                    boundary_block_indices[:, None] - offsets[None, :]
                )
                if boundary_block_indices.max(initial=-1) >= len(group_block_ids):
                    raise RuntimeError(
                        "FAWA window load exceeds the available request blocks; "
                        "refusing an invalid WA slice."
                    )
                # Pad short snapshots with identical copies of the first block;
                # loading repeats the same bytes into the same destination.
                boundary_block_indices = np.maximum(boundary_block_indices, 0)
                return np.array(group_block_ids)[
                    boundary_block_indices.flatten()
                ].tolist()
            else:
                # Chunk-wise WA stores only the tail for the final boundary.
                boundary_block_idx = (
                    window_boundary_token_idx[-1] // group_meta.token_block_size
                ) + 1
                if boundary_block_idx > len(group_block_ids):
                    raise RuntimeError(
                        "FAWA window load exceeds the available request blocks; "
                        "refusing an invalid WA slice."
                    )
                indices = np.arange(
                    boundary_block_idx - group_meta.tail_blocks,
                    boundary_block_idx,
                    dtype=np.int64,
                )
                indices = np.maximum(indices, 0)
                return np.array(group_block_ids)[indices].tolist()
        # FA rows map each canonical hash block to its containing group block.
        return np.array(group_block_ids)[
            window_boundary_token_idx // group_meta.token_block_size
        ].tolist()

    def _release_pinned_wa_tail(self, req_meta: Optional[FAWARequestMeta]) -> None:
        if req_meta is None:
            return
        pinned = getattr(req_meta, "pinned_wa_blocks", None)
        req_meta.pinned_wa_blocks = []
        req_meta.pinned_wa_slices = {}
        req_meta.pinned_wa_block_end = 0
        gpu_pool = getattr(self, "_gpu_block_pool", None)
        if pinned and gpu_pool is not None:
            gpu_pool.free_blocks(pinned)

    def _wa_tail_is_live(self, dump_end: int, computed_end_token: int) -> bool:
        """Whether SlidingWindowManager still retains the oldest WA tail block of dump_end."""
        min_wa_block = min(
            (
                self.group_metas[gid].token_block_size
                for gid in self.window_group_ids
                if self.group_metas[gid].tail_tokens > 0
            ),
            default=0,
        )
        if min_wa_block <= 0:
            return True
        return computed_end_token < dump_end * self.hash_block_size + min_wa_block - 1

    def _roll_pinned_wa_tail(
        self,
        req_meta: FAWARequestMeta,
        dump_end: int,
        computed_end_token: int,
        all_group_block_ids: tuple[list[int], ...],
    ) -> None:
        gpu_pool = getattr(self, "_gpu_block_pool", None)
        if (
            gpu_pool is None
            or not self.window_group_ids
            or not getattr(req_meta, "dump_wa", True)
            or dump_end <= getattr(req_meta, "pinned_wa_block_end", 0)
            or not self._wa_tail_is_live(dump_end, computed_end_token)
        ):
            return
        boundary = np.array([dump_end * self.hash_block_size - 1], dtype=np.int64)
        new_slices: dict[int, list[int]] = {}
        seen_ids: set[int] = set()
        new_blocks: list[Any] = []
        for group_id in self.window_group_ids:
            group_meta = self.group_metas[group_id]
            if group_meta.tail_tokens == 0:
                new_slices[group_id] = []
                continue
            group_blocks = all_group_block_ids[group_id]
            needed_block = int(boundary[-1] // group_meta.token_block_size)
            if len(group_blocks) <= needed_block:
                return
            sliced = self._slice_group_block_ids(
                group_id,
                group_blocks,
                boundary,
                fetch_wa_block_wise=False,
            )
            if not sliced or any(bid == 0 for bid in sliced):
                return
            new_slices[group_id] = sliced
            for bid in sliced:
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                block = gpu_pool.blocks[bid]
                if not block.is_null:
                    new_blocks.append(block)
        if not new_blocks:
            return
        # Touch new blocks before releasing the previous window so overlapping
        # blocks never drop to ref_cnt == 0 in between.
        gpu_pool.touch(new_blocks)
        self._release_pinned_wa_tail(req_meta)
        req_meta.pinned_wa_block_end = dump_end
        req_meta.pinned_wa_slices = new_slices
        req_meta.pinned_wa_blocks = new_blocks

    def _generate_dispatch_meta(
        self,
        req_meta: FAWARequestMeta,
        new_tokens: int,
        new_vllm_block_ids: tuple[list[int], ...],
        need_load: bool = True,
        computed_tokens: Optional[int] = None,
    ) -> FAWARequestDispatchMeta:
        """Build one request's worker-side load and dump plan.

        Canonical hash blocks are split into:

        - `[0, hbm_hit_block_num)`: already resident in local HBM.
        - `[hbm_hit_block_num, total_hit_block_num)`: external hit to load.
        - `[token_processed, token_processed + new_tokens)`: newly computed
          tokens whose complete canonical blocks should be dumped.

        `new_vllm_block_ids` is appended to the accumulated per-group block
        rows before slicing FA/WA rows for this step.
        """

        if not req_meta.vllm_block_ids:
            req_meta.vllm_block_ids = tuple([] for _ in self.group_metas)
        if len(new_vllm_block_ids) != len(req_meta.vllm_block_ids):
            raise RuntimeError(
                f"FAWA dispatch metadata expected {len(req_meta.vllm_block_ids)} "
                f"KV cache groups, got {len(new_vllm_block_ids)}."
            )
        for group_id, block_ids in enumerate(new_vllm_block_ids):
            req_meta.vllm_block_ids[group_id].extend(block_ids)

        all_group_block_ids = req_meta.vllm_block_ids
        load_block_keys: list[bytes] = []
        load_start, load_end = 0, 0
        load_vllm_block_ids: list[list[int]] = []
        if need_load and req_meta.total_hit_block_num > req_meta.hbm_hit_block_num:
            load_start = req_meta.hbm_hit_block_num
            load_end = req_meta.total_hit_block_num
            load_block_keys = req_meta.ucm_block_ids[load_start:load_end]
            window_boundary_token_idx = (
                np.arange(load_start + 1, load_end + 1) * self.hash_block_size - 1
            )
            for group_id, group_block_ids in enumerate(all_group_block_ids):
                load_vllm_block_ids.append(
                    self._slice_group_block_ids(
                        group_id,
                        group_block_ids,
                        window_boundary_token_idx,
                        fetch_wa_block_wise=False,  # always fetch the full WA tail on load to simplify logic
                    )
                )

        use_decode_offload = getattr(self, "use_decode_offload", False)
        if (
            computed_tokens is None
            and use_decode_offload
            and req_meta.request is not None
        ):
            computed_tokens = getattr(req_meta.request, "num_computed_tokens", None)
        computed_start_token = (
            req_meta.token_processed if computed_tokens is None else computed_tokens
        )
        if use_decode_offload and req_meta.request is not None:
            next_hash_tokens = (len(req_meta.ucm_block_ids) + 1) * self.hash_block_size
            if len(req_meta.request.all_token_ids) >= next_hash_tokens:
                try:
                    req_meta.ucm_block_ids.extend(
                        self.request_block_hasher(
                            req_meta.request, req_meta.ucm_block_ids
                        )
                    )
                except Exception as e:
                    logger.error(
                        f"request {req_meta.request.request_id} hash error, stop "
                        f"offloading its decode blocks. {type(e).__name__}: {e}"
                    )
                    req_meta.request = None
            computed_end_token = computed_start_token + new_tokens
            # A block is dumped once it is both computed and hashed. With
            # async scheduling the newest output token is not visible here
            # yet, so hashing can be a step behind the computed tokens.
            dump_start = max(req_meta.total_hit_block_num, req_meta.next_dump_block)
            dump_end = min(
                computed_end_token // self.hash_block_size,
                len(req_meta.ucm_block_ids),
            )
            if dump_end > dump_start:
                req_meta.next_dump_block = dump_end
        else:
            computed_end_token = min(
                req_meta.num_token_ids,
                computed_start_token + new_tokens,
            )
            dump_start = max(
                req_meta.total_hit_block_num,
                computed_start_token // self.hash_block_size,
            )
            # Lookahead hashes stop one block early when the prompt tail cannot
            # complete a key; never plan more rows than there are keys.
            dump_end = min(
                computed_end_token // self.hash_block_size,
                len(req_meta.ucm_block_ids),
            )
        dump_block_keys: list[bytes] = []
        dump_vllm_block_ids: list[list[int]] = []
        is_decode_step = computed_start_token >= req_meta.num_token_ids
        defer_wa_to_finish = (
            use_decode_offload
            and getattr(self, "decode_dump_state_on_finish_only", True)
            and is_decode_step
        )
        step_dump_wa = getattr(req_meta, "dump_wa", True) and not defer_wa_to_finish
        step_dump_wa_tail_only = False
        if dump_end > dump_start:
            if (
                defer_wa_to_finish
                and self.window_group_ids
                and getattr(req_meta, "dump_wa", True)
            ):
                if getattr(self, "_gpu_block_pool", None) is not None:
                    self._roll_pinned_wa_tail(
                        req_meta, dump_end, computed_end_token, all_group_block_ids
                    )
                elif self._wa_tail_is_live(dump_end, computed_end_token):
                    # Without block-pool pinning, SlidingWindowManager may evict
                    # the oldest tail block before request_finished; dump the
                    # tail WA alongside the FA decode dump while still live.
                    step_dump_wa = True
                    step_dump_wa_tail_only = True
            elif step_dump_wa and is_decode_step and self.window_group_ids:
                if not self._wa_tail_is_live(dump_end, computed_end_token):
                    step_dump_wa = False
                else:
                    step_dump_wa_tail_only = True
            dump_block_keys = req_meta.ucm_block_ids[dump_start:dump_end]
            window_boundary_token_idx = (
                np.arange(dump_start + 1, dump_end + 1) * self.hash_block_size - 1
            )
            wa_slices: dict[int, list[int]] = {}
            if step_dump_wa and self.window_group_ids:
                for group_id in self.window_group_ids:
                    sliced = self._slice_group_block_ids(
                        group_id,
                        all_group_block_ids[group_id],
                        window_boundary_token_idx,
                        fetch_wa_block_wise=(
                            self.wa_dump_block_wise and not step_dump_wa_tail_only
                        ),
                    )
                    if self.group_metas[group_id].tail_tokens > 0 and (
                        not sliced or any(bid == 0 for bid in sliced)
                    ):
                        step_dump_wa = False
                        wa_slices.clear()
                        break
                    wa_slices[group_id] = sliced
            for group_id, group_block_ids in enumerate(all_group_block_ids):
                if group_id in self.window_group_ids:
                    dump_vllm_block_ids.append(
                        wa_slices[group_id] if step_dump_wa else []
                    )
                    continue
                dump_vllm_block_ids.append(
                    self._slice_group_block_ids(
                        group_id,
                        group_block_ids,
                        window_boundary_token_idx,
                        fetch_wa_block_wise=self.wa_dump_block_wise,
                    )
                )
            if step_dump_wa and self.window_group_ids:
                req_meta.last_wa_dump_block = dump_end
                self._release_pinned_wa_tail(req_meta)
        req_meta.token_processed = computed_end_token

        return FAWARequestDispatchMeta(
            load_keys=load_block_keys,
            load_hash_start=load_start,
            load_hash_end=load_end,
            load_vllm_block_ids=tuple(load_vllm_block_ids),
            dump_keys=dump_block_keys,
            dump_hash_start=dump_start,
            dump_hash_end=dump_end,
            dump_vllm_block_ids=tuple(dump_vllm_block_ids),
            dump_wa=step_dump_wa,
            dump_wa_tail_only=step_dump_wa and step_dump_wa_tail_only,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMFAWAConnectorMetadata:
        preempted_req_ids, resumed_req_ids = self._record_meta_preemptions(
            scheduler_output
        )
        release_wa_pin = getattr(self, "_release_pinned_wa_tail", None)
        if release_wa_pin is not None:
            for req_id in preempted_req_ids:
                release_wa_pin(self.requests_meta.get(req_id))
        requests_dispatch_meta: dict[str, FAWARequestDispatchMeta] = {}
        # New requests may need both external-prefix load and new-block dump.
        for request in scheduler_output.scheduled_new_reqs:
            request_id, vllm_block_ids = request.req_id, request.block_ids
            resumed_req_ids.discard(request_id)
            req_meta = self.requests_meta.get(request_id)
            if req_meta:
                req_meta.vllm_block_ids = tuple([] for _ in self.group_metas)
                dispatch = self._generate_dispatch_meta(
                    req_meta,
                    scheduler_output.num_scheduled_tokens[request_id],
                    tuple(vllm_block_ids),
                    need_load=(
                        not getattr(self, "_is_kv_consumer", False)
                        and request_id not in self._async_load_req_ids
                    ),
                    computed_tokens=(
                        getattr(request, "num_computed_tokens", None)
                        if (
                            self.prefix_replay_tokens
                            or getattr(self, "use_decode_offload", False)
                        )
                        else None
                    ),
                )
                if dispatch.load_keys or dispatch.dump_keys:
                    requests_dispatch_meta[request_id] = dispatch

        use_decode_offload = getattr(self, "use_decode_offload", False)
        is_kv_consumer = getattr(self, "_is_kv_consumer", False)
        num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", {})
        pending_final = getattr(self, "_pending_final_dump_dispatches", None)
        wa_on_finish_only = getattr(self, "decode_dump_state_on_finish_only", True)
        defer_fa_decode_dumps = self._should_defer_decode_dump(pending_final)
        for (
            request_id,
            resumed_from_preemption,
            raw_new_block_ids,
            computed,
        ) in _iter_cached_reqs(scheduler_output.scheduled_cached_reqs, resumed_req_ids):
            req_meta = self.requests_meta.get(request_id)
            if not req_meta:
                continue
            if not resumed_from_preemption and (
                is_kv_consumer or not self.prefix_replay_tokens
            ):
                if not req_meta.vllm_block_ids:
                    req_meta.vllm_block_ids = tuple([] for _ in self.group_metas)
                if raw_new_block_ids is not None:
                    if len(raw_new_block_ids) != len(req_meta.vllm_block_ids):
                        raise RuntimeError(
                            f"FAWA dispatch metadata expected "
                            f"{len(req_meta.vllm_block_ids)} KV cache groups, "
                            f"got {len(raw_new_block_ids)}."
                        )
                    for group_id, block_ids in enumerate(raw_new_block_ids):
                        if block_ids:
                            req_meta.vllm_block_ids[group_id].extend(block_ids)
                if not use_decode_offload:
                    if req_meta.token_processed >= req_meta.num_token_ids:
                        continue
                else:
                    computed_start = (
                        computed
                        if computed is not None
                        else (
                            getattr(req_meta.request, "num_computed_tokens", None)
                            if req_meta.request is not None
                            else None
                        )
                    )
                    if computed_start is None:
                        computed_start = req_meta.token_processed
                    computed_end = computed_start + num_scheduled_tokens[request_id]
                    if (
                        defer_fa_decode_dumps
                        and computed_start >= req_meta.num_token_ids
                        and (
                            not self.window_group_ids
                            or not getattr(req_meta, "dump_wa", True)
                            or wa_on_finish_only
                        )
                    ):
                        req_meta.token_processed = computed_end
                        continue
                    num_hashed = len(req_meta.ucm_block_ids)
                    need_hash = (
                        req_meta.request is not None
                        and len(req_meta.request.all_token_ids)
                        >= (num_hashed + 1) * self.hash_block_size
                    )
                    if not need_hash and min(
                        computed_end // self.hash_block_size, num_hashed
                    ) <= max(req_meta.total_hit_block_num, req_meta.next_dump_block):
                        req_meta.token_processed = computed_end
                        continue
                # Fast-path already appended raw_new_block_ids above.
                new_block_ids = tuple([] for _ in self.group_metas)
            else:
                new_block_ids = (
                    tuple([] for _ in self.group_metas)
                    if raw_new_block_ids is None
                    else tuple(raw_new_block_ids)
                )
                if resumed_from_preemption:
                    req_meta.vllm_block_ids = tuple([] for _ in self.group_metas)
            dispatch = self._generate_dispatch_meta(
                req_meta,
                num_scheduled_tokens[request_id],
                new_block_ids,
                need_load=(
                    not is_kv_consumer
                    and resumed_from_preemption
                    and request_id not in self._async_load_req_ids
                ),
                computed_tokens=(
                    computed
                    if (
                        (self.prefix_replay_tokens or use_decode_offload)
                        and computed is not None
                    )
                    else None
                ),
            )
            if dispatch.load_keys or dispatch.dump_keys:
                requests_dispatch_meta[request_id] = dispatch

        for request_id in scheduler_output.finished_req_ids:
            retired_meta = self._retire_finished_req_id(request_id, resumed_req_ids)
            if release_wa_pin is not None:
                release_wa_pin(retired_meta)

        requests_dispatch_meta.update(self._pending_async_load_dispatches)
        self._pending_async_load_dispatches = {}

        self._async_dump_req_ids.update(
            request_id
            for request_id, dispatch in requests_dispatch_meta.items()
            if dispatch.dump_keys
        )
        if pending_final:
            for req_id, dispatch in pending_final.items():
                requests_dispatch_meta.setdefault(req_id, dispatch)
            pending_final.clear()

        self._update_decode_dump_cooldown(
            defer_fa_decode_dumps,
            any(
                dispatch.dump_keys
                and (
                    not getattr(self, "window_group_ids", ())
                    or not getattr(dispatch, "dump_wa", True)
                )
                for dispatch in requests_dispatch_meta.values()
            ),
        )

        has_wa_dumps = bool(getattr(self, "window_group_ids", ())) and any(
            dispatch.dump_keys and dispatch.dump_wa
            for dispatch in requests_dispatch_meta.values()
        )
        pre_pinned = getattr(self, "_pending_final_pre_pinned_blocks", None)
        if pre_pinned:
            pre_pinned_blocks = list(pre_pinned)
            pre_pinned.clear()
        else:
            pre_pinned_blocks = []
        dump_batch_id = None
        if has_wa_dumps:
            dedup_pre_pinned: list[Any] = []
            duplicate_pre_pinned: list[Any] = []
            seen_pre_pinned: set[int] = set()
            for block in pre_pinned_blocks:
                if block.is_null or block.block_id in seen_pre_pinned:
                    duplicate_pre_pinned.append(block)
                else:
                    seen_pre_pinned.add(block.block_id)
                    dedup_pre_pinned.append(block)
            if (
                duplicate_pre_pinned
                and getattr(self, "_gpu_block_pool", None) is not None
            ):
                self._gpu_block_pool.free_blocks(duplicate_pre_pinned)
            window_block_ids = (
                block_id
                for dispatch in requests_dispatch_meta.values()
                if dispatch.dump_keys and dispatch.dump_wa
                for group_id, group_block_ids in enumerate(dispatch.dump_vllm_block_ids)
                if group_id in self.window_group_ids
                for block_id in group_block_ids
            )
            dump_batch_id = self._pin_dump_blocks(
                window_block_ids,
                pre_pinned_blocks=dedup_pre_pinned,
            )
        elif pre_pinned_blocks and getattr(self, "_gpu_block_pool", None) is not None:
            self._gpu_block_pool.free_blocks(pre_pinned_blocks)
        return UCMFAWAConnectorMetadata(
            requests_dispatch_meta,
            preempted_req_ids,
            dump_batch_id=dump_batch_id,
        )

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, object] | None]:
        already_async = request.request_id in self._async_dump_req_ids
        if already_async:
            self._async_dump_req_ids.discard(request.request_id)

        kv_transfer_params: Optional[dict[str, object]] = None
        if not getattr(self, "_is_kv_consumer", False):
            req_kv_params = getattr(request, "kv_transfer_params", None)
            if isinstance(req_kv_params, dict) and req_kv_params.get(
                "do_remote_decode"
            ):
                req_meta_for_handoff = self.requests_meta.get(request.request_id)
                handoff = (
                    build_prompt_hash_transfer_params(
                        request,
                        req_meta_for_handoff.ucm_block_ids,
                        self.hash_block_size,
                        getattr(self, "request_hasher", None),
                    )
                    if req_meta_for_handoff is not None
                    else None
                )
                kv_transfer_params = dict(handoff) if handoff is not None else {}
                kv_transfer_params["ucm_dump_wa"] = bool(self.window_group_ids)

        if getattr(self, "use_decode_offload", False):
            req_meta = self.requests_meta.get(request.request_id)
            if req_meta is not None and req_meta.request is not None:
                next_hash_tokens = (
                    len(req_meta.ucm_block_ids) + 1
                ) * self.hash_block_size
                if len(request.all_token_ids) >= next_hash_tokens:
                    try:
                        req_meta.ucm_block_ids.extend(
                            self.request_block_hasher(request, req_meta.ucm_block_ids)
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
                dump_start = max(req_meta.total_hit_block_num, req_meta.next_dump_block)
                dump_end = min(
                    safe_tokens // self.hash_block_size,
                    len(req_meta.ucm_block_ids),
                )
                has_fa_dump = dump_end > dump_start
                wa_on_finish_only = getattr(
                    self, "decode_dump_state_on_finish_only", True
                )
                wa_min_block = max(
                    req_meta.total_hit_block_num,
                    getattr(req_meta, "last_wa_dump_block", 0),
                )
                need_final_wa = (
                    bool(self.window_group_ids)
                    and getattr(req_meta, "dump_wa", True)
                    and dump_end > wa_min_block
                )
                if has_fa_dump or need_final_wa:
                    dispatch_start = dump_start if has_fa_dump else dump_end - 1
                    window_boundary_token_idx = (
                        np.arange(dispatch_start + 1, dump_end + 1)
                        * self.hash_block_size
                        - 1
                    )
                    all_group_block_ids: list[list[int]] = []
                    blocks_complete = True
                    for group_id, group_meta in self.group_metas.items():
                        if group_id in self.transient_group_ids:
                            all_group_block_ids.append([])
                            continue
                        fin_blocks = (
                            block_ids[group_id] if group_id < len(block_ids) else []
                        )
                        if group_id in self.window_group_ids:
                            # Use the finish-callback WA table directly: vLLM
                            # zeroes evicted sliding-window slots and trims
                            # lookahead tails, so req_meta's older table may
                            # contain freed block IDs.
                            all_group_block_ids.append(fin_blocks)
                            continue
                        req_blocks = (
                            req_meta.vllm_block_ids[group_id]
                            if group_id < len(req_meta.vllm_block_ids)
                            else []
                        )
                        group_blocks = (
                            fin_blocks
                            if len(fin_blocks) >= len(req_blocks)
                            else req_blocks
                        )
                        needed_block = int(
                            window_boundary_token_idx[-1] // group_meta.token_block_size
                        )
                        if has_fa_dump and len(group_blocks) <= needed_block:
                            blocks_complete = False
                            break
                        all_group_block_ids.append(group_blocks)
                    if blocks_complete:
                        use_wa_tail_only = wa_on_finish_only or not has_fa_dump
                        wa_slices_by_group: dict[int, list[int]] = {}
                        used_pinned_wa = False
                        wa_dump_end = dump_end
                        if need_final_wa:
                            for group_id in self.window_group_ids:
                                group_meta = self.group_metas[group_id]
                                if group_meta.tail_tokens == 0:
                                    wa_slices_by_group[group_id] = []
                                    continue
                                fin_blocks = all_group_block_ids[group_id]
                                needed_block = int(
                                    window_boundary_token_idx[-1]
                                    // group_meta.token_block_size
                                )
                                if len(fin_blocks) <= needed_block:
                                    need_final_wa = False
                                    break
                                sliced = self._slice_group_block_ids(
                                    group_id,
                                    fin_blocks,
                                    window_boundary_token_idx,
                                    fetch_wa_block_wise=(
                                        self.wa_dump_block_wise and not use_wa_tail_only
                                    ),
                                )
                                # SlidingWindowManager may have evicted the oldest
                                # tail block when final decode tokens extend past
                                # dump_end; fall back to the rolling pinned WA tail.
                                if not sliced or any(bid == 0 for bid in sliced):
                                    need_final_wa = False
                                    break
                                wa_slices_by_group[group_id] = sliced
                            if not need_final_wa:
                                pinned_end = getattr(req_meta, "pinned_wa_block_end", 0)
                                pinned_slices = getattr(
                                    req_meta, "pinned_wa_slices", None
                                )
                                pinned_blocks = getattr(
                                    req_meta, "pinned_wa_blocks", None
                                )
                                can_use_pinned = (
                                    bool(pinned_blocks)
                                    and bool(pinned_slices)
                                    and all(
                                        gid in pinned_slices
                                        for gid in self.window_group_ids
                                    )
                                    and (
                                        pinned_end == dump_end
                                        or (
                                            not has_fa_dump
                                            and pinned_end > wa_min_block
                                        )
                                    )
                                )
                                if can_use_pinned:
                                    wa_slices_by_group = dict(pinned_slices)
                                    wa_dump_end = pinned_end
                                    need_final_wa = True
                                    use_wa_tail_only = True
                                    used_pinned_wa = True
                                    if not has_fa_dump:
                                        dispatch_start = pinned_end - 1
                                        dump_end = pinned_end
                                    pending_pre_pinned = getattr(
                                        self, "_pending_final_pre_pinned_blocks", None
                                    )
                                    if pending_pre_pinned is None:
                                        pending_pre_pinned = (
                                            self._pending_final_pre_pinned_blocks
                                        ) = []
                                    pending_pre_pinned.extend(pinned_blocks)
                                    req_meta.pinned_wa_blocks = []
                                    req_meta.pinned_wa_slices = {}
                                    req_meta.pinned_wa_block_end = 0
                        if not used_pinned_wa:
                            self._release_pinned_wa_tail(req_meta)
                        if has_fa_dump or need_final_wa:
                            dump_vllm_block_ids = []
                            for group_id, group_blocks in enumerate(
                                all_group_block_ids
                            ):
                                if group_id in self.window_group_ids:
                                    dump_vllm_block_ids.append(
                                        wa_slices_by_group[group_id]
                                        if need_final_wa
                                        else []
                                    )
                                elif not has_fa_dump:
                                    dump_vllm_block_ids.append([])
                                else:
                                    dump_vllm_block_ids.append(
                                        self._slice_group_block_ids(
                                            group_id,
                                            group_blocks,
                                            window_boundary_token_idx,
                                            fetch_wa_block_wise=self.wa_dump_block_wise,
                                        )
                                    )
                            req_meta.next_dump_block = max(
                                req_meta.next_dump_block, dump_end
                            )
                            if need_final_wa:
                                req_meta.last_wa_dump_block = wa_dump_end
                            self._queue_final_dump_dispatch(
                                request.request_id,
                                FAWARequestDispatchMeta(
                                    load_keys=[],
                                    load_hash_start=0,
                                    load_hash_end=0,
                                    load_vllm_block_ids=(),
                                    dump_keys=req_meta.ucm_block_ids[
                                        dispatch_start:dump_end
                                    ],
                                    dump_hash_start=dispatch_start,
                                    dump_hash_end=dump_end,
                                    dump_vllm_block_ids=tuple(dump_vllm_block_ids),
                                    dump_wa=need_final_wa,
                                    dump_fa=has_fa_dump,
                                    dump_wa_tail_only=need_final_wa
                                    and use_wa_tail_only,
                                ),
                            )
                            return True, kv_transfer_params
            self._release_pinned_wa_tail(req_meta)
        else:
            self._release_pinned_wa_tail(self.requests_meta.get(request.request_id))

        if already_async:
            self._queue_final_dump_dispatch(request.request_id)
            return True, kv_transfer_params
        return False, kv_transfer_params

    def _submit_load_task(
        self,
        request_id: str,
        label: str,
        store: UcmKVStoreBaseV1,
        keys: list[bytes],
        ptrs: np.ndarray,
        event_handle: int = 0,
    ) -> FAWALoadTask:
        """Submit one store load and retain block ids for failure reporting."""

        shard_indices = [0] * len(keys)
        task = self._rank_consistency.submit_load(
            store,
            {request_id: keys},
            keys,
            shard_indices,
            ptrs,
            distribute_backend_load=self.is_mla,
            event_handle=event_handle,
        )
        return FAWALoadTask(
            request_id=request_id,
            label=label,
            task=task,
            key_count=len(keys),
            submitted_at=time.monotonic(),
        )

    def _handle_load_err(self, request_id: str):
        affected_block_ids = self._get_request_all_block_ids(request_id)
        self._record_load_error(
            "connector_load_wait_errors_total",
            affected_block_ids,
        )
        failure_req_ids = getattr(self, "_failure_req_ids", None)
        if failure_req_ids is not None:
            failure_req_ids.add(request_id)
        self._connector_worker_meta.mark_failed(request_id)

    def _record_fawa_load_error(
        self, pending: FAWAPendingLoad, metric_name: str
    ) -> None:
        """Retain request failures until all FA/WA writes have drained.

        Physical block IDs are only unique within each KV group. Never export
        a flattened set of them for a multi-group async failure.
        """
        ucmmetrics.update_stats({metric_name: 1.0})
        pending.failed = True

    def _wait_load_task(
        self,
        load_task: FAWALoadTask,
    ) -> bool:
        """Wait a load task and mark its anchor blocks invalid on failure."""

        try:
            self._rank_consistency.wait_load(load_task.task)
        except Exception as e:
            logger.error(
                f"request {load_task.request_id} wait FAWA load "
                f"task label={load_task.label} error. {type(e).__name__}: {e}"
            )
            self._handle_load_err(load_task.request_id)
            return False
        return True

    def get_block_ids_with_load_errors(self) -> set[int]:
        res = self._invalid_block_ids
        self._invalid_block_ids = set()
        return res

    def _submit_dump_task(
        self,
        label: str,
        store: UcmKVStoreBaseV1,
        keys: list[bytes],
        ptrs: np.ndarray,
        event_handle: int,
        block_ids_by_request: dict[str, set[bytes]],
    ) -> FAWADumpTask:
        """Submit one store dump for FA or WA rows."""

        shard_indices = [0] * len(keys)
        task = self._rank_consistency.submit_dump(
            store,
            block_ids_by_request,
            keys,
            shard_indices,
            ptrs,
            event_handle,
        )
        return FAWADumpTask(
            label=label,
            store=store,
            task=task,
            key_count=len(keys),
            event_handle=event_handle,
        )

    def _extract_fa_ptr(
        self,
        store_keys,
        hash_start,
        hash_end,
        candidate_vllm_ids,
        *,
        hash_positions=None,
    ):
        """Build store pointer rows for full-attention cache segments."""

        all_ptrs = []
        for group_id in self.fa_group_ids:
            layout = self.group_layouts.get(group_id)
            if layout is None:
                continue
            meta = self.group_metas[group_id]
            block_ids = np.asarray(candidate_vllm_ids[group_id], dtype=np.uint64)
            # GPU layouts usually use one tensor block per hash block. Ascend
            # layouts may pack several canonical hash blocks in one tensor
            # block, so the row starts at a token offset inside the block.
            if self.hash_block_size == meta.token_block_size:
                group_ptrs = layout.extract_addrs(block_ids)
            else:
                positions = (
                    np.arange(hash_start, hash_end)
                    if hash_positions is None
                    else np.asarray(hash_positions)
                )
                token_start = positions * self.hash_block_size
                token_offsets = token_start % meta.token_block_size
                group_ptrs = layout.extract_addrs_with_offsets(
                    block_ids, meta.token_block_size, token_offsets
                )
            all_ptrs.append(group_ptrs)

        return np.concatenate(all_ptrs, axis=1)

    def _extract_wa_ptr(self, store_keys, vllm_ids):
        """Build store pointer rows for window-attention tail segments."""

        all_ptrs = []
        for group_id in self.window_group_ids:
            layout = self.group_layouts.get(group_id)
            if layout is None:
                continue
            meta = self.group_metas[group_id]
            if not meta.tail_tokens:
                continue

            block_ids = np.asarray(vllm_ids[group_id], dtype=np.uint64)
            if meta.tail_blocks == 1 and meta.token_block_size > meta.tail_tokens:
                # A short tail stored inside a larger group block starts near
                # the end of the physical tensor block.
                token_offsets = np.ones_like(block_ids) * (
                    meta.token_block_size - meta.tail_tokens
                )
                group_ptrs = layout.extract_addrs_with_offsets(
                    block_ids, meta.token_block_size, token_offsets
                )
            else:
                token_offsets = np.zeros_like(block_ids)
                group_ptrs = layout.extract_addrs(block_ids)
                # Multi-block WA tails are flattened into one store row per
                # canonical boundary key.
                group_ptrs = group_ptrs.reshape(len(store_keys), -1)

            all_ptrs.append(group_ptrs)

        return np.concatenate(all_ptrs, axis=1)

    def _get_request_all_block_ids(self, request_id: str) -> set[int]:
        """Get all VLLM block ids referenced by one request's load and dump plan."""
        metadata = self._get_connector_metadata()
        request = metadata.request_meta.get(request_id, None)
        if request is None:
            return set()
        all_group_vllm_block_ids = {
            block_id
            for block_ids in request.load_vllm_block_ids
            for block_id in block_ids
        }
        all_group_vllm_block_ids |= {
            block_id
            for block_ids in request.dump_vllm_block_ids
            for block_id in block_ids
        }
        return all_group_vllm_block_ids

    def _needs_async_load_event(self, metadata: KVConnectorMetadata) -> bool:
        return isinstance(metadata, UCMFAWAConnectorMetadata) and any(
            request.load_async and bool(request.load_keys)
            for request in metadata.request_meta.values()
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, UCMFAWAConnectorMetadata):
            raise RuntimeError(f"Unexpected FAWA metadata type: {type(metadata)}")
        if not metadata.request_meta:
            return

        # Sync loads share a prerequisite released below. Async requests
        # retain the event from metadata binding until their tasks drain.
        load_event_handle = 0
        if any(
            request.load_keys and (not request.load_async or not self.enable_event_sync)
            for request in metadata.request_meta.values()
        ):
            load_event_handle = self._get_event_handle()

        tasks: list[FAWALoadTask] = []
        for request_id, request in metadata.request_meta.items():
            if not request.load_keys:
                continue
            if request.load_async and request_id in self._pending_fawa_loads:
                logger.warning(
                    "Ignore duplicate async FAWA load metadata for request %s.",
                    request_id,
                )
                continue

            pending = FAWAPendingLoad(request_id=request_id)
            try:
                if self.fa_store is None:
                    raise RuntimeError("FA store is not initialized.")
                if self.window_group_ids and self.wa_store is None:
                    raise RuntimeError("WA store is not initialized.")

                submit_handle = load_event_handle
                if request.load_async and self.enable_event_sync:
                    pending.event_handle = self._acquire_async_load_event()
                    submit_handle = pending.event_handle

                # FA groups are loaded for every external-hit canonical block.
                fa_ptrs = self._extract_fa_ptr(
                    request.load_keys,
                    request.load_hash_start,
                    request.load_hash_end,
                    request.load_vllm_block_ids,
                )
                fa_task = self._submit_load_task(
                    request_id,
                    "FA",
                    self.fa_store,
                    request.load_keys,
                    fa_ptrs,
                    event_handle=submit_handle,
                )
                tasks.append(fa_task)
                pending.tasks.append(fa_task)

                if not self.window_group_ids:
                    if request.load_async:
                        self._pending_fawa_loads[request_id] = pending
                    continue
                # WA groups only need the final matched boundary.
                window_keys = request.load_keys[-1:]
                window_ptrs = self._extract_wa_ptr(
                    window_keys,
                    request.load_vllm_block_ids,
                )
                wa_task = self._submit_load_task(
                    request_id,
                    "WA",
                    self.wa_store,
                    window_keys,
                    window_ptrs,
                    event_handle=submit_handle,
                )
                tasks.append(wa_task)
                pending.tasks.append(wa_task)
                if request.load_async:
                    self._pending_fawa_loads[request_id] = pending
            except Exception as e:
                logger.error(
                    f"request {request_id} submit FAWA load task "
                    f"error. {type(e).__name__}: {e}"
                )
                pending.failed = True
                if request.load_async:
                    self._record_fawa_load_error(
                        pending, "connector_load_submit_errors_total"
                    )
                    if pending.tasks:
                        self._pending_fawa_loads[request_id] = pending
                    else:
                        self._finished_async_load_req_ids.add(request_id)
                        self._failed_fawa_loads.add(request_id)
                        self._connector_worker_meta.mark_failed(request_id)
                        # No submitted task ever referenced the event.
                        if pending.event_handle:
                            self._release_async_load_event(pending.event_handle)
                            pending.event_handle = 0
                else:
                    # Keep the historical sync behavior: invalidate both the
                    # load and dump blocks through the request metadata.
                    self._handle_load_err(request_id)

        sync_tasks = [
            task
            for request_id, request in metadata.request_meta.items()
            if not request.load_async
            for task in tasks
            if task.request_id == request_id
        ]
        self._wait_all_load_task(sync_tasks)

        if load_event_handle:
            self.device.destroy_event_handle(load_event_handle)

    def _poll_pending_fawa_loads(self, *, wait_all: bool = False) -> set[str]:
        finished = set(self._finished_async_load_req_ids)
        self._finished_async_load_req_ids.clear()
        for request_id, pending in list(self._pending_fawa_loads.items()):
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
                        continue
                    pending.successful_bytes += (
                        load_task.key_count * self.file_size[load_task.label]
                    )
                except Exception as e:
                    pending.failed = True
                    self._record_fawa_load_error(
                        pending, "connector_load_wait_errors_total"
                    )
                    logger.error(
                        "request %s async FAWA %s load failed: %s",
                        request_id,
                        load_task.label,
                        e,
                    )
            pending.tasks = remaining
            if not remaining:
                self._pending_fawa_loads.pop(request_id, None)
                # Drained: the lazy WaitEvents have run; release the event.
                if pending.event_handle:
                    self._release_async_load_event(pending.event_handle)
                    pending.event_handle = 0
                finished.add(request_id)
                if pending.failed:
                    self._failed_fawa_loads.add(request_id)
                    self._connector_worker_meta.mark_failed(request_id)
                else:
                    ucmmetrics.update_stats(
                        {"load_bytes_total": pending.successful_bytes}
                    )
        return finished

    def _wait_all_load_task(self, tasks: list[FAWALoadTask]):
        load_bytes = 0
        for load_task in tasks:
            if self._wait_load_task(load_task):
                load_bytes += load_task.key_count * self.file_size[load_task.label]
        if tasks:
            ucmmetrics.update_stats({"load_bytes_total": load_bytes})

    def wait_for_save(self) -> None:
        self._wait_for_save_called = True
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, UCMFAWAConnectorMetadata):
            raise RuntimeError(f"Unexpected FAWA metadata type: {type(metadata)}")

        if self.fa_store is None:
            raise RuntimeError("FA store is not initialized.")
        if self.window_group_ids and self.wa_store is None:
            raise RuntimeError("WA store is not initialized.")

        if getattr(self, "_dump_batches", None):
            self._reap_dump_batches()
            self._dump_batches_reaped_this_step = True
        if not metadata.request_meta and metadata.dump_batch_id is None:
            return

        dump_plans = {
            request_id: request
            for request_id, request in metadata.request_meta.items()
            if request.dump_keys
        }
        if not dump_plans and metadata.dump_batch_id is None:
            return
        # Completion is aggregated across workers, including ranks that own
        # no keys for a given request or skipped dumping after a load error.
        self._async_dump_req_ids.update(dump_plans)
        failed_reqs = getattr(self, "_failure_req_ids", ())
        dump_request_ids = tuple(
            request_id for request_id in dump_plans if request_id not in failed_reqs
        )
        fa_dump_keys: list[bytes] = []
        wa_dump_keys: list[bytes] = []
        fa_ptr_rows: list[np.ndarray] = []
        wa_ptr_rows: list[np.ndarray] = []
        fa_dump_blocks_by_request: dict[str, set[bytes]] = {}
        wa_dump_blocks_by_request: dict[str, set[bytes]] = {}
        dump_tasks: list[FAWADumpTask] = []
        save_bytes = 0
        try:
            multi_owner = self.dump_owner_size > 1
            wa_dump_ring_idx = 0
            for request_id, request in dump_plans.items():
                if request_id in failed_reqs:
                    if self.window_group_ids and getattr(request, "dump_wa", True):
                        wa_dump_ring_idx += 1
                    continue
                key_slice = (
                    self._get_mla_dump_slice(request.dump_hash_start)
                    if multi_owner
                    else slice(None)
                )
                owned_keys = (
                    request.dump_keys[key_slice] if multi_owner else request.dump_keys
                )
                if getattr(request, "dump_fa", True) and owned_keys:
                    fa_dump_blocks_by_request[request_id] = set(owned_keys)
                    fa_vllm_block_ids = (
                        tuple(
                            (
                                group_block_ids[key_slice]
                                if group_id in self.fa_group_ids
                                else group_block_ids
                            )
                            for group_id, group_block_ids in enumerate(
                                request.dump_vllm_block_ids
                            )
                        )
                        if multi_owner
                        else request.dump_vllm_block_ids
                    )
                    fa_dump_keys.extend(owned_keys)
                    fa_extract_kwargs = (
                        {
                            "hash_positions": np.arange(
                                request.dump_hash_start, request.dump_hash_end
                            )[key_slice]
                        }
                        if multi_owner
                        else {}
                    )
                    fa_ptr_rows.append(
                        self._extract_fa_ptr(
                            owned_keys,
                            request.dump_hash_start,
                            request.dump_hash_end,
                            fa_vllm_block_ids,
                            **fa_extract_kwargs,
                        )
                    )
                if not self.window_group_ids or not getattr(request, "dump_wa", True):
                    continue
                wa_block_wise = self.wa_dump_block_wise and not getattr(
                    request, "dump_wa_tail_only", False
                )
                if wa_block_wise:
                    if owned_keys:
                        wa_dump_blocks_by_request[request_id] = set(owned_keys)
                        wa_vllm_block_ids = (
                            tuple(
                                (
                                    np.asarray(group_block_ids)
                                    .reshape(
                                        -1, self.group_metas[group_id].tail_blocks
                                    )[key_slice]
                                    .reshape(-1)
                                    .tolist()
                                    if group_id in self.window_group_ids
                                    else group_block_ids
                                )
                                for group_id, group_block_ids in enumerate(
                                    request.dump_vllm_block_ids
                                )
                            )
                            if multi_owner
                            else request.dump_vllm_block_ids
                        )
                        wa_dump_keys.extend(owned_keys)
                        wa_ptr_rows.append(
                            self._extract_wa_ptr(owned_keys, wa_vllm_block_ids)
                        )
                elif (
                    not multi_owner
                    or wa_dump_ring_idx % self.dump_owner_size == self.dump_owner_rank
                ):
                    request_wa_dump_keys = request.dump_keys[-1:]
                    wa_dump_blocks_by_request[request_id] = set(request_wa_dump_keys)
                    wa_dump_keys.extend(request_wa_dump_keys)
                    wa_ptr_rows.append(
                        self._extract_wa_ptr(
                            request_wa_dump_keys,
                            request.dump_vllm_block_ids,
                        )
                    )
                wa_dump_ring_idx += 1

            if fa_dump_keys:
                fa_ptrs = np.vstack(fa_ptr_rows)
                event_handle = self._get_event_handle()
                try:
                    fa_dump_task = self._submit_dump_task(
                        "FA",
                        self.fa_store,
                        fa_dump_keys,
                        fa_ptrs,
                        event_handle,
                        fa_dump_blocks_by_request,
                    )
                    dump_tasks.append(fa_dump_task)
                    save_bytes += fa_dump_task.key_count * self.file_size["FA"]
                except Exception as e:
                    self.device.destroy_event_handle(event_handle)
                    logger.error(f"dump FAWA kv cache failed. {type(e).__name__}: {e}")
                    self._record_counter("connector_dump_submit_errors_total")
            if wa_dump_keys:
                window_ptrs = np.vstack(wa_ptr_rows)
                event_handle = self._get_event_handle()
                try:
                    wa_dump_task = self._submit_dump_task(
                        "WA",
                        self.wa_store,
                        wa_dump_keys,
                        window_ptrs,
                        event_handle,
                        wa_dump_blocks_by_request,
                    )
                    dump_tasks.append(wa_dump_task)
                    save_bytes += wa_dump_task.key_count * self.file_size["WA"]
                except Exception as e:
                    self.device.destroy_event_handle(event_handle)
                    logger.error(
                        f"dump FAWA WA kv cache failed. {type(e).__name__}: {e}"
                    )
                    self._record_counter("connector_dump_submit_errors_total")
            if fa_dump_keys or wa_dump_keys:
                ucmmetrics.update_stats({"save_bytes_total": save_bytes})
        finally:
            self._register_dump_batch(
                dump_request_ids,
                dump_tasks,
                metadata.dump_batch_id,
                has_unpinned_recyclable_blocks=bool(
                    wa_dump_keys and metadata.dump_batch_id is None
                ),
            )

    def handle_preemptions(
        self, kv_connector_metadata: UCMFAWAConnectorMetadata | set[str]
    ) -> None:
        # Worker side method: drain preempted requests, or all unpinned batches
        # whose sliding-window blocks may be recycled silently on the next step.
        self._handle_pinned_preemptions(kv_connector_metadata)

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        # Worker side method
        if (
            not finished_req_ids
            and not getattr(self, "_pending_fawa_loads", None)
            and not getattr(self, "_finished_async_load_req_ids", None)
            and not getattr(self, "_failed_fawa_loads", None)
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
            if isinstance(metadata, UCMFAWAConnectorMetadata) and any(
                req_id in finished_req_ids and req.dump_keys
                for req_id, req in metadata.request_meta.items()
            ):
                self.wait_for_save()

        # A request can be reported as finished by the scheduler while its
        # remote FA/WA loads are still in flight (notably on cancellation).
        # Do not let that release/recycle its HBM blocks until the load reaches
        # a terminal state.  Capture this before polling because a task that
        # completes in this call must not appear in both result sets.
        pending_async_loads = set(getattr(self, "_pending_fawa_loads", {}))
        finished_recving = self._poll_pending_fawa_loads()
        if KVConnectorTransferResults is None and self._failed_fawa_loads:
            # Legacy engines cannot identify failed multi-group requests. Fail
            # closed after draining, rather than resuming with partially loaded
            # KV or reporting ambiguous physical IDs through the flat protocol.
            raise RuntimeError(
                "Async FAWA load failed after draining Store I/O; this vLLM "
                "version lacks KVConnectorTransferResults.failed_recving: "
                f"{sorted(self._failed_fawa_loads)}"
            )
        reap_batches = not (
            getattr(self, "_dump_batches_reaped_this_step", False)
            and not finished_req_ids
            and not getattr(self, "_finished_dumping_req_ids", None)
        )
        self._dump_batches_reaped_this_step = False
        finished_dumps = self._collect_finished_dump_reqs(
            finished_req_ids, reap_batches=reap_batches
        )
        finished_sending = finished_dumps - pending_async_loads - finished_recving
        return finished_sending or None, finished_recving or None

    def get_transfer_results(self, finished_req_ids: set[str]):
        sending, recving = self.get_finished(finished_req_ids)
        failed = self._failed_fawa_loads.intersection(recving or ())
        self._failed_fawa_loads.difference_update(failed)
        return KVConnectorTransferResults(
            finished_sending=sending or set(),
            finished_recving=recving or set(),
            failed_recving=failed,
        )

    def shutdown(self) -> None:
        if self._pending_fawa_loads:
            self._poll_pending_fawa_loads(wait_all=True)
        self._reap_dump_batches(wait_all=True)
        self._release_bound_async_load_event()


class UCMFAWALiteConnector(UCMLiteConnector):
    """UCM Lite connector for DS V4 (FAWA) models.

    Logs the FAWA topology (UCMTraceMeta) and per-request block_hashes
    (UCMTrace) for offline hit-rate simulation. No actual I/O.
    """

    @staticmethod
    def _approximate_gcd(sizes: list[int], lb: int) -> int:
        best_d, best_pad = lb, float("inf")
        hi = max(sizes) if sizes else lb
        for d in range(lb, hi + 1):
            pad = sum(-(-s // d) * d - s for s in sizes)
            if pad < best_pad:
                best_pad, best_d = pad, d
        return best_d

    @classmethod
    def _compute_fawa_sizes(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        is_ascend: bool,
        bs: int,
    ) -> tuple[int, int, int]:
        """Compute (hbm_block_data_size, fa_file_size, wa_file_size).

        Mirrors UCMFAWAConnector._init_group_metas file_size logic and
        the calculator's deriveDSv4Params hbm formula.
        """
        hf = vllm_config.model_config.hf_text_config
        ratios = _get_compress_ratios(hf)
        if not ratios:
            return 0, 0, 0
        decoder = ratios[:-1] if ratios and ratios[-1] == 0 else ratios
        num_c4a = sum(1 for r in decoder if r == 4)
        num_c128a = sum(1 for r in decoder if r == 128)
        num_total = len(decoder)
        has_mtp = (
            vllm_config.speculative_config is not None
            and vllm_config.speculative_config.num_speculative_tokens > 0
        )
        num_total_layers = num_total + (1 if has_mtp else 0)

        # num_layer_tuples (for both Ascend hbm and CUDA swa sub-group split)
        buckets = [num_c4a, num_c128a, num_total, num_c4a, num_c128a]
        lb = min(num_c4a, num_c128a) or 1
        num_tuples = cls._approximate_gcd(buckets, lb)

        # file_size (same as _init_group_metas)
        c4a_per_blk_tok = 1024 + 128 + 2  # mla + indexer + scale
        c128a_per_blk_tok = 32
        if is_ascend:
            fa_raw = bs * (c4a_per_blk_tok * num_c4a + c128a_per_blk_tok * num_c128a)
            wa_raw = 131072 * num_total_layers + (32768 + 8192) * num_c4a
        else:
            fa_raw = (37376 + 8448) * num_c4a + 1168 * num_c128a
            wa_raw = (37376 * 2) * num_total_layers + (8192 + 32768) * num_c4a
        fa_size = -(-fa_raw // 4096) * 4096  # round_up
        wa_size = -(-wa_raw // 4096) * 4096

        # hbm_block_data_size
        if is_ascend:
            tuple_bytes = bs * c4a_per_blk_tok  # bs × 1154
            hbm = num_tuples * tuple_bytes + (bs * 1024 if has_mtp else 0)
        else:
            # fp8_ds_mla layout (default): 584B/token MLA/SWA, 132B/token indexer, align=576
            mla_per_tok = 584
            idx_per_tok = 132
            align = 576
            g0 = (
                num_c4a * round_up(bs // 4 * mla_per_tok, align)
                + num_c128a * round_up(bs // 128 * mla_per_tok, align)
                + num_c4a * round_up(bs // 4 * idx_per_tok, align)
            )
            swa_subgroups = -(-num_total // num_tuples) if num_tuples else 1
            swa_sub1 = -(-num_total // swa_subgroups) if swa_subgroups else num_total
            g1 = swa_sub1 * round_up(64 * mla_per_tok, align)
            g3 = num_c4a * round_up(32768, align) + num_c4a * round_up(8192, align)
            g4 = num_c128a * round_up(32768, align)
            hbm = max(g0, g1, g3, g4)

        return hbm, fa_size, wa_size

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        if kv_cache_config is None:
            raise RuntimeError("UCMFAWALiteConnector requires kv_cache_config.")
        super().__init__(vllm_config, role, kv_cache_config)

        groups = kv_cache_config.kv_cache_groups
        is_ascend = UCMFAWAConnector.can_handle_ascend_kv_cache_config(kv_cache_config)

        if is_ascend:
            bs = UCMFAWAConnector._get_ascend_base_block_size(kv_cache_config)
            ucm_hash_bs = bs * UCMFAWAConnector.ASCEND_C4_COMPRESS_RATIO
        else:
            bs = vllm_config.cache_config.block_size
            ucm_hash_bs = UCMFAWAConnector.DEFAULT_HASH_BLOCK_SIZE

        group_specs = []
        block_sizes_for_gcd = []
        effective_block_sizes = []
        for gid, group in enumerate(groups):
            spec = group.kv_cache_spec
            nested = getattr(spec, "kv_cache_specs", None)
            inner = next(iter(nested.values())) if nested else spec
            window = getattr(inner, "sliding_window", None)
            if not nested and getattr(spec, "routing_specs", ()):
                inner = spec.routing_specs[0]
            cr = UCMFAWAConnector.ascend_compression_ratio(inner) or 1
            cr = max(cr, 1)
            bs_g = spec.block_size
            block_sizes_for_gcd.append(bs_g)
            # Ascend block_size may be physical (<=0.26) or logical (>=0.27).
            # DS V4 window groups (SWA and compressor state caches) never set
            # compress_ratio, so it defaults to 1 and logical == block_size,
            # matching the previous "window is None" special case.
            lbs = (
                UCMFAWAConnector.ascend_block_geometry(spec).logical
                if is_ascend
                else bs_g
            )
            effective_block_sizes.append(lbs)
            mtype = (
                "compress"
                if (is_ascend and window is None)
                else ("full_attention" if window is None else "sliding_window")
            )
            group_specs.append((f"G{gid}", lbs, mtype, window, cr))

        from functools import reduce
        from math import gcd, lcm

        vllm_hash_bs = reduce(gcd, block_sizes_for_gcd) if block_sizes_for_gcd else 1
        alignment = reduce(lcm, effective_block_sizes) if effective_block_sizes else 1

        hbm_data_size, fa_file, wa_file = self._compute_fawa_sizes(
            vllm_config, kv_cache_config, is_ascend, bs
        )

        self.hash_block_size = vllm_hash_bs
        self.ucm_hash_block_size = ucm_hash_bs
        self.trace_hash_block_size = max(512, vllm_hash_bs)

        logger.info(
            f"UCMTraceMeta: type=fawa, "
            f"is_mla=true, "
            f"vllm_hash_block_size={vllm_hash_bs}, "
            f"trace_hash_block_size={self.trace_hash_block_size}, "
            f"ucm_hash_block_size={ucm_hash_bs}, "
            f"hbm_block_data_size={hbm_data_size}, "
            f"fa_file_size={fa_file}, "
            f"wa_file_size={wa_file}, "
            f"alignment_tokens={alignment}, "
            f"groups={group_specs}"
        )
        logger.info("Init UCMFAWALiteConnector.")
