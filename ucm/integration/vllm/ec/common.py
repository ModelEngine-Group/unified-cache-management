# -*- coding: utf-8 -*-
#
# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Shared configuration, layout, protocol metadata, and exceptions for UCM EC."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorWorkerMetadata,
)

from ucm.logger import init_logger
from ucm.store.ucmstore_v1 import Task
from ucm.utils import Config

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

BYTES_PER_KB = 1024
DEFAULT_CHUNK_BYTES_KB = 512
CHUNK_ALIGNMENT_BYTES = 4096
DEFAULT_EPD_TIMEOUT_MS = 30000
DEFAULT_EPD_POLL_INTERVAL_S = 0.01


class EncoderCacheLayoutError(ValueError):
    """Raised when scheduler and worker cannot share a valid EC layout."""


class UCMEncoderCacheError(RuntimeError):
    """Runtime failure tied to a specific encoder-cache identifier."""

    def __init__(self, identifier: str, detail: str) -> None:
        super().__init__(f"{detail}: {identifier}")
        self.identifier = identifier


@dataclass(frozen=True, slots=True)
class EncoderCacheLayout:
    """Store-level fixed-byte chunk layout shared across all EC tensors."""

    dtype: torch.dtype
    chunk_bytes: int


@dataclass(frozen=True, slots=True)
class ECTensorInfo:
    """Derived byte and fixed-chunk geometry for one 2-D EC tensor."""

    num_embeds: int
    width: int
    payload_bytes: int
    num_chunks: int
    num_full_chunks: int
    tail_bytes: int


@dataclass(frozen=True, slots=True)
class ECLoadSpec:
    """Item-level EC tensor metadata and chunk IDs shared by scheduler and worker."""

    tensor_info: ECTensorInfo
    chunk_ids: tuple[bytes, ...]


@dataclass
class UCMECConnectorMetadata(ECConnectorMetadata):
    """Per-step metadata dispatched from ECScheduler to ECWorker."""

    loads: dict[str, ECLoadSpec] = field(default_factory=dict)
    save_identifiers: tuple[str, ...] = ()


@dataclass
class UCMECWorkerMetadata(ECConnectorWorkerMetadata):
    """Per-step failure feedback aggregated across workers back to ECScheduler."""

    failed_load_ids: set[str] = field(default_factory=set)
    failed_save_ids: set[str] = field(default_factory=set)

    def aggregate(
        self, other: ECConnectorWorkerMetadata
    ) -> UCMECWorkerMetadata:
        if not isinstance(other, UCMECWorkerMetadata):
            raise TypeError(
                "UCMECWorkerMetadata cannot aggregate "
                f"{type(other).__name__}."
            )
        return UCMECWorkerMetadata(
            failed_load_ids=self.failed_load_ids | other.failed_load_ids,
            failed_save_ids=self.failed_save_ids | other.failed_save_ids,
        )


@dataclass(slots=True)
class PendingSaveHandle:
    """In-flight save handle keeping source/tail tensors alive until completion."""

    identifier: str
    task: Task
    pinned_tensors: tuple[torch.Tensor, ...]
    event_handle: int = 0
    num_chunks: int = 0
    payload_bytes: int = 0
    submitted_at: float = 0.0


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _configured_encoder_width(model: Any) -> int:
    vision = getattr(getattr(model, "hf_config", None), "vision_config", None)
    layers = getattr(vision, "deepstack_visual_indexes", None)
    output_width = getattr(vision, "out_hidden_size", None)
    if layers and output_width is not None:
        return _positive_int("vision out_hidden_size", output_width) * (
            1 + len(layers)
        )
    return _positive_int(
        "encoder input embedding width", model.get_inputs_embeds_size()
    )


def get_video_pruning_spec(vllm_config: Any) -> tuple[str, float] | None:
    """Return ``(method, rate)`` when multimodal video pruning is enabled."""
    model_config = getattr(vllm_config, "model_config", None)
    mm_config = getattr(model_config, "multimodal_config", None)
    if mm_config is None:
        return None
    spec_fn = getattr(mm_config, "get_video_pruning_spec", None)
    if callable(spec_fn):
        spec = spec_fn()
        if spec is None:
            return None
        return (str(spec[0]), float(spec[1]))
    enabled_fn = getattr(mm_config, "is_multimodal_pruning_enabled", None)
    if callable(enabled_fn) and enabled_fn():
        rate = getattr(mm_config, "video_pruning_rate", None)
        method = str(getattr(mm_config, "video_pruning_method", "evs"))
        if rate is not None:
            return (method, float(rate))
    return None


def resolve_configured_encoder_widths(
    encoder_config: dict[str, Any],
) -> tuple[int | None, dict[str, int]]:
    """Parse optional ``encoder_cache_hidden_dim`` as uniform int or per-modality map."""
    explicit = encoder_config.get("encoder_cache_hidden_dim")
    if explicit is None:
        return None, {}
    if isinstance(explicit, dict):
        if not explicit:
            raise ValueError(
                "encoder_cache_hidden_dim mapping must not be empty."
            )
        by_modality: dict[str, int] = {}
        for modality, width in explicit.items():
            if not isinstance(modality, str) or not modality:
                raise ValueError(
                    "encoder_cache_hidden_dim keys must be non-empty modality "
                    f"names, got {modality!r}."
                )
            by_modality[modality] = _positive_int(
                f"encoder_cache_hidden_dim[{modality!r}]", width
            )
        return None, by_modality
    return _positive_int("encoder_cache_hidden_dim", explicit), {}


def resolve_encoder_cache_layout(
    vllm_config: VllmConfig,
    encoder_config: dict[str, Any],
) -> EncoderCacheLayout:
    """Resolve and validate the Store-level fixed-byte EC chunk layout."""
    model_config = vllm_config.model_config
    try:
        chunk_bytes_kb = _positive_int(
            "chunk_bytes_kb",
            encoder_config.get("chunk_bytes_kb", DEFAULT_CHUNK_BYTES_KB),
        )
    except ValueError as exc:
        raise EncoderCacheLayoutError(str(exc)) from exc

    chunk_bytes = chunk_bytes_kb * BYTES_PER_KB
    if chunk_bytes % CHUNK_ALIGNMENT_BYTES != 0:
        logger.warning(
            "EC chunk_bytes_kb=%d (%d bytes) is not a multiple of 4 KiB "
            "(4096 bytes); Posix O_DIRECT will pad physical block size to "
            "4096-byte alignment.",
            chunk_bytes_kb,
            chunk_bytes,
        )

    return EncoderCacheLayout(
        dtype=model_config.dtype,
        chunk_bytes=chunk_bytes,
    )


def _hash_multimodal_config(mm_config: Any) -> str | None:
    if mm_config is None:
        return None
    if hasattr(mm_config, "compile_factors"):
        from vllm.config.utils import hash_config

        return hash_config(mm_config)
    return mm_config.compute_hash()


def build_ec_hash_meta(
    vllm_config: VllmConfig,
    encoder_config: dict[str, Any],
) -> str:
    """Build EC hash namespace metadata isolated from KV topology settings.

    Preserves the ``ucm:ec:v2`` seed format for non-pruning deployments, and
    salts with ``(method, rate)`` whenever multimodal pruning is enabled
    (``MultiModalConfig.compile_factors()`` ignores pruning fields).
    """
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    explicit = encoder_config.get("cache_namespace")
    if explicit is not None:
        namespace_source: str | tuple[Any, ...] = str(explicit)
    else:
        mm_hash = _hash_multimodal_config(model_config.multimodal_config)
        namespace_source = (
            model_config.model,
            model_config.revision,
            model_config.code_revision,
            model_config.tokenizer_revision,
            getattr(hf_config, "_commit_hash", None),
            tuple(getattr(hf_config, "architectures", None) or ()),
            mm_hash,
        )
    vision_config = getattr(hf_config, "vision_config", None)
    deepstack_indexes = tuple(
        getattr(vision_config, "deepstack_visual_indexes", None) or ()
    )
    parts: tuple[Any, ...] = ("ucm:ec:v2", namespace_source, deepstack_indexes)
    pruning_spec = get_video_pruning_spec(vllm_config)
    if pruning_spec is not None:
        parts = (*parts, pruning_spec)
    return json.dumps(
        parts,
        ensure_ascii=False,
        separators=(",", ":"),
    )


@dataclass(frozen=True, slots=True)
class UCMECConfig:
    """Validated, immutable configuration for UCM EC connector."""

    store_connector_name: str
    store_connector_config: dict[str, Any]
    layout: EncoderCacheLayout
    hash_meta: str
    enable_epd_disaggregate: bool
    epd_timeout_ms: int
    epd_poll_interval_s: float = DEFAULT_EPD_POLL_INTERVAL_S
    enable_event_sync: bool = True
    configured_hidden_dim: int | None = None
    configured_hidden_dims: dict[str, int] = field(default_factory=dict)
    pruning_spec: tuple[str, float] | None = None
    metrics_launch_config: dict[str, Any] = field(default_factory=dict)

    @property
    def epd_timeout_s(self) -> float:
        return self.epd_timeout_ms / 1000.0

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> UCMECConfig:
        """Parse and validate EC connector settings."""
        ec_config = Config.load_ec_config(vllm_config.ec_transfer_config)
        encoder_config = ec_config["encoder_cache_config"]

        store_name = ec_config["ucm_connector_name"]
        store_config = dict(ec_config["ucm_connector_config"])
        layout = resolve_encoder_cache_layout(vllm_config, encoder_config)

        try:
            configured_hidden_dim, configured_hidden_dims = (
                resolve_configured_encoder_widths(encoder_config)
            )
        except ValueError as exc:
            raise EncoderCacheLayoutError(str(exc)) from exc

        enable_epd = encoder_config.get("enable_epd_disaggregate", False)
        if not isinstance(enable_epd, bool):
            raise ValueError("enable_epd_disaggregate must be a bool.")

        epd_timeout_ms = _positive_int(
            "epd_timeout_ms",
            encoder_config.get("epd_timeout_ms", DEFAULT_EPD_TIMEOUT_MS),
        )

        enable_event_sync = encoder_config.get("enable_event_sync", True)
        if not isinstance(enable_event_sync, bool):
            raise ValueError("enable_event_sync must be a bool.")

        metrics_launch_config: dict[str, Any] = {}
        for key in ("enable_metrics", "metrics_config_path", "metrics_config"):
            if key in ec_config:
                metrics_launch_config[key] = ec_config[key]
            elif key in encoder_config:
                metrics_launch_config[key] = encoder_config[key]

        return cls(
            store_connector_name=store_name,
            store_connector_config=store_config,
            layout=layout,
            hash_meta=build_ec_hash_meta(vllm_config, encoder_config),
            enable_epd_disaggregate=enable_epd,
            epd_timeout_ms=epd_timeout_ms,
            enable_event_sync=enable_event_sync,
            configured_hidden_dim=configured_hidden_dim,
            configured_hidden_dims=configured_hidden_dims,
            pruning_spec=get_video_pruning_spec(vllm_config),
            metrics_launch_config=metrics_launch_config,
        )
