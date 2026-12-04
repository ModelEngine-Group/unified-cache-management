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

from ucm.integration.vllm.request_hasher import RequestHasher
from ucm.store.ucmstore_v1 import Task
from ucm.utils import Config

if TYPE_CHECKING:
    from vllm.config import VllmConfig

DEFAULT_EPD_TIMEOUT_MS = 30000
DEFAULT_EPD_POLL_INTERVAL_S = 0.01
PRODUCER_EVENT_STAGES = frozenset({"Cache", "Mooncake", "YuanRong"})


class EncoderCacheLayoutError(ValueError):
    """Raised when scheduler and worker cannot share one fixed EC layout."""


class UCMEncoderCacheError(RuntimeError):
    """Runtime failure tied to a specific encoder-cache identifier."""

    def __init__(self, identifier: str, detail: str) -> None:
        super().__init__(f"{detail}: {identifier}")
        self.identifier = identifier


@dataclass(frozen=True, slots=True)
class EncoderCacheLayout:
    """Fixed-row chunk geometry for 2-D encoder cache tensors ``[N, D]``."""

    width: int
    dtype: torch.dtype
    rows_per_chunk: int
    chunk_bytes: int


@dataclass(frozen=True, slots=True)
class ECItemKey:
    """Item-level storage key abstracting underlying Store addressing."""

    identifier: str
    num_embeds: int
    chunk_ids: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class ECLoadSpec:
    """Scheduler-to-worker load specification for one encoder-cache item."""

    num_embeds: int
    chunk_ids: tuple[bytes, ...]


@dataclass
class UCMECConnectorMetadata(ECConnectorMetadata):
    """Per-step metadata dispatched from ECScheduler to ECWorker."""

    loads: dict[str, ECLoadSpec] = field(default_factory=dict)
    save_identifiers: tuple[str, ...] = ()


@dataclass
class UCMECWorkerMetadata(ECConnectorWorkerMetadata):
    """Per-step feedback aggregated across workers back to ECScheduler."""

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


def resolve_encoder_cache_width(
    vllm_config: Any, encoder_config: dict[str, Any]
) -> int:
    """Resolve fixed encoder output width and validate against measured widths."""
    explicit = encoder_config.get("encoder_cache_hidden_dim")
    if explicit is not None:
        configured = _positive_int("encoder_cache_hidden_dim", explicit)
    else:
        configured = _configured_encoder_width(vllm_config.model_config)

    transfer = getattr(vllm_config, "ec_transfer_config", None)
    measured = getattr(transfer, "mm_encoder_output_widths", None)
    if measured is not None and not isinstance(measured, dict):
        raise ValueError("mm_encoder_output_widths must be a mapping.")
    if measured:
        widths = {
            _positive_int(f"encoder output width for {modality}", width)
            for modality, width in measured.items()
        }
        if len(widths) != 1:
            raise ValueError(
                "UCM EC requires one fixed encoder output width across "
                f"modalities; got {measured!r}."
            )
        width = widths.pop()
        if configured != width:
            raise ValueError(
                f"Configured/inferred EC width={configured} disagrees with "
                f"measured encoder output width={width}. Set "
                f"encoder_cache_hidden_dim={width} consistently on E and PD "
                "before starting their workers."
            )
        return width
    return configured


def resolve_encoder_cache_layout(
    vllm_config: VllmConfig,
    encoder_config: dict[str, Any],
) -> EncoderCacheLayout:
    """Resolve and validate the fixed-row EC chunk layout."""
    model_config = vllm_config.model_config
    try:
        width = resolve_encoder_cache_width(vllm_config, encoder_config)
        rows_per_chunk = _positive_int("chunk_size", encoder_config["chunk_size"])
    except ValueError as exc:
        raise EncoderCacheLayoutError(str(exc)) from exc

    dtype = model_config.dtype
    chunk_bytes = rows_per_chunk * width * int(dtype.itemsize)
    return EncoderCacheLayout(
        width=width,
        dtype=dtype,
        rows_per_chunk=rows_per_chunk,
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
    """Build EC hash namespace metadata isolated from KV topology settings."""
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
    return json.dumps(
        ("ucm:ec:v2", namespace_source, deepstack_indexes),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def make_chunk_ids(
    *,
    identifier: str,
    num_embeds: int,
    layout: EncoderCacheLayout,
    hasher: RequestHasher,
) -> tuple[bytes, ...]:
    """Compute deterministic fixed-row chunk IDs for an EC item."""
    if not identifier:
        raise EncoderCacheLayoutError(
            "Encoder-cache identifier must not be empty."
        )
    if num_embeds <= 0:
        raise EncoderCacheLayoutError(
            f"Encoder-cache item {identifier!r} must have at least one row, "
            f"got {num_embeds}."
        )
    num_chunks = (num_embeds + layout.rows_per_chunk - 1) // layout.rows_per_chunk
    return tuple(
        hasher(
            (
                layout.width,
                str(layout.dtype),
                layout.rows_per_chunk,
                identifier,
                num_embeds,
                chunk_index,
            )
        )
        for chunk_index in range(num_chunks)
    )


@dataclass(frozen=True, slots=True)
class UCMECConfig:
    """Validated, immutable configuration for UCM EC connector components."""

    store_connector_name: str
    store_connector_config: dict[str, Any]
    layout: EncoderCacheLayout
    hash_meta: str
    enable_epd_disaggregate: bool
    epd_timeout_ms: int
    epd_poll_interval_s: float = DEFAULT_EPD_POLL_INTERVAL_S
    enable_event_sync: bool = True
    store_unique_id: str | None = None
    metrics_launch_config: dict[str, Any] = field(default_factory=dict)

    @property
    def epd_timeout_s(self) -> float:
        return self.epd_timeout_ms / 1000.0

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        *,
        is_producer: bool,
    ) -> UCMECConfig:
        """Parse and fail-fast validate all EC connector settings at startup."""
        mm_config = vllm_config.model_config.multimodal_config
        if mm_config is not None and mm_config.is_multimodal_pruning_enabled():
            raise EncoderCacheLayoutError(
                "UCM EC does not support multimodal pruning."
            )

        ec_config = Config.load_ec_config(vllm_config.ec_transfer_config)
        encoder_config = ec_config["encoder_cache_config"]
        store_name = ec_config["ucm_connector_name"]
        store_config = dict(ec_config["ucm_connector_config"])

        layout = resolve_encoder_cache_layout(vllm_config, encoder_config)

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

        pipeline = str(store_config.get("store_pipeline", ""))
        if is_producer and (
            store_name != "UcmPipelineStore"
            or pipeline.split("|")[0] not in PRODUCER_EVENT_STAGES
        ):
            raise ValueError(
                "UCM EC asynchronous saves require UcmPipelineStore with a "
                "Cache, Mooncake, or YuanRong first stage that queues "
                "prerequisite event waits."
            )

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
            store_unique_id=encoder_config.get("store_unique_id"),
            metrics_launch_config=metrics_launch_config,
        )
