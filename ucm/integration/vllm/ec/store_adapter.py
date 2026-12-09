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
"""Item-level UCM StoreV1 adapter for fixed-byte EC storage."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from ucm.integration.vllm.cache_config import (
    cache_rank_count,
    configure_cache_capacity,
    configure_cache_numa,
)
from ucm.integration.vllm.device import (
    create_device,
    get_current_device_id,
    get_ucm_worker_torch_device,
)
from ucm.integration.vllm.ec.common import (
    ECLoadSpec,
    ECTensorInfo,
    EncoderCacheLayout,
    EncoderCacheLayoutError,
    PendingSaveHandle,
    UCMECConfig,
    UCMEncoderCacheError,
)
from ucm.integration.vllm.request_hasher import RequestHasher
from ucm.integration.vllm.ucm_connector import (
    _get_store_gc_block_size,
    _get_store_io_sizes,
    _scheduler_read_unique_id,
    _worker_generate_unique_id,
)
from ucm.logger import init_logger
from ucm.store.factory_v1 import UcmConnectorFactoryV1
from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from ucm.integration.vllm.ec.metrics import ECMetricsRecorder

logger = init_logger(__name__)


def create_ucm_ec_store(
    *,
    vllm_config: VllmConfig,
    role: ECConnectorRole,
    layout: EncoderCacheLayout,
    ec_config: UCMECConfig | dict[str, Any],
    device_id: int,
) -> UcmKVStoreBaseV1:
    """Create a UCM StoreV1 instance configured for fixed-byte chunk EC I/O."""
    if isinstance(ec_config, UCMECConfig):
        name = ec_config.store_connector_name
        store_config = dict(ec_config.store_connector_config)
    else:
        name = ec_config["ucm_connector_name"]
        store_config = dict(ec_config["ucm_connector_config"])
    if "use_gdr" in store_config:
        logger.warning("UCM EC ignores configured use_gdr; GDR is disabled.")

    if "storage_backends" in store_config:
        store_config["storage_backends"] = [
            path for path in store_config["storage_backends"].split(":")
        ]

    store_config["share_buffer_enable"] = True
    configure_cache_capacity(store_config, vllm_config.parallel_config)

    tensor_size_list = [layout.chunk_bytes]
    store_shard_size, store_block_size = _get_store_io_sizes(
        layout.chunk_bytes,
        layout.chunk_bytes,
    )
    gc_block_size = _get_store_gc_block_size(
        str(store_config.get("store_pipeline", "")),
        tensor_size_list,
        store_shard_size,
        store_block_size,
    )

    parallel_config = vllm_config.parallel_config
    dp_rank = parallel_config.data_parallel_rank
    if role == ECConnectorRole.WORKER:
        unique_id = _worker_generate_unique_id(prefix="ucm_ec")
    else:
        unique_id = _scheduler_read_unique_id(prefix="ucm_ec")
    unique_id = f"{unique_id}.ec.dp{dp_rank}"

    gc_owner = role == ECConnectorRole.SCHEDULER and dp_rank == 0
    local_count = cache_rank_count(parallel_config)

    store_config.update(
        {
            "unique_id": unique_id,
            "device_id": device_id,
            "local_rank_size": local_count,
            "use_gdr": False,
            "posix_gc_enable": gc_owner,
        }
    )
    if role == ECConnectorRole.WORKER:
        configure_cache_numa(
            store_config,
            create_device(),
            device_id,
            parallel_config,
            device_id % local_count,
        )
        store_config.update(
            {
                "tensor_size_list": tensor_size_list,
                "shard_size": store_shard_size,
                "block_size": store_block_size,
            }
        )
    elif gc_owner:
        store_config["block_size"] = gc_block_size

    logger.info(
        "Creating UCM EC store %s: unique_id=%s, device_id=%s, "
        "chunk_bytes=%s, store_block_size=%s, gc_block_size=%s",
        name,
        unique_id,
        device_id,
        layout.chunk_bytes,
        store_block_size,
        gc_block_size,
    )
    return UcmConnectorFactoryV1.create_connector(name, store_config)


class UCMStoreV1Adapter:
    """Item-level EC storage adapter backed by fixed-byte UCM StoreV1."""

    def __init__(
        self,
        config: UCMECConfig,
        vllm_config: VllmConfig,
        role: ECConnectorRole,
        *,
        store: UcmKVStoreBaseV1 | None = None,
        device: torch.device | None = None,
        transfer_device: Any | None = None,
        metrics: ECMetricsRecorder | None = None,
    ) -> None:
        self._config = config
        self._layout = config.layout
        self._hasher = RequestHasher(meta=config.hash_meta)
        self._metrics = metrics

        if role == ECConnectorRole.SCHEDULER:
            self._device_id = -1
            self._device: torch.device | None = None
            self._transfer_device: Any | None = None
        else:
            self._device_id = (
                0 if device is not None else get_current_device_id()
            )
            self._device = (
                device
                if device is not None
                else get_ucm_worker_torch_device(self._device_id)
            )
            self._transfer_device = (
                transfer_device
                if transfer_device is not None
                else create_device()
            )

        self._store: UcmKVStoreBaseV1 | None = (
            store
            if store is not None
            else create_ucm_ec_store(
                vllm_config=vllm_config,
                role=role,
                layout=self._layout,
                ec_config=config,
                device_id=self._device_id,
            )
        )

        logger.info(
            "Initialized UCM StoreV1 for encoder cache: role=%s, "
            "hash_seed=%s, chunk_bytes=%d",
            role.name,
            self._hasher.seed.hex(),
            self._layout.chunk_bytes,
        )
        logger.debug("UCM EC hash_meta=%s", config.hash_meta)

    def _build_tensor_info(
        self, identifier: str, num_embeds: int, width: int
    ) -> ECTensorInfo:
        if num_embeds <= 0:
            raise EncoderCacheLayoutError(
                f"Encoder-cache item {identifier!r} must have at least one row, "
                f"got {num_embeds}."
            )
        if width <= 0:
            raise EncoderCacheLayoutError(
                f"Encoder-cache item {identifier!r} must have positive width, "
                f"got {width}."
            )
        chunk_bytes = self._layout.chunk_bytes
        payload_bytes = num_embeds * width * int(self._layout.dtype.itemsize)
        num_full_chunks, tail_bytes = divmod(payload_bytes, chunk_bytes)
        num_chunks = num_full_chunks + (1 if tail_bytes else 0)
        return ECTensorInfo(
            num_embeds=num_embeds,
            width=width,
            payload_bytes=payload_bytes,
            num_chunks=num_chunks,
            num_full_chunks=num_full_chunks,
            tail_bytes=tail_bytes,
        )

    def _make_chunk_ids(
        self, identifier: str, tensor_info: ECTensorInfo
    ) -> tuple[bytes, ...]:
        if not identifier:
            raise EncoderCacheLayoutError(
                "Encoder-cache identifier must not be empty."
            )
        return tuple(
            self._hasher(
                (
                    tensor_info.width,
                    str(self._layout.dtype),
                    ("bytes", self._layout.chunk_bytes),
                    identifier,
                    tensor_info.num_embeds,
                    chunk_index,
                )
            )
            for chunk_index in range(tensor_info.num_chunks)
        )

    def make_load_spec(
        self, identifier: str, num_embeds: int, width: int
    ) -> ECLoadSpec:
        tensor_info = self._build_tensor_info(identifier, num_embeds, width)
        chunk_ids = self._make_chunk_ids(identifier, tensor_info)
        return ECLoadSpec(
            tensor_info=tensor_info,
            chunk_ids=chunk_ids,
        )

    # ==============================
    # Scheduler-side operations
    # ==============================

    def has_item(self, spec: ECLoadSpec) -> bool:
        assert self._store is not None
        start = time.perf_counter()
        try:
            last = self._store.lookup_on_prefix(list(spec.chunk_ids))
            return last == len(spec.chunk_ids) - 1
        finally:
            if self._metrics is not None:
                self._metrics.observe(
                    "ec_lookup_duration_ms",
                    (time.perf_counter() - start) * 1e3,
                )

    def batched_has_items(self, specs: Sequence[ECLoadSpec]) -> list[bool]:
        """Batch-check multiple EC items in one Store lookup.

        Currently only used by ``EPDPolicy.ensure_available()`` to probe all
        uncovered items of a request in a single round-trip.
        """
        if not specs:
            return []
        assert self._store is not None
        unique_ids = list(
            dict.fromkeys(cid for spec in specs for cid in spec.chunk_ids)
        )
        if not unique_ids:
            return [True for _ in specs]
        start = time.perf_counter()
        try:
            chunk_hits = self._store.lookup(unique_ids)
        finally:
            if self._metrics is not None:
                self._metrics.observe(
                    "ec_lookup_duration_ms",
                    (time.perf_counter() - start) * 1e3,
                )
        hit_by_id = dict(zip(unique_ids, (bool(hit) for hit in chunk_hits)))
        return [
            all(hit_by_id[cid] for cid in spec.chunk_ids) for spec in specs
        ]

    def prefetch_items(self, specs: Sequence[ECLoadSpec]) -> None:
        if not specs:
            return
        assert self._store is not None
        unique_ids = list(
            dict.fromkeys(cid for spec in specs for cid in spec.chunk_ids)
        )
        if unique_ids:
            self._store.prefetch(unique_ids)

    # ==============================
    # Worker-side operations
    # ==============================

    def _chunk_addresses(
        self,
        base_ptr: int,
        num_chunks: int,
        tail_ptr: int | None = None,
    ) -> np.ndarray:
        offsets = np.arange(num_chunks, dtype=np.uint64)
        offsets *= np.uint64(self._layout.chunk_bytes)
        offsets += np.uint64(base_ptr)
        addrs = offsets.reshape(-1, 1)
        if tail_ptr is not None:
            addrs[-1, 0] = np.uint64(tail_ptr)
        return addrs

    def _get_load_event_handle(self) -> int:
        assert self._transfer_device is not None
        if not self._config.enable_event_sync:
            self._transfer_device.synchronize()
            return 0
        event_handle = self._transfer_device.get_event_handle()
        if event_handle == 0:
            logger.warning_once(
                "Failed to record EC load event; synchronizing before load."
            )
            self._transfer_device.synchronize()
        return event_handle

    def _validate_encoder_tensor(
        self, identifier: str, tensor: torch.Tensor
    ) -> None:
        if (
            tensor.ndim != 2
            or int(tensor.shape[0]) <= 0
            or int(tensor.shape[1]) <= 0
        ):
            raise EncoderCacheLayoutError(
                f"Encoder cache {identifier!r} must be a non-empty 2-D tensor, "
                f"got shape {tuple(tensor.shape)}."
            )
        if tensor.dtype != self._layout.dtype:
            raise EncoderCacheLayoutError(
                f"Encoder cache {identifier!r} has dtype {tensor.dtype}, "
                f"expected {self._layout.dtype}."
            )
        if not tensor.is_contiguous():
            raise EncoderCacheLayoutError(
                f"Encoder cache {identifier!r} must be contiguous."
            )

    def load_items(
        self,
        specs: dict[str, ECLoadSpec],
        encoder_cache: dict[str, torch.Tensor],
        *,
        failed_ids: set[str] | None = None,
    ) -> tuple[str, Exception] | None:
        """Submit all non-resident fixed-byte loads, then drain every task.

        Full chunks DMA directly into the exact-sized destination tensor
        ``[num_embeds, width]``. Only a partial tail chunk stages through a
        temporary ``chunk_bytes`` ``uint8`` buffer, eliminating permanent HBM
        padding overhead.
        """
        assert self._store is not None
        assert self._device is not None
        assert self._transfer_device is not None

        chunk_bytes = self._layout.chunk_bytes
        pending: list[
            tuple[
                str,
                ECTensorInfo,
                torch.Tensor,
                torch.Tensor | None,
                Task,
                int,
            ]
        ] = []
        step_failed: set[str] = set()
        wait_error: tuple[str, Exception] | None = None
        skipped_items = 0
        submit_start = time.perf_counter()

        try:
            for identifier, spec in specs.items():
                if identifier in encoder_cache:
                    skipped_items += 1
                    continue
                tensor_info = spec.tensor_info
                if (
                    tensor_info.num_embeds <= 0
                    or tensor_info.width <= 0
                    or len(spec.chunk_ids) != tensor_info.num_chunks
                ):
                    raise EncoderCacheLayoutError(
                        f"Invalid load metadata for {identifier!r}: "
                        f"num_embeds={tensor_info.num_embeds}, "
                        f"width={tensor_info.width}, "
                        f"chunks={len(spec.chunk_ids)}, "
                        f"expected_chunks={tensor_info.num_chunks}."
                    )

                out = torch.empty(
                    (tensor_info.num_embeds, tensor_info.width),
                    dtype=self._layout.dtype,
                    device=self._device,
                )
                tail: torch.Tensor | None = None
                if tensor_info.tail_bytes:
                    tail = torch.empty(
                        chunk_bytes, dtype=torch.uint8, device=self._device
                    )
                dst_addrs = self._chunk_addresses(
                    out.data_ptr(),
                    tensor_info.num_chunks,
                    tail.data_ptr() if tail is not None else None,
                )
                event_handle = self._get_load_event_handle()
                try:
                    task = self._store.load_data(
                        list(spec.chunk_ids),
                        [0] * tensor_info.num_chunks,
                        dst_addrs,
                        prerequisite_handle=event_handle,
                    )
                except Exception as exc:
                    if event_handle:
                        self._transfer_device.destroy_event_handle(event_handle)
                    if failed_ids is not None:
                        failed_ids.add(identifier)
                    if self._metrics is not None:
                        self._metrics.inc("ec_load_submit_errors_total")
                    logger.error_limit(
                        "Failed to submit EC load: stage=load_submit, "
                        "identifier=%s, chunks=%d, error=%s",
                        identifier,
                        tensor_info.num_chunks,
                        exc,
                    )
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "EC load submit traceback for %s",
                            identifier,
                            exc_info=exc,
                        )
                    raise UCMEncoderCacheError(
                        identifier, "Failed to load encoder cache item"
                    ) from exc
                pending.append(
                    (
                        identifier,
                        tensor_info,
                        out,
                        tail,
                        task,
                        event_handle,
                    )
                )
        finally:
            submit_ms = (time.perf_counter() - submit_start) * 1e3
            wait_start = time.perf_counter()
            loaded_items = 0
            total_chunks = 0
            total_bytes = 0
            total_payload_bytes = 0
            for (
                identifier,
                tensor_info,
                out,
                tail,
                task,
                event_handle,
            ) in pending:
                item_start = time.perf_counter()
                try:
                    self._store.wait(task)
                    if tail is not None:
                        out.reshape(-1).view(torch.uint8)[
                            tensor_info.num_full_chunks * chunk_bytes :
                        ].copy_(tail[: tensor_info.tail_bytes])
                    encoder_cache[identifier] = out
                    loaded_items += 1
                    item_bytes = tensor_info.num_chunks * chunk_bytes
                    total_chunks += tensor_info.num_chunks
                    total_bytes += item_bytes
                    total_payload_bytes += tensor_info.payload_bytes
                    logger.debug(
                        "EC load item %s: shape=[%d, %d], chunks=%d, "
                        "bytes=%d, wait_ms=%.2f",
                        identifier,
                        tensor_info.num_embeds,
                        tensor_info.width,
                        tensor_info.num_chunks,
                        item_bytes,
                        (time.perf_counter() - item_start) * 1e3,
                    )
                except Exception as exc:
                    encoder_cache.pop(identifier, None)
                    step_failed.add(identifier)
                    if failed_ids is not None:
                        failed_ids.add(identifier)
                    if self._metrics is not None:
                        self._metrics.inc("ec_load_wait_errors_total")
                    logger.error_limit(
                        "Failed to load EC item: stage=load_wait, "
                        "identifier=%s, chunks=%d, error=%s",
                        identifier,
                        tensor_info.num_chunks,
                        exc,
                    )
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "EC load wait traceback for %s",
                            identifier,
                            exc_info=exc,
                        )
                    if wait_error is None:
                        wait_error = (identifier, exc)
                finally:
                    if event_handle:
                        self._transfer_device.destroy_event_handle(event_handle)

            if pending:
                wait_ms = (time.perf_counter() - wait_start) * 1e3
                if self._metrics is not None:
                    if loaded_items > 0:
                        self._metrics.inc("ec_load_items_total", loaded_items)
                        self._metrics.inc("ec_load_chunks_total", total_chunks)
                        self._metrics.inc(
                            "ec_load_bytes_total", total_payload_bytes
                        )
                    self._metrics.observe(
                        "ec_load_duration_ms", submit_ms + wait_ms
                    )
                logger.debug(
                    "EC loads: submitted=%d, loaded=%d, failed=%d, skipped=%d, "
                    "chunks=%d, bytes=%d, submit_ms=%.2f, wait_ms=%.2f",
                    len(pending),
                    loaded_items,
                    len(step_failed),
                    skipped_items,
                    total_chunks,
                    total_bytes,
                    submit_ms,
                    wait_ms,
                )

        return wait_error

    def submit_save(
        self,
        identifier: str,
        tensor: torch.Tensor,
    ) -> PendingSaveHandle | None:
        """Validate tensor, zero-pad byte tail if needed, fence event, and dump."""
        assert self._store is not None
        assert self._transfer_device is not None

        save_start = time.perf_counter()
        self._validate_encoder_tensor(identifier, tensor)

        chunk_bytes = self._layout.chunk_bytes
        tensor_info = self._build_tensor_info(
            identifier, int(tensor.shape[0]), int(tensor.shape[1])
        )
        chunk_ids = self._make_chunk_ids(identifier, tensor_info)

        event_handle = 0
        try:
            pinned: tuple[torch.Tensor, ...] = (tensor,)
            tail_ptr: int | None = None
            if tensor_info.tail_bytes:
                tail = torch.zeros(
                    chunk_bytes,
                    dtype=torch.uint8,
                    device=tensor.device,
                )
                tail[: tensor_info.tail_bytes].copy_(
                    tensor.reshape(-1).view(torch.uint8)[
                        tensor_info.num_full_chunks * chunk_bytes :
                    ]
                )
                tail_ptr = tail.data_ptr()
                pinned = (tensor, tail)

            src_addrs = self._chunk_addresses(
                tensor.data_ptr(), tensor_info.num_chunks, tail_ptr
            )

            event_handle = self._transfer_device.get_event_handle()
            if event_handle == 0:
                raise RuntimeError(
                    "Failed to record EC save prerequisite event."
                )
            task = self._store.dump_data(
                list(chunk_ids),
                [0] * tensor_info.num_chunks,
                src_addrs,
                prerequisite_handle=event_handle,
            )
            logger.debug(
                "EC dump item %s: shape=[%d, %d], chunks=%d, tail_bytes=%d, "
                "bytes=%d, submit_ms=%.2f",
                identifier,
                tensor_info.num_embeds,
                tensor_info.width,
                tensor_info.num_chunks,
                tensor_info.tail_bytes,
                tensor_info.num_chunks * chunk_bytes,
                (time.perf_counter() - save_start) * 1e3,
            )
            return PendingSaveHandle(
                identifier=identifier,
                task=task,
                pinned_tensors=pinned,
                event_handle=event_handle,
                num_chunks=tensor_info.num_chunks,
                payload_bytes=tensor_info.payload_bytes,
                submitted_at=save_start,
            )
        except Exception as exc:
            if event_handle:
                self._transfer_device.destroy_event_handle(event_handle)
            if self._metrics is not None:
                self._metrics.inc("ec_save_submit_errors_total")
            logger.error_limit(
                "Failed to dump EC item: stage=save_submit, identifier=%s, "
                "chunks=%d, error=%s",
                identifier,
                tensor_info.num_chunks,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "EC save submit traceback for %s", identifier, exc_info=exc
                )
            return None

    def _record_save_completed(self, handle: PendingSaveHandle) -> None:
        if self._metrics is None:
            return
        self._metrics.inc("ec_save_items_total")
        if handle.num_chunks > 0:
            self._metrics.inc("ec_save_chunks_total", handle.num_chunks)
        if handle.payload_bytes > 0:
            self._metrics.inc("ec_save_bytes_total", handle.payload_bytes)
        if handle.submitted_at > 0.0:
            self._metrics.observe(
                "ec_save_duration_ms",
                (time.perf_counter() - handle.submitted_at) * 1e3,
            )

    def wait_saves(
        self, handles: Sequence[PendingSaveHandle]
    ) -> set[str]:
        """Block until all submitted saves finish and release their events."""
        if not handles:
            return set()
        assert self._store is not None
        assert self._transfer_device is not None

        failed_ids: set[str] = set()
        for handle in handles:
            try:
                self._store.wait(handle.task)
                self._record_save_completed(handle)
            except Exception as exc:
                failed_ids.add(handle.identifier)
                if self._metrics is not None:
                    self._metrics.inc("ec_save_wait_errors_total")
                logger.error_limit(
                    "Failed to dump EC item: stage=save_wait, identifier=%s, "
                    "chunks=%d, error=%s",
                    handle.identifier,
                    handle.num_chunks,
                    exc,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "EC save wait traceback for %s",
                        handle.identifier,
                        exc_info=exc,
                    )
            finally:
                if handle.event_handle:
                    self._transfer_device.destroy_event_handle(
                        handle.event_handle
                    )
        return failed_ids

    def poll_saves(
        self, handles: list[PendingSaveHandle]
    ) -> tuple[list[PendingSaveHandle], set[str]]:
        """Non-blocking reap of finished saves (used for cross-step async saves)."""
        if not handles:
            return [], set()
        assert self._store is not None
        assert self._transfer_device is not None

        remaining: list[PendingSaveHandle] = []
        failed_ids: set[str] = set()
        for handle in handles:
            try:
                done = self._store.check(handle.task)
            except Exception as exc:
                remaining.append(handle)
                if self._metrics is not None:
                    self._metrics.inc("ec_save_wait_errors_total")
                logger.error_limit(
                    "Failed to check EC dump: stage=save_poll, identifier=%s, "
                    "chunks=%d, error=%s",
                    handle.identifier,
                    handle.num_chunks,
                    exc,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "EC save poll traceback for %s",
                        handle.identifier,
                        exc_info=exc,
                    )
                continue
            if not done:
                remaining.append(handle)
                continue
            try:
                self._store.wait(handle.task)
                self._record_save_completed(handle)
            except Exception as exc:
                failed_ids.add(handle.identifier)
                if self._metrics is not None:
                    self._metrics.inc("ec_save_wait_errors_total")
                logger.error_limit(
                    "Failed to dump EC item: stage=save_wait, identifier=%s, "
                    "chunks=%d, error=%s",
                    handle.identifier,
                    handle.num_chunks,
                    exc,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "EC save wait traceback for %s",
                        handle.identifier,
                        exc_info=exc,
                    )
            finally:
                if handle.event_handle:
                    self._transfer_device.destroy_event_handle(
                        handle.event_handle
                    )
        return remaining, failed_ids

    def close(self) -> None:
        store = self._store
        self._store = None
        if store is not None:
            close = getattr(store, "close", None)
            if callable(close):
                close()
