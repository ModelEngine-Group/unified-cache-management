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
"""Worker-side data plane for UCM EC connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ucm.integration.vllm.ec.common import (
    PendingSaveHandle,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMEncoderCacheError,
    UCMECWorkerMetadata,
)
from ucm.integration.vllm.ec.store_adapter import UCMStoreV1Adapter
from ucm.logger import init_logger

if TYPE_CHECKING:
    from ucm.integration.vllm.ec.metrics import ECMetricsRecorder

logger = init_logger(__name__)


class ECWorker:
    """Worker-process delegate managing EC loads, saves, and completion drain."""

    def __init__(
        self,
        config: UCMECConfig,
        store: UCMStoreV1Adapter,
        *,
        is_producer: bool,
        is_consumer: bool,
        is_save_rank: bool,
        metrics: ECMetricsRecorder | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._is_producer = is_producer
        self._is_consumer = is_consumer
        self._is_save_rank = is_save_rank
        self._metrics = metrics

        self._pending_saves: list[PendingSaveHandle] = []
        self._step_saved_ids: set[str] = set()
        self._step_peak_inflight_saves = 0
        self._last_reported_inflight_saves = 0
        self._worker_meta = UCMECWorkerMetadata()

    @property
    def is_save_rank(self) -> bool:
        return self._is_save_rank

    def start_save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor] | None,
        metadata: UCMECConnectorMetadata,
    ) -> None:
        """Republish locally cached encoder outputs on EPD producer save rank."""
        if not (self._config.enable_epd_disaggregate and self._is_producer):
            return
        self._step_saved_ids.clear()
        if not self._is_save_rank or encoder_cache is None:
            return
        for identifier in metadata.save_identifiers:
            if identifier in encoder_cache:
                self.save_caches(encoder_cache, identifier)
        logger.debug(
            "EC cached saves: candidates=%d, submitted=%d",
            len(metadata.save_identifiers),
            len(self._step_saved_ids),
        )

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        metadata: UCMECConnectorMetadata,
    ) -> None:
        """Load requested EC items; drain submitted tasks and fail fast on error."""
        first_error = self._store.load_items(
            metadata.loads,
            encoder_cache,
            failed_ids=self._worker_meta.failed_load_ids,
        )
        if first_error is not None:
            identifier, cause = first_error
            raise UCMEncoderCacheError(
                identifier, "Failed to load encoder cache item"
            ) from cause

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
    ) -> None:
        """Asynchronously submit an encoder-cache tensor to the Store."""
        if not self._is_producer or not self._is_save_rank:
            return
        if (
            self._config.enable_epd_disaggregate
            and mm_hash in self._step_saved_ids
        ):
            if self._metrics is not None:
                self._metrics.inc("ec_save_dedup_skipped_total")
            return

        handle = self._store.submit_save(mm_hash, encoder_cache[mm_hash])
        if handle is None:
            self._worker_meta.failed_save_ids.add(mm_hash)
            return
        self._pending_saves.append(handle)
        if len(self._pending_saves) > self._step_peak_inflight_saves:
            self._step_peak_inflight_saves = len(self._pending_saves)
        if self._config.enable_epd_disaggregate:
            self._step_saved_ids.add(mm_hash)

    def _drain_pending_saves(self) -> None:
        if not self._pending_saves:
            return
        pending, self._pending_saves = self._pending_saves, []
        failed_ids = self._store.wait_saves(pending)
        if failed_ids:
            self._worker_meta.failed_save_ids.update(failed_ids)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        del finished_req_ids
        step_peak = max(
            self._step_peak_inflight_saves, len(self._pending_saves)
        )
        try:
            self._drain_pending_saves()
        finally:
            if self._metrics is not None and (
                step_peak > 0 or self._last_reported_inflight_saves > 0
            ):
                self._metrics.set_gauge("ec_inflight_saves", step_peak)
                self._last_reported_inflight_saves = step_peak
            self._step_peak_inflight_saves = len(self._pending_saves)
            self._step_saved_ids.clear()
        return None, None

    def build_connector_worker_meta(self) -> UCMECWorkerMetadata | None:
        if (
            not self._worker_meta.failed_load_ids
            and not self._worker_meta.failed_save_ids
        ):
            return None
        meta = self._worker_meta
        self._worker_meta = UCMECWorkerMetadata()
        return meta

    def reset(self) -> None:
        self._drain_pending_saves()
        self._step_peak_inflight_saves = 0
        self._step_saved_ids.clear()
        self._worker_meta = UCMECWorkerMetadata()

    def shutdown(self) -> None:
        self.reset()
        self._store.close()
