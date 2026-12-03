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
"""UCM-backed vLLM encoder-cache connector."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorRole,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
)

from ucm.integration.vllm.ec.common import (
    ECItemKey,
    ECLoadSpec,
    EncoderCacheLayout,
    EncoderCacheLayoutError,
    PendingSaveHandle,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMEncoderCacheError,
    UCMECWorkerMetadata,
    build_ec_hash_meta,
    make_chunk_ids,
    resolve_encoder_cache_layout,
    resolve_encoder_cache_width,
)
from ucm.integration.vllm.ec.scheduler import ECScheduler
from ucm.integration.vllm.ec.store_adapter import (
    UCMStoreV1Adapter,
    create_ucm_ec_store,
)
from ucm.integration.vllm.ec.worker import ECWorker
from ucm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _is_ec_save_rank() -> bool:
    return (
        get_pp_group().is_first_rank
        and get_tensor_model_parallel_rank() == 0
        and get_pcp_group().rank_in_group == 0
    )


class UCMECConnector(ECConnectorBase):
    """Thin role-routed ECConnectorBase facade for UCM encoder caching."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: ECConnectorRole,
    ) -> None:
        super().__init__(vllm_config, role)
        self.config = UCMECConfig.from_vllm_config(
            vllm_config, is_producer=self.is_producer
        )
        self.layout = self.config.layout
        self._store = UCMStoreV1Adapter(self.config, vllm_config, role)
        self._scheduler: ECScheduler | None = None
        self._worker: ECWorker | None = None

        save_rank = False
        if role == ECConnectorRole.SCHEDULER:
            self._scheduler = ECScheduler(
                self.config,
                vllm_config,
                self._store,
                is_producer=self.is_producer,
                is_consumer=self.is_consumer,
            )
        elif role == ECConnectorRole.WORKER:
            save_rank = _is_ec_save_rank()
            self._worker = ECWorker(
                self.config,
                self._store,
                is_producer=self.is_producer,
                is_consumer=self.is_consumer,
                is_save_rank=save_rank,
            )
        else:
            raise ValueError(f"Unknown ECConnectorRole: {role!r}")

        logger.info(
            "Initialized UCMECConnector: role=%s, producer=%s, consumer=%s, "
            "epd=%s, width=%d, dtype=%s, rows_per_chunk=%d, chunk_bytes=%d, "
            "save_rank=%s",
            role.name,
            self.is_producer,
            self.is_consumer,
            self.config.enable_epd_disaggregate,
            self.layout.width,
            self.layout.dtype,
            self.layout.rows_per_chunk,
            self.layout.chunk_bytes,
            save_rank,
        )

    def _require_metadata(self) -> UCMECConnectorMetadata:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, UCMECConnectorMetadata):
            raise TypeError(
                "UCMECConnector expected UCMECConnectorMetadata, got "
                f"{type(metadata).__name__}."
            )
        return metadata

    # ==============================
    # Scheduler-side forwarders
    # ==============================

    def bind_encoder_cache_query(
        self, query: Callable[[Request, int], int | None]
    ) -> None:
        assert self._scheduler is not None
        self._scheduler.bind_encoder_cache_query(query)

    def on_new_request(self, request: Request) -> None:
        assert self._scheduler is not None
        self._scheduler.on_new_request(request)

    def ensure_cache_available(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> bool:
        assert self._scheduler is not None
        return self._scheduler.ensure_cache_available(
            request, num_computed_tokens
        )

    def requires_encoder_cache_readmission(
        self, request: Request, input_id: int
    ) -> bool:
        assert self._scheduler is not None
        return self._scheduler.requires_encoder_cache_readmission(
            request, input_id
        )

    def has_cache_item(self, identifier: str) -> bool:
        assert self._scheduler is not None
        return self._scheduler.has_cache_item(identifier)

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        assert self._scheduler is not None
        self._scheduler.update_state_after_alloc(request, index)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMECConnectorMetadata:
        assert self._scheduler is not None
        return self._scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(
        self, connector_output: ECConnectorOutput
    ) -> None:
        assert self._scheduler is not None
        self._scheduler.update_connector_output(connector_output)

    def take_unavailable_requests(self) -> set[str]:
        assert self._scheduler is not None
        return self._scheduler.take_unavailable_requests()

    def request_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self._scheduler is not None
        return self._scheduler.request_finished(request)

    # ==============================
    # Worker-side forwarders
    # ==============================

    def start_save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        if not (self.config.enable_epd_disaggregate and self.is_producer):
            return
        if not self._worker.is_save_rank or encoder_cache is None:
            self._worker.start_save_caches(
                encoder_cache, UCMECConnectorMetadata()
            )
            return
        self._worker.start_save_caches(encoder_cache, self._require_metadata())

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        self._worker.start_load_caches(encoder_cache, self._require_metadata())

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        **kwargs: Any,
    ) -> None:
        del kwargs
        assert self._worker is not None
        self._worker.save_caches(encoder_cache, mm_hash)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        assert self._worker is not None
        return self._worker.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> UCMECWorkerMetadata | None:
        assert self._worker is not None
        return self._worker.build_connector_worker_meta()

    # ==============================
    # Shared lifecycle
    # ==============================

    def reset(self) -> None:
        if self._scheduler is not None:
            self._scheduler.reset()
        if self._worker is not None:
            self._worker.reset()

    def shutdown(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown()
        if self._worker is not None:
            self._worker.shutdown()
        self.clear_connector_metadata()


__all__ = [
    "ECItemKey",
    "ECLoadSpec",
    "EncoderCacheLayout",
    "EncoderCacheLayoutError",
    "PendingSaveHandle",
    "UCMECConfig",
    "UCMECConnector",
    "UCMECConnectorMetadata",
    "UCMECWorkerMetadata",
    "UCMEncoderCacheError",
    "UCMStoreV1Adapter",
    "build_ec_hash_meta",
    "create_ucm_ec_store",
    "make_chunk_ids",
    "resolve_encoder_cache_layout",
    "resolve_encoder_cache_width",
]
