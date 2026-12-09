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
"""Internal components of the UCM vLLM encoder-cache connector."""

from ucm.integration.vllm.ec.common import (
    DEFAULT_CHUNK_BYTES_KB,
    ECLoadSpec,
    ECTensorInfo,
    EncoderCacheLayout,
    EncoderCacheLayoutError,
    PendingSaveHandle,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMEncoderCacheError,
    UCMECWorkerMetadata,
    build_ec_hash_meta,
    get_video_pruning_spec,
    resolve_configured_encoder_widths,
    resolve_encoder_cache_layout,
)
from ucm.integration.vllm.ec.metrics import (
    EC_METRIC_NAMES,
    UCM_EC_HAS_PROM_METRICS,
    ECMetricsRecorder,
    UCMECConnectorStats,
    UCMECPromMetrics,
    build_ec_prom_metrics,
    get_ec_metric_definitions,
    has_ucm_kv_connector,
)
from ucm.integration.vllm.ec.scheduler import (
    ECScheduler,
    EPDPolicy,
)
from ucm.integration.vllm.ec.store_adapter import (
    UCMStoreV1Adapter,
    create_ucm_ec_store,
)
from ucm.integration.vllm.ec.worker import ECWorker

__all__ = [
    "DEFAULT_CHUNK_BYTES_KB",
    "EC_METRIC_NAMES",
    "ECLoadSpec",
    "ECTensorInfo",
    "ECMetricsRecorder",
    "ECScheduler",
    "ECWorker",
    "EPDPolicy",
    "EncoderCacheLayout",
    "EncoderCacheLayoutError",
    "PendingSaveHandle",
    "UCMECConfig",
    "UCMECConnectorMetadata",
    "UCMECConnectorStats",
    "UCMECPromMetrics",
    "UCMECWorkerMetadata",
    "UCMEncoderCacheError",
    "UCMStoreV1Adapter",
    "UCM_EC_HAS_PROM_METRICS",
    "build_ec_hash_meta",
    "build_ec_prom_metrics",
    "create_ucm_ec_store",
    "get_ec_metric_definitions",
    "get_video_pruning_spec",
    "has_ucm_kv_connector",
    "resolve_configured_encoder_widths",
    "resolve_encoder_cache_layout",
]
