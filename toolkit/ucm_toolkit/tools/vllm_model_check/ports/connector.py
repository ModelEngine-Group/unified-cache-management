# SPDX-License-Identifier: MIT
"""Connector runtime contract used by engine-specific Workers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class WorkerKVRuntime:
    worker: Any
    runner_kv: Any
    copy_mamba_after_load: bool
    pending_mamba_copy: list[Any]


class ConnectorAdapter(Protocol):
    def build_worker_kv_runtime(
        self,
        vllm_config: Any,
        worker_config: Any,
        views: dict,
        *,
        connector_version: str,
    ) -> WorkerKVRuntime: ...

    def validate_native_store(
        self,
        runtime: WorkerKVRuntime,
        *,
        local_rank: int,
        device_type: str,
        pp_size: int,
    ) -> str: ...

    def connector_chunk_size(
        self, runtime: WorkerKVRuntime, connector_version: str
    ) -> int: ...
