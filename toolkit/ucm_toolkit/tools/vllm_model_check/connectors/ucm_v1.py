# SPDX-License-Identifier: MIT
"""UCM Connector integration kept outside the engine-neutral Worker flow."""

from __future__ import annotations

from typing import Any

from ..core.oracle import apply_mamba_align_precopy
from ..ports.connector import WorkerKVRuntime


def build_worker_kv_runtime(
    vllm_config,
    worker_config,
    views: dict,
    *,
    connector_version: str,
) -> WorkerKVRuntime:
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.worker.gpu.kv_connector import get_kv_connector

    worker = get_kv_transfer_group()
    if connector_version == "v2":
        worker.connector_worker._device = None
    runner_kv = get_kv_connector(vllm_config, views)
    pending_mamba_copy: list[Any] = []
    copy_mamba_after_load = False
    if vllm_config.device_config.device_type == "npu":
        from vllm_ascend.worker.v2.kv_connector import (
            MambaCopyKVConnector,
            needs_mamba_state_copy_after_load,
        )

        if needs_mamba_state_copy_after_load(worker):
            copy_mamba_after_load = True

            def _copy_mamba_state() -> None:
                if not pending_mamba_copy:
                    return
                requests = pending_mamba_copy.pop()
                apply_mamba_align_precopy(
                    worker_config,
                    views,
                    requests,
                    device_type=vllm_config.device_config.device_type,
                )

            runner_kv = MambaCopyKVConnector(runner_kv, _copy_mamba_state)

    return WorkerKVRuntime(
        worker=worker,
        runner_kv=runner_kv,
        copy_mamba_after_load=copy_mamba_after_load,
        pending_mamba_copy=pending_mamba_copy,
    )


def validate_native_store(
    runtime: WorkerKVRuntime, *, local_rank: int, device_type: str, pp_size: int
) -> str:
    from ucm.store.pipeline.connector import UcmPipelineStore

    inner = runtime.worker.connector
    if not isinstance(inner.store, UcmPipelineStore):
        raise RuntimeError("Native mode requires a real UcmPipelineStore")
    pipeline = inner.connector_configs[0]["ucm_connector_config"]["store_pipeline"]
    if pipeline not in ("Cache", "Cache|Posix"):
        raise RuntimeError("Native Store requires Cache or Cache|Posix")
    if device_type != "cpu" and not inner.enable_event_sync:
        raise RuntimeError("Accelerator KV requires device event synchronization")
    if pp_size > 1 and pipeline != "Cache|Posix":
        raise RuntimeError("PP requires Cache|Posix")
    if inner.device_id != local_rank:
        raise RuntimeError(
            f"Unexpected Store device {inner.device_id} for {device_type}:{local_rank}"
        )
    return pipeline


def connector_chunk_size(runtime: WorkerKVRuntime, connector_version: str) -> int:
    if connector_version == "v1":
        return int(runtime.worker.connector.get_block_size())
    return int(runtime.worker.connector_worker.layout.spec.chunk_size)


class UcmV1ConnectorAdapter:
    build_worker_kv_runtime = staticmethod(build_worker_kv_runtime)
    validate_native_store = staticmethod(validate_native_store)
    connector_chunk_size = staticmethod(connector_chunk_size)
