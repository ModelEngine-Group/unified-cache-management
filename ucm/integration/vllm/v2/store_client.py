"""Thin Python adapter over ucm_proxy's packed two-plane Store interface.

Routing, admission, staging and publication belong to ucm/v2. This module owns
the native Assembler handle, packs numpy transfer ranges into raw uint64 blobs,
and tracks Worker-local in-flight jobs so Wait and GetFinished never
double-consume.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from typing import Any

import numpy as np

BLOCK_ID_SIZE = 16
# Scheduler jobs use odd IDs; each Worker allocates even IDs for sub-jobs.
# Single-submit bulk IO uses the Scheduler job ID directly. Completion queues are Worker-local.
JOB_ID_STRIDE = 2


class StoreIOError(RuntimeError):
    """Raised when waiting on a transfer task that has already completed failed."""


def log_store_failure(
    logger: Any,
    exc: BaseException,
    message: str,
    *args: Any,
    client: _StoreBinding,
    level: int = logging.ERROR,
) -> None:
    """Log Store runtime errors concisely; keep tracebacks for unexpected bugs."""
    if isinstance(exc, StoreIOError) or isinstance(exc, client._proxy.UcmError):
        logger.log(level, f"{message}: %s", *args, exc, stacklevel=2)
    else:
        logger.error(message, *args, exc_info=True, stacklevel=2)


@dataclass(frozen=True)
class PreparedJob:
    """Scheduler-assigned job identity and the keys admitted by Prepare."""

    job_id: int
    ucm_keys: tuple[bytes, ...]


@dataclass(frozen=True)
class TransferBatch:
    """Device ranges and Store byte offsets; matrices are [key, segment]."""

    ucm_keys: tuple[bytes, ...]
    device_ptrs: np.ndarray
    byte_sizes: np.ndarray
    store_offsets: np.ndarray
    payload_bytes: int = 0


@dataclass
class TransferTask:
    job_id: int
    sub_job_id: int | None
    # The Worker owns this event until the native IO is terminal.
    prerequisite_handle: int = 0
    success: bool | None = None
    load_bytes: int = 0

    @property
    def io_job_id(self) -> int:
        return self.job_id if self.sub_job_id is None else self.sub_job_id


def _pack_keys(ucm_keys: tuple[bytes, ...]) -> bytes:
    return b"".join(ucm_keys)


def _unpack_keys(blob: bytes) -> tuple[bytes, ...]:
    return tuple(
        bytes(blob[offset : offset + BLOCK_ID_SIZE])
        for offset in range(0, len(blob), BLOCK_ID_SIZE)
    )


def _store_config(launch_config: dict[str, Any]) -> dict[str, Any]:
    source = (
        launch_config["store_config"]
        if "store_config" in launch_config
        else launch_config
    )
    return {key: value for key, value in source.items() if value is not None}


def _pack_transfer_batches(
    transfer_batches: tuple[TransferBatch, ...],
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Merge per-group transfer matrices along segments."""
    ucm_keys = transfer_batches[0].ucm_keys
    if len(transfer_batches) == 1:
        batch = transfer_batches[0]
        device_ptrs = batch.device_ptrs
        byte_sizes = batch.byte_sizes
        store_offsets = batch.store_offsets
    else:
        device_ptrs = np.concatenate(
            [batch.device_ptrs for batch in transfer_batches], axis=1
        )
        byte_sizes = np.concatenate(
            [batch.byte_sizes for batch in transfer_batches], axis=1
        )
        store_offsets = np.concatenate(
            [batch.store_offsets for batch in transfer_batches], axis=1
        )
    return (
        _pack_keys(ucm_keys),
        np.ascontiguousarray(device_ptrs, dtype=np.uint64),
        np.ascontiguousarray(byte_sizes, dtype=np.uint64),
        np.ascontiguousarray(store_offsets, dtype=np.uint64),
    )


class _StoreBinding:
    """Own the native Assembler handle."""

    def __init__(self, launch_config: dict[str, Any], runtime: dict[str, Any]) -> None:
        self._proxy = importlib.import_module(
            launch_config.get("store_module", "ucm._libs.ucm_proxy")
        )
        self._assembler = self._proxy.Assembler(_store_config(launch_config), runtime)


class StoreSchedulerClient(_StoreBinding):
    """Metadata-plane calls over ucm_proxy.Scheduler."""

    def __init__(self, launch_config: dict[str, Any], runtime: dict[str, Any]) -> None:
        super().__init__(launch_config, runtime)
        self._scheduler = self._assembler.get_scheduler()

    def lookup(self, ucm_keys: tuple[bytes, ...]) -> tuple[bytes, bool]:
        hits, from_lower = self._scheduler.lookup(_pack_keys(ucm_keys))
        if len(hits) != len(ucm_keys):
            raise RuntimeError(
                f"Store Lookup returned {len(hits)} hit bytes for {len(ucm_keys)} keys"
            )
        return hits, from_lower

    def lookup_on_prefix(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        return self._scheduler.lookup_on_prefix(_pack_keys(ucm_keys))

    def lookup_on_reverse(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        return self._scheduler.lookup_on_reverse(_pack_keys(ucm_keys))

    def touch(self, ucm_keys: tuple[bytes, ...]) -> None:
        self._scheduler.touch(_pack_keys(ucm_keys))

    def prepare_load(self, ucm_keys: tuple[bytes, ...]) -> None:
        self._scheduler.prepare_load(_pack_keys(ucm_keys))

    def finish_load(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        self._scheduler.finish_load(_pack_keys(ucm_keys), success)

    def prepare_dump(self, ucm_keys: tuple[bytes, ...]) -> bytes:
        mask = self._scheduler.prepare_dump(_pack_keys(ucm_keys))
        if len(mask) != len(ucm_keys):
            raise RuntimeError(
                f"Store PrepareDump returned {len(mask)} mask bytes for "
                f"{len(ucm_keys)} keys"
            )
        return mask

    def finish_dump(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        self._scheduler.finish_dump(_pack_keys(ucm_keys), success)

    def prepare_prefetch(self, ucm_keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        return _unpack_keys(self._scheduler.prepare_prefetch(_pack_keys(ucm_keys)))

    def finish_prefetch(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        self._scheduler.finish_prefetch(_pack_keys(ucm_keys), success)

    def prepare_offload(self) -> tuple[bytes, ...]:
        return _unpack_keys(self._scheduler.prepare_offload())

    def finish_offload(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        self._scheduler.finish_offload(_pack_keys(ucm_keys), success)


class StoreWorkerClient(_StoreBinding):
    """Data-plane submission and completion tracking over ucm_proxy.Worker."""

    def __init__(self, launch_config: dict[str, Any], runtime: dict[str, Any]) -> None:
        super().__init__(launch_config, runtime)
        self._worker = self._assembler.get_worker()
        self._tasks: dict[int, TransferTask] = {}
        self._sub_job_ids = count(2, JOB_ID_STRIDE)

    def _submit_transfer(
        self,
        native_submit: Callable[..., None],
        job: PreparedJob,
        transfer_batches: tuple[TransferBatch, ...],
        *,
        is_layerwise: bool,
        prerequisite_handle: int,
    ) -> TransferTask:
        sub_job_id = next(self._sub_job_ids) if is_layerwise else None
        block_ids, pointers, sizes, offsets = _pack_transfer_batches(transfer_batches)
        task = TransferTask(
            job_id=job.job_id,
            sub_job_id=sub_job_id,
            prerequisite_handle=prerequisite_handle,
        )
        native_submit(
            task.io_job_id,
            block_ids,
            pointers,
            sizes,
            offsets,
            prerequisite_handle=prerequisite_handle,
        )
        self._tasks[task.io_job_id] = task
        return task

    def load(
        self,
        job: PreparedJob,
        transfer_batches: tuple[TransferBatch, ...],
        *,
        is_layerwise: bool = False,
        prerequisite_handle: int = 0,
    ) -> TransferTask:
        return self._submit_transfer(
            self._worker.load,
            job,
            transfer_batches,
            is_layerwise=is_layerwise,
            prerequisite_handle=prerequisite_handle,
        )

    def dump(
        self,
        job: PreparedJob,
        transfer_batches: tuple[TransferBatch, ...],
        *,
        is_layerwise: bool = False,
        prerequisite_handle: int = 0,
    ) -> TransferTask:
        return self._submit_transfer(
            self._worker.dump,
            job,
            transfer_batches,
            is_layerwise=is_layerwise,
            prerequisite_handle=prerequisite_handle,
        )

    def _submit_store_job(
        self, native_submit: Callable[[int, bytes], None], job: PreparedJob
    ) -> TransferTask:
        native_submit(job.job_id, _pack_keys(job.ucm_keys))
        task = TransferTask(job_id=job.job_id, sub_job_id=None)
        self._tasks[task.io_job_id] = task
        return task

    def prefetch(self, job: PreparedJob) -> TransferTask:
        return self._submit_store_job(self._worker.prefetch, job)

    def offload(self, job: PreparedJob) -> TransferTask:
        return self._submit_store_job(self._worker.offload, job)

    def _complete_task(self, io_job_id: int, success: bool) -> None:
        task = self._tasks.pop(io_job_id, None)
        if task is not None:
            task.success = success

    def poll_finished(self) -> None:
        for io_job_id, success in self._worker.get_finished():
            self._complete_task(io_job_id, bool(success))

    def wait(self, task: TransferTask) -> None:
        if task.success is None:
            try:
                self._worker.wait(task.io_job_id)
            except self._proxy.UcmError as exc:
                # Native Wait consumes a known job even on transfer failure.
                # InvalidParam can instead mean that no completion was consumed.
                if exc.code != self._proxy.ErrorCode.InvalidParam:
                    self._complete_task(task.io_job_id, False)
                raise
            self._complete_task(task.io_job_id, True)
        if not task.success:
            raise StoreIOError(f"Store job {task.io_job_id} failed")

    def close(self) -> None:
        first_error = None
        for task in tuple(self._tasks.values()):
            try:
                self.wait(task)
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error
