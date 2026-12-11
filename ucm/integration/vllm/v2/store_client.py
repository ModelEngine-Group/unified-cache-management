"""Thin Python adapter over ucm_proxy's packed two-plane Store interface.

Routing, admission, staging and publication belong to ucm/v2. This module owns
the native Assembler handle, translates recoverable UcmError statuses into
StoreIOError, packs numpy transfer ranges into raw uint64 blobs, and tracks
Worker-local in-flight jobs so Wait and GetFinished never double-consume.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
from typing import Any

import numpy as np

BLOCK_ID_SIZE = 16
# Scheduler jobs use odd IDs; each Worker allocates even IDs for layerwise IO.
# Bulk IO uses the Scheduler job ID directly. Completion queues are Worker-local.
JOB_ID_STRIDE = 2

_RECOVERABLE_STATUS_NAMES = frozenset(
    {
        "OsApiError",
        "OutOfMemory",
        "NoSpace",
        "NotFound",
        "Retry",
        "Timeout",
        "Unhealthy",
    }
)


class StoreIOError(RuntimeError):
    """Recoverable storage failure; a failed wait has already terminated IO."""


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


@dataclass
class TransferTask:
    job_id: int
    sub_job_id: int | None
    # The Worker owns this event until the native IO is terminal.
    prerequisite_handle: int = 0
    success: bool | None = None

    @property
    def io_job_id(self) -> int:
        return self.job_id if self.sub_job_id is None else self.sub_job_id


def _pack_keys(ucm_keys: tuple[bytes, ...]) -> bytes:
    return b"".join(ucm_keys)


def _unpack_keys(blob: bytes | bytearray) -> tuple[bytes, ...]:
    if len(blob) % BLOCK_ID_SIZE != 0:
        raise ValueError(
            f"Packed block ids length {len(blob)} is not a multiple of {BLOCK_ID_SIZE}"
        )
    raw = bytes(blob)
    return tuple(
        raw[offset : offset + BLOCK_ID_SIZE]
        for offset in range(0, len(raw), BLOCK_ID_SIZE)
    )


def _store_config(launch_config: dict[str, Any]) -> dict[str, Any]:
    if "store_config" in launch_config:
        return dict(launch_config["store_config"])
    return {key: value for key, value in launch_config.items() if value is not None}


def _align_batch(
    batch: TransferBatch, ucm_keys: tuple[bytes, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if batch.ucm_keys == ucm_keys:
        return batch.device_ptrs, batch.byte_sizes, batch.store_offsets
    if len(batch.ucm_keys) != len(ucm_keys):
        raise ValueError("TransferBatch keys must match PreparedJob keys")
    index_by_key = {key: index for index, key in enumerate(batch.ucm_keys)}
    try:
        row_order = [index_by_key[key] for key in ucm_keys]
    except KeyError as exc:
        raise ValueError("TransferBatch is missing a PreparedJob key") from exc
    return (
        batch.device_ptrs[row_order],
        batch.byte_sizes[row_order],
        batch.store_offsets[row_order],
    )


def _pack_transfer_batches(
    ucm_keys: tuple[bytes, ...],
    transfer_batches: tuple[TransferBatch, ...],
) -> tuple[bytes, bytes, bytes, bytes]:
    if not transfer_batches:
        raise ValueError("Transfer requires at least one TransferBatch")
    # Replicated dump shards can write a subset of the PreparedJob's keys.
    # Keep PreparedJob's key order while rejecting any key outside the window.
    batch_keys = transfer_batches[0].ucm_keys
    if batch_keys != ucm_keys:
        batch_key_set = set(batch_keys)
        if len(batch_key_set) != len(batch_keys):
            raise ValueError("TransferBatch contains duplicate UCM keys")
        ucm_keys = tuple(key for key in ucm_keys if key in batch_key_set)
        if len(ucm_keys) != len(batch_key_set):
            raise ValueError("TransferBatch contains a key outside PreparedJob")
    aligned = [_align_batch(batch, ucm_keys) for batch in transfer_batches]
    if len(aligned) == 1:
        device_ptrs, byte_sizes, store_offsets = aligned[0]
    else:
        device_ptrs = np.concatenate([item[0] for item in aligned], axis=1)
        byte_sizes = np.concatenate([item[1] for item in aligned], axis=1)
        store_offsets = np.concatenate([item[2] for item in aligned], axis=1)
    return (
        _pack_keys(ucm_keys),
        np.ascontiguousarray(device_ptrs, dtype=np.uint64).tobytes(),
        np.ascontiguousarray(byte_sizes, dtype=np.uint64).tobytes(),
        np.ascontiguousarray(store_offsets, dtype=np.uint64).tobytes(),
    )


class _StoreBinding:
    """Own the native Assembler and translate recoverable call failures."""

    def __init__(self, launch_config: dict[str, Any], runtime: dict[str, Any]) -> None:
        self._proxy = importlib.import_module(
            launch_config.get("store_module", "ucm._libs.ucm_proxy")
        )
        self._assembler = self._proxy.Assembler(_store_config(launch_config), runtime)

    @contextmanager
    def _translate_errors(self) -> Iterator[None]:
        try:
            yield
        except (OSError, MemoryError) as exc:
            raise StoreIOError(str(exc)) from exc
        except self._proxy.UcmError as exc:
            # The binding exposes Status as a text-only exception.
            # Contract/setup failures remain fatal; only explicit IO/resource
            # failures can be handled as misses or best-effort failed saves.
            status_name = str(exc).split(" ", 1)[0]
            if status_name in _RECOVERABLE_STATUS_NAMES:
                raise StoreIOError(str(exc)) from exc
            raise


class StoreSchedulerClient(_StoreBinding):
    """Metadata-plane calls over ucm_proxy.Scheduler."""

    def __init__(self, launch_config: dict[str, Any], runtime: dict[str, Any]) -> None:
        super().__init__(launch_config, runtime)
        self._scheduler = self._assembler.get_scheduler()

    def lookup_on_prefix(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        with self._translate_errors():
            return self._scheduler.lookup_on_prefix(_pack_keys(ucm_keys))

    def lookup_on_reverse(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        with self._translate_errors():
            return self._scheduler.lookup_on_reverse(_pack_keys(ucm_keys))

    def prepare_load(self, ucm_keys: tuple[bytes, ...]) -> None:
        with self._translate_errors():
            self._scheduler.prepare_load(_pack_keys(ucm_keys))

    def finish_load(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        with self._translate_errors():
            self._scheduler.finish_load(_pack_keys(ucm_keys), success)

    def prepare_dump(self, ucm_keys: tuple[bytes, ...]) -> None:
        with self._translate_errors():
            self._scheduler.prepare_dump(_pack_keys(ucm_keys))

    def finish_dump(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        with self._translate_errors():
            self._scheduler.finish_dump(_pack_keys(ucm_keys), success)

    def prepare_prefetch(self, ucm_keys: tuple[bytes, ...]) -> tuple[bytes, ...]:
        with self._translate_errors():
            return _unpack_keys(self._scheduler.prepare_prefetch(_pack_keys(ucm_keys)))

    def finish_prefetch(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        with self._translate_errors():
            self._scheduler.finish_prefetch(_pack_keys(ucm_keys), success)

    def prepare_offload(self) -> tuple[bytes, ...]:
        with self._translate_errors():
            return _unpack_keys(self._scheduler.prepare_offload())

    def finish_offload(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        with self._translate_errors():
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
        block_ids, pointers, sizes, offsets = _pack_transfer_batches(
            job.ucm_keys, transfer_batches
        )
        task = TransferTask(
            job_id=job.job_id,
            sub_job_id=sub_job_id,
            prerequisite_handle=prerequisite_handle,
        )
        with self._translate_errors():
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
        with self._translate_errors():
            native_submit(job.job_id, _pack_keys(job.ucm_keys))
        task = TransferTask(job_id=job.job_id, sub_job_id=None)
        self._tasks[task.io_job_id] = task
        return task

    def prefetch(self, job: PreparedJob) -> TransferTask:
        return self._submit_store_job(self._worker.prefetch, job)

    def offload(self, job: PreparedJob) -> TransferTask:
        return self._submit_store_job(self._worker.offload, job)

    def _complete_task(self, io_job_id: int, success: bool) -> None:
        task = self._tasks.pop(io_job_id)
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
                if str(exc).split(" ", 1)[0] == "InvalidParam":
                    raise
                self._complete_task(task.io_job_id, False)
                raise StoreIOError(str(exc)) from exc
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
