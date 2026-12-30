# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Track in-flight UcmDirectLinker offload writes via its wrapper FIFO."""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future
from functools import wraps
from typing import Any, Sequence

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer


class OffloadWriteTracker:
    """Wrap a UnifiedCacheLinkerWrapper's offload FIFO to track pool keys and submit tail offloads."""

    def __init__(self, wrapper: Any) -> None:
        self._wrapper = wrapper
        self._linker = wrapper.cache_linker
        self._lock = threading.Lock()
        self._fifo: deque[
            tuple[tuple[tuple[PoolName, str], ...], Future[bool] | None]
        ] = deque()
        self._inflight_keys: dict[tuple[PoolName, str], set[Future[bool]]] = {}
        self._last_enqueued_receipt: Future[bool] | None = None
        self._attached = False
        self._closed = False

    def attach(self) -> OffloadWriteTracker:
        """Hook linker offload/reset/close and wrapper commit_completed_offloads."""
        if self._attached:
            return self
        linker = self._linker
        wrapper = self._wrapper
        original_offload = linker.offload
        original_commit = wrapper.commit_completed_offloads
        original_reset = linker.reset
        original_close = linker.close

        @wraps(original_offload)
        def tracked_offload(transfers: list[PoolTransfer], *args, **kwargs) -> bool:
            queued = original_offload(transfers, *args, **kwargs)
            if queued:
                self._record_enqueued(transfers)
            return queued

        @wraps(original_commit)
        def tracked_commit(successes: Sequence[bool]) -> None:
            original_commit(successes)
            for success in successes:
                self._settle_next(bool(success))

        @wraps(original_reset)
        def tracked_reset() -> None:
            try:
                original_reset()
            finally:
                self._fail_remaining()

        @wraps(original_close)
        def tracked_close() -> None:
            try:
                original_close()
            finally:
                self.close()

        linker.offload = tracked_offload
        wrapper.commit_completed_offloads = tracked_commit
        linker.reset = tracked_reset
        linker.close = tracked_close
        self._attached = True
        return self

    @staticmethod
    def _extract_pool_keys(
        transfers: list[PoolTransfer],
    ) -> tuple[tuple[PoolName, str], ...]:
        return tuple(
            (transfer.name, key)
            for transfer in transfers
            for key in (transfer.keys or ())
        )

    def _remove_inflight_keys(
        self, keys: tuple[tuple[PoolName, str], ...], receipt: Future[bool]
    ) -> None:
        for key in keys:
            bucket = self._inflight_keys.get(key)
            if bucket is not None:
                bucket.discard(receipt)
                if not bucket:
                    self._inflight_keys.pop(key, None)

    def _record_enqueued(self, transfers: list[PoolTransfer]) -> None:
        keys = self._extract_pool_keys(transfers)
        receipt: Future[bool] | None = Future() if keys else None
        with self._lock:
            self._fifo.append((keys, receipt))
            self._last_enqueued_receipt = receipt
            if receipt is not None:
                for key in keys:
                    self._inflight_keys.setdefault(key, set()).add(receipt)

    def _settle_next(self, success: bool) -> None:
        with self._lock:
            if not self._fifo:
                return
            keys, receipt = self._fifo.popleft()
            if receipt is not None:
                self._remove_inflight_keys(keys, receipt)
        if receipt is not None and not receipt.done():
            receipt.set_result(success)

    def _fail_remaining(self) -> None:
        with self._lock:
            remaining = [
                (keys, receipt) for keys, receipt in self._fifo if receipt is not None
            ]
            self._fifo.clear()
            for keys, receipt in remaining:
                self._remove_inflight_keys(keys, receipt)
        for _, receipt in remaining:
            if not receipt.done():
                receipt.set_result(False)

    def close(self) -> None:
        self._closed = True
        self._fail_remaining()

    def submit_offload(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Submit a non-tree tail offload through wrapper.offload_tail()."""
        if self._closed:
            return None
        offload_tail = getattr(self._wrapper, "offload_tail", None)
        if not callable(offload_tail):
            raise RuntimeError(
                "OffloadWriteTracker.submit_offload requires a tail-offload-patched wrapper"
            )
        if not self._attached:
            raise RuntimeError(
                "OffloadWriteTracker.submit_offload requires attach() to be called first"
            )
        with self._lock:
            self._last_enqueued_receipt = None
        if not offload_tail(transfers):
            return None
        with self._lock:
            receipt = self._last_enqueued_receipt
            self._last_enqueued_receipt = None
        if receipt is None:
            return None
        # Already enqueued in the cross-rank offload FIFO; prevent premature cancel()
        # so callers keep source pages alive until commit_completed_offloads() runs.
        receipt.set_running_or_notify_cancel()
        return receipt

    def wait_keys(
        self, page_hashes: list[str], pool: PoolName = PoolName.KV
    ) -> Future[bool]:
        """Wait for any in-flight local writes covering ``page_hashes`` in ``pool``."""
        result: Future[bool] = Future()
        pending: set[Future[bool]] = set()
        with self._lock:
            for key in page_hashes:
                receipts = self._inflight_keys.get((pool, key))
                if receipts:
                    pending.update(receipts)

        lock = threading.Lock()

        def complete(_=None) -> None:
            with lock:
                if not result.done() and all(future.done() for future in pending):
                    result.set_result(
                        all(
                            not future.cancelled() and future.result()
                            for future in pending
                        )
                    )

        for future in pending:
            future.add_done_callback(complete)
        complete()
        return result
