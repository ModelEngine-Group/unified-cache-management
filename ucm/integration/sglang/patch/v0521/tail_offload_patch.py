# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Patch UnifiedCacheLinkerWrapper to allow non-tree tail offloads in its offload FIFO.

Tail pages (unaligned prompt remainders in PD mode) do not belong to any node in
``UnifiedRadixCache``. This patch lets them reuse ``cache_linker.offload()`` and
the existing cross-rank ``check_hicache_events()`` -> ``commit_completed_offloads()``
pipeline while skipping tree-node completion and lock release on settlement.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from functools import wraps
from typing import Sequence


@dataclass
class _PendingTailOffload:
    """Placeholder in ``wrapper.pending_offloads`` for a non-tree tail offload."""

    future: Future[bool]


def offload_tail(wrapper, transfers) -> Future[bool] | None:
    """Queue a tail offload through ``cache_linker.offload()`` and track it in FIFO order."""
    queued = wrapper.cache_linker.offload(transfers)
    if not queued:
        return None
    future: Future[bool] = Future()
    # Already enqueued in the cross-rank offload FIFO; prevent premature cancel()
    # so callers keep source pages alive until commit_completed_offloads() runs.
    future.set_running_or_notify_cancel()
    wrapper.pending_offloads.append(_PendingTailOffload(future))
    return future


def install_tail_offload_patch(wrapper_cls) -> None:
    """Patch ``UnifiedCacheLinkerWrapper`` methods to support ``_PendingTailOffload``."""
    if getattr(wrapper_cls, "_ucm_tail_offload", False):
        return

    original_commit = wrapper_cls.commit_completed_offloads
    original_release = wrapper_cls._release_pending_locks
    original_replace = wrapper_cls.replace_pending_offload_node

    @wraps(original_commit)
    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        for success in successes:
            pending = self.pending_offloads.pop(0)
            if isinstance(pending, _PendingTailOffload):
                if not pending.future.done():
                    pending.future.set_result(bool(success))
                continue
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

    @wraps(original_release)
    def _release_pending_locks(self) -> None:
        for node_id, lock_params in self.pending_loads.values():
            self.cache.dec_lock_ref(node_id, lock_params)
        self.pending_loads.clear()
        for pending in self.pending_offloads:
            if isinstance(pending, _PendingTailOffload):
                if not pending.future.done():
                    pending.future.set_result(False)
                continue
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, False
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()

    @wraps(original_replace)
    def replace_pending_offload_node(self, ack_id, old_node_id, new_node_ids) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if isinstance(pending, _PendingTailOffload):
                continue
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    wrapper_cls.offload_tail = offload_tail
    wrapper_cls.commit_completed_offloads = commit_completed_offloads
    wrapper_cls._release_pending_locks = _release_pending_locks
    wrapper_cls.replace_pending_offload_node = replace_pending_offload_node
    wrapper_cls._ucm_tail_offload = True


def apply() -> None:
    from sglang.srt.mem_cache.unified_cache import unified_cache_linker

    install_tail_offload_patch(unified_cache_linker.UnifiedCacheLinkerWrapper)
