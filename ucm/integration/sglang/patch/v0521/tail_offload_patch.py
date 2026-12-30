# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Patch UnifiedCacheLinkerWrapper to allow non-tree tail offloads in its offload FIFO.

Tail pages (unaligned prompt remainders in PD mode) do not belong to any node in
``UnifiedRadixCache``. This patch lets them reuse ``cache_linker.offload()`` and
the existing cross-rank ``check_hicache_events()`` -> ``commit_completed_offloads()``
pipeline while skipping tree-node completion and lock release on settlement.
"""

from __future__ import annotations

from functools import wraps
from typing import Sequence

_PENDING_TAIL_OFFLOAD = object()


def offload_tail(wrapper, transfers) -> bool:
    """Queue a tail offload through ``cache_linker.offload()`` and mark it in FIFO order."""
    queued = wrapper.cache_linker.offload(transfers)
    if queued:
        wrapper.pending_offloads.append(_PENDING_TAIL_OFFLOAD)
    return queued


def install_tail_offload_patch(wrapper_cls) -> None:
    """Patch ``UnifiedCacheLinkerWrapper`` methods to skip non-tree tail placeholders."""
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
            if pending is _PENDING_TAIL_OFFLOAD:
                continue
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

    @wraps(original_release)
    def _release_pending_locks(self) -> None:
        self.pending_offloads = [
            pending
            for pending in self.pending_offloads
            if pending is not _PENDING_TAIL_OFFLOAD
        ]
        return original_release(self)

    @wraps(original_replace)
    def replace_pending_offload_node(self, ack_id, old_node_id, new_node_ids) -> None:
        tail_indices = [
            index
            for index, pending in enumerate(self.pending_offloads)
            if pending is _PENDING_TAIL_OFFLOAD
        ]
        if not tail_indices:
            return original_replace(self, ack_id, old_node_id, new_node_ids)
        self.pending_offloads = [
            pending
            for pending in self.pending_offloads
            if pending is not _PENDING_TAIL_OFFLOAD
        ]
        try:
            return original_replace(self, ack_id, old_node_id, new_node_ids)
        finally:
            for index in tail_indices:
                self.pending_offloads.insert(index, _PENDING_TAIL_OFFLOAD)

    wrapper_cls.offload_tail = offload_tail
    wrapper_cls.commit_completed_offloads = commit_completed_offloads
    wrapper_cls._release_pending_locks = _release_pending_locks
    wrapper_cls.replace_pending_offload_node = replace_pending_offload_node
    wrapper_cls._ucm_tail_offload = True


def apply() -> None:
    from sglang.srt.mem_cache.unified_cache import unified_cache_linker

    install_tail_offload_patch(unified_cache_linker.UnifiedCacheLinkerWrapper)
