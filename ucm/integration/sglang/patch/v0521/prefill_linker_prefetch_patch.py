"""Backport the Prefill admission guard from SGLang #45600.

Set "load_mode": "prefetch" in --unified-cache-external-linker-config on
Prefill workers (PP=1).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from functools import update_wrapper, wraps


def _patch_admission(original):
    # Keep the native continue inside the priority-ordered admission loop.
    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    function = tree.body[0]
    targets = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and ast.unparse(node.test)
        == "self.enable_hicache_storage or self.enable_lmcache"
        and isinstance(node.body[0], ast.Assign)
        and isinstance(node.body[0].value, ast.Call)
        and ast.unparse(node.body[0].value.func)
        == "self.tree_cache.check_prefetch_progress"
    ]
    if len(targets) != 1 or function.decorator_list or original.__closure__:
        raise RuntimeError("Unsupported SGLang Prefill admission loop")
    guard = targets[0].test
    enabled = ast.parse(
        'getattr(self.tree_cache, "_ucm_prefill_prefetch", False)', mode="eval"
    ).body
    guard.values.append(ast.copy_location(enabled, guard))
    ast.increment_lineno(ast.fix_missing_locations(tree), first - 1)
    namespace = {}
    exec(
        compile(tree, original.__code__.co_filename, "exec"),
        original.__globals__,
        namespace,
    )
    return update_wrapper(namespace[function.name], original)


def _install_hooks(scheduler):
    original_prefetch = scheduler._prefetch_kvcache
    if getattr(original_prefetch, "_ucm_prefill_prefetch", False):
        return
    original_idle = scheduler.is_fully_idle
    original_paused = scheduler._record_scheduler_state_for_paused_engine
    original_flush = scheduler.flush_cache

    @wraps(original_prefetch)
    def prefetch_kvcache(self, req, storage_hit_end=None):
        if getattr(self.tree_cache, "_ucm_prefill_prefetch", False):
            # Retract can requeue requests after the engine has paused.
            if self._engine_paused:
                return
            # v0.5.21 rejects oversized prompts before creating the sender.
            queue = self.disagg_prefill_bootstrap_queue
            if (
                queue is not None
                and len(req.origin_input_ids) > queue.max_total_num_tokens
            ):
                return
            return self.tree_cache.linker.prefetch(req)
        return original_prefetch(self, req, storage_hit_end)

    @wraps(original_idle)
    def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
        idle = original_idle(
            self, for_health_check=for_health_check, ignore_waiting=ignore_waiting
        )
        if (
            idle
            and not for_health_check
            and getattr(self.tree_cache, "_ucm_prefill_prefetch", False)
        ):
            return not self.tree_cache.linker._ucm_prefetches
        return idle

    @wraps(original_paused)
    def record_paused(self):
        # Paused loops skip the usual cache event polling.
        if getattr(self.tree_cache, "_ucm_prefill_prefetch", False):
            self.tree_cache.linker.check_prefetch_events()
        return original_paused(self)

    @wraps(original_flush)
    def flush_cache(self, empty_cache=True):
        if (
            self._engine_paused
            and getattr(self.tree_cache, "_ucm_prefill_prefetch", False)
            and original_idle(self, ignore_waiting=True)
        ):
            linker = self.tree_cache.linker
            for request in linker._ucm_prefetches:
                linker.cancel_prefetch(request)
            # The normal idle guard still blocks reset until all ranks finish.
            linker.check_prefetch_events()
        return original_flush(self, empty_cache=empty_cache)

    scheduler._record_scheduler_state_for_paused_engine = record_paused
    scheduler.flush_cache = flush_cache
    scheduler._get_new_batch_prefill_raw = _patch_admission(
        scheduler._get_new_batch_prefill_raw
    )
    scheduler.is_fully_idle = is_fully_idle
    prefetch_kvcache._ucm_prefill_prefetch = True
    scheduler._prefetch_kvcache = prefetch_kvcache


def apply(cache, linker):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )

    from ucm.integration.sglang.ucm_direct_linker import UcmDirectLinker

    if not isinstance(linker, UcmDirectLinker):
        raise ValueError("Prefill prefetch requires a UCM direct or layer-wise linker")
    if cache.pp_size > 1:
        raise ValueError("External linker prefetch currently requires PP=1.")
    cache.prefetch_stop_policy = linker.prefetch_policy
    _, _, cache.prefetch_timeout_base, per_ki_token, _ = (
        HybridCacheController.parse_storage_backend_extra_config(None)
    )
    cache.prefetch_timeout_per_page = per_ki_token * cache.page_size / 1024
    _install_hooks(Scheduler)
    cache._ucm_prefill_prefetch = True
