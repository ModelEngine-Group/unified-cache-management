"""Log the effective linker mode and request-level external KV matches.

Installed by the opt-in patch entry point for both native and backported
linker support. The linker itself does not install or depend on this patch.
"""

import importlib
from functools import wraps

from ucm.logger import init_logger

logger = init_logger(__name__)


def install_cache_match_logging() -> None:
    try:
        module = importlib.import_module(
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker"
        )
        wrapper = module.UnifiedCacheLinkerWrapper
        original = wrapper.match
    except (ImportError, AttributeError):
        logger.warning("SGLang match wrapper unavailable; cache-match logging skipped.")
        return
    if getattr(original, "_ucm_cache_match_logging", False):
        return
    linker_type = importlib.import_module(
        "ucm.integration.sglang.ucm_direct_linker"
    ).UcmDirectLinker
    get_parallel = importlib.import_module("sglang.srt.runtime_context").get_parallel
    original_init = wrapper.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        linker = getattr(self, "cache_linker", None)
        load_mode = getattr(self, "load_mode", None)
        if (
            load_mode is None
            or not isinstance(linker, linker_type)
            or linker._tp_rank != 0
        ):
            return
        lookup_mode = "sync"
        if load_mode == "prefetch" and getattr(self, "prefetch_async_lookup", False):
            lookup_mode = "async"
        logger.info(
            "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheConfig] "
            "load_mode=%s lookup_mode=%s",
            linker._dp_rank,
            linker._attn_dp_rank,
            linker._tp_rank,
            load_mode,
            lookup_mode,
        )

    def log_match(linker, req, result=None, matched=None):
        if isinstance(linker, linker_type):
            try:
                parallel = get_parallel()
                if (
                    linker._tp_rank != 0
                    or parallel.attn_cp_rank != 0
                    or parallel.pp_rank != 0
                ):
                    return
                if getattr(req, "_ucm_cache_match_logged", False):
                    return
                if result is None:
                    # Prefetch admission already includes restored KV in the prefix.
                    start = req.storage_hit_start
                    external_tokens = 0
                    if start is not None:
                        external_tokens = max(
                            0, min(req.storage_hit_length, req.prefix_len - start)
                        )
                    device_tokens = req.prefix_len - external_tokens
                else:
                    device_tokens = result.device_prefix_len
                    external_tokens = (
                        0 if matched is result else matched.host_hit_length
                    )
                message = (
                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheMatch] "
                    "request_id=%s total_tokens=%d "
                    "hit_hbm_tokens=%d hit_external_tokens=%d"
                )
                values = (
                    linker._dp_rank,
                    linker._attn_dp_rank,
                    linker._tp_rank,
                    req.rid,
                    len(req.origin_input_ids),
                    device_tokens,
                    external_tokens,
                )
                # info_once deduplicates full arguments, so changed hit counts
                # would log again after external KV has been loaded into HBM.
                # Keep the first-match marker on the request instead.
                req._ucm_cache_match_logged = True
                logger.info(message, *values)
            except (AttributeError, TypeError):
                # Logging must not invalidate a successful match on API drift.
                logger.warning_once(
                    "SGLang request/match fields unavailable; cache-match log skipped."
                )

    @wraps(original)
    def match(self, key, req, result):
        matched = original(self, key, req, result)
        # An unchanged result means no external prefix was accepted.
        log_match(self.cache_linker, req, result, matched)
        return matched

    match._ucm_cache_match_logging = True
    wrapper.match = match
    wrapper.__init__ = init
    if hasattr(wrapper, "_finish_prefetch"):
        _install_prefetch_match_logging(log_match)


def _install_prefetch_match_logging(log_match):
    for module_name in (
        "sglang.srt.managers.scheduler_components.prefill_admission",
        "sglang.srt.managers.schedule_policy",
    ):
        try:
            adder = importlib.import_module(module_name).PrefillAdder
            original = adder.add_one_req
            break
        except (ImportError, AttributeError):
            continue
    else:
        logger.warning(
            "SGLang prefill admission unavailable; prefetch match logging skipped."
        )
        return

    @wraps(original)
    def add_one_req(self, req, *args, **kwargs):
        count = len(self.can_run_list)
        result = original(self, req, *args, **kwargs)
        if len(self.can_run_list) == count or self.can_run_list[-1] is not req:
            return result
        wrapper = getattr(self.tree_cache, "linker", None)
        if getattr(wrapper, "load_mode", None) == "prefetch":
            # Admission follows the post-prefetch match.
            log_match(wrapper.cache_linker, req)
        return result

    adder.add_one_req = add_one_req
