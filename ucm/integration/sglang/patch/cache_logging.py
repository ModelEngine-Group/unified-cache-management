"""Request-level logging for the SGLang Linker and HiCache backends."""

import importlib
import sys
from contextvars import ContextVar
from functools import wraps

from ucm.logger import init_logger

logger = init_logger(__name__)
_current_load = ContextVar("ucm_hicache_load", default=None)


def _log_cache_match(req, ranks, device, external, host=None):
    # Chunked prefill may revisit the request after KV has moved into HBM.
    if getattr(req, "_ucm_cache_match_logged", False):
        return
    message = (
        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheMatch] "
        "request_id=%s total_tokens=%d hit_hbm_tokens=%d hit_external_tokens=%d"
    )
    values = (*ranks, req.rid, len(req.origin_input_ids), device, external)
    if host is not None:
        message += " hit_host_tokens=%d"
        values += (host,)
    req._ucm_cache_match_logged = True
    logger.info(message, *values)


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
                _log_cache_match(
                    req,
                    (linker._dp_rank, linker._attn_dp_rank, linker._tp_rank),
                    device_tokens,
                    external_tokens,
                )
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


def _hicache_ranks(controller, *, match=False):
    store = getattr(controller, "storage_backend", None)
    connector = getattr(store, "connector", None)
    ranks = getattr(connector, "_hicache_log_ranks", None)
    if ranks is None:
        return None
    dp, attn_dp, tp, cp, pp = ranks
    if match and (tp or cp or pp):
        return None
    if attn_dp is None:
        # Before 0.5.22 attention DP was held on the controller only.
        attn_dp = getattr(controller, "dp_rank", 0) or 0
    return dp, attn_dp, tp


def _wrap_hicache_extend(original):
    @wraps(original)
    def prepare_for_extend(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        controller = getattr(
            getattr(self, "tree_cache", None), "cache_controller", None
        )
        ranks = _hicache_ranks(controller, match=True)
        if ranks is None:
            return result
        for req in getattr(self, "reqs", ()):
            # After prefetch, HiCache splits the usable prefix into three tiers.
            if not getattr(req, "_cache_breakdown_computed", True):
                continue
            try:
                _log_cache_match(
                    req,
                    ranks,
                    req.cached_tokens_device,
                    req.cached_tokens_storage,
                    req.cached_tokens_host,
                )
            except (AttributeError, TypeError):
                logger.warning_once(
                    "HiCache cache breakdown unavailable, skipping match log."
                )
        return result

    return prepare_for_extend


def _log_load_failure(pool):
    # A failed wait is converted into False entries by the connector, so it
    # cannot be observed as an exception by the controller.
    current = _current_load.get()
    if current is None:
        return False
    ranks, rid, _ = current
    error = sys.exc_info()[1]
    logger.exception(
        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] [CacheLoad] "
        "load_failed request_id=%s pool=%s error=%r",
        *ranks,
        rid,
        pool,
        error,
    )
    # Some releases catch submit errors inside the controller. Others let
    # the same error escape the transfer, where it must not be logged twice.
    _current_load.set((ranks, rid, error))
    return True


def _wrap_hicache_prefetch(original, *, lookup):

    @wraps(original)
    def prefetch(self, operation, *args, **kwargs):
        ranks = _hicache_ranks(self)
        if ranks is None or _current_load.get() is not None:
            return original(self, operation, *args, **kwargs)
        rid = getattr(operation, "request_id", None)
        token = None if lookup else _current_load.set((ranks, rid, None))
        try:
            return original(self, operation, *args, **kwargs)
        except Exception as error:
            if not lookup and _current_load.get()[2] is error:
                raise
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] %s request_id=%s error=%r",
                *ranks,
                "[CacheLookup] lookup_failed" if lookup else "[CacheLoad] load_failed",
                rid,
                error,
            )
            raise
        finally:
            if token is not None:
                _current_load.reset(token)

    return prefetch


def install_hicache_logging() -> None:
    """Bind controller hooks only when this process constructs a HiCache store."""
    try:
        module = importlib.import_module("ucm.integration.sglang.ucm_connector")
        cls = module.SglangUcmConnector
    except (ImportError, AttributeError):
        logger.warning("HiCache connector unavailable, skipping HiCache logging.")
        return
    original = cls.from_hicache.__func__
    if getattr(original, "_ucm_hicache_logging", False):
        return

    @wraps(original)
    def from_hicache(cls, storage_config, *args, **kwargs):
        connector = original(cls, storage_config, *args, **kwargs)
        parallel = module.get_parallel() if module.get_parallel is not None else None
        _bind_hicache_logging(connector, storage_config, parallel)
        return connector

    from_hicache._ucm_hicache_logging = True
    cls.from_hicache = classmethod(from_hicache)


def _bind_hicache_logging(connector, config, parallel):
    connector._log_hicache_load_failure = _log_load_failure
    connector._hicache_log_ranks = (
        getattr(parallel, "dp_rank", None) or 0,
        getattr(config, "dp_rank", None),
        connector.tp_rank,
        getattr(config, "attn_cp_rank", 0),
        connector.pp_rank,
    )
    # Registration runs inside the scheduler. Avoid importing an optional
    # hybrid controller on releases that do not use it.
    targets = (
        ("managers.schedule_batch", "ScheduleBatch", ("prepare_for_extend",)),
        (
            "managers.cache_controller",
            "HiCacheController",
            ("_storage_hit_query", "_page_transfer"),
        ),
        (
            "mem_cache.hybrid_cache.hybrid_cache_controller",
            "HybridCacheController",
            ("_storage_hit_query", "_page_transfer"),
        ),
    )
    for path, name, methods in targets:
        cls = getattr(sys.modules.get("sglang.srt." + path), name, None)
        if cls is None:
            continue
        for method in methods:
            original = vars(cls).get(method)
            if original is None or getattr(original, "_ucm_hicache_logging", False):
                continue
            if method == "prepare_for_extend":
                wrapped = _wrap_hicache_extend(original)
            else:
                wrapped = _wrap_hicache_prefetch(
                    original, lookup=method == "_storage_hit_query"
                )
            wrapped._ucm_hicache_logging = True
            setattr(cls, method, wrapped)
