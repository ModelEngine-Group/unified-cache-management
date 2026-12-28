"""Restore the KV connector after a warmup OOM in vLLM 0.35.

vLLM 0.35's `_warmup_kernels` disables the connector for warmup and re-enables
it at the end, but has no try/finally. vllm-ascend catches the warmup OOM in
worker.py and skips the warmup, leaving the connector disabled. The first real
request then loses its connector metadata and produces no dump.

Wrap `_warmup_kernels` so the connector is enabled even when an exception
propagates to vllm-ascend's OOM fallback.
"""

from functools import wraps

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

_WARMUP_MODULE = "vllm.v1.worker.gpu.warmup"


@when_imported(_WARMUP_MODULE)
def patch_warmup_connector_restore(mod):
    original = getattr(mod, "_warmup_kernels", None)
    if original is None:
        logger.warning(
            "%s has no _warmup_kernels; cannot restore the KV connector after "
            "warmup",
            _WARMUP_MODULE,
        )
        return
    if getattr(original, "_ucm_connector_restore_patched", False):
        logger.debug("UCM warmup connector restore patch already applied")
        return

    @wraps(original)
    def _warmup_kernels(model_runner, *args, **kwargs):
        try:
            return original(model_runner, *args, **kwargs)
        finally:
            connector = getattr(model_runner, "kv_connector", None)
            set_disabled = getattr(connector, "set_disabled", None)
            if set_disabled is not None:
                set_disabled(False)

    _warmup_kernels._ucm_connector_restore_patched = True
    mod._warmup_kernels = _warmup_kernels
    logger.info("UCM vLLM warmup connector restore patch applied")
