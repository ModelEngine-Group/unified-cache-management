"""Keep the Mamba partial-tail boundary aligned with the split's drop bit."""

from functools import wraps

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported

# Set by the Ascend mamba split patch when it suppresses the EAGLE backoff
# for one request. MambaManager keys the prompt tail with its own drop bit,
# so a suppressed split and an unsuppressed registration disagree on the
# boundary and the tail state is never keyed.
_FLAG = "_ucm_eagle_backoff_suppressed"


@when_imported("vllm.v1.core.single_type_kv_cache_manager")
def patch_mamba_partial_tail_alignment(mod):
    target = getattr(mod, "MambaManager", None)
    if target is None:
        return
    original = getattr(target, "_cache_partial_tail_block", None)
    if original is None or getattr(original, "_ucm_partial_tail_aligned", False):
        return

    @wraps(original)
    def _cache_partial_tail_block(self, request, *args, **kwargs):
        if not getattr(request, _FLAG, False) or not hasattr(
            self, "drop_eagle_checkpoint_block"
        ):
            return original(self, request, *args, **kwargs)
        saved = self.drop_eagle_checkpoint_block
        self.drop_eagle_checkpoint_block = False
        try:
            return original(self, request, *args, **kwargs)
        finally:
            self.drop_eagle_checkpoint_block = saved

    _cache_partial_tail_block._ucm_partial_tail_aligned = True
    patch_or_inject(target, "_cache_partial_tail_block", _cache_partial_tail_block)
