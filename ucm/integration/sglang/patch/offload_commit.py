"""Connect SGLang TP offload verdicts to Store V2 dump commits."""

from functools import wraps


def install_put_commit_hook(linker_type):
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    commit = getattr(UnifiedCacheLinkerWrapper, "commit_completed_offloads", None)
    if commit is None:
        raise ValueError("Sharded Store V2 Put requires SGLang's group offload verdict")
    if not getattr(commit, "_ucm_v2_hook", False):

        @wraps(commit)
        def commit_offloads(wrapper, successes):
            linker = wrapper.cache_linker
            if isinstance(linker, linker_type) and linker._coordinated_puts:
                successes = linker.commit_group_puts(successes)
            return commit(wrapper, successes)

        commit_offloads._ucm_v2_hook = True
        UnifiedCacheLinkerWrapper.commit_completed_offloads = commit_offloads
