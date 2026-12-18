"""UCM-local view of vLLM 0.35 per-layer layouts and group policies."""

from copy import copy


class _View:
    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "source"), name)


class LayerSpec(_View):
    """Keep the physical layout intact while exposing its owning group's policy."""

    def __init__(self, spec, group):
        super().__init__(spec)
        from vllm.v1.core.single_type_kv_cache_manager import (
            CircularBufferManager,
            FullAttentionManager,
            MambaManager,
            SlidingWindowManager,
        )
        from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

        manager = group.manager_cls
        params = group.manager_config.params
        self.prefix_cacheable = group.prefix_cacheable
        self.prefix_replay_tokens = group.prefix_replay_tokens
        self.is_full_attention = (
            issubclass(manager, FullAttentionManager) and group.enable_kv_transfer
        )
        self.is_circular = issubclass(manager, CircularBufferManager)
        self.is_mamba_align = (
            isinstance(spec, MambaSpec)
            and issubclass(manager, MambaManager)
            and params.enable_prefix_caching
        )
        self.sliding_window = None
        self.is_window_mla = False
        self.rebuilt_by_replay = False
        if issubclass(manager, SlidingWindowManager):
            self.sliding_window = params.sliding_window
            self.rebuilt_by_replay = params.rebuilt_by_replay
            self.is_window_mla = isinstance(spec, MLAAttentionSpec) or type(
                spec
            ).__name__ in {"AscendSlidingWindowMLASpec", "SlidingWindowMLASpec"}


class GroupSpec(_View):
    """Equivalent of a legacy uniform spec, retaining every layer's geometry."""

    def __init__(self, group):
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
        )

        super().__init__(group)
        # PP projection retains the global policy even on workers with no layers.
        self.is_mamba_align = (
            issubclass(group.manager_cls, MambaManager)
            and group.manager_config.params.enable_prefix_caching
        )
        self.is_full_attention = (
            issubclass(group.manager_cls, FullAttentionManager)
            and group.enable_kv_transfer
        )
        self.kv_cache_specs = {
            name: LayerSpec(spec, group) for name, spec in group.kv_cache_specs.items()
        }


class _Group(_View):
    def __init__(self, group):
        super().__init__(group)
        self.kv_cache_spec = GroupSpec(group)


def connector_cache_config(config):
    """Preserve group indices and the engine's original config and tensors."""
    if config is None:
        return None
    groups = config.kv_cache_groups
    if all(hasattr(group, "kv_cache_spec") for group in groups):
        return config
    result = copy(config)
    result.kv_cache_groups = [
        group if hasattr(group, "kv_cache_spec") else _Group(group) for group in groups
    ]
    return result
