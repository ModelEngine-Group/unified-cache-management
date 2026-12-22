# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UCM-local view of vLLM 0.35 per-layer layouts and group policies."""

from copy import copy


class _View:
    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "source"), name)


class _PolicyView(_View):
    """Apply the same manager policy on every PP stage, including empty groups."""

    def __init__(self, spec, group):
        super().__init__(spec)
        from vllm.v1.core.single_type_kv_cache_manager import (
            CircularBufferManager,
            FullAttentionManager,
            MambaManager,
            SlidingWindowManager,
        )

        manager = group.manager_cls
        params = group.manager_config.params
        is_mamba = issubclass(manager, MambaManager)
        self.is_mamba_align = is_mamba and params.enable_prefix_caching
        # MambaManager inherits prefix_cacheable=True even without checkpoints.
        self.prefix_cacheable = group.prefix_cacheable and (
            not is_mamba or self.is_mamba_align
        )
        self.prefix_replay_tokens = group.prefix_replay_tokens
        self.is_full_attention = (
            issubclass(manager, FullAttentionManager) and group.enable_kv_transfer
        )
        self.is_circular = issubclass(manager, CircularBufferManager)
        self.sliding_window = None
        self.rebuilt_by_replay = False
        if issubclass(manager, SlidingWindowManager):
            self.sliding_window = params.sliding_window
            self.rebuilt_by_replay = params.rebuilt_by_replay


class LayerSpec(_PolicyView):
    def __init__(self, spec, group):
        super().__init__(spec, group)
        from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

        self.is_mamba_align &= isinstance(spec, MambaSpec)
        self.is_window_mla = self.sliding_window is not None and (
            isinstance(spec, MLAAttentionSpec)
            or type(spec).__name__
            in {"AscendSlidingWindowMLASpec", "SlidingWindowMLASpec"}
        )


class GroupSpec(_PolicyView):
    """Equivalent of a legacy uniform spec, retaining every layer's geometry."""

    def __init__(self, group):
        super().__init__(group, group)
        self.kv_cache_specs = {
            name: LayerSpec(spec, group) for name, spec in group.kv_cache_specs.items()
        }

        # Cross-stage classification must never add remote layers to local I/O.
        distinct = getattr(group, "distinct_specs", ())
        self.routing_specs = (
            tuple(LayerSpec(spec, group) for spec in distinct)
            if distinct
            else tuple(self.kv_cache_specs.values())
        )
        self.is_window_mla = any(s.is_window_mla for s in self.routing_specs)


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
