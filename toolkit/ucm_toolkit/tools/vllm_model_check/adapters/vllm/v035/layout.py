# SPDX-License-Identifier: MIT
"""Map vLLM 0.35 KV cache groups onto the layout surface core.oracle reads.

0.35 replaced KVCacheGroup.kv_cache_spec with a per-layer kv_cache_specs map
and moved the allocation policy into manager_config. core.oracle and
core.kv_family still ask the 0.34 questions, so this module answers them from
the 0.35 objects instead of teaching the core about 0.35.
"""

from __future__ import annotations

from typing import Any

_STATE: dict[str, Any] = {}


class GroupSpecView:
    """One 0.35 group as the group spec the oracle unwraps per layer."""

    __slots__ = ("_group", "kv_cache_specs", "block_size", "dcp_sharded")

    def __init__(self, group):
        self._group = group
        self.kv_cache_specs = dict(group.kv_cache_specs)
        self.block_size = group.block_size
        self.dcp_sharded = group.dcp_sharded

    def __getattr__(self, name):
        return getattr(self._group, name)

    @property
    def prefix_cacheable(self) -> bool:
        return group_prefix_cacheable(self._group)

    @property
    def has_layer_views(self) -> bool:
        """Whether every layer of this group publishes its own cache view."""
        return all(
            getattr(spec, "has_layer_views", False)
            for spec in self.kv_cache_specs.values()
        )


class GroupView:
    """One 0.35 KVCacheGroup under the attribute names the oracle reads."""

    __slots__ = ("_group", "layer_names", "kv_cache_spec")

    def __init__(self, group):
        self._group = group
        self.layer_names = list(group.layer_names)
        self.kv_cache_spec = GroupSpecView(group)

    def __getattr__(self, name):
        return getattr(self._group, name)


class WorkerConfigView:
    """The per-rank KVCacheConfig with 0.34-shaped groups."""

    __slots__ = ("_config", "kv_cache_groups")

    def __init__(self, config):
        self._config = config
        self.kv_cache_groups = [GroupView(group) for group in config.kv_cache_groups]

    def __getattr__(self, name):
        return getattr(self._config, name)


def worker_config_view(config) -> WorkerConfigView:
    """Wrap one worker's KVCacheConfig for the oracle."""
    return WorkerConfigView(config)


def _is_mamba_manager(manager_cls) -> bool:
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    return issubclass(manager_cls, MambaManager)


def group_prefix_cacheable(group) -> bool:
    """Whether a 0.35 group takes part in prefix caching.

    0.35 keeps the answer in the group's manager policy. A Mamba group only
    participates when its manager enables prefix caching, which is the 0.35
    form of the retired align mode.
    """
    manager = getattr(group, "manager_config", None)
    manager_cls = getattr(manager, "manager_cls", None)
    cacheable = bool(getattr(group, "prefix_cacheable", True))
    if manager_cls is None or not _is_mamba_manager(manager_cls):
        return cacheable
    params = getattr(manager, "params", None)
    return cacheable and bool(getattr(params, "enable_prefix_caching", False))


def resolve_mamba_cache_mode(cache_config) -> str:
    """The 0.35 value of the retired MambaSpec.mamba_cache_mode."""
    if cache_config is None:
        return "none"
    try:
        from vllm_ascend.utils import get_mamba_cache_mode

        return get_mamba_cache_mode(cache_config)
    except Exception:
        return (
            "align" if getattr(cache_config, "enable_prefix_caching", False) else "none"
        )


def install_mamba_cache_mode(cache_config) -> None:
    """Restore MambaSpec.mamba_cache_mode for this run.

    core.kv_family.align_precopy_needed and core.oracle._state_pairs read the
    attribute, and the per-layer specs the oracle receives must stay the real
    vLLM objects so kv_family.classify sees their classes. 0.35 keeps the same
    notion in the run's cache config, exposed by vllm-ascend's own resolver.
    """
    from vllm.v1.kv_cache_interface import MambaSpec

    _STATE["cache_config"] = cache_config
    if hasattr(MambaSpec, "mamba_cache_mode"):
        return

    def mamba_cache_mode(self):
        return resolve_mamba_cache_mode(_STATE.get("cache_config"))

    MambaSpec.mamba_cache_mode = property(mamba_cache_mode)
