# SPDX-License-Identifier: MIT
"""Collect vLLM 0.35 layer configs and model-specific partition geometry."""

from __future__ import annotations

from dataclasses import replace


def _sliding_window_mla_classes(vllm_config) -> tuple[type, ...]:
    """0.35 keeps the sliding MLA spec in vllm-ascend, not in vLLM."""
    classes: list[type] = []
    try:
        from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
    except ImportError:
        pass
    else:
        classes.append(SlidingWindowMLASpec)
    if vllm_config.device_config.device_type == "npu":
        try:
            from vllm_ascend.core import kv_cache_interface as ascend_kvi
        except ImportError:
            ascend_kvi = None
        if ascend_kvi is not None:
            for name in ("SlidingWindowMLASpec", "AscendSlidingWindowMLASpec"):
                cls = getattr(ascend_kvi, name, None)
                if isinstance(cls, type):
                    classes.append(cls)
    return tuple(classes)


def _prefix_cacheable(layer_config) -> bool:
    """Whether this layer's manager takes part in prefix caching."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    manager = layer_config.manager_config
    manager_cls = manager.manager_cls
    cacheable = bool(manager_cls.prefix_cacheable(manager))
    if issubclass(manager_cls, MambaManager):
        return cacheable and bool(
            getattr(manager.params, "enable_prefix_caching", False)
        )
    return cacheable


def native_kv_head_partitions(vllm_config, model, layer_configs) -> dict[str, int]:
    """Read GQA partition counts from the cache layer's owning QKV module."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

    sliding_mla = _sliding_window_mla_classes(vllm_config)
    layers = vllm_config.compilation_config.static_forward_context
    modules = dict(model.named_modules())
    speculator = getattr(model, "_ucm_test_speculator", None)
    draft_model = getattr(speculator, "model", None)
    if draft_model is not None:
        for name, module in draft_model.named_modules():
            prefixed = f"__draft__.{name}" if name else "__draft__"
            modules[prefixed] = module
    module_names = {id(module): name for name, module in modules.items()}
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    if tp_size == 1:
        return {}
    partitions = {}
    for layer_name, layer_config in layer_configs.items():
        spec = layer_config.spec
        if not _prefix_cacheable(layer_config):
            continue
        if not isinstance(spec, AttentionSpec) or isinstance(
            spec, (MLAAttentionSpec, *sliding_mla)
        ):
            continue
        max_tp_shards = getattr(spec, "max_tp_shards", None)
        if max_tp_shards is not None:
            count = min(tp_size, max_tp_shards)
            if count <= 0 or tp_size % count:
                raise ValueError(f"Invalid native GQA partition for {layer_name}")
            partitions[layer_name] = count
            continue

        module_name = module_names.get(id(layers.get(layer_name)))
        while module_name is not None:
            owner = modules[module_name]
            projection = getattr(owner, "qkv_proj", owner)
            replicas = getattr(projection, "num_kv_head_replicas", None)
            total_heads = getattr(owner, "total_num_kv_heads", None)
            if replicas is not None:
                if replicas <= 0 or tp_size % replicas:
                    raise ValueError(
                        f"Invalid native GQA replica count for {layer_name}"
                    )
                partitions[layer_name] = tp_size // replicas
                break
            if total_heads is not None:
                partitions[layer_name] = min(tp_size, total_heads)
                break
            if module_name == "__draft__" or not module_name:
                module_name = None
            else:
                module_name = module_name.rpartition(".")[0]

        if layer_name not in partitions:
            # In ordinary GQA only the single-local-head case can have head
            # replicas. That case needs the owning projection's geometry.
            if spec.num_kv_heads <= 1:
                raise ValueError(
                    f"Cannot resolve native GQA partition for {layer_name}"
                )
            partitions[layer_name] = tp_size
        if partitions[layer_name] <= 0 or tp_size % partitions[layer_name]:
            raise ValueError(f"Invalid native GQA partition for {layer_name}")
    return partitions


def collect_layer_configs(vllm_config, model, connector_version):
    """Ask the native runner for the per-layer KV configs 0.35 hands to the core."""
    from vllm.v1.worker.gpu import model_runner

    layer_configs = model_runner.get_kv_cache_layer_configs(vllm_config)
    speculator = getattr(model, "_ucm_test_speculator", None)
    # 0.35 marks draft layers on the configs themselves, so the names the
    # oracle splits target and draft views by come from the engine.
    draft_layer_names = frozenset(
        name for name, layer_config in layer_configs.items() if layer_config.is_draft
    )
    if (
        speculator is not None
        and vllm_config.parallel_config.decode_context_parallel_size > 1
        and speculator.dcp_size == 1
    ):
        for name in draft_layer_names & layer_configs.keys():
            layer_config = layer_configs[name]
            layer_configs[name] = replace(
                layer_config, spec=replace(layer_config.spec, dcp_sharded=False)
            )
    if not layer_configs:
        raise ValueError(f"{type(model).__name__} registered no KV cache specs")
    if any(
        getattr(layer_config.spec, "non_causal", False)
        for layer_config in layer_configs.values()
    ):
        raise ValueError("Non-causal prefill disables native prefix caching")
    head_partitions = (
        native_kv_head_partitions(vllm_config, model, layer_configs)
        if connector_version == "v1"
        else {}
    )
    return layer_configs, head_partitions, draft_layer_names
