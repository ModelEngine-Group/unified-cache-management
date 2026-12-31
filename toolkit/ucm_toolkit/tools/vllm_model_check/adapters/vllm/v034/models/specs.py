# SPDX-License-Identifier: MIT
"""Collect native KV specifications and model-specific partition geometry."""

from __future__ import annotations

from dataclasses import replace


def native_kv_head_partitions(vllm_config, model, specs) -> dict[str, int]:
    """Read GQA partition counts from the cache layer's owning QKV module."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
    )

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
    for layer_name, spec in specs.items():
        if not spec.prefix_cacheable:
            continue
        if not isinstance(spec, AttentionSpec) or isinstance(
            spec, (MLAAttentionSpec, SlidingWindowMLASpec)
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
            if spec.num_kv_heads <= 1:
                raise ValueError(
                    f"Cannot resolve native GQA partition for {layer_name}"
                )
            partitions[layer_name] = tp_size
        if partitions[layer_name] <= 0 or tp_size % partitions[layer_name]:
            raise ValueError(f"Invalid native GQA partition for {layer_name}")
    return partitions


def collect_specs(vllm_config, model, connector_version):
    from vllm.v1.worker.gpu import model_runner

    specs = model_runner.get_kv_cache_spec(vllm_config)
    speculator = getattr(model, "_ucm_test_speculator", None)
    draft_layer_names = frozenset()
    if speculator is not None:
        draft_layer_names = frozenset(speculator.draft_attn_layer_names)
        if (
            vllm_config.parallel_config.decode_context_parallel_size > 1
            and speculator.dcp_size == 1
        ):
            for name in draft_layer_names & specs.keys():
                specs[name] = replace(specs[name], dcp_sharded=False)
    if not specs:
        raise ValueError(f"{type(model).__name__} registered no KV cache specs")
    if any(getattr(spec, "non_causal", False) for spec in specs.values()):
        raise ValueError("Non-causal prefill disables native prefix caching")
    head_partitions = (
        native_kv_head_partitions(vllm_config, model, specs)
        if connector_version == "v1"
        else {}
    )
    return specs, head_partitions, draft_layer_names
