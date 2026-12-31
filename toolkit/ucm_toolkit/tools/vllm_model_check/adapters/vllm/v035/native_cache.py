# SPDX-License-Identifier: MIT
"""Build engine configuration and native KV views for vLLM 0.35."""

from __future__ import annotations

import json
from contextlib import ExitStack
from copy import deepcopy
from inspect import signature
from pathlib import Path
from unittest.mock import patch

from ....spec import ModelCheckConfig
from ..common.kv_transfer import build_kv_transfer_config
from .models import collect_layer_configs, make_model


def _dspark_draft_roots(args: ModelCheckConfig) -> tuple[Path, ...]:
    roots = [Path(args.model_path)]
    draft = (args.vllm.speculative_config or {}).get("model")
    if draft:
        roots.append(Path(str(draft)))
    return tuple(roots)


def _install_metadata_only_dspark_header_fallback(stack: ExitStack, args) -> None:
    """Synthesize MiniMax DSpark safetensors header on metadata-only snapshots.

    vllm-ascend's MiniMax-M3.1-Flash DSpark adapter reads the JSON header of
    <model>/dspark/*.safetensors only to validate tensor shapes and check BF16
    vs MXFP8 weights. Metadata-only snapshots omit weight shards; fall back to
    the canonical BF16 schema derived from dspark/config.json only when no
    shard files are present. 0.35 dropped the read_draft_header symbol this
    wraps, so report that instead of failing later inside the adapter.
    """
    try:
        from vllm_ascend.models.minimax_m3 import minimax_m3_dspark
    except ImportError:
        return

    real_read = getattr(minimax_m3_dspark, "read_draft_header", None)
    if real_read is None:
        if not any(
            (root / "dspark").glob("*.safetensors")
            for root in _dspark_draft_roots(args)
        ):
            raise RuntimeError(
                "vllm-ascend 0.35 no longer exposes "
                "minimax_m3_dspark.read_draft_header, so the metadata-only "
                "DSpark header fallback cannot be installed. Provision the "
                "dspark weight shards or run this case on the vLLM 0.34 adapter."
            )
        return

    def read_or_synthesize_header(model_root):
        draft_dir = Path(model_root) / "dspark"
        if any(draft_dir.glob("*.safetensors")):
            return real_read(model_root)
        config_path = draft_dir / "config.json"
        if not config_path.is_file():
            return real_read(model_root)
        source = json.loads(config_path.read_text(encoding="utf-8"))
        draft = source.get("text_config", source)
        return {
            f"{minimax_m3_dspark.PREFIX}{name}": {"shape": shape, "dtype": "BF16"}
            for name, shape in minimax_m3_dspark.expected_shapes(draft).items()
        }

    stack.enter_context(
        patch.object(minimax_m3_dspark, "read_draft_header", read_or_synthesize_header)
    )


def make_vllm_config(args: ModelCheckConfig, store_root: Path):
    """Build the VllmConfig of one case; the adapter starts the EngineCore."""
    from vllm.config import AttentionConfig
    from vllm.engine.arg_utils import EngineArgs

    # 0.35 has no mamba_cache_mode field: vllm-ascend derives align from
    # the prefix-caching setting, which this tool always enables, so an
    # explicit align request is already satisfied. The other modes have no
    # 0.35 equivalent.
    mamba_cache_mode = args.vllm.mamba_cache_mode
    if mamba_cache_mode is not None and mamba_cache_mode != "align":
        raise RuntimeError(
            f"vllm.mamba_cache_mode={mamba_cache_mode!r} has no vLLM 0.35 "
            "equivalent; 0.35 derives align from prefix caching and cannot "
            "express this mode. Remove it from the case or run it on the vLLM "
            "0.34 adapter."
        )
    model_config = json.loads((args.model_path / "config.json").read_text())
    architectures = model_config.get("architectures", ())
    needs_tokenizer = bool(model_config.get("vision_config")) or any(
        name.startswith(("DeepseekV41", "Glm5Next", "MiniMaxM3", "Qwen3_5", "Qwen4Exp"))
        for name in architectures
    )
    model_max_pos = model_config.get("max_position_embeddings") or model_config.get(
        "text_config", {}
    ).get("max_position_embeddings")
    max_model_len = args.model_check.tokens + 16
    if model_max_pos is not None:
        max_model_len = min(int(model_max_pos), max_model_len)
    max_num_batched_tokens = min(args.vllm.max_num_batched_tokens, max_model_len)
    engine_kwargs = dict(
        model=str(args.model_path.resolve()),
        skip_tokenizer_init=not needs_tokenizer,
        trust_remote_code=args.vllm.trust_remote_code,
        load_format="dummy",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        tensor_parallel_size=args.vllm.tp,
        enable_expert_parallel=args.vllm.enable_expert_parallel,
        language_model_only=args.vllm.language_model_only,
        pipeline_parallel_size=args.vllm.pp,
        prefill_context_parallel_size=args.vllm.pcp,
        decode_context_parallel_size=args.vllm.dcp,
        distributed_executor_backend="mp",
        worker_cls=f"{__package__}.worker.ModelCheckWorker",
        enable_extensible_kv_cache=False,
        dtype=args.vllm.dtype,
        quantization=args.vllm.quantization,
        speculative_config=args.vllm.speculative_config,
        kv_cache_dtype=args.vllm.kv_cache_dtype,
        mamba_ssm_cache_dtype=args.vllm.mamba_ssm_cache_dtype,
        attention_config=AttentionConfig(
            indexer_kv_dtype=args.vllm.indexer_kv_dtype,
            use_prefill_query_quantization=args.vllm.use_prefill_query_quantization,
        ),
        enforce_eager=True,
        enable_prefix_caching=True,
        async_scheduling=False,
        disable_hybrid_kv_cache_manager=args.vllm.disable_hybrid_kv_cache_manager,
        block_size=args.vllm.block_size,
        kv_transfer_config=build_kv_transfer_config(args, store_root),
    )
    if args.vllm.use_replayssm:
        engine_kwargs["use_replayssm"] = True
    with ExitStack() as engine_patches:
        if (
            args.platform in ("ascend-sim", "ascend")
            and args.vllm.speculative_config is not None
        ):
            _install_metadata_only_dspark_header_fallback(engine_patches, args)
        if args.vllm.cp_kv_cache_interleave_size == "auto":
            if args.vllm.dcp > 1:
                # Probe the platform-resolved block_size without kv_transfer_config
                # so Ascend's DCP interleave equality check sees the model's real
                # padded block_size (e.g. Mamba/KDA or DeepSeek-V4) instead of 1.
                probe_kwargs = dict(engine_kwargs, kv_transfer_config=None)
                probe_vllm_config = EngineArgs(**probe_kwargs).create_engine_config()
                engine_kwargs["cp_kv_cache_interleave_size"] = int(
                    probe_vllm_config.cache_config.block_size
                )
        elif args.vllm.cp_kv_cache_interleave_size is not None:
            engine_kwargs["cp_kv_cache_interleave_size"] = (
                args.vllm.cp_kv_cache_interleave_size
            )

        vllm_config = EngineArgs(**engine_kwargs).create_engine_config()
    return vllm_config


def install_ascend_worker(vllm_config) -> None:
    from vllm_ascend.ascend_config import init_ascend_config

    # Register Ascend KV-cache dtypes (int8, mxfp8, native fp8) in this process.
    # The real Ascend worker imports this module; ModelCheckWorker does not.
    from vllm_ascend.core import kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.utils import (
        adapt_patch,
        register_ascend_customop,
        set_potential_max_tokens,
    )

    set_potential_max_tokens(vllm_config)
    adapt_patch()
    from vllm_ascend import ops
    from vllm_ascend.patch.worker.patch_kda_recoverssm import patch_kda_recoverssm

    patch_kda_recoverssm(vllm_config)
    ops.register_dummy_fusion_op()
    register_ascend_customop(vllm_config)
    init_ascend_config(vllm_config)


def allocate_views(vllm_config, worker_config, kv_device):
    """Bind the per-rank cache plan supplied by EngineCore to native MRV2 views."""
    from vllm.v1.worker.gpu import attn_utils, model_runner
    from vllm.v1.worker.utils import AttentionGroup

    is_ascend = vllm_config.device_config.device_type == "npu"
    if is_ascend:
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

        cache_builder = get_kv_cache_config_builder(vllm_config)
        # 0.35 collects the specs through get_kv_cache_layer_configs; the rest
        # of the Ascend MRV2 hooks keep their 0.34 names.
        live = (
            model_runner.get_kv_cache_layer_configs,
            model_runner.init_kv_cache.__globals__["allocate_kv_cache"],
            model_runner.init_kv_cache.__globals__["bind_kv_cache_to_layers"],
            attn_utils.prepare_kernel_block_sizes,
        )
        live += (cache_builder.get_kv_cache_config_from_groups,)
        for fn in live:
            if not fn.__module__.startswith("vllm_ascend."):
                raise RuntimeError(
                    f"Expected Ascend MRV2 implementation at {fn.__name__}"
                )

    layers = vllm_config.compilation_config.static_forward_context
    physical = deepcopy(worker_config)
    if is_ascend:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
            apply_layerwise_kv_cache_plan,
        )

        if "reuse_layout" in signature(apply_layerwise_kv_cache_plan).parameters:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
                plan_layerwise_cache_reuse,
            )

            reuse_layout = plan_layerwise_cache_reuse(physical, vllm_config)
            if reuse_layout is not None:
                physical = apply_layerwise_kv_cache_plan(
                    physical, vllm_config.kv_transfer_config, reuse_layout
                )
        else:
            apply_layerwise_kv_cache_plan(physical, vllm_config)
    attn_utils.add_kv_sharing_layers_to_kv_cache_groups(
        attn_utils.get_shared_kv_cache_layers(vllm_config), physical.kv_cache_groups
    )
    attn_groups = []
    for group_id, group in enumerate(physical.kv_cache_groups):
        # 0.35 groups hold one spec per layer instead of one uniform group spec.
        specs = group.kv_cache_specs
        attn_groups.append(
            [
                AttentionGroup(
                    backend=layers[name].get_attn_backend(),
                    layer_names=[name],
                    kv_cache_spec=specs[name],
                    kv_cache_group_id=group_id,
                )
                for name in group.layer_names
                if specs[name].has_layer_views
            ]
        )
    kernel_sizes = attn_utils.prepare_kernel_block_sizes(physical, attn_groups)
    views = model_runner.init_kv_cache(
        layers, physical, kv_device, kernel_sizes, vllm_config
    )
    for name, view in views.items():
        tensors = view if isinstance(view, (tuple, list)) else (view,)
        if any(tensor.device != kv_device for tensor in tensors):
            raise RuntimeError(f"Native allocator placed {name} outside {kv_device}")
    return views
