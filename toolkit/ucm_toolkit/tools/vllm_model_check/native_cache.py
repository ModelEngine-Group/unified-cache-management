# SPDX-License-Identifier: MIT
"""Construct MRV2 models on meta and allocate real KV views across TP x PCP x PP."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from inspect import signature
from pathlib import Path
from unittest.mock import patch


def _storage_root(args, config: dict, store_root: Path) -> Path:
    """Resolve the storage root of one run.

    A storage_backends set in the spec names a directory that every run on
    the host shares, so each run gets its own subdirectory under it: a reused
    path would serve one run's blocks to the next and break the cold-start
    expectation. Without a configured path the run keeps its own temporary
    directory.
    """
    configured = config.get("storage_backends")
    if not configured:
        return store_root.resolve()
    scratch = getattr(args, "scratch", None)
    run_name = Path(str(scratch)).name if scratch else store_root.parent.name
    root = Path(str(configured)).expanduser() / run_name
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def build_kv_transfer_config(args, store_root: Path):
    from vllm.config import KVTransferConfig

    if args.connector == "v1":
        module_path = "ucm.integration.vllm.ucm_connector"
    elif args.connector == "v2":
        module_path = "ucm.integration.vllm.v2.ucm_connector"
    else:
        raise ValueError(f"Unsupported connector version: {args.connector}")

    if args.ucm_config:
        extra = {"UCM_CONFIG_FILE": str(args.ucm_config.resolve())}
    else:
        # The spec's ucm block is UCM's own kv_connector_extra_config; only the
        # pieces the run owns are filled in when the spec leaves them out.
        extra = dict(args.ucm_extra)
        if args.connector == "v1":
            connectors = extra.get("ucm_connectors")
            if not connectors:
                connectors = [
                    {
                        "ucm_connector_name": "UcmPipelineStore",
                        "ucm_connector_config": {},
                    }
                ]
                extra["ucm_connectors"] = connectors
            for entry in connectors:
                config = entry.setdefault("ucm_connector_config", {})
                config["storage_backends"] = str(
                    _storage_root(args, config, store_root)
                )
                config.setdefault(
                    "store_pipeline", "Cache|Posix" if args.pp > 1 else "Cache"
                )
            extra.setdefault("enable_event_sync", args.kv_device != "cpu")
            extra.setdefault("load_tokens_threshold", 0)

    _apply_posix_capacity(extra, store_root, getattr(args, "pp", 1))
    return KVTransferConfig(
        kv_connector="UCMConnector",
        kv_connector_module_path=module_path,
        kv_role="kv_both",
        kv_load_failure_policy="fail",
        kv_connector_extra_config=extra,
    )


def _install_metadata_only_dspark_header_fallback(stack: ExitStack) -> None:
    """Synthesize MiniMax DSpark safetensors header on metadata-only snapshots.

    vllm-ascend's MiniMax-M3.1-Flash DSpark adapter reads the JSON header of
    ``<model>/dspark/*.safetensors`` only to validate tensor shapes and check
    BF16 vs MXFP8 weights. Metadata-only snapshots omit weight shards; fall back
    to the canonical BF16 schema derived from ``dspark/config.json`` only when
    no shard files are present.
    """
    try:
        from vllm_ascend.models.minimax_m3 import minimax_m3_dspark
    except ImportError:
        return

    real_read = minimax_m3_dspark.read_draft_header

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


def make_engine(args, store_root: Path):
    from vllm.config import AttentionConfig
    from vllm.engine.arg_utils import EngineArgs

    model_config = json.loads((args.model / "config.json").read_text())
    architectures = model_config.get("architectures", ())
    needs_tokenizer = bool(model_config.get("vision_config")) or any(
        name.startswith(("DeepseekV41", "Glm5Next", "MiniMaxM3", "Qwen3_5", "Qwen4Exp"))
        for name in architectures
    )
    model_max_pos = model_config.get("max_position_embeddings") or model_config.get(
        "text_config", {}
    ).get("max_position_embeddings")
    max_model_len = args.tokens + 16
    if model_max_pos is not None:
        max_model_len = min(int(model_max_pos), max_model_len)
    max_num_batched_tokens = min(args.max_num_batched_tokens, max_model_len)
    engine_kwargs = dict(
        model=str(args.model.resolve()),
        skip_tokenizer_init=not needs_tokenizer,
        trust_remote_code=args.trust_remote_code,
        load_format="dummy",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.enable_expert_parallel,
        language_model_only=args.language_model_only,
        pipeline_parallel_size=args.pp,
        prefill_context_parallel_size=args.pcp,
        decode_context_parallel_size=args.dcp,
        distributed_executor_backend="mp",
        worker_cls=f"{__package__}.worker.ModelCheckWorker",
        enable_extensible_kv_cache=False,
        dtype=args.dtype,
        quantization=args.quantization,
        speculative_config=args.speculative_config,
        kv_cache_dtype=args.kv_cache_dtype,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
        attention_config=AttentionConfig(
            indexer_kv_dtype=args.indexer_kv_dtype,
            use_prefill_query_quantization=args.use_prefill_query_quantization,
        ),
        enforce_eager=True,
        enable_prefix_caching=True,
        async_scheduling=False,
        disable_hybrid_kv_cache_manager=getattr(
            args, "disable_hybrid_kv_cache_manager", False
        ),
        block_size=args.block_size,
        kv_transfer_config=build_kv_transfer_config(args, store_root),
    )
    if getattr(args, "mamba_cache_mode", None) is not None:
        engine_kwargs["mamba_cache_mode"] = args.mamba_cache_mode
    if getattr(args, "use_replayssm", False):
        engine_kwargs["use_replayssm"] = True
    with ExitStack() as engine_patches:
        if (
            args.platform in ("ascend-sim", "ascend")
            and args.speculative_config is not None
        ):
            _install_metadata_only_dspark_header_fallback(engine_patches)
        if args.cp_kv_cache_interleave_size == "auto":
            if args.dcp > 1:
                # Probe the platform-resolved block_size without kv_transfer_config
                # so Ascend's DCP interleave equality check sees the model's real
                # padded block_size (e.g. Mamba/KDA or DeepSeek-V4) instead of 1.
                probe_kwargs = dict(engine_kwargs, kv_transfer_config=None)
                probe_engine = EngineArgs(**probe_kwargs).create_engine_config()
                engine_kwargs["cp_kv_cache_interleave_size"] = int(
                    probe_engine.cache_config.block_size
                )
        elif args.cp_kv_cache_interleave_size is not None:
            engine_kwargs["cp_kv_cache_interleave_size"] = (
                args.cp_kv_cache_interleave_size
            )

        engine = EngineArgs(**engine_kwargs).create_engine_config()
    return engine


def install_ascend_worker(engine) -> None:
    from vllm_ascend.ascend_config import init_ascend_config

    # Register Ascend KV-cache dtypes (int8, mxfp8, native fp8) in this process.
    # The real Ascend worker imports this module; ModelCheckWorker does not.
    from vllm_ascend.core import kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.utils import (
        adapt_patch,
        register_ascend_customop,
        set_potential_max_tokens,
    )

    set_potential_max_tokens(engine)
    adapt_patch()
    from vllm_ascend import ops
    from vllm_ascend.patch.worker.patch_kda_recoverssm import patch_kda_recoverssm

    patch_kda_recoverssm(engine)
    ops.register_dummy_fusion_op()
    register_ascend_customop(engine)
    init_ascend_config(engine)


class _HostBackendStub:
    """Answers the HCCL comm-name lookup when a host group has no NPU backend."""

    def get_hccl_comm_name(self, local_rank):
        return f"ucm_model_check_host_{local_rank}"


class _HostGroupProxy:
    """Process-group view that answers _get_backend() for a missing NPU backend.

    torch.distributed.get_rank() only accepts registered process groups, so
    callers unwrap the proxy through host_get_rank() while it is installed.
    """

    def __init__(self, group):
        self._group = group

    def _get_backend(self, device):
        try:
            return self._group._get_backend(device)
        except (RuntimeError, AttributeError):
            return _HostBackendStub()

    def __getattr__(self, name):
        return getattr(self._group, name)


def _unwrap_host_group(group):
    return group._group if isinstance(group, _HostGroupProxy) else group


class _HostCoordinatorProxy:
    """Group-coordinator view whose device group tolerates a missing NPU backend."""

    def __init__(self, coordinator):
        self._coordinator = coordinator

    @property
    def device_group(self):
        return _HostGroupProxy(self._coordinator.device_group)

    def __getattr__(self, name):
        return getattr(self._coordinator, name)


def make_model(engine, *, allow_kpool_host_stub: bool = False):
    import torch
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    class MetaPlacement(torch.overrides.TorchFunctionMode):
        """Keep weights and scales on meta even when constructors force a device."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            device = kwargs.get("device")
            if "device" in kwargs and (
                isinstance(device, int) or (func is torch.empty and device is None)
            ):
                kwargs["device"] = torch.device("meta")
            if isinstance(device, (str, torch.device)) and torch.device(
                device
            ).type in ("cuda", "npu"):
                kwargs["device"] = torch.device("meta")
            if (
                func is torch.Tensor.to
                and len(args) > 1
                and isinstance(args[1], (str, torch.device))
                and torch.device(args[1]).type in ("cuda", "npu")
            ):
                args = (args[0], torch.device("meta"), *args[2:])
            return func(*args, **kwargs)

    with (
        set_default_torch_dtype(engine.model_config.dtype),
        torch.device("meta"),
        MetaPlacement(),
        ExitStack() as model_patches,
    ):
        architectures = engine.model_config.architectures or ()
        if any(name.startswith("DeepseekV41") for name in architectures):
            if engine.device_config.device_type == "npu":
                if (
                    importlib.util.find_spec(
                        "vllm_ascend.models.deepseek_v41.engram.embedding"
                    )
                    is not None
                ):
                    from vllm_ascend.models.deepseek_v41.engram.embedding import (
                        AscendParallelEngramEmbedding as EngramEmbedding,
                    )
                else:
                    from vllm_ascend.models.deepseek_v41 import (
                        ParallelEngramEmbedding as EngramEmbedding,
                    )
            else:
                from vllm.models.deepseek_v41.common import engram

                EngramEmbedding = engram.ParallelEngramEmbedding
                model_patches.enter_context(
                    patch.object(engram, "is_uva_available", lambda: True)
                )

            def meta_engram_weights(embedding):
                dtype = getattr(embedding, "storage_dtype", torch.float8_e4m3fn)
                codes = torch.empty(
                    (embedding.part_num_embeddings, embedding.dim),
                    dtype=dtype,
                    device="meta",
                )
                scales = None
                if dtype != torch.bfloat16:
                    scales = torch.empty(
                        (
                            embedding.part_num_embeddings,
                            embedding.dim // embedding.block_size,
                        ),
                        dtype=getattr(embedding, "scale_dtype", torch.uint8),
                        device="meta",
                    )
                return codes, scales

            model_patches.enter_context(
                patch.object(EngramEmbedding, "_allocate_weights", meta_engram_weights)
            )

        if engine.device_config.device_type == "cuda" and any(
            name.startswith("Qwen4Exp") for name in architectures
        ):
            from vllm.models.qwen4_exp.nvidia import ngram_embedding

            model_patches.enter_context(
                patch.object(
                    ngram_embedding,
                    "Qwen4ExpPLEPinnedHostEmbedding",
                    ngram_embedding.Qwen4ExpPLEDeviceEmbedding,
                )
            )

        if engine.device_config.device_type == "npu":
            from vllm_ascend.distributed import parallel_state as ascend_ps

            if any(name.startswith("Qwen4Exp") for name in architectures):
                from vllm_ascend.models.qwen4_exp.ple_embedding import (
                    AscendPLEHostEmbedding,
                )

                # CANN host allocations bypass the torch meta placement mode.
                def meta_ple_weight(self, num_embeddings, embedding_dim, dtype):
                    return torch.empty(
                        (num_embeddings, embedding_dim), dtype=dtype, device="meta"
                    )

                model_patches.enter_context(
                    patch.object(
                        AscendPLEHostEmbedding,
                        "allocate_embedding_weight",
                        meta_ple_weight,
                    )
                )

            if ascend_ps._MC2 is not None:
                # ModelSlim W8A8/W4A8 MoE reads get_mc2_group().device_group to
                # query HCCL comm names and falls back on AttributeError. Host
                # Gloo groups have no NPU backend, so expose None during meta
                # model construction only and restore immediately afterward.
                model_patches.enter_context(
                    patch.object(ascend_ps._MC2, "device_group", None)
                )

            # MoE token dispatchers ask their process group for an NPU backend
            # and an HCCL comm name while the model is built. Host Gloo groups
            # have neither, so answer with a placeholder: the model lives on
            # meta and no MoE forward ever runs. Every hook is feature-detected,
            # so a vllm-ascend layout change skips that hook and warns instead of
            # breaking every Ascend case at model build.
            try:
                from vllm_ascend.ops.fused_moe import token_dispatcher as ascend_td
            except ImportError:
                ascend_td = None

            dispatcher = getattr(ascend_td, "MoETokenDispatcher", None)
            ep_group = getattr(dispatcher, "ep_group", None)
            host_ep_group = ep_group if isinstance(ep_group, property) else None
            host_mc2_group = getattr(ascend_td, "get_mc2_group", None)
            if not callable(host_mc2_group):
                host_mc2_group = None

            if host_ep_group is not None:

                def host_ep_group_property(self):
                    return _HostGroupProxy(host_ep_group.fget(self))

                model_patches.enter_context(
                    patch.object(
                        dispatcher,
                        "ep_group",
                        property(host_ep_group_property),
                    )
                )
            if host_mc2_group is not None:

                def host_mc2_coordinator():
                    return _HostCoordinatorProxy(host_mc2_group())

                model_patches.enter_context(
                    patch.object(ascend_td, "get_mc2_group", host_mc2_coordinator)
                )
            if host_ep_group is not None or host_mc2_group is not None:
                host_get_rank = torch.distributed.get_rank
                model_patches.enter_context(
                    patch.object(
                        torch.distributed,
                        "get_rank",
                        lambda group=None: host_get_rank(_unwrap_host_group(group)),
                    )
                )
            elif int(os.environ.get("RANK", "0")) == 0:
                print(
                    "[rank 0] Note: MoE host stub skipped: token_dispatcher "
                    "exposes no ep_group property or get_mc2_group",
                    flush=True,
                )

            # The real MRV2 runner seeds the MC2 token capacity before
            # load_model; ModelCheckWorker has no runner, so the MoE dispatcher
            # would otherwise divide None by the TP size.
            try:
                from vllm_ascend.ascend_forward_context import (
                    set_mc2_tokens_capacity,
                )
            except ImportError:
                set_mc2_tokens_capacity = None
            if set_mc2_tokens_capacity is None:
                if int(os.environ.get("RANK", "0")) == 0:
                    print(
                        "[rank 0] Note: MC2 token capacity not seeded: "
                        "ascend_forward_context.set_mc2_tokens_capacity missing",
                        flush=True,
                    )
            else:
                spec_tokens = getattr(
                    getattr(engine, "speculative_config", None),
                    "num_speculative_tokens",
                    0,
                )
                set_mc2_tokens_capacity(
                    engine,
                    engine.scheduler_config.max_num_seqs,
                    1 + int(spec_tokens or 0),
                )

            if (
                allow_kpool_host_stub
                and any(name.startswith("Glm5Next") for name in architectures)
                and importlib.util.find_spec("cann_ops_transformer") is None
            ):
                from vllm_ascend.attention.indexer_kpool import (
                    Glm5NextKPoolIndexerBackend,
                )

                # Meta model construction never runs forward; skip forward-only
                # cann_ops_transformer op handle lookup when the operator wheel
                # is absent in a CPU-only ascend-sim container.
                if int(os.environ.get("RANK", "0")) == 0:
                    print(
                        "[rank 0] Note: stubbing Glm5NextKPoolIndexerBackend._init_cann_ops "
                        "for host meta build (cann_ops_transformer absent)",
                        flush=True,
                    )
                model_patches.enter_context(
                    patch.object(
                        Glm5NextKPoolIndexerBackend,
                        "_init_cann_ops",
                        lambda self: None,
                    )
                )

        model = initialize_model(engine)
        if engine.speculative_config is not None:
            from vllm.distributed import get_pp_group
            from vllm.model_executor.model_loader import (
                base_loader,
            )
            from vllm.model_executor.model_loader import utils as loader_utils

            use_pp = engine.parallel_config.pipeline_parallel_size > 1
            if getattr(engine.speculative_config, "uses_aux_hidden_states", False):
                from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
                    set_eagle3_aux_hidden_state_layers,
                )

                set_eagle3_aux_hidden_state_layers(
                    model, engine.speculative_config, use_pp
                )

            is_last_pp_rank = (not use_pp) or get_pp_group().is_last_rank
            if is_last_pp_rank:
                if engine.device_config.device_type == "npu":
                    from vllm_ascend.worker.v2.spec_decode import init_speculator
                else:
                    from vllm.v1.worker.gpu.spec_decode import init_speculator

                # Draft loaders call get_model() -> BaseModelLoader.load_model(),
                # which runs weight post-processing (e.g. torch_npu.npu_format_cast,
                # scale .item()) that crashes on meta tensors and does not affect
                # KV cache spec registration. Mirror initialize_model() by skipping
                # post-load weight transforms during meta construction.
                noop = lambda *args, **kwargs: None
                model_patches.enter_context(
                    patch.object(base_loader, "process_weights_after_loading", noop)
                )
                model_patches.enter_context(
                    patch.object(loader_utils, "process_weights_after_loading", noop)
                )
                if hasattr(base_loader, "finalize_layerwise_processing"):
                    model_patches.enter_context(
                        patch.object(base_loader, "finalize_layerwise_processing", noop)
                    )
                if engine.device_config.device_type == "npu":
                    # Ascend DSpark/DFlash2 post_process() loads optional/quarot.safetensors
                    # to rotate draft weights; metadata-only snapshots omit weight shards
                    # and QuaRot rotation does not change KV cache geometry.
                    try:
                        from vllm_ascend.models import quarot_utils
                    except ImportError:
                        quarot_utils = None
                    if quarot_utils is not None and hasattr(
                        quarot_utils, "align_draft_weights"
                    ):
                        model_patches.enter_context(
                            patch.object(quarot_utils, "align_draft_weights", noop)
                        )
                    for mod_name in (
                        "vllm_ascend.models.qwen3_dspark",
                        "vllm_ascend.models.kimi_k3.kimi_k3_dspark",
                        "vllm_ascend.models.glm5_dspark",
                        "vllm_ascend.models.qwen3_dflash2",
                    ):
                        mod = sys.modules.get(mod_name)
                        if mod is not None and hasattr(mod, "align_draft_weights"):
                            model_patches.enter_context(
                                patch.object(mod, "align_draft_weights", noop)
                            )

                speculator = init_speculator(engine, torch.device("cpu"), None)
                speculator.load_model(model)
                draft_layers = speculator.draft_attn_layer_names
                if not draft_layers:
                    raise ValueError("Speculative draft registered no attention layers")
                if any(not param.is_meta for param in speculator.model.parameters()):
                    raise RuntimeError("Draft model materialized weights outside meta")
                model._ucm_test_speculator = speculator

    if any(not param.is_meta for param in model.parameters()):
        raise RuntimeError("Model construction materialized weights outside meta")
    return model


def native_kv_head_partitions(engine, model, specs) -> dict[str, int]:
    """Read GQA partition counts from the cache layer's owning QKV module."""
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
    )

    layers = engine.compilation_config.static_forward_context
    modules = dict(model.named_modules())
    speculator = getattr(model, "_ucm_test_speculator", None)
    draft_model = getattr(speculator, "model", None)
    if draft_model is not None:
        for name, module in draft_model.named_modules():
            prefixed = f"__draft__.{name}" if name else "__draft__"
            modules[prefixed] = module
    module_names = {id(module): name for name, module in modules.items()}
    tp_size = engine.parallel_config.tensor_parallel_size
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


def collect_specs(engine, model, connector_version):
    from vllm.v1.worker.gpu import model_runner

    specs = model_runner.get_kv_cache_spec(engine)
    # Only the last PP stage constructs a speculator. Use its actual module
    # names, including draft layers that share the target's naming scheme.
    speculator = getattr(model, "_ucm_test_speculator", None)
    draft_layer_names = frozenset()
    if speculator is not None:
        draft_layer_names = frozenset(speculator.draft_attn_layer_names)
        # GPUModelRunner.get_kv_cache_spec applies this after the module-level
        # collector when a DCP target uses a replicated draft.
        if (
            engine.parallel_config.decode_context_parallel_size > 1
            and speculator.dcp_size == 1
        ):
            for name in draft_layer_names & specs.keys():
                specs[name] = replace(specs[name], dcp_sharded=False)
    if not specs:
        raise ValueError(f"{type(model).__name__} registered no KV cache specs")
    if any(getattr(spec, "non_causal", False) for spec in specs.values()):
        raise ValueError("Non-causal prefill disables native prefix caching")
    head_partitions = (
        native_kv_head_partitions(engine, model, specs)
        if connector_version == "v1"
        else {}
    )

    return specs, head_partitions, draft_layer_names


def allocate_views(engine, worker_config, kv_device):
    """Bind the per-rank cache plan supplied by EngineCore to native MRV2 views."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.worker.gpu import attn_utils, model_runner
    from vllm.v1.worker.utils import AttentionGroup

    is_ascend = engine.device_config.device_type == "npu"
    if is_ascend:
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

        cache_builder = get_kv_cache_config_builder(engine)
        live = (
            model_runner.get_kv_cache_spec,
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

    layers = engine.compilation_config.static_forward_context
    physical = deepcopy(worker_config)
    if is_ascend:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
            apply_layerwise_kv_cache_plan,
        )

        if "reuse_layout" in signature(apply_layerwise_kv_cache_plan).parameters:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
                plan_layerwise_cache_reuse,
            )

            reuse_layout = plan_layerwise_cache_reuse(physical, engine)
            if reuse_layout is not None:
                physical = apply_layerwise_kv_cache_plan(
                    physical, engine.kv_transfer_config, reuse_layout
                )
        else:
            apply_layerwise_kv_cache_plan(physical, engine)
    attn_utils.add_kv_sharing_layers_to_kv_cache_groups(
        attn_utils.get_shared_kv_cache_layers(engine), physical.kv_cache_groups
    )
    attn_groups = []
    for group_id, group in enumerate(physical.kv_cache_groups):
        spec = group.kv_cache_spec
        attn_groups.append(
            [
                AttentionGroup(
                    backend=layers[name].get_attn_backend(),
                    layer_names=[name],
                    kv_cache_spec=(
                        spec.kv_cache_specs[name]
                        if isinstance(spec, UniformTypeKVCacheSpecs)
                        else spec
                    ),
                    kv_cache_group_id=group_id,
                )
                for name in group.layer_names
                if spec.has_layer_views
            ]
        )
    kernel_sizes = attn_utils.prepare_kernel_block_sizes(physical, attn_groups)
    views = model_runner.init_kv_cache(
        layers, physical, kv_device, kernel_sizes, engine
    )
    for name, view in views.items():
        tensors = view if isinstance(view, (tuple, list)) else (view,)
        if any(tensor.device != kv_device for tensor in tensors):
            raise RuntimeError(f"Native allocator placed {name} outside {kv_device}")
    return views


_CACHE_FLOOR_GIB_PER_RANK = 16
_POSIX_FLOOR_CAPACITY_GB = 10240


def raise_cache_capacity_to_store_minimum(vllm_config, kv_cache_config, label=""):
    """Give the generated Cache budget a generous per-rank floor.

    Cache2 rejects a store whose domain buffer cannot hold 2048 blocks of its
    largest shard, and its shard accounting does not match vLLM's KV cache
    groups, so predicting that minimum from the model is unreliable. The
    model-check runs on a dedicated host with plenty of memory, so budget
    generously instead: at least
    16 GiB per rank, which also leaves room for the FA/WA split of
    DeepSeek-style layouts. A value set in the spec or through ucm_config is
    never lowered.
    """
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    connectors = extra.get("ucm_connectors") if isinstance(extra, dict) else None
    if not connectors:
        return
    for entry in connectors:
        store_config = (
            entry.get("ucm_connector_config") if isinstance(entry, dict) else None
        )
        if not isinstance(store_config, dict):
            continue
        pipeline = str(store_config.get("store_pipeline", "Cache")).split("|")
        if "Cache" not in pipeline:
            continue
        if isinstance(store_config.get("cache_rank_capacity_gb"), int):
            continue
        store_config["cache_rank_capacity_gb"] = _CACHE_FLOOR_GIB_PER_RANK
        print(
            f"[{label}] Cache capacity set to {_CACHE_FLOOR_GIB_PER_RANK} GiB "
            "per rank (floor)",
            flush=True,
        )


def _apply_posix_capacity(extra, store_root, pp_size):
    """Size the Posix stage so UCM can run its garbage collection.

    Cache2 refuses a Posix stage that cannot recycle anything, and its minimum
    grows with the Cache budget, so the free space alone is usually below what
    the generous Cache floor needs. A model-check run dumps a few GiB at most,
    so configure at least 10240 GiB and never go below the free space. A
    posix_capacity_gb set in the spec is left alone.
    """
    connectors = extra.get("ucm_connectors") if isinstance(extra, dict) else None
    if not connectors:
        return
    connector = connectors[0]
    if connector.get("ucm_connector_name") != "UcmPipelineStore":
        return
    config = connector.setdefault("ucm_connector_config", {})
    if "Posix" not in str(config.get("store_pipeline", "")):
        return
    import shutil

    if "posix_capacity_gb" in config:
        return
    root = Path(str(config.get("storage_backends") or store_root))
    root.mkdir(parents=True, exist_ok=True)
    free_gib = int(shutil.disk_usage(root).free // (1 << 30))
    floor_gib = _POSIX_FLOOR_CAPACITY_GB
    config["posix_capacity_gb"] = max(free_gib, floor_gib, max(int(pp_size), 1))
