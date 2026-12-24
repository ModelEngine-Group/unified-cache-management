# SPDX-License-Identifier: MIT
"""Run the prefix roundtrip through vLLM EngineCore and its MP executor."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

DEFAULT_TOKENS = 32 * 1024 + 15
DEFAULT_BATCH_TOKENS = 8 * 1024


class _ExpectedRejectNotTriggeredError(AssertionError):
    """Raised when --expect-reject succeeded unexpectedly; never self-matched."""


def token_count(value: str) -> int:
    if value.lower().endswith("k"):
        return int(value[:-1]) * 1024
    return int(value)


def interleave_size_arg(value: str) -> int | str:
    if value.lower() == "auto":
        return "auto"
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "cp-kv-cache-interleave-size must be a positive integer or 'auto'"
        )
    return parsed


def resolve_schedule_plan(
    *,
    requested_tokens: int,
    requested_batch: int,
    hit_alignment: int,
    prefix_percent: int | None,
    max_model_len: int,
    num_hash_lookahead_tokens: int = 0,
    drop_eagle_block: bool = False,
) -> tuple[int, int, int]:
    """Resolve (effective_tokens, effective_batch, expected_hit).

    Caps the prompt to max_model_len - 16 so decode and lookahead tokens fit
    even when a model's max_position_embeddings is smaller than the default
    32K + tail workload. A null prefix_percent selects the replay boundary the
    engine itself can reuse, mirroring
    vllm.v1.kv_cache_interface.get_mamba_prefill_checkpoint_position.
    """
    max_prompt_tokens = max_model_len - 16
    if max_prompt_tokens <= hit_alignment:
        raise ValueError(
            f"max_model_len={max_model_len} is too small for "
            f"hit_alignment={hit_alignment}"
        )
    effective_tokens = min(requested_tokens, max_prompt_tokens)
    effective_batch = min(requested_batch, max_model_len)
    if prefix_percent is None:
        proof_limit = (
            effective_tokens
            if drop_eagle_block
            else effective_tokens - max(1, num_hash_lookahead_tokens)
        )
        prefix_len = max(proof_limit // hit_alignment * hit_alignment, 0)
        if drop_eagle_block:
            prefix_len = max(prefix_len - hit_alignment, 0)
    else:
        prefix_len = max(hit_alignment, effective_tokens * prefix_percent // 100)
    expected_hit = (
        min(prefix_len, effective_tokens - 1) // hit_alignment
    ) * hit_alignment
    if expected_hit <= 0:
        raise ValueError(
            f"Prompt tokens={effective_tokens} too short for "
            f"hit_alignment={hit_alignment}; increase --tokens"
        )
    return effective_tokens, effective_batch, expected_hit


def verify_prefill_steps(
    step_ends: list[int],
    *,
    total_tokens: int,
    batch_tokens: int,
    expected_hit: int,
    has_mamba_layers: bool,
    has_state_checkpoint: bool,
) -> None:
    if (
        not step_ends
        or step_ends[-1] != total_tokens
        or any(
            not 0 < end - start <= batch_tokens
            for start, end in zip([0, *step_ends], step_ends)
        )
    ):
        raise AssertionError(
            f"Cold prefill did not advance to {total_tokens} tokens in steps of "
            f"at most {batch_tokens}: {step_ends}"
        )
    if total_tokens > batch_tokens and len(step_ends) < 2:
        raise AssertionError("Expected multi-step chunked prefill")
    if has_mamba_layers and not has_state_checkpoint:
        raise AssertionError(
            f"Cold prefill missed checkpoint {expected_hit}: the engine handed off "
            f"no reusable Mamba state at the expected hit boundary (step ends: "
            f"{step_ends}). It only registers one at the prompt-tail checkpoint, "
            f"so use --prefix-at-replay-boundary or a --prefix-percent that "
            f"lands on that boundary."
        )


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--connector",
        choices=("v1", "v2"),
        default="v1",
        help="UCM connector generation to test (default: v1)",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="local model directory or its config.json",
    )
    parser.add_argument(
        "--platform",
        choices=("cuda-sim", "ascend-sim", "cuda", "ascend"),
        required=True,
    )
    parser.add_argument(
        "--kv-device",
        choices=("cpu", "npu", "cuda"),
        help="use cpu for host KV, or the platform's accelerator by default",
    )
    parser.add_argument(
        "--store",
        choices=("native", "mock"),
        help="use UcmPipelineStore by default, or mock for CPU diagnostics",
    )
    parser.add_argument(
        "--store-pipeline",
        choices=("Cache", "Cache|Posix"),
        help="native Store pipeline (defaults to Cache|Posix for PP, Cache otherwise)",
    )
    parser.add_argument(
        "--cuda-capability",
        metavar="MAJOR.MINOR",
        help="required capability of each CUDA worker, or simulated capability for diagnostics",
    )
    parser.add_argument(
        "--ascend-soc", help="installed vllm-ascend SoC family, e.g. A2"
    )
    parser.add_argument(
        "--tokens",
        type=token_count,
        default=DEFAULT_TOKENS,
        help=f"prompt length in tokens (default: {DEFAULT_TOKENS}, 32K + 15; supports K suffix)",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=token_count,
        default=DEFAULT_BATCH_TOKENS,
        help=f"scheduler token budget per step (default: {DEFAULT_BATCH_TOKENS})",
    )
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument(
        "--prefix-percent",
        type=int,
        default=75,
        metavar="1..99",
        help="shared prefix percentage for hot-load verification (default: 75)",
    )
    prefix.add_argument(
        "--prefix-at-replay-boundary",
        dest="prefix_percent",
        action="store_const",
        const=None,
        help="share the last aligned prefix before the final prompt token",
    )
    parser.add_argument("--block-size", type=int, help="native vLLM block size")
    parser.add_argument("--kv-mib", type=int, help="per-rank KV pool budget in MiB")
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--pp", type=int, default=1, help="pipeline parallel size")
    parser.add_argument(
        "--pcp", type=int, default=1, help="prefill context parallel size"
    )
    parser.add_argument(
        "--dcp", type=int, default=1, help="decode context parallel size"
    )
    parser.add_argument(
        "--cp-kv-cache-interleave-size",
        type=interleave_size_arg,
        default=None,
        help="optional vLLM cp_kv_cache_interleave_size override (positive int or 'auto')",
    )
    parser.add_argument(
        "--use-layerwise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable or disable UCM layerwise mode (default: True)",
    )
    parser.add_argument("--chunk-size", type=int, help="optional v2 UCM chunk size")
    parser.add_argument("--ucm-config", type=Path, help="optional custom UCM YAML")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization", help="model weight quantization")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--indexer-kv-dtype", default="auto")
    parser.add_argument("--use-prefill-query-quantization", action="store_true")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--mamba-ssm-cache-dtype", default="auto")
    parser.add_argument("--mamba-cache-mode", choices=("align", "all", "none"))
    parser.add_argument("--use-replayssm", action="store_true")
    parser.add_argument("--disable-hybrid-kv-cache-manager", action="store_true")
    parser.add_argument("--speculative-config", type=json.loads)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--audit-writes",
        action="store_true",
        help="run a CPU diagnostic for missing shards, conflicts and duplicate writes",
    )
    parser.add_argument(
        "--allow-duplicate-writes",
        action="store_true",
        help="allow identical duplicate cross-rank writes instead of failing audit",
    )
    parser.add_argument(
        "--partial-miss",
        choices=("pp-stage", "dcp-shard"),
        help="after a successful v1 reload, hide one committed key and check hit truncation",
    )
    parser.add_argument(
        "--dump-delay-polls",
        type=int,
        default=0,
        help="hold v1 Dump tasks for N polls and schedule a second request before draining",
    )
    parser.add_argument(
        "--load-delay-polls",
        type=int,
        default=0,
        help=(
            "hold v1 async Load tasks for N polls and run an overlapping prefill "
            "request while the hot request waits in WAITING_FOR_REMOTE_KVS"
        ),
    )
    parser.add_argument(
        "--enable-ucm-patch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "enable or disable UCM runtime monkey-patches (ENABLE_UCM_PATCH) "
            "before importing vLLM; enabled by default unless overridden by "
            "ENABLE_UCM_PATCH or this option"
        ),
    )
    parser.add_argument(
        "--verify-load-guards",
        action="store_true",
        help="verify unallocated native KV guard pages after the v1 hot load",
    )
    parser.add_argument(
        "--expect-reject",
        metavar="REGEX",
        help="expect startup/connector construction to fail with a matching error",
    )

    args = parser.parse_args(argv)
    if args.model.name == "config.json":
        args.model = args.model.parent
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local model directory with config.json")
    if args.prefix_percent is not None and not 1 <= args.prefix_percent <= 99:
        parser.error("--prefix-percent must be in [1, 99]")
    if args.partial_miss:
        if args.connector != "v1" or args.ucm_config or args.expect_reject:
            parser.error("--partial-miss requires the default v1 mock Store")
        if args.partial_miss == "pp-stage" and (args.pp < 2 or args.dcp != 1):
            parser.error("--partial-miss pp-stage requires PP > 1 and DCP = 1")
        if args.partial_miss == "dcp-shard" and (args.dcp < 2 or args.pp != 1):
            parser.error("--partial-miss dcp-shard requires DCP > 1 and PP = 1")
    if args.dump_delay_polls < 0 or args.dump_delay_polls and args.connector != "v1":
        parser.error("--dump-delay-polls requires a nonnegative v1 poll count")
    if args.load_delay_polls < 0 or args.load_delay_polls and args.connector != "v1":
        parser.error("--load-delay-polls requires a nonnegative v1 poll count")
    if args.verify_load_guards and args.connector != "v1":
        parser.error("--verify-load-guards requires v1")
    if args.kv_device == "cpu" and not args.platform.endswith("-sim"):
        args.platform += "-sim"
    if args.platform == "cuda-sim" and not args.cuda_capability:
        parser.error("cuda-sim requires --cuda-capability, e.g. 9.0")
    if args.platform == "ascend-sim" and not args.ascend_soc:
        parser.error("ascend-sim requires --ascend-soc, e.g. A2")
    if args.cuda_capability and not args.platform.startswith("cuda"):
        parser.error("--cuda-capability requires cuda or cuda-sim")
    if args.ascend_soc and not args.platform.startswith("ascend"):
        parser.error("--ascend-soc requires ascend or ascend-sim")
    device = {"ascend": "npu", "cuda": "cuda"}.get(args.platform, "cpu")
    if args.kv_device and args.kv_device != device:
        parser.error(f"--platform {args.platform} requires --kv-device {device}")
    args.kv_device = device
    mock_only = bool(
        args.partial_miss
        or args.dump_delay_polls
        or args.load_delay_polls
        or args.audit_writes
    )
    diagnostic = mock_only or args.verify_load_guards or bool(args.expect_reject)
    if args.store is None:
        # Retain existing CPU diagnostic commands. Ordinary -sim runs use
        # the native Store compiled with the simu transfer runtime.
        args.store = "mock" if device == "cpu" and diagnostic else "native"
    if args.store == "mock":
        if device != "cpu" or not diagnostic:
            parser.error("--store mock requires CPU KV and an explicit diagnostic")
        if args.store_pipeline:
            parser.error("--store-pipeline requires --store native")
    else:
        if args.connector != "v1":
            parser.error("Native Store transfers require --connector v1")
        if mock_only or args.allow_duplicate_writes:
            parser.error(
                "Fault injection and write audits require CPU KV and --store mock"
            )
        if args.store_pipeline and args.ucm_config:
            parser.error("Choose either --ucm-config or --store-pipeline")
        if not args.ucm_config:
            if args.pp > 1 and args.store_pipeline == "Cache":
                parser.error(
                    "PP requires a shared Posix backend. Use --store-pipeline 'Cache|Posix'"
                )
            args.store_pipeline = args.store_pipeline or (
                "Cache|Posix" if args.pp > 1 else "Cache"
            )
    return args


def _make_request(core, phase, prompt):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(
        request_id=f"{phase}-{uuid4().hex[:8]}",
        prompt_token_ids=list(prompt),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=core.request_block_hasher,
    )


def _observe_schedule(core, cleanup, dcp_dump_ranks):
    """Retain the independent native reference before Scheduler clears it.

    Only plain per-step values ride along in the executor's SchedulerOutput.
    The Scheduler's resolver and the connector's transfer plan stay untouched.
    """
    scheduler = core.scheduler
    build_meta = scheduler.connector.build_connector_meta

    def capture(output):
        state = output.kv_connector_block_state
        requests = []
        for req_id, count in output.num_scheduled_tokens.items():
            start = scheduler.requests[req_id].num_computed_tokens
            tables = scheduler.kv_cache_manager.get_block_ids(req_id)
            boundaries = (
                ()
                if state is None
                else tuple(state.boundary_state_offloads.get(req_id, ()))
            )
            requests.append((req_id, start, start + count, tables, boundaries))
        meta = build_meta(output)
        output.model_check_requests = requests
        if (
            dcp_dump_ranks is not None
            and meta is not None
            and any(
                req_id.startswith("cold-") for req_id in output.num_scheduled_tokens
            )
        ):
            dcp = core.vllm_config.parallel_config.decode_context_parallel_size
            for request in meta.request_meta.values():
                keys, blocks = request.dump_block_ids
                if len(keys) != dcp * len(blocks):
                    raise AssertionError("Invalid scheduler DCP dump plan geometry")
                for index, key in enumerate(keys):
                    owner = index % dcp
                    if dcp_dump_ranks.setdefault(key.hex(), owner) != owner:
                        raise AssertionError(f"DCP key {key.hex()} changed shard rank")
        return meta

    cleanup.enter_context(
        patch.object(scheduler.connector, "build_connector_meta", capture)
    )


def _step(core):
    # step_fn selects the native batch queue for PP, even with async scheduling off.
    _, executed = core.step_fn()
    core.post_step(executed)


def _run_phase(core, args, phase, prompt, expected_hit):
    import time

    if phase != "cold" and not core.reset_prefix_cache(reset_connector=False):
        raise AssertionError("Could not reset the local prefix cache")
    core.collective_rpc("begin_phase", args=(phase, expected_hit))
    request = _make_request(core, phase, prompt)
    core.add_request(request)
    ends = []
    delay = args.load_delay_polls + args.dump_delay_polls
    if delay:
        from .diagnostics.checks import check_overlap

    # A slow device step is not a stall: fail only when the request makes no
    # progress for a while, or when an explicit total budget runs out.
    stall_seconds = float(os.environ.get("UCM_MODEL_CHECK_PHASE_STALL_SECONDS", "300"))
    total_seconds = float(os.environ.get("UCM_MODEL_CHECK_PHASE_TIMEOUT", "0") or 0)
    deadline = time.monotonic() + total_seconds if total_seconds > 0 else None
    last_progress = time.monotonic()
    last_computed = -1
    steps = 0
    while True:
        _step(core)
        steps += 1
        if steps == 1 and phase == "hot" and args.load_delay_polls:
            check_overlap(core, request, prompt, load=True)
        computed = request.num_computed_tokens
        if computed and (not ends or ends[-1] != computed):
            ends.append(computed)
        if computed != last_computed:
            last_computed = computed
            last_progress = time.monotonic()
        # PP can schedule the final chunk several steps before its reply.
        if computed >= len(prompt) and not request.num_in_flight_tokens:
            break
        now = time.monotonic()
        stalled = now - last_progress > stall_seconds
        expired = deadline is not None and now > deadline
        if (
            stalled
            or expired
            or not (core.scheduler.has_requests() or core.batch_queue)
        ):
            raise AssertionError(f"{phase} stopped at {computed}/{len(prompt)} tokens")
        if steps > max(64, len(prompt) // 16 + 16) + delay:
            if args.store == "mock":
                raise AssertionError(f"{phase} exceeded the mock IO step budget")
            time.sleep(0.001)

    stats = request.prefill_stats
    if stats is None:
        raise AssertionError(f"Missing prefill stats for {phase}")
    external = stats.num_external_cached_tokens
    local = stats.num_local_cached_tokens
    expected = expected_hit if phase == "hot" else 0
    if local != 0 or external != expected:
        raise AssertionError(
            f"{phase} hit mismatch: local={local}, external={external}, expected={expected}"
        )
    if phase == "cold" and args.dump_delay_polls:
        check_overlap(core, request, prompt, load=False)
    else:
        core.abort_requests([request.request_id])

    # Drain finished ids, async Store completions and already dispatched batches.
    drain_deadline = time.monotonic() + stall_seconds
    while core.scheduler.has_requests() or core.batch_queue:
        if time.monotonic() > drain_deadline:
            raise AssertionError(f"{phase} did not drain")
        _step(core)
    results = core.collective_rpc("phase_result")
    print(f"{phase}: steps={steps}, local={local}, external={external}", flush=True)
    return ends, results


def _scheduler_drops_eagle_checkpoint(scheduler) -> bool:
    """Whether the engine registers Mamba checkpoints one block earlier."""
    coordinator = getattr(
        getattr(scheduler, "kv_cache_manager", None), "coordinator", None
    )
    managers = getattr(coordinator, "single_type_managers", ()) or ()
    if any(
        bool(getattr(manager, "drop_eagle_checkpoint_block", False))
        for manager in managers
    ):
        return True
    return bool(getattr(scheduler, "use_eagle_block_drop", False))


def _roundtrip(core, args, cleanup, backing):
    from math import lcm

    engine = core.vllm_config
    scheduler = core.scheduler
    config = scheduler.kv_cache_config
    if getattr(scheduler, "need_mamba_block_aligned_split", False):
        splitter = scheduler._mamba_block_aligned_split
        print(
            f"Mamba prefill splitter: {splitter.__code__.co_filename}, "
            f"kv_role={engine.kv_transfer_config.kv_role}, "
            f"ucm_patched={getattr(splitter, '_ucm_prefill_alignment_patched', False)}",
            flush=True,
        )
    connector = scheduler.connector
    if args.connector == "v1":
        connector_block = connector.get_block_size() or scheduler.block_size
    else:
        connector_block = core.collective_rpc("connector_chunk_size")[0]
    alignment = lcm(
        scheduler.block_size,
        config.cache_hit_alignment_tokens or 1,
        int(connector_block),
    )
    tokens, batch, expected_hit = resolve_schedule_plan(
        requested_tokens=args.tokens,
        requested_batch=args.max_num_batched_tokens,
        hit_alignment=alignment,
        prefix_percent=args.prefix_percent,
        max_model_len=engine.model_config.max_model_len,
        num_hash_lookahead_tokens=engine.num_hash_lookahead_tokens,
        drop_eagle_block=bool(config.has_mamba_layers)
        and _scheduler_drops_eagle_checkpoint(scheduler),
    )
    expected_hit, _predicted_ends = _snap_expected_hit(
        scheduler,
        core,
        tokens,
        batch,
        alignment,
        expected_hit,
        engine.model_config.get_vocab_size(),
    )
    if scheduler.max_num_scheduled_tokens != batch:
        raise AssertionError(
            f"Scheduler budget {scheduler.max_num_scheduled_tokens} differs from "
            f"batch {batch} (alignment={alignment})"
        )
    world_size = engine.parallel_config.world_size

    dcp_dump_ranks = None
    if backing is not None and args.connector == "v1" and args.dcp > 1:
        from ucm.integration.vllm.ucm_connector import UCMCPConnector

        if (
            isinstance(connector.connector, UCMCPConnector)
            and connector.connector.is_mla
        ):
            dcp_dump_ranks = {}
    _observe_schedule(core, cleanup, dcp_dump_ranks)
    print(
        f"EngineCore: ranks={world_size}, groups=gloo, tokens={tokens}, batch={batch}, "
        f"expected_hit={expected_hit}, alignment={alignment}",
        flush=True,
    )
    vocab = engine.model_config.get_vocab_size()
    cold = [(index * 17 + 3) % vocab for index in range(tokens)]
    ends, results = _run_phase(core, args, "cold", cold, expected_hit)
    verify_prefill_steps(
        ends,
        total_tokens=tokens,
        batch_tokens=batch,
        expected_hit=expected_hit,
        has_mamba_layers=config.has_mamba_layers,
        has_state_checkpoint=any(item["state_checkpoint"] for item in results),
    )

    audit = None
    if backing is not None:
        from .diagnostics.checks import audit_writes

        audit = audit_writes(
            backing.audit_dir,
            allow_duplicate_writes=args.allow_duplicate_writes,
            dcp_dump_ranks=dcp_dump_ranks,
            dcp_rank_by_worker=[item["dcp_rank"] for item in results],
            pp_size=args.pp,
        )
    negative = list(cold)
    negative[0] = (negative[0] + 1) % vocab
    _run_phase(core, args, "negative", negative, expected_hit)

    # A lookahead hash also covers the draft's following tokens.
    shared = expected_hit + engine.num_hash_lookahead_tokens
    if shared >= tokens:
        raise ValueError("The shared prefix and draft lookahead leave no suffix")
    hot = cold[:shared] + [
        (index * 31 + 11) % vocab for index in range(tokens - shared)
    ]
    if args.partial_miss:
        backing.prefix_lookups = []
    hot_ends, results = _run_phase(core, args, "hot", hot, expected_hit)
    if args.partial_miss:
        if expected_hit <= alignment:
            raise ValueError("--partial-miss requires two warm chunks")
        from .diagnostics.checks import check_partial_miss

        check_partial_miss(args, backing, core, hot, alignment, connector_block)
    verified = sum(item["verified_bytes"] for item in results)
    if not verified:
        raise AssertionError("No KV bytes were verified")
    return {
        "tokens": tokens,
        "batch_tokens": batch,
        "external_hit_tokens": expected_hit,
        "hit_alignment": alignment,
        "steps_cold": len(ends),
        "steps_hot": len(hot_ends),
        "verified_bytes": verified,
        "verified_slices": sum(item["verified_slices"] for item in results),
        "guard_pages": sum(item["guard_pages"] for item in results),
        "audit": audit,
    }


def worker_options():
    """The CLI starts a fresh interpreter for each case and its MP workers."""
    return argparse.Namespace(**json.loads(os.environ["UCM_MODEL_CHECK_LAUNCH"]))


def _bootstrap(args):
    # Spawn imports the main module before unpickling VllmConfig. Platform
    # discovery and UCM import hooks must be installed before that unpickle.
    if os.environ["ENABLE_UCM_PATCH"].lower() in ("1", "true"):
        from ucm.integration.vllm.patch import boot_patch

        boot_patch.install_hook()
    if args.platform in ("cuda-sim", "ascend-sim"):
        from .host_runtime import install

        if args.platform == "ascend-sim":
            install("npu", args.ascend_soc.upper())
        else:
            install("cuda", args.cuda_capability)
    else:
        if args.platform == "ascend":
            import torch_npu  # noqa: F401
        from vllm.platforms import current_platform

        if current_platform.device_type != args.kv_device:
            raise RuntimeError(
                f"Expected {args.kv_device}, got {current_platform.device_type}"
            )
    if args.platform.startswith("ascend"):
        from vllm_ascend.utils import adapt_patch

        adapt_patch(is_global_patch=True)


def _check_store_runtime(kv_device):
    """Check the installed UCM build before handing any pointers to Cache."""
    from ucm.store.pipeline.connector import ucmpipelinestore

    expected = {"cpu": "simu", "npu": "ascend", "cuda": "cuda"}[kv_device]
    runtime = getattr(ucmpipelinestore, "runtime_environment", None)
    if runtime is None:
        # Wheels built before this metadata was added cannot report the backend.
        import warnings

        warnings.warn(
            f"Installed UCM does not report its runtime. Check that it was built "
            f"for {expected} before using {kv_device} KV buffers.",
            RuntimeWarning,
        )
        return
    if runtime.split("-", 1)[0] != expected:
        raise RuntimeError(
            f"UCM runtime {runtime!r} cannot use {kv_device} KV buffers. "
            f"Use a UCM build for {expected}."
        )
    print(f"UCM native Store runtime={runtime}, KV device={kv_device}", flush=True)


def run(args, cleanup):
    from .native_cache import make_engine

    scratch = Path(args.scratch)
    root = scratch / "shared_store"
    root.mkdir()
    config = make_engine(args, root)
    if args.platform.startswith("ascend"):
        from vllm_ascend.ascend_config import init_ascend_config

        init_ascend_config(config)
    if args.kv_device != "cpu":
        import torch

        workers = config.parallel_config.world_size
        count = torch.get_device_module(args.kv_device).device_count()
        if count < workers:
            raise ValueError(
                f"Need {workers} visible {args.kv_device} devices, got {count}"
            )
        if args.ascend_soc:
            from vllm_ascend.device.device_config import get_ascend_device_type

            soc = get_ascend_device_type().name
            if args.ascend_soc.upper() != soc:
                raise ValueError(
                    f"Requested {args.ascend_soc}, installed Ascend build is {soc}"
                )
        if args.cuda_capability:
            for rank in range(workers):
                major, minor = torch.cuda.get_device_capability(rank)
                actual = f"{major}.{minor}"
                if actual != args.cuda_capability:
                    raise ValueError(
                        f"CUDA device {rank} has capability {actual}, expected {args.cuda_capability}"
                    )

    from vllm.v1.engine.core import EngineCore

    from .executor import ModelCheckExecutor

    backing = None
    if args.store == "mock":
        from .diagnostics.mock_store import BufferRegistry, open_mock_store

        backing = open_mock_store(args, cleanup, -1, BufferRegistry())
    else:
        # Collect EngineCore cycles after shutdown, before removing the Store's
        # temporary directory. Posix keeps its GC heartbeat alive until destruction.
        cleanup.callback(gc.collect)
    core = EngineCore(config, executor_class=ModelCheckExecutor, log_stats=False)
    cleanup.callback(core.shutdown)
    if args.expect_reject:
        raise _ExpectedRejectNotTriggeredError(
            f"Expected startup rejection matching {args.expect_reject!r}"
        )
    return _roundtrip(core, args, cleanup, backing)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.enable_ucm_patch is not None:
        os.environ["ENABLE_UCM_PATCH"] = "1" if args.enable_ucm_patch else "0"
    os.environ.setdefault("ENABLE_UCM_PATCH", "1")
    if args.store == "native" and args.kv_device == "cpu":
        # Releasing a large CPU Cache can exceed vLLM's five-second grace period.
        os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_DISTRIBUTED_USE_SPLIT_GROUP"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["LOCAL_WORLD_SIZE"] = str(args.tp * args.pp * args.pcp)
    print(f"Model-check arguments: {vars(args)}", flush=True)
    with (
        TemporaryDirectory(prefix="ucm-model-check-") as scratch,
        ExitStack() as cleanup,
    ):
        args.scratch = scratch
        os.environ["UCM_MODEL_CHECK_LAUNCH"] = json.dumps(vars(args), default=str)
        _bootstrap(args)
        if args.store == "native":
            _check_store_runtime(args.kv_device)
        try:
            summary = run(args, cleanup)
        except _ExpectedRejectNotTriggeredError:
            raise
        except Exception as exc:
            if args.expect_reject and re.search(args.expect_reject, str(exc)):
                print(f"PASS (expected reject): {exc}", flush=True)
                return
            raise
    store = "mock" if args.store == "mock" else args.store_pipeline or args.ucm_config
    print(
        f"PASS: connector={args.connector}, TP={args.tp} PP={args.pp} "
        f"PCP={args.pcp} DCP={args.dcp}, kv={args.kv_device}, store={store}, "
        f"hit={summary['external_hit_tokens']}/{summary['tokens']}, {summary}",
        flush=True,
    )


if __name__ == "__mp_main__" and "UCM_MODEL_CHECK_LAUNCH" in os.environ:
    _bootstrap(worker_options())
elif __name__ == "__main__":
    main()


def _snap_expected_hit(scheduler, core, tokens, batch, alignment, expected_hit, vocab):
    """Lower the expected hit to a boundary the scheduler will actually reach."""
    prompt = [(index * 17 + 3) % vocab for index in range(tokens)]
    ends = []
    try:
        request = _make_request(core, "cold", prompt)
        computed = 0
        request.num_computed_tokens = 0
        while computed < tokens:
            num_new = min(tokens - computed, batch)
            if getattr(scheduler, "need_mamba_block_aligned_split", False):
                num_new = scheduler._mamba_block_aligned_split(request, num_new)
            reserve = getattr(scheduler, "_reserve_prefill_lookahead", None)
            if reserve is not None:
                num_new = reserve(request, computed, num_new)
            if num_new <= 0:
                return expected_hit, ends
            computed += num_new
            request.num_computed_tokens = computed
            ends.append(computed)
    except Exception as exc:
        print("EngineCore: step prediction failed: " + str(exc), flush=True)
        return expected_hit, ends
    if expected_hit in ends:
        return expected_hit, ends
    reachable = [end for end in ends if end <= expected_hit and end % alignment == 0]
    if not reachable:
        return expected_hit, ends
    snapped = max(reachable)
    print(
        "EngineCore: expected_hit "
        + str(expected_hit)
        + " is not a step end "
        + str(ends)
        + "; using "
        + str(snapped),
        flush=True,
    )
    return snapped, ends
