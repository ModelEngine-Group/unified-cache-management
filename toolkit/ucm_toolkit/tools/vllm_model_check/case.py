# SPDX-License-Identifier: MIT
"""Run the prefix roundtrip through vLLM EngineCore and its MP executor."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from . import protocol
from .spec import (
    ModelCaseConfig,
    ModelCheckCaseConfig,
    ModelCheckConfig,
    SkipCase,
    SpecError,
    UcmCaseConfig,
    VllmCaseConfig,
    build_args,
    load_cases_spec,
)


def resolve_schedule_plan(
    *,
    requested_tokens: int,
    requested_batch: int,
    hit_alignment: int,
    prefix_percent: int,
    max_model_len: int,
    num_hash_lookahead_tokens: int = 0,
    drop_eagle_block: bool = False,
) -> tuple[int, int, int, int]:
    """Resolve (effective_tokens, effective_batch, shared_tokens, expected_hit).

    The cold request is the shared prefix of the hot request: it stops at
    shared_tokens and the hot request appends its own suffix, so the cold
    request leaves no private tail and its reusable boundary stays inside the
    hot request's prefix. The expected hit is that boundary, mirroring
    vllm.v1.kv_cache_interface.get_mamba_prefill_checkpoint_position.

    Caps the prompt to max_model_len - 16 so decode and lookahead tokens fit
    even when a model's max_position_embeddings is smaller than the default
    32K + tail workload.
    """
    max_prompt_tokens = max_model_len - 16
    if max_prompt_tokens <= hit_alignment:
        raise ValueError(
            f"max_model_len={max_model_len} is too small for "
            f"hit_alignment={hit_alignment}"
        )
    effective_tokens = min(requested_tokens, max_prompt_tokens)
    effective_batch = min(requested_batch, max_model_len)
    shared_tokens = max(hit_alignment, effective_tokens * prefix_percent // 100)
    if shared_tokens >= effective_tokens:
        raise ValueError(
            f"prefix_percent={prefix_percent} leaves no suffix for the hot "
            f"request at {effective_tokens} tokens"
        )
    proof_limit = (
        shared_tokens
        if drop_eagle_block
        else shared_tokens - max(1, num_hash_lookahead_tokens)
    )
    expected_hit = max(proof_limit // hit_alignment * hit_alignment, 0)
    if drop_eagle_block:
        expected_hit = max(expected_hit - hit_alignment, 0)
    if expected_hit <= 0:
        raise ValueError(
            f"Prompt tokens={effective_tokens} too short for "
            f"hit_alignment={hit_alignment}; increase --tokens"
        )
    return effective_tokens, effective_batch, shared_tokens, expected_hit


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


def parse_args(argv: list[str] | None = None) -> ModelCheckConfig:
    """Build one model-check run from a case spec: --cases SPEC --only ID."""
    parser = argparse.ArgumentParser(
        prog="python -m ucm_toolkit.tools.vllm_model_check.case",
        description="Run one case of a model-check spec.",
    )
    parser.add_argument("--cases", required=True, type=Path, help="YAML case spec")
    parser.add_argument("--only", required=True, help="case id to run")
    parser.add_argument(
        "--model-root",
        required=True,
        type=Path,
        help="provisioned model metadata root",
    )
    parser.add_argument(
        "--kv-device",
        choices=("cpu", "npu", "cuda"),
        help="KV device for the run; defaults to the platform device",
    )
    parser.add_argument(
        "--phase-stall-seconds",
        type=float,
        default=300.0,
        help="fail a phase after this long without progress (default: 300)",
    )
    parser.add_argument(
        "--phase-timeout",
        type=float,
        default=0.0,
        help="optional total budget per phase; 0 disables it (default: 0)",
    )
    entry = parser.parse_args(argv)
    spec = load_cases_spec(entry.cases)
    case = spec.case_by_id(entry.only)
    args = build_args(spec.platform, case, entry.model_root, entry.kv_device)
    return replace(
        args,
        phase_stall_seconds=entry.phase_stall_seconds,
        phase_timeout=entry.phase_timeout,
    )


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


def _run_phase(
    core, args: ModelCheckConfig, phase, prompt, expected_hit, prediction_note=""
):
    import time

    if phase != protocol.Phase.COLD and not core.reset_prefix_cache(
        reset_connector=False
    ):
        raise AssertionError("Could not reset the local prefix cache")
    core.collective_rpc(protocol.BEGIN_PHASE, args=(phase, expected_hit))
    request = _make_request(core, phase, prompt)
    core.add_request(request)
    ends = []

    # A slow device step is not a stall: fail only when the request makes no
    # progress for a while, or when an explicit total budget runs out.
    stall_seconds = float(args.phase_stall_seconds)
    total_seconds = float(args.phase_timeout)
    deadline = time.monotonic() + total_seconds if total_seconds > 0 else None
    last_progress = time.monotonic()
    last_computed = -1
    steps = 0
    while True:
        _step(core)
        steps += 1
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
        if steps > max(64, len(prompt) // 16 + 16):
            time.sleep(0.001)

    stats = request.prefill_stats
    if stats is None:
        raise AssertionError(f"Missing prefill stats for {phase}")
    external = stats.num_external_cached_tokens
    local = stats.num_local_cached_tokens
    expected = expected_hit if phase == protocol.Phase.HOT else 0
    if local != 0 or external != expected:
        message = (
            f"{phase} hit mismatch: local={local}, external={external}, "
            f"expected={expected}"
        )
        if prediction_note:
            message += "\nstep prediction had failed earlier:\n" + prediction_note
        raise AssertionError(message)
    core.abort_requests([request.request_id])

    # Drain finished ids, async Store completions and already dispatched batches.
    drain_deadline = time.monotonic() + stall_seconds
    while core.scheduler.has_requests() or core.batch_queue:
        if time.monotonic() > drain_deadline:
            raise AssertionError(f"{phase} did not drain")
        _step(core)
    results = core.collective_rpc(protocol.PHASE_RESULT)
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


def _roundtrip(core, args: ModelCheckConfig, cleanup):
    from math import lcm

    vllm_config = core.vllm_config
    scheduler = core.scheduler
    config = scheduler.kv_cache_config
    if getattr(scheduler, "need_mamba_block_aligned_split", False):
        splitter = scheduler._mamba_block_aligned_split
        print(
            f"Mamba prefill splitter: {splitter.__code__.co_filename}, "
            f"kv_role={vllm_config.kv_transfer_config.kv_role}, "
            f"ucm_patched={getattr(splitter, '_ucm_prefill_alignment_patched', False)}",
            flush=True,
        )
    connector = scheduler.connector
    if args.ucm.connector == "v1":
        connector_block = connector.get_block_size() or scheduler.block_size
    else:
        connector_block = core.collective_rpc(protocol.CONNECTOR_CHUNK_SIZE)[0]
    alignment = lcm(
        scheduler.block_size,
        config.cache_hit_alignment_tokens or 1,
        int(connector_block),
    )
    tokens, batch, shared, expected_hit = resolve_schedule_plan(
        requested_tokens=args.model_check.tokens,
        requested_batch=args.vllm.max_num_batched_tokens,
        hit_alignment=alignment,
        prefix_percent=args.model_check.prefix_percent,
        max_model_len=vllm_config.model_config.max_model_len,
        num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        drop_eagle_block=bool(config.has_mamba_layers)
        and _scheduler_drops_eagle_checkpoint(scheduler),
    )
    expected_hit, _predicted_ends, prediction_note = _snap_expected_hit(
        scheduler,
        core,
        shared,
        batch,
        alignment,
        expected_hit,
        vllm_config.model_config.get_vocab_size(),
    )
    if scheduler.max_num_scheduled_tokens != batch:
        raise AssertionError(
            f"Scheduler budget {scheduler.max_num_scheduled_tokens} differs from "
            f"batch {batch} (alignment={alignment})"
        )
    world_size = vllm_config.parallel_config.world_size

    _observe_schedule(core, cleanup, None)
    print(
        f"EngineCore: ranks={world_size}, groups=gloo, tokens={tokens}, batch={batch}, "
        f"expected_hit={expected_hit}, alignment={alignment}",
        flush=True,
    )
    vocab = vllm_config.model_config.get_vocab_size()
    cold = [(index * 17 + 3) % vocab for index in range(shared)]
    ends, results = _run_phase(
        core, args, protocol.Phase.COLD, cold, expected_hit, prediction_note
    )
    verify_prefill_steps(
        ends,
        total_tokens=shared,
        batch_tokens=batch,
        expected_hit=expected_hit,
        has_mamba_layers=config.has_mamba_layers,
        has_state_checkpoint=any(item["state_checkpoint"] for item in results),
    )

    negative = list(cold)
    negative[0] = (negative[0] + 1) % vocab
    _run_phase(
        core, args, protocol.Phase.NEGATIVE, negative, expected_hit, prediction_note
    )

    hot = cold + [(index * 31 + 11) % vocab for index in range(tokens - shared)]
    hot_ends, results = _run_phase(
        core, args, protocol.Phase.HOT, hot, expected_hit, prediction_note
    )
    verified = sum(item["verified_bytes"] for item in results)
    if not verified:
        raise AssertionError("No KV bytes were verified")
    return {
        "tokens": tokens,
        "shared_tokens": shared,
        "batch_tokens": batch,
        "external_hit_tokens": expected_hit,
        "hit_alignment": alignment,
        "steps_cold": len(ends),
        "steps_hot": len(hot_ends),
        "verified_bytes": verified,
        "verified_slices": sum(item["verified_slices"] for item in results),
    }


def worker_options() -> ModelCheckConfig:
    """The CLI starts a fresh interpreter for each case and its MP workers."""
    payload = json.loads(os.environ["UCM_MODEL_CHECK_LAUNCH"])
    blocks = {
        "model": ModelCaseConfig(**payload.pop("model")),
        "vllm": VllmCaseConfig(**payload.pop("vllm")),
        "ucm": UcmCaseConfig(**payload.pop("ucm")),
        "model_check": ModelCheckCaseConfig(**payload.pop("model_check")),
    }
    return ModelCheckConfig(**blocks, **payload)


def _bootstrap(args: ModelCheckConfig):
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


def run(args: ModelCheckConfig, cleanup):
    from .native_cache import make_vllm_config

    scratch = Path(args.scratch)
    root = scratch / "shared_store"
    root.mkdir()
    config = make_vllm_config(args, root)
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

    # Collect EngineCore cycles after shutdown, before removing the Store's
    # temporary directory. Posix keeps its GC heartbeat alive until destruction.
    cleanup.callback(gc.collect)
    core = EngineCore(config, executor_class=ModelCheckExecutor, log_stats=False)
    cleanup.callback(core.shutdown)
    return _roundtrip(core, args, cleanup)


def _store_label(args: ModelCheckConfig) -> str:
    """Name the Store this run built, for the PASS line."""
    if args.ucm.ucm_config:
        return str(args.ucm.ucm_config)
    for entry in args.ucm.extra.get("ucm_connectors") or ():
        pipeline = (entry.get("ucm_connector_config") or {}).get("store_pipeline")
        if pipeline:
            return str(pipeline)
    return "Cache|Posix" if args.vllm.pp > 1 else "Cache"


def main(argv: list[str] | None = None) -> None:
    try:
        args = parse_args(argv)
    except SkipCase as exc:
        print(f"skip: {exc}", flush=True)
        raise SystemExit(3)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    os.environ.setdefault("ENABLE_UCM_PATCH", "1")
    if args.kv_device == "cpu":
        # Releasing a large CPU Cache can exceed vLLM's five-second grace period.
        os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_DISTRIBUTED_USE_SPLIT_GROUP"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["LOCAL_WORLD_SIZE"] = str(args.vllm.tp * args.vllm.pp * args.vllm.pcp)
    print(f"Model-check arguments: {vars(args)}", flush=True)
    with (
        TemporaryDirectory(prefix="ucm-model-check-") as scratch,
        ExitStack() as cleanup,
    ):
        args.scratch = scratch
        os.environ["UCM_MODEL_CHECK_LAUNCH"] = json.dumps(asdict(args), default=str)
        _bootstrap(args)
        _check_store_runtime(args.kv_device)
        summary = run(args, cleanup)
    store = _store_label(args)
    print(
        f"PASS: connector={args.ucm.connector}, TP={args.vllm.tp} PP={args.vllm.pp} "
        f"PCP={args.vllm.pcp} DCP={args.vllm.dcp}, kv={args.kv_device}, store={store}, "
        f"hit={summary['external_hit_tokens']}/{summary['tokens']}, {summary}",
        flush=True,
    )


def _snap_expected_hit(scheduler, core, tokens, batch, alignment, expected_hit, vocab):
    """Lower the expected hit to a boundary the scheduler will actually reach.

    A prediction that cannot run is reported and returned as a note, so a later
    hit mismatch names it instead of hiding an engine change behind the fallback.
    """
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
                return expected_hit, ends, ""
            computed += num_new
            request.num_computed_tokens = computed
            ends.append(computed)
    except Exception:
        note = traceback.format_exc()
        print("EngineCore: step prediction failed:", flush=True)
        print(note, flush=True)
        return expected_hit, ends, note
    if expected_hit in ends:
        return expected_hit, ends, ""
    reachable = [end for end in ends if end <= expected_hit and end % alignment == 0]
    if not reachable:
        return expected_hit, ends, ""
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
    return snapped, ends, ""


if __name__ == "__mp_main__" and "UCM_MODEL_CHECK_LAUNCH" in os.environ:
    _bootstrap(worker_options())
elif __name__ == "__main__":
    main()
