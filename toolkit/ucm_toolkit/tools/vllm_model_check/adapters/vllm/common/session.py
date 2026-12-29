# SPDX-License-Identifier: MIT
"""EngineCore session shared by every supported vLLM version.

What differs between versions lives in the adapter: which version is accepted
and how EngineCore is constructed. Stepping, schedule observation, workload
planning and phase reporting are identical on every version verified so far, so
they live here instead of being copied per version.
"""

from __future__ import annotations

import os
import time
import traceback
from contextlib import ExitStack
from math import lcm
from unittest.mock import patch
from uuid import uuid4

from .... import protocol
from ....core.models import (
    PhaseReport,
    RequestSpan,
    StateBoundary,
    WorkerPhaseReport,
    WorkloadPlan,
)
from ....core.planner import resolve_schedule_plan
from ....spec import ModelCheckConfig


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


def _step(core):
    _, executed = core.step_fn()
    core.post_step(executed)


def _scheduler_drops_eagle_checkpoint(scheduler) -> bool:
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


def _snap_expected_hit(scheduler, core, tokens, batch, alignment, expected_hit, vocab):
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
        f"EngineCore: expected_hit {expected_hit} is not a step end {ends}; "
        f"using {snapped}",
        flush=True,
    )
    return snapped, ends, ""


def _observe_schedule(core, cleanup):
    scheduler = core.scheduler
    build_meta = scheduler.connector.build_connector_meta

    def capture(output):
        state = output.kv_connector_block_state
        requests = []
        for req_id, count in output.num_scheduled_tokens.items():
            start = scheduler.requests[req_id].num_computed_tokens
            tables = scheduler.kv_cache_manager.get_block_ids(req_id)
            raw_boundaries = (
                ()
                if state is None
                else tuple(state.boundary_state_offloads.get(req_id, ()))
            )
            requests.append(
                RequestSpan(
                    request_id=req_id,
                    start=start,
                    end=start + count,
                    block_tables=tuple(tuple(ids) for ids in tables),
                    state_boundaries=tuple(
                        StateBoundary(*boundary) for boundary in raw_boundaries
                    ),
                )
            )
        meta = build_meta(output)
        output.model_check_requests = requests
        return meta

    cleanup.enter_context(
        patch.object(scheduler.connector, "build_connector_meta", capture)
    )


def install_ucm_patch() -> None:
    if os.environ["ENABLE_UCM_PATCH"].lower() in ("1", "true"):
        from ucm.integration.vllm.patch import boot_patch

        boot_patch.install_hook()


def check_store_runtime(kv_device):
    from ucm.store.pipeline.connector import ucmpipelinestore

    expected = {"cpu": "simu", "npu": "ascend", "cuda": "cuda"}[kv_device]
    runtime = getattr(ucmpipelinestore, "runtime_environment", None)
    if runtime is None:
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


class ModelCheckSession:
    """Drive one EngineCore through the engine-neutral session port."""

    def __init__(self, core, args: ModelCheckConfig, cleanup: ExitStack):
        self.core = core
        self.args = args
        self.cleanup = cleanup

    def plan_workload(self) -> WorkloadPlan:
        vllm_config = self.core.vllm_config
        scheduler = self.core.scheduler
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
        if self.args.ucm.connector == "v1":
            connector_block = connector.get_block_size() or scheduler.block_size
        else:
            connector_block = self.core.collective_rpc(protocol.CONNECTOR_CHUNK_SIZE)[0]
        alignment = lcm(
            scheduler.block_size,
            config.cache_hit_alignment_tokens or 1,
            int(connector_block),
        )
        tokens, batch, shared, expected_hit = resolve_schedule_plan(
            requested_tokens=self.args.model_check.tokens,
            requested_batch=self.args.vllm.max_num_batched_tokens,
            hit_alignment=alignment,
            prefix_percent=self.args.model_check.prefix_percent,
            max_model_len=vllm_config.model_config.max_model_len,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            drop_eagle_block=bool(config.has_mamba_layers)
            and _scheduler_drops_eagle_checkpoint(scheduler),
        )
        vocab = vllm_config.model_config.get_vocab_size()
        expected_hit, _, prediction_note = _snap_expected_hit(
            scheduler,
            self.core,
            shared,
            batch,
            alignment,
            expected_hit,
            vocab,
        )
        if scheduler.max_num_scheduled_tokens != batch:
            raise AssertionError(
                f"Scheduler budget {scheduler.max_num_scheduled_tokens} differs from "
                f"batch {batch} (alignment={alignment})"
            )
        _observe_schedule(self.core, self.cleanup)
        return WorkloadPlan(
            total_tokens=tokens,
            batch_tokens=batch,
            shared_tokens=shared,
            expected_hit=expected_hit,
            hit_alignment=alignment,
            vocab_size=vocab,
            world_size=vllm_config.parallel_config.world_size,
            has_mamba_layers=bool(config.has_mamba_layers),
            prediction_note=prediction_note,
        )

    def reset_local_cache(self) -> None:
        if not self.core.reset_prefix_cache(reset_connector=False):
            raise AssertionError("Could not reset the local prefix cache")

    def drain(self) -> None:
        deadline = time.monotonic() + float(self.args.phase_stall_seconds)
        while self.core.scheduler.has_requests() or self.core.batch_queue:
            if time.monotonic() > deadline:
                phase = getattr(self, "_phase", "prefill")
                raise AssertionError(f"{phase} did not drain")
            _step(self.core)

    def run_prefill(
        self, phase: str, prompt: list[int], expected_hit: int
    ) -> PhaseReport:
        self._phase = phase
        self.core.collective_rpc(protocol.BEGIN_PHASE, args=(phase, expected_hit))
        request = _make_request(self.core, phase, prompt)
        self.core.add_request(request)
        ends = []
        stall_seconds = float(self.args.phase_stall_seconds)
        total_seconds = float(self.args.phase_timeout)
        deadline = time.monotonic() + total_seconds if total_seconds > 0 else None
        last_progress = time.monotonic()
        last_computed = -1
        steps = 0
        while True:
            _step(self.core)
            steps += 1
            computed = request.num_computed_tokens
            if computed and (not ends or ends[-1] != computed):
                ends.append(computed)
            if computed != last_computed:
                last_computed = computed
                last_progress = time.monotonic()
            if computed >= len(prompt) and not request.num_in_flight_tokens:
                break
            now = time.monotonic()
            stalled = now - last_progress > stall_seconds
            expired = deadline is not None and now > deadline
            if (
                stalled
                or expired
                or not (self.core.scheduler.has_requests() or self.core.batch_queue)
            ):
                raise AssertionError(
                    f"{phase} stopped at {computed}/{len(prompt)} tokens"
                )
            if steps > max(64, len(prompt) // 16 + 16):
                time.sleep(0.001)

        stats = request.prefill_stats
        if stats is None:
            raise AssertionError(f"Missing prefill stats for {phase}")
        external = stats.num_external_cached_tokens
        local = stats.num_local_cached_tokens
        self.core.abort_requests([request.request_id])
        self.drain()
        results = self.core.collective_rpc(protocol.PHASE_RESULT)
        return PhaseReport(
            local_hit=local,
            external_hit=external,
            step_ends=tuple(ends),
            worker_reports=tuple(
                WorkerPhaseReport(
                    rank=int(item["rank"]),
                    dcp_rank=int(item["dcp_rank"]),
                    state_checkpoint=bool(item["state_checkpoint"]),
                    verified_slices=int(item["verified_slices"]),
                    verified_bytes=int(item["verified_bytes"]),
                )
                for item in results
            ),
            steps=steps,
        )

    def close(self) -> None:
        self.core.shutdown()
