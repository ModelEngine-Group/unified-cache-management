# SPDX-License-Identifier: MIT
"""Drive cold, negative and hot phases through an engine-neutral session."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .models import Phase, PhaseReport, WorkloadPlan
from .planner import verify_prefill_steps

if TYPE_CHECKING:
    from ..ports.engine import EngineSession
    from ..spec import ModelCheckConfig


def _check_hits(report: PhaseReport, phase: str, plan: WorkloadPlan) -> None:
    expected = plan.expected_hit if phase == Phase.HOT else 0
    if report.local_hit == 0 and report.external_hit == expected:
        return
    message = (
        f"{phase} hit mismatch: local={report.local_hit}, "
        f"external={report.external_hit}, expected={expected}"
    )
    if plan.prediction_note:
        message += "\nstep prediction had failed earlier:\n" + plan.prediction_note
    raise AssertionError(message)


def _run_phase(
    session: "EngineSession",
    phase: str,
    prompt: list[int],
    plan: WorkloadPlan,
) -> PhaseReport:
    if phase != Phase.COLD:
        session.reset_local_cache()
    report = session.run_prefill(phase, prompt, plan.expected_hit)
    _check_hits(report, phase, plan)
    print(
        f"{phase}: steps={report.steps}, local={report.local_hit}, "
        f"external={report.external_hit}",
        flush=True,
    )
    return report


def run_roundtrip(session: "EngineSession", args: "ModelCheckConfig") -> dict[str, int]:
    plan = session.plan_workload()
    print(
        f"EngineCore: ranks={plan.world_size}, groups=gloo, "
        f"tokens={plan.total_tokens}, batch={plan.batch_tokens}, "
        f"expected_hit={plan.expected_hit}, alignment={plan.hit_alignment}",
        flush=True,
    )
    vocab = plan.vocab_size
    cold = [(index * 17 + 3) % vocab for index in range(plan.shared_tokens)]
    cold_report = _run_phase(session, Phase.COLD, cold, plan)
    verify_prefill_steps(
        cold_report.step_ends,
        total_tokens=plan.shared_tokens,
        batch_tokens=plan.batch_tokens,
        expected_hit=plan.expected_hit,
        has_mamba_layers=plan.has_mamba_layers,
        has_state_checkpoint=any(
            item.state_checkpoint for item in cold_report.worker_reports
        ),
    )

    negative = list(cold)
    negative[0] = (negative[0] + 1) % vocab
    _run_phase(session, Phase.NEGATIVE, negative, plan)

    hot = cold + [
        (index * 31 + 11) % vocab
        for index in range(plan.total_tokens - plan.shared_tokens)
    ]
    hot_report = _run_phase(session, Phase.HOT, hot, plan)
    verified = sum(item.verified_bytes for item in hot_report.worker_reports)
    if not verified:
        raise AssertionError("No KV bytes were verified")
    return {
        "tokens": plan.total_tokens,
        "shared_tokens": plan.shared_tokens,
        "batch_tokens": plan.batch_tokens,
        "external_hit_tokens": plan.expected_hit,
        "hit_alignment": plan.hit_alignment,
        "steps_cold": len(cold_report.step_ends),
        "steps_hot": len(hot_report.step_ends),
        "verified_bytes": verified,
        "verified_slices": sum(
            item.verified_slices for item in hot_report.worker_reports
        ),
    }
