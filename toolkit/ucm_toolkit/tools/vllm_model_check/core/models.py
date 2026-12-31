# SPDX-License-Identifier: MIT
"""Engine-neutral contracts for the model-check orchestration and reports."""

from __future__ import annotations

from dataclasses import dataclass


class Phase:
    COLD = "cold"
    NEGATIVE = "negative"
    HOT = "hot"


@dataclass(frozen=True)
class StateBoundary:
    group_id: int
    block_id: int
    token_position: int

    def __iter__(self):
        yield self.group_id
        yield self.block_id
        yield self.token_position


@dataclass(frozen=True)
class RequestSpan:
    request_id: str
    start: int
    end: int
    block_tables: tuple[tuple[int, ...], ...]
    state_boundaries: tuple[StateBoundary, ...]

    def __iter__(self):
        yield self.request_id
        yield self.start
        yield self.end
        yield self.block_tables
        yield self.state_boundaries


@dataclass(frozen=True)
class WorkloadPlan:
    total_tokens: int
    batch_tokens: int
    shared_tokens: int
    expected_hit: int
    hit_alignment: int
    vocab_size: int
    world_size: int
    has_mamba_layers: bool
    prediction_note: str = ""


@dataclass(frozen=True)
class WorkerPhaseReport:
    rank: int
    dcp_rank: int
    state_checkpoint: bool
    verified_slices: int
    verified_bytes: int


@dataclass(frozen=True)
class PhaseReport:
    local_hit: int
    external_hit: int
    step_ends: tuple[int, ...]
    worker_reports: tuple[WorkerPhaseReport, ...]
    steps: int
