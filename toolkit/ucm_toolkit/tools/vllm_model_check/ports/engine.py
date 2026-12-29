# SPDX-License-Identifier: MIT
"""Ports implemented by each supported inference-engine version."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Protocol

from ..core.models import PhaseReport, WorkloadPlan

if TYPE_CHECKING:
    from ..spec import ModelCheckConfig


class EngineSession(Protocol):
    def plan_workload(self) -> WorkloadPlan: ...

    def reset_local_cache(self) -> None: ...

    def run_prefill(
        self, phase: str, prompt: list[int], expected_hit: int
    ) -> PhaseReport: ...

    def drain(self) -> None: ...

    def close(self) -> None: ...


class EngineAdapter(Protocol):
    def prepare(self, case: "ModelCheckConfig") -> None: ...

    def open_session(
        self, case: "ModelCheckConfig", cleanup: ExitStack
    ) -> EngineSession: ...
