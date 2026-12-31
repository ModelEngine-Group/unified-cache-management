# SPDX-License-Identifier: MIT
"""vLLM 0.35 EngineCore driver behind the engine-neutral session port."""

from __future__ import annotations

import gc
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ....core.models import WorkloadPlan
from ....platforms import create_platform_adapter
from ....spec import ModelCheckConfig
from ..common.session import (
    ModelCheckSession,
    check_store_runtime,
    install_ucm_patch,
)


def _check_engine_versions(args: ModelCheckConfig) -> None:
    packages = ["vllm"]
    if args.platform.startswith("ascend"):
        packages.append("vllm-ascend")
    for package in packages:
        try:
            installed = version(package)
        except PackageNotFoundError as exc:
            raise RuntimeError(
                f"V035Adapter requires {package} 0.35.x; package is not installed"
            ) from exc
        if ".".join(installed.split(".")[:2]) != "0.35":
            raise RuntimeError(
                f"V035Adapter supports {package} 0.35.x, found {installed}"
            )


def _report_mamba_capability(core, plan: WorkloadPlan) -> None:
    """Say so when UCM's Mamba splitter patch is missing on this version."""
    if not plan.has_mamba_layers:
        return
    scheduler = core.scheduler
    splitter = getattr(scheduler, "_mamba_block_aligned_split", None)
    if getattr(splitter, "_ucm_prefill_alignment_patched", False):
        return
    print(
        "V035Adapter: UCM's Mamba block-aligned-split patch is not applied on "
        "vLLM 0.35, so the engine hands state off at a step end only. A hot "
        "phase whose steps do not end on the hit boundary cannot restore a "
        "checkpoint there and fails; the verification stays strict until UCM "
        "ships a 0.35 patch.",
        flush=True,
    )


class V035Session(ModelCheckSession):
    """The shared session plus the 0.35 capability notes."""

    def plan_workload(self) -> WorkloadPlan:
        plan = super().plan_workload()
        _report_mamba_capability(self.core, plan)
        return plan


class V035Adapter:
    def __init__(self) -> None:
        self.platform = create_platform_adapter("v035")

    def prepare(self, case: ModelCheckConfig) -> None:
        _check_engine_versions(case)
        install_ucm_patch()
        self.platform.bootstrap(case)
        check_store_runtime(case.kv_device)

    def open_session(self, case: ModelCheckConfig, cleanup: ExitStack) -> V035Session:
        from .native_cache import make_vllm_config

        root = Path(case.scratch) / "shared_store"
        root.mkdir()
        config = make_vllm_config(case, root)
        self.platform.validate_devices(config, case)

        from vllm.v1.engine.core import EngineCore

        from .executor import ModelCheckExecutor

        cleanup.callback(gc.collect)
        # 0.35 renamed log_stats to collect_stats and made it required.
        core = EngineCore(
            config, executor_class=ModelCheckExecutor, collect_stats=False
        )
        session = V035Session(core, case, cleanup)
        cleanup.callback(session.close)
        return session
