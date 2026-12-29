# SPDX-License-Identifier: MIT
"""vLLM 0.34 EngineCore driver behind the engine-neutral session port."""

from __future__ import annotations

import gc
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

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
                f"V034Adapter requires {package} 0.34.x; package is not installed"
            ) from exc
        if ".".join(installed.split(".")[:2]) != "0.34":
            raise RuntimeError(
                f"V034Adapter supports {package} 0.34.x, found {installed}"
            )


class V034Adapter:
    def __init__(self) -> None:
        self.platform = create_platform_adapter("v034")

    def prepare(self, case: ModelCheckConfig) -> None:
        _check_engine_versions(case)
        install_ucm_patch()
        self.platform.bootstrap(case)
        check_store_runtime(case.kv_device)

    def open_session(
        self, case: ModelCheckConfig, cleanup: ExitStack
    ) -> ModelCheckSession:
        from .native_cache import make_vllm_config

        root = Path(case.scratch) / "shared_store"
        root.mkdir()
        config = make_vllm_config(case, root)
        self.platform.validate_devices(config, case)

        from vllm.v1.engine.core import EngineCore

        from .executor import ModelCheckExecutor

        cleanup.callback(gc.collect)
        core = EngineCore(config, executor_class=ModelCheckExecutor, log_stats=False)
        session = ModelCheckSession(core, case, cleanup)
        cleanup.callback(session.close)
        return session
