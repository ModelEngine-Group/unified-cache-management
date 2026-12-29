# SPDX-License-Identifier: MIT
"""Select an explicitly supported engine adapter without importing it eagerly."""

from __future__ import annotations

import os
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

from .ports.engine import EngineAdapter

_ADAPTERS = ("v034", "v035")
# Installed vLLM minor version -> adapter name.
_VERSION_ADAPTERS = {"0.34": "v034", "0.35": "v035"}
_ADAPTER_CLASSES = {
    "v034": (".adapters.vllm.v034.driver", "V034Adapter"),
    "v035": (".adapters.vllm.v035.driver", "V035Adapter"),
}
# Development and diagnosis: pin an adapter regardless of the installed vLLM.
ADAPTER_ENV = "UCM_MODEL_CHECK_ADAPTER"


def supported_adapters() -> tuple[str, ...]:
    return _ADAPTERS


def detect_adapter_name() -> str:
    """The adapter for the installed vLLM, without importing it."""
    try:
        installed = version("vllm")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Cannot select a model-check engine adapter: vllm is not installed"
        ) from exc
    key = ".".join(installed.split(".")[:2])
    name = _VERSION_ADAPTERS.get(key)
    if name is None:
        raise RuntimeError(
            f"No model-check engine adapter for vLLM {installed}; "
            f"available adapters: {', '.join(_ADAPTERS)} "
            f"(set {ADAPTER_ENV} to pin one)"
        )
    return name


def create_adapter(name: str | None = None) -> EngineAdapter:
    if name is None:
        name = os.environ.get(ADAPTER_ENV) or detect_adapter_name()
    if name not in _ADAPTERS:
        raise ValueError(
            f"Unsupported engine adapter {name!r}; available: {', '.join(_ADAPTERS)}"
        )
    module_name, class_name = _ADAPTER_CLASSES[name]
    module = import_module(module_name, __package__)
    return getattr(module, class_name)()
