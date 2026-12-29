"""CPU-only checks for the vLLM warmup connector restore patch."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def patch_module(monkeypatch):
    utils = ModuleType("ucm.integration.vllm.patch.utils")
    utils.when_imported = MagicMock(side_effect=lambda _: lambda func: func)
    logger_module = ModuleType("ucm.logger")
    logger = MagicMock()
    logger_module.init_logger = MagicMock(return_value=logger)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, logger_module.__name__, logger_module)
    path = (
        Path(__file__).resolve().parents[3]
        / "ucm/integration/vllm/patch/v0350/vllm/warmup_connector_restore_patch.py"
    )
    spec = importlib.util.spec_from_file_location(
        "ucm_warmup_connector_restore_patch_test", path
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    utils.when_imported.assert_called_once_with("vllm.v1.worker.gpu.warmup")
    return module, logger


def _warmup_module(original):
    module = ModuleType("vllm.v1.worker.gpu.warmup")
    module._warmup_kernels = original
    return module


def _runner():
    return SimpleNamespace(kv_connector=MagicMock())


def test_restores_connector_and_forwards_arguments(patch_module):
    module, logger = patch_module
    calls = []

    def original(model_runner, *args, **kwargs):
        calls.append((args, kwargs))
        return "ok"

    vllm = _warmup_module(original)
    module.patch_warmup_connector_restore(vllm)
    runner = _runner()

    assert vllm._warmup_kernels(runner, "execute", "sample", True, extra="x") == "ok"
    assert calls == [(("execute", "sample", True), {"extra": "x"})]
    runner.kv_connector.set_disabled.assert_called_once_with(False)
    logger.info.assert_called_once()


def test_restores_connector_when_warmup_raises(patch_module):
    module, _ = patch_module

    def original(model_runner, *args, **kwargs):
        raise RuntimeError("simulated warmup OOM")

    vllm = _warmup_module(original)
    module.patch_warmup_connector_restore(vllm)
    runner = _runner()

    with pytest.raises(RuntimeError, match="simulated warmup OOM"):
        vllm._warmup_kernels(runner, "execute", "sample")
    runner.kv_connector.set_disabled.assert_called_once_with(False)


def test_repeated_patch_is_idempotent(patch_module):
    module, _ = patch_module

    def original(model_runner, *args, **kwargs):
        return None

    vllm = _warmup_module(original)
    module.patch_warmup_connector_restore(vllm)
    patched = vllm._warmup_kernels
    module.patch_warmup_connector_restore(vllm)

    assert vllm._warmup_kernels is patched


def test_missing_warmup_function_is_reported(patch_module):
    module, logger = patch_module
    vllm = ModuleType("vllm.v1.worker.gpu.warmup")

    module.patch_warmup_connector_restore(vllm)

    assert not hasattr(vllm, "_warmup_kernels")
    logger.warning.assert_called_once()
