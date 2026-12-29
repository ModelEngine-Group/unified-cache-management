"""CPU-only tests for the startup guard against no-PC mamba layouts on Ascend."""

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
CONNECTOR_PATH = ROOT / "ucm" / "integration" / "vllm" / "ucm_connector.py"


def _guard(current_platform):
    """Load the startup guard without importing the GPU connector."""
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8"))
    node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_reject_unsupported_prefix_cache_config"
    )
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {"current_platform": current_platform}
    exec(
        "from __future__ import annotations\n" + ast.unparse(module),
        namespace,
    )
    return namespace["_reject_unsupported_prefix_cache_config"]


def _vllm_config(
    enable_prefix_caching=False,
    architectures=("Glm5NextForConditionalGeneration",),
    with_cache_config=True,
    with_model_config=True,
):
    config = SimpleNamespace()
    if with_cache_config:
        config.cache_config = SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching
        )
    if with_model_config:
        hf_config = SimpleNamespace()
        if architectures is not None:
            hf_config.architectures = list(architectures)
        config.model_config = SimpleNamespace(hf_config=hf_config)
    return config


def _layout(has_mamba_layers=True):
    return SimpleNamespace(has_mamba_layers=has_mamba_layers)


def _connector_selection(monkeypatch, current_platform, launch_config):
    """Load UCMConnector.__init__ with stubs for the lite and monitor paths."""
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMConnector"
    )
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    ]

    class Base:
        def __init__(self, vllm_config=None, role=None, kv_cache_config=None, **kwargs):
            self._vllm_config = vllm_config

    monitor = Mock()
    hla_lite = Mock()
    hla = Mock()
    hla.supports_kv_cache_layout.return_value = True
    fawa = Mock()
    fawa.can_handle_kv_cache_config.return_value = False
    fawa_lite = Mock()
    lite = Mock()

    hla_module = ModuleType("ucm.integration.vllm.hla_connector")
    hla_module.UCMHLALiteConnector = hla_lite
    hla_module.UCMHybridLinearAttentionConnector = hla
    hma_module = ModuleType("ucm.integration.vllm.hma_connector")
    hma_module.UCMFAWAConnector = fawa
    hma_module.UCMFAWALiteConnector = fawa_lite
    monitor_module = ModuleType(
        "ucm.integration.vllm.inference_duration_monitor_connector"
    )
    monitor_module.UCMInferenceDurationMonitorConnector = monitor
    compat_module = ModuleType("ucm.integration.vllm.kv_cache_compat")
    compat_module.connector_cache_config = lambda layout: layout
    for fake_module in (hla_module, hma_module, monitor_module, compat_module):
        monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)

    namespace = {
        "KVConnectorBase_V1": Base,
        "SupportsHMA": type("SupportsHMA", (), {}),
        "KVConnectorRole": SimpleNamespace(SCHEDULER="scheduler", WORKER="worker"),
        "Config": lambda transfer: SimpleNamespace(get_config=lambda: launch_config),
        "RequestHasher": SimpleNamespace(configure=lambda *args: None),
        "_reject_unsupported_prefix_cache_config": _guard(current_platform),
        "current_platform": current_platform,
        "os": os,
        "logger": Mock(),
        "get_world_group": lambda: SimpleNamespace(rank=0),
        "UCMLiteConnector": lite,
    }
    ast_module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            cls,
        ],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(ast_module), str(CONNECTOR_PATH), "exec"),
        namespace,
    )
    connector = namespace["UCMConnector"]
    connector._setup_ucm_metrics = Mock()
    connector._validate_recompute = Mock()
    connector._warn_ignored_transfer_options = Mock()
    vllm_config = _vllm_config()
    vllm_config.kv_transfer_config = SimpleNamespace(engine_id="engine-0")
    return connector, monitor, vllm_config, _layout()


NPU = SimpleNamespace(device_type="npu")
CUDA = SimpleNamespace(device_type="cuda")


def test_mamba_without_prefix_cache_on_npu_is_rejected():
    guard = _guard(NPU)
    with pytest.raises(ValueError) as excinfo:
        guard(_vllm_config(), _layout())
    message = str(excinfo.value)
    assert message.startswith(
        "UCM does not support Glm5NextForConditionalGeneration on Ascend "
        "with prefix caching disabled:"
    )
    assert "--no-enable-prefix-caching" in message
    assert "--enable-prefix-caching" in message
    assert "use_layerwise" not in message


@pytest.mark.parametrize(
    "architecture",
    [
        "Glm5NextForConditionalGeneration",
        "Qwen3NextForCausalLM",
        "KimiLinearForCausalLM",
    ],
)
def test_rejection_names_any_mamba_architecture(architecture):
    guard = _guard(NPU)
    with pytest.raises(ValueError) as excinfo:
        guard(_vllm_config(architectures=(architecture,)), _layout())
    assert str(excinfo.value).startswith(
        f"UCM does not support {architecture} on Ascend with prefix caching "
        "disabled:"
    )


@pytest.mark.parametrize(
    "platform,config,layout",
    [
        (NPU, _vllm_config(enable_prefix_caching=True), _layout()),
        (CUDA, _vllm_config(), _layout()),
        (NPU, _vllm_config(), _layout(has_mamba_layers=False)),
        (NPU, _vllm_config(), None),
        (SimpleNamespace(), _vllm_config(), _layout()),
        (NPU, SimpleNamespace(), _layout()),
    ],
)
def test_supported_configurations_start(platform, config, layout):
    guard = _guard(platform)
    guard(config, layout)


@pytest.mark.parametrize(
    "config",
    [
        _vllm_config(with_model_config=False),
        _vllm_config(architectures=None),
        _vllm_config(architectures=()),
    ],
)
def test_missing_architecture_uses_generic_label(config):
    guard = _guard(NPU)
    with pytest.raises(ValueError) as excinfo:
        guard(config, _layout())
    assert str(excinfo.value).startswith(
        "UCM does not support Hybrid linear-attention models on Ascend with "
        "prefix caching disabled:"
    )


def test_monitor_enabled_skips_prefix_cache_guard(monkeypatch):
    connector, monitor, vllm_config, layout = _connector_selection(
        monkeypatch, NPU, {"use_inference_duration_monitor": True}
    )
    instance = connector(vllm_config, "scheduler", layout)
    monitor.assert_called_once_with(vllm_config, "scheduler", layout)
    assert instance.connector is monitor.return_value


@pytest.mark.parametrize(
    "launch_config",
    [
        {},
        {"use_lite": True},
        {"use_lite": True, "use_inference_duration_monitor": True},
    ],
    ids=["normal", "lite", "lite+monitor"],
)
def test_prefix_cache_guard_still_rejects_without_monitor(monkeypatch, launch_config):
    connector, monitor, vllm_config, layout = _connector_selection(
        monkeypatch, NPU, launch_config
    )
    with pytest.raises(ValueError, match="with prefix caching disabled"):
        connector(vllm_config, "scheduler", layout)
    monitor.assert_not_called()
