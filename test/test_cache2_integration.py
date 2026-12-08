"""CPU-only coverage of Cache2 geometry and absolute MLA dump ownership."""

import ast
import copy
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Optional
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_cpu_module(relative_path, **bindings):
    path = ROOT / relative_path
    source = ast.parse(path.read_text(encoding="utf-8"))
    source.body = [
        n
        for n in source.body
        if not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("ucm."))
    ]
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    module.init_logger = Mock(return_value=Mock())
    module.__dict__.update(bindings)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


cache_config = load_cpu_module("ucm/integration/vllm/cache_config.py")


def connector_type():
    path = ROOT / "ucm/integration/vllm/ucm_connector.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in source.body if getattr(n, "name", "") == "UCMDirectConnector")
    names = {"_get_mla_dump_slice", "_select_mla_dump_blocks", "_get_rank_dump_blocks"}
    methods = [n for n in cls.body if getattr(n, "name", "") in names]
    namespace = {}
    exec(
        compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace
    )
    return type("DumpSelection", (), {name: namespace[name] for name in names})


@pytest.fixture(autouse=True)
def clear_logger():
    cache_config.logger.reset_mock()


@pytest.mark.parametrize(
    "platform", ["ascend", "ascend-a3", "ascend-a5", "cuda", "maca", "musa", "simu"]
)
@pytest.mark.parametrize("unit_tests", [False, True])
def test_native_build_selects_cache_sources_and_matching_tests(
    platform, unit_tests, tmp_path
):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is needed to check build selection")
    source = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    marker = "set(UCM_RUNTIME_ASCEND_FAMILY OFF)"
    selection = marker + source.split(marker, 1)[1].split("if(BUILD_UNIT_TESTS)", 1)[0]
    capabilities = {
        "UCM_RUNTIME_ASCEND_FAMILY": platform.startswith("ascend"),
        "UCM_RUNTIME_ASCEND_IO_AGGREGATION": platform == "ascend",
        "UCM_RUNTIME_ASCEND_SDMA_DIRECT": platform == "ascend-a3",
    }
    capability_checks = "".join(
        f'if(NOT "${{{name}}}" STREQUAL "{("ON" if enabled else "OFF")}")\n'
        f'  message(FATAL_ERROR "Unexpected {name} for {platform}")\nendif()\n'
        for name, enabled in capabilities.items()
    )
    script = tmp_path / "cache-selection.cmake"
    no_target_operations = "\n".join(
        f"function({name})\nendfunction()"
        for name in (
            "set_target_properties",
            "target_compile_definitions",
            "target_link_libraries",
            "install",
        )
    )
    script.write_text(
        f'set(RUNTIME_ENVIRONMENT "{platform}")\n'
        + f"set(BUILD_UNIT_TESTS {'ON' if unit_tests else 'OFF'})\n"
        + selection
        + capability_checks
        + f'\nset(UCM_ROOT_DIR "{ROOT.as_posix()}")\n'
        + "function(add_library name kind)\n"
        '  set(CACHE_SOURCES "${ARGN}" PARENT_SCOPE)\nendfunction()\n'
        + no_target_operations
        + f'\ninclude("{(ROOT / "ucm/store/cache/CMakeLists.txt").as_posix()}")\n'
        + 'if(NOT CACHE_SOURCES)\n  message(FATAL_ERROR "No Cache sources")\nendif()\n'
        + "foreach(source IN LISTS CACHE_SOURCES)\n"
        '  if(NOT source MATCHES "/v2/")\n'
        '    message(FATAL_ERROR "Wrong Cache source: ${source}")\n'
        "  endif()\nendforeach()\n"
        + f'file(GLOB_RECURSE UCMSTORE_TEST_SOURCE_FILES "{ROOT.as_posix()}/ucm/store/test/case/cache/*.cc")\n'
        + '\nif(NOT UCMSTORE_TEST_SOURCE_FILES)\nmessage(FATAL_ERROR "No Cache tests")\nendif()\n'
        + "foreach(source IN LISTS UCMSTORE_TEST_SOURCE_FILES)\n"
        + 'if(NOT source MATCHES "/cache/v2/")\n'
        + 'message(FATAL_ERROR "Wrong Cache test: ${source}")\nendif()\nendforeach()\n'
        + 'message(STATUS "CACHE_SOURCES_VALIDATED")\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, "-P", str(script)],
        cwd=ROOT / "ucm/store/cache",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CACHE_SOURCES_VALIDATED" in result.stdout


@pytest.mark.parametrize(
    "platform", ["ascend", "ascend-a3", "ascend-a5", "cuda", "maca", "musa", "simu"]
)
def test_p2p_build_does_not_enable_unsupported_a5(platform, tmp_path):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is needed to check platform support")
    source = (ROOT / "ucm/transport/p2p/CMakeLists.txt").read_text(encoding="utf-8")
    guard = source.split("if(NOT DEFINED ASCEND_ROOT)", 1)[0]
    script = tmp_path / "p2p-selection.cmake"
    script.write_text(
        f'set(RUNTIME_ENVIRONMENT "{platform}")\n'
        + guard
        + '\nmessage(STATUS "P2P_ENABLED")\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, "-P", str(script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("P2P_ENABLED" in result.stdout) is (
        platform in {"ascend", "ascend-a3", "simu"}
    )


def test_native_cache_tests_cover_partitioned_implementation():
    directory = ROOT / "ucm/store/test/case/cache"
    cc_tests = list(directory.glob("*.cc"))
    v2_tests = list((directory / "v2").glob("*.cc"))
    assert not cc_tests
    assert v2_tests
    assert all("cache/cc/" not in path.read_text(encoding="utf-8") for path in v2_tests)


@pytest.mark.parametrize(
    "platform", ["ascend", "ascend-a3", "ascend-a5", "cuda", "maca", "musa", "simu"]
)
def test_cache2_applies_capacity_and_numa_on_all_platforms(platform, monkeypatch):
    monkeypatch.setenv("PLATFORM", platform)
    config = {"cache_buffer_capacity_gb": 128, "share_buffer_enable": True}
    device = Mock()
    device.get_numa_node.return_value = 3
    geometry = parallel(data_parallel_size_local=2)
    cache_config.configure_cache_capacity(config, geometry)
    cache_config.configure_cache_numa(config, device, 0)
    assert config == {
        "cache_buffer_capacity_gb": 64,
        "share_buffer_enable": True,
        "cache_detected_numa_node": 3,
        "cache_fallback_numa_rank": 0,
    }
    device.get_numa_node.assert_called_once_with(0)
    cache_config.logger.warning_once.assert_not_called()


def parallel(**kwargs):
    return NS(
        **dict(
            {
                "world_size": 8,
                "local_world_size": 8,
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_rank_local": 0,
                "data_parallel_size_local": 1,
            },
            **kwargs,
        )
    )


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
def test_cache_capacity_is_a_node_budget_for_gqa_and_mla(shared, dp_size):
    config = {"cache_buffer_capacity_gb": 128, "share_buffer_enable": shared}
    cache_config.configure_cache_capacity(
        config, parallel(data_parallel_size_local=dp_size)
    )
    assert config["cache_buffer_capacity_gb"] == 128 // dp_size
    assert config["cache_buffer_capacity_gb"] * dp_size == 128
    cache_config.logger.warning_once.assert_not_called()


@pytest.mark.parametrize("shared", [False, True])
def test_cache_capacity_uses_160gb_default_before_dp_division(shared):
    config = {"share_buffer_enable": shared}
    cache_config.configure_cache_capacity(config, parallel(data_parallel_size_local=2))
    assert config["cache_buffer_capacity_gb"] == 160 // 2


def test_cache_capacity_rounds_down_without_exceeding_node_budget():
    config = {"cache_buffer_capacity_gb": 128}
    cache_config.configure_cache_capacity(config, parallel(data_parallel_size_local=3))
    assert config["cache_buffer_capacity_gb"] == 42


def test_cache_capacity_zero_keeps_cpp_default_before_dp_division():
    config = {"cache_buffer_capacity_gb": 0, "share_buffer_enable": True}
    cache_config.configure_cache_capacity(config, parallel(data_parallel_size_local=2))
    assert config["cache_buffer_capacity_gb"] == 80


def test_hybrid_lb_uses_local_dp_size_not_global_dp_size():
    config = {"cache_buffer_capacity_gb": 128}
    cache_config.configure_cache_capacity(
        config,
        parallel(
            data_parallel_size=8,
            data_parallel_size_local=2,
            data_parallel_hybrid_lb=True,
        ),
    )
    assert config["cache_buffer_capacity_gb"] == 64
    cache_config.logger.warning_once.assert_not_called()


@pytest.mark.parametrize("stores", [1, 2])
@pytest.mark.parametrize(
    "launch",
    [
        {"data_parallel_external_lb": True},
        {"distributed_executor_backend": "external_launcher"},
    ],
)
def test_external_lb_keeps_per_dp_budget_and_warns(stores, launch):
    config = {"cache_buffer_capacity_gb": 128}
    cache_config.configure_cache_capacity(
        config,
        parallel(
            data_parallel_size=8,
            data_parallel_size_local=1,
            _ucm_launch_local_dp_size=8,
            **launch,
        ),
        stores_per_dp=stores,
    )
    assert config["cache_buffer_capacity_gb"] == 128 // stores
    message = cache_config.logger.warning_once.call_args.args[0]
    assert "manually set" in message
    assert "actual local DP count" in message


@pytest.mark.parametrize(
    "local_count,dp_backend,executor_backend,external_lb,expected",
    [
        (8, "mp", "mp", False, 20),
        (2, "mp", "mp", False, 80),
        (8, "mp", "uni", False, 20),
        (8, "ray", "ray", False, 160),
        (8, "mp", "ray", False, 160),
        (8, "mp", "external_launcher", False, 160),
        (8, "mp", "mp", True, 160),
    ],
)
def test_dense_capacity_captures_local_count_for_managed_mp_only(
    local_count, dp_backend, executor_backend, external_lb, expected
):
    patch = load_cpu_module(
        "ucm/integration/vllm/patch/dense_dp_capacity_patch.py",
        patch_or_inject=setattr,
        when_imported=lambda _: lambda func: func,
    )

    class ParallelConfig:
        data_parallel_size_local = local_count
        data_parallel_rank = 3
        data_parallel_backend = dp_backend
        distributed_executor_backend = executor_backend
        data_parallel_external_lb = external_lb

        def reconfigure_for_independent_dp_rank(self):
            self.data_parallel_size_local = 1
            self.data_parallel_rank = 0

    patch.patch_independent_dp_reconfiguration(NS(ParallelConfig=ParallelConfig))
    parallel_config = ParallelConfig()
    parallel_config.reconfigure_for_independent_dp_rank()
    assert parallel_config.data_parallel_size_local == 1
    assert parallel_config.data_parallel_rank == 0
    assert getattr(parallel_config, "_ucm_launch_local_dp_size", None) == (
        local_count if expected < 160 else None
    )
    config = {"cache_buffer_capacity_gb": 160}
    cache_config.configure_cache_capacity(config, parallel_config)
    assert config["cache_buffer_capacity_gb"] == expected


@pytest.mark.parametrize(
    "is_moe,local_count,launch,expected_count",
    [
        (False, 8, {}, 8),
        (False, 1, {}, None),
        (True, 8, {}, None),
        (False, 8, {"data_parallel_backend": "ray"}, None),
        (False, 8, {"distributed_executor_backend": "ray"}, None),
        (False, 8, {"data_parallel_external_lb": True}, None),
        (False, 8, {"distributed_executor_backend": "external_launcher"}, None),
    ],
)
@pytest.mark.parametrize("legacy_signature", [False, True])
def test_dense_capacity_captured_before_engine_process_start(
    is_moe, local_count, launch, expected_count, legacy_signature
):
    patch = load_cpu_module(
        "ucm/integration/vllm/patch/dense_dp_capacity_patch.py",
        patch_or_inject=setattr,
        when_imported=lambda _: lambda func: func,
    )

    class LegacyManager:
        def __init__(self, target_fn, local_engine_count, vllm_config):
            self.spawn_config = pickle.dumps(vllm_config)

    class Manager:
        def __init__(self, local_engine_count, vllm_config):
            self.spawn_config = pickle.dumps(vllm_config)

    manager_type = LegacyManager if legacy_signature else Manager
    patch.patch_mp_engine_launch(NS(CoreEngineProcManager=manager_type))
    options = dict(
        data_parallel_backend="mp",
        distributed_executor_backend="mp",
        data_parallel_external_lb=False,
        data_parallel_size_local=local_count,
    )
    config = NS(
        parallel_config=NS(**(options | launch)), model_config=NS(is_moe=is_moe)
    )
    if legacy_signature:
        manager = manager_type(None, local_count, config)
    else:
        manager = manager_type(local_engine_count=local_count, vllm_config=config)

    worker = pickle.loads(manager.spawn_config).parallel_config
    assert getattr(worker, "_ucm_launch_local_dp_size", None) == expected_count
    if expected_count is not None:
        worker.data_parallel_size_local = 1
        capacity = {"cache_buffer_capacity_gb": 160}
        cache_config.configure_cache_capacity(capacity, worker)
        assert capacity["cache_buffer_capacity_gb"] == 20


def test_dense_capacity_captures_default_local_engine_count():
    patch = load_cpu_module(
        "ucm/integration/vllm/patch/dense_dp_capacity_patch.py",
        patch_or_inject=setattr,
        when_imported=lambda _: lambda func: func,
    )

    class Manager:
        def __init__(self, vllm_config, *, local_engine_count=8):
            self.launch_count = local_engine_count
            self.parallel = pickle.loads(pickle.dumps(vllm_config.parallel_config))

    patch.patch_mp_engine_launch(NS(CoreEngineProcManager=Manager))
    parallel_config = NS(
        data_parallel_backend="mp",
        distributed_executor_backend="mp",
        data_parallel_external_lb=False,
    )
    config = NS(parallel_config=parallel_config, model_config=NS(is_moe=False))
    manager = Manager(vllm_config=config)

    assert manager.parallel._ucm_launch_local_dp_size == manager.launch_count == 8


@pytest.mark.parametrize(
    "role,dp_index,owner",
    [("scheduler", 0, True), ("scheduler", 3, False), ("worker", 0, False)],
)
def test_posix_gc_owner_uses_original_dp_index(role, dp_index, owner):
    path = ROOT / "ucm/integration/vllm/ucm_connector.py"
    method = next(
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "_gc_owner"
    )
    namespace = {
        "KVConnectorRole": NS(SCHEDULER="scheduler"),
        "cache_dp_index": cache_config.cache_dp_index,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    connector = NS(
        _role=role,
        _vllm_config=NS(
            parallel_config=NS(data_parallel_rank=0, data_parallel_index=dp_index)
        ),
    )
    assert namespace["_gc_owner"].fget(connector) is owner

    path = ROOT / "ucm/integration/vllm/hma_connector.py"
    method = next(
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "_base_store_config"
    )
    namespace.update(copy=copy, Optional=Optional)
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    hma = type(
        "HMAConnector",
        (),
        {
            "_gc_owner": namespace["_gc_owner"],
            "_base_store_config": namespace["_base_store_config"],
        },
    )()
    hma.__dict__.update(
        vars(connector),
        connector_configs=[
            {"ucm_connector_name": "UcmPipelineStore", "ucm_connector_config": {}}
        ],
        is_mla=False,
        unique_id="test",
        _namespace_storage_backends=Mock(),
    )
    for store in ("fa", "wa"):
        _, _, config = hma._base_store_config(store)
        assert config["posix_gc_enable"] is owner


@pytest.mark.parametrize("dp_size", [0, -1])
def test_invalid_local_dp_size_is_rejected(dp_size):
    with pytest.raises(ValueError, match="Invalid Cache capacity partition"):
        cache_config.configure_cache_capacity(
            {"cache_buffer_capacity_gb": 128},
            parallel(data_parallel_size_local=dp_size),
        )


def test_tiny_capacity_does_not_round_to_zero_and_activate_cpp_default():
    with pytest.raises(ValueError, match="set at least 4GB"):
        cache_config.configure_cache_capacity(
            {"cache_buffer_capacity_gb": 2},
            parallel(data_parallel_size_local=2),
            stores_per_dp=2,
        )


@pytest.mark.parametrize(
    "hma,capacity,dp_size,expected",
    [
        (False, 128, 2, 64),
        (False, None, 2, 80),
        (False, 0, 2, 80),
        (True, 128, 2, 32),
        (True, None, 8, 10),
        (True, 160, 8, 10),
        (True, 0, 8, 10),
    ],
)
@pytest.mark.parametrize("shared", [False, True])
def test_connector_capacity_hooks_divide_dp_and_fawa_once(
    hma, capacity, dp_size, expected, shared
):
    relative = "hma_connector.py" if hma else "ucm_connector.py"
    path = ROOT / "ucm/integration/vllm" / relative
    source = ast.parse(path.read_text(encoding="utf-8"))
    method = next(
        node
        for node in ast.walk(source)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_set_default_shm_buffer_capacity"
    )
    namespace = {
        "Any": object,
        "configure_cache_capacity": cache_config.configure_cache_capacity,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    connector = NS(
        _vllm_config=NS(parallel_config=parallel(data_parallel_size_local=dp_size))
    )
    config = {"share_buffer_enable": shared}
    if capacity is not None:
        config["cache_buffer_capacity_gb"] = capacity
    namespace[method.name](connector, config)
    assert config["cache_buffer_capacity_gb"] == expected


@pytest.mark.parametrize("world,local,count", [(8, 8, 8), (16, 8, 8), (8, 16, 8)])
def test_cache_domain_counts_only_local_workers(world, local, count):
    assert (
        cache_config.cache_rank_count(
            parallel(world_size=world, local_world_size=local)
        )
        == count
    )


def test_affinity_and_device_id_work_without_parallel_geometry():
    config = {}
    cache_config.configure_cache_numa(config, NS(get_numa_node=lambda _: 6), 5)
    assert config == {"cache_detected_numa_node": 6, "cache_fallback_numa_rank": 5}


def test_disabled_numa_binding_skips_device_probe():
    config = {"cache_numa_binding_enable": False}
    device = Mock()

    cache_config.configure_cache_numa(config, device, 0)

    device.get_numa_node.assert_not_called()
    assert config == {"cache_numa_binding_enable": False}


@pytest.fixture
def npu_device(monkeypatch):
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = NS(visible_device_id_to_physical_device_id=Mock())
    ascend_utils = ModuleType("vllm_ascend.utils")
    ascend_utils.AscendDeviceType = NS(A5="A5")
    ascend_utils.get_ascend_device_type = Mock(return_value="A5")
    torch = ModuleType("torch")
    torch.device = object
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ModuleType("vllm_ascend"))
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", ascend_utils)
    device_module = load_cpu_module("ucm/integration/vllm/device.py")
    return device_module.NpuDevice(), platforms.current_platform, ascend_utils


def test_950dt_numa_uses_topo_affinity_for_all_eight_npus(npu_device):
    device, platform, _ = npu_device
    cpu_affinities = ["288-383"] * 2 + ["96-191"] * 4 + ["288-383"] * 2
    topo = "    NPU0 NPU1 NIC0 NIC1 CPU Affinity\n" + "\n".join(
        f"NPU{i}  X UB NA NA  {cpus}" for i, cpus in enumerate(cpu_affinities)
    )
    cpu_nodes = "\n".join(f"{cpu},{cpu // 96}" for cpu in range(384))
    commands = {
        ("npu-smi", "info", "-t", "topo"): topo,
        ("lscpu", "-p=CPU,NODE"): cpu_nodes,
    }
    device._execute_command = Mock(side_effect=lambda argv: commands[tuple(argv)])

    # Each worker sees one device at ordinal 0. Topo rows use host NPU IDs.
    for npu_id, expected in enumerate([3, 3, 1, 1, 1, 1, 3, 3]):
        platform.visible_device_id_to_physical_device_id.return_value = npu_id
        config = {}
        cache_config.configure_cache_numa(config, device, 0)
        assert config["cache_detected_numa_node"] == expected

    assert {
        tuple(call.args[0]) for call in device._execute_command.call_args_list
    } == set(commands)


@pytest.mark.parametrize(
    "affinity,expected",
    [("96, 97-98", 1), ("96,288", None), ("96,99", None), ("NA", None)],
)
def test_950dt_numa_uses_visible_device_map_if_conversion_fails(
    npu_device, monkeypatch, affinity, expected
):
    device, platform, _ = npu_device
    platform.visible_device_id_to_physical_device_id.side_effect = RuntimeError(
        "CANN unavailable"
    )
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7,2")
    topo = f"NPU0 NPU7 CPU Affinity\nNPU7 UB X {affinity}\n"
    commands = {
        ("npu-smi", "info", "-t", "topo"): topo,
        ("lscpu", "-p=CPU,NODE"): "# CPU,NODE\n96,1\n97,1\n98,1\n288,3\n",
    }
    device._execute_command = Mock(side_effect=lambda argv: commands[tuple(argv)])

    assert device.get_numa_node(0) == expected


def test_non_a5_numa_keeps_pci_probe(npu_device, monkeypatch):
    device, _, ascend_utils = npu_device
    ascend_utils.get_ascend_device_type.return_value = "A2"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    device_map = {7: NS(numa_id=2)}
    device._get_device_map_info = Mock(return_value=device_map)
    device._get_pcie_info = Mock()
    device._get_numa_info = Mock()
    device._execute_command = Mock()

    assert device.get_numa_node(0) == 2

    device._get_pcie_info.assert_called_once_with(device_map)
    device._get_numa_info.assert_called_once_with(device_map)
    device._execute_command.assert_not_called()


@pytest.mark.parametrize("affinity", [None, 6])
@pytest.mark.parametrize(
    "available_nodes", [[0, 1, 2, 3], [1, 3, 5, 7], [0, 1, 2, 3, 4, 5, 6, 7]]
)
def test_round_robin_numa_spreads_sixteen_devices_across_all_nodes(
    affinity, available_nodes
):
    selected_nodes = []
    for device_id in range(16):
        config = {}
        cache_config.configure_cache_numa(
            config, NS(get_numa_node=lambda _: affinity), device_id
        )
        assert config.get("cache_detected_numa_node") == affinity
        assert config["cache_fallback_numa_rank"] == device_id
        assert "cache_fallback_numa_rank_count" not in config
        selected_nodes.append(
            available_nodes[config["cache_fallback_numa_rank"] % len(available_nodes)]
        )
    expected_per_node = 16 // len(available_nodes)
    assert all(selected_nodes.count(n) == expected_per_node for n in available_nodes)
    # Adjacent TP2 pairs (e.g. DP8xTP2) always land on distinct NUMA nodes.
    for dp in range(8):
        assert selected_nodes[2 * dp] != selected_nodes[2 * dp + 1]


def test_numa_fallback_resolves_physical_device_id_when_platform_exposes_it(
    monkeypatch,
):
    fake_platform = NS(
        visible_device_id_to_physical_device_id=lambda ordinal: ordinal + 6
    )
    vllm_mod = ModuleType("vllm")
    platforms_mod = ModuleType("vllm.platforms")
    platforms_mod.current_platform = fake_platform
    vllm_mod.platforms = platforms_mod
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms_mod)

    config = {}
    cache_config.configure_cache_numa(config, NS(get_numa_node=lambda _: None), 1)
    assert config == {"cache_fallback_numa_rank": 7}


@pytest.mark.parametrize("affinity", [None, 6])
def test_invalid_device_id_warns_and_clears_fallback_rank(affinity):
    config = {"cache_fallback_numa_rank": 4}

    cache_config.configure_cache_numa(config, NS(get_numa_node=lambda _: affinity), -1)

    assert config == (
        {} if affinity is None else {"cache_detected_numa_node": affinity}
    )
    cache_config.logger.warning.assert_called_once()


@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("local_dp_size", [1, 2])
@pytest.mark.parametrize("dp_index", [0, 1])
def test_ec_store_configures_capacity_and_local_geometry(
    worker, local_dp_size, dp_index
):
    path = ROOT / "ucm/integration/vllm/ucm_ec_connector.py"
    method = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "create_ucm_ec_store"
    )
    roles = NS(WORKER="worker", SCHEDULER="scheduler")
    device = NS(get_numa_node=lambda _: 6)
    factory = Mock(side_effect=lambda _name, config: config)
    namespace = {
        "Any": object,
        "VllmConfig": object,
        "EncoderCacheLayout": object,
        "UcmKVStoreBaseV1": object,
        "ECConnectorRole": roles,
        "UcmConnectorFactoryV1": NS(create_connector=factory),
        "cache_dp_index": cache_config.cache_dp_index,
        "cache_rank_count": cache_config.cache_rank_count,
        "configure_cache_capacity": cache_config.configure_cache_capacity,
        "configure_cache_numa": cache_config.configure_cache_numa,
        "create_device": lambda: device,
        "_get_store_io_sizes": lambda shard, block: (shard, block),
        "_get_store_gc_block_size": lambda _pipeline, _sizes, _shard, block: block,
        "logger": Mock(),
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    config = namespace[method.name](
        vllm_config=NS(
            parallel_config=parallel(
                local_world_size=4,
                data_parallel_rank=0,
                data_parallel_index=dp_index,
                data_parallel_size_local=local_dp_size,
            )
        ),
        role=roles.WORKER if worker else roles.SCHEDULER,
        layout=NS(chunk_bytes=4096),
        ec_config={
            "ucm_connector_name": "UcmPipelineStore",
            "ucm_connector_config": {},
            "encoder_cache_config": {"store_unique_id": "engine.ec.dp0"},
        },
        device_id=5 if worker else -1,
    )
    assert config["cache_buffer_capacity_gb"] == 160 // local_dp_size
    assert config["local_rank_size"] == 4
    gc_owner = not worker and dp_index == 0
    assert config["posix_gc_enable"] is gc_owner
    assert config["unique_id"] == "engine.ec.dp0"
    assert config.get("block_size") == (4096 if worker or gc_owner else None)
    if worker:
        assert config["cache_detected_numa_node"] == 6
        assert config["tensor_size_list"] == [4096]
    else:
        assert "cache_detected_numa_node" not in config
    factory.assert_called_once()


@pytest.mark.parametrize("size", [1, 4, 8, 16])
@pytest.mark.parametrize("start,length", [(0, 0), (0, 512), (3, 2), (7, 79), (16, 1)])
def test_mla_dump_absolute_ownership_and_complete_coverage(size, start, length):
    cls = connector_type()
    selected = []
    keys = list(range(start, start + length))
    blocks = list(range(1000, 1000 + length))
    for rank in range(size):
        connector = cls()
        connector.tp_size, connector.tp_rank, connector.is_mla = size, rank, True
        rows, addresses = connector._get_rank_dump_blocks(
            NS(dump_block_ids=(keys, blocks), dump_block_start=start)
        )
        assert all(key % size == rank for key in rows)
        assert all(
            address == 1000 + key - start for key, address in zip(rows, addresses)
        )
        selected.extend(rows)
    assert sorted(selected) == keys


def test_gqa_keeps_rank_specific_records_instead_of_tp_striping():
    connector = connector_type()()
    connector.is_mla, connector.tp_rank, connector.tp_size = False, 7, 8
    assert connector._get_rank_dump_blocks(
        NS(dump_block_ids=([b"a", b"b"], [4, 5]))
    ) == ([b"a", b"b"], [4, 5])


def test_mla_owner_is_stable_across_replay_chunks():
    connector = connector_type()()
    connector.tp_size, connector.tp_rank = 8, 3
    complete = list(range(78))[connector._get_mla_dump_slice(0)]
    chunked = []
    for start, end in [(0, 7), (7, 31), (31, 78)]:
        chunked.extend(list(range(start, end))[connector._get_mla_dump_slice(start)])
    assert chunked == complete


def test_wa_tail_blocks_follow_whole_key_rows():
    import numpy as np

    connector = connector_type()()
    connector.tp_size, connector.tp_rank = 4, 2
    key_slice = connector._get_mla_dump_slice(3)
    rows = np.arange(8 * 3).reshape(-1, 3)[key_slice]
    assert rows.tolist() == [[9, 10, 11], [21, 22, 23]]
