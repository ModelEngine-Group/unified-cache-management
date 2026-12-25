"""CPU-only coverage of Cache2 geometry and absolute MLA dump ownership."""

import ast
import copy
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any, Optional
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


slot_module = load_cpu_module("ucm/integration/cache_slots.py")
cache_config = load_cpu_module(
    "ucm/integration/vllm/cache_config.py",
    get_cache_device_family=lambda: "unknown",
    GIB=slot_module.GIB,
    CacheSlots=slot_module.CacheSlots,
    SlotBounds=slot_module.SlotBounds,
    ceil_div=slot_module.ceil_div,
)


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
    config = {"local_rank_size": 8, "cache_rank_capacity_gb": 8}
    device = Mock()
    device.get_numa_node.return_value = 3
    cache_config.configure_cache_capacity(config)
    cache_config.configure_cache_numa(config, device, 0)
    assert config == {
        "cache_buffer_capacity_gb": 64,
        "local_rank_size": 8,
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
                "rank": 0,
                "data_parallel_rank": 0,
                "data_parallel_rank_local": 0,
                "data_parallel_size_local": 1,
            },
            **kwargs,
        )
    )


def vllm_config(*, is_moe=True, **parallel_kwargs):
    return NS(
        parallel_config=parallel(**parallel_kwargs), model_config=NS(is_moe=is_moe)
    )


@pytest.mark.parametrize(
    "family,ranks,capacity",
    [
        ("A2", 8, 160),
        ("A3", 16, 160),
        ("A5", 8, 320),
        ("CUDA", 8, 240),
        ("unknown", 4, 80),
    ],
)
@pytest.mark.parametrize("explicit_none", [False, True])
def test_cache_capacity_uses_device_default_and_warns_on_old_key(
    family, ranks, capacity, explicit_none, monkeypatch
):
    monkeypatch.setattr(cache_config, "get_cache_device_family", lambda: family)
    config = {"local_rank_size": ranks, "cache_buffer_capacity_gb": "obsolete"}
    if explicit_none:
        config["cache_rank_capacity_gb"] = None

    cache_config.configure_cache_capacity(config)

    assert config["cache_buffer_capacity_gb"] == capacity
    assert "cache_rank_capacity_gb" not in config
    cache_config.logger.warning_once.assert_called_once()
    fmt, *args = cache_config.logger.warning_once.call_args.args
    warning = fmt % tuple(args)
    assert "cache_buffer_capacity_gb" in warning
    assert "cache_rank_capacity_gb" in warning
    assert (
        f"({capacity // ranks}GiB(default)" in warning
        or f"using {capacity // ranks}GiB(default)" in warning
    )

    cache_config.logger.warning_once.reset_mock()
    clean_config = {"local_rank_size": ranks}
    cache_config.configure_cache_capacity(clean_config)
    assert clean_config["cache_buffer_capacity_gb"] == capacity
    cache_config.logger.warning_once.assert_not_called()


@pytest.fixture(scope="module")
def slot_connector():
    def methods(file, cls_name, names):
        path = ROOT / "ucm/integration/vllm" / file
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if getattr(n, "name", "") == cls_name)
        selected = [n for n in cls.body if getattr(n, "name", "") in names]
        namespace = dict(
            Any=Any,
            Optional=Optional,
            CacheSlots=slot_module.CacheSlots,
            ceil_div=slot_module.ceil_div,
            validate_cache_slots=cache_config.validate_cache_slots,
            logger=cache_config.logger,
            block_size_from_kv_cache_spec=lambda spec, _: spec.block_size,
        )
        exec(
            compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        return {name: namespace[name] for name in names}

    direct = methods(
        "ucm_connector.py",
        "UCMDirectConnector",
        {"_cache_slots", "_validate_cache_capacity", "get_block_size"},
    )
    hla = methods(
        "hla_connector.py", "UCMHybridLinearAttentionConnector", {"_cache_slots"}
    )
    direct["hla_slots"] = hla["_cache_slots"]
    return type("SlotConnector", (), direct)


@pytest.mark.parametrize(
    "capacity,step,warning,suggested",
    [
        (10, 8192, "single Load", 23),
        (20, 8192, "single Load", 23),
        (23, 8192, "8 Dump steps", 24),
        (24, 8192, None, None),
        (24, 16384, "8 Dump steps", 26),
        (30, 16384, None, None),
        (20, None, "single Load", 23),
        (23, None, None, None),
    ],
)
def test_minimax_slot_thresholds(slot_connector, capacity, step, warning, suggested):
    worker = slot_connector()
    worker.is_mla = worker._is_kv_consumer = False
    worker.block_size, worker.blocks_per_chunk = 128, 1
    worker._vllm_config = NS(
        model_config=NS(max_model_len=1048576),
        scheduler_config=NS(max_num_batched_tokens=step),
    )
    config = dict(
        store_pipeline="Cache|Posix",
        device_id=0,
        local_rank_size=8,
        cache_rank_capacity_gb=capacity,
        shard_size=2949120,
        block_size=2949120,
    )
    prefix = cache_config.configure_cache_capacity(config)
    worker._validate_cache_capacity("UcmPipelineStore", config, None, prefix)
    hint = config["cache_registration_hint"]
    assert "longest Load=23 GiB/rank" in hint
    if step is None:
        assert "recommended" not in hint
    else:
        target = 26 if step == 16384 else 24
        assert f"recommended minimum (Load + 8 Dump steps)={target} GiB/rank" in hint
    cache_config.logger.info.assert_called_once()
    fmt, *args = cache_config.logger.info.call_args.args
    assert fmt % tuple(args) == (
        f"Cache capacity: platform=unknown per_rank={capacity}GiB(configured) "
        f"local_ranks=8 store=KV capacity={capacity * 8}GiB "
        f"slots_per_rank={capacity * (1 << 30) // 2949120} slots_for_max_len_request=8192"
    )
    if warning is None:
        cache_config.logger.warning_once.assert_not_called()
    else:
        cache_config.logger.warning_once.assert_called_once()
        fmt, *args = cache_config.logger.warning_once.call_args.args
        message = fmt % tuple(args)
        assert warning in message
        if warning == "single Load":
            assert "8192" in message and "max_model_len=1048576" in message
            assert message.endswith(hint)
            assert f"longest Load={suggested} GiB/rank" in message
        else:
            assert f"cache_rank_capacity_gb={suggested} GiB" in message


def test_slot_a5_registration_hint_is_a_minimum_not_a_new_default(monkeypatch):
    monkeypatch.setattr(cache_config, "get_cache_device_family", lambda: "A5")
    config = dict(
        store_pipeline="Cache|Posix",
        local_rank_size=8,
        shard_size=65536,
        block_size=65536,
    )
    cache_config.configure_cache_capacity(config)
    cache_config.validate_cache_slots(
        config,
        cache_config.CacheSlots(1024, 64),
        store="KV",
        max_model_len=131072,
        step_tokens=8192,
    )
    assert config["cache_buffer_capacity_gb"] == 8 * 40
    assert (
        "recommended minimum (Load + 8 Dump steps)=1 GiB/rank"
        in config["cache_registration_hint"]
    )


def test_slot_layerwise_warning_distinguishes_load_from_write_headroom():
    config = dict(
        store_pipeline="Cache|Posix",
        local_rank_size=1,
        cache_buffer_capacity_gb=3,
        shard_size=1 << 20,
        block_size=64 << 20,
    )
    cache_config.validate_cache_slots(
        config,
        slot_module.CacheSlots(4096, 32),
        store="KV",
        max_model_len=524288,
        step_tokens=4096,
    )
    cache_config.logger.warning_once.assert_called_once()
    fmt, *args = cache_config.logger.warning_once.call_args.args
    message = fmt % tuple(args)
    assert "4096 for a single Load" in message
    assert "longest Load=4 GiB/rank" in message
    assert "recommended minimum (Load + 8 Dump steps)=20 GiB/rank" in message


@pytest.mark.parametrize("pipeline", ["Cache", "Cache|Empty", "Cache|Posix"])
def test_slot_physical_floor_is_independent_of_context(pipeline):
    config = dict(
        store_pipeline=pipeline,
        local_rank_size=4,
        cache_buffer_capacity_gb=4,
        shard_size=1 << 20,
        block_size=1 << 20,
        cache_load_exclusive_buffer_number=4093,
    )
    slots = slot_module.CacheSlots(8192, 64)
    kwargs = dict(store="KV", max_model_len=1048576, step_tokens=8192)
    with pytest.raises(ValueError, match="min_slots_per_rank=1025.*at least 2 GiB"):
        cache_config.validate_cache_slots(config, slots, **kwargs)
    config["cache_load_exclusive_buffer_number"] = 4092
    available, bounds = cache_config.validate_cache_slots(config, slots, **kwargs)
    assert available == bounds.minimum == 1024
    fields = bounds.log_fields(available)
    assert "min_slots_per_rank=1024" in fields
    assert ("slots_for_max_len_request=8192" in fields) is (pipeline == "Cache|Posix")
    assert cache_config.logger.warning_once.called is (pipeline == "Cache|Posix")
    assert ("cache_registration_hint" in config) is (pipeline == "Cache|Posix")


@pytest.mark.parametrize("store,load,target", [("FA", 5, 7), ("WA", 6, 8)])
def test_slot_registration_hint_uses_unsplit_rank_budget(store, load, target):
    config = dict(
        store_pipeline="Cache|Posix",
        local_rank_size=4,
        cache_buffer_capacity_gb=32,
        shard_size=1 << 20,
        block_size=1 << 20,
    )
    cache_config.validate_cache_slots(
        config,
        slot_module.CacheSlots(3072, 128),
        store=store,
        max_model_len=393216,
        step_tokens=16384,
        split_fa=True,
    )
    hint = config["cache_registration_hint"]
    assert f"{store} only" in hint
    assert f"longest Load={load} GiB/rank" in hint
    assert f"recommended minimum (Load + 8 Dump steps)={target} GiB/rank" in hint


def test_slot_load_sharing_and_state_groups(slot_connector):
    worker = slot_connector()
    worker.is_mla = True
    worker.block_size, worker.blocks_per_chunk, worker.cp_world_size = 128, 1, 1
    assert worker._cache_slots(1048576, 8192, 8, "KV").load == 1024
    assert worker._cache_slots(1048576, 8192, 8, "FA").load == 1024
    assert worker._cache_slots(1048576, 8192, 8, "WA").load == 1
    worker.cp_world_size = 2
    worker.block_size = 256
    assert worker._cache_slots(1048576, 8192, 8, "KV").load == 4096
    worker.blocks_per_chunk = 2
    assert worker._cache_slots(1048577, 8192, 8, "KV").load == 2049

    worker.dcp_world_size = worker.blocks_per_chunk = 1
    worker._vllm_config = NS()
    worker._kv_cache_config = NS(
        kv_cache_groups=[NS(kv_cache_spec=NS(block_size=128))] * 4
    )
    worker._owned_group_ids, worker._state_group_ids = {0, 1, 2}, {2, 3}
    worker.use_layerwise = False
    assert worker.hla_slots(1048576, 8192, 8, "KV").load == 2048
    worker.is_mla = False
    assert worker.hla_slots(1048576, 8192, 8, "KV").load == 16385
    worker.use_layerwise = True
    assert worker.hla_slots(1048576, 8192, 8, "KV").load == 8192


def test_slot_budget_reserve_memory_only_and_layerwise():
    slots = slot_module.CacheSlots(256, 256)
    cfg = {"store_pipeline": "Cache|Posix"}
    assert slots.bounds(cfg, 4) == (1, 256, 2304)
    assert slots.bounds(cfg, 4, 64) == (1, 256, 256 + 2048 * 64)
    cfg["cache_load_exclusive_buffer_number"] = 1025
    assert slots.bounds(cfg, 4).minimum == 258
    for pipeline in ("Cache", "Cache|Empty"):
        assert slots.bounds({"store_pipeline": pipeline}, 4) == (1, 0, 1)


def test_cache_capacity_depends_on_domain_workers():
    config = {"local_rank_size": 2, "cache_rank_capacity_gb": 10}
    cache_config.configure_cache_capacity(config)
    assert config["cache_buffer_capacity_gb"] == 20


@pytest.mark.parametrize("capacity", [True, False, 0, -1, 2.0, "10"])
def test_cache_capacity_rejects_invalid_per_rank_values(capacity):
    config = {"local_rank_size": 4, "cache_rank_capacity_gb": capacity}
    with pytest.raises(ValueError, match="cache_rank_capacity_gb must be an integer"):
        cache_config.configure_cache_capacity(config)


@pytest.mark.parametrize("store", ["FA", "WA"])
def test_fawa_requires_at_least_two_gib_per_rank(store):
    config = {"local_rank_size": 4, "cache_rank_capacity_gb": 1}
    with pytest.raises(ValueError, match=f"integer >= 2 for the {store} store"):
        cache_config.configure_cache_capacity(config, store=store)


@pytest.mark.parametrize("family", ["A2", "A3", "A5", "CUDA", "unknown"])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_ec_capacity_defaults_to_three_gib_on_all_devices(
    family, explicit_none, monkeypatch
):
    monkeypatch.setattr(cache_config, "get_cache_device_family", lambda: family)
    config = {
        "local_rank_size": 4,
        "unique_id": "engine.ec.dp0",
        "device_id": 0,
        "cache_buffer_capacity_gb": 160,
    }
    if explicit_none:
        config["cache_rank_capacity_gb"] = None
    message = cache_config.configure_cache_capacity(config, store="EC")

    assert config["cache_buffer_capacity_gb"] == 12
    assert message == (
        f"Cache capacity: platform={family} per_rank=3GiB(default) "
        "local_ranks=4 store=EC capacity=12GiB"
    )
    cache_config.logger.warning_once.assert_called_once()


@pytest.mark.parametrize("store,capacity", [("KV", 60), ("FA", 32), ("WA", 28)])
def test_cache_capacity_applies_fawa_split_before_multiplying(store, capacity):
    config = {"local_rank_size": 4, "cache_rank_capacity_gb": 15}
    cache_config.configure_cache_capacity(config, store=store)
    assert config["cache_buffer_capacity_gb"] == capacity


@pytest.mark.parametrize(
    "device_id,pipeline,logged",
    [
        (5, "Cache|Posix", True),
        (5, None, True),
        (5, "", True),
        (-1, "Cache|Posix", False),
        (5, "Posix", False),
    ],
)
def test_cache_capacity_logs_worker_identity_and_domain_budget(
    device_id, pipeline, logged
):
    config = {
        "local_rank_size": 4,
        "cache_rank_capacity_gb": 15,
        "unique_id": "engine_pp1",
        "device_id": device_id,
        "store_pipeline": pipeline,
    }
    message = cache_config.configure_cache_capacity(config, store="WA")
    if logged:
        assert message == (
            "Cache capacity: platform=unknown per_rank=15GiB(configured) "
            "local_ranks=4 store=WA capacity=28GiB"
        )
    else:
        assert not message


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
    ascend_utils.get_ascend_device_type = Mock(return_value=NS(name="A5"))
    torch = ModuleType("torch")
    torch.device = object
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ModuleType("vllm_ascend"))
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", ascend_utils)
    device_module = load_cpu_module("ucm/integration/vllm/device.py")
    return device_module.NpuDevice(), platforms.current_platform, ascend_utils


@pytest.mark.parametrize(
    "device_type,is_cuda,ascend_module,family",
    [
        ("npu", False, "vllm_ascend.device.device_config", "A3"),
        ("npu", False, "vllm_ascend.utils", "A5"),
        ("npu", False, None, "unknown"),
        ("cuda", True, None, "CUDA"),
        ("cuda", False, None, "cuda"),
        ("cpu", False, None, "cpu"),
    ],
)
def test_device_family_detection(
    npu_device, monkeypatch, device_type, is_cuda, ascend_module, family
):
    device, platform, _ = npu_device
    platform.device_type = device_type
    platform.is_cuda = lambda: is_cuda
    monkeypatch.delitem(sys.modules, "vllm_ascend.utils")
    if ascend_module:
        module = ModuleType(ascend_module)
        module.get_ascend_device_type = lambda: NS(name=family)
        monkeypatch.setitem(sys.modules, ascend_module, module)
    assert device.get_numa_node.__globals__["get_cache_device_family"]() == family


def test_failed_device_probe_does_not_disable_a5_numa_or_capacity(npu_device):
    device, platform, ascend_utils = npu_device
    platform.device_type = "npu"
    get_family = device.get_numa_node.__globals__["get_cache_device_family"]
    ascend_utils.get_ascend_device_type.side_effect = [
        RuntimeError("device not ready"),
        NS(name="A5"),
        NS(name="A5"),
    ]
    device._get_topo_numa_node = Mock(return_value=3)
    device._get_device_map_info = Mock(return_value=None)

    assert get_family() == "unknown"
    assert device.get_numa_node(0) == 3
    device._get_topo_numa_node.assert_called_once_with(0)
    assert get_family() == "A5"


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
    ascend_utils.get_ascend_device_type.return_value = NS(name="A2")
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
@pytest.mark.parametrize("is_moe,local_dp_size", [(True, 2), (False, 1)])
@pytest.mark.parametrize("dp_index", [0, 1])
@pytest.mark.parametrize(
    "settings,expected", [({}, 12), ({"cache_rank_capacity_gb": 10}, 40)]
)
def test_ec_store_configures_capacity_and_local_geometry(
    worker, is_moe, local_dp_size, dp_index, settings, expected
):
    path = ROOT / "ucm/integration/vllm/ec/store_adapter.py"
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
        "UCMECConfig": type("UCMECConfig", (), {}),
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
        "_scheduler_read_unique_id": lambda prefix: "engine",
        "_worker_generate_unique_id": lambda prefix: "engine",
        "logger": Mock(),
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    config = namespace[method.name](
        vllm_config=vllm_config(
            is_moe=is_moe,
            local_world_size=4,
            data_parallel_rank=0,
            data_parallel_index=dp_index,
            data_parallel_size_local=local_dp_size,
        ),
        role=roles.WORKER if worker else roles.SCHEDULER,
        layout=NS(chunk_bytes=4096),
        ec_config={
            "ucm_connector_name": "UcmPipelineStore",
            "ucm_connector_config": settings,
            "encoder_cache_config": {},
        },
        device_id=5 if worker else -1,
    )
    assert config["cache_buffer_capacity_gb"] == expected
    capacity_logs = [
        call
        for call in namespace["logger"].info.call_args_list
        if call.args[0].startswith("Cache capacity:")
    ]
    assert len(capacity_logs) == int(worker)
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
