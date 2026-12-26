"""Check exported byte offsets against real CPU tensor views and file bytes."""

import ast
import copy
import ctypes
import importlib.util
import json
import math
import os
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "ucm/integration/vllm/kv_cache_metadata.py"
spec = importlib.util.spec_from_file_location("kv_metadata_under_test", MODULE)
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)
CHECKER = ROOT / "toolkit/ucm_toolkit/tools/kv_cache_check/checker.py"
checker_spec = importlib.util.spec_from_file_location("kv_checker_under_test", CHECKER)
checker = importlib.util.module_from_spec(checker_spec)
checker_spec.loader.exec_module(checker)


@pytest.fixture
def hma():
    path = ROOT / "ucm/integration/vllm/hma_connector.py"
    tree = ast.parse(path.read_text())
    connector = next(
        node for node in tree.body if getattr(node, "name", None) == "UCMFAWAConnector"
    )
    nodes = [
        node
        for node in tree.body
        if getattr(node, "name", None)
        in ("KVCacheGroupLayout", "select_transfer_views")
    ]
    nodes += [
        node
        for node in connector.body
        if getattr(node, "name", None) in ("_store_tensor_size_list", "_create_store")
    ]
    namespace = {
        "torch": torch,
        "np": np,
        "math": math,
        "os": os,
        "Optional": Optional,
        "Sequence": Sequence,
        "Tuple": tuple,
        "extract_layer_index": lambda name: int(name.split(".")[2]),
        "logger": Mock(),
        "export_kv_cache_metadata": metadata.export_kv_cache_metadata,
        "UcmKVStoreBaseV1": object,
    }
    exec(  # noqa: S102
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace
    )
    return NS(**namespace)


def connector_for(
    hma, caches, *, whole_page=None, tail_tokens=8, tail_blocks=1, label="FA"
):
    specs = {
        name: NS(
            dtype=(value[0] if isinstance(value, tuple) else value).dtype, block_size=8
        )
        for name, value in caches.items()
    }
    group = NS(layer_names=list(caches), kv_cache_spec=NS(kv_cache_specs=specs))
    selected = {
        name: tensor
        for name, tensor in caches.items()
        if whole_page is None or name in whole_page
    }
    layout = hma.KVCacheGroupLayout(
        selected,
        is_ascend_layout=True,
        expected_block_size=8,
        whole_page_sizes_by_layer=whole_page,
    )
    connector = NS(
        launch_config={},
        kv_caches=caches,
        group_layouts={0: layout},
        group_metas={
            0: NS(token_block_size=8, tail_tokens=tail_tokens, tail_blocks=tail_blocks)
        },
        _kv_cache_config=NS(kv_cache_groups=[group]),
        fa_group_ids=[0] if label == "FA" else [],
        window_group_ids=[0] if label == "WA" else [],
        hash_block_size=8,
        file_size={label: 4096},
        engine_id="engine",
        request_hasher=NS(meta_bytes=b"deepseek:v41:layout=packed"),
        transient_group_ids={1},
        _vllm_config=NS(
            model_config=NS(model="deepseek", dtype=torch.bfloat16),
            cache_config=NS(cache_dtype="auto"),
            attention_config=NS(indexer_kv_dtype="int8"),
            parallel_config=NS(rank=0, data_parallel_rank=0, tensor_parallel_size=1),
        ),
    )
    sizes = hma._store_tensor_size_list(
        connector,
        connector.group_layouts,
        connector.fa_group_ids if label == "FA" else connector.window_group_ids,
    )
    config = {
        "tensor_size_list": sizes,
        "store_pipeline": "Cache|Posix",
        "storage_backends": [],
        "block_size": 4096,
        "shard_size": 4096,
    }
    return connector, config


def record(tmp_path, data, payload, padding=0xFF):
    path = tmp_path / ("b" * 32)
    store = data["store"]
    size = store.get("block_size_bytes", store.get("record_size_bytes"))
    path.write_bytes(payload + bytes([padding]) * (size - len(payload)))
    return path


def test_v4_mixed_dtypes_follow_real_store_order(hma, tmp_path):
    main = torch.ones((2, 8, 1, 2), dtype=torch.bfloat16)
    main[0, 3, 0, 1] = float("nan")
    key = torch.full((2, 8, 1, 2), -1, dtype=torch.int8)
    scale = torch.ones((2, 8, 1, 1), dtype=torch.float16)
    scale[0, 5] = float("inf")
    caches = {"model.layers.0.attn": main, "model.layers.0.indexer": (key, scale)}
    connector, config = connector_for(hma, caches)
    data = metadata.build_fawa_metadata(connector, "FA", config)
    payload = b"".join(
        ctypes.string_at(int(ptr), size)
        for ptr, size in zip(
            connector.group_layouts[0].base_ptrs, config["tensor_size_list"]
        )
    )
    result = checker.inspect_file(data, record(tmp_path, data, payload))
    assert result["status"] == "nan_found"
    assert (result["nan_count"], result["inf_count"], result["integer_bytes"]) == (
        1,
        1,
        16,
    )
    assert result["issues"][0]["first_nan_byte"] == 14
    assert result["issues"][1]["first_inf_byte"] == 58
    assert result["opaque_bytes"] == 0
    assert result["padding_bytes"] == 4096 - len(payload)
    assert [segment["size_bytes"] for segment in data["segments"]] == config[
        "tensor_size_list"
    ]


def test_v41_owner_page_includes_indexer_scale_and_ignores_padding(hma, tmp_path):
    raw = torch.full((2 * 4096 + 16,), 0xFF, dtype=torch.uint8)
    main = torch.as_strided(
        raw.view(torch.bfloat16), (2, 8, 1, 2), (2048, 2, 2, 1), storage_offset=8
    )
    key = torch.as_strided(
        raw.view(torch.int8), (2, 8, 1, 2), (4096, 2, 2, 1), storage_offset=48
    )
    scale = torch.as_strided(
        raw.view(torch.float16), (2, 8, 1, 1), (2048, 1, 1, 1), storage_offset=32
    )
    main.fill_(1)
    key.fill_(-1)
    scale.fill_(1)
    scale[0, 4] = float("nan")
    caches = {
        "model.layers.0.long_kv_cache": main,
        "model.layers.0.indexer.k_cache": (key, scale),
    }
    connector, config = connector_for(
        hma, caches, whole_page={"model.layers.0.long_kv_cache": 4096}
    )
    data = metadata.build_fawa_metadata(connector, "FA", config)
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(main.data_ptr(), 4096))
    )
    assert config["tensor_size_list"] == [4096]
    assert result["nan_count"] == 1
    assert result["issues"][0]["first_nan_byte"] == 56
    assert result["issues"][0]["name"].endswith("indexer.k_cache")
    assert result["checked_float_bytes"] == 48
    assert result["integer_bytes"] == 16
    assert result["padding_bytes"] == 4032
    assert result["opaque_bytes"] == 0


def test_full_alias_retains_typed_value_and_scale_regions(hma, tmp_path):
    raw = torch.zeros((2 * 32,), dtype=torch.uint8)
    key = torch.as_strided(raw.view(torch.int8), (2, 8, 1, 2), (32, 2, 2, 1))
    scale = torch.as_strided(
        raw.view(torch.float16), (2, 8, 1, 1), (16, 1, 1, 1), storage_offset=8
    )
    full = raw.view(2, 8, 1, 4)
    scale[0, 2] = float("nan")
    connector, config = connector_for(
        hma, {"model.layers.0.indexer": (key, scale, full)}
    )
    data = metadata.build_fawa_metadata(connector, "FA", config)
    assert config["tensor_size_list"] == [32]
    result = checker.inspect_file(
        data, record(tmp_path, data, bytes(raw[:32].tolist()))
    )
    assert result["nan_count"] == 1
    assert [
        issue["first_nan_byte"] for issue in result["issues"] if issue["nan_count"]
    ] == [20]
    assert result["all_zero_regions"] == 1
    assert result["opaque_bytes"] == 0


def test_wa_partial_tail_and_repeated_blocks(hma, tmp_path):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.float32)
    tensor[0, 0] = float("nan")
    tensor[0, 6] = float("nan")
    connector, config = connector_for(
        hma, {"model.layers.0.state": tensor}, tail_tokens=4, label="WA"
    )
    data = metadata.build_fawa_metadata(connector, "WA", config)
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(tensor.data_ptr() + 16, 16))
    )
    assert result["nan_count"] == 1
    assert result["issues"][0]["first_nan_byte"] == 8
    connector, config = connector_for(
        hma, {"model.layers.0.state": tensor}, tail_tokens=16, tail_blocks=2, label="WA"
    )
    data = metadata.build_fawa_metadata(connector, "WA", config)
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(tensor.data_ptr(), 64))
    )
    assert [s["file_offset_bytes"] for s in data["segments"]] == [0, 32]
    assert result["nan_count"] == 2


def test_opaque_packed_bytes_do_not_report_a_clean_file(hma, tmp_path):
    tensor = torch.full((2, 8, 1, 4), 255, dtype=torch.uint8)
    connector, config = connector_for(hma, {"model.layers.0.packed": tensor})
    data = metadata.build_fawa_metadata(connector, "FA", config)
    result = checker.inspect_file(data, record(tmp_path, data, bytes([255]) * 32))
    assert result["status"] == "incomplete"
    assert (
        result["nan_count"],
        result["opaque_bytes"],
        result["checked_float_bytes"],
    ) == (0, 32, 0)


def test_size_errors_and_metadata_integrity(hma, tmp_path):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    data = metadata.build_fawa_metadata(connector, "FA", config)
    path = tmp_path / "truncated-key"
    path.write_bytes(b"\x00")
    assert checker.inspect_file(data, path)["status"] == "invalid_size"
    path = record(tmp_path, data, b"\x00" * 16)
    bad = copy.deepcopy(data)
    bad["segments"][0]["regions"][0]["size_bytes"] += 2
    with pytest.raises(ValueError):
        checker.inspect_file(bad, path)
    config["store_pipeline"] = "Cache|Compress|Posix"
    with pytest.raises(ValueError, match="uncompressed"):
        checker.inspect_file(
            metadata.build_fawa_metadata(connector, "FA", config), path
        )
    with pytest.raises(ValueError, match="completed"):
        checker.inspect_file(data, tmp_path / "key.tmp")


def test_atomic_export_is_readable_by_toolkit(hma, tmp_path, monkeypatch):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
    config["storage_backends"] = [str(root) for root in roots]
    path, other = metadata.export_kv_cache_metadata(connector, "FA", config)
    assert path.parent == roots[0] / ".ucm_kv_metadata"
    assert other.parent == roots[1] / ".ucm_kv_metadata"
    assert path.read_bytes() == other.read_bytes()
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    payload = ctypes.string_at(tensor.data_ptr(), 16)
    binary = record(tmp_path, data, payload)
    assert checker.inspect_file(data, binary)["status"] == "no_nan_in_typed_regions"
    binary.write_bytes(struct.pack("<H", 0x7FC0) + binary.read_bytes()[2:])
    assert checker.inspect_file(data, binary)["nan_count"] == 1
    assert metadata.export_kv_cache_metadata(connector, "FA", config) == [path, other]
    assert list(path.parent.iterdir()) == [path]

    replace = os.replace

    def fail_first_backend(src, target):
        if target == path:
            raise PermissionError("first backend is not writable")
        replace(src, target)

    monkeypatch.setattr(metadata.os, "replace", fail_first_backend)
    connector.engine_id = "restarted"
    assert metadata.export_kv_cache_metadata(connector, "FA", config) == [other]
    assert json.loads(path.read_text())["runtime"]["engine_id"] == "engine"
    assert json.loads(other.read_text())["runtime"]["engine_id"] == "restarted"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("label", ["FA", "WA", "UCMDirect", "HLA"])
def test_disabled_export_skips_layout_and_io(hma, tmp_path, monkeypatch, label):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    connector.launch_config["enable_kv_cache_metadata"] = False
    config["storage_backends"] = [str(tmp_path)]
    unexpected = Mock()
    monkeypatch.setattr(metadata, "build_fawa_metadata", unexpected)
    monkeypatch.setattr(metadata, "build_layout_metadata", unexpected)
    monkeypatch.setattr(metadata, "_write_backend_metadata", unexpected)

    assert metadata.export_kv_cache_metadata(connector, label, config) == []
    unexpected.assert_not_called()
    assert not (tmp_path / ".ucm_kv_metadata").exists()


@pytest.mark.parametrize("label", ["FA", "WA", "UCMDirect", "HLA"])
def test_only_one_worker_per_pipeline_stage_exports(hma, tmp_path, monkeypatch, label):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(
        hma, {"model.layers.0.attn": tensor}, label="WA" if label == "WA" else "FA"
    )
    config["storage_backends"] = [str(tmp_path)]
    connector.blocks_per_chunk = 1
    layout = NS(
        tensor_size_list=config["tensor_size_list"],
        use_layerwise=False,
        base_ptrs=np.asarray([tensor.data_ptr()]),
        block_stride_lists=np.asarray([16]),
    )
    connector.launch_config["enable_kv_cache_metadata"] = True
    parallel = connector._vllm_config.parallel_config
    parallel.tensor_parallel_size = 2
    parallel.prefill_context_parallel_size = 2
    parallel.pipeline_parallel_size = 2
    tp_group = NS(rank_in_group=0)
    pcp_group = NS(rank_in_group=0)
    pp_group = NS(rank_in_group=0)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        NS(
            get_tp_group=lambda: tp_group,
            get_pcp_group=lambda: pcp_group,
            get_pp_group=lambda: pp_group,
        ),
    )

    for dp_rank, pp_rank, pcp_rank, tp_rank in product(range(2), repeat=4):
        parallel.data_parallel_rank = dp_rank
        parallel.rank = (pp_rank * 2 + pcp_rank) * 2 + tp_rank
        tp_group.rank_in_group = tp_rank
        pcp_group.rank_in_group = pcp_rank
        pp_group.rank_in_group = pp_rank
        paths = metadata.export_kv_cache_metadata(connector, label, config, layout)
        assert len(paths) == int(dp_rank == tp_rank == pcp_rank == 0)

    files = sorted((tmp_path / ".ucm_kv_metadata").iterdir())
    assert len(files) == 2
    runtimes = [json.loads(path.read_text())["runtime"] for path in files]
    assert {(item["dp_rank"], item["pp_rank"], item["rank"]) for item in runtimes} == {
        (0, 0, 0),
        (0, 1, 4),
    }


@pytest.mark.parametrize(
    "role,pipeline,build_error,expected_exports",
    [
        ("worker", "Cache|Posix", False, 1),
        ("worker", "Posix", False, 1),
        ("scheduler", "Cache|Posix", False, 0),
        ("worker", "Cache|Empty", False, 0),
        ("worker", "Cache|Posix", True, 0),
    ],
)
def test_store_startup_exports_metadata_by_default(
    hma, tmp_path, monkeypatch, role, pipeline, build_error, expected_exports
):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    backend = tmp_path / "fawa_fa"
    backend.mkdir()
    config["storage_backends"] = [str(backend)]
    config["store_pipeline"] = pipeline
    connector._role = role
    connector._gc_owner = False
    connector._base_store_config = lambda _: ("UcmPipelineStore", None, dict(config))
    connector._get_world_size = lambda: 1
    connector._configure_numa_placement = lambda _: None
    connector._validate_cache_capacity = lambda *_: None
    connector._store_gpu_buffers = lambda _: ([], [])
    connector._publish_block_size = lambda *_args, **_kwargs: None
    connector._summarize_store_config = lambda value: value
    connector.device_id = 0
    connector.is_v41_layout = True
    created = object()
    hma._create_store.__globals__.update(
        KVConnectorRole=NS(WORKER="worker"),
        configure_cache_capacity=lambda *_args, **_kwargs: None,
        UcmConnectorFactoryV1=NS(create_connector=lambda *_: created),
        round_up=lambda n, a: (n + a - 1) // a * a,
        _get_store_gc_block_size=lambda _, _sizes, _shard, block: block,
    )
    monkeypatch.setattr(metadata, "logger", hma.logger)
    if build_error:
        monkeypatch.setattr(
            metadata,
            "build_fawa_metadata",
            Mock(side_effect=RuntimeError("layout error")),
        )
    assert (
        hma._create_store(connector, "FA", "fa", config["tensor_size_list"]) is created
    )
    files = list((backend / ".ucm_kv_metadata").glob("*.json"))
    assert len(files) == expected_exports
    if build_error:
        hma.logger.warning.assert_called_once_with(
            "Failed to export %s KV cache metadata: %s",
            "FA",
            metadata.build_fawa_metadata.side_effect,
        )
    if expected_exports:
        assert (
            json.loads(files[0].read_text())["segments"][0]["regions"][0]["dtype"]
            == "torch.bfloat16"
        )


def test_packed_float8_views_are_opaque_even_with_a_float_dtype(hma, tmp_path):
    tensor = torch.zeros((2, 8, 1, 4), dtype=torch.float8_e4m3fn)
    connector, config = connector_for(hma, {"model.layers.0.packed": tensor})
    spec = connector._kv_cache_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs[
        "model.layers.0.packed"
    ]
    spec.model_version = "deepseek_v4"
    data = metadata.build_fawa_metadata(connector, "FA", config)
    assert (
        checker.inspect_file(data, record(tmp_path, data, b"\x01" + bytes(31)))[
            "status"
        ]
        == "incomplete"
    )


def test_all_zero_typed_region_includes_signed_zero_and_ignores_padding(hma, tmp_path):
    tensor = torch.tensor([-0.0, 0.0] * 4, dtype=torch.bfloat16).view(1, 8, 1, 1)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    data = metadata.build_fawa_metadata(connector, "FA", config)
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(tensor.data_ptr(), 16))
    )
    assert result["status"] == "all_zero_found"
    assert result["all_zero_regions"] == 1
    assert result["issues"][0]["all_zero"] is True
    assert result["issues"][0]["file_offset_bytes"] == 0


def test_all_zero_opaque_payload_ignores_trailing_padding(hma, tmp_path):
    tensor = torch.empty((2, 8, 1, 4), dtype=torch.uint8)
    connector, config = connector_for(hma, {"model.layers.0.packed": tensor})
    data = metadata.build_fawa_metadata(connector, "FA", config)
    result = checker.inspect_file(data, record(tmp_path, data, bytes(32)))
    assert result["status"] == "all_zero_found"
    assert result["all_zero_payload"] is True
    assert result["all_zero_regions"] == 0
    assert result["opaque_bytes"] == 32


def test_hla_export_is_for_layout_inspection_only(hma, tmp_path):
    tensor = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    config["storage_backends"] = [str(tmp_path)]
    layout = NS(tensor_size_list=config["tensor_size_list"], use_layerwise=True)
    (metadata_path,) = metadata.export_kv_cache_metadata(
        connector, "HLA", config, layout
    )
    data = json.loads(metadata_path.read_text())
    assert data["store"]["label"] == "HLA"
    assert data["segments"][0]["regions"] == []
    with pytest.raises(ValueError, match="HLA metadata does not map block keys"):
        checker.inspect_file(data, record(tmp_path, data, bytes(16)))


@pytest.mark.parametrize("layerwise", [False, True])
def test_ucm_checks_all_shards_and_chunks(hma, tmp_path, layerwise):
    first_kv = torch.ones((2, 8, 1, 1), dtype=torch.bfloat16)
    first_scale = torch.full((2, 8, 1, 1), 2, dtype=torch.float16)
    second_kv = torch.full((2, 8, 1, 1), 3, dtype=torch.float32)
    cache = {
        "model.layers.0.kv": (first_kv, first_scale),
        "model.layers.1.kv": second_kv,
    }
    connector, config = connector_for(hma, cache)
    connector.blocks_per_chunk = 2
    first_kv[0, 7] = float("nan")
    first_scale[1] = -0.0
    second_kv[1, 1] = float("-inf")
    rows = (
        [[first_kv, first_scale, None], [second_kv]]
        if layerwise
        else [[first_kv, first_scale, second_kv]]
    )
    sizes = [16, 16, 0] if layerwise else [16, 16, 32]
    if layerwise:
        # Full rows have equal shard widths. Add one reserved slot in each
        # row so this also covers null columns and distinct shard offsets.
        rows[1].extend([None, None])
    ptrs = [
        [tensor.data_ptr() if tensor is not None else 0 for tensor in row]
        for row in rows
    ]
    strides = [
        [
            tensor.stride(0) * tensor.element_size() if tensor is not None else 0
            for tensor in row
        ]
        for row in rows
    ]
    layout = NS(
        tensor_size_list=[16, 16, 16] if layerwise else sizes,
        use_layerwise=layerwise,
        base_ptrs=np.array(ptrs),
        block_stride_lists=np.array(strides),
    )
    if layerwise:
        # Split the 32-byte second-layer page into two physical columns.
        layout.base_ptrs[1, 1] = second_kv.data_ptr() + 16
        layout.block_stride_lists[1, 1] = 32
    config.update(
        tensor_size_list=layout.tensor_size_list * connector.blocks_per_chunk,
        shard_size=4096,
        block_size=4096 * len(rows),
        storage_backends=[str(tmp_path)],
    )
    (metadata_path,) = metadata.export_kv_cache_metadata(
        connector, "UCMDirect", config, layout
    )
    data = json.loads(metadata_path.read_text())
    assert data["store"]["record_size_bytes"] == config["block_size"]

    # Write the exact pointer/column order used by Store, one aligned shard
    # per layer in layerwise mode and one flat shard in direct mode.
    payload = bytearray()
    for ptr_row, stride_row in zip(layout.base_ptrs, layout.block_stride_lists):
        shard = b"".join(
            (
                ctypes.string_at(int(ptr) + int(stride) * chunk, size)
                if ptr
                else bytes(size)
            )
            for chunk in range(connector.blocks_per_chunk)
            for ptr, stride, size in zip(ptr_row, stride_row, layout.tensor_size_list)
        )
        payload.extend(shard)
        payload.extend(bytes(config["shard_size"] - len(shard)))
    result = checker.inspect_file(data, record(tmp_path, data, payload))

    assert (result["nan_count"], result["inf_count"], result["all_zero_regions"]) == (
        1,
        1,
        1,
    )
    assert result["opaque_bytes"] == 0
    expected_scale_offset = 64 if layerwise else 80
    expected_inf_offset = 4096 + 48 + 4 if layerwise else 64 + 32 + 4
    assert [
        (issue["first_nan_byte"], issue["first_inf_byte"], issue["all_zero"])
        for issue in result["issues"]
    ] == [(14, None, False), (None, None, True), (None, expected_inf_offset, False)]
    assert result["issues"][1]["file_offset_bytes"] == expected_scale_offset
    assert result["issues"][2]["shard_index"] == int(layerwise)
    assert result["issues"][2]["name"] == "model.layers.1.kv"


def test_ucm_decodes_replicated_indexer_pages(hma, tmp_path):
    tensor = torch.ones((4, 8, 1, 1), dtype=torch.bfloat16)
    tensor[1, 2] = float("nan")
    connector, config = connector_for(hma, {"model.layers.0.indexer": tensor})
    connector.blocks_per_chunk = 1
    connector._vllm_config.parallel_config.decode_context_parallel_size = 2
    layout = NS(
        tensor_size_list=[32],
        use_layerwise=False,
        base_ptrs=np.array([tensor.data_ptr()]),
        block_stride_lists=np.array([32]),
    )
    config["tensor_size_list"] = layout.tensor_size_list
    data = metadata.build_layout_metadata(connector, "UCMDirect", config, layout)
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(tensor.data_ptr(), 32))
    )
    assert result["checked_float_bytes"] == 32
    assert result["nan_count"] == 1
    assert result["issues"][0]["first_nan_byte"] == 20


@pytest.mark.parametrize("layerwise", [False, True])
def test_ucm_uses_native_layout_addresses_and_component_order(hma, tmp_path, layerwise):
    path = ROOT / "ucm/integration/vllm/ucm_connector.py"
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if getattr(node, "name", None)
        in ("KVCacheTensorInfo", "KVCacheLayout", "_get_store_io_sizes")
    ]
    namespace = {
        "dataclass": dataclass,
        "extract_layer_index": lambda name: int(name.split(".")[2]),
        "List": list,
        "logger": Mock(),
        "math": math,
        "np": np,
        "torch": torch,
    }
    exec(  # noqa: S102
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace
    )
    first = torch.ones((2, 3, 4, 1, 2), dtype=torch.bfloat16)
    second = torch.ones((2, 3, 4, 1, 2), dtype=torch.float16)
    first[0, 1, 0, 0, 1] = float("nan")
    second[1, 1].zero_()
    caches = {"model.layers.0.attn": first, "model.layers.1.attn": second}
    connector, config = connector_for(hma, caches)
    connector.blocks_per_chunk = 1
    vllm_config = connector._vllm_config
    vllm_config.parallel_config.pipeline_parallel_size = 1
    vllm_config.model_config.hf_text_config = NS(num_hidden_layers=2)
    connector._kv_cache_config.num_blocks = 3
    layout = namespace["KVCacheLayout"](
        caches, {"use_layerwise": layerwise}, vllm_config, connector._kv_cache_config
    )
    config["tensor_size_list"] = layout.tensor_size_list
    config["shard_size"], config["block_size"] = namespace["_get_store_io_sizes"](
        layout.shard_size, layout.block_size
    )
    data = metadata.build_layout_metadata(connector, "UCMDirect", config, layout)
    pointers = layout.extract_block_addrs([1], layer_first=layerwise)
    payload = bytearray()
    for row in pointers.reshape(-1, len(layout.tensor_size_list)):
        shard = b"".join(
            ctypes.string_at(int(ptr), size)
            for ptr, size in zip(row, layout.tensor_size_list)
        )
        payload.extend(shard)
        payload.extend(bytes(config["shard_size"] - len(shard)))
    result = checker.inspect_file(data, record(tmp_path, data, payload))
    assert result["opaque_bytes"] == 0
    assert result["nan_count"] == 1
    assert result["all_zero_regions"] == 1
    first_issue, second_issue = result["issues"]
    assert first_issue["first_nan_byte"] == 2
    assert first_issue["component"] == "0.0"
    assert second_issue["component"] == "0.1"
    zero_offset = 4096 + 16 if layerwise else 48
    assert second_issue["file_offset_bytes"] == zero_offset
    assert second_issue["shard_index"] == int(layerwise)


def test_ucm_checks_both_parts_of_a_block_first_kv_page(hma, tmp_path):
    tensor = torch.ones((2, 2, 4, 1, 2), dtype=torch.bfloat16)
    tensor[0, 1].zero_()
    connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
    connector.blocks_per_chunk = 1
    config["tensor_size_list"] = [32]
    layout = NS(
        tensor_size_list=[32],
        use_layerwise=False,
        base_ptrs=np.array([tensor.data_ptr()]),
        block_stride_lists=np.array([32]),
    )
    data = metadata.build_layout_metadata(
        connector, "UCMDirect", config, layout, split_kv_first=False
    )
    result = checker.inspect_file(
        data, record(tmp_path, data, ctypes.string_at(tensor.data_ptr(), 32))
    )
    assert result["opaque_bytes"] == 0
    assert result["all_zero_regions"] == 1
    assert result["issues"][0]["component"] == "0.1"
    assert result["issues"][0]["file_offset_bytes"] == 16


def test_metadata_digest_tracks_namespace_and_layout_not_process_addresses(hma):
    def build(dtype, namespace, stage=None):
        tensor = torch.empty((2, 8, 1, 1), dtype=dtype)
        connector, config = connector_for(hma, {"model.layers.0.attn": tensor})
        connector.request_hasher.meta_bytes = namespace
        connector.engine_id = str(tensor.data_ptr())
        if stage:
            connector._stage_hasher = NS(meta_bytes=stage)
        data = metadata.build_fawa_metadata(connector, "FA", config)
        view = data["groups"][0]["registered_views"][0]
        assert "address" not in view and "storage_id" not in view
        assert "source_address_block_zero" not in data["segments"][0]
        return data["identity"]["digest"]

    first = build(torch.bfloat16, b"v41:584")
    assert first == build(torch.bfloat16, b"v41:584")
    assert first != build(torch.bfloat16, b"v41:528")
    assert first != build(torch.float16, b"v41:584")
    assert first != build(torch.bfloat16, b"v41:584", b"pp:1")


def test_opaque_fawa_page_preserves_payload_holes(hma, tmp_path):
    name = "model.layers.0.attn"
    raw = torch.full((2, 4096), 0xFF, dtype=torch.uint8)
    tensor = torch.as_strided(raw, (2, 8, 1, 2), (4096, 4, 2, 1))
    tensor.zero_()
    connector, config = connector_for(hma, {name: tensor}, whole_page={name: 4096})
    data = metadata.build_fawa_metadata(connector, "FA", config)
    path = record(tmp_path, data, raw[0].numpy().tobytes())
    assert checker.inspect_file(data, path)["status"] == "all_zero_found"
    data["segments"][0].pop("payload_ranges")
    assert checker.inspect_file(data, path)["status"] == "incomplete"
