"""CPU tests for ASU TP key selection and store configuration. Run with --noconftest."""

from __future__ import annotations

import ast
import copy
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "ucm/integration/vllm/ucm_connector.py"
DIRECT = "UCMDirectConnector"
LAYERWISE = "UCMLayerWiseConnector"


def connector(name, *methods):
    """Run complete connector methods without importing vLLM or device libraries."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
    classes = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name in (DIRECT, LAYERWISE)
    ]
    for cls in classes:
        cls.body = [
            n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods
        ] or [ast.copy_location(ast.Pass(), cls)]
    ns = dict(
        copy=copy,
        defaultdict=defaultdict,
        KVConnectorBase_V1=NS,
        Config=lambda cfg: cfg,
        get_world_group=lambda: NS(local_rank=0),
        get_current_device_id=lambda: 0,
        get_ucm_worker_torch_device=Mock(),
        UCMWorkerMetadata=NS,
        RankConsistencyManager=Mock(),
        KVConnectorRole=NS(WORKER="worker", SCHEDULER="scheduler"),
        UcmConnectorFactoryV1=NS(create_connector=lambda name, config, path: config),
        _get_store_io_sizes=lambda shard, block: (shard, block),
        _get_store_gc_block_size=Mock(),
        logger=Mock(),
        time=time,
        ucmmetrics=Mock(),
        UCMConnectorMetadata=NS,
        PendingDumpTask=NS,
        build_kv_hash_meta=lambda config, rank: f"base:{rank}",
        RequestHasher=lambda meta: NS(seed=meta),
    )
    module = ast.Module(body=classes, type_ignores=[])
    exec(compile(module, str(SOURCE), "exec"), ns)
    cls = ns[name]
    return cls.__new__(cls)


@pytest.mark.parametrize("name", [DIRECT, LAYERWISE])
@pytest.mark.parametrize("shared", [False, True])
def test_worker_load_and_dump_keys(name, shared):
    obj = connector(
        name, "start_load_kv", "wait_for_save", "save_kv_layer", "_get_rank_dump_blocks"
    )
    obj.tp_rank, obj.tp_size = 1, 2
    obj._share_tp_key = shared
    obj.is_mla = obj._skip_null_vllm_blocks = False
    obj.request_hasher = Mock(side_effect=lambda key: b"1" + key)
    req = NS(
        load_block_ids=([b"a"], [1]), dump_block_ids=([b"b"], [2]), load_async=False
    )
    obj._connector_metadata = NS(request_meta={"r": req})
    obj._get_connector_metadata = lambda: obj._connector_metadata
    obj.kv_cache_layout = MagicMock()
    obj._pending_dump_tasks = []
    if name == DIRECT:
        obj._rank_consistency = Mock()
        obj.store = Mock()
        obj.block_data_size = 2048
        obj._async_dump_req_ids = set()
        obj._poll_pending_dump_tasks = Mock()
        obj._get_event_handle = lambda: 0
        obj.start_load_kv(None)
        obj.wait_for_save()
        loaded = obj._rank_consistency.submit_load.call_args.args[2]
        dumped = obj._rank_consistency.submit_dump.call_args.args[2]
    else:
        obj.first_layer_id = 0
        obj.layer_name_to_id = {"layer": 0}
        obj.request_data = []
        obj._dumped_layer_ids = set()
        obj._submit_request_load_tasks_for_layer = Mock()
        obj._submit_layerwise_dump_task = Mock()
        obj.start_load_kv(None)
        obj.save_kv_layer("layer", None, None)
        loaded = obj.request_data[0][2]
        dumped = obj._submit_layerwise_dump_task.call_args.args[1]
    assert loaded == ([b"a"] if shared else [b"1a"])
    assert dumped == ([b"b"] if shared else [b"1b"])
    assert obj.request_hasher.call_count == (0 if shared else 2)


def gqa(name=DIRECT):
    obj = connector(
        name,
        "_should_share_tp_key",
        "_is_gqa",
        "__init__",
        "_consistency_manager_enabled",
        "_make_other_rank_hashers",
        "_create_store",
    )
    obj.tp_size, obj.tp_rank = 2, 3
    obj.is_mla = obj.use_compress = False
    obj.launch_config = {}
    obj._vllm_config = NS(
        cache_config=NS(cache_dtype="auto", block_size=16),
        parallel_config=NS(
            rank=3,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=NS(
            is_deepseek_mla=False,
            get_num_layers=lambda parallel: 2,
            get_num_kv_heads=lambda parallel: 1,
            get_head_size=lambda: 128,
            dtype=NS(itemsize=2),
            hf_config=NS(),
            get_total_num_kv_heads=lambda: 2,
            hf_text_config=NS(num_attention_heads=16),
        ),
    )
    config = dict(store_pipeline="ASU", kv_ns_ids="3", asu_ids=[1])
    obj.connector_configs = [
        dict(ucm_connector_name="UcmPipelineStore", ucm_connector_config=config)
    ]
    obj._vllm_config.kv_transfer_config = NS(
        engine_id="test", get_config=lambda: {"ucm_connectors": obj.connector_configs}
    )
    obj._bind_request_block_hasher = Mock()
    obj._defer_scheduler_store = True
    return obj, config


@pytest.mark.parametrize("name", [DIRECT, LAYERWISE])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_shared_keys(name, dp_size):
    obj, _ = gqa(name)
    obj._vllm_config.parallel_config.data_parallel_size = dp_size
    obj.__init__(obj._vllm_config, "scheduler")
    assert obj._seed == "base:0"
    assert obj._other_rank_hashers == []


def test_legacy_keys():
    obj, config = gqa()
    config["store_pipeline"] = "Cache|Posix"
    obj.__init__(obj._vllm_config, "scheduler")
    assert obj._seed == "base:0"
    assert [h.seed for h in obj._other_rank_hashers] == ["base:1"]
    obj.__init__(obj._vllm_config, "worker")
    assert obj.request_hasher.seed == "base:1"


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("role", ["scheduler", "worker"])
def test_private_store_config(shared, role):
    obj, config = gqa()
    original = copy.deepcopy(config)
    obj._share_tp_key = shared
    obj._role = role
    obj.tp_rank = 3
    obj._gc_owner = False
    obj.unique_id = "test"
    obj._get_world_size = lambda: 2
    obj._configure_numa_placement = Mock()
    obj._set_default_shm_buffer_capacity = Mock()
    obj._publish_block_size = Mock()
    obj.blocks_per_chunk = 1
    obj.device_id = 1
    layout = MagicMock(tensor_size_list=[1024], shard_size=1024, block_size=2048)
    store = obj._create_store(layout if role == "worker" else None)
    assert config == original
    assert store["kv_ns_ids"] == "3"
    if shared and role == "worker":
        assert store["tp_size"] == 2
        assert store["tp_rank"] == 1
    else:
        assert "tp_size" not in store and "tp_rank" not in store


@pytest.mark.parametrize(
    "module_path,pipeline", [(None, "Cache|Posix"), ("custom", "ASU")]
)
def test_other_stores_do_not_receive_asu_tp_config(module_path, pipeline):
    obj, config = gqa()
    config["store_pipeline"] = pipeline
    obj.connector_configs[0]["ucm_connector_module_path"] = module_path
    obj._share_tp_key = obj._should_share_tp_key(config)
    assert not obj._share_tp_key
    obj._role = "scheduler"
    obj._gc_owner = False
    obj.unique_id = "test"
    obj._get_world_size = lambda: 2
    obj._configure_numa_placement = Mock()
    obj._set_default_shm_buffer_capacity = Mock()
    store = obj._create_store(None)
    assert "tp_size" not in store and "tp_rank" not in store


@pytest.mark.parametrize("heads", [1, 16])
def test_fallback_mqa_and_mha(heads):
    obj, config = gqa()
    obj._vllm_config.model_config.get_total_num_kv_heads = lambda: heads
    assert not obj._should_share_tp_key(config)


@pytest.mark.parametrize("options", [dict(tp_size=1), dict(is_mla=True)])
def test_fallback_unsupported_mode(options):
    obj, config = gqa()
    vars(obj).update(options)
    assert not obj._should_share_tp_key(config)


def test_asu_target_config():
    obj, config = gqa()
    assert obj._should_share_tp_key(dict(config, asu_ids=[1, 2]))
    config.pop("asu_ids")
    assert obj._should_share_tp_key(dict(config, asu_config_path="external"))
    config.update(asu_backend="nids", asu_nids_main_config_path="main")
    assert obj._should_share_tp_key(config)
    assert obj._should_share_tp_key(dict(config, asu_config_path="external"))


def test_fallback_custom_connector():
    obj, config = gqa()
    obj.__class__ = type("Other", (type(obj),), {})
    assert not obj._should_share_tp_key(config)
