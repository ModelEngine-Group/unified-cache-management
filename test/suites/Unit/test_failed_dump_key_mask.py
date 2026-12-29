import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from ucm.integration.vllm.failed_dump_keys import FailedDumpKeySet
from ucm.integration.vllm.rank_consistency import RankConsistencyManager
from ucm.integration.vllm.request_hasher import RequestHasher

ROOT = Path(__file__).resolve().parents[3]
CONNECTOR_PATH = ROOT / "ucm/integration/vllm/ucm_connector.py"
HMA_CONNECTOR_PATH = ROOT / "ucm/integration/vllm/hma_connector.py"
HLA_CONNECTOR_PATH = ROOT / "ucm/integration/vllm/hla_connector.py"


def _load_class_methods(
    class_name: str, method_names: set[str], bases=(), path: Path = CONNECTOR_PATH
):
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    cls.bases = [ast.Name(id=base.__name__, ctx=ast.Load()) for base in bases]
    cls.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    ns = {base.__name__: base for base in bases}
    ns["RequestHasher"] = RequestHasher
    ns["logger"] = Mock()
    ns["ThreadPoolExecutor"] = ThreadPoolExecutor
    ns["UCMWorkerMetadata"] = type("UCMWorkerMetadata", (), {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    loaded = ns[class_name]
    loaded.supports_failed_recving = False
    loaded._worker_metadata_cls = ns["UCMWorkerMetadata"]
    return loaded


def _direct_connector_cls():
    try:
        from ucm.integration.vllm.ucm_connector import UCMDirectConnector

        return UCMDirectConnector
    except ModuleNotFoundError:
        return _load_class_methods(
            "UCMDirectConnector",
            {
                "_expand_dump_keys_for_all_ranks",
                "_begin_step_dump_keys",
                "_prepare_step_dump_keys",
                "_commit_step_dump_keys",
                "_step_dump_key_maps_for_mask",
                "_retire_step_dump_keys",
                "_record_step_dump_keys",
                "_dispatch_dump_keys",
                "_dispatch_has_load",
                "_should_record_step_dump_keys",
                "_expand_recorded_dump_keys",
                "_lookup_one_stage",
                "_lookup_all_stages",
                "_get_lookup_pool",
                "update_connector_output",
                "_mask_failed_dump_keys",
                "_retire_finished_req_id",
                "_clear_load_failure",
                "_resume_range_has_failed_dump_key",
            },
        )


def _cp_connector_cls(direct_cls):
    try:
        from ucm.integration.vllm.ucm_connector import UCMCPConnector

        return UCMCPConnector
    except ModuleNotFoundError:
        return _load_class_methods(
            "UCMCPConnector",
            {"_lookup_one_stage", "_expand_dump_keys_for_all_ranks"},
            bases=(direct_cls,),
        )


def _fawa_connector_cls(direct_cls):
    try:
        from ucm.integration.vllm.hma_connector import UCMFAWAConnector

        return UCMFAWAConnector
    except ModuleNotFoundError:
        return _load_class_methods(
            "UCMFAWAConnector",
            {
                "build_connector_meta",
                "_expand_dump_keys_for_all_ranks",
                "_lookup_external_hit_blocks",
            },
            bases=(direct_cls,),
            path=HMA_CONNECTOR_PATH,
        )


def _hla_connector_cls(direct_cls):
    try:
        from ucm.integration.vllm.hla_connector import UCMHybridLinearAttentionConnector

        return UCMHybridLinearAttentionConnector
    except ModuleNotFoundError:
        return _load_class_methods(
            "UCMHybridLinearAttentionConnector",
            {
                "_stage_ids",
                "_expand_dump_keys_for_all_ranks",
                "_split_hla_dump_keys",
                "_hla_fa_keys_are_shared",
                "_hla_stage_dump_keys",
                "_refresh_hla_state_group_ids",
                "_lookup_all_stages",
            },
            bases=(direct_cls,),
            path=HLA_CONNECTOR_PATH,
        )


UCMDirectConnector = _direct_connector_cls()
UCMCPConnector = _cp_connector_cls(UCMDirectConnector)
UCMFAWAConnector = _fawa_connector_cls(UCMDirectConnector)
UCMHybridLinearAttentionConnector = _hla_connector_cls(UCMDirectConnector)


def make_direct_scheduler(is_mla: bool, tp_size: int):
    connector = UCMDirectConnector.__new__(UCMDirectConnector)
    connector.is_mla = is_mla
    connector.dcp_world_size = 1
    connector.cp_world_size = 1
    connector._other_rank_hashers = (
        []
        if is_mla
        else [RequestHasher(f"rank={rank_id}") for rank_id in range(1, tp_size)]
    )
    connector._step_dump_keys = {}
    connector.use_layerwise = False
    connector.supports_failed_recving = False
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._load_failed_req_ids = set()
    connector._rank_consistency = RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    connector._pinned_dump_batches = {}
    return connector


def make_fawa_scheduler(is_mla: bool, tp_size: int):
    connector = UCMFAWAConnector.__new__(UCMFAWAConnector)
    connector.is_mla = is_mla
    connector.dcp_world_size = 1
    connector._other_rank_hashers = (
        []
        if is_mla
        else [RequestHasher(f"rank={rank_id}") for rank_id in range(1, tp_size)]
    )
    connector._step_dump_keys = {}
    return connector


def make_hla_scheduler(
    is_mla: bool,
    tp_size: int,
    *,
    pp_size: int = 1,
    dcp_world_size: int = 1,
    pcp_world_size: int = 1,
    stage_hashers=None,
):
    connector = UCMHybridLinearAttentionConnector.__new__(
        UCMHybridLinearAttentionConnector
    )
    connector.is_mla = is_mla
    connector.tp_size = tp_size
    connector.pp_size = pp_size
    connector._is_pp = pp_size > 1
    connector.dcp_world_size = dcp_world_size
    connector.pcp_world_size = pcp_world_size
    connector._state_group_ids = {1}
    connector._stage_hashers = stage_hashers or {
        pp_rank: (None if pp_rank == 0 else RequestHasher(f"pp={pp_rank}"))
        for pp_rank in range(pp_size)
    }
    if tp_size > 1:
        connector._other_rank_hashers = [
            RequestHasher(f"rank={rank_id}") for rank_id in range(1, tp_size)
        ]
    elif pcp_world_size > 1:
        connector._other_rank_hashers = [
            RequestHasher(f"pcp={pcp_rank}") for pcp_rank in range(1, pcp_world_size)
        ]
    else:
        connector._other_rank_hashers = []
    if pp_size > 1:
        rank_shards = list(connector._other_rank_hashers)
        for pp_rank in range(1, pp_size):
            stage = connector._stage_hashers[pp_rank]
            connector._other_rank_hashers.append(stage)
            connector._other_rank_hashers.extend(
                lambda block_id, s=stage, r=rank_shard: r(s(block_id))
                for rank_shard in rank_shards
            )
    connector._step_dump_keys = {}
    return connector


def _record_hla_dump_keys(
    connector,
    request_id: str,
    dump_keys: list[bytes],
    dump_full_attn_count: int,
    dump_group_ids: list[int],
) -> None:
    connector._record_step_dump_keys(
        request_id,
        dump_keys,
        dump_full_attn_count,
        dump_group_ids,
    )


def _class_method_source(
    class_name: str, method_name: str, path: Path = CONNECTOR_PATH
) -> str:
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.get_source_segment(source, item) or ""
            return ""
    raise AssertionError(f"{class_name} not found")


def test_add_keeps_first_insert_order_and_ignores_duplicates():
    keys = FailedDumpKeySet(capacity=3)
    keys.add("req-a", [("0", b"a"), ("1", b"b")])
    keys.add("req-b", [("0", b"a"), ("0", b"c")])
    assert b"a" in keys
    assert b"b" in keys
    assert b"c" in keys
    assert len(keys) == 3


def test_fifo_evicts_oldest_key_when_full():
    keys = FailedDumpKeySet(capacity=2)
    keys.add("req-a", [("0", b"a"), ("1", b"b")])
    keys.add("req-b", [("0", b"c")])
    assert b"a" not in keys
    assert b"b" in keys
    assert b"c" in keys


def test_insert_and_evict_logs_are_summarized(caplog):
    keys = FailedDumpKeySet(capacity=2)
    ranked = [("0", bytes([i])) for i in range(10)]
    with caplog.at_level("WARNING"):
        keys.add("req-a", ranked[:2])
        keys.add("req-b", ranked[2:])
    insert_logs = [
        r.message for r in caplog.records if "Recorded failed dump keys" in r.message
    ]
    evict_logs = [
        r.message for r in caplog.records if "Evicted failed dump keys" in r.message
    ]
    assert insert_logs
    assert "total=8" in insert_logs[-1]
    assert insert_logs[-1].count("key=") <= 8
    assert evict_logs
    assert "count=" in evict_logs[-1]
    assert "req-a" in evict_logs[-1]
    assert evict_logs[-1].count("key=") <= 8


def test_valid_prefix_truncates_at_first_masked_key():
    keys = FailedDumpKeySet(capacity=8)
    keys.add("req-a", [("0", b"b")])
    assert keys.valid_prefix([b"a", b"b", b"c"]) == [b"a"]


def test_lookup_filters_failed_dump_keys_when_consistency_disabled():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("0", b"b")])
    manager.bind_failed_dump_keys(failed)
    store = Mock()
    store.lookup_on_prefix.return_value = 0
    hit = manager.lookup_on_prefix(store, [b"a", b"b", b"c"])
    store.lookup_on_prefix.assert_called_once_with([b"a"])
    assert hit == 0


def test_lookup_on_prefix_returns_miss_when_first_key_is_masked():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("0", b"a")])
    manager.bind_failed_dump_keys(failed)
    store = Mock()
    assert manager.lookup_on_prefix(store, [b"a", b"b"]) == -1
    store.lookup_on_prefix.assert_not_called()


def test_lookup_on_reverse_skips_masked_key_when_consistency_disabled():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("0", b"b7")])
    manager.bind_failed_dump_keys(failed)
    store = Mock()
    store.lookup_on_reverse.side_effect = [1, 0]
    assert manager.lookup_on_reverse(store, [b"b6", b"b7"]) == 0
    assert store.lookup_on_reverse.call_args_list[0].args[0] == [b"b6", b"b7"]
    assert store.lookup_on_reverse.call_args_list[1].args[0] == [b"b6"]


def test_lookup_all_hides_masked_keys_when_consistency_disabled():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("shared", b"state")])
    manager.bind_failed_dump_keys(failed)
    store = Mock()
    store.lookup.return_value = [True, True]
    assert manager.lookup_all(store, [b"ok", b"state"]) == [True, False]


def test_failed_dump_filter_runs_before_consistency_tracker():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=True)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("0", b"b")])
    manager.bind_failed_dump_keys(failed)
    manager._tracker.mark_missing({b"c"})
    store = Mock()
    store.lookup_on_prefix.return_value = 0
    hit = manager.lookup_on_prefix(store, [b"a", b"b", b"c"])
    store.lookup_on_prefix.assert_called_once_with([b"a"])
    assert hit == 0


def test_dump_success_does_not_unmask_failed_dump_keys():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=True)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("req-a", [("0", b"b")])
    manager.bind_failed_dump_keys(failed)
    manager._tracker.mark_missing({b"b"})
    manager._tracker.clear_dumped({b"b"})
    store = Mock()
    store.lookup_on_prefix.return_value = 0
    hit = manager.lookup_on_prefix(store, [b"a", b"b"])
    store.lookup_on_prefix.assert_called_once_with([b"a"])
    assert hit == 0
    store.lookup.return_value = [True]
    assert manager.lookup_all(store, [b"b"]) == [False]


def test_unbound_worker_manager_does_not_filter_failed_dump_keys():
    manager = RankConsistencyManager(is_scheduler=False, use_consistency_manager=False)
    store = Mock()
    store.lookup_on_prefix.return_value = 2
    hit = manager.lookup_on_prefix(store, [b"a", b"b", b"c"])
    store.lookup_on_prefix.assert_called_once_with([b"a", b"b", b"c"])
    assert hit == 2


def _direct_connector_init_source() -> str:
    source = CONNECTOR_PATH.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UCMDirectConnector":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return ast.get_source_segment(source, item) or ""
    raise AssertionError("UCMDirectConnector.__init__ not found")


def test_scheduler_connector_binds_failed_dump_keys_after_manager_create():
    init_src = _direct_connector_init_source()
    manager_at = init_src.find("self._rank_consistency = RankConsistencyManager(")
    bind_at = init_src.find("self._rank_consistency.bind_failed_dump_keys(")
    create_at = init_src.find("self._failed_dump_keys = FailedDumpKeySet()")
    assert manager_at != -1
    assert create_at != -1
    assert bind_at != -1
    assert manager_at < create_at < bind_at
    bind_block = init_src[manager_at:bind_at]
    assert "if role == KVConnectorRole.SCHEDULER:" in bind_block
    assert "from ucm.integration.vllm.failed_dump_keys import FailedDumpKeySet" in (
        CONNECTOR_PATH.read_text(encoding="utf-8-sig")
    )


def test_gqa_expands_rank0_and_other_rank_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    rank0 = b"r0-key"
    rank1 = connector._other_rank_hashers[0](rank0)
    expanded = connector._expand_dump_keys_for_all_ranks([rank0])
    assert expanded == [("0", rank0)]
    assert rank1 not in {key for _, key in expanded}


def test_cp_expands_other_rank_lookup_keys():
    connector = UCMCPConnector.__new__(UCMCPConnector)
    connector.is_mla = False
    connector.cp_world_size = 1
    connector._other_rank_hashers = [RequestHasher("rank=1")]
    rank0 = b"r0-key"
    rank1 = connector._other_rank_hashers[0](rank0)
    expanded = connector._expand_dump_keys_for_all_ranks([rank0])
    assert ("0", rank0) in expanded
    assert ("1", rank1) in expanded


def test_mla_records_shared_dump_keys_once():
    connector = make_direct_scheduler(is_mla=True, tp_size=2)
    expanded = connector._expand_dump_keys_for_all_ranks([b"shared-key"])
    assert expanded == [("shared", b"shared-key")]


def test_dcp_records_scheduler_shard_keys_without_rehash():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector.dcp_world_size = 2
    shard_keys = [b"dcp-shard-0", b"dcp-shard-1"]
    rank1 = connector._other_rank_hashers[0]
    expanded = connector._expand_dump_keys_for_all_ranks(shard_keys)
    expanded_keys = {key for _, key in expanded}
    assert expanded == [("0", shard_keys[0]), ("0", shard_keys[1])]
    assert rank1(shard_keys[0]) not in expanded_keys
    assert rank1(shard_keys[1]) not in expanded_keys
    wrong = RequestHasher("dcp_rank=1")
    assert wrong(shard_keys[0]) not in expanded_keys
    assert wrong(shard_keys[1]) not in expanded_keys


def test_mla_dcp_records_already_expanded_shard_keys():
    connector = make_direct_scheduler(is_mla=True, tp_size=2)
    connector.cp_world_size = 2
    expanded = connector._expand_dump_keys_for_all_ranks([b"shard-0", b"shard-1"])
    assert expanded == [("0", b"shard-0"), ("0", b"shard-1")]


def test_cp_mla_dcp_uses_cp_world_size_for_shard_labels():
    connector = make_direct_scheduler(is_mla=True, tp_size=2)
    connector.dcp_world_size = 1
    connector.cp_world_size = 2
    expanded = connector._expand_dump_keys_for_all_ranks([b"shard-0", b"shard-1"])
    assert expanded == [("0", b"shard-0"), ("0", b"shard-1")]


def test_record_step_dump_keys_stores_expanded_rank_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    rank0 = b"r0-key"
    connector._record_step_dump_keys("req-a", [rank0])
    assert connector._step_dump_keys["req-a"]["dump_keys"] == [rank0]
    assert connector._expand_recorded_dump_keys(
        connector._step_dump_keys["req-a"]
    ) == connector._expand_dump_keys_for_all_ranks([rank0])


def test_record_keeps_raw_dump_keys_until_mask():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    step_id = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"r0-key"])
    assert step_id == 1
    assert connector._step_dump_keys["req-a"]["dump_keys"] == [b"r0-key"]


def test_decode_dump_without_load_is_not_recorded():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._begin_step_dump_keys()
    dispatch = NS(load_block_ids=([], []), dump_block_ids=([b"decode"], [1]))
    if connector._should_record_step_dump_keys("req-a", dispatch):
        connector._record_step_dump_keys("req-a", dispatch.dump_block_ids[0])
    assert "req-a" not in connector._step_dump_keys


def test_load_step_dump_keys_are_recorded():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._begin_step_dump_keys()
    dispatch = NS(load_block_ids=([b"load"], [1]), dump_block_ids=([b"dump"], [2]))
    if connector._should_record_step_dump_keys("req-a", dispatch):
        connector._record_step_dump_keys("req-a", dispatch.dump_block_ids[0])
    assert connector._step_dump_keys["req-a"]["dump_keys"] == [b"dump"]


def test_direct_record_helper_keeps_only_load_step_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    step_id = connector._begin_step_dump_keys()
    load_dispatch = NS(
        load_block_ids=([b"l0"], [1]),
        dump_block_ids=([b"d0"], [2]),
    )
    decode_dispatch = NS(
        load_block_ids=([], []),
        dump_block_ids=([b"d1"], [3]),
    )
    for req_id, dispatch in (
        ("load-req", load_dispatch),
        ("decode-req", decode_dispatch),
    ):
        if connector._should_record_step_dump_keys(req_id, dispatch):
            connector._record_step_dump_keys(req_id, dispatch.dump_block_ids[0])
    assert step_id == 1
    assert connector._pending_step_dump_keys[step_id] is connector._step_dump_keys
    assert "load-req" in connector._step_dump_keys
    assert "decode-req" not in connector._step_dump_keys
    assert connector._step_dump_keys["load-req"]["dump_keys"] == [b"d0"]


def test_layerwise_inherits_direct_dump_key_recording():
    assert _class_method_source("UCMLayerWiseConnector", "build_connector_meta") == ""


def test_cp_build_connector_meta_records_through_direct_super():
    meta_src = _class_method_source("UCMCPConnector", "build_connector_meta")
    assert "super().build_connector_meta(scheduler_output)" in meta_src


def test_cp_other_rank_lookup_filters_failed_dump_keys():
    connector = UCMCPConnector.__new__(UCMCPConnector)
    connector._other_rank_hashers = [RequestHasher("rank=1")]
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    rank0_keys = [b"a", b"b"]
    rank1_b = connector._other_rank_hashers[0](b"b")
    failed.add("req-a", [("1", rank1_b)])
    manager.bind_failed_dump_keys(failed)
    connector._rank_consistency = manager
    store = Mock()
    store.lookup_on_prefix.side_effect = lambda keys: len(keys) - 1
    hit = connector._lookup_one_stage(store, rank0_keys)
    assert hit == 0
    looked_up = [call.args[0] for call in store.lookup_on_prefix.call_args_list]
    assert [b"a", b"b"] in looked_up
    assert [connector._other_rank_hashers[0](b"a")] in looked_up
    assert [connector._other_rank_hashers[0](b"a"), rank1_b] not in looked_up


def test_fawa_records_dump_keys_for_failed_request():
    connector = make_fawa_scheduler(is_mla=False, tp_size=2)
    connector._step_dump_keys = {}
    connector._record_step_dump_keys("req-a", [b"fa-key"])
    ranks_and_keys = connector._expand_recorded_dump_keys(
        connector._step_dump_keys["req-a"]
    )
    assert ranks_and_keys == [("shared", b"fa-key")]


def test_fawa_mla_records_shared_dump_keys_once():
    connector = make_fawa_scheduler(is_mla=True, tp_size=2)
    connector._record_step_dump_keys("req-a", [b"shared-key"])
    assert connector._expand_recorded_dump_keys(connector._step_dump_keys["req-a"]) == [
        ("shared", b"shared-key")
    ]


def test_fawa_record_helper_keeps_only_load_step_dump_keys():
    connector = make_fawa_scheduler(is_mla=False, tp_size=2)
    connector._async_load_req_ids = set()
    step_id = connector._begin_step_dump_keys()
    load_dispatch = NS(load_keys=[b"l0"], dump_keys=[b"fa-load"])
    decode_dispatch = NS(load_keys=[], dump_keys=[b"fa-decode"])
    for req_id, dispatch in (
        ("load-req", load_dispatch),
        ("decode-req", decode_dispatch),
    ):
        if connector._should_record_step_dump_keys(req_id, dispatch):
            connector._record_step_dump_keys(req_id, dispatch.dump_keys)
    assert step_id == 1
    assert "load-req" in connector._step_dump_keys
    assert "decode-req" not in connector._step_dump_keys
    assert connector._step_dump_keys["load-req"]["dump_keys"] == [b"fa-load"]


def test_hla_records_fa_and_state_dump_keys():
    connector = make_hla_scheduler(is_mla=True, tp_size=2)
    connector._step_dump_keys = {}
    connector._record_step_dump_keys("req-a", [b"fa-key", b"state-key"])
    recorded = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"fa-key" in recorded
    assert b"state-key" in recorded


def test_hla_mla_records_fa_as_shared_and_state_keys_for_other_ranks():
    connector = make_hla_scheduler(is_mla=True, tp_size=2)
    rank1 = connector._other_rank_hashers[0]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 1, [0, 1])
    recorded = connector._expand_recorded_dump_keys(connector._step_dump_keys["req-a"])
    recorded_keys = {key for _, key in recorded}
    assert ("shared", b"fa-key") in recorded
    assert ("0", b"state-key") in recorded
    assert rank1(b"state-key") not in recorded_keys
    assert rank1(b"fa-key") not in recorded_keys
    assert ("shared", b"state-key") not in recorded


def test_hla_non_mla_records_full_attention_keys_per_rank():
    connector = make_hla_scheduler(is_mla=False, tp_size=2)
    rank1 = connector._other_rank_hashers[0]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 0, [0, 1])
    recorded = connector._expand_recorded_dump_keys(connector._step_dump_keys["req-a"])
    recorded_keys = {key for _, key in recorded}
    assert ("0", b"fa-key") in recorded
    assert rank1(b"fa-key") not in recorded_keys
    assert ("0", b"state-key") in recorded
    assert rank1(b"state-key") not in recorded_keys
    assert ("shared", b"fa-key") not in recorded
    assert b"fa-key" in recorded_keys


def test_hla_non_mla_dcp_records_fa_shards_per_rank_and_keeps_state_unsharded():
    connector = make_hla_scheduler(is_mla=False, tp_size=2, dcp_world_size=2)
    dcp1 = RequestHasher("dcp_rank=1")
    rank1 = connector._other_rank_hashers[0]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 0, [0, 1])
    recorded_keys = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"fa-key" in recorded_keys
    assert dcp1(b"fa-key") not in recorded_keys
    assert rank1(b"fa-key") not in recorded_keys
    assert rank1(dcp1(b"fa-key")) not in recorded_keys
    assert b"state-key" in recorded_keys
    assert rank1(b"state-key") not in recorded_keys
    assert dcp1(b"state-key") not in recorded_keys
    assert rank1(dcp1(b"state-key")) not in recorded_keys


def test_hla_pp_records_stage_scoped_lookup_keys():
    connector = make_hla_scheduler(is_mla=True, tp_size=2, pp_size=2)
    stage1 = connector._stage_hashers[1]
    rank1 = RequestHasher("rank=1")
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 1, [0, 1])
    recorded_keys = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"fa-key" in recorded_keys
    assert stage1(b"fa-key") in recorded_keys
    assert b"state-key" in recorded_keys
    assert stage1(b"state-key") in recorded_keys
    assert rank1(b"state-key") not in recorded_keys
    assert rank1(stage1(b"state-key")) not in recorded_keys
    assert rank1(b"fa-key") not in recorded_keys
    assert rank1(stage1(b"fa-key")) not in recorded_keys


def test_hla_tp1_pcp_records_other_pcp_rank_state_keys():
    connector = make_hla_scheduler(is_mla=True, tp_size=1, pcp_world_size=2)
    pcp1 = connector._other_rank_hashers[0]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 1, [0, 1])
    recorded_keys = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"fa-key" in recorded_keys
    assert b"state-key" in recorded_keys
    assert pcp1(b"state-key") not in recorded_keys
    assert pcp1(b"fa-key") not in recorded_keys


def test_hla_tp1_pcp_pp_records_stage_scoped_pcp_state_keys():
    connector = make_hla_scheduler(is_mla=True, tp_size=1, pcp_world_size=2, pp_size=2)
    pcp1 = RequestHasher("pcp=1")
    stage1 = connector._stage_hashers[1]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 1, [0, 1])
    recorded_keys = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"state-key" in recorded_keys
    assert pcp1(b"state-key") not in recorded_keys
    assert stage1(b"state-key") in recorded_keys
    assert pcp1(stage1(b"state-key")) not in recorded_keys
    assert stage1(stage1(b"state-key")) not in recorded_keys
    assert pcp1(b"fa-key") not in recorded_keys
    assert pcp1(stage1(b"fa-key")) not in recorded_keys


def test_hla_dcp_records_fa_shard_keys_and_keeps_state_unsharded():
    connector = make_hla_scheduler(is_mla=True, tp_size=2, dcp_world_size=2)
    dcp1 = RequestHasher("dcp_rank=1")
    rank1 = connector._other_rank_hashers[0]
    _record_hla_dump_keys(connector, "req-a", [b"fa-key", b"state-key"], 1, [0, 1])
    recorded_keys = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    assert b"fa-key" in recorded_keys
    assert dcp1(b"fa-key") not in recorded_keys
    assert b"state-key" in recorded_keys
    assert rank1(b"state-key") not in recorded_keys
    assert dcp1(b"state-key") not in recorded_keys
    assert rank1(b"fa-key") not in recorded_keys


def test_hla_record_helper_keeps_only_load_step_dump_keys():
    connector = make_hla_scheduler(is_mla=True, tp_size=2)
    connector._async_load_req_ids = set()
    step_id = connector._begin_step_dump_keys()
    load_dispatch = NS(
        load_block_ids=([b"l0"], [1]),
        dump_block_ids=([b"fa", b"state"], [2, 3]),
        dump_full_attn_count=1,
        dump_group_ids=[0, 1],
    )
    decode_dispatch = NS(
        load_block_ids=([], []),
        dump_block_ids=([b"fa-decode"], [4]),
        dump_full_attn_count=1,
        dump_group_ids=[0],
    )
    for req_id, dispatch in (
        ("load-req", load_dispatch),
        ("decode-req", decode_dispatch),
    ):
        if connector._should_record_step_dump_keys(req_id, dispatch):
            connector._record_step_dump_keys(
                req_id,
                dispatch.dump_block_ids[0],
                dispatch.dump_full_attn_count,
                dispatch.dump_group_ids,
            )
    assert step_id == 1
    assert "load-req" in connector._step_dump_keys
    assert "decode-req" not in connector._step_dump_keys
    recorded = connector._step_dump_keys["load-req"]
    assert recorded["dump_keys"] == [b"fa", b"state"]
    assert recorded["dump_full_attn_count"] == 1
    assert recorded["dump_group_ids"] == [0, 1]


def test_hla_layerwise_inherits_hla_dump_key_recording():
    assert (
        _class_method_source(
            "UCMHybridLinearAttentionLayerWiseConnector",
            "build_connector_meta",
            path=HLA_CONNECTOR_PATH,
        )
        == ""
    )


def test_load_failure_masks_recorded_dump_keys_even_if_metadata_popped():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"b0"])
    connector._record_step_dump_keys("good", [b"g0"])
    connector.requests_meta = {"bad": object(), "good": object()}
    meta = NS(load_failed_reqs={"bad"}, missing_reqs=set(), completed_dump_batches={})
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    rank1_b0 = connector._other_rank_hashers[0](b"b0")
    assert b"b0" in connector._failed_dump_keys
    assert rank1_b0 not in connector._failed_dump_keys
    assert b"g0" not in connector._failed_dump_keys


def _worker_metadata(**fields):
    meta_cls = getattr(UCMDirectConnector, "_worker_metadata_cls", None)
    if meta_cls is None:
        from ucm.integration.vllm.ucm_connector import UCMWorkerMetadata

        meta_cls = UCMWorkerMetadata
    meta = meta_cls()
    for name, value in fields.items():
        setattr(meta, name, value)
    return meta


def test_failed_recving_masks_recorded_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"b0"])
    connector._record_step_dump_keys("good", [b"g0"])
    connector.requests_meta = {"bad": object(), "good": object()}
    meta = NS(load_failed_reqs=set(), missing_reqs=set(), completed_dump_batches={})
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving={"bad"}, kv_connector_worker_meta=meta)
    )
    rank1_b0 = connector._other_rank_hashers[0](b"b0")
    assert b"b0" in connector._failed_dump_keys
    assert rank1_b0 not in connector._failed_dump_keys
    assert b"g0" not in connector._failed_dump_keys


def test_layerwise_load_failure_masks_recorded_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector.use_layerwise = True
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"b0"])
    connector._record_step_dump_keys("good", [b"g0"])
    connector.requests_meta = {"bad": object(), "good": object()}
    meta = _worker_metadata(
        load_failed_reqs={"bad"},
        missing_reqs=set(),
        completed_dump_batches={},
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    rank1_b0 = connector._other_rank_hashers[0](b"b0")
    assert b"b0" in connector._failed_dump_keys
    assert rank1_b0 not in connector._failed_dump_keys
    assert b"g0" not in connector._failed_dump_keys


def _begin_step_dump_recording(connector):
    begin = getattr(connector, "_begin_step_dump_keys", None)
    if callable(begin):
        begin()
        return
    connector._step_dump_keys = {}


def test_overlapping_schedule_masks_in_flight_failed_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)

    step_n = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"n-bad"])
    connector._record_step_dump_keys("good", [b"n-good"])
    step_n_bad = {
        key for _, key in connector._expand_dump_keys_for_all_ranks([b"n-bad"])
    }
    step_n_good = {
        key for _, key in connector._expand_dump_keys_for_all_ranks([b"n-good"])
    }

    step_n1 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"n1-bad"])
    connector._record_step_dump_keys("later", [b"n1-later"])
    step_n1_bad = {
        key for _, key in connector._expand_dump_keys_for_all_ranks([b"n1-bad"])
    }
    step_n1_later = {
        key for _, key in connector._expand_dump_keys_for_all_ranks([b"n1-later"])
    }

    connector.requests_meta = {
        "bad": object(),
        "good": object(),
        "later": object(),
    }
    meta = _worker_metadata(
        load_failed_reqs={"bad"},
        missing_reqs=set(),
        completed_dump_batches={},
        dump_key_step_id=step_n,
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )

    for key in step_n_bad | step_n1_bad:
        assert key in connector._failed_dump_keys
    for key in step_n_good | step_n1_later:
        assert key not in connector._failed_dump_keys
    assert step_n not in connector._pending_step_dump_keys
    assert step_n1 in connector._pending_step_dump_keys
    assert "later" in connector._pending_step_dump_keys[step_n1]

    later_meta = _worker_metadata(
        load_failed_reqs={"later"},
        missing_reqs=set(),
        completed_dump_batches={},
        dump_key_step_id=step_n1,
    )
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=later_meta,
        )
    )
    for key in step_n1_later:
        assert key in connector._failed_dump_keys
    for key in step_n_good:
        assert key not in connector._failed_dump_keys
    assert connector._pending_step_dump_keys == {}


def test_missing_recorded_dump_keys_are_not_invented():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    connector._step_dump_keys = {"good": [("0", b"g0")]}
    connector.requests_meta = {"bad": object(), "good": object()}
    meta = NS(load_failed_reqs={"bad"}, missing_reqs=set(), completed_dump_batches={})
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    assert len(connector._failed_dump_keys) == 0
    assert "bad" not in connector.requests_meta
    assert "good" in connector.requests_meta


def test_later_lookup_misses_masked_dump_key_even_if_store_hits():
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("bad", [("0", b"b7")])
    manager.bind_failed_dump_keys(failed)
    store = Mock()
    store.lookup_on_prefix.return_value = 0
    assert manager.lookup_on_prefix(store, [b"b6", b"b7"]) == 0
    store.lookup_on_prefix.assert_called_once_with([b"b6"])


def test_fawa_reverse_lookup_skips_masked_dump_key():
    connector = make_fawa_scheduler(is_mla=True, tp_size=2)
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("bad", [("shared", b"b7")])
    manager.bind_failed_dump_keys(failed)
    connector._rank_consistency = manager
    connector.window_group_ids = [1]
    connector.fa_store = Mock()
    connector.wa_store = Mock()
    connector.fa_store.lookup_on_prefix.return_value = 0
    connector.wa_store.lookup_on_reverse.return_value = 0

    fa_hit = connector._rank_consistency.lookup_on_prefix(
        connector.fa_store, [b"b6", b"b7"]
    )
    connector.fa_store.lookup_on_prefix.assert_called_once_with([b"b6"])
    assert fa_hit == 0

    connector.wa_store.lookup_on_reverse.side_effect = [1, 0]
    reverse_hit = connector._rank_consistency.lookup_on_reverse(
        connector.wa_store, [b"b6", b"b7"]
    )
    assert reverse_hit == 0
    assert connector.wa_store.lookup_on_reverse.call_args_list[0].args[0] == [
        b"b6",
        b"b7",
    ]
    assert connector.wa_store.lookup_on_reverse.call_args_list[1].args[0] == [b"b6"]

    connector.fa_store = Mock()
    connector.wa_store = Mock()
    connector.fa_store.lookup_on_prefix.return_value = 0
    connector.wa_store.lookup_on_reverse.return_value = 0
    assert connector._lookup_external_hit_blocks([b"b6", b"b7"]) == 1
    connector.fa_store.lookup_on_prefix.assert_called_once_with([b"b6"])
    connector.wa_store.lookup_on_reverse.assert_called_once_with([b"b6"])


def test_pp_lookup_uses_filtered_stage_lookup():
    connector = make_direct_scheduler(is_mla=True, tp_size=1)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("bad", [("shared", b"b7")])
    connector._rank_consistency.bind_failed_dump_keys(failed)
    keys = [b"b6", b"b7"]
    stage0 = Mock()
    stage1 = Mock()
    stage0.lookup_on_prefix.return_value = 0
    stage1.lookup_on_prefix.return_value = 0

    assert connector._lookup_one_stage(stage0, keys) == 0
    assert connector._lookup_one_stage(stage1, keys) == 0
    stage0.lookup_on_prefix.assert_called_once_with([b"b6"])
    stage1.lookup_on_prefix.assert_called_once_with([b"b6"])

    pp0 = Mock()
    pp1 = Mock()
    pp0.lookup_on_prefix.return_value = 0
    pp1.lookup_on_prefix.return_value = 0
    connector._is_pp = True
    connector._pp_stores = [pp0, pp1]
    try:
        assert connector._lookup_all_stages(keys) == 0
        pp0.lookup_on_prefix.assert_called_once_with([b"b6"])
        pp1.lookup_on_prefix.assert_called_once_with([b"b6"])
    finally:
        pool = getattr(connector, "_lookup_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)


def test_hla_lookup_all_hides_masked_state_key():
    connector = make_hla_scheduler(is_mla=True, tp_size=2)
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("bad", [("shared", b"fa7"), ("0", b"state")])
    manager.bind_failed_dump_keys(failed)
    connector._rank_consistency = manager
    connector.store = Mock()
    connector.store.lookup_on_prefix.return_value = 0
    connector.store.lookup.return_value = [True]

    def lookup_external_hit_tokens(
        num_computed_tokens, group_block_ids, lookup_on_prefix, lookup_all
    ):
        fa_hit = lookup_on_prefix([b"fa6", b"fa7"])
        state_hits = lookup_all([b"state"])
        return fa_hit, state_hits

    connector.group_manager = NS(lookup_external_hit_tokens=lookup_external_hit_tokens)
    fa_hit, state_hits = connector._lookup_all_stages(
        0, [[b"fa6", b"fa7"], [b"state"]], "req-a"
    )
    connector.store.lookup_on_prefix.assert_called_once_with([b"fa6"])
    connector.store.lookup.assert_called_once_with([b"state"])
    assert fa_hit == 0
    assert state_hits == [False]


def test_empty_step_retires_by_step_id():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector.requests_meta = {}
    step_id = connector._begin_step_dump_keys()
    later_step = connector._begin_step_dump_keys()
    meta = _worker_metadata(
        load_failed_reqs=set(),
        missing_reqs=set(),
        completed_dump_batches={},
        dump_key_step_id=step_id,
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    assert step_id not in connector._pending_step_dump_keys
    assert later_step in connector._pending_step_dump_keys


def test_later_step_id_retires_earlier_skipped_drafts():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector.requests_meta = {}
    step1 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"healthy"])
    step2 = connector._begin_step_dump_keys()
    meta = _worker_metadata(
        load_failed_reqs=set(),
        missing_reqs=set(),
        completed_dump_batches={},
        dump_key_step_id=step2,
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    assert step1 not in connector._pending_step_dump_keys
    assert step2 not in connector._pending_step_dump_keys
    assert connector._pending_step_dump_keys == {}


def test_missing_step_id_does_not_retire_drafts():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector.requests_meta = {}
    step_id = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"keep"])
    meta = _worker_metadata(
        load_failed_reqs=set(),
        missing_reqs=set(),
        completed_dump_batches={},
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    assert step_id in connector._pending_step_dump_keys
    assert "req-a" in connector._pending_step_dump_keys[step_id]


def test_later_failure_does_not_mask_retired_healthy_dump_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)

    step1 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"healthy"])
    healthy = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    connector.requests_meta = {"req-a": object()}
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=_worker_metadata(
                load_failed_reqs=set(),
                missing_reqs=set(),
                completed_dump_batches={},
                dump_key_step_id=step1,
            ),
        )
    )

    connector._begin_step_dump_keys()  # skipped empty step with no update
    step3 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"dirty"])
    dirty = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    connector.requests_meta = {"req-a": object()}
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=_worker_metadata(
                load_failed_reqs={"req-a"},
                missing_reqs=set(),
                completed_dump_batches={},
                dump_key_step_id=step3,
            ),
        )
    )
    for key in dirty:
        assert key in connector._failed_dump_keys
    for key in healthy:
        assert key not in connector._failed_dump_keys


def test_skipped_empty_step_does_not_false_mask_completed_healthy_keys():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)

    step1 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"healthy"])
    healthy = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    connector.requests_meta = {"req-a": object()}
    # Empty later steps used to skip update, leaving step1 drafts in the queue.
    connector._begin_step_dump_keys()
    step3 = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("req-a", [b"dirty"])
    dirty = {
        key
        for _, key in connector._expand_recorded_dump_keys(
            connector._step_dump_keys["req-a"]
        )
    }
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=_worker_metadata(
                load_failed_reqs=set(),
                missing_reqs=set(),
                completed_dump_batches={},
                dump_key_step_id=step1,
            ),
        )
    )
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=_worker_metadata(
                load_failed_reqs={"req-a"},
                missing_reqs=set(),
                completed_dump_batches={},
                dump_key_step_id=step3,
            ),
        )
    )
    for key in dirty:
        assert key in connector._failed_dump_keys
    for key in healthy:
        assert key not in connector._failed_dump_keys


def test_direct_masks_load_failure_once():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    step_id = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"dirty"])
    connector.requests_meta = {"bad": object()}
    calls = []
    original = connector._mask_failed_dump_keys

    def wrapped(req_ids):
        calls.append(set(req_ids))
        return original(req_ids)

    connector._mask_failed_dump_keys = wrapped
    meta = _worker_metadata(
        load_failed_reqs={"bad"},
        missing_reqs=set(),
        completed_dump_batches={},
        dump_key_step_id=step_id,
    )
    connector.update_connector_output(
        NS(finished_sending=None, failed_recving=set(), kv_connector_worker_meta=meta)
    )
    assert calls == [{"bad"}]


def test_finished_request_keeps_unmasked_dump_key_drafts():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._failed_dump_keys = FailedDumpKeySet(capacity=16)
    connector._rank_consistency.bind_failed_dump_keys(connector._failed_dump_keys)
    step_id = connector._begin_step_dump_keys()
    connector._record_step_dump_keys("bad", [b"dirty"])
    connector.requests_meta = {"bad": object()}
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._retire_finished_req_id("bad", set())
    assert "bad" in connector._pending_step_dump_keys[step_id]
    connector.update_connector_output(
        NS(
            finished_sending=None,
            failed_recving=set(),
            kv_connector_worker_meta=_worker_metadata(
                load_failed_reqs={"bad"},
                missing_reqs=set(),
                completed_dump_batches={},
                dump_key_step_id=step_id,
            ),
        )
    )
    dirty = {key for _, key in connector._expand_dump_keys_for_all_ranks([b"dirty"])}
    rank1_dirty = connector._other_rank_hashers[0](b"dirty")
    for key in dirty:
        assert key in connector._failed_dump_keys
    assert rank1_dirty not in connector._failed_dump_keys


def test_resume_range_detects_masked_middle_key():
    connector = make_direct_scheduler(is_mla=True, tp_size=1)
    connector.cp_world_size = 1
    connector._failed_dump_keys = FailedDumpKeySet(capacity=8)
    connector._failed_dump_keys.add("bad", [("shared", b"k1")])
    keys = [b"k0", b"k1", b"k2"]
    assert connector._resume_range_has_failed_dump_key(keys, 0, 3) is True
    connector._failed_dump_keys = FailedDumpKeySet(capacity=8)
    assert connector._resume_range_has_failed_dump_key(keys, 0, 3) is False


def test_resume_lookup_misses_when_skipped_range_has_masked_key():
    connector = make_direct_scheduler(is_mla=True, tp_size=1)
    connector.cp_world_size = 1
    manager = RankConsistencyManager(is_scheduler=True, use_consistency_manager=False)
    failed = FailedDumpKeySet(capacity=8)
    failed.add("bad", [("shared", b"k1")])
    manager.bind_failed_dump_keys(failed)
    connector._failed_dump_keys = failed
    connector._rank_consistency = manager
    keys = [b"k0", b"k1", b"k2"]
    store = Mock()
    store.lookup_on_prefix.side_effect = lambda queried: len(queried) - 1

    assert connector._resume_range_has_failed_dump_key(keys, 0, 3) is True
    hit = manager.lookup_on_prefix(store, keys)
    assert hit == 0
    store.lookup_on_prefix.assert_called_once_with([b"k0"])


def test_hla_split_uses_group_manager_state_groups_after_pp_handshake():
    connector = make_hla_scheduler(is_mla=True, tp_size=2, pp_size=2)
    connector._state_group_ids = set()
    connector.group_manager = NS(state_groups=[NS(group_id=1)])
    connector._refresh_hla_state_group_ids()
    fa_keys, state_keys = connector._split_hla_dump_keys([b"fa", b"state"], 0, [0, 1])
    assert fa_keys == [b"fa"]
    assert state_keys == [b"state"]


def _worker_metadata_cls():
    try:
        from ucm.integration.vllm.ucm_connector import UCMWorkerMetadata

        return UCMWorkerMetadata
    except ModuleNotFoundError:
        return _load_class_methods(
            "UCMWorkerMetadata",
            {"_merge_dump_key_step_id", "aggregate"},
        )


def test_commit_step_dump_keys_returns_zero_when_nothing_recorded():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._pending_step_dump_keys = {}
    connector._prepare_step_dump_keys()
    dispatch = NS(load_block_ids=([], []), dump_block_ids=([b"decode"], [1]))
    if connector._should_record_step_dump_keys("req-a", dispatch):
        connector._record_step_dump_keys("req-a", dispatch.dump_block_ids[0])
    step_id = connector._commit_step_dump_keys()
    assert step_id == 0
    assert connector._pending_step_dump_keys == {}
    assert connector._step_dump_keys == {}


def test_commit_step_dump_keys_assigns_id_when_load_dump_recorded():
    connector = make_direct_scheduler(is_mla=False, tp_size=2)
    connector._pending_step_dump_keys = {}
    connector._prepare_step_dump_keys()
    dispatch = NS(load_block_ids=([b"load"], [1]), dump_block_ids=([b"dump"], [2]))
    if connector._should_record_step_dump_keys("req-a", dispatch):
        connector._record_step_dump_keys("req-a", dispatch.dump_block_ids[0])
    step_id = connector._commit_step_dump_keys()
    assert step_id == 1
    assert connector._pending_step_dump_keys[step_id] is connector._step_dump_keys
    assert connector._step_dump_keys["req-a"]["dump_keys"] == [b"dump"]


def test_merge_dump_key_step_id_keeps_smaller_nonzero_id():
    meta_cls = _worker_metadata_cls()
    current = meta_cls()
    current.is_mla = True
    current.dump_key_step_id = 6
    other = meta_cls()
    other.is_mla = True
    other.dump_key_step_id = 5
    current._merge_dump_key_step_id(other)
    assert current.dump_key_step_id == 5


def test_merge_dump_key_step_id_treats_zero_as_missing():
    meta_cls = _worker_metadata_cls()
    current = meta_cls()
    current.is_mla = True
    current.dump_key_step_id = 0
    other = meta_cls()
    other.is_mla = True
    other.dump_key_step_id = 5
    current._merge_dump_key_step_id(other)
    assert current.dump_key_step_id == 5
