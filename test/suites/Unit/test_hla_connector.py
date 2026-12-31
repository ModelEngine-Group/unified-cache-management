"""CPU-only checks for HLA decisions and transfer metadata.

Like test_kv_cache_layout.py, load production methods via AST to avoid
requiring torch, vLLM or NPU libraries. These tests do not emulate kernels
or establish the safety of every model-selection/state-copy configuration.
"""

import ast
import copy
import math
import runpy
import sys
import time
import types
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, List, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
HLA_PATH = ROOT / "ucm/integration/vllm/hla_connector.py"


class KVCacheSpec(SimpleNamespace):
    pass


class FullAttentionSpec(KVCacheSpec):
    pass


class MLAAttentionSpec(FullAttentionSpec):
    def __init__(self, **kwargs):
        kwargs.setdefault("is_index_group_leader", False)
        kwargs.setdefault("tokens_per_state", 1)
        super().__init__(**kwargs)


class MambaSpec(KVCacheSpec):
    pass


class UniformTypeKVCacheSpecs(KVCacheSpec):
    pass


class FakeTensor:
    def __init__(self, ptr, shape, strides, element_size=2):
        self.ptr = ptr
        self.shape = shape
        self.strides = strides
        self.item_size = element_size

    def numel(self):
        return math.prod(self.shape)

    def dim(self):
        return len(self.shape)

    def stride(self, dim):
        return self.strides[dim]

    def element_size(self):
        return self.item_size

    def data_ptr(self):
        return self.ptr


@pytest.fixture
def hla():
    functions = {
        "_kv_cache_tensor_layers",
        "layer_name_to_kv_cache_spec",
        "block_size_from_kv_cache_spec",
        "_resolve_hash_block_size",
        "is_mamba_align_kv_cache_spec",
        "participates_in_prefix_caching",
        "extend_non_null",
        "_detect_engine_keeps_decode_mamba_state",
        "kv_cache_layout_name",
        "is_cuda_blhnc_layout",
        "uses_packed_hla_layout",
        "_normalize_tensor_size_list",
        "is_cuda_blnhc_layout",
        "is_npu_layer_major_blnhc",
        "npu_flash_next_store_columns",
        "npu_flash_next_column_owners",
        "ple_stage_row_map",
        "group_state_flags",
        "state_group_ids",
        "blnhc_layer_role",
        "blnhc_group_role",
        "_packed_descriptor_ranges",
        "packed_hla_store_format",
        "_is_embedded_mtp_layer",
    }
    methods = {
        "KVCacheGroupManager": {
            "__init__",
            "num_groups",
            "compute_block_hashes",
            "compute_all_group_block_ids",
            "compute_partial_tail_hashes",
            "compute_mamba_align_state_hash",
            "compute_mamba_align_state_hash_at_boundary",
            "lookup_full_attention_group",
            "lookup_external_hit_tokens",
            "lookup_external_hit_tokens_pp",
            "lookup_external_partial_hit",
        },
        "HybridLinearAttentionLayout": {
            "_tokens_per_state",
            "_has_glm53_layout",
            "_build_layout",
            "_build_packed_block_first_layout",
            "_iter_kv_tensors",
            "_column_base",
            "direct_store_config",
            "extract_block_addrs",
            "extract_layer_addrs",
            "_build_glm53_ascend_layout",
            "_validate_glm53_ascend_descriptors",
            "_build_glm53_ascend_row",
            "_finalize_glm53_ascend_columns",
            "_finalize_layout_arrays",
            "_extract_group_addrs",
            "_bind_ple_stage",
            "pack_ple_blocks",
        },
        "UCMHybridLinearAttentionConnector": {
            "_supports_decode_offload",
            "_scope_blocks",
            "_scope_blocks_pcp",
            "_pcp_scope_state_ids",
            "_scope_blocks_tp",
            "_scope_blocks_dcp",
            "_setup_cp_scoping",
            "_setup_stage_scoping",
            "_split_hla_dump_keys",
            "_hla_fa_keys_are_shared",
            "_hla_stage_dump_keys",
            "_refresh_hla_state_group_ids",
            "_expand_dump_keys_for_all_ranks",
            "_make_other_rank_hashers",
            "_append_mamba_align_state_block",
            "_on_missing_load_fallback",
            "get_block_size",
            "_append_partial_tail_attention_dump",
            "_reconcile_retained_hbm_partial_hit",
            "_lookup_all_stages",
            "_lookup_all_stages_for_partial_block",
            "_update_hit_key_hotness",
            "get_num_new_matched_tokens",
            "_generate_hla_dispatch_meta",
            "update_state_after_alloc",
            "build_connector_meta",
            "_create_store",
            "start_load_kv",
            "_start_load_kv_async",
            "_poll_pending_hla_loads",
            "handle_preemptions",
            "get_finished",
            "get_transfer_results",
            "_ensure_dump_plan",
            "_submit_direct_dump_plan",
            "_flush_finished_req_dumps",
            "wait_for_save",
            "request_finished_all_groups",
            "shutdown",
            "_mark_load_failed",
        },
        "UCMHybridLinearAttentionLayerWiseConnector": {
            "layerwise_engine_config_error",
            "register_kv_caches",
            "_build_checkpoint_windows",
            "_submit_layer_load",
            "_submit_window_load",
            "_wait_window_load",
            "_wait_layer_load_pair",
            "_wait_ple_on_same_layer",
            "_acquire_dump_event_handle",
            "_track_dump_event_ref",
            "_submit_layer_dump",
            "_submit_unowned_slot_dumps",
            "_submit_commit_dump",
            "_drain_unwaited_loads",
            "wait_for_layer_load",
            "save_kv_layer",
            "_plan_row_saves",
            "_flush_finished_req_dumps",
            "wait_for_save",
            "start_load_kv",
            "_submit_request_load_tasks_for_row",
            "_wait_row_load",
            "_mark_load_failed",
            "_record_layerwise_load_bytes",
        },
    }
    nodes = []
    found_unhashed_roles = False
    for node in ast.parse(HLA_PATH.read_text(encoding="utf-8-sig")).body:
        if getattr(node, "name", None) in functions | {
            "GroupInfo",
            "HLARequestMeta",
            "HLARequestDispatchMeta",
            "HLAWorkerMetadata",
            "HLAPendingLoad",
        }:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in methods:
            node.bases = []
            node.body = [
                item
                for item in node.body
                if getattr(item, "name", None) in methods[node.name]
                or (
                    node.name == "UCMHybridLinearAttentionLayerWiseConnector"
                    and isinstance(item, ast.Assign)
                )
            ]
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_BLNHC_UNHASHED_ROLES"
            for target in node.targets
        ):
            nodes.append(node)
            found_unhashed_roles = True
    if not found_unhashed_roles:
        raise AssertionError(
            "_BLNHC_UNHASHED_ROLES assignment missing from hla_connector.py"
        )
    connector_path = ROOT / "ucm/integration/vllm/ucm_connector.py"
    connector_names = {
        "KVCacheSegment",
        "RequestMeta",
        "RequestDispatchMeta",
        "DumpBatchTask",
        "DumpBatch",
        "PendingLoadTask",
        "UCMConnectorMetadata",
        "UCMWorkerMetadata",
        "build_kv_hash_meta",
        "_get_sparse_c8_flags",
        "_get_store_io_sizes",
        "_get_store_gc_block_size",
        "_record_counter",
        "_finished_decode_offload_tokens",
        "_iter_cached_reqs",
    }
    connector_tree = ast.parse(connector_path.read_text(encoding="utf-8-sig"))
    base_nodes = [
        node
        for node in connector_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in connector_names
    ]
    for node in base_nodes:
        if node.name in ("UCMConnectorMetadata", "UCMWorkerMetadata"):
            node.bases = []
    direct_class = next(
        node
        for node in connector_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMDirectConnector"
    )
    direct_methods = {
        "_skip_failed_load",
        "_clear_load_failure",
        "_record_meta_preemptions",
        "_retire_finished_req_id",
        "_queue_final_dump_dispatch",
        "_should_defer_decode_dump",
        "_update_decode_dump_cooldown",
        "_poll_load_task",
        "_acquire_async_load_event",
        "_release_async_load_event",
        "_release_bound_async_load_event",
        "bind_gpu_block_pool",
        "has_pending_push_work",
        "has_pending_block_frees",
        "_pin_dump_blocks",
        "update_connector_output",
        "_mask_failed_dump_keys",
        "_begin_step_dump_keys",
        "_prepare_step_dump_keys",
        "_commit_step_dump_keys",
        "_dispatch_dump_keys",
        "_dispatch_has_load",
        "_should_record_step_dump_keys",
        "_record_step_dump_keys",
        "_step_dump_key_maps_for_mask",
        "_retire_step_dump_keys",
        "_get_stores",
        "build_connector_worker_meta",
        "_register_dump_batch",
        "_reap_dump_batches",
        "_release_dump_event_handle",
        "_handle_pinned_preemptions",
        "_collect_finished_dump_reqs",
        "request_finished",
    }
    base_nodes.extend(
        node
        for node in direct_class.body
        if getattr(node, "name", None) in direct_methods
    )
    nodes = base_nodes + nodes
    namespace = {
        "__name__": __name__,
        "math": math,
        "copy": copy,
        "time": time,
        "np": np,
        "defaultdict": defaultdict,
        "dataclass": dataclass,
        "field": field,
        "Any": Any,
        "Callable": Callable,
        "Iterable": Iterable,
        "List": List,
        "Optional": Optional,
        # Stand-in for the engine's transfer-results type so the async
        # failure channel can be asserted without a vllm dependency.
        "KVConnectorTransferResults": SimpleNamespace,
        "KVCacheSpec": KVCacheSpec,
        "FullAttentionSpec": FullAttentionSpec,
        "MLAAttentionSpec": MLAAttentionSpec,
        "MambaSpec": MambaSpec,
        "UniformTypeKVCacheSpecs": UniformTypeKVCacheSpecs,
        "KVCacheSegment": SimpleNamespace,
        "torch": SimpleNamespace(Tensor=FakeTensor),
        "logger": MagicMock(),
        "ucmmetrics": MagicMock(),
        "current_platform": SimpleNamespace(
            device_type="npu", is_cuda_alike=lambda: False, is_cuda=lambda: False
        ),
        "KVConnectorRole": SimpleNamespace(WORKER="WORKER", SCHEDULER="SCHEDULER"),
        # Module-level imports in hla_connector.py that the extracted methods
        # reach for at call time.
        "RequestHasher": _FakeMetaHasher,
        "KVConnectorWorkerMetadata": object,
        "RequestStatus": SimpleNamespace(
            PREEMPTED="PREEMPTED", FINISHED_ABORTED="FINISHED_ABORTED"
        ),
        # build_connector_worker_meta stamps the reporting stage on the meta.
        "get_pp_group": lambda: SimpleNamespace(rank_in_group=0),
        "export_kv_cache_metadata": MagicMock(),
        "UcmConnectorFactoryV1": SimpleNamespace(
            create_connector=lambda name, config, module_path: config
        ),
        "Task": object,
        "request_hasher_module": SimpleNamespace(
            _layout_source_digest=lambda: "test-layout-digest"
        ),
    }
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    exec(compile(module, str(HLA_PATH), "exec"), namespace)
    for name in direct_methods:
        setattr(namespace["UCMHybridLinearAttentionConnector"], name, namespace[name])
        setattr(
            namespace["UCMHybridLinearAttentionLayerWiseConnector"],
            name,
            namespace[name],
        )
    namespace["UCMHybridLinearAttentionLayerWiseConnector"]._mark_load_failed = (
        namespace["UCMHybridLinearAttentionConnector"]._mark_load_failed
    )
    namespace["UCMHybridLinearAttentionLayerWiseConnector"]._supports_decode_offload = (
        classmethod(
            namespace[
                "UCMHybridLinearAttentionConnector"
            ]._supports_decode_offload.__func__
        )
    )
    namespace["UCMHybridLinearAttentionConnector"].use_decode_offload = False
    namespace["UCMHybridLinearAttentionLayerWiseConnector"].handle_preemptions = (
        namespace["UCMHybridLinearAttentionConnector"].handle_preemptions
    )
    namespace["UCMHybridLinearAttentionLayerWiseConnector"]._ensure_dump_plan = (
        namespace["UCMHybridLinearAttentionConnector"]._ensure_dump_plan
    )
    namespace["UCMHybridLinearAttentionLayerWiseConnector"]._submit_direct_dump_plan = (
        namespace["UCMHybridLinearAttentionConnector"]._submit_direct_dump_plan
    )
    namespace["UCMHybridLinearAttentionLayerWiseConnector"].get_finished = namespace[
        "UCMHybridLinearAttentionConnector"
    ].get_finished
    namespace["UCMHybridLinearAttentionLayerWiseConnector"].shutdown = namespace[
        "UCMHybridLinearAttentionConnector"
    ].shutdown
    namespace[
        "UCMHybridLinearAttentionLayerWiseConnector"
    ].request_finished_all_groups = namespace[
        "UCMHybridLinearAttentionConnector"
    ].request_finished_all_groups
    return SimpleNamespace(**namespace)


def group(spec, *names):
    return SimpleNamespace(kv_cache_spec=spec, layer_names=list(names))


@pytest.fixture
def direct_load_connector(hla):
    connector = hla.UCMHybridLinearAttentionConnector()
    unscoped = [b"kv0", b"kv1", b"state", b"state"]
    scoped = [b"kv0", b"kv1", b"state@1", b"state@1"]
    blocks = [10, 11, 20, 21]
    groups = [0, 0, 1, 1]
    dispatch = SimpleNamespace(
        load_full_attn_count=2, load_block_ids=(unscoped, blocks), load_async=False
    )
    metadata = hla.UCMConnectorMetadata(request_meta={"req": dispatch})
    connector._get_connector_metadata = lambda: metadata
    connector._reset_transfer_state = lambda: None
    connector._prepare_load_plan = lambda _: None
    connector.request_data = [("req", unscoped, scoped, blocks, groups)]
    connector.is_mla = True
    connector._state_group_ids = {1}
    connector.dcp_world_size = 1
    connector.need_load = True
    connector.layer_order = ["mla", "state"]
    connector.store = object()
    connector._failure_req_ids = set()
    connector._invalid_block_ids = set()
    connector._connector_worker_meta = SimpleNamespace(
        mark_failed=MagicMock(), completed_dump_batches={}
    )
    connector._load_bytes_total = 0
    connector._pending_hla_loads = {}
    connector._failed_hla_loads = set()
    connector._finished_async_load_req_ids = set()
    connector._async_dump_req_ids = set()
    connector._dump_batches = []
    connector._finished_dumping_req_ids = set()
    connector._async_load_timeout_s = 30
    connector._kv_cache_config = None
    connector.device = SimpleNamespace(synchronize=MagicMock())
    layout = hla.HybridLinearAttentionLayout.__new__(hla.HybridLinearAttentionLayout)
    layout.direct_group_bytes = {0: 64, 1: 16}
    layout.extract_block_addrs = lambda ids, gids: np.array(
        list(zip(ids, gids)), dtype=np.uint64
    )
    connector.kv_cache_layout = layout
    return connector


@pytest.mark.parametrize(
    "failure", [None, "submit_mla", "submit_state", "wait_mla", "wait_state"]
)
def test_direct_load_splits_shared_and_private_tasks_and_drains_failures(
    hla, direct_load_connector, failure
):
    connector = direct_load_connector
    submissions = []
    waits = []

    def submit(store, requests, keys, shards, ptrs, *, distribute_backend_load):
        label = "mla" if distribute_backend_load else "state"
        assert store is connector.store
        submissions.append((label, requests, keys, shards, ptrs.tolist()))
        if failure == f"submit_{label}":
            raise RuntimeError("submit failed")
        return SimpleNamespace(label=label)

    def wait(task):
        waits.append(task.label)
        if failure == f"wait_{task.label}":
            raise RuntimeError("wait failed")

    connector._rank_consistency = SimpleNamespace(submit_load=submit, wait_load=wait)
    connector.start_load_kv(SimpleNamespace())
    connector.device.synchronize.assert_called_once()
    assert submissions[0] == (
        "mla",
        {"req": [b"kv0", b"kv1"]},
        [b"kv0", b"kv1"],
        [0, 0],
        [[10, 0], [11, 0]],
    )
    if failure != "submit_mla":
        assert submissions[1] == (
            "state",
            {"req": [b"state", b"state"]},
            [b"state@1", b"state@1"],
            [0, 0],
            [[20, 1], [21, 1]],
        )
    expected_waits = [] if failure == "submit_mla" else ["mla"]
    if failure not in ("submit_mla", "submit_state"):
        expected_waits.append("state")
    assert waits == expected_waits
    stats = hla.ucmmetrics.update_stats.call_args.args[0]
    assert stats["load_requests_num"] == (0 if failure else 1)
    if failure:
        assert connector._failure_req_ids == {"req"}
        assert connector._invalid_block_ids == {10, 11, 20, 21}
    else:
        assert stats["load_blocks_num"] == 4
        assert stats["load_bytes_total"] == 160
        assert not connector._failure_req_ids


@pytest.mark.parametrize("shared", [False, True])
def test_direct_load_skips_empty_task_type(hla, direct_load_connector, shared):
    connector = direct_load_connector
    start, end = (0, 2) if shared else (2, 4)
    request_id, unscoped, scoped, blocks, groups = connector.request_data[0]
    connector.request_data = [
        (
            request_id,
            unscoped[start:end],
            scoped[start:end],
            blocks[start:end],
            groups[start:end],
        )
    ]
    dispatch = connector._get_connector_metadata().request_meta[request_id]
    dispatch.load_full_attn_count = 2 if shared else 0
    connector._rank_consistency = SimpleNamespace(
        submit_load=MagicMock(return_value=object()), wait_load=MagicMock()
    )
    connector.start_load_kv(SimpleNamespace())
    connector._rank_consistency.submit_load.assert_called_once()
    assert connector._rank_consistency.submit_load.call_args.kwargs == {
        "distribute_backend_load": shared
    }
    connector._rank_consistency.wait_load.assert_called_once()


def test_gqa_direct_load_keeps_all_rank_scoped_keys_in_one_task(direct_load_connector):
    connector = direct_load_connector
    connector.is_mla = False
    connector._rank_consistency = SimpleNamespace(
        submit_load=MagicMock(return_value=object()), wait_load=MagicMock()
    )
    connector.start_load_kv(SimpleNamespace())
    connector._rank_consistency.submit_load.assert_called_once()
    call = connector._rank_consistency.submit_load.call_args
    assert call.args[2] == [b"kv0", b"kv1", b"state@1", b"state@1"]
    assert call.kwargs == {"distribute_backend_load": False}
    connector._rank_consistency.wait_load.assert_called_once()


@pytest.mark.parametrize(
    "dcp_world_size,expected", [(1, [True, False]), (2, [False, False])]
)
def test_direct_load_disables_distribution_under_dcp(
    direct_load_connector, dcp_world_size, expected
):
    connector = direct_load_connector
    connector.dcp_world_size = dcp_world_size
    connector._state_group_ids = {1}
    connector._rank_consistency = SimpleNamespace(
        submit_load=MagicMock(return_value=object()), wait_load=MagicMock()
    )

    connector.start_load_kv(SimpleNamespace())

    calls = connector._rank_consistency.submit_load.call_args_list
    assert [call.kwargs["distribute_backend_load"] for call in calls] == expected


@pytest.mark.parametrize("layerwise", [False, True])
def test_alloc_dispatches_checkpoint_only_in_direct_mode(
    hla, state_connector, layerwise
):
    connector = state_connector
    connector.use_layerwise = layerwise
    req_meta = _restore_request_meta(hla)
    # Async allocation extends the state table with exactly the external-hit
    # blocks — no scratch tail, so the running slot is out of bounds here.
    req_meta.group_vllm_block_ids[1] = [21, 22]
    connector.requests_meta = {"req": req_meta}
    blocks = SimpleNamespace(get_block_ids=lambda: req_meta.group_vllm_block_ids)

    connector.update_state_after_alloc(
        SimpleNamespace(request_id="req"), blocks, num_external_tokens=8
    )

    if layerwise:
        assert connector._pending_async_load_dispatches == {}
        return

    dispatch = connector._pending_async_load_dispatches["req"]
    assert dispatch.load_async
    assert dispatch.load_block_ids == (
        [b"fa0", b"fa1", b"checkpoint"],
        [11, 12, 22],
    )
    assert dispatch.dump_block_ids == ([], [])

    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={},
        finished_req_ids=set(),
        preempted_req_ids=set(),
    )
    metadata = connector.build_connector_meta(output)
    assert metadata.request_meta["req"] is dispatch
    assert connector._pending_async_load_dispatches == {}

    output.scheduled_new_reqs = [
        SimpleNamespace(req_id="req", block_ids=req_meta.group_vllm_block_ids)
    ]
    output.num_scheduled_tokens = {"req": 1}
    resumed = connector.build_connector_meta(output).request_meta["req"]
    assert resumed.load_block_ids == ([], [])
    assert not resumed.load_async
    assert connector.request_finished_all_groups(
        SimpleNamespace(request_id="req"), req_meta.group_vllm_block_ids
    ) == (False, None)


def test_async_metadata_dispatches_all_requests_without_waiting(direct_load_connector):
    connector = direct_load_connector
    sync_data = connector.request_data[0]
    connector.request_data.append(("async-req", *sync_data[1:]))
    metadata = connector._get_connector_metadata()
    metadata.request_meta["req"].load_async = True
    metadata.request_meta["async-req"] = SimpleNamespace(
        load_async=True,
        load_full_attn_count=2,
        load_block_ids=(list(sync_data[1]), list(sync_data[3])),
    )

    def submit(
        store, requests, keys, shards, ptrs, *, distribute_backend_load, event_handle
    ):
        assert event_handle == 0
        return SimpleNamespace(request_id=next(iter(requests)))

    connector._rank_consistency = SimpleNamespace(
        submit_load=submit, wait_load=MagicMock()
    )
    connector.start_load_kv(SimpleNamespace())

    connector.device.synchronize.assert_not_called()
    connector._rank_consistency.wait_load.assert_not_called()
    assert set(connector._pending_hla_loads) == {"req", "async-req"}
    assert len(connector._pending_hla_loads["async-req"].tasks) == 2


def test_async_direct_load_waits_for_mla_and_state_before_completion(
    hla,
    direct_load_connector,
):
    connector = direct_load_connector
    connector._kv_cache_config = SimpleNamespace(needs_kv_cache_zeroing=True)
    connector._get_event_handle = MagicMock(return_value=17)
    connector.device.destroy_event_handle = MagicMock()
    dispatch = connector._get_connector_metadata().request_meta["req"]
    dispatch.load_async = True
    done = set()
    waits = []

    def submit(
        store, requests, keys, shards, ptrs, *, distribute_backend_load, event_handle
    ):
        assert event_handle == 17
        return SimpleNamespace(label="mla" if distribute_backend_load else "state")

    def wait_load(task):
        assert task.label in done
        waits.append(task.label)

    connector._rank_consistency = SimpleNamespace(
        submit_load=submit,
        check_load=lambda task: task.label in done,
        wait_load=wait_load,
    )
    connector.start_load_kv(SimpleNamespace())
    connector.device.synchronize.assert_not_called()
    assert connector.get_finished(set()) == (None, None)
    assert not waits

    done.add("mla")
    assert connector.get_finished(set()) == (None, None)
    assert waits == ["mla"]
    connector.device.destroy_event_handle.assert_not_called()

    done.add("state")
    assert connector.get_finished({"req"}) == (None, {"req"})
    connector._get_event_handle.assert_called_once_with()
    connector.device.destroy_event_handle.assert_called_once_with(17)
    assert waits == ["mla", "state"]
    assert not connector._pending_hla_loads
    assert not connector._invalid_block_ids
    hla.ucmmetrics.update_stats.assert_called_with(
        {
            "load_bytes_total": 160,  # 2 MLA blocks * 64 + 2 state * 16
            "load_blocks_num": 4,
            "load_requests_num": 1,
        }
    )
    assert connector.get_finished({"req", "sync-req"}) == (None, None)


def test_synchronous_finished_req_returns_no_async_completion(
    direct_load_connector,
):
    assert direct_load_connector.get_finished({"req"}) == (None, None)


def test_async_direct_load_failure_drains_remaining_state(direct_load_connector):
    connector = direct_load_connector
    connector._get_connector_metadata().request_meta["req"].load_async = True
    done = {"mla"}

    def submit(
        store, requests, keys, shards, ptrs, *, distribute_backend_load, event_handle
    ):
        return SimpleNamespace(label="mla" if distribute_backend_load else "state")

    def wait(task):
        if task.label == "mla":
            raise RuntimeError("MLA load failed")
        assert task.label in done

    connector._rank_consistency = SimpleNamespace(
        submit_load=submit,
        check_load=lambda task: task.label in done,
        wait_load=wait,
    )
    connector.start_load_kv(SimpleNamespace())

    assert connector.get_finished(set()) == (None, None)
    assert "req" in connector._pending_hla_loads

    done.add("state")
    results = connector.get_transfer_results(set())
    assert results.finished_recving == {"req"}
    assert results.failed_recving == {"req"}
    assert not results.finished_sending
    assert not connector._pending_hla_loads
    assert not connector._invalid_block_ids
    connector._connector_worker_meta.mark_failed.assert_called_with("req")


def test_async_direct_load_submit_failure_does_not_use_flat_block_ids(
    direct_load_connector,
):
    connector = direct_load_connector
    connector._get_connector_metadata().request_meta["req"].load_async = True

    def submit(*args, **kwargs):
        raise RuntimeError("submit failed")

    connector._rank_consistency = SimpleNamespace(submit_load=submit)
    connector.start_load_kv(SimpleNamespace())

    # An immediate submit failure completes the request in the same call:
    # it lands in _finished_async_load_req_ids, then flows through
    # get_transfer_results as failed_recving without flat block ids.
    results = connector.get_transfer_results(set())
    assert results.finished_recving == {"req"}
    assert results.failed_recving == {"req"}
    assert not results.finished_sending
    assert not connector._invalid_block_ids
    connector._connector_worker_meta.mark_failed.assert_called_with("req")


def test_async_direct_load_event_failure_does_not_stop_batch(direct_load_connector):
    connector = direct_load_connector
    connector._kv_cache_config = SimpleNamespace(needs_kv_cache_zeroing=True)
    connector._get_event_handle = MagicMock(
        side_effect=[RuntimeError("device synchronization failed"), 17]
    )
    connector.device.destroy_event_handle = MagicMock()
    metadata = connector._get_connector_metadata()
    dispatch = metadata.request_meta["req"]
    dispatch.load_async = True
    metadata.request_meta["next"] = dispatch
    connector.request_data.append(("next", *connector.request_data[0][1:]))

    connector._rank_consistency = SimpleNamespace(
        submit_load=MagicMock(side_effect=lambda *args, **kwargs: object()),
        check_load=MagicMock(return_value=True),
        wait_load=MagicMock(),
    )
    connector.start_load_kv(SimpleNamespace())

    assert connector._get_event_handle.call_count == 2
    assert set(connector._pending_hla_loads) == {"next"}
    submissions = connector._rank_consistency.submit_load.call_args_list
    assert [set(call.args[1]) for call in submissions] == [{"next"}, {"next"}]
    assert [call.kwargs["event_handle"] for call in submissions] == [17, 17]

    results = connector.get_transfer_results(set())
    assert results.finished_recving == {"req", "next"}
    assert results.failed_recving == {"req"}
    connector._connector_worker_meta.mark_failed.assert_called_once_with("req")
    connector.device.destroy_event_handle.assert_called_once_with(17)


@pytest.mark.parametrize(
    "is_mla,group_id,dcp_world_size,expected",
    [
        (True, 0, 1, True),
        # DCP re-keys full attention per dcp rank: private keys, no sharing.
        (True, 0, 2, False),
        (True, 1, 1, False),
        (False, 0, 1, False),
    ],
)
def test_layerwise_load_distributes_only_shared_mla_group(
    hla, is_mla, group_id, dcp_world_size, expected
):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.is_mla = is_mla
    connector.dcp_world_size = dcp_world_size
    connector.layer_order = ["layer"]
    connector.layer_to_group = {"layer": group_id}
    connector.layer_to_slot = {"layer": 0}
    connector._submitted_positions = set()
    connector._submitted_group_slots = set()
    connector._failure_req_ids = set()
    connector._load_bytes_by_pair = defaultdict(int)
    connector.load_tasks = defaultdict(dict)
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(MLAAttentionSpec()),
            group(MambaSpec(mamba_cache_mode="align")),
        ]
    )
    connector._state_group_ids = hla.state_group_ids(connector._kv_cache_config)
    metadata = hla.UCMConnectorMetadata(request_meta={})
    connector._get_connector_metadata = lambda: metadata
    connector.request_data = [("req", [b"key"], [b"scoped"], [10], [group_id])]
    connector.store = object()
    layout = hla.HybridLinearAttentionLayout.__new__(hla.HybridLinearAttentionLayout)
    layout.extract_layer_addrs = lambda name, blocks: np.array([[10]], dtype=np.uint64)
    layout.layer_column_bytes = {"layer": 16}
    connector.kv_cache_layout = layout
    task = object()
    connector._rank_consistency = SimpleNamespace(
        submit_load=MagicMock(return_value=task)
    )
    connector._submit_layer_load(0)
    assert connector._rank_consistency.submit_load.call_args.kwargs == {
        "distribute_backend_load": expected
    }
    assert connector.load_tasks[(group_id, 0)]["req"] is task
    assert connector._load_bytes_by_pair[(group_id, 0)] == 16


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"layers": ["new"]}, ["new"]),
        ({"shared_by": ["old"]}, ["old"]),
        ({"layers": ["new"], "shared_by": ["old"]}, ["new"]),
        ({"layers": [], "shared_by": ["old"]}, []),
        ({"layers": None, "shared_by": ["old"]}, ["old"]),
        ({"shared_by": None}, []),
        ({"layers": None, "shared_by": None}, []),
        ({"layers": ("a", "b")}, ("a", "b")),
        ({}, []),
    ],
)
def test_tensor_layer_names_preserve_values_and_handle_none(hla, fields, expected):
    result = hla._kv_cache_tensor_layers(SimpleNamespace(**fields))
    assert result == expected
    assert isinstance(result, type(expected))


@pytest.mark.parametrize(
    "layer_name,expected",
    [
        ("model.layers.0.linear_attn.raw_key", "raw_key"),
        # Engine QSA owner name: dotted segment is raw_key_cache, not raw_key.
        ("model.layers.0.indexer.raw_key_cache", "raw_key"),
        ("model.layers.0.linear_attn.k_compress", "compressed"),
        ("model.layers.0.linear_attn.ple_state", "ple"),
        ("model.layers.0.self_attn.attn", ""),
        ("model.layers.0.linear_attn.raw_keypad", ""),
    ],
)
def test_blnhc_layer_role(hla, layer_name, expected):
    assert hla.blnhc_layer_role(layer_name) == expected


def test_blnhc_group_role_requires_every_layer(hla):
    assert hla.blnhc_group_role(["model.layers.0.linear_attn.ple_state"]) == "ple"
    assert (
        hla.blnhc_group_role(
            [
                "model.layers.0.self_attn.attn",
                "model.layers.0.linear_attn.k_compress",
            ]
        )
        == ""
    )


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, True),
        ({"prefix_cacheable": False}, False),
        ({"participates_in_prefix_caching": False}, False),
        ({"prefix_cacheable": True, "participates_in_prefix_caching": False}, False),
        ({"prefix_cacheable": False, "participates_in_prefix_caching": True}, False),
        ({"prefix_cacheable": True, "participates_in_prefix_caching": True}, True),
    ],
)
def test_prefix_eligibility_checks_both_descriptor_versions(hla, fields, expected):
    assert hla.participates_in_prefix_caching(KVCacheSpec(**fields)) is expected


def test_nested_uniform_prefix_eligibility(hla):
    tail = KVCacheSpec(prefix_cacheable=False)
    nested = UniformTypeKVCacheSpecs(kv_cache_specs={"tail": tail})
    outer = UniformTypeKVCacheSpecs(
        kv_cache_specs={"attention": FullAttentionSpec(), "nested": nested}
    )
    assert not hla.participates_in_prefix_caching(outer)
    tail.prefix_cacheable = True
    assert hla.participates_in_prefix_caching(outer)


def test_manager_reads_the_engine_hash_block_size(hla):
    config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=8), "mla"),
            group(MambaSpec(block_size=8, mamba_cache_mode="align"), "gdn"),
        ]
    )
    hasher = MagicMock(return_value=b"seed")
    hasher.make_request_block_hasher.return_value = MagicMock(return_value=[])
    vllm_config = _cp_vllm_config()

    # 0.30 shape: KVCacheConfig carries no hash_block_size, so partial stays off.
    plain = hla.KVCacheGroupManager(config, vllm_config, hasher, b"base")
    assert plain.prefix_match_unit == 8
    assert plain.enable_partial is False

    # The engine's resolved granularity enables partial hits.
    config.hash_block_size = 4
    resolved = hla.KVCacheGroupManager(config, vllm_config, hasher, b"base")
    assert resolved.prefix_match_unit == 4
    assert resolved.enable_partial is True

    # A match unit equal to the LCM leaves nothing finer to hit.
    config.hash_block_size = 8
    explicit = hla.KVCacheGroupManager(config, vllm_config, hasher, b"base")
    assert explicit.prefix_match_unit == 8
    assert explicit.enable_partial is False


def test_tail_is_excluded_from_hashes_and_lcm_without_renumbering(hla):
    config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=4), "mla"),
            group(KVCacheSpec(block_size=7, prefix_cacheable=False), "tail"),
            group(MambaSpec(block_size=6, mamba_cache_mode="align"), "gdn"),
        ]
    )
    hasher = MagicMock(return_value=b"seed")
    hash_request = MagicMock(return_value=[b"a", b"b", b"c"])
    hasher.make_request_block_hasher.return_value = hash_request
    manager = hla.KVCacheGroupManager(config, _cp_vllm_config(), hasher, b"base")
    assert manager.lcm_block_size == 12
    assert [g.group_id for g in manager.full_attn_groups] == [0]
    assert [g.group_id for g in manager.non_prefix_groups] == [1]
    assert [g.group_id for g in manager.state_groups] == [2]
    assert manager.compute_all_group_block_ids(
        SimpleNamespace(all_token_ids=list(range(12)))
    ) == [[b"a", b"b", b"c"], [], [b"", b""]]
    hash_request.assert_called_once()


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, 1),
        ({"compress_ratio": 4}, 4),
        ({"tokens_per_state": 2, "compress_ratio": 4}, 2),
    ],
)
def test_compression_field_fallback(hla, fields, expected):
    assert (
        hla.HybridLinearAttentionLayout._tokens_per_state(KVCacheSpec(**fields))
        == expected
    )


def _glm_detection_layout(hla, hf_fields):
    specs = {
        "mla": MLAAttentionSpec(tokens_per_state=1),
        "indexer": MLAAttentionSpec(tokens_per_state=4),
    }
    config = SimpleNamespace(
        kv_cache_tensors=[SimpleNamespace(layers=["mla", "indexer", "state"])],
        kv_cache_groups=[
            group(UniformTypeKVCacheSpecs(kv_cache_specs=specs), *specs),
            group(MambaSpec(mamba_cache_mode="align"), "state"),
        ],
    )
    layout = hla.HybridLinearAttentionLayout()
    layout.kv_cache_config = config
    layout.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(**hf_fields))
    )
    return layout


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"architectures": ["Glm5NextForConditionalGeneration"]}, True),
        ({"architectures": ["OtherModel", "Glm5NextForConditionalGeneration"]}, True),
        ({"architectures": ["Glm5NextForCausalLM"]}, False),
        ({"architectures": ["OtherHybridForConditionalGeneration"]}, False),
        ({"architectures": ["Glm5NextForConditionalGenerationExtra"]}, False),
        ({"architectures": []}, False),
        ({"architectures": None}, False),
        ({}, False),
    ],
)
def test_glm_detection_uses_exact_supported_architecture(hla, fields, expected):
    layout = _glm_detection_layout(hla, fields)
    assert layout._has_glm53_layout(layout.kv_cache_config) is expected


@pytest.mark.parametrize("tag", [None, "other_model", "glm5_next"])
def test_similar_structure_and_spec_tags_do_not_override_other_architecture(hla, tag):
    layout = _glm_detection_layout(
        hla, {"architectures": ["OtherHybridForConditionalGeneration"]}
    )
    specs = layout.kv_cache_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    for spec in specs.values():
        spec.model_version = tag
    assert not layout._has_glm53_layout(layout.kv_cache_config)


@pytest.mark.parametrize(
    "device,expected", [("npu", True), ("cuda", True), ("cpu", False)]
)
def test_glm_detection_preserves_platform_guard(hla, device, expected):
    layout = _glm_detection_layout(
        hla, {"architectures": ["Glm5NextForConditionalGeneration"]}
    )
    hla.current_platform.device_type = device
    hla.current_platform.is_cuda_alike = lambda: device == "cuda"
    assert layout._has_glm53_layout(layout.kv_cache_config) is expected


def test_glm_detection_requires_allocations(hla):
    layout = _glm_detection_layout(
        hla, {"architectures": ["Glm5NextForConditionalGeneration"]}
    )
    layout.kv_cache_config.kv_cache_tensors = []
    assert not layout._has_glm53_layout(layout.kv_cache_config)


def test_supported_architecture_selects_ascend_layout(hla):
    layout = _glm_detection_layout(
        hla, {"architectures": ["Glm5NextForConditionalGeneration"]}
    )
    layout._build_glm53_ascend_layout = MagicMock()
    caches = {"mla": object()}
    layout._build_layout(caches)
    layout._build_glm53_ascend_layout.assert_called_once_with(caches)


def test_supported_architecture_explicitly_rejects_cuda(hla):
    layout = _glm_detection_layout(
        hla, {"architectures": ["Glm5NextForConditionalGeneration"]}
    )
    hla.current_platform.device_type = "cuda"
    hla.current_platform.is_cuda_alike = lambda: True
    with pytest.raises(
        NotImplementedError, match="CUDA KV cache layout is not supported"
    ):
        layout._build_layout({})


@pytest.mark.parametrize(
    "architecture", ["OtherHybridForConditionalGeneration", "Glm5NextForCausalLM"]
)
def test_other_architectures_keep_generic_cuda_path(hla, architecture):
    layout = _glm_detection_layout(hla, {"architectures": [architecture]})
    hla.current_platform.device_type = "cuda"
    hla.current_platform.is_cuda_alike = lambda: True
    layout._build_glm53_ascend_layout = MagicMock()
    # Exercise the generic dispatch branch without requiring physical tensors.
    layout._collect_shared_tensor_info = MagicMock(return_value=([], []))
    layout._build_layout({})
    layout._collect_shared_tensor_info.assert_called_once()
    layout._build_glm53_ascend_layout.assert_not_called()


def test_empty_rope_is_skipped_before_contiguity_checks(hla):
    layout = hla.HybridLinearAttentionLayout()
    layout.num_blocks = 2
    key = FakeTensor(1000, (4, 2, 4), (8, 4, 1))
    rope = FakeTensor(2000, (4, 2, 0), (8, 4, 1))
    rows = layout._build_glm53_ascend_row(
        "mla",
        {"mla": (key, rope)},
        SimpleNamespace(size=64),
        KVCacheSpec(page_size_bytes=32),
    )
    assert len(rows) == 1
    segment = rows[0]
    assert (
        segment.ptr,
        segment.copy_size,
        segment.block_stride,
        segment.buffer_size,
    ) == (
        1000,
        32,
        32,
        64,
    )


def test_padded_state_copies_only_live_bytes(hla):
    layout = hla.HybridLinearAttentionLayout()
    layout.num_blocks = 2
    rows = layout._build_glm53_ascend_row(
        "gdn",
        {"gdn": FakeTensor(1000, (2, 2, 3), (16, 3, 1))},
        SimpleNamespace(size=64),
        KVCacheSpec(page_size_bytes=32),
    )
    assert (rows[0].copy_size, rows[0].block_stride, rows[0].buffer_size) == (
        12,
        32,
        44,
    )


def test_nonempty_noncontiguous_view_is_rejected(hla):
    layout = hla.HybridLinearAttentionLayout()
    layout.num_blocks = 2
    with pytest.raises(ValueError, match="Non-contiguous Ascend KV block"):
        layout._build_glm53_ascend_row(
            "mla",
            {"mla": FakeTensor(1000, (2, 2, 3), (16, 4, 1))},
            SimpleNamespace(size=64),
            KVCacheSpec(page_size_bytes=32),
        )


@pytest.mark.parametrize("compressed_first", [False, True])
def test_glm_families_preserve_column_order_and_pad_rows(hla, compressed_first):
    specs = {
        "mla0": MLAAttentionSpec(page_size_bytes=16, tokens_per_state=1),
        "mla1": MLAAttentionSpec(page_size_bytes=16, tokens_per_state=1),
        "index": MLAAttentionSpec(page_size_bytes=16, tokens_per_state=4),
    }
    names = ["index", "mla0", "mla1"] if compressed_first else ["mla0", "index", "mla1"]
    layout = hla.HybridLinearAttentionLayout()
    layout.num_blocks = 2
    layout.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(UniformTypeKVCacheSpecs(kv_cache_specs=specs), *names),
            group(KVCacheSpec(page_size_bytes=16, prefix_cacheable=False), "tail"),
            group(MambaSpec(page_size_bytes=16), "gdn"),
        ],
        kv_cache_tensors=[
            SimpleNamespace(layers=[name], size=32, block_stride=16)
            for name in [*names, "tail", "gdn"]
        ],
    )

    def tensor(ptr):
        return FakeTensor(ptr, (2, 2), (8, 1))

    layout._build_glm53_ascend_layout(
        {
            "mla0": tensor(1000),
            "mla1": tensor(3000),
            "index": tensor(2000),
            "gdn": (tensor(5000), tensor(5004)),
        }
    )
    first = [2000, 1000] if compressed_first else [1000, 2000]
    second = [0, 3000] if compressed_first else [3000, 0]
    assert layout.base_ptrs.tolist() == [*first, 5000, 5004, *second, 0, 0]
    assert layout.row_tensor_size_lists == [[4, 4, 4, 4], [4, 4, 4, 4]]
    assert layout.row_shard_sizes == [16, 16]
    assert set(layout.group_layouts) == {0, 2}
    assert layout.preload_all_rows and layout.save_after_forward
    assert layout.layer_name_to_row["mla1"] == 1
    assert "tail" not in layout.layer_name_to_row
    addresses = layout._extract_group_addrs([1, 1], [0, 2])
    assert addresses[0].tolist() == [
        first[0] + 16,
        first[1] + 16,
        0,
        0,
        *[value + 16 if value else 0 for value in second],
        0,
        0,
    ]
    assert addresses[1].tolist() == [0, 0, 5016, 5020, 0, 0, 0, 0]
    np.testing.assert_array_equal(
        layout._extract_group_addrs([1, 1], [0, 2], layout.row_slices[1]),
        addresses[:, 4:],
    )


def test_group_address_validation_and_empty_batch(hla):
    layout = hla.HybridLinearAttentionLayout()
    layout.base_ptrs = np.array([1000], dtype=np.uint64)
    layout.group_layouts = {0: (layout.base_ptrs, np.array([16], dtype=np.uint64))}
    with pytest.raises(ValueError, match="lengths differ"):
        layout._extract_group_addrs([1], [])
    with pytest.raises(ValueError, match="No hybrid physical layout"):
        layout._extract_group_addrs([1], [5])
    empty = layout._extract_group_addrs([], [])
    assert empty.shape == (0, 1)
    assert empty.flags.c_contiguous


@pytest.fixture
def save_connector(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector._metadata_factory = hla.UCMConnectorMetadata
    specs = {
        "attn0": FullAttentionSpec(),
        "state2": MambaSpec(),
        "attn3": FullAttentionSpec(),
        "index4": MLAAttentionSpec(tokens_per_state=4),
        "state9": MambaSpec(),
        "attn8": FullAttentionSpec(),
        "tail100": KVCacheSpec(prefix_cacheable=False),
    }
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[group(spec, name) for name, spec in specs.items()]
    )
    connector.kv_cache_layout = SimpleNamespace(save_after_forward=False)
    connector.layer_name_to_id = {
        "attn0": 0,
        "state2": 2,
        "attn3": 3,
        "index4": 4,
        "state9": 9,
        "attn8": 8,
        "tail100": 100,
    }
    connector.layer_name_to_row = {
        "attn0": 0,
        "state2": 0,
        "attn3": 1,
        "index4": 1,
        "state9": 2,
        "attn8": 3,
        "tail100": 0,
    }
    connector.row_ids = [0, 1, 2, 3]
    connector.commit_row_id = 3
    return connector


def test_row_saves_wait_for_last_component_and_exclude_commit(save_connector):
    # index4 cannot be a callback; tail100 must not delay row 0.
    # state9 has no subsequent callback, so row 2 stays for post-forward.
    assert save_connector._plan_row_saves() == {"attn3": [0], "attn8": [1]}


def test_no_attention_callback_leaves_rows_for_post_forward(save_connector):
    save_connector._kv_cache_config.kv_cache_groups = [
        group(MambaSpec(), name) for name in save_connector.layer_name_to_row
    ]
    assert save_connector._plan_row_saves() == {}


def test_glm_saves_are_all_deferred(save_connector):
    save_connector.kv_cache_layout.save_after_forward = True
    assert save_connector._plan_row_saves() == {}


@pytest.mark.parametrize("already_saved", [set(), {0, 1}])
def test_post_forward_backfills_rows_before_commit(save_connector, already_saved):
    connector = save_connector
    events = []
    metadata = connector._metadata_factory(request_meta={})
    connector._connector_metadata = metadata
    connector._get_connector_metadata = lambda: metadata
    connector._dumped_row_ids = set(already_saved)
    connector.dump_tasks = {}
    connector._dump_transfer_data = (None, None, None, {"req"})
    connector._layerwise_save_bytes = 0
    connector.is_save = True
    connector.enable_event_sync = False
    connector._rank_consistency = SimpleNamespace(
        finish_dump=lambda requests: events.append(("finish", requests))
    )

    def submit(row, meta):
        assert meta is metadata
        events.append(("submit", row))
        connector._dumped_row_ids.add(row)

    connector._submit_dump_row = submit
    connector._wait_dump_rows = lambda rows: events.append(("wait", rows))
    connector.wait_for_save()
    assert events == [
        *(("submit", row) for row in [0, 1, 2] if row not in already_saved),
        ("wait", [0, 1, 2]),
        ("submit", 3),
        ("wait", [3]),
        ("finish", {"req"}),
    ]
    assert connector._dump_transfer_data is None
    assert not connector.is_save


@pytest.mark.parametrize("is_mla", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("is_dump", [False, True])
def test_rank_scoping_keeps_keys_blocks_and_groups_paired(hla, is_mla, rank, is_dump):
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.tp_rank = rank
    connector.tp_size = 2
    connector.is_mla = is_mla
    connector.request_hasher = lambda key: b"rank1:" + key
    result = connector._scope_blocks([b"mla", b"gdn"], [11, 22], [0, 2], 1, is_dump)
    selected = [1] if is_mla and rank == 1 and is_dump else [0, 1]
    expected_keys = [b"mla", b"gdn"]
    expected_scoped = [
        b"mla" if is_mla or rank == 0 else b"rank1:mla",
        b"gdn" if rank == 0 else b"rank1:gdn",
    ]
    assert result == tuple(
        [values[index] for index in selected]
        for values in [expected_keys, expected_scoped, [11, 22], [0, 2]]
    )


def test_null_filter_keeps_group_pairing(hla):
    keys, blocks, groups = [], [], []
    hla.extend_non_null(keys, blocks, groups, [b"a", b"b", b"c"], [3, 0, 5], 7)
    assert (keys, blocks, groups) == ([b"a", b"c"], [3, 5], [7, 7])


@pytest.fixture
def state_connector(hla):
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.is_mla = True
    connector.group_manager = SimpleNamespace(
        num_groups=2,
        lcm_block_size=4,
        prefix_match_unit=2,
        groups_by_id=[
            SimpleNamespace(
                group_id=0,
                block_size=4,
                is_full_attention=True,
                is_mamba_align=False,
                is_state_hash=False,
            ),
            SimpleNamespace(
                group_id=1,
                block_size=4,
                is_full_attention=False,
                is_mamba_align=True,
                is_state_hash=True,
            ),
        ],
        compute_mamba_align_state_hash=MagicMock(return_value=b"checkpoint"),
        primary_hash_available=lambda seq_len, ids: (
            seq_len > 0 and seq_len % 4 == 0 and 0 <= seq_len // 4 - 1 < len(ids[0])
        ),
    )
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector._async_dump_req_ids = set()
    connector._pending_hla_loads = {}
    connector._failed_hla_loads = set()
    connector._finished_async_load_req_ids = set()
    connector.enable_pin_blocks = True
    connector._gpu_block_pool = None
    connector._next_dump_batch_id = 0
    connector._pinned_dump_batches = {}
    connector._num_workers = 1
    # These tests exercise the request-async load dispatch path.
    connector.use_prefetch = True
    return connector


@pytest.mark.parametrize(
    "seq_len,scheduled,table,reason,expected",
    [
        (8, 1, [21, 22, 23, 99, 100], "load", [22, 23]),
        (8, 4, [21, 22, 23, 99, 100], "load", [22, 23]),
        (8, 0, [21, 22, 99, 100], "load", [22]),
        (7, 1, [21, 22, 99, 100], "load", [22]),
        (8, 1, [21, 22, 22, 99, 100], "load", [22]),
        (8, 1, [21, 0, 23, 99, 100], "load", [23]),
        (8, 1, [21, 22, 0, 99, 100], "load", [22]),
        (8, 1, [21, 0, 0, 99, 100], "load", []),
        (8, 4, [21, 22, 23, 99, 100], "dump", [22]),
    ],
)
def test_state_restore_selects_checkpoint_and_running_not_scratch(
    hla, state_connector, seq_len, scheduled, table, reason, expected
):
    req_meta = hla.HLARequestMeta(
        group_vllm_block_ids=[[11, 12, 13], table],
        group_ucm_block_ids=[[b"a", b"b", b"c"], []],
    )
    keys, blocks, groups = [], [], []
    state_connector._append_mamba_align_state_block(
        keys, blocks, groups, req_meta, "req", 1, seq_len, reason, scheduled
    )
    assert blocks == expected
    assert keys == [b"checkpoint"] * len(expected)
    assert groups == [1] * len(expected)
    assert 99 not in blocks and 100 not in blocks
    if expected:
        state_connector.group_manager.compute_mamba_align_state_hash.assert_called_once_with(
            state_connector.group_manager.groups_by_id[1],
            seq_len,
            req_meta.group_ucm_block_ids,
        )
    else:
        state_connector.group_manager.compute_mamba_align_state_hash.assert_not_called()


@pytest.mark.parametrize("failure", ["missing_checkpoint", "missing_hash"])
def test_state_restore_without_checkpoint_slot_appends_nothing(
    hla, state_connector, failure
):
    # Without the checkpoint slot there is nothing worth restoring: a lone
    # running-slot seed would compute from state no future request could
    # reuse, so the whole state restore is skipped.
    tables = {
        "missing_checkpoint": [21],
        "missing_hash": [21, 22, 23],
    }
    if failure == "missing_hash":
        state_connector.group_manager.compute_mamba_align_state_hash.return_value = None
    req_meta = hla.HLARequestMeta(
        group_vllm_block_ids=[[], tables[failure]],
        group_ucm_block_ids=[[b"a", b"b"], []],
    )
    keys, blocks, groups = [b"existing"], [7], [0]
    state_connector._append_mamba_align_state_block(
        keys, blocks, groups, req_meta, "req", 1, 8, "load", 1
    )
    assert (keys, blocks, groups) == ([b"existing"], [7], [0])
    assert hla.logger.error.called


def test_state_restore_without_primary_hash_is_silent(hla, state_connector):
    # A boundary in the request's lookahead tail has no primary hash yet and
    # no reproducible key, so it is skipped without an error.
    state_connector.group_manager.compute_mamba_align_state_hash.return_value = None
    req_meta = hla.HLARequestMeta(
        group_vllm_block_ids=[[], [21, 22, 23]],
        group_ucm_block_ids=[[], []],
    )
    keys, blocks, groups = [b"existing"], [7], [0]
    state_connector._append_mamba_align_state_block(
        keys, blocks, groups, req_meta, "req", 1, 8, "load", 1
    )
    assert (keys, blocks, groups) == ([b"existing"], [7], [0])
    assert not hla.logger.error.called


def test_state_restore_tolerates_missing_running_slot(hla, state_connector):
    # The checkpoint restore (correctness) survives a running slot that is
    # out of bounds; only the promotion-seeding copy is skipped.
    req_meta = hla.HLARequestMeta(
        group_vllm_block_ids=[[], [21, 22]],
        group_ucm_block_ids=[[], []],
    )
    keys, blocks, groups = [b"existing"], [7], [0]
    state_connector._append_mamba_align_state_block(
        keys, blocks, groups, req_meta, "req", 1, 8, "load", 1
    )
    assert (keys, blocks, groups) == (
        [b"existing", b"checkpoint"],
        [7, 22],
        [0, 1],
    )
    hla.logger.error.assert_called_once()


def _restore_request_meta(hla, *, hbm_hits=0):
    return hla.HLARequestMeta(
        hbm_hit_block_num=hbm_hits,
        total_hit_block_num=2,
        num_token_ids=40,
        token_processed=8,
        group_ucm_block_ids=[
            [b"fa0", b"fa1", b"fa2", b"fa3"],
            [b"", b"", b"", b""],
        ],
        group_vllm_block_ids=[
            [11, 12, 13, 14],
            [21, 22, 23, 99, 100],
        ],
    )


@pytest.mark.parametrize("format_name", ["legacy_list", "resumed_flags", "resumed_set"])
@pytest.mark.parametrize("resumed", [False, True])
def test_cached_request_only_reloads_on_resume(
    hla, state_connector, format_name, resumed
):
    req_meta = _restore_request_meta(hla)
    state_connector.requests_meta = {"req": req_meta}
    if format_name == "legacy_list":
        cached = [
            SimpleNamespace(
                req_id="req",
                new_block_ids=(
                    tuple(list(ids) for ids in req_meta.group_vllm_block_ids)
                    if resumed
                    else ([], [])
                ),
                resumed_from_preemption=resumed,
            )
        ]
    else:
        cached = SimpleNamespace(
            req_ids=["req"],
            new_block_ids=[
                (
                    tuple(list(ids) for ids in req_meta.group_vllm_block_ids)
                    if resumed
                    else None
                )
            ],
        )
        if format_name == "resumed_flags":
            cached.resumed_from_preemption = [resumed]
        else:
            cached.resumed_req_ids = {"req"} if resumed else set()
    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req": 1},
        finished_req_ids=set(),
        preempted_req_ids=set(),
    )
    dispatch = state_connector.build_connector_meta(output).request_meta["req"]
    if resumed:
        assert dispatch.load_block_ids == (
            [b"fa0", b"fa1", b"checkpoint", b"checkpoint"],
            [11, 12, 22, 23],
        )
        assert dispatch.load_group_ids == [0, 0, 1, 1]
        assert not dispatch.load_async
    else:
        # Keep a positive external-hit count to ensure the continuation
        # gate, rather than the absence of a hit, prevents a reload.
        assert dispatch.load_block_ids == ([], [])
        assert dispatch.load_group_ids == []
        state_connector.group_manager.compute_mamba_align_state_hash.assert_not_called()


@pytest.mark.parametrize("hbm_hits", [0, 1, 2])
def test_new_request_restores_only_external_hit_increment(
    hla, state_connector, hbm_hits
):
    req_meta = _restore_request_meta(hla, hbm_hits=hbm_hits)
    state_connector.requests_meta = {"req": req_meta}
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=([11, 12, 13], [21, 22, 23, 99]))
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req": 1},
        finished_req_ids=set(),
        preempted_req_ids=set(),
    )
    dispatch = state_connector.build_connector_meta(output).request_meta["req"]
    if hbm_hits < 2:
        expected_attention_keys = [b"fa0", b"fa1"][hbm_hits:]
        expected_attention_blocks = [11, 12][hbm_hits:]
        assert dispatch.load_block_ids == (
            expected_attention_keys + [b"checkpoint", b"checkpoint"],
            expected_attention_blocks + [22, 23],
        )
        assert dispatch.load_group_ids == [0] * (2 - hbm_hits) + [1, 1]
    else:
        assert dispatch.load_block_ids == ([], [])
        state_connector.group_manager.compute_mamba_align_state_hash.assert_not_called()


@pytest.mark.parametrize(
    "new_tokens,expected",
    [
        (8, [16]),
        (14, []),
    ],
)
def test_dump_writes_state_only_when_step_ends_on_lcm_boundary(
    hla, state_connector, new_tokens, expected
):
    req_meta = _restore_request_meta(hla)
    state_connector._generate_hla_dispatch_meta(
        req_meta, new_tokens, ([], []), request_id="req", need_load=False
    )
    seq_lens = [
        call.args[1]
        for call in (
            state_connector.group_manager.compute_mamba_align_state_hash.call_args_list
        )
    ]
    assert seq_lens == expected


@pytest.mark.parametrize("scheduled_tokens", [4, 5])
def test_dump_uses_exact_engine_checkpoint_block(
    hla, state_connector, scheduled_tokens
):
    req_meta = _restore_request_meta(hla)
    req_meta.token_processed = 0
    state_connector.requests_meta = {"req": req_meta}
    state_connector._async_load_req_ids.add("req")
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=([11, 12], [21, 22]))
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req": scheduled_tokens},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={"req": [(1, 99, 4)]}
        ),
    )
    dispatch = state_connector.build_connector_meta(output).request_meta["req"]
    assert dispatch.dump_block_ids == ([b"fa0", b"checkpoint"], [11, 99])
    assert dispatch.dump_group_ids == [0, 1]
    assert dispatch.dump_full_attn_count == 1


def test_step_end_dump_does_not_swallow_smaller_engine_offer(hla, state_connector):
    # The step ends on the prompt's last LCM boundary while the engine only
    # offers the smaller internal checkpoint. The per-step dump must not
    # raise the watermark that suppresses the engine's offer.
    state_connector.group_manager.compute_mamba_align_state_hash = MagicMock(
        side_effect=lambda group, seq_len, ids: b"state-%d" % seq_len
    )
    req_meta = _restore_request_meta(hla)
    req_meta.token_processed = 0
    state_connector.requests_meta = {"req": req_meta}
    state_connector._async_load_req_ids.add("req")
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=([11, 12], [21, 22, 23]))
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req": 8},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={"req": [(1, 99, 4)]}
        ),
    )
    dispatch = state_connector.build_connector_meta(output).request_meta["req"]
    assert dispatch.dump_block_ids == (
        [b"fa0", b"fa1", b"state-8", b"state-4"],
        [11, 12, 22, 99],
    )
    assert dispatch.dump_group_ids == [0, 0, 1, 1]


def test_cuda_blhnc_store_aligns_io_without_padding_copy_lengths(hla):
    hla.current_platform.is_cuda = lambda: True
    connector = hla.UCMHybridLinearAttentionConnector()
    connector._kv_cache_config = SimpleNamespace(kv_cache_layout="BLHNC")
    connector.connector_configs = [
        {
            "ucm_connector_name": "UcmPipelineStore",
            "ucm_connector_config": {
                "store_pipeline": "Cache|Posix",
                "io_direct": True,
            },
        }
    ]
    connector._role = hla.KVConnectorRole.WORKER
    connector.is_mla = True
    connector._get_world_size = lambda: 1
    connector._configure_numa_placement = MagicMock()
    connector._set_default_shm_buffer_capacity = MagicMock(return_value="capacity")
    connector._validate_cache_capacity = MagicMock()
    connector._publish_block_size = MagicMock()
    connector._gc_owner = False
    connector.unique_id = "test"
    connector.blocks_per_chunk = 1
    connector.device_id = 0
    layout = SimpleNamespace(
        tensor_size_list=[30_400_000],
        shard_size=30_400_000,
        block_size=30_400_000,
        base_ptrs=np.array([4096]),
        buffer_sizes=np.array([30_400_000]),
    )

    config = connector._create_store(layout)
    connector._validate_cache_capacity.assert_called_once_with(
        "UcmPipelineStore", config, None, "capacity"
    )
    hla.export_kv_cache_metadata.assert_called_once_with(
        connector, "HLA", config, layout
    )

    assert config["tensor_size_list"] == [30_400_000]
    assert config["shard_size"] == config["block_size"] == 30_400_512
    connector._publish_block_size.assert_called_once_with(30_400_512)


@pytest.mark.parametrize("row_count", [2, 3])
def test_glm_preload_waits_all_state_rows_before_returning(
    hla, state_connector, row_count
):
    dispatch = state_connector._generate_hla_dispatch_meta(
        _restore_request_meta(hla), 1, ([], []), request_id="req"
    )
    metadata = hla.UCMConnectorMetadata(request_meta={"req": dispatch})
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector._get_connector_metadata = lambda: metadata
    connector.tp_rank = 0
    connector.tp_size = 1
    connector.is_mla = True
    connector._scope_blocks = state_connector._scope_blocks
    state_connector.tp_rank = 0
    state_connector.tp_size = 1
    connector.row_ids = list(range(row_count))
    connector._load_prefetch_rows = 0
    connector._row_shard_size = 16
    connector.load_tasks = defaultdict(dict)
    connector.request_data = []
    connector._failure_req_ids = set()
    connector._submitted_load_rows = set()
    connector._dumped_row_ids = set()
    connector._load_block_counts = {}
    connector._invalid_block_ids = set()
    connector._connector_worker_meta = SimpleNamespace(mark_failed=MagicMock())
    connector.store = object()
    events = []
    memory = {
        row: {22: b"old-checkpoint", 23: b"old-running", 99: b"scratch"}
        for row in connector.row_ids
    }

    def addresses(blocks, row, group_ids):
        assert blocks == [11, 12, 22, 23]
        assert group_ids == [0, 0, 1, 1]
        return np.array([[block] for block in blocks], dtype=np.uint64)

    connector.kv_cache_layout = SimpleNamespace(
        preload_all_rows=True, extract_block_addrs_for_row=addresses
    )
    connector.device = SimpleNamespace(synchronize=lambda: events.append(("sync",)))

    def submit(store, requests, keys, shards, ptrs):
        assert store is connector.store
        assert requests == {"req": dispatch.load_block_ids[0]}
        row = shards[0]
        assert shards == [row] * len(keys)
        events.append(("submit", row))
        return SimpleNamespace(row=row, keys=list(keys), blocks=ptrs[:, 0].tolist())

    def wait(task):
        events.append(("wait", task.row))
        # Fake the external DMA: pre-existing destination contents are
        # replaced only when this row's load is completed.
        for key, block in zip(task.keys, task.blocks):
            if block in memory[task.row]:
                memory[task.row][block] = key

    connector._rank_consistency = SimpleNamespace(submit_load=submit, wait_load=wait)
    connector.start_load_kv(SimpleNamespace())
    assert events == [
        ("sync",),
        *(("submit", row) for row in connector.row_ids),
        *(("wait", row) for row in connector.row_ids),
    ]
    assert not connector.load_tasks
    assert connector._layerwise_load_bytes == row_count * 4 * 16
    assert connector._layerwise_load_bytes_recorded
    # A consumer proceeding after start_load_kv sees both restored slots
    # for every row, while the unused speculative tail remains untouched.
    for values in memory.values():
        assert values == {22: b"checkpoint", 23: b"checkpoint", 99: b"scratch"}


def test_npu_flash_next_whole_store_columns(hla):
    columns, shard, block = hla.npu_flash_next_store_columns(
        12, 524288, 32768, 184320, False
    )
    assert columns == [524288] * 12 + [32768] * 12 + [184320]
    assert shard == block == 6868992


def test_npu_flash_next_layerwise_columns(hla):
    columns, shard, block = hla.npu_flash_next_store_columns(
        12, 524288, 32768, 184320, True
    )
    assert columns == [524288, 32768]
    assert shard == 557056
    assert block == 6684672


def test_npu_flash_next_column_owners(hla):
    whole = hla.npu_flash_next_column_owners(12, 0, [1, 2, 3], 4, False)
    assert whole[0] == {(index, 0) for index in range(24)}
    assert whole[1] == {(index, 0) for index in range(12)}
    assert whole[4] == {(24, 0)}
    layerwise = hla.npu_flash_next_column_owners(12, 0, [1], 4, True)
    assert layerwise[0] == {(type_id, slot) for type_id in (0, 1) for slot in range(12)}
    assert layerwise[1] == {(0, slot) for slot in range(12)}
    assert layerwise[4] == {(0, 0)}


def test_ple_stage_row_map_skips_null_and_duplicates(hla):
    assert hla.ple_stage_row_map([0, 7, 7, 3, 0]) == {7: 0, 3: 1}
    assert hla.ple_stage_row_map([]) == {}


def test_non_mamba_ple_is_a_state_group(hla):
    config = SimpleNamespace(
        kv_cache_layout="BLNHC",
        kv_cache_groups=[
            group(FullAttentionSpec(), "layers.0.self_attn"),
            group(FullAttentionSpec(), "layers.1.ple"),
        ],
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["layers.0.self_attn", "layers.1.linear"],
                layer_stride=200,
                block_stride=50,
            )
        ],
    )
    assert hla.state_group_ids(config) == {1}
    assert hla.group_state_flags(config, config.kv_cache_groups[1]) == (False, True)


def test_is_npu_layer_major_blnhc(hla):
    def config(name, tensors):
        return SimpleNamespace(kv_cache_layout=name, kv_cache_tensors=tensors)

    multi = SimpleNamespace(
        layers=["a", "b"], layer_stride=2104881696, block_stride=524288
    )
    assert hla.is_npu_layer_major_blnhc(config("BLNHC", [multi]))
    block_first = SimpleNamespace(
        layers=["a", "b"], layer_stride=100, block_stride=524288
    )
    assert not hla.is_npu_layer_major_blnhc(config("BLNHC", [block_first]))
    assert not hla.is_npu_layer_major_blnhc(config("LBNHC", [multi]))
    ple_only = SimpleNamespace(
        layers=["ple"], layer_stride=695070720, block_stride=184320
    )
    assert not hla.is_npu_layer_major_blnhc(config("BLNHC", [ple_only]))


@pytest.mark.parametrize(
    "architecture,device,expect_direct",
    [
        # The gate is platform-wide: on CUDA every architecture falls back to
        # direct mode -- including the text-only variants and unknown models
        # that an architecture allowlist would silently miss.
        ("Qwen3_5ForConditionalGeneration", "cuda", True),
        ("Qwen3_5ForCausalLM", "cuda", True),
        ("Glm5NextForConditionalGeneration", "cuda", True),
        ("Glm5NextForCausalLM", "cuda", True),
        ("Qwen4ExpForConditionalGeneration", "cuda", True),
        ("Qwen4ExpForCausalLM", "cuda", True),
        ("KimiK3ForConditionalGeneration", "cuda", True),
        ("KimiLinearForCausalLM", "cuda", True),
        ("UnknownForConditionalGeneration", "cuda", True),
        ("Qwen3_5ForConditionalGeneration", "npu", False),
        ("Glm5NextForConditionalGeneration", "npu", False),
        ("Qwen4ExpForConditionalGeneration", "npu", False),
        ("KimiK3ForConditionalGeneration", "npu", False),
        ("KimiLinearForCausalLM", "npu", False),
        ("UnknownForConditionalGeneration", "npu", False),
    ],
)
def test_layerwise_platform_gate_selects_direct_fallback(
    hla, architecture, device, expect_direct
):
    hla.current_platform.device_type = device
    hla.current_platform.is_cuda_alike = lambda: device == "cuda"
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        )
    )
    fallback_log = (
        hla.UCMHybridLinearAttentionLayerWiseConnector.layerwise_engine_config_error(
            config
        )
    )
    if expect_direct:
        assert fallback_log == (
            "Layerwise mode is not supported on "
            f"{device.upper()}; falling back to direct mode."
        )
    else:
        assert fallback_log is None


def test_checkpoint_windows_exclude_indexers_and_keep_mtp_and_tail(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    specs = {
        "linear0": MambaSpec(mamba_cache_mode="align"),
        "index0": MLAAttentionSpec(is_index_group_leader=False, tokens_per_state=4),
        "full0": MLAAttentionSpec(is_index_group_leader=True),
        "linear1": MambaSpec(mamba_cache_mode="align"),
        "index1": MLAAttentionSpec(is_index_group_leader=False, tokens_per_state=4),
        # Dense Kimi MLA leaves is_index_group_leader at its default False.
        "full1": MLAAttentionSpec(),
        "mtp_linear": MambaSpec(mamba_cache_mode="align"),
        "mtp_full": FullAttentionSpec(),
        "tail": MambaSpec(mamba_cache_mode="align"),
    }
    connector.layer_order = list(specs)
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[group(spec, name) for name, spec in specs.items()]
    )

    connector._build_checkpoint_windows()

    assert connector.checkpoint_windows == [
        ["linear0", "index0", "full0"],
        ["linear1", "index1", "full1"],
        ["mtp_linear", "mtp_full"],
        ["tail"],
    ]
    assert connector._checkpoint_to_window == {
        "full0": 0,
        "full1": 1,
        "mtp_full": 2,
    }


def test_checkpoint_windows_are_empty_for_a_linear_only_stage(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.layer_order = ["linear0", "linear1"]
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(MambaSpec(mamba_cache_mode="align"), name)
            for name in connector.layer_order
        ]
    )
    connector._build_checkpoint_windows()
    assert connector.checkpoint_windows == []
    assert connector._checkpoint_to_window == {}


@pytest.mark.parametrize("marker", ["legacy", "context", "dspark", "spec"])
def test_flash_next_layer_order_keeps_ple_before_checkpoint_and_mtp_last(hla, marker):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    names = ["full3", "linear2", "ple2", "mtp_full"]
    layout = SimpleNamespace(
        slot_shard_size=16,
        tensor_size_list=[16],
        num_slots=1,
        layer_anchors={name: object() for name in names},
        layer_name_to_id={
            "full3": 3,
            "linear2": 2,
            "ple2": 2,
            "mtp_full": 0,
        },
        layer_name_to_slot={name: 0 for name in names},
    )
    mtp_group = group(FullAttentionSpec(), "mtp_full")
    if marker == "legacy":
        mtp_group.is_eagle_group = True
    elif marker == "context":
        connector._vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(
                static_forward_context={
                    "mtp_full": SimpleNamespace(is_draft_layer=True)
                }
            )
        )
    elif marker == "spec":
        mtp_group.kv_cache_spec.is_draft = True
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(MambaSpec(mamba_cache_mode="align"), "linear2", "ple2"),
            group(FullAttentionSpec(), "full3"),
            mtp_group,
        ]
    )
    if marker == "dspark":
        connector._kv_cache_config.dspark_draft_only_group_ids = (2,)

    def register_common(_kv_caches):
        connector.layer_to_group = {
            "linear2": 0,
            "ple2": 0,
            "full3": 1,
            "mtp_full": 2,
        }
        connector.layer_to_slot = layout.layer_name_to_slot
        return layout, None, None

    connector._register_common = register_common
    connector._create_store_bound = MagicMock()
    connector._build_checkpoint_windows = MagicMock()

    connector.register_kv_caches({})

    assert connector.layer_order == ["linear2", "ple2", "full3", "mtp_full"]


def test_flash_next_layer_order_keeps_target_layers_when_stage_owns_no_draft(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    names = ["full1", "linear2", "ple2", "mtp_full"]
    layout = SimpleNamespace(
        slot_shard_size=16,
        tensor_size_list=[16],
        num_slots=1,
        num_hidden_layers=8,
        layer_anchors={name: object() for name in names},
        layer_name_to_id={
            "full1": 1,
            "linear2": 2,
            "ple2": 2,
            "mtp_full": 4,
        },
        layer_name_to_slot={name: 0 for name in names},
    )
    # The stage inherits the eagle flag but owns no draft layer: every id is
    # inside the target range, so nothing may move.
    flagged_group = group(FullAttentionSpec(), "full1", "mtp_full")
    flagged_group.is_eagle_group = True
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(MambaSpec(mamba_cache_mode="align"), "linear2", "ple2"),
            flagged_group,
        ]
    )

    def register_common(_kv_caches):
        connector.layer_to_group = {
            "linear2": 0,
            "ple2": 0,
            "full1": 1,
            "mtp_full": 1,
        }
        connector.layer_to_slot = layout.layer_name_to_slot
        return layout, None, None

    connector._register_common = register_common
    connector._create_store_bound = MagicMock()
    connector._build_checkpoint_windows = MagicMock()

    connector.register_kv_caches({})

    assert connector.layer_order == ["full1", "linear2", "ple2", "mtp_full"]


@pytest.mark.parametrize("legacy", [True, False])
def test_flash_next_layer_order_keeps_target_layers_in_a_mixed_mtp_group(hla, legacy):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    linear_names = [
        "linear0",
        "linear1",
        "linear2",
        "linear4",
        "linear5",
        "linear6",
    ]
    names = [*linear_names, "full3", "full7", "mtp_full"]
    layout = SimpleNamespace(
        slot_shard_size=16,
        tensor_size_list=[16],
        num_slots=1,
        num_hidden_layers=8,
        layer_anchors={name: object() for name in names},
        layer_name_to_id={
            "linear0": 0,
            "linear1": 1,
            "linear2": 2,
            "full3": 3,
            "linear4": 4,
            "linear5": 5,
            "linear6": 6,
            "full7": 7,
            "mtp_full": 8,
            # Mixed-group member that never gets anchored.
            "mtp_index": 8,
        },
        layer_name_to_slot={name: 0 for name in names},
    )
    # The eagle flag covers the target attention layers too.
    mixed_group = group(FullAttentionSpec(), "full3", "full7", "mtp_full", "mtp_index")
    if legacy:
        mixed_group.is_eagle_group = True
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            *[
                group(MambaSpec(mamba_cache_mode="align"), name)
                for name in linear_names
            ],
            mixed_group,
        ]
    )

    def register_common(_kv_caches):
        connector.layer_to_group = {name: 0 for name in linear_names}
        connector.layer_to_group.update({"full3": 1, "full7": 1, "mtp_full": 1})
        connector.layer_to_slot = layout.layer_name_to_slot
        return layout, None, None

    connector._register_common = register_common
    connector._create_store_bound = MagicMock()

    connector.register_kv_caches({})

    assert connector.layer_order == [
        "linear0",
        "linear1",
        "linear2",
        "full3",
        "linear4",
        "linear5",
        "linear6",
        "full7",
        "mtp_full",
    ]
    # full3's save hook batches only the layers before it.
    assert connector.checkpoint_windows == [
        ["linear0", "linear1", "linear2", "full3"],
        ["linear4", "linear5", "linear6", "full7"],
        ["mtp_full"],
    ]


def test_layer_hook_submits_own_load_before_waiting(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.need_load = True
    connector._connector_metadata = object()
    connector.kv_cache_layout = SimpleNamespace(ple_layer_name=None)
    connector.layer_order = ["linear0", "linear1", "linear2", "full3"]
    connector.layer_pos = {name: pos for pos, name in enumerate(connector.layer_order)}
    connector.layer_to_group = {name: 0 for name in connector.layer_order}
    connector.layer_to_group["full3"] = 1
    connector.layer_to_slot = {name: 0 for name in connector.layer_order}
    connector._waited_layers = set()
    connector._waited_group_slots = set()
    connector._record_load_bytes = MagicMock()
    events = []
    submitted = set()

    def submit(pos):
        if 0 <= pos < len(connector.layer_order) and pos not in submitted:
            submitted.add(pos)
            events.append(("submit", pos))

    connector._submit_layer_load = submit

    def record_wait(pair):
        events.append(("wait", pair))

    connector._wait_layer_load_pair = record_wait

    # A hook-order gap left full3's position unsubmitted when its wait fires.
    connector.wait_for_layer_load("full3")

    assert events == [("submit", 3), ("wait", (1, 0))]
    connector._record_load_bytes.assert_called_once()


def test_layer_hook_waits_same_layer_ple_once(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.need_load = True
    connector._connector_metadata = object()
    connector.kv_cache_layout = SimpleNamespace(ple_layer_name="ple2")
    connector.layer_order = ["linear2", "ple2"]
    connector.layer_pos = {"linear2": 0, "ple2": 1}
    connector.layer_name_to_id = {"linear2": 2, "ple2": 2}
    connector.layer_to_group = {"linear2": 0, "ple2": 1}
    connector.layer_to_slot = {"linear2": 0, "ple2": 0}
    connector._waited_layers = set()
    connector._waited_group_slots = set()
    events = []
    submitted = set()

    def submit(pos):
        if 0 <= pos < len(connector.layer_order) and pos not in submitted:
            submitted.add(pos)
            events.append(("submit", pos))

    connector._submit_layer_load = submit
    connector._wait_layer_load_pair = lambda pair: events.append(("wait", pair))

    connector.wait_for_layer_load("linear2")
    connector.wait_for_layer_load("linear2")

    # Position 0 was never submitted; the hook must submit before waiting.
    assert events == [
        ("submit", 0),
        ("wait", (0, 0)),
        ("submit", 1),
        ("wait", (1, 0)),
    ]
    assert connector._waited_layers == {"linear2", "ple2"}


def _start_load_connector(hla, windows):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.need_load = True
    connector.layer_order = [name for window in windows for name in window]
    connector.checkpoint_windows = windows
    connector.kv_cache_layout = SimpleNamespace(ple_layer_name=None)
    connector.device = SimpleNamespace(synchronize=MagicMock())
    connector._reset_transfer_state = MagicMock()
    connector._prepare_load_plan = MagicMock()
    connector._get_connector_metadata = MagicMock(
        return_value=hla.UCMConnectorMetadata(request_meta={})
    )
    connector._record_load_bytes = MagicMock()
    return connector


def test_ascend_start_load_prefetches_two_layers(hla):
    connector = _start_load_connector(hla, [["l0"], ["l1"], ["l2"], ["l3"]])
    events = []
    connector._submit_layer_load = lambda pos: events.append(("submit", pos))

    connector.start_load_kv(SimpleNamespace())

    assert events == [("submit", 0), ("submit", 1)]
    connector._record_load_bytes.assert_not_called()


def test_ascend_layer_load_pipelines_each_layer(hla):
    windows = [
        ["linear0", "full0"],
        ["linear1", "full1"],
        ["tail_linear"],
    ]
    connector = _start_load_connector(hla, windows)
    connector._connector_metadata = object()
    connector.layer_pos = {name: pos for pos, name in enumerate(connector.layer_order)}
    connector.layer_to_group = {name: 0 for name in connector.layer_order}
    connector.layer_to_slot = connector.layer_pos
    connector._submitted_positions = set()
    connector._submitted_group_slots = set()
    connector._waited_group_slots = set()
    connector._waited_layers = set()
    events = []

    def submit(pos):
        if (
            0 <= pos < len(connector.layer_order)
            and pos not in connector._submitted_positions
        ):
            connector._submitted_positions.add(pos)
            events.append(("submit", pos))

    connector._submit_layer_load = submit
    connector._wait_layer_load_pair = lambda pair: events.append(("wait", pair[1]))
    connector._record_load_bytes = lambda: events.append(("record",))

    connector.start_load_kv(SimpleNamespace())
    assert events == [("submit", 0), ("submit", 1)]

    connector.wait_for_layer_load("linear0")
    connector.wait_for_layer_load("linear0")
    assert events[2:] == [("wait", 0), ("submit", 2)]
    in_flight = {
        pos
        for pos in connector._submitted_positions
        if (0, pos) not in connector._waited_group_slots
    }
    assert in_flight == {1, 2}

    connector.wait_for_layer_load("full0")
    connector.wait_for_layer_load("linear1")
    connector.wait_for_layer_load("full1")
    connector.wait_for_layer_load("tail_linear")
    assert events == [
        ("submit", 0),
        ("submit", 1),
        ("wait", 0),
        ("submit", 2),
        ("wait", 1),
        ("submit", 3),
        ("wait", 2),
        ("submit", 4),
        ("wait", 3),
        ("wait", 4),
        ("record",),
    ]


def test_wait_for_save_submits_tail_without_checkpoint(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.need_load = False
    connector._connector_metadata = object()
    connector.layer_order = ["linear0", "full0", "tail0", "tail1"]
    connector.checkpoint_windows = [["linear0", "full0"], ["tail0", "tail1"]]
    connector._checkpoint_to_window = {"full0": 0}
    connector._dumped_layers = {"linear0", "full0"}
    connector._deferred_dump_layers = set()
    connector._dump_plan = None
    connector._dumped_group_slots = set()
    connector._submitted_group_slots = set()
    connector._waited_group_slots = set()
    connector._dump_tasks = []
    connector._async_dump_req_ids = set()
    connector._dump_batches = []
    connector._finished_dumping_req_ids = set()
    connector.is_save = False
    connector._ensure_dump_plan = MagicMock()
    dumped = []
    connector._submit_layer_dump = lambda name: dumped.append(name)
    connector._submit_unowned_slot_dumps = MagicMock()
    connector._submit_commit_dump = MagicMock()
    connector._reap_dump_batches = MagicMock()
    connector._register_dump_batch = MagicMock()
    connector._record_load_bytes = MagicMock()

    connector.wait_for_save()

    assert dumped == ["tail0", "tail1"]
    connector._reap_dump_batches.assert_called_once_with()
    connector._register_dump_batch.assert_called_once_with((), [], None)


def test_checkpoint_save_batches_window_and_defers_commit_layers(hla):
    connector = hla.UCMHybridLinearAttentionLayerWiseConnector()
    connector.checkpoint_windows = [
        ["linear0", "index0", "full0"],
        ["linear1", "full1"],
    ]
    connector._checkpoint_to_window = {"full0": 0, "full1": 1}
    connector._connector_metadata = object()
    connector._dumped_layers = set()
    connector._deferred_dump_layers = {"full0"}
    dumped = []

    def submit(name):
        dumped.append(name)
        connector._dumped_layers.add(name)

    connector._submit_layer_dump = submit
    connector.save_kv_layer("linear0", None, None)
    assert dumped == []

    connector.save_kv_layer("full0", None, None)
    connector.save_kv_layer("full0", None, None)
    assert dumped == ["linear0", "index0"]
    assert "full0" not in connector._dumped_layers

    connector.save_kv_layer("full1", None, None)
    connector.save_kv_layer("full1", None, None)
    assert dumped == ["linear0", "index0", "linear1", "full1"]


# ---------------------------------------------------------------------------
# Pure-PCP scoping: _scope_blocks dump grid and state namespaces.
#
# PCP policy (see UCMHybridLinearAttentionConnector._scope_blocks_pcp):
# replicated full attention spreads across the PCP axis on dump (MLA slice
# grid widens to tp_size x pcp_world_size, each TP position's non-MLA shard
# spreads across its PCP ranks) and is never sliced on load. State is not
# replicated: every rank stores its FULL section under its own (tp, pcp)
# namespace on dump and load alike -- the TP key (the scheduler's own ids at
# TP=1) with the pcp shard hasher on top for pcp ranks above 0. The policy
# does not depend on tp_size.
# ---------------------------------------------------------------------------


def _cp_scope_connector(
    hla,
    tp_rank,
    tp_size,
    pcp_rank,
    pcp_world_size,
    is_mla=True,
    state_group_ids=(1,),
):
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.tp_rank = tp_rank
    connector.tp_size = tp_size
    connector.is_mla = is_mla
    connector.pcp_rank = pcp_rank
    connector.pcp_world_size = pcp_world_size
    connector._stage_hasher = None
    connector._state_group_ids = set(state_group_ids)
    connector.request_hasher = lambda key: b"rk:" + key
    connector._pcp_shard_hasher = lambda key, p=pcp_rank: b"pcp%d:" % p + key
    return connector


def _cp_scope_ids(n_mla=12, n_kda=3):
    mla = [bytes([i]) for i in range(n_mla)]
    kda = [bytes([0x80 + i]) for i in range(n_kda)]
    return mla + kda, list(range(n_mla + n_kda)), [0] * n_mla + [1] * n_kda, n_mla


def test_scope_blocks_pcp_dump_slices_partition_the_grid(hla):
    """MLA dump slices over the tp x pcp grid are disjoint and complete."""
    ucm, vllm, groups, n = _cp_scope_ids()
    mla_ids = set(ucm[:n])
    seen = set()
    for pcp_rank in range(2):
        for tp_rank in range(4):
            connector = _cp_scope_connector(hla, tp_rank, 4, pcp_rank, 2)
            grid = 4 * 2
            g = pcp_rank * 4 + tp_rank
            expected = ucm[n * g // grid : n * (g + 1) // grid]
            _, scoped, _, _ = connector._scope_blocks(ucm, vllm, groups, n, True)
            rank_mla = [key for key in scoped if key in mla_ids]
            assert rank_mla == expected
            assert not seen & set(rank_mla)
            seen.update(rank_mla)
    assert seen == mla_ids


def test_scope_blocks_pcp_keeps_kda_whole_per_tp_pcp_namespace(hla):
    """TP>1+PCP: KDA is sharded over the TP x PCP grid, so every rank dumps
    and loads its FULL section under its own namespace -- pcp rank 0 keeps
    the TP key, the other pcp ranks hash on top of it; nothing is sliced."""
    ucm, vllm, groups, n = _cp_scope_ids()
    kda_raw = ucm[n:]
    for tp_rank in (0, 1):
        seen_scoped = set()
        for pcp_rank in (0, 1):
            connector = _cp_scope_connector(hla, tp_rank, 4, pcp_rank, 2)
            context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, n, True
            )
            grid = 4 * 2
            g = pcp_rank * 4 + tp_rank
            mla_len = n * (g + 1) // grid - n * g // grid
            tp_scoped = kda_raw if tp_rank == 0 else [b"rk:" + key for key in kda_raw]
            expected = (
                tp_scoped
                if pcp_rank == 0
                else [b"pcp%d:" % pcp_rank + key for key in tp_scoped]
            )
            assert context[mla_len:] == kda_raw
            assert scoped[mla_len:] == expected
            assert scoped_vllm[mla_len:] == vllm[n:]
            assert scoped_groups[mla_len:] == groups[n:]
            seen_scoped.update(scoped[mla_len:])
            # Load scopes identically: full MLA set + this rank's section.
            _, scoped_load, scoped_vllm_load, scoped_groups_load = (
                connector._scope_blocks(ucm, vllm, groups, n, False)
            )
            assert scoped_load[:n] == ucm[:n]
            assert scoped_load[n:] == expected
            assert scoped_vllm_load == vllm
            assert scoped_groups_load == groups
        # The two PCP ranks never share a state key.
        assert len(seen_scoped) == 2 * len(kda_raw)


def test_scope_blocks_pcp_loads_are_never_sliced(hla):
    """Every PCP rank loads the full MLA set plus its own KDA namespace."""
    ucm, vllm, groups, n = _cp_scope_ids()
    for pcp_rank in (0, 1):
        connector = _cp_scope_connector(hla, 1, 4, pcp_rank, 2)
        _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, n, False
        )
        assert scoped[:n] == ucm[:n]
        tp_scoped = [b"rk:" + key for key in ucm[n:]]
        assert scoped[n:] == (
            tp_scoped
            if pcp_rank == 0
            else [b"pcp%d:" % pcp_rank + key for key in tp_scoped]
        )
        assert scoped_vllm == vllm
        assert scoped_groups == groups


def test_scope_blocks_without_pcp_matches_tp_only_scoping(hla):
    """pcp_world_size=1 keeps the historical TP-only behavior."""
    ucm, vllm, groups, n = _cp_scope_ids()
    connector = _cp_scope_connector(hla, 1, 4, 0, 1)
    _, scoped, _, _ = connector._scope_blocks(ucm, vllm, groups, n, True)
    start, end = n * 1 // 4, n * 2 // 4
    assert scoped[: end - start] == ucm[start:end]
    assert scoped[end - start :] == [b"rk:" + key for key in ucm[n:]]


def test_scope_blocks_non_mla_pcp_spreads_dump_across_pcp_ranks(hla):
    ucm = [b"a", b"b"]
    vllm, groups = [11, 22], [0, 0]
    scoped_by_pcp = []
    for pcp_rank in (0, 1):
        connector = _cp_scope_connector(hla, 1, 4, pcp_rank, 2, is_mla=False)
        context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, 0, True
        )
        expected = ucm[pcp_rank : pcp_rank + 1]
        assert context == expected
        assert scoped == [b"rk:" + key for key in expected]
        assert scoped_vllm == vllm[pcp_rank : pcp_rank + 1]
        assert scoped_groups == groups[pcp_rank : pcp_rank + 1]
        scoped_by_pcp.extend(scoped)
    assert scoped_by_pcp == [b"rk:" + b"a", b"rk:" + b"b"]
    for pcp_rank in (0, 1):
        connector = _cp_scope_connector(hla, 1, 4, pcp_rank, 2, is_mla=False)
        _, scoped_load, _, _ = connector._scope_blocks(ucm, vllm, groups, 0, False)
        assert scoped_load == [b"rk:" + key for key in ucm]


def test_scope_blocks_non_mla_tp_gt_1_pcp_keeps_state_whole_per_rank(hla):
    """TP>1+PCP non-MLA: GQA is per-TP and PCP-replicated, so the dump spreads
    it across the PCP ranks; GDN state is sharded over the TP x PCP grid, so
    each rank keeps its full section under its own namespace, dump and load."""
    ucm = [b"a", b"b", b"s0", b"s1"]
    vllm = [10, 11, 20, 21]
    groups = [0, 0, 1, 1]
    for tp_rank in (0, 1):
        for pcp_rank in (0, 1):
            connector = _cp_scope_connector(hla, tp_rank, 2, pcp_rank, 2, is_mla=False)
            tp_scoped = ucm if tp_rank == 0 else [b"rk:" + key for key in ucm]
            state = tp_scoped[2:]
            if pcp_rank:
                state = [b"pcp%d:" % pcp_rank + key for key in state]
            context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, 0, True
            )
            assert context == ucm[pcp_rank : pcp_rank + 1] + ucm[2:]
            assert scoped == tp_scoped[pcp_rank : pcp_rank + 1] + state
            assert scoped_vllm == vllm[pcp_rank : pcp_rank + 1] + vllm[2:]
            assert scoped_groups == [0, 1, 1]
            _, scoped_load, scoped_vllm_load, scoped_groups_load = (
                connector._scope_blocks(ucm, vllm, groups, 0, False)
            )
            assert scoped_load == tp_scoped[:2] + state
            assert scoped_vllm_load == vllm
            assert scoped_groups_load == groups


def test_scope_blocks_non_mla_pcp_requires_one_group_id_per_block(hla):
    """The state split reads the group ids, so they must pair with the ids."""
    for tp_rank, tp_size in ((0, 1), (1, 2)):
        connector = _cp_scope_connector(hla, tp_rank, tp_size, 1, 2, is_mla=False)
        with pytest.raises(RuntimeError):
            connector._scope_blocks([b"a", b"b"], [1, 2], [0], 0, True)


def test_scope_blocks_pcp_requires_the_pcp_shard_hasher(hla):
    """A pcp rank above 0 cannot derive its state keys without the hasher."""
    ucm, vllm, groups, n = _cp_scope_ids()
    for tp_rank, tp_size in ((0, 1), (1, 4)):
        connector = _cp_scope_connector(hla, tp_rank, tp_size, 1, 2)
        connector._pcp_shard_hasher = None
        for is_dump in (True, False):
            with pytest.raises(RuntimeError):
                connector._scope_blocks(ucm, vllm, groups, n, is_dump)


def test_scope_blocks_tp1_pcp_kda_full_section_per_rank_namespace(hla):
    """TP=1+PCP: every PCP rank stores its FULL KDA section under a
    pcp_rank namespace on both dump and load -- self-consistent for any
    content distribution (sharded or replicated); MLA still spreads
    across the pcp grid."""
    ucm, vllm, groups, n = _cp_scope_ids()
    mla_ids = set(ucm[:n])
    seen_mla = set()
    for pcp_rank in range(3):
        prefix = b"shard%d:" % pcp_rank
        connector = hla.UCMHybridLinearAttentionConnector()
        connector.tp_rank = 0
        connector.tp_size = 1
        connector.is_mla = True
        connector.pcp_rank = pcp_rank
        connector.pcp_world_size = 3
        connector._stage_hasher = None
        connector._pcp_shard_hasher = lambda key, p=prefix: p + key
        connector.request_hasher = lambda key: b"rk:" + key
        expected_kda = (
            list(ucm[n:]) if pcp_rank == 0 else [prefix + key for key in ucm[n:]]
        )
        # dump: MLA slice across the pcp grid; KDA full under its namespace.
        context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, n, True
        )
        mla_len = n * (pcp_rank + 1) // 3 - n * pcp_rank // 3
        assert scoped[:mla_len] == ucm[n * pcp_rank // 3 : n * (pcp_rank + 1) // 3]
        assert context[mla_len:] == ucm[n:]
        assert scoped[mla_len:] == expected_kda
        assert scoped_vllm[mla_len:] == vllm[n:]
        assert scoped_groups[mla_len:] == groups[n:]
        seen_mla.update(scoped[:mla_len])
        # load: full MLA set + this rank's namespace KDA section.
        _, scoped_load, scoped_vllm_load, _ = connector._scope_blocks(
            ucm, vllm, groups, n, False
        )
        assert scoped_load[:n] == ucm[:n]
        assert scoped_load[n:] == expected_kda
        assert scoped_vllm_load == vllm
    assert seen_mla == mla_ids


def test_scope_blocks_non_mla_tp1_pcp_splits_gqa_and_gdn(hla):
    """TP=1+PCP non-MLA: GQA stays shared (spread on dump); GDN state takes
    the pcp_rank namespace with a full section per rank, dump and load."""
    ucm = [b"a", b"b", b"s0", b"s1", b"s2"]
    vllm = [10, 11, 20, 21, 22]
    groups = [0, 0, 1, 1, 1]
    for pcp_rank in range(2):
        prefix = b"shard%d:" % pcp_rank
        connector = hla.UCMHybridLinearAttentionConnector()
        connector.tp_rank = 0
        connector.tp_size = 1
        connector.is_mla = False
        connector.pcp_rank = pcp_rank
        connector.pcp_world_size = 2
        connector._stage_hasher = None
        connector._state_group_ids = {1}
        connector._pcp_shard_hasher = lambda key, p=prefix: p + key
        connector.request_hasher = lambda key: b"rk:" + key
        expected_gdn = (
            list(ucm[2:]) if pcp_rank == 0 else [prefix + key for key in ucm[2:]]
        )
        # dump: GQA spread (1 of 2 blocks each), GDN full under the namespace.
        context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, 0, True
        )
        assert scoped == ucm[pcp_rank : pcp_rank + 1] + expected_gdn
        assert context == ucm[pcp_rank : pcp_rank + 1] + ucm[2:]
        assert scoped_vllm == vllm[pcp_rank : pcp_rank + 1] + vllm[2:]
        assert scoped_groups == [0, 1, 1, 1]
        # load: full GQA set + this rank's namespaced GDN section.
        _, scoped_load, scoped_vllm_load, _ = connector._scope_blocks(
            ucm, vllm, groups, 0, False
        )
        assert scoped_load == ucm[:2] + expected_gdn
        assert scoped_vllm_load == vllm


def _cp_vllm_config(tp=1, pcp=1, dcp=1):
    return SimpleNamespace(
        model_config=SimpleNamespace(model="test-model", dtype="bfloat16"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        ),
        speculative_config=None,
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(),
    )


def test_build_kv_hash_meta_separates_target_kv_dtype_with_fixed_draft(hla):
    config = _cp_vllm_config()
    config.speculative_config = SimpleNamespace(
        method="dspark", num_speculative_tokens=7, kv_cache_dtype="bfloat16"
    )
    auto_meta = hla.build_kv_hash_meta(config, 0)
    config.cache_config.cache_dtype = "bfloat16"
    assert hla.build_kv_hash_meta(config, 0) == auto_meta
    config.cache_config.cache_dtype = "fp8_e4m3"
    assert hla.build_kv_hash_meta(config, 0) != auto_meta


def test_build_kv_hash_meta_has_no_pcp_field(hla):
    """build_kv_hash_meta stays CP-free: non-hybrid models never see the
    suffix, and the tp field already separates tp1+pcp2 from tp2+pcp1."""
    tp1_meta = hla.build_kv_hash_meta(_cp_vllm_config(pcp=2), 0)
    tp2_meta = hla.build_kv_hash_meta(_cp_vllm_config(tp=2), 0)
    assert "pcp" not in tp1_meta
    assert tp1_meta != tp2_meta


class _FakeMetaHasher:
    def __init__(self, meta):
        self.meta_bytes = meta.encode()
        self.seed = b"seed:" + self.meta_bytes

    def __call__(self, data):
        return self.meta_bytes + b"|" + data


def _patch_hasher_modules(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.request_hasher",
        SimpleNamespace(RequestHasher=_FakeMetaHasher),
    )
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.ucm_connector",
        SimpleNamespace(build_kv_hash_meta=lambda cfg, rank: f"meta:{rank}"),
    )


def _cp_setup_connector(hla, role, tp_rank=0, tp_size=1, is_mla=True):
    """Connector stub carrying the attributes ``_setup_cp_scoping`` reads."""
    connector = hla.UCMHybridLinearAttentionConnector()
    connector._role = role
    connector.tp_rank = tp_rank
    connector.tp_size = tp_size
    connector.is_mla = is_mla
    return connector


def _patch_dcp_modules(monkeypatch, dcp_rank):
    """Patch what the DCP branch imports. ``ucm_connector`` is deliberately
    left unimportable, so a reference to it fails the test."""
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.request_hasher",
        SimpleNamespace(RequestHasher=_FakeMetaHasher),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_dcp_group=lambda: SimpleNamespace(rank_in_group=dcp_rank)),
    )
    monkeypatch.delitem(
        sys.modules, "ucm.integration.vllm.ucm_connector", raising=False
    )


def _patch_hash_meta_recorder(monkeypatch):
    """Record the (tp_size, rank) of every ``build_kv_hash_meta`` call."""
    seen = []

    def fake_meta(config, rank):
        seen.append((config.parallel_config.tensor_parallel_size, rank))
        return f"meta:tp{config.parallel_config.tensor_parallel_size}:{rank}"

    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.request_hasher",
        SimpleNamespace(RequestHasher=_FakeMetaHasher),
    )
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.vllm.ucm_connector",
        SimpleNamespace(build_kv_hash_meta=fake_meta),
    )
    return seen


def test_setup_cp_scoping_scheduler_tp1_rebuilds_hasher_with_suffix(hla, monkeypatch):
    """At TP=1+PCP the scheduler's own hasher carries the suffix: rank 0's
    shard keys ARE the scheduler's chain and state hashes."""
    _patch_hasher_modules(monkeypatch)
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER)
    connector._setup_cp_scoping(_cp_vllm_config(pcp=2))
    assert connector.request_hasher.meta_bytes == b"meta:0:pcp=2"
    assert connector._seed == b"seed:meta:0:pcp=2"
    assert connector.pcp_world_size == 2
    assert connector.pcp_rank == 0  # scheduler never touches the group
    assert connector._pcp_shard_hasher is None


def test_setup_cp_scoping_scheduler_never_touches_the_pcp_group(hla, monkeypatch):
    """The scheduler process does not initialize the PCP group under the
    multiprocess executor: the pcp size must come from parallel_config.
    TP>1 rebuilds its chain with the pcp namespace just like TP=1."""
    _patch_hasher_modules(monkeypatch)
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER, tp_size=8)
    connector._setup_cp_scoping(_cp_vllm_config(tp=8, pcp=2))
    assert connector.pcp_world_size == 2
    assert connector.pcp_rank == 0
    assert connector._pcp_shard_hasher is None
    assert connector.request_hasher.meta_bytes == b"meta:0:pcp=2"
    assert connector._seed == b"seed:meta:0:pcp=2"
    assert [h.meta_bytes for h in connector._pcp_shard_hashers] == [b"meta:1:pcp=2"]


def test_setup_cp_scoping_accepts_pcp_with_dcp(hla, monkeypatch):
    """PCP and DCP together are allowed; the scoping owns the replicas."""
    _patch_hasher_modules(monkeypatch)
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER, tp_size=4)
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, pcp=2, dcp=2))
    assert connector.pcp_world_size == 2
    assert connector.dcp_world_size == 2
    assert connector.dcp_rank == 0
    assert connector._dcp_shard_hasher is None
    assert connector.request_hasher.meta_bytes == b"meta:0:pcp=2"
    assert [h.meta_bytes for h in connector._pcp_shard_hashers] == [b"meta:1:pcp=2"]


def test_setup_cp_scoping_pcp1_scheduler_is_a_noop(hla):
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER)
    connector._setup_cp_scoping(_cp_vllm_config())
    assert connector.pcp_world_size == 1
    assert connector.pcp_rank == 0
    assert connector._pcp_shard_hasher is None


def test_setup_cp_scoping_worker_tp_gt_1_derives_pcp_shard_hasher(hla, monkeypatch):
    """TP>1+PCP: state is sharded over the TP x PCP grid, so a worker derives
    its own pcp namespace on top of its TP key."""
    _patch_hasher_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_pcp_group=lambda: SimpleNamespace(rank_in_group=1)),
    )
    connector = _cp_setup_connector(
        hla, hla.KVConnectorRole.WORKER, tp_rank=1, tp_size=4
    )
    connector.request_hasher = rank_hasher = object()
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, pcp=2))
    assert connector.pcp_rank == 1
    assert connector._pcp_shard_hasher.meta_bytes == b"meta:1:pcp=2"
    assert connector._pcp_shard_hashers == []
    assert connector.request_hasher is rank_hasher


def test_setup_cp_scoping_scheduler_tp_gt_1_keeps_one_hasher_per_pcp_shard(
    hla, monkeypatch
):
    """At TP>1 the scheduler keeps one hasher per pcp shard for the heat
    refresh, next to its own pcp-namespaced chain."""
    _patch_hasher_modules(monkeypatch)
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER, tp_size=4)
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, pcp=3))
    assert connector.request_hasher.meta_bytes == b"meta:0:pcp=3"
    assert [h.meta_bytes for h in connector._pcp_shard_hashers] == [
        b"meta:1:pcp=3",
        b"meta:2:pcp=3",
    ]


def test_make_other_rank_hashers_covers_pcp_shards_at_tp1(hla, monkeypatch):
    """State shards live per-TP at TP>1 and per-pcp-shard at TP=1+PCP; the
    base is_mla shortcut no longer skips hybrid KDA namespaces."""
    _patch_hasher_modules(monkeypatch)
    connector = hla.UCMHybridLinearAttentionConnector()
    tp_hashers = connector._make_other_rank_hashers(_cp_vllm_config(tp=4))
    assert [hasher.meta_bytes for hasher in tp_hashers] == [
        b"meta:1",
        b"meta:2",
        b"meta:3",
    ]
    pcp_hashers = connector._make_other_rank_hashers(_cp_vllm_config(pcp=3))
    assert [hasher.meta_bytes for hasher in pcp_hashers] == [
        b"meta:1:pcp=3",
        b"meta:2:pcp=3",
    ]
    assert connector._make_other_rank_hashers(_cp_vllm_config()) == []


# ---------------------------------------------------------------------------
# DCP scoping: logical scheduler blocks and per-dcp-rank shard keys (see
# UCMHybridLinearAttentionConnector._setup_cp_scoping and _scope_blocks_dcp).
#
# vLLM builds DCP groups from consecutive TP ranks (dcp_rank = tp_rank % dcp),
# so the TP replicas of one dcp position are strided by dcp and share one key
# namespace.
# ---------------------------------------------------------------------------


def _dcp_scope_connector(
    hla, tp_rank, tp_size, dcp_rank, dcp_world_size, is_mla=True, rank_hasher=None
):
    """Worker stub carrying what ``_setup_cp_scoping`` would have built."""
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.tp_rank = tp_rank
    connector.tp_size = tp_size
    connector.is_mla = is_mla
    connector.pcp_rank = 0
    connector.pcp_world_size = 1
    connector.dcp_world_size = dcp_world_size
    connector._stage_hasher = None
    connector._state_group_ids = {1}
    connector.request_hasher = rank_hasher or (lambda key: b"rk:" + key)
    connector._dcp_shard_hasher = (
        None if dcp_rank == 0 else (lambda key, r=dcp_rank: b"dcp%d:" % r + key)
    )
    return connector


def test_scope_blocks_dcp_derives_full_attention_keys_per_rank(hla):
    """dcp rank 0 keeps the scheduler's logical keys; every other rank derives
    its own shard keys, while state entries stay untouched. The ids reported
    to rank consistency stay logical on every dcp rank."""
    ucm = [b"a", b"b", b"s0", b"s1"]
    vllm = [1, 2, 3, 4]
    groups = [0, 0, 1, 1]
    for dcp_rank in range(2):
        connector = _dcp_scope_connector(hla, 0, 2, dcp_rank, 2)
        context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, 0, False
        )
        expected = ucm if dcp_rank == 0 else [b"dcp1:a", b"dcp1:b", b"s0", b"s1"]
        assert context == ucm
        assert scoped == expected
        assert scoped_vllm == vllm
        assert scoped_groups == groups


def test_scope_blocks_dcp_reports_logical_ids_to_rank_consistency(hla):
    """A shard missing on a non-zero dcp rank must mark the logical block the
    Scheduler looks up, so the reported ids never carry the dcp shard."""
    connector = _dcp_scope_connector(hla, 1, 2, 1, 2)
    context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
        [b"a", b"s0"], [1, 2], [0, 1], 1, False
    )

    assert context == [b"a", b"s0"]
    assert scoped == [b"dcp1:a", b"rk:s0"]
    assert scoped_vllm == [1, 2]
    assert scoped_groups == [0, 1]


def test_scope_blocks_dcp_requires_one_group_id_per_block(hla):
    connector = _dcp_scope_connector(hla, 1, 2, 1, 2)
    with pytest.raises(RuntimeError, match="one group id per block id"):
        connector._scope_blocks([b"a", b"b"], [1, 2], [0], 0, False)


def test_scope_blocks_dcp_mla_dump_spreads_replicas_within_each_shard(hla):
    """T=4, D=2 MLA: ranks {0,2} and {1,3} hold identical latent content, so
    each dcp shard's dump splits across its two TP replicas."""
    ucm, vllm, groups, n = _cp_scope_ids(n_mla=12, n_kda=2)
    state = ucm[n:]
    for dcp_rank in range(2):
        seen = []
        for tp_rank in (dcp_rank, dcp_rank + 2):
            connector = _dcp_scope_connector(hla, tp_rank, 4, dcp_rank, 2)
            _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, n, True
            )
            replica = tp_rank // 2
            start, end = n * replica // 2, n * (replica + 1) // 2
            expected = ucm[start:end]
            if dcp_rank:
                expected = [b"dcp1:" + key for key in expected]
            assert scoped[: end - start] == expected
            assert scoped_vllm[: end - start] == vllm[start:end]
            assert scoped_groups[: end - start] == groups[start:end]
            # State is not dcp-sharded: only the TP rank decides the key.
            assert scoped[end - start :] == (
                state if tp_rank == 0 else [b"rk:" + key for key in state]
            )
            seen.extend(scoped[: end - start])
        assert seen == (
            ucm[:n] if dcp_rank == 0 else [b"dcp1:" + key for key in ucm[:n]]
        )


def test_scope_blocks_dcp_non_mla_keys_stack_on_the_rank_namespace(hla):
    """T=4, D=2 non-MLA: the dcp shard hasher runs first, then the unchanged
    per-TP-rank namespace; rank 0 keeps the scheduler's logical keys. The
    context ids stay logical for rank consistency."""
    ucm = [b"a", b"s0"]
    vllm, groups = [1, 2], [0, 1]
    expected = {
        # (tp_rank, dcp_rank): (context ids, store keys)
        (0, 0): (ucm, ucm),
        (1, 1): (ucm, [b"rk:dcp1:a", b"rk:s0"]),
        (2, 0): (ucm, [b"rk:a", b"rk:s0"]),
        (3, 1): (ucm, [b"rk:dcp1:a", b"rk:s0"]),
    }
    for (tp_rank, dcp_rank), (context_ids, keys) in expected.items():
        connector = _dcp_scope_connector(hla, tp_rank, 4, dcp_rank, 2, is_mla=False)
        for is_dump in (False, True):
            context, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, 0, is_dump
            )
            assert context == context_ids
            assert scoped == keys
            assert scoped_vllm == vllm
            assert scoped_groups == groups


def test_scope_blocks_dcp_full_grid_keeps_every_shard_whole(hla):
    """T=D=4: no rank holds a replica of another, so every dcp rank dumps its
    whole block list under its own namespace."""
    ucm, vllm, groups, n = _cp_scope_ids(n_mla=6, n_kda=1)
    state = ucm[n:]
    for is_mla in (True, False):
        for tp_rank in range(4):
            connector = _dcp_scope_connector(hla, tp_rank, 4, tp_rank, 4, is_mla)
            _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, n, True
            )
            if tp_rank == 0:
                expected = list(ucm[:n]) + list(state)
            else:
                shard_keys = [b"dcp%d:" % tp_rank + key for key in ucm[:n]]
                if not is_mla:
                    # The per-TP-rank namespace covers full-attention as well.
                    shard_keys = [b"rk:" + key for key in shard_keys]
                expected = shard_keys + [b"rk:" + key for key in state]
            assert scoped == expected
            assert scoped_vllm == vllm
            assert scoped_groups == groups


def _pcp_dcp_scope_connector(
    hla,
    tp_rank,
    tp_size,
    pcp_rank,
    pcp_world_size,
    dcp_rank,
    dcp_world_size,
    is_mla=True,
):
    """Worker stub for PCP + DCP scoping."""
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.tp_rank = tp_rank
    connector.tp_size = tp_size
    connector.is_mla = is_mla
    connector.pcp_rank = pcp_rank
    connector.pcp_world_size = pcp_world_size
    connector.dcp_world_size = dcp_world_size
    connector._stage_hasher = None
    connector._state_group_ids = {1}
    connector.request_hasher = lambda key: b"rk:" + key
    connector._pcp_shard_hasher = lambda key, p=pcp_rank: b"pcp%d:" % p + key
    connector._dcp_shard_hasher = (
        None if dcp_rank == 0 else (lambda key, r=dcp_rank: b"dcp%d:" % r + key)
    )
    return connector


def test_scope_blocks_pcp_dcp_mla_dump_spreads_over_tp_replicas(hla):
    """DCP == PCP: one dcp position's latent is replicated across the TP ranks,
    so the dump splits over TP while each PCP rank writes its own shard."""
    ucm, vllm, groups, n = _cp_scope_ids(n_mla=4, n_kda=2)
    state = ucm[n:]
    for dcp_rank in range(2):
        seen = []
        for tp_rank in range(2):
            connector = _pcp_dcp_scope_connector(
                hla, tp_rank, 2, dcp_rank, 2, dcp_rank, 2
            )
            _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, n, True
            )
            start, end = n * tp_rank // 2, n * (tp_rank + 1) // 2
            expected = ucm[start:end]
            if dcp_rank:
                expected = [b"dcp%d:" % dcp_rank + key for key in expected]
            assert scoped[: end - start] == expected
            assert scoped_vllm[: end - start] == vllm[start:end]
            assert scoped_groups[: end - start] == groups[start:end]
            # State is neither dcp-sharded nor pcp-replicated: every rank
            # writes its whole section under its own (tp, pcp) namespace.
            expected_state = state if tp_rank == 0 else [b"rk:" + key for key in state]
            if dcp_rank:
                expected_state = [b"pcp%d:" % dcp_rank + key for key in expected_state]
            assert scoped[end - start :] == expected_state
            assert scoped_vllm[end - start :] == vllm[n:]
            assert scoped_groups[end - start :] == groups[n:]
            seen.extend(scoped[: end - start])
        assert seen == (
            ucm[:n] if dcp_rank == 0 else [b"dcp%d:" % dcp_rank + k for k in ucm[:n]]
        )


def test_scope_blocks_pcp_dcp_non_mla_keeps_state_per_pcp_namespace(hla):
    """Non-MLA + DCP: every (TP, dcp) full-attention key has one writer; the
    state entries keep a full section per (tp, pcp) namespace."""
    ucm = [b"a", b"b", b"s0", b"s1"]
    vllm = [1, 2, 3, 4]
    groups = [0, 0, 1, 1]
    for tp_rank in range(2):
        for pcp_rank in range(2):
            connector = _pcp_dcp_scope_connector(
                hla, tp_rank, 2, pcp_rank, 2, pcp_rank, 2, is_mla=False
            )
            _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
                ucm, vllm, groups, 0, True
            )
            fa = ucm[:2] if pcp_rank == 0 else [b"dcp1:" + k for k in ucm[:2]]
            state = list(ucm[2:])
            if tp_rank:
                fa = [b"rk:" + key for key in fa]
                state = [b"rk:" + key for key in state]
            if pcp_rank:
                state = [b"pcp%d:" % pcp_rank + key for key in state]
            assert scoped == fa + state
            assert scoped_vllm == vllm
            assert scoped_groups == groups


def test_scope_blocks_pcp_dcp_tp1_keeps_full_attention_whole(hla):
    """TP=1 + PCP + DCP (the K3.1 Pro prefill shape): each PCP rank is its own
    dcp position, so full attention is not sliced; state keeps the pcp
    namespace."""
    ucm, vllm, groups, n = _cp_scope_ids(n_mla=4, n_kda=2)
    for pcp_rank in range(2):
        connector = _pcp_dcp_scope_connector(hla, 0, 1, pcp_rank, 2, pcp_rank, 2)
        _, scoped, scoped_vllm, scoped_groups = connector._scope_blocks(
            ucm, vllm, groups, n, True
        )
        expected_fa = ucm[:n] if pcp_rank == 0 else [b"dcp1:" + k for k in ucm[:n]]
        expected_state = ucm[n:] if pcp_rank == 0 else [b"pcp1:" + k for k in ucm[n:]]
        assert scoped == expected_fa + expected_state
        assert scoped_vllm == vllm
        assert scoped_groups == groups


def test_scope_blocks_pcp_dcp_full_grid_has_no_replicas(hla):
    """DCP == tp * pcp: every rank is its own dcp position, so full attention
    is never sliced."""
    ucm, vllm, groups, n = _cp_scope_ids(n_mla=4, n_kda=2)
    state = ucm[n:]
    for tp_rank in range(2):
        for pcp_rank in range(2):
            dcp_rank = pcp_rank * 2 + tp_rank
            connector = _pcp_dcp_scope_connector(
                hla, tp_rank, 2, pcp_rank, 2, dcp_rank, 4
            )
            _, scoped, _, _ = connector._scope_blocks(ucm, vllm, groups, n, True)
            expected_fa = (
                ucm[:n]
                if dcp_rank == 0
                else [b"dcp%d:" % dcp_rank + k for k in ucm[:n]]
            )
            expected_state = state if tp_rank == 0 else [b"rk:" + key for key in state]
            if pcp_rank:
                expected_state = [b"pcp%d:" % pcp_rank + key for key in expected_state]
            assert scoped == expected_fa + expected_state


def test_block_size_from_kv_cache_spec_scales_only_sharded_specs(hla):
    attention = FullAttentionSpec(block_size=8, dcp_sharded=True)
    state = MambaSpec(block_size=8, mamba_cache_mode="align")
    plain = FullAttentionSpec(block_size=8)
    assert hla.block_size_from_kv_cache_spec(attention) == 8
    assert hla.block_size_from_kv_cache_spec(attention, _cp_vllm_config(dcp=1)) == 8
    assert hla.block_size_from_kv_cache_spec(attention, _cp_vllm_config(dcp=2)) == 16
    assert hla.block_size_from_kv_cache_spec(attention, _cp_vllm_config(dcp=4)) == 32
    assert hla.block_size_from_kv_cache_spec(state, _cp_vllm_config(dcp=4)) == 8
    assert hla.block_size_from_kv_cache_spec(plain, _cp_vllm_config(dcp=4)) == 8


def test_block_size_from_kv_cache_spec_reads_uniform_inner_specs(hla):
    sharded = UniformTypeKVCacheSpecs(
        kv_cache_specs={
            "attention": FullAttentionSpec(block_size=8, dcp_sharded=True),
            "tail": KVCacheSpec(block_size=8),
        }
    )
    state_only = UniformTypeKVCacheSpecs(
        kv_cache_specs={"state": MambaSpec(block_size=8, mamba_cache_mode="align")}
    )
    assert hla.block_size_from_kv_cache_spec(sharded) == 8
    assert hla.block_size_from_kv_cache_spec(sharded, _cp_vllm_config(dcp=2)) == 16
    assert hla.block_size_from_kv_cache_spec(state_only, _cp_vllm_config(dcp=2)) == 8


def test_manager_under_dcp_hashes_logical_blocks_and_keeps_state_granularity(hla):
    config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=8, dcp_sharded=True), "mla"),
            group(MambaSpec(block_size=8, mamba_cache_mode="align"), "gdn"),
        ]
    )
    hasher = MagicMock(return_value=b"seed")
    hash_request = MagicMock(return_value=[b"a", b"b"])
    hasher.make_request_block_hasher.return_value = hash_request

    manager = hla.KVCacheGroupManager(config, _cp_vllm_config(dcp=2), hasher, b"base")

    assert [g.block_size for g in manager.full_attn_groups] == [16]
    assert [g.block_size for g in manager.state_groups] == [8]
    assert manager.lcm_block_size == 16
    assert manager.compute_all_group_block_ids(
        SimpleNamespace(all_token_ids=list(range(32)))
    ) == [[b"a", b"b"], [b"", b"", b"", b""]]
    assert hasher.make_request_block_hasher.call_args.args[0] == 16


def test_manager_under_dcp_allows_partial_hits_at_the_state_boundary(hla):
    config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=8, dcp_sharded=True), "mla"),
            group(MambaSpec(block_size=8, mamba_cache_mode="align"), "gdn"),
        ]
    )
    hasher = MagicMock(return_value=b"seed")
    hasher.make_request_block_hasher.return_value = MagicMock(return_value=[])

    config.hash_block_size = 4
    manager = hla.KVCacheGroupManager(config, _cp_vllm_config(dcp=2), hasher, b"base")
    assert manager.prefix_match_unit == 4
    assert manager.enable_partial is True

    odd = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=8, dcp_sharded=True), "mla"),
            group(MambaSpec(block_size=6, mamba_cache_mode="align"), "gdn"),
        ],
        hash_block_size=4,
    )
    misaligned = hla.KVCacheGroupManager(odd, _cp_vllm_config(dcp=2), hasher, b"base")
    assert misaligned.lcm_block_size == 48
    assert misaligned.enable_partial is False


def test_setup_cp_scoping_scheduler_keeps_logical_keys_under_dcp(hla, monkeypatch):
    """The scheduler looks up dcp rank 0's logical chain only: no shard hasher
    and no hasher rebuild."""
    _patch_dcp_modules(monkeypatch, 0)
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER, tp_size=4)
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, dcp=2))
    assert connector.dcp_world_size == 2
    assert connector.dcp_rank == 0
    assert connector._dcp_shard_hasher is None
    assert connector.pcp_world_size == 1
    assert not hasattr(connector, "request_hasher")


@pytest.mark.parametrize(
    "tp_rank,dcp_rank,expected_meta",
    [
        (0, 0, None),
        (1, 1, b"dcp_rank=1"),
        (2, 0, None),
        (3, 1, b"dcp_rank=1"),
    ],
)
def test_setup_cp_scoping_worker_derives_dcp_shard_keys(
    hla, monkeypatch, tp_rank, dcp_rank, expected_meta
):
    """MLA workers re-key full-attention entries per dcp rank; dcp rank 0 keeps
    the scheduler's logical keys."""
    _patch_dcp_modules(monkeypatch, dcp_rank)
    connector = _cp_setup_connector(
        hla, hla.KVConnectorRole.WORKER, tp_rank=tp_rank, tp_size=4
    )
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, dcp=2))
    assert connector.dcp_rank == dcp_rank
    if expected_meta is None:
        assert connector._dcp_shard_hasher is None
    else:
        assert connector._dcp_shard_hasher.meta_bytes == expected_meta
    # MLA latent is shared by every TP replica: no head-partition rebuild.
    assert not hasattr(connector, "request_hasher")


@pytest.mark.parametrize("is_mla", [True, False])
def test_setup_cp_scoping_worker_keeps_its_rank_hasher_under_dcp(
    hla, monkeypatch, is_mla
):
    """DCP only adds the shard hasher; the per-TP-rank hasher stays as the
    parent built it."""
    _patch_dcp_modules(monkeypatch, 1)
    connector = _cp_setup_connector(
        hla, hla.KVConnectorRole.WORKER, tp_rank=2, tp_size=4, is_mla=is_mla
    )
    rank_hasher = object()
    connector.request_hasher = rank_hasher
    connector._setup_cp_scoping(_cp_vllm_config(tp=4, dcp=2))
    assert connector.dcp_rank == 1
    assert connector._dcp_shard_hasher.meta_bytes == (b"dcp_rank=1")
    assert connector.request_hasher is rank_hasher


@pytest.mark.parametrize("dcp,is_mla", [(1, False), (1, True), (2, False), (2, True)])
def test_stage_scoping_scheduler_keeps_tp_rank_hashers(hla, monkeypatch, dcp, is_mla):
    """DCP does not change the scheduler's other-rank hotness hashers."""
    seen = _patch_hash_meta_recorder(monkeypatch)
    config = _cp_vllm_config(tp=4, dcp=dcp)
    connector = _cp_setup_connector(
        hla, hla.KVConnectorRole.SCHEDULER, tp_size=4, is_mla=is_mla
    )
    connector._is_pp = False
    connector._setup_cp_scoping(config)
    connector._setup_stage_scoping(config)
    assert [h.meta_bytes for h in connector._other_rank_hashers] == [
        b"meta:tp4:1",
        b"meta:tp4:2",
        b"meta:tp4:3",
    ]
    assert seen == [(4, 1), (4, 2), (4, 3)]


def _pcp_worker_state_key(hla, monkeypatch, config, tp_rank, pcp_rank, block):
    """State key a worker derives for a block, through the real setup code.

    The worker's TP rank hasher is the one the base connector builds: the
    rank meta without the pcp namespace.
    """
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_pcp_group=lambda: SimpleNamespace(rank_in_group=pcp_rank)),
    )
    worker = _cp_setup_connector(
        hla, hla.KVConnectorRole.WORKER, tp_rank=tp_rank, tp_size=2
    )
    worker.request_hasher = _FakeMetaHasher(f"meta:{tp_rank}")
    worker.pp_size = 2
    worker.pp_rank = 1
    worker._is_pp = True
    worker._setup_cp_scoping(config)
    worker._setup_stage_scoping(config)
    stage_id = worker._stage_hasher(block)
    tp_key = stage_id if tp_rank == 0 else worker.request_hasher(stage_id)
    return worker._pcp_scope_state_ids([tp_key])[0]


def test_stage_scoping_scheduler_chains_pcp_shards_onto_every_rank(hla, monkeypatch):
    """TP>1+PCP+PP: a worker's state key is pcp(tp(stage(block))) and the heat
    refresh derives every tp shard, every pcp shard and their combinations
    on each PP stage, each one equal to what that worker writes."""
    _patch_hasher_modules(monkeypatch)
    config = _cp_vllm_config(tp=2, pcp=2)
    config.model_config.hf_text_config = SimpleNamespace(num_hidden_layers=4)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.utils",
        SimpleNamespace(
            get_pp_indices=lambda layers, rank, size: (0, 2) if rank == 0 else (2, 4)
        ),
    )
    connector = _cp_setup_connector(hla, hla.KVConnectorRole.SCHEDULER, tp_size=2)
    connector.pp_size = 2
    connector._is_pp = True
    connector.request_hasher = _FakeMetaHasher("meta:0")
    connector._seed = connector.request_hasher.seed
    connector._setup_cp_scoping(config)
    connector._setup_stage_scoping(config)
    block = b"blk"
    tp1 = _FakeMetaHasher("meta:1")
    pcp1 = _FakeMetaHasher("meta:1:pcp=2")
    stage1 = _FakeMetaHasher("meta:0:pp=1/2:l2-2")
    # The chain carries the pcp namespace, so no key matches a non-PCP run's.
    assert connector.request_hasher.meta_bytes == b"meta:0:pcp=2:pp=0/2:l0-2"
    assert [hasher(block) for hasher in connector._other_rank_hashers] == [
        tp1(block),
        pcp1(block),
        pcp1(tp1(block)),
        stage1(block),
        tp1(stage1(block)),
        pcp1(stage1(block)),
        pcp1(tp1(stage1(block))),
    ]
    # Each stage-1 worker writes one of those derived keys, and no two ranks
    # share one: the pcp shard hasher and the TP rank hasher must not collapse
    # onto the same namespace.
    worker_keys = {
        (tp_rank, pcp_rank): _pcp_worker_state_key(
            hla, monkeypatch, config, tp_rank, pcp_rank, block
        )
        for tp_rank in (0, 1)
        for pcp_rank in (0, 1)
    }
    assert worker_keys[(0, 0)] == stage1(block)
    assert worker_keys[(1, 0)] == tp1(stage1(block))
    assert worker_keys[(0, 1)] == pcp1(stage1(block))
    assert worker_keys[(1, 1)] == pcp1(tp1(stage1(block)))
    assert len(set(worker_keys.values())) == 4


def _hotness_setup(hla, available_for, is_mla=True, pp_size=1, stage_hashers=None):
    """Scheduler stub whose hotness update is captured instead of performed.

    ``available_for(manager, full_hashes, partial_hashes)`` returns the keys
    the store holds, which shapes the hit.
    """
    manager = _partial_manager(hla)
    manager.enable_partial = False
    request = _hash_request(20)
    request.request_id = "req"
    request.status = "RUNNING"
    request.num_tokens = 20
    request.num_prompt_tokens = 20
    request.max_tokens = 1
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    available = available_for(manager, full_hashes, partial_hashes)

    connector = hla.UCMHybridLinearAttentionConnector()
    connector.group_manager = manager
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector.persist_token_threshold = 0
    connector._get_full_hit_recompute_tokens = lambda: 1
    connector._vllm_config = SimpleNamespace(
        speculative_config=None, num_hash_lookahead_tokens=0
    )
    connector._rank_consistency = SimpleNamespace(
        lookup_on_prefix=lambda _store, keys: _prefix_lookup(available, keys),
        lookup_all=lambda _store, keys: [key in available for key in keys],
    )
    connector.store = object()
    connector._is_pp = False
    connector.pp_size = pp_size
    connector._stage_hashers = stage_hashers or {}
    connector.enable_record_traces = False
    connector.is_mla = is_mla
    connector.tp_size = 2
    connector.use_layerwise = False
    connector.supports_failed_recving = True
    connector.dcp_world_size = 2
    connector.requests_meta = {}
    hotness = MagicMock()
    connector._prefetch_direct_hit_key_hotness = hotness
    return connector, hotness, request, manager, full_hashes, partial_hashes


def test_hit_key_hotness_covers_hbm_and_ucm_range_for_every_rank(hla):
    """Block 0 is already in local HBM and block 1 comes from UCM: both get
    their DCP shard keys refreshed, and every state boundary in the range."""

    def available_for(manager, full_hashes, partial_hashes):
        # The lookup starts at block 1 and must find the state at token 16.
        return {
            full_hashes[0][1],
            *_partial_state_keys(manager, 16, full_hashes, partial_hashes),
        }

    connector, hotness, request, manager, full_hashes, partial_hashes = _hotness_setup(
        hla, available_for
    )

    external, _ = connector.get_num_new_matched_tokens(request, 8)

    assert external == 8
    shared, per_rank = hotness.call_args.args
    shard = hla.RequestHasher("dcp_rank=1")
    hit_keys = full_hashes[0][:2]
    assert shared == [*hit_keys, *(shard(hit) for hit in hit_keys)]
    assert per_rank == [
        *_partial_state_keys(manager, 8, full_hashes, partial_hashes),
        *_partial_state_keys(manager, 16, full_hashes, partial_hashes),
    ]


def test_hit_key_hotness_routes_non_mla_through_the_per_rank_update(hla):
    def available_for(manager, full_hashes, partial_hashes):
        return {
            full_hashes[0][0],
            *_partial_state_keys(manager, 8, full_hashes, partial_hashes),
        }

    connector, hotness, request, manager, full_hashes, partial_hashes = _hotness_setup(
        hla, available_for, is_mla=False
    )

    external, _ = connector.get_num_new_matched_tokens(request, 0)

    assert external == 8
    shared, per_rank = hotness.call_args.args
    shard = hla.RequestHasher("dcp_rank=1")
    hit_key = full_hashes[0][0]
    assert shared == []
    assert per_rank == [
        *_partial_state_keys(manager, 8, full_hashes, partial_hashes),
        hit_key,
        shard(hit_key),
    ]


def test_hit_key_hotness_expands_every_pp_stage(hla):
    def available_for(manager, full_hashes, partial_hashes):
        return {
            full_hashes[0][0],
            *_partial_state_keys(manager, 8, full_hashes, partial_hashes),
        }

    connector, hotness, request, manager, full_hashes, partial_hashes = _hotness_setup(
        hla,
        available_for,
        pp_size=2,
        stage_hashers={1: lambda key: b"s1:" + key},
    )

    external, _ = connector.get_num_new_matched_tokens(request, 0)

    assert external == 8
    shared, per_rank = hotness.call_args.args
    shard = hla.RequestHasher("dcp_rank=1")
    hit_key = full_hashes[0][0]
    assert shared == [
        hit_key,
        shard(hit_key),
        b"s1:" + hit_key,
        shard(b"s1:" + hit_key),
    ]
    assert per_rank == _partial_state_keys(manager, 8, full_hashes, partial_hashes)


def test_worker_metadata_under_dcp_unions_dump_success_across_ranks(hla):
    """DCP ranks write disjoint shard keys, so dump success unions instead of
    intersecting inside a PP stage."""
    rank0 = hla.HLAWorkerMetadata(
        is_mla=False, dcp_world_size=2, pp_rank=0, dump_succeeded_blocks={b"k0"}
    )
    rank1 = hla.HLAWorkerMetadata(
        is_mla=False, dcp_world_size=2, pp_rank=0, dump_succeeded_blocks={b"k1"}
    )
    assert rank0.aggregate(rank1).dump_succeeded_blocks == {b"k0", b"k1"}

    plain = hla.HLAWorkerMetadata(
        is_mla=False, pp_rank=0, dump_succeeded_blocks={b"k0", b"k1"}
    )
    same_stage = hla.HLAWorkerMetadata(
        is_mla=False, pp_rank=0, dump_succeeded_blocks={b"k0"}
    )
    assert plain.aggregate(same_stage).dump_succeeded_blocks == {b"k0"}
    with pytest.raises(AssertionError):
        plain.aggregate(hla.HLAWorkerMetadata(is_mla=False, dcp_world_size=2))


def test_worker_metadata_rebuild_keeps_dcp_world_size(hla):
    """Every reporting round must aggregate as DCP, not only the first."""

    def reporting_rank(dumped):
        connector = hla.UCMHybridLinearAttentionConnector()
        connector._connector_worker_meta = hla.HLAWorkerMetadata(
            is_mla=False, dcp_world_size=2
        )
        connector._last_reported_unhealthy_layers = set()
        connector._get_stores = lambda: [
            SimpleNamespace(get_unhealthy_layers=lambda: set())
        ]
        connector._rank_consistency = SimpleNamespace(
            enabled=True,
            update_worker_meta=lambda meta: meta.dump_succeeded_blocks.update(dumped),
        )
        return connector

    rank0 = reporting_rank({b"K"})
    rank1 = reporting_rank({b"H1(K)"})
    for _ in range(2):
        first = rank0.build_connector_worker_meta()
        second = rank1.build_connector_worker_meta()
        assert first.dcp_world_size == 2
        assert second.dcp_world_size == 2
        assert first.aggregate(second).dump_succeeded_blocks == {b"K", b"H1(K)"}


def _rank_consistency_types():
    """Load the real consistency classes without importing torch or vLLM."""
    source = ast.parse(
        (ROOT / "ucm/integration/vllm/rank_consistency.py").read_text(
            encoding="utf-8-sig"
        )
    )
    module = ast.parse("from __future__ import annotations")
    module.body.extend(node for node in source.body if isinstance(node, ast.ClassDef))
    namespace = {
        "Any": Any,
        "logger": MagicMock(),
        "StoreNotFoundError": type("StoreNotFoundError", (Exception,), {}),
        "StoreUnhealthyError": type("StoreUnhealthyError", (Exception,), {}),
        "UcmKVStoreBaseV1": object,
    }
    exec(compile(module, "rank_consistency.py", "exec"), namespace)
    return namespace


def test_partial_dump_failure_keeps_the_logical_block_masked(hla):
    """A shard that fails to re-dump must not unmask its logical block.

    Every DCP rank reports the pre-shard id ``K``, so the aggregated dump
    success is a union: rank 0 writing ``K`` must not clear the mask while a
    rank that holds write responsibility for ``K`` reports a failure. Ranks
    that never write ``K`` (TP/PCP/MLA dedup) report neither success nor
    failure and must not count as failures.
    """
    types = _rank_consistency_types()
    manager = types["RankConsistencyManager"]
    key = b"K"
    shards = [key, b"H1(K)", b"H2(K)"]
    skipped = object()

    class DumpStore:
        """Store whose dump task fails with the configured error."""

        def __init__(self, error):
            self.error = error

        def dump_data(self, block_ids, shard_indices, ptrs, event_handle):
            return SimpleNamespace(error=self.error)

        def wait(self, task):
            if task.error is not None:
                raise task.error

    def report(outcomes):
        """Aggregate one reporting round of the three DCP ranks."""
        metas = []
        for shard, outcome in zip(shards, outcomes):
            meta = hla.HLAWorkerMetadata(is_mla=False, dcp_world_size=2, pp_rank=0)
            if outcome is not skipped:
                worker = manager(is_scheduler=False)
                task = worker.submit_dump(
                    DumpStore(outcome), {"r": {key}}, [shard], [0], None, 0
                )
                try:
                    worker.wait_dump(task)
                except Exception:
                    # The connector logs the failure and still finishes.
                    pass
                worker.finish_dump({"r"})
                worker.update_worker_meta(meta)
            metas.append(meta)
        merged = metas[0]
        for other in metas[1:]:
            merged = merged.aggregate(other)
        return merged

    scheduler = manager(is_scheduler=True)
    hit_store = SimpleNamespace(
        lookup_on_prefix=lambda block_ids: 0,
        lookup=lambda block_ids: [True] * len(block_ids),
    )

    # rank 1 lost its shard: loading it reports NotFound for the logical id.
    loader = manager(is_scheduler=False)
    task = loader.submit_load(
        SimpleNamespace(
            load_data=lambda *args, **kwargs: object(),
            wait=MagicMock(side_effect=types["StoreNotFoundError"]("shard gone")),
        ),
        {"r": [key]},
        [key],
        [0],
        None,
    )
    with pytest.raises(types["StoreNotFoundError"]):
        loader.wait_load(task)
    masked = hla.HLAWorkerMetadata(is_mla=False, dcp_world_size=2, pp_rank=0)
    loader.update_worker_meta(masked)
    scheduler.apply_worker_meta(masked)
    assert scheduler.lookup_on_prefix(hit_store, [key]) == -1

    # Partial re-dump failures keep the mask, round after round.
    for failure in (
        types["StoreUnhealthyError"]("shard write failed"),
        OSError("shard write failed"),
    ):
        merged = report([None, failure, skipped])
        assert merged.dump_succeeded_blocks == {key}
        assert merged.dump_failed_blocks == {key}
        scheduler.apply_worker_meta(merged)
        assert scheduler.lookup_on_prefix(hit_store, [key]) == -1
        assert scheduler.lookup_all(hit_store, [key]) == [False]

    # Every rank that writes K succeeds; the rank that never writes it is not
    # a failure, so the hit comes back.
    merged = report([None, None, skipped])
    assert merged.dump_succeeded_blocks == {key}
    assert merged.dump_failed_blocks == set()
    scheduler.apply_worker_meta(merged)
    assert scheduler.lookup_on_prefix(hit_store, [key]) == 0
    assert scheduler.lookup_all(hit_store, [key]) == [True]


def test_worker_metadata_unions_dump_failures(hla):
    """A dump failure on any rank or stage survives aggregation."""
    rank0 = hla.UCMWorkerMetadata(
        is_mla=False, dump_succeeded_blocks={b"K"}, dump_failed_blocks=set()
    )
    rank1 = hla.UCMWorkerMetadata(
        is_mla=False, dump_succeeded_blocks=set(), dump_failed_blocks={b"K"}
    )
    merged = rank0.aggregate(rank1)
    assert merged.dump_succeeded_blocks == set()
    assert merged.dump_failed_blocks == {b"K"}

    dcp0 = hla.HLAWorkerMetadata(
        is_mla=False, dcp_world_size=2, pp_rank=0, dump_succeeded_blocks={b"K"}
    )
    dcp1 = hla.HLAWorkerMetadata(
        is_mla=False, dcp_world_size=2, pp_rank=0, dump_failed_blocks={b"K"}
    )
    merged = dcp0.aggregate(dcp1)
    assert merged.dump_succeeded_blocks == {b"K"}
    assert merged.dump_failed_blocks == {b"K"}


@pytest.fixture
def cuda_blhnc_layout(hla):
    """GLM-5.3-Flash geometry with one shared allocation and distinct block IDs."""
    stride = 8_143_872
    blocks = 2200
    base = 1 << 40
    storage = SimpleNamespace(data_ptr=lambda: base, nbytes=lambda: stride * blocks)
    groups = []
    descriptors = []
    tensors = {}
    circular = type("CircularBufferSpec", (KVCacheSpec,), {})
    circular = type("IndexerTailSpec", (circular,), {})

    def add_descriptor(specs, prefix, count, page, offset, spec_type):
        names = []
        for index in range(count):
            name = f"{prefix}.{index}"
            names.append(name)
            specs[name] = spec_type(block_size=640, page_size_bytes=page)
            view = FakeTensor(base + offset + index * page, (blocks, 1), (stride, 1))
            view.untyped_storage = lambda: storage
            tensors[name] = view
        descriptors.append(
            SimpleNamespace(
                layers=names,
                size=stride * blocks,
                layer_stride=page,
                block_stride=stride,
                offset=offset,
                host_resident=False,
            )
        )

    def add_group(specs):
        groups.append(
            SimpleNamespace(
                layer_names=list(specs),
                kv_cache_spec=UniformTypeKVCacheSpecs(kv_cache_specs=specs),
                enable_kv_transfer=True,
            )
        )

    for state_group, count in enumerate((12, 11, 11)):
        specs = {}
        add_descriptor(specs, f"kda{state_group}", count, 655_360, 0, MambaSpec)
        add_group(specs)
    specs = {}
    add_descriptor(specs, "indexer", 12, 21_120, 0, MLAAttentionSpec)
    add_descriptor(specs, "mla", 12, 655_360, 253_440, MLAAttentionSpec)
    add_group(specs)
    specs = {}
    add_descriptor(specs, "tail", 12, 8_192, 0, circular)
    add_group(specs)

    layout = hla.HybridLinearAttentionLayout()
    layout.use_layerwise = False
    layout.num_blocks = blocks
    layout.kv_cache_config = SimpleNamespace(
        kv_cache_groups=groups,
        kv_cache_tensors=descriptors,
        kv_cache_layout="BLHNC",
    )
    hla.current_platform.is_cuda = lambda: True
    return layout, tensors, base, stride


@pytest.mark.parametrize(
    "device_type,layout_name", [("cuda", "BLHNC"), ("npu", "BLNHC")]
)
def test_packed_layout_copies_only_group_bytes_at_block_stride(
    hla, cuda_blhnc_layout, device_type, layout_name
):
    layout, tensors, base, stride = cuda_blhnc_layout
    hla.current_platform.device_type = device_type
    hla.current_platform.is_cuda = lambda: device_type == "cuda"
    layout.kv_cache_config.kv_cache_layout = layout_name
    layout._build_layout(tensors)

    sizes, shard_size, block_size = layout.direct_store_config()
    assert sizes == [7_864_320, 7_208_960, 7_208_960, 253_440, 7_864_320]
    assert shard_size == block_size == sum(sizes)
    assert layout.direct_group_bytes[3] == 8_117_760
    assert layout.base_ptrs.tolist() == [base]
    assert layout.buffer_sizes.tolist() == [2199 * stride + 8_117_760]

    last = base + 2199 * stride
    assert layout.extract_block_addrs([0, 1, 2199, 2], [0, 1, 3, 4]).tolist() == [
        [base, 0, 0, 0, 0],
        [0, base + stride, 0, 0, 0],
        [0, 0, 0, last, last + 253_440],
        [0, 0, 0, 0, 0],
    ]
    assert "tail.0" not in layout.layer_anchors
    with pytest.raises(ValueError, match="only direct block addressing"):
        layout.extract_layer_addrs("mla.0", [2199])
    for block_id in (-1, 2200):
        with pytest.raises(ValueError, match="outside"):
            layout.extract_block_addrs([block_id], [3])


def test_cuda_blhnc_rejects_incorrect_view(cuda_blhnc_layout):
    layout, tensors, _, _ = cuda_blhnc_layout
    tensors["mla.0"].ptr += 1
    with pytest.raises(ValueError, match="disagrees with its descriptor"):
        layout._build_layout(tensors)


def test_cuda_blhnc_store_format_rekeys_attention_and_kda(hla, cuda_blhnc_layout):
    layout, _, _, _ = cuda_blhnc_layout
    config = layout.kv_cache_config
    for state_group in config.kv_cache_groups[:3]:
        for spec in state_group.kv_cache_spec.kv_cache_specs.values():
            spec.mamba_cache_mode = "align"
            spec.dtypes = ("bfloat16", "float32")
    hasher_type = runpy.run_path(str(ROOT / "ucm/integration/vllm/request_hasher.py"))[
        "RequestHasher"
    ]
    hasher = hasher_type("test-model")
    request = SimpleNamespace(all_token_ids=list(range(640)))

    def keys(cache_config):
        manager = hla.KVCacheGroupManager(
            cache_config, _cp_vllm_config(), hasher, hasher.seed
        )
        block_ids = manager.compute_all_group_block_ids(request)
        attention_key = block_ids[3][0]
        state_key = manager.compute_mamba_align_state_hash(
            manager.state_groups[0], 640, block_ids
        )
        return attention_key, state_key

    original = keys(config)
    assert all(original)
    scheduler_config = copy.deepcopy(config)
    assert keys(scheduler_config) == original

    state_specs = scheduler_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
    next(iter(state_specs.values())).dtypes = ("bfloat16", "bfloat16")
    assert set(keys(scheduler_config)).isdisjoint(original)

    resized = copy.deepcopy(config)
    resized.kv_cache_tensors[0].layer_stride //= 2
    for spec in resized.kv_cache_groups[0].kv_cache_spec.kv_cache_specs.values():
        spec.page_size_bytes //= 2
    assert set(keys(resized)).isdisjoint(original)

    reordered = copy.deepcopy(config)
    reordered.kv_cache_tensors.reverse()
    assert set(keys(reordered)).isdisjoint(original)


def test_npu_blnhc_aliases_use_group_block_ids_and_skip_tail(hla):
    hla.current_platform.device_type = "npu"
    layout = hla.HybridLinearAttentionLayout()
    layout.use_layerwise = False
    layout.num_blocks = 3
    slot_stride = 608_256
    indexer_stride = 73_728
    slot_base, indexer_base = 1 << 40, 1 << 41
    alignment_offset = 128
    tail_spec = type("AscendIndexerKPoolTailSpec", (KVCacheSpec,), {})
    tail_spec.prefix_cacheable = False
    layer_specs = {
        "mla.0": MLAAttentionSpec(block_size=1152, page_size_bytes=slot_stride),
        "kda.1": MambaSpec(
            block_size=1152,
            page_size_bytes=slot_stride,
            mamba_cache_mode="align",
            dtypes=("bfloat16", "float32"),
        ),
        "indexer.0": MLAAttentionSpec(block_size=1152, page_size_bytes=indexer_stride),
        "tail.0": tail_spec(block_size=4, page_size_bytes=indexer_stride),
    }
    descriptors = []
    tensors = {}
    for names, base, stride in (
        (["mla.0", "kda.1"], slot_base, slot_stride),
        (["indexer.0", "tail.0"], indexer_base, indexer_stride),
    ):
        size = layout.num_blocks * stride
        descriptors.append(
            SimpleNamespace(
                layers=names,
                size=size,
                layer_stride=0,
                block_stride=stride,
                offset=0,
                host_resident=False,
            )
        )
        storage = SimpleNamespace(
            data_ptr=lambda base=base: base,
            nbytes=lambda size=size: size + alignment_offset,
        )
        for name in names:
            view = FakeTensor(base + alignment_offset, (3, 1), (stride, 1))
            view.untyped_storage = lambda storage=storage: storage
            tensors[name] = view
    layout.kv_cache_config = SimpleNamespace(
        kv_cache_layout="BLNHC",
        kv_cache_tensors=descriptors,
        kv_cache_groups=[
            group(
                UniformTypeKVCacheSpecs(
                    kv_cache_specs={name: layer_specs[name] for name in names}
                ),
                *names,
            )
            for names in (("mla.0", "indexer.0"), ("kda.1",), ("tail.0",))
        ],
    )

    layout._build_layout(tensors)

    assert layout.tensor_size_lists.tolist() == [
        [slot_stride, slot_stride, indexer_stride]
    ]
    assert layout.extract_block_addrs([2, 1, 0], [0, 1, 2]).tolist() == [
        [
            slot_base + alignment_offset + 2 * slot_stride,
            0,
            indexer_base + alignment_offset + 2 * indexer_stride,
        ],
        [0, slot_base + alignment_offset + slot_stride, 0],
        [0, 0, 0],
    ]
    assert "tail.0" not in layout.layer_anchors

    hasher_type = runpy.run_path(str(ROOT / "ucm/integration/vllm/request_hasher.py"))[
        "RequestHasher"
    ]
    hasher = hasher_type("test-model")
    request = SimpleNamespace(all_token_ids=list(range(1152)))

    def keys(config):
        manager = hla.KVCacheGroupManager(
            config, _cp_vllm_config(), hasher, hasher.seed
        )
        block_ids = manager.compute_all_group_block_ids(request)
        state_key = manager.compute_mamba_align_state_hash(
            manager.state_groups[0], 1152, block_ids
        )
        assert state_key is not None
        return block_ids[0][0], state_key

    original = keys(layout.kv_cache_config)
    changed = copy.deepcopy(layout.kv_cache_config)
    assert keys(changed) == original
    tail = changed.kv_cache_groups[2].kv_cache_spec.kv_cache_specs["tail.0"]
    tail.dtype = "float32"
    assert keys(changed) == original
    state = changed.kv_cache_groups[1].kv_cache_spec.kv_cache_specs["kda.1"]
    state.dtypes = ("bfloat16", "bfloat16")
    assert state.page_size_bytes == slot_stride
    assert set(keys(changed)).isdisjoint(original)


def test_cuda_blhnc_rejects_overlapping_group_ranges(cuda_blhnc_layout):
    layout, tensors, _, _ = cuda_blhnc_layout
    layout.kv_cache_config.kv_cache_tensors[4].offset -= 1
    for name, tensor in tensors.items():
        if name.startswith("mla."):
            tensor.ptr -= 1
    with pytest.raises(ValueError, match="Overlapping"):
        layout._build_layout(tensors)


class _FakeHLABlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_cnt = 1
        self.is_null = block_id == 0


class _FakeHLABlockPool:
    def __init__(self, num_blocks: int = 32):
        self.blocks = [_FakeHLABlock(i) for i in range(num_blocks)]
        self.null_block = self.blocks[0]
        self.touch_calls = []
        self.free_calls = []

    def touch(self, blocks):
        self.touch_calls.append([b.block_id for b in blocks])
        for block in blocks:
            block.ref_cnt += 1

    def free_blocks(self, blocks):
        self.free_calls.append([b.block_id for b in blocks])
        for block in blocks:
            block.ref_cnt -= 1


def _partial_manager(hla):
    hasher = runpy.run_path(ROOT / "ucm/integration/vllm/request_hasher.py")[
        "RequestHasher"
    ]("partial-test")
    manager = hla.KVCacheGroupManager.__new__(hla.KVCacheGroupManager)
    manager.request_hasher = hasher
    manager.full_attn_groups = []
    manager.state_groups = []
    manager.groups_by_id = []

    fa = hla.GroupInfo(
        group_id=0,
        block_size=8,
        layer_names=("fa",),
        seed=b"fa-seed",
        block_hasher=hasher.make_request_block_hasher(8, b"fa-seed"),
    )
    manager.full_attn_groups.append(fa)
    manager.groups_by_id.append(fa)
    for gid in (1, 2):
        state = hla.GroupInfo(
            group_id=gid,
            block_size=8,
            layer_names=(f"mamba.{gid}",),
            seed=f"state-seed-{gid}".encode(),
            is_mamba_align=True,
        )
        manager.state_groups.append(state)
        manager.groups_by_id.append(state)
    manager.lcm_block_size = 8
    manager.prefix_match_unit = 2
    manager.enable_partial = True
    manager.owner_stages = {}
    return manager


def _partial_state_keys(manager, boundary, full_hashes, partial_hashes):
    return [
        manager.compute_mamba_align_state_hash_at_boundary(
            group, boundary, full_hashes, partial_hashes
        )
        for group in manager.state_groups
    ]


def _hash_request(token_count):
    return SimpleNamespace(
        all_token_ids=list(range(token_count)),
        num_tokens=token_count,
        num_prompt_tokens=token_count,
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )


def _target_partial_chain(manager, request, full_hashes, end_token):
    return manager.request_hasher.compute_partial_block_hash_chain(
        request,
        full_hashes[0][0],
        block_start=8,
        end_token=end_token,
        match_unit=2,
    )


def _target_state_keys(manager, boundary, full_hashes, target_chain):
    return _partial_state_keys(manager, boundary, full_hashes, [target_chain, {}, {}])


def _prefix_lookup(available, keys):
    last_hit = -1
    for index, key in enumerate(keys):
        if key not in available:
            break
        last_hit = index
    return last_hit


def _full_and_tail_hashes(manager, request):
    full = manager.compute_all_group_block_ids(request)
    return full, manager.compute_partial_tail_hashes(request, full)


def test_partial_hash_chain_continues_full_blocks():
    hasher = runpy.run_path(ROOT / "ucm/integration/vllm/request_hasher.py")[
        "RequestHasher"
    ]("hash-chain-test")
    full_hasher = hasher.make_request_block_hasher(8)
    request = _hash_request(15)

    full = full_hasher(request)
    partial = hasher.compute_partial_block_hash_chain(
        request,
        full[0],
        block_start=8,
        end_token=14,
        match_unit=2,
    )

    parent = hasher((hasher.seed, tuple(range(8)), None))
    assert full == [parent]
    assert list(partial) == [10, 12, 14]
    for start in (8, 10, 12):
        parent = hasher(
            (
                b"UCM_PARTIAL_BLOCK_V1",
                parent,
                tuple(range(start, start + 2)),
                None,
            )
        )
        assert partial[start + 2] == parent

    changed = copy.deepcopy(request)
    changed.all_token_ids[13] = 99
    changed_full = full_hasher(changed)
    changed_partial = hasher.compute_partial_block_hash_chain(
        changed,
        changed_full[0],
        block_start=8,
        end_token=14,
        match_unit=2,
    )
    assert changed_full == full
    assert changed_partial[10] == partial[10]
    assert changed_partial[12] == partial[12]
    assert changed_partial[14] != partial[14]


def test_partial_lookup_rebuilds_block_after_full_hit_and_falls_back(hla):
    manager = _partial_manager(hla)
    request = _hash_request(20)
    full_hashes = [[b"fa-full-0"], [], []]
    target = _target_partial_chain(manager, request, full_hashes, 14)
    state_at_12 = _target_state_keys(manager, 12, full_hashes, target)
    state_at_14 = _target_state_keys(manager, 14, full_hashes, target)
    available = {target[12], target[14], *state_at_12, state_at_14[0]}
    lookups = []

    def lookup_all(keys):
        lookups.append(list(keys))
        return [key in available for key in keys]

    external, selected, state_keys = manager.lookup_external_partial_hit(
        request, 0, 8, full_hashes, lookup_all, recompute_tokens=1
    )

    assert external == 12
    assert selected == {0: target[12], 1: state_at_12[0], 2: state_at_12[1]}
    assert state_keys == state_at_12
    assert lookups[0] == [target[14], *state_at_14]


def test_partial_lookup_ignores_full_record_covering_tail(hla):
    manager = _partial_manager(hla)
    request = _hash_request(20)
    full_hashes = [[b"fa-full-0", b"fa-covering-tail"], [], []]
    target = _target_partial_chain(manager, request, full_hashes, 12)
    state_at_12 = _target_state_keys(manager, 12, full_hashes, target)
    available = {b"fa-covering-tail", *state_at_12}

    external, selected, _ = manager.lookup_external_partial_hit(
        request,
        0,
        8,
        full_hashes,
        lambda keys: [key in available for key in keys],
        recompute_tokens=1,
    )

    assert external == 8
    assert selected == {}


def test_partial_lookup_requires_every_pp_owner(hla):
    manager = _partial_manager(hla)
    manager.owner_stages = {0: [0], 1: [0, 1], 2: [1]}
    request = _hash_request(20)
    full_hashes = [[b"fa-full-0", b"fa-covering-tail"], [], []]
    target = _target_partial_chain(manager, request, full_hashes, 12)
    state_at_12 = _target_state_keys(manager, 12, full_hashes, target)

    def stage_ids(stage, keys):
        return [f"stage-{stage}:".encode() + key for key in keys]

    context_keys = [target[12], *state_at_12]
    available = {
        staged
        for gid, key in zip((0, 1, 2), context_keys)
        for stage in manager.owner_stages[gid]
        for staged in stage_ids(stage, [key])
    }
    lookup_batches = []

    def lookup_all(keys):
        lookup_batches.append(list(keys))
        return [key in available for key in keys]

    hit = manager.lookup_external_partial_hit(
        request,
        0,
        8,
        full_hashes,
        lookup_all,
        recompute_tokens=1,
        stage_ids=stage_ids,
    )
    assert hit[0] == 12
    assert hit[1] == {0: context_keys[0], 1: context_keys[1], 2: context_keys[2]}
    assert lookup_batches[-1] == [
        stage_ids(0, [target[12]])[0],
        stage_ids(0, [state_at_12[0]])[0],
        stage_ids(1, [state_at_12[0]])[0],
        stage_ids(1, [state_at_12[1]])[0],
    ]

    available.remove(stage_ids(1, [state_at_12[1]])[0])
    miss = manager.lookup_external_partial_hit(
        request,
        0,
        8,
        full_hashes,
        lookup_all,
        recompute_tokens=1,
        stage_ids=stage_ids,
    )
    assert miss == (8, {}, [])


@pytest.mark.parametrize("partial_enabled", [False, True])
def test_get_num_new_matched_tokens_partial_is_opt_in(hla, partial_enabled):
    manager = _partial_manager(hla)
    manager.enable_partial = partial_enabled
    request = _hash_request(20)
    request.request_id = "req"
    request.status = "RUNNING"
    request.num_tokens = 20
    request.num_prompt_tokens = 20
    request.max_tokens = 1
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    target = _target_partial_chain(manager, request, full_hashes, 14)
    target_states = _target_state_keys(manager, 12, full_hashes, target)
    available = {
        full_hashes[0][0],
        target[12],
        *_partial_state_keys(manager, 8, full_hashes, partial_hashes),
        *target_states,
    }

    connector = hla.UCMHybridLinearAttentionConnector()
    connector.group_manager = manager
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector.persist_token_threshold = 0
    connector._get_full_hit_recompute_tokens = lambda: 1
    connector._vllm_config = SimpleNamespace(
        speculative_config=None, num_hash_lookahead_tokens=0
    )
    connector._rank_consistency = SimpleNamespace(
        lookup_on_prefix=lambda _store, keys: _prefix_lookup(available, keys),
        lookup_all=lambda _store, keys: [key in available for key in keys],
    )
    connector.store = object()
    connector._is_pp = False
    connector.enable_record_traces = False
    connector.is_mla = True
    connector.tp_size = 1
    connector.use_layerwise = False
    connector.supports_failed_recving = True
    connector.use_prefetch = True
    connector._prefetch_direct_hit_key_hotness = MagicMock()
    connector.dcp_world_size = 1
    connector.pp_size = 1
    connector._stage_hashers = {}
    connector.requests_meta = {}

    external, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert load_async
    meta = connector.requests_meta["req"]
    if not partial_enabled:
        assert external == 8
        assert meta.token_processed == 8
        assert meta.total_hit_block_num == 1
        assert meta.group_partial_block_ids == [{}, {}, {}]
        assert meta.group_load_keys == {}
        return

    assert external == 12
    assert 12 not in partial_hashes[0]
    assert meta.token_processed == 12
    assert meta.total_hit_block_num == 2
    assert meta.group_partial_block_ids == partial_hashes
    assert meta.group_load_keys == {
        0: target[12],
        1: target_states[0],
        2: target_states[1],
    }


def _lookup_connector(hla, manager, available):
    connector = hla.UCMHybridLinearAttentionConnector()
    connector.group_manager = manager
    connector._pending_async_load_dispatches = {}
    connector._async_load_req_ids = set()
    connector.persist_token_threshold = 0
    connector._get_full_hit_recompute_tokens = lambda: 1
    connector._vllm_config = SimpleNamespace(
        speculative_config=None, num_hash_lookahead_tokens=0
    )
    connector._rank_consistency = SimpleNamespace(
        lookup_on_prefix=lambda _store, keys: _prefix_lookup(available, keys),
        lookup_all=lambda _store, keys: [key in available for key in keys],
    )
    connector.store = object()
    connector._is_pp = False
    connector.enable_record_traces = False
    connector.is_mla = True
    connector.tp_size = 1
    connector.use_layerwise = False
    connector.supports_failed_recving = True
    connector._prefetch_direct_hit_key_hotness = MagicMock()
    connector.dcp_world_size = 1
    connector.pp_size = 1
    connector._stage_hashers = {}
    connector.requests_meta = {}
    return connector


def _lookup_request(token_count):
    request = _hash_request(token_count)
    request.request_id = "req"
    request.status = "RUNNING"
    request.max_tokens = 1
    return request


def test_full_lookup_reports_fa_cap_when_no_lcm_state(hla):
    manager = _partial_manager(hla)
    request = _hash_request(24)
    full_hashes = manager.compute_all_group_block_ids(request)
    available = {full_hashes[0][0], full_hashes[0][1]}

    miss = manager.lookup_external_hit_tokens(
        0,
        full_hashes,
        lambda keys: _prefix_lookup(available, keys),
        lambda keys: [key in available for key in keys],
    )
    assert miss == (0, 0, [], 16)

    available.update(
        manager.compute_mamba_align_state_hash(group, 16, full_hashes)
        for group in manager.state_groups
    )
    hit = manager.lookup_external_hit_tokens(
        0,
        full_hashes,
        lambda keys: _prefix_lookup(available, keys),
        lambda keys: [key in available for key in keys],
    )
    assert hit[0] == 16
    assert hit[1] == 2
    assert hit[3] == 16


def test_pp_full_lookup_reports_fa_cap_when_no_lcm_state(hla):
    manager = _partial_manager(hla)
    manager.owner_stages = {0: [0, 1], 1: [0], 2: [1]}
    manager._owned_group_ids_by_stage = {0: {0, 1}, 1: {0, 2}}
    manager._full_attn_stages = [0, 1]
    manager._lookup_pool = SimpleNamespace(
        submit=lambda fn, *args: SimpleNamespace(result=lambda: fn(*args))
    )
    request = _hash_request(24)
    full_hashes = manager.compute_all_group_block_ids(request)

    def stage_ids(stage, keys):
        return [f"stage-{stage}:".encode() + key for key in keys]

    available = {
        staged
        for stage in (0, 1)
        for key in full_hashes[0][:2]
        for staged in stage_ids(stage, [key])
    }

    hit = manager.lookup_external_hit_tokens_pp(
        0,
        full_hashes,
        stage_ids,
        lambda keys: _prefix_lookup(available, keys),
        lambda keys: [key in available for key in keys],
    )

    assert hit == (0, 0, [], 16)


def test_partial_lookup_probes_tail_from_fa_cap_without_lcm_state(hla):
    manager = _partial_manager(hla)
    request = _lookup_request(24)
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    state_at_20 = _target_state_keys(manager, 20, full_hashes, partial_hashes[0])
    available = {
        full_hashes[0][0],
        full_hashes[0][1],
        *partial_hashes[0].values(),
        *state_at_20,
    }
    connector = _lookup_connector(hla, manager, available)

    external, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert external == 20
    assert load_async
    meta = connector.requests_meta["req"]
    assert meta.token_processed == 20
    assert meta.total_hit_block_num == 3
    assert meta.group_load_keys == {
        0: partial_hashes[0][20],
        1: state_at_20[0],
        2: state_at_20[1],
    }


def test_fa_cap_without_tail_state_is_not_a_hit(hla):
    manager = _partial_manager(hla)
    request = _lookup_request(24)
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    available = {full_hashes[0][0], full_hashes[0][1], *partial_hashes[0].values()}
    connector = _lookup_connector(hla, manager, available)

    external, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert external == 0
    assert not load_async
    meta = connector.requests_meta["req"]
    assert meta.token_processed == 0
    assert meta.total_hit_block_num == 0
    assert meta.group_load_keys == {}


def test_partial_disabled_ignores_the_fa_cap(hla):
    manager = _partial_manager(hla)
    manager.enable_partial = False
    request = _lookup_request(24)
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    available = {
        full_hashes[0][0],
        full_hashes[0][1],
        *partial_hashes[0].values(),
        *_target_state_keys(manager, 20, full_hashes, partial_hashes[0]),
    }
    connector = _lookup_connector(hla, manager, available)

    external, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert external == 0
    assert not load_async
    meta = connector.requests_meta["req"]
    assert meta.token_processed == 0
    assert meta.total_hit_block_num == 0
    assert meta.group_partial_block_ids == [{}, {}, {}]
    assert meta.group_load_keys == {}


def test_partial_lookup_keeps_the_verified_base_hit(hla):
    manager = _partial_manager(hla)
    request = _lookup_request(20)
    producer = _hash_request(14)
    full_hashes, partial_hashes = _full_and_tail_hashes(manager, request)
    producer_full, producer_partial = _full_and_tail_hashes(manager, producer)
    assert full_hashes[0][0] == producer_full[0][0]
    producer_states = _partial_state_keys(manager, 12, producer_full, producer_partial)
    available = {
        full_hashes[0][0],
        full_hashes[0][1],
        *_partial_state_keys(manager, 8, full_hashes, [{}, {}, {}]),
        *producer_partial[0].values(),
        *producer_states,
        *partial_hashes[0].values(),
        *_target_state_keys(manager, 18, full_hashes, partial_hashes[0]),
    }
    connector = _lookup_connector(hla, manager, available)

    external, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert external == 12
    assert load_async
    meta = connector.requests_meta["req"]
    assert meta.token_processed == 12
    assert meta.group_load_keys == {
        0: producer_partial[0][12],
        1: producer_states[0],
        2: producer_states[1],
    }


@pytest.mark.parametrize("scheduled,state_blocks", [(1, [22]), (3, [22, 23])])
def test_partial_hit_loads_checkpoint_and_current_running_slots(
    hla, state_connector, scheduled, state_blocks
):
    connector = state_connector
    connector.group_manager.enable_partial = True
    connector.group_manager.full_attn_groups = [connector.group_manager.groups_by_id[0]]
    req_meta = hla.HLARequestMeta(
        total_hit_block_num=2,
        num_token_ids=12,
        token_processed=6,
        group_ucm_block_ids=[[b"fa0", b"fa1"], []],
        group_vllm_block_ids=[[11, 12], [21, 22, 23, 99]],
        group_partial_block_ids=[{6: b"fa-partial-6"}, {}],
        group_load_keys={0: b"fa-partial-6", 1: b"state-6"},
    )

    dispatch = connector._generate_hla_dispatch_meta(
        req_meta, scheduled, ([], []), request_id="req"
    )

    assert dispatch.load_block_ids == (
        [b"fa0", b"fa-partial-6", *([b"state-6"] * len(state_blocks))],
        [11, 12, *state_blocks],
    )
    assert dispatch.load_group_ids == [0, 0, *([1] * len(state_blocks))]
    connector.group_manager.compute_mamba_align_state_hash.assert_not_called()


def test_retained_hbm_partial_hit_uses_engine_dump_boundary(hla, state_connector):
    connector = state_connector
    connector.group_manager.enable_partial = True
    connector.group_manager.full_attn_groups = [connector.group_manager.groups_by_id[0]]
    req_meta = hla.HLARequestMeta(
        hbm_hit_block_num=1,
        total_hit_block_num=2,
        num_token_ids=12,
        token_processed=6,
        group_ucm_block_ids=[[b"fa-full-4", b"fa-full-8"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
        group_partial_block_ids=[{6: b"fa-partial-6"}, {}],
        group_load_keys={0: b"fa-partial-6", 1: b"state-6"},
    )
    connector.requests_meta = {"req": req_meta}
    connector._async_load_req_ids = set()
    connector._pending_async_load_dispatches = {}
    connector.use_layerwise = False
    connector.supports_failed_recving = True
    blocks = SimpleNamespace(get_block_ids=lambda: req_meta.group_vllm_block_ids)

    # The engine keeps its local 6-token hit and cancels the external load.
    connector.update_state_after_alloc(
        SimpleNamespace(request_id="req"), blocks, num_external_tokens=0
    )
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req",
                block_ids=req_meta.group_vllm_block_ids,
                num_computed_tokens=6,
            )
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req": 2},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={"req": [(1, 99, 8)]}
        ),
    )

    dispatch = connector.build_connector_meta(output).request_meta["req"]

    assert dispatch.load_block_ids == ([], [])
    assert dispatch.dump_block_ids == ([b"fa-full-8", b"checkpoint"], [12, 99])
    assert req_meta.token_processed == 8


@pytest.mark.parametrize("partial_enabled", [False, True])
def test_async_full_prompt_recompute_does_not_rewrite_loaded_block(
    hla, state_connector, partial_enabled
):
    connector = state_connector
    connector.group_manager.enable_partial = partial_enabled
    connector.group_manager.full_attn_groups = [connector.group_manager.groups_by_id[0]]
    req_meta = hla.HLARequestMeta(
        hbm_hit_block_num=1,
        total_hit_block_num=2,
        num_token_ids=8,
        token_processed=8,
        group_ucm_block_ids=[[b"fa-full-4", b"fa-full-8"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
    )
    connector.requests_meta = {"req": req_meta}
    connector._async_load_req_ids = {"req"}
    connector._pending_async_load_dispatches = {}
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req",
                block_ids=req_meta.group_vllm_block_ids,
                num_computed_tokens=7,
            )
        ],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"req": 1},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(boundary_state_offloads={}),
    )

    dispatch = connector.build_connector_meta(output).request_meta["req"]

    assert dispatch.load_block_ids == ([], [])
    assert dispatch.dump_block_ids == ([], [])
    assert req_meta.total_hit_block_num == 2


def test_full_and_partial_tail_dump_happen_at_distinct_steps(hla, state_connector):
    connector = state_connector
    connector.group_manager.enable_partial = True
    connector.group_manager.full_attn_groups = [connector.group_manager.groups_by_id[0]]
    req_meta = hla.HLARequestMeta(
        num_token_ids=7,
        group_ucm_block_ids=[[b"fa-full-4"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
        group_partial_block_ids=[{6: b"fa-partial-6"}, {}],
    )

    full = connector._generate_hla_dispatch_meta(
        req_meta, 4, ([], []), need_load=False, request_id="req"
    )
    assert full.dump_block_ids == ([b"fa-full-4", b"checkpoint"], [11, 21])

    partial = connector._generate_hla_dispatch_meta(
        req_meta, 2, ([], []), need_load=False, request_id="req"
    )
    assert partial.dump_block_ids == ([b"fa-partial-6"], [12])
    assert req_meta.token_processed == 6


def test_partial_tail_dump_skips_zero_token_load_step(hla, state_connector):
    state_connector.group_manager.enable_partial = True
    state_connector.group_manager.full_attn_groups = [
        state_connector.group_manager.groups_by_id[0]
    ]
    req_meta = hla.HLARequestMeta(
        group_vllm_block_ids=[[11, 12], []],
        group_partial_block_ids=[{6: b"fa-partial-6"}, {}],
    )
    keys, blocks, groups = [b"existing"], [7], [0]

    state_connector._append_partial_tail_attention_dump(
        keys, blocks, groups, req_meta, 6, 6
    )

    assert (keys, blocks, groups) == ([b"existing"], [7], [0])


@pytest.mark.parametrize("with_exact_source", [False, True])
def test_partial_tail_state_dump_requires_exact_boundary_source(
    hla, state_connector, with_exact_source
):
    connector = state_connector
    connector.group_manager.enable_partial = True
    connector.group_manager.full_attn_groups = [connector.group_manager.groups_by_id[0]]
    connector.group_manager.compute_mamba_align_state_hash_at_boundary = MagicMock(
        return_value=b"state-6"
    )
    req_meta = hla.HLARequestMeta(
        total_hit_block_num=1,
        token_processed=4,
        num_token_ids=7,
        group_ucm_block_ids=[[b"fa-full-4"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
        group_partial_block_ids=[{6: b"fa-partial-6"}, {}],
        # The actual chunk/offload stop at 6 is used directly.
    )
    connector.requests_meta = {"req": req_meta}
    offloads = {"req": [(1, 99, 6)]} if with_exact_source else {}
    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=[
            SimpleNamespace(
                req_id="req", new_block_ids=([], []), resumed_from_preemption=False
            )
        ],
        num_scheduled_tokens={"req": 2},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(boundary_state_offloads=offloads),
    )

    dispatch = connector.build_connector_meta(output).request_meta["req"]

    expected_keys = [b"fa-partial-6", *([b"state-6"] if with_exact_source else [])]
    expected_blocks = [12, *([99] if with_exact_source else [])]
    assert dispatch.dump_block_ids == (expected_keys, expected_blocks)
    assert dispatch.dump_group_ids == [0, *([1] if with_exact_source else [])]


@pytest.mark.parametrize("match_unit,expected", [(2, True), (8, False), (3, False)])
def test_manager_partial_enablement_uses_resolved_hash_block_size(
    hla, match_unit, expected
):
    config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=8), "fa"),
            group(MambaSpec(block_size=8, mamba_cache_mode="align"), "mamba"),
        ],
        kv_cache_tensors=[],
        hash_block_size=match_unit,
    )
    hasher = runpy.run_path(ROOT / "ucm/integration/vllm/request_hasher.py")[
        "RequestHasher"
    ]("partial-init-test")

    manager = hla.KVCacheGroupManager(config, _cp_vllm_config(), hasher, b"base-seed")

    assert manager.enable_partial is expected
    assert manager.prefix_match_unit == match_unit
    if not expected:
        assert manager.full_attn_groups[0].block_hasher is not None
        return
    request = SimpleNamespace(
        all_token_ids=list(range(15)),
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    full, partial = _full_and_tail_hashes(manager, request)
    assert len(full[0]) == 1
    assert list(partial[0]) == [10, 12, 14]
    assert partial[1] == {}


def test_partial_target_block_hash_matches_short_prefix_producer(hla):
    manager = _partial_manager(hla)
    producer = _hash_request(13)
    consumer = _hash_request(20)

    producer_full, producer_partial = _full_and_tail_hashes(manager, producer)
    consumer_full, _ = _full_and_tail_hashes(manager, consumer)
    assert consumer_full[0][0] == producer_full[0][0]

    target = _target_partial_chain(manager, consumer, consumer_full, 12)
    assert target[12] == producer_partial[0][12]

    producer_state = _partial_state_keys(manager, 12, producer_full, producer_partial)
    consumer_state = _target_state_keys(manager, 12, consumer_full, target)
    assert consumer_state == producer_state


def test_partial_tail_excludes_prompt_end_when_aligned(hla):
    manager = _partial_manager(hla)
    request = _hash_request(20)

    full, partial = _full_and_tail_hashes(manager, request)

    assert len(full[0]) == 2
    assert list(partial[0]) == [18]
    assert 20 not in partial[0]


def test_partial_lookup_respects_layerwise_recompute_budget(hla):
    manager = _partial_manager(hla)
    request = _hash_request(15)
    request.num_tokens = 15
    full_hashes = manager.compute_all_group_block_ids(request)
    target = _target_partial_chain(manager, request, full_hashes, 14)
    state_at_12 = _target_state_keys(manager, 12, full_hashes, target)
    state_at_14 = _target_state_keys(manager, 14, full_hashes, target)
    available = {target[12], target[14], *state_at_12, *state_at_14}

    external, selected, _ = manager.lookup_external_partial_hit(
        request,
        0,
        8,
        full_hashes,
        lambda keys: [key in available for key in keys],
        recompute_tokens=2,
    )

    assert external == 12
    assert request.num_tokens - external >= 2
    assert selected[0] == target[12]


def _request_hasher_with_real_vllm_mm():
    vllm_utils = ROOT.parent / "vllm/vllm/v1/core/kv_cache_utils.py"
    names = {
        "_gen_mm_extra_hash_keys",
        "_gen_lora_extra_hash_keys",
        "generate_block_hash_extra_keys",
    }
    nodes = [
        node
        for node in ast.parse(vllm_utils.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    namespace = {
        "Any": Any,
        # These tests use token IDs and MM features only; prompt embeddings are
        # absent, so the unrelated tensor-hashing branch is not entered.
        "_gen_prompt_embeds_extra_hash_keys": lambda *_args: [],
    }
    exec(compile(module, str(vllm_utils), "exec"), namespace)

    hasher_module = types.ModuleType("request_hasher_with_real_vllm_mm")
    hasher_path = ROOT / "ucm/integration/vllm/request_hasher.py"
    exec(
        compile(hasher_path.read_text(encoding="utf-8"), str(hasher_path), "exec"),
        hasher_module.__dict__,
    )
    hasher_module.generate_block_hash_extra_keys = namespace[
        "generate_block_hash_extra_keys"
    ]
    return hasher_module.RequestHasher


def _real_mm_request(token_count, identifier, offset, length):
    request = _hash_request(token_count)
    request.mm_features = [
        SimpleNamespace(
            identifier=identifier,
            mm_position=SimpleNamespace(offset=offset, length=length),
        )
    ]
    return request


def _real_mm_manager(hla):
    hasher = _request_hasher_with_real_vllm_mm()("real-vllm-mm")
    manager = _partial_manager(hla)
    manager.request_hasher = hasher
    fa = manager.full_attn_groups[0]
    fa.block_hasher = hasher.make_request_block_hasher(8, fa.seed)
    return manager


@pytest.mark.parametrize("offset,length", [(1, 2), (6, 4)])
def test_partial_multimodal_hash_uses_real_vllm_extra_keys(hla, offset, length):
    manager = _real_mm_manager(hla)
    producer = _real_mm_request(15, "image-a", offset, length)
    producer_full = manager.compute_all_group_block_ids(producer)
    partial = manager.compute_partial_tail_hashes(producer, producer_full)
    states = [
        manager.compute_mamba_align_state_hash_at_boundary(
            group, 14, producer_full, partial
        )
        for group in manager.state_groups
    ]
    available = {*partial[0].values(), *states}
    consumer = _real_mm_request(16, "image-a", offset, length)
    consumer_full = manager.compute_all_group_block_ids(consumer)

    external, selected, _ = manager.lookup_external_partial_hit(
        consumer,
        0,
        8,
        consumer_full,
        lambda keys: [key in available for key in keys],
        recompute_tokens=1,
    )

    assert external == 14
    assert selected[0] == partial[0][14]
    assert [selected[1], selected[2]] == states


def test_partial_multimodal_hash_rejects_changed_image(hla):
    manager = _real_mm_manager(hla)
    original = _real_mm_request(15, "image-a", 6, 4)
    original_full = manager.compute_all_group_block_ids(original)
    original_partial = manager.compute_partial_tail_hashes(original, original_full)
    original_states = [
        manager.compute_mamba_align_state_hash_at_boundary(
            group, 14, original_full, original_partial
        )
        for group in manager.state_groups
    ]
    available = {*original_partial[0].values(), *original_states}
    changed = _real_mm_request(16, "image-b", 6, 4)
    changed_full = manager.compute_all_group_block_ids(changed)

    external, selected, _ = manager.lookup_external_partial_hit(
        changed,
        0,
        8,
        changed_full,
        lambda keys: [key in available for key in keys],
        recompute_tokens=1,
    )

    assert external == 8
    assert selected == {}


class _InMemoryHLAStore:
    def __init__(self):
        self.keys: set[bytes] = set()
        self.dumps: list[list[bytes]] = []

    def lookup(self, block_ids: list[bytes]) -> list[bool]:
        return [b in self.keys for b in block_ids]

    def lookup_on_prefix(self, block_ids: list[bytes], start_index: int = 0) -> int:
        idx = -1
        for i in range(start_index, len(block_ids)):
            if block_ids[i] in self.keys:
                idx = i
            else:
                break
        return idx

    def record_dump(self, block_ids: list[bytes]) -> None:
        if block_ids:
            self.dumps.append(list(block_ids))
            self.keys.update(block_ids)


def _make_decode_state_connector(
    hla,
    store,
    *,
    block_size: int,
    use_decode_offload: bool = True,
    engine_keeps_decode_state: bool = False,
    num_hash_lookahead_tokens: int = 0,
    recompute_tokens: int = 1,
):
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            group(FullAttentionSpec(block_size=block_size), "fa"),
            group(MambaSpec(block_size=block_size, mamba_cache_mode="align"), "mamba"),
        ],
        kv_cache_tensors=[],
        hash_block_size=block_size,
    )
    hasher = runpy.run_path(ROOT / "ucm/integration/vllm/request_hasher.py")[
        "RequestHasher"
    ]("hla-decode-state-test")
    hasher.num_hash_lookahead_tokens = num_hash_lookahead_tokens
    manager = hla.KVCacheGroupManager(
        kv_cache_config, _cp_vllm_config(), hasher, b"base-seed"
    )
    conn = hla.UCMHybridLinearAttentionConnector()
    conn.group_manager = manager
    conn.block_size = block_size
    conn.hash_block_size = block_size
    conn.persist_token_threshold = 0
    conn.enable_record_traces = False
    conn.is_mla = True
    conn.tp_size = 1
    conn.tp_rank = 0
    conn.pp_size = 1
    conn.pp_rank = 0
    conn.dcp_world_size = 1
    conn.dcp_rank = 0
    conn.pcp_world_size = 1
    conn.pcp_rank = 0
    conn._is_pp = False
    conn._stage_hasher = None
    conn._stage_hashers = {}
    conn._dcp_shard_hasher = None
    conn._is_kv_consumer = False
    conn.use_decode_offload = use_decode_offload
    conn._engine_keeps_decode_state = engine_keeps_decode_state
    conn.decode_dump_step_interval = 8
    conn._decode_dump_cooldown = 0
    conn.use_prefetch = False
    conn.use_layerwise = False
    conn.requests_meta = {}
    conn._async_load_req_ids = set()
    conn._pending_async_load_dispatches = {}
    conn._pending_final_dump_dispatches = {}
    conn._async_dump_req_ids = set()
    conn._delay_free_req_ids = set()
    conn._load_failed_req_ids = set()
    conn._stage_id_cache = {}
    conn._resumed_req_ids = set()
    conn._use_boundary_state_offloads = False
    conn.store = store
    conn.request_hasher = hasher
    conn._rank_consistency = SimpleNamespace(
        lookup=lambda s, ids: s.lookup(ids),
        lookup_on_prefix=lambda s, ids: s.lookup_on_prefix(ids),
        lookup_on_reverse=lambda s, ids: s.lookup(ids),
        lookup_all=lambda s, ids: s.lookup(ids),
    )
    conn._get_full_hit_recompute_tokens = lambda: recompute_tokens
    conn._prefetch_direct_hit_key_hotness = lambda *a, **kw: None
    conn._update_hit_key_hotness = lambda *a, **kw: None
    conn._skip_failed_load = lambda req_id: False
    conn._clear_load_failure = lambda req_id: None
    conn._record_meta_preemptions = lambda out: (set(), set())
    conn._should_defer_decode_dump = lambda pending_final: (
        conn.use_decode_offload
        and conn.decode_dump_step_interval > 1
        and conn._decode_dump_cooldown > 0
        and not pending_final
    )
    conn._update_decode_dump_cooldown = lambda deferred, emitted: None
    conn.pinned_calls: list[list[int]] = []
    conn._pin_dump_blocks = lambda block_ids: (
        conn.pinned_calls.append(list(block_ids)) or len(conn.pinned_calls)
    )
    conn._queue_final_dump_dispatch = lambda req_id, dispatch=None: (
        (
            conn._pending_final_dump_dispatches.__setitem__(req_id, dispatch)
            if dispatch is not None
            else None
        ),
        conn._delay_free_req_ids.add(req_id),
    )
    conn._retire_finished_req_id = lambda req_id, resumed: conn.requests_meta.pop(
        req_id, None
    )
    conn._reconcile_retained_hbm_partial_hit = lambda *a, **kw: None
    return conn


def _run_hla_decode_lifecycle(
    hla,
    *,
    block_size: int,
    prompt_len: int,
    output_len: int,
    use_boundary_offloads: bool,
    engine_keeps_decode_state: bool,
    async_sched: bool = False,
    step_tokens: int = 1,
    use_decode_offload: bool = True,
    zero_live_mamba_on_decode: bool = False,
    zero_final_mamba: bool = False,
    num_hash_lookahead_tokens: int = 0,
    recompute_tokens: int = 1,
    retire_non_kept_mamba_blocks: bool = False,
):
    store = _InMemoryHLAStore()
    conn = _make_decode_state_connector(
        hla,
        store,
        block_size=block_size,
        use_decode_offload=use_decode_offload,
        engine_keeps_decode_state=engine_keeps_decode_state,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        recompute_tokens=recompute_tokens,
    )
    prompt_tokens = list(range(1, prompt_len + 1))
    gen_tokens = list(range(100001, 100001 + output_len))
    req1 = SimpleNamespace(
        request_id="req1",
        all_token_ids=list(prompt_tokens),
        num_tokens=prompt_len,
        num_prompt_tokens=prompt_len,
        max_tokens=output_len,
        num_computed_tokens=0,
        num_output_placeholders=0,
        status=SimpleNamespace(name="RUNNING"),
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    assert conn.get_num_new_matched_tokens(req1, 0) == (0, False)
    num_prefill_blocks = (prompt_len + block_size - 1) // block_size
    fa_blocks = list(range(1, num_prefill_blocks + 1))
    mamba_blocks = [0] * (num_prefill_blocks - 1) + [1000 + num_prefill_blocks]
    prefill_cp_pos = ((prompt_len - 1) // block_size) * block_size
    prefill_offloads = {}
    if prefill_cp_pos > 0:
        cp_idx = prefill_cp_pos // block_size - 1
        mamba_blocks[cp_idx] = 1000 + cp_idx + 1
        if use_boundary_offloads:
            prefill_offloads["req1"] = [(1, mamba_blocks[cp_idx], prefill_cp_pos)]
    conn.update_state_after_alloc(
        req1, SimpleNamespace(get_block_ids=lambda: (fa_blocks, mamba_blocks)), 0
    )

    block_state_0 = (
        SimpleNamespace(
            boundary_state_offloads=prefill_offloads,
            resolve_block_ids=lambda rid: (list(fa_blocks), list(mamba_blocks)),
        )
        if use_boundary_offloads
        else None
    )
    meta0 = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req1",
                    block_ids=(fa_blocks, mamba_blocks),
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req1": prompt_len},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=block_state_0,
        )
    )
    if "req1" in meta0.request_meta:
        store.record_dump(meta0.request_meta["req1"].dump_block_ids[0])

    req1.num_computed_tokens = prompt_len
    req1.all_token_ids.append(gen_tokens[0])
    req1.num_tokens = len(req1.all_token_ids)
    next_fa_id = 500
    next_mamba_id = 2000
    decode_state_dumps = 0
    emitted_gen = 1

    while emitted_gen < output_len:
        computed_before = req1.num_computed_tokens
        sched_n = min(step_tokens, output_len - emitted_gen)
        computed_after = computed_before + sched_n
        new_fa = []
        new_mamba = []
        while len(fa_blocks) * block_size < computed_after:
            next_fa_id += 1
            fa_blocks.append(next_fa_id)
            new_fa.append(next_fa_id)
            next_mamba_id += 1
            mamba_blocks.append(next_mamba_id)
            new_mamba.append(next_mamba_id)
        if async_sched:
            req1.num_output_placeholders = 1
        if zero_live_mamba_on_decode:
            live_mamba = [
                0 if i >= num_prefill_blocks else b for i, b in enumerate(mamba_blocks)
            ]
        elif retire_non_kept_mamba_blocks:
            cur_idx = (computed_before - 1) // block_size
            kept_decode_idx = (
                (computed_before // block_size) - 1 if engine_keeps_decode_state else -1
            )
            live_mamba = [
                (
                    b
                    if i >= cur_idx
                    or (i == kept_decode_idx and i >= prompt_len // block_size)
                    else 0
                )
                for i, b in enumerate(mamba_blocks)
            ]
        else:
            live_mamba = list(mamba_blocks)
        block_state_s = (
            SimpleNamespace(
                boundary_state_offloads={},
                resolve_block_ids=lambda rid, lm=live_mamba: (
                    list(fa_blocks),
                    list(lm),
                ),
            )
            if use_boundary_offloads
            else None
        )
        meta_s = conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=[
                    SimpleNamespace(
                        req_id="req1",
                        new_block_ids=(new_fa, new_mamba),
                        resumed_from_preemption=False,
                        num_computed_tokens=computed_before,
                    )
                ],
                num_scheduled_tokens={"req1": sched_n},
                finished_req_ids=set(),
                preempted_req_ids=set(),
                kv_connector_block_state=block_state_s,
            )
        )
        if "req1" in meta_s.request_meta:
            dispatch = meta_s.request_meta["req1"]
            decode_state_dumps += sum(1 for gid in dispatch.dump_group_ids if gid == 1)
            store.record_dump(dispatch.dump_block_ids[0])
        req1.num_computed_tokens = computed_after
        for k in range(sched_n):
            req1.all_token_ids.append(gen_tokens[emitted_gen + k])
        emitted_gen += sched_n
        req1.num_tokens = len(req1.all_token_ids)
        req1.num_output_placeholders = 0

    req1.status = SimpleNamespace(name="FINISHED_LENGTH_CAPPED")
    final_mamba = [0] * len(mamba_blocks) if zero_final_mamba else list(mamba_blocks)
    delay_free, _ = conn.request_finished_all_groups(req1, (fa_blocks, final_mamba))
    decode_pins_before_finish = len(conn.pinned_calls)
    meta_fin = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={},
            finished_req_ids={"req1"},
            preempted_req_ids=set(),
            kv_connector_block_state=(
                SimpleNamespace(boundary_state_offloads={}, resolve_block_ids=None)
                if use_boundary_offloads
                else None
            ),
        )
    )
    final_state_dumps = 0
    if "req1" in meta_fin.request_meta:
        dispatch = meta_fin.request_meta["req1"]
        final_state_dumps = sum(1 for gid in dispatch.dump_group_ids if gid == 1)
        store.record_dump(dispatch.dump_block_ids[0])

    # Simulate cleared HBM: lookup full prompt + output from empty local HBM.
    req2_tokens = prompt_tokens + gen_tokens
    req2 = SimpleNamespace(
        request_id="req2",
        all_token_ids=req2_tokens,
        num_tokens=len(req2_tokens),
        num_prompt_tokens=len(req2_tokens),
        max_tokens=16,
        num_computed_tokens=0,
        status=SimpleNamespace(name="WAITING"),
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    hit_tokens, _ = conn.get_num_new_matched_tokens(req2, 0)
    return SimpleNamespace(
        hit_blocks=hit_tokens // block_size,
        delay_free=delay_free,
        decode_state_dumps=decode_state_dumps,
        final_state_dumps=final_state_dumps,
        decode_pins_before_finish=decode_pins_before_finish,
        store_keys=len(store.keys),
    )


@pytest.mark.parametrize(
    "block_size,prompt_len,output_len,expected_decode_dumps,expected_hits",
    [
        (1024, 1024, 10240, 9, 10),
        (1024, 8192, 2048, 1, 9),
        (640, 640, 2048, 3, 4),
    ],
)
def test_v035_dumps_each_crossed_decode_mamba_boundary(
    hla, block_size, prompt_len, output_len, expected_decode_dumps, expected_hits
):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=block_size,
        prompt_len=prompt_len,
        output_len=output_len,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
    )
    assert res.decode_state_dumps == expected_decode_dumps
    assert res.final_state_dumps == 0
    assert res.hit_blocks == expected_hits


def test_v035_skips_null_final_mamba_block(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=642,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
        step_tokens=3,
    )
    assert res.decode_state_dumps == 0
    assert res.final_state_dumps == 1
    assert res.delay_free is True
    assert res.hit_blocks == 2

    res_zero = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=642,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
        step_tokens=3,
        zero_final_mamba=True,
    )
    assert res_zero.decode_state_dumps == 0
    assert res_zero.final_state_dumps == 0
    # Prompt boundary dumped at prefill; zeroed decode/final state is skipped.
    assert res_zero.hit_blocks == 1


def test_v035_decode_offload_boundary_plus_one_hits_previous_block(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=1024,
        prompt_len=1024,
        output_len=3073,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
        recompute_tokens=2,
    )
    assert res.decode_state_dumps == 3
    assert res.final_state_dumps == 0
    assert res.hit_blocks == 3


def test_v035_decode_offload_mtp_lookahead_dumps_after_lookahead_lag(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=1921,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
        step_tokens=2,
        num_hash_lookahead_tokens=5,
        recompute_tokens=7,
        retire_non_kept_mamba_blocks=True,
    )
    assert res.decode_state_dumps == 2
    assert res.final_state_dumps == 0
    assert res.hit_blocks == 3


@pytest.mark.parametrize(
    "use_boundary_state_offloads,engine_keeps_decode,is_decode,expected_pending",
    [
        (False, True, True, 0),
        (True, False, True, 0),
        (True, True, False, 0),
        (True, True, True, 8),
    ],
)
def test_lookahead_pending_boundary_clears_when_not_engine_kept(
    hla,
    state_connector,
    use_boundary_state_offloads,
    engine_keeps_decode,
    is_decode,
    expected_pending,
):
    connector = _prepare_decode_offload_state_connector(hla, state_connector)
    connector._engine_keeps_decode_state = engine_keeps_decode
    connector.group_manager.request_hasher = SimpleNamespace(
        num_hash_lookahead_tokens=5
    )
    req_meta = hla.HLARequestMeta(
        num_token_ids=4 if is_decode else 8,
        token_processed=9,
        pending_state_boundary=8,
        group_ucm_block_ids=[[b"fa0"], []],
        group_vllm_block_ids=[[11, 12, 13], [21, 22, 23]],
        request=SimpleNamespace(
            request_id="req", all_token_ids=list(range(10)), num_computed_tokens=9
        ),
    )

    connector._generate_hla_dispatch_meta(
        req_meta,
        1,
        ([], []),
        need_load=False,
        request_id="req",
        use_boundary_state_offloads=use_boundary_state_offloads,
        computed_tokens=9,
    )

    assert req_meta.pending_state_boundary == expected_pending


def test_decode_cooldown_refreshes_hashes_when_boundary_offloads_present(hla):
    store = _InMemoryHLAStore()
    conn = _make_decode_state_connector(
        hla,
        store,
        block_size=640,
        use_decode_offload=True,
        engine_keeps_decode_state=True,
    )
    conn._decode_dump_cooldown = 4
    tokens = list(range(1, 1283))
    req = SimpleNamespace(
        request_id="req1",
        all_token_ids=tokens,
        num_tokens=len(tokens),
        num_prompt_tokens=640,
        max_tokens=1024,
        num_computed_tokens=1281,
        num_output_placeholders=0,
        status=SimpleNamespace(name="RUNNING"),
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    fa_hashes = conn.group_manager.compute_block_hashes(
        conn.group_manager.groups_by_id[0], req
    )
    assert len(fa_hashes) == 2
    req_meta = hla.HLARequestMeta(
        num_token_ids=640,
        token_processed=1281,
        group_next_dump_block=[1, 0],
        group_ucm_block_ids=[[fa_hashes[0]], []],
        group_vllm_block_ids=[[11, 12, 13], [21, 22, 23]],
        request=req,
    )
    conn.requests_meta = {"req1": req_meta}
    expected_state_key = conn.group_manager.compute_mamba_align_state_hash(
        conn.group_manager.groups_by_id[1], 1280, [fa_hashes, []]
    )

    meta = conn.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[
                SimpleNamespace(
                    req_id="req1",
                    new_block_ids=([], []),
                    resumed_from_preemption=False,
                    num_computed_tokens=1281,
                )
            ],
            num_scheduled_tokens={"req1": 1},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"req1": [(1, 99, 1280)]},
                resolve_block_ids=lambda _rid: ([11, 12, 13], [21, 22, 23]),
            ),
        )
    )

    assert len(req_meta.group_ucm_block_ids[0]) == 2
    dispatch = meta.request_meta["req1"]
    assert (expected_state_key, 99) in list(zip(*dispatch.dump_block_ids))


def _prepare_decode_offload_state_connector(hla, state_connector):
    state_connector.use_decode_offload = True
    state_connector._engine_keeps_decode_state = True
    state_connector.is_mla = False
    state_connector.group_manager.full_attn_groups = [
        state_connector.group_manager.groups_by_id[0]
    ]
    state_connector.group_manager.state_groups = [
        state_connector.group_manager.groups_by_id[1]
    ]
    state_connector.group_manager.compute_mamba_align_state_hash = MagicMock(
        side_effect=lambda _g, seq_len, _ids: f"state-{seq_len}".encode()
    )
    state_connector.group_manager.compute_all_group_block_ids = MagicMock(
        return_value=[[], []]
    )
    state_connector._should_defer_decode_dump = lambda _pending: False
    state_connector._update_decode_dump_cooldown = lambda _deferred, _emitted: None
    state_connector._reconcile_retained_hbm_partial_hit = lambda *a, **kw: None
    return state_connector


def test_decode_offload_prefill_step_end_and_engine_offer_priority(
    hla, state_connector
):
    connector = _prepare_decode_offload_state_connector(hla, state_connector)
    req_meta = hla.HLARequestMeta(
        num_token_ids=12,
        token_processed=0,
        group_ucm_block_ids=[[b"fa0", b"fa1", b"fa2"], []],
        group_vllm_block_ids=[[11, 12, 13], [21, 22, 23]],
        request=SimpleNamespace(
            request_id="req", all_token_ids=list(range(12)), num_computed_tokens=0
        ),
    )
    connector.requests_meta = {"req": req_meta}

    meta1 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req",
                    block_ids=([11, 12, 13], [21, 22, 23]),
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 4},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={}, resolve_block_ids=None
            ),
        )
    )
    d1 = meta1.request_meta["req"]
    assert d1.dump_block_ids == ([b"fa0", b"state-4"], [11, 21])
    assert d1.dump_group_ids == [0, 1]

    req_meta.request.num_computed_tokens = 4
    meta2 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[
                SimpleNamespace(
                    req_id="req",
                    new_block_ids=([], []),
                    resumed_from_preemption=False,
                    num_computed_tokens=4,
                )
            ],
            num_scheduled_tokens={"req": 4},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"req": [(1, 99, 8)]},
                resolve_block_ids=lambda _rid: ([11, 12, 13], [21, 22, 23]),
            ),
        )
    )
    d2 = meta2.request_meta["req"]
    assert d2.dump_block_ids == ([b"fa1", b"state-8"], [12, 99])
    assert d2.dump_group_ids == [0, 1]

    req_meta.request.num_computed_tokens = 8
    meta3 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[
                SimpleNamespace(
                    req_id="req",
                    new_block_ids=([], []),
                    resumed_from_preemption=False,
                    num_computed_tokens=8,
                )
            ],
            num_scheduled_tokens={"req": 4},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"req": [(1, 0, 12)]},
                resolve_block_ids=lambda _rid: ([11, 12, 13], [21, 22, 23]),
            ),
        )
    )
    d3 = meta3.request_meta["req"]
    assert d3.dump_block_ids == ([b"fa2", b"state-12"], [13, 23])
    assert d3.dump_group_ids == [0, 1]


def test_decode_offload_same_step_step_end_does_not_drop_smaller_engine_offer(
    hla, state_connector
):
    connector = _prepare_decode_offload_state_connector(hla, state_connector)
    req_meta = hla.HLARequestMeta(
        num_token_ids=8,
        token_processed=0,
        group_ucm_block_ids=[[b"fa0", b"fa1"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
        request=SimpleNamespace(
            request_id="req", all_token_ids=list(range(8)), num_computed_tokens=0
        ),
    )
    connector.requests_meta = {"req": req_meta}

    meta = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req",
                    block_ids=([11, 12], [21, 22]),
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 8},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"req": [(1, 99, 4)]},
                resolve_block_ids=None,
            ),
        )
    )
    dispatch = meta.request_meta["req"]
    assert dispatch.dump_block_ids == (
        [b"fa0", b"fa1", b"state-8", b"state-4"],
        [11, 12, 22, 99],
    )
    assert dispatch.dump_group_ids == [0, 0, 1, 1]


def test_decode_offload_mid_block_prefill_crossing_does_not_arm_pending_boundary(
    hla, state_connector
):
    connector = _prepare_decode_offload_state_connector(hla, state_connector)
    req_meta = hla.HLARequestMeta(
        num_token_ids=6,
        token_processed=0,
        group_ucm_block_ids=[[b"fa0"], []],
        group_vllm_block_ids=[[11, 12], [21, 22]],
        request=SimpleNamespace(
            request_id="req", all_token_ids=list(range(6)), num_computed_tokens=0
        ),
    )
    connector.requests_meta = {"req": req_meta}

    meta0 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req",
                    block_ids=([11, 12], [21, 22]),
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=[],
            num_scheduled_tokens={"req": 6},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={}, resolve_block_ids=None
            ),
        )
    )
    assert meta0.request_meta["req"].dump_block_ids == ([b"fa0"], [11])
    assert req_meta.pending_state_boundary == 0

    req_meta.request.num_computed_tokens = 6
    req_meta.request.all_token_ids.append(6)
    meta1 = connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[
                SimpleNamespace(
                    req_id="req",
                    new_block_ids=([], []),
                    resumed_from_preemption=False,
                    num_computed_tokens=6,
                )
            ],
            num_scheduled_tokens={"req": 1},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={},
                resolve_block_ids=lambda _rid: ([11, 12], [21, 22]),
            ),
        )
    )
    assert "req" not in meta1.request_meta


@pytest.mark.parametrize(
    "async_sched,step_tokens",
    [(False, 1), (True, 1), (False, 3)],
)
def test_v034_dumps_each_crossed_decode_mamba_boundary(hla, async_sched, step_tokens):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=2048,
        use_boundary_offloads=True,
        engine_keeps_decode_state=False,
        async_sched=async_sched,
        step_tokens=step_tokens,
    )
    assert res.decode_state_dumps == 3
    assert res.final_state_dumps == 0
    assert res.hit_blocks == 4


def test_v034_finish_dumps_pending_crossed_boundary_on_multitoken_step(hla):
    # Last multi-token decode step (1279 -> 1281) crosses 1280 and finishes
    # immediately; request_finished_all_groups must dump pending boundary 1280.
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=642,
        use_boundary_offloads=True,
        engine_keeps_decode_state=False,
        step_tokens=3,
    )
    assert res.decode_state_dumps == 0
    assert res.final_state_dumps == 1
    assert res.delay_free is True
    assert res.hit_blocks == 2

    # If the final block table already zeroed the slot, skip safely.
    res_zero = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=642,
        use_boundary_offloads=True,
        engine_keeps_decode_state=False,
        step_tokens=3,
        zero_final_mamba=True,
    )
    assert res_zero.decode_state_dumps == 0
    assert res_zero.final_state_dumps == 0
    # Prompt boundary dumped at prefill; zeroed decode/final state is skipped.
    assert res_zero.hit_blocks == 1


def test_v034_skips_freed_zero_mamba_block_from_resolve_block_ids(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=2048,
        use_boundary_offloads=True,
        engine_keeps_decode_state=False,
        zero_live_mamba_on_decode=True,
    )
    assert res.decode_state_dumps == 0
    # Prompt boundary dumped at prefill; zeroed decode/final state is skipped.
    assert res.hit_blocks == 1


def test_legacy_no_block_state_dumps_decode_mamba_boundaries(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=2048,
        use_boundary_offloads=False,
        engine_keeps_decode_state=False,
    )
    assert res.decode_state_dumps == 3
    assert res.final_state_dumps == 0
    assert res.hit_blocks == 4


def test_decode_offload_disabled_skips_decode_dumps(hla):
    res = _run_hla_decode_lifecycle(
        hla,
        block_size=640,
        prompt_len=640,
        output_len=2048,
        use_boundary_offloads=True,
        engine_keeps_decode_state=True,
        use_decode_offload=False,
    )
    assert res.decode_state_dumps == 0
    assert res.final_state_dumps == 0
    # The prompt boundary state dumped at the prefill step is reusable.
    assert res.hit_blocks == 1


@pytest.mark.parametrize(
    "has_hook,prefix_caching,kv_retention,cfg_retention,expected",
    [
        (True, True, 0, None, True),
        (True, True, None, 0, True),
        (True, True, None, None, False),
        (True, False, 0, 0, False),
        (False, True, 0, 0, False),
    ],
)
def test_detect_engine_keeps_decode_mamba_state(
    hla, monkeypatch, has_hook, prefix_caching, kv_retention, cfg_retention, expected
):
    fake_mamba = types.SimpleNamespace()
    if has_hook:
        fake_mamba.cache_blocks_on_free = lambda self, request: None
    fake_mod = types.ModuleType("vllm.v1.core.single_type_kv_cache_manager")
    fake_mod.MambaManager = fake_mamba
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.single_type_kv_cache_manager", fake_mod
    )
    vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=prefix_caching,
            prefix_cache_retention_interval=cfg_retention,
        )
    )
    kv_cfg = SimpleNamespace(prefix_cache_retention_interval=kv_retention)
    assert hla._detect_engine_keeps_decode_mamba_state(vllm_cfg, kv_cfg) is expected


def _defer_finalize_hla_connector(hla, *, layerwise: bool):
    cls = (
        hla.UCMHybridLinearAttentionLayerWiseConnector
        if layerwise
        else hla.UCMHybridLinearAttentionConnector
    )
    connector = cls()
    connector.use_decode_offload = True
    connector._wait_for_save_called = False
    connector._flushed_final_dump_req_ids = set()
    connector._reported_dump_batch_id = False
    connector._open_dump_batch_ids = set()
    connector._dump_batches_reaped_this_step = False
    connector._failure_req_ids = set()
    connector._pending_hla_loads = {}
    connector._finished_async_load_req_ids = set()
    connector._failed_hla_loads = set()
    connector._dump_batches = []
    connector._dump_tasks = []
    connector._dump_plan = None
    connector._dumped_layers = set()
    connector._dumped_group_slots = set()
    connector._submitted_group_slots = set()
    connector._waited_group_slots = set()
    connector._step_dumped_req_ids = set()
    connector._step_dumped_state = False
    connector._async_dump_req_ids = set()
    connector._finished_dumping_req_ids = set()
    connector._dump_event_refs = {}
    connector._save_bytes_total = 0
    connector._load_bytes_total = 0
    connector._load_bytes_recorded = False
    connector.is_save = False
    connector.need_load = False
    connector.enable_event_sync = True
    connector._state_group_ids = {0}
    connector._connector_worker_meta = hla.HLAWorkerMetadata(is_mla=False)
    connector.tp_rank = 0
    connector.tp_size = 1
    connector.dcp_rank = 0
    connector.dcp_world_size = 1
    connector.pcp_rank = 0
    connector.pcp_world_size = 1
    connector.is_mla = False
    connector._scope_blocks = lambda ucm, vllm, gids, n, is_dump: (
        list(ucm),
        list(ucm),
        list(vllm),
        list(gids),
    )
    connector._keep_owned = lambda ctx, ucm, vllm, gids: (ctx, ucm, vllm, gids)

    event_seq = [10]
    destroyed = []

    def next_event():
        val = event_seq[0]
        event_seq[0] += 1
        return val

    connector._get_event_handle = next_event
    connector.device = SimpleNamespace(destroy_event_handle=destroyed.append)

    class FakeStore:
        def __init__(self):
            self.tasks = []

        def check(self, task):
            return task["done"]

    connector.store = FakeStore()
    submitted = []
    finished_dumps = []

    def submit_dump(store, block_ids_by_request, keys, slots, ptrs, event_handle):
        task = {
            "keys": list(keys),
            "slots": list(slots),
            "event": event_handle,
            "done": False,
        }
        store.tasks.append(task)
        submitted.append(task)
        return task

    connector._rank_consistency = SimpleNamespace(
        submit_dump=submit_dump,
        wait_dump=lambda task: None,
        finish_dump=lambda req_ids: finished_dumps.append(set(req_ids)),
    )
    layout = object.__new__(hla.HybridLinearAttentionLayout)
    layout.width = 1
    layout.direct_group_bytes = {0: 16}
    layout.layer_column_bytes = {"full0": 8, "tail0": 4, "mtp0": 4}
    layout.extract_block_addrs = lambda vllm_ids, gids: np.zeros(
        (len(vllm_ids), 1), dtype=np.uint64
    )
    layout.extract_layer_addrs = lambda layer_name, vllm_ids: np.zeros(
        (len(vllm_ids), 1), dtype=np.uint64
    )
    layout.group_pairs = {0: {0, 1}}
    connector.kv_cache_layout = layout
    if layerwise:
        connector.layer_order = ["full0", "tail0", "mtp0"]
        connector.checkpoint_windows = [["full0"], ["tail0"], ["mtp0"]]
        connector._checkpoint_to_window = {"full0": 0}
        connector.layer_to_group = {"full0": 0, "tail0": 0, "mtp0": 0}
        connector.layer_to_slot = {"full0": 0, "tail0": 1, "mtp0": 2}
        connector._max_slot = 2
        connector._deferred_dump_layers = {"mtp0"}
        connector._group_commit_layer = {0: "mtp0"}
        connector.kv_cache_layout.group_pairs = {0: {0, 1, 2}}

    def bind(metadata):
        connector._connector_metadata = metadata
        connector._wait_for_save_called = False
        connector._flushed_final_dump_req_ids = set()
        connector._reported_dump_batch_id = False
        connector._dump_batches_reaped_this_step = False

    connector._get_connector_metadata = lambda: connector._connector_metadata
    connector._poll_pending_hla_loads = lambda: set()
    connector._record_load_bytes = lambda: None
    connector._bind = bind
    return connector, submitted, event_seq, destroyed, finished_dumps


def _req_meta(keys, vllm_ids, gids=None):
    return SimpleNamespace(
        dump_block_ids=(list(keys), list(vllm_ids)),
        dump_group_ids=list(gids if gids is not None else [0] * len(keys)),
        dump_full_attn_count=0,
    )


def test_hla_layerwise_defer_finalize_aclgraph_splits_finished_and_active(hla):
    conn, submitted, event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=True
    )
    meta = hla.UCMConnectorMetadata(
        {
            "r_fin": _req_meta([b"fin_0"], [1]),
            "r_active": _req_meta([b"act_0"], [2]),
        },
        set(),
        dump_batch_id=7,
    )
    conn._bind(meta)

    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn._wait_for_save_called is False
    assert conn._dumped_layers == set()
    assert conn._dumped_group_slots == set()
    assert conn._dump_tasks == []
    assert conn._connector_worker_meta.completed_dump_batches == {}
    assert {(k, s) for t in submitted for k, s in zip(t["keys"], t["slots"])} == {
        (b"fin_0", 0),
        (b"fin_0", 1),
        (b"fin_0", 2),
    }
    assert all(t["event"] == 10 for t in submitted)

    # Complete r_fin before wait_for_save to ensure wait_for_save does not
    # re-add r_fin to _async_dump_req_ids.
    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert "r_fin" not in conn._async_dump_req_ids

    # Simulate speculator.propose() advancing the compute stream.
    event_seq[0] = 20
    conn.wait_for_save()

    pairs = [(k, s) for t in submitted for k, s in zip(t["keys"], t["slots"])]
    assert len(pairs) == len(set(pairs)) == 6
    active_tasks = [t for t in submitted if b"act_0" in t["keys"]]
    assert len(active_tasks) == 3
    assert all(t["event"] == 20 for t in active_tasks)
    assert "r_fin" not in conn._async_dump_req_ids
    assert conn._connector_worker_meta.completed_dump_batches == {}

    for t in active_tasks:
        t["done"] = True
    conn._dump_batches_reaped_this_step = False
    assert conn.get_finished(set()) == (None, None)
    assert conn._connector_worker_meta.completed_dump_batches == {7: 1}


def test_hla_layerwise_defer_finalize_eager_holds_r_fin_until_target_tasks_finish(hla):
    conn, submitted, event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=True
    )
    meta = hla.UCMConnectorMetadata(
        {
            "r_fin": _req_meta([b"fin_0"], [1]),
            "r_active": _req_meta([b"act_0"], [2]),
        },
        set(),
        dump_batch_id=9,
    )
    conn._bind(meta)

    # Eager target forward submits slot 0 for both requests.
    conn.save_kv_layer("full0", None, None)
    assert len(submitted) == 1
    assert set(submitted[0]["keys"]) == {b"fin_0", b"act_0"}
    assert submitted[0]["slots"] == [0, 0]
    assert submitted[0]["event"] == 10

    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn._wait_for_save_called is False
    assert conn._dumped_layers == {"full0"}
    assert conn._dumped_group_slots == {(0, 0)}
    assert len(conn._dump_tasks) == 1
    assert conn._connector_worker_meta.completed_dump_batches == {}
    flush_tasks = submitted[1:]
    assert {(k, s) for t in flush_tasks for k, s in zip(t["keys"], t["slots"])} == {
        (b"fin_0", 1),
        (b"fin_0", 2),
    }

    # Even if r_fin's tail/commit finish early, slot 0 is still in flight.
    for t in flush_tasks:
        t["done"] = True
    assert conn.get_finished(set()) == (None, None)

    event_seq[0] = 20
    conn.wait_for_save()
    pairs = [(k, s) for t in submitted for k, s in zip(t["keys"], t["slots"])]
    assert len(pairs) == len(set(pairs)) == 6
    active_tail = submitted[3:]
    assert {(k, s) for t in active_tail for k, s in zip(t["keys"], t["slots"])} == {
        (b"act_0", 1),
        (b"act_0", 2),
    }
    assert all(t["event"] == 20 for t in active_tail)
    assert conn._connector_worker_meta.completed_dump_batches == {}

    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {9: 1}


def test_hla_layerwise_defer_finalize_fin_only_reports_batch_id_once(hla):
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=True
    )
    meta = hla.UCMConnectorMetadata(
        {"r_fin": _req_meta([b"fin_0"], [1])},
        set(),
        dump_batch_id=11,
    )
    conn._bind(meta)

    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn._reported_dump_batch_id is True
    assert len(submitted) == 3

    conn.wait_for_save()
    assert len(submitted) == 3
    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {11: 1}


def test_hla_direct_defer_finalize_splits_and_fin_only(hla):
    conn, submitted, event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=False
    )
    conn._bind(
        hla.UCMConnectorMetadata(
            {
                "r_fin": _req_meta([b"fin_0"], [1]),
                "r_active": _req_meta([b"act_0"], [2]),
            },
            set(),
            dump_batch_id=13,
        )
    )
    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn._wait_for_save_called is False
    assert [t["keys"] for t in submitted] == [[b"fin_0"]]
    assert submitted[0]["event"] == 10
    assert conn._connector_worker_meta.completed_dump_batches == {}

    submitted[0]["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert "r_fin" not in conn._async_dump_req_ids

    event_seq[0] = 20
    conn.wait_for_save()
    assert [t["keys"] for t in submitted] == [[b"fin_0"], [b"act_0"]]
    assert submitted[1]["event"] == 20
    assert "r_fin" not in conn._async_dump_req_ids
    submitted[1]["done"] = True
    conn._dump_batches_reaped_this_step = False
    assert conn.get_finished(set()) == (None, None)
    assert conn._connector_worker_meta.completed_dump_batches == {13: 1}

    submitted.clear()
    conn._connector_worker_meta.completed_dump_batches.clear()
    conn._bind(
        hla.UCMConnectorMetadata(
            {"r_fin2": _req_meta([b"fin_1"], [3])},
            set(),
            dump_batch_id=14,
        )
    )
    assert conn.get_finished({"r_fin2"}) == (None, None)
    assert conn.get_finished({"r_fin2"}) == (None, None)
    conn.wait_for_save()
    assert [t["keys"] for t in submitted] == [[b"fin_1"]]
    submitted[0]["done"] = True
    assert conn.get_finished(set()) == ({"r_fin2"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {14: 1}


def test_hla_layerwise_defer_finalize_eager_fin_only_waits_for_flush_tasks(hla):
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=True
    )
    conn._bind(
        hla.UCMConnectorMetadata(
            {"r_fin": _req_meta([b"fin_0"], [1])},
            set(),
            dump_batch_id=15,
        )
    )

    conn.save_kv_layer("full0", None, None)
    assert len(submitted) == 1
    assert conn.get_finished({"r_fin"}) == (None, None)
    assert conn._reported_dump_batch_id is False
    assert 15 in conn._open_dump_batch_ids
    assert conn._connector_worker_meta.completed_dump_batches == {}

    conn.wait_for_save()
    assert conn._reported_dump_batch_id is True
    assert 15 not in conn._open_dump_batch_ids
    assert len(submitted) == 3

    # Target-forward batch finishes before flushed tail/commit tasks.
    submitted[0]["done"] = True
    assert conn.get_finished(set()) == (None, None)
    assert conn._connector_worker_meta.completed_dump_batches == {}

    submitted[1]["done"] = True
    assert conn.get_finished(set()) == (None, None)
    assert conn._connector_worker_meta.completed_dump_batches == {}

    submitted[2]["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {15: 1}


@pytest.mark.parametrize("layerwise", [False, True])
def test_hla_defer_finalize_empty_wait_for_save_waits_for_flushed_batch(hla, layerwise):
    # Subcase A: wait_for_save submits no tasks while Batch_1 is still running.
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=layerwise
    )
    conn._failure_req_ids = {"r_active"}
    conn._bind(
        hla.UCMConnectorMetadata(
            {
                "r_fin": _req_meta([b"fin_0"], [1]),
                "r_active": _req_meta([b"act_0"], [2]),
            },
            set(),
            dump_batch_id=16,
        )
    )
    assert conn.get_finished({"r_fin"}) == (None, None)
    assert submitted
    conn.wait_for_save()
    assert conn._connector_worker_meta.completed_dump_batches == {}
    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {16: 1}

    # Subcase B: Batch_1 finishes before wait_for_save submits no tasks.
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=layerwise
    )
    conn._failure_req_ids = {"r_active"}
    conn._bind(
        hla.UCMConnectorMetadata(
            {
                "r_fin": _req_meta([b"fin_1"], [3]),
                "r_active": _req_meta([b"act_1"], [4]),
            },
            set(),
            dump_batch_id=17,
        )
    )
    assert conn.get_finished({"r_fin"}) == (None, None)
    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {}
    conn.wait_for_save()
    assert conn._connector_worker_meta.completed_dump_batches == {17: 1}


@pytest.mark.parametrize("layerwise", [False, True])
def test_hla_defer_finalize_out_of_order_and_simultaneous_completion(hla, layerwise):
    # Subcase A: Batch_2 finishes before Batch_1.
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=layerwise
    )
    conn._bind(
        hla.UCMConnectorMetadata(
            {
                "r_fin": _req_meta([b"fin_0"], [1]),
                "r_active": _req_meta([b"act_0"], [2]),
            },
            set(),
            dump_batch_id=18,
        )
    )
    assert conn.get_finished({"r_fin"}) == (None, None)
    batch1_count = len(submitted)
    conn.wait_for_save()
    assert len(submitted) > batch1_count
    for t in submitted[batch1_count:]:
        t["done"] = True
    assert conn.get_finished(set()) == (None, None)
    assert conn._connector_worker_meta.completed_dump_batches == {}
    for t in submitted[:batch1_count]:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {18: 1}

    # Subcase B: Batch_1 and Batch_2 finish in the same reap call.
    conn, submitted, _event_seq, _destroyed, _fin = _defer_finalize_hla_connector(
        hla, layerwise=layerwise
    )
    conn._bind(
        hla.UCMConnectorMetadata(
            {
                "r_fin": _req_meta([b"fin_1"], [3]),
                "r_active": _req_meta([b"act_1"], [4]),
            },
            set(),
            dump_batch_id=19,
        )
    )
    assert conn.get_finished({"r_fin"}) == (None, None)
    conn.wait_for_save()
    for t in submitted:
        t["done"] = True
    assert conn.get_finished(set()) == ({"r_fin"}, None)
    assert conn._connector_worker_meta.completed_dump_batches == {19: 1}
