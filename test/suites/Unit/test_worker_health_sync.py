"""Unit tests for one-way worker -> scheduler unhealthy store layer sync."""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest


class _FakeStore:
    def __init__(self, unhealthy: list[str] | None = None) -> None:
        self.local_unhealthy: list[str] = list(unhealthy or [])
        self.bypass_calls: list[list[str]] = []

    def get_unhealthy_layers(self) -> list[str]:
        return list(self.local_unhealthy)

    def set_bypassed_layers(self, layer_ids: list[str]) -> None:
        self.bypass_calls.append(list(layer_ids))


class _FakePPGroup:
    def __init__(self, rank: int = 0) -> None:
        self.rank_in_group = rank


def _aggregate_worker_metas(metas):
    """Mirror vLLM's KVOutputAggregator.aggregate behavior for worker_meta."""
    acc = None
    for meta in metas:
        if acc is None:
            acc = meta
        elif meta is not None:
            acc = acc.aggregate(meta)
    return acc


@pytest.fixture
def connector_modules(monkeypatch):
    """Import real connector modules with minimal stubs and restore sys.modules."""
    saved_modules = dict(sys.modules)
    pp_group_holder = [_FakePPGroup(0)]

    def _install(name: str, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class _KVConnectorRole:
        SCHEDULER = "scheduler"
        WORKER = "worker"

    class _KVConnectorBase_V1:
        def __init__(self, *args, **kwargs):
            pass

    class _KVConnectorMetadata:
        pass

    class _KVConnectorWorkerMetadata:
        pass

    class _SupportsHMA:
        pass

    class _FakePlatform:
        device_type = "cpu"

        def is_cuda(self):
            return False

        def is_npu(self):
            return False

    class _FakeArray(list):
        pass

    _install(
        "numpy",
        ndarray=_FakeArray,
        bool_=bool,
        uint64=int,
        int64=int,
        uint8=int,
    )
    _install(
        "torch",
        Tensor=type("Tensor", (), {}),
        dtype=type("dtype", (), {}),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
        int8="int8",
        uint8="uint8",
        device=lambda x: x,
    )
    _install("vllm")
    _install("vllm.config", VllmConfig=object)
    _install("vllm.distributed")
    _install("vllm.distributed.kv_transfer")
    _install("vllm.distributed.kv_transfer.kv_connector")
    _install("vllm.distributed.kv_transfer.kv_connector.v1")
    _install(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorBase_V1=_KVConnectorBase_V1,
        KVConnectorMetadata=_KVConnectorMetadata,
        KVConnectorRole=_KVConnectorRole,
        KVConnectorWorkerMetadata=_KVConnectorWorkerMetadata,
        SupportsHMA=_SupportsHMA,
    )
    _install(
        "vllm.distributed.parallel_state",
        get_pp_group=lambda: pp_group_holder[0],
        get_world_group=lambda: SimpleNamespace(rank=0, local_rank=0, world_size=1),
        get_tp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        get_dp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    _install("vllm.model_executor")
    _install("vllm.model_executor.models")
    _install(
        "vllm.model_executor.models.utils",
        extract_layer_index=lambda name: 0,
    )
    _install("vllm.platforms", current_platform=_FakePlatform())
    _install("vllm.v1")
    _install("vllm.v1.core")
    _install("vllm.v1.core.sched")
    _install("vllm.v1.core.sched.output", SchedulerOutput=object)
    _install("vllm.v1.kv_cache_interface", KVCacheConfig=object, KVCacheSpec=object)
    _install("vllm.v1.outputs", KVConnectorOutput=object)
    _install("vllm.v1.request", RequestStatus=SimpleNamespace(PREEMPTED="preempted"))

    _install(
        "ucm.logger",
        init_logger=lambda name: SimpleNamespace(
            debug=lambda *a, **kw: None,
            info=lambda *a, **kw: None,
            info_once=lambda *a, **kw: None,
            warning=lambda *a, **kw: None,
            warning_limit=lambda *a, **kw: None,
            error=lambda *a, **kw: None,
            error_limit=lambda *a, **kw: None,
        ),
    )
    _install(
        "ucm.shared.metrics",
        ucmmetrics=SimpleNamespace(update_stats=lambda *a, **kw: None),
    )
    _install("ucm.sparse", __path__=[])
    _install("ucm.sparse.state", has_ucm_sparse=lambda: False)
    _install("ucm.sparse.utils", round_up=lambda x, y: ((x + y - 1) // y) * y)
    _install(
        "ucm.integration.vllm.patch.logger_patch",
        patch_logger=lambda *a, **kw: None,
    )
    _install("yaml", safe_load=lambda *a, **kw: {})
    _install("psutil")
    _install("prometheus_client", Counter=object, Gauge=object, Histogram=object)
    _install(
        "vllm.v1.kv_cache_interface",
        KVCacheConfig=object,
        KVCacheSpec=object,
        FullAttentionSpec=type("FullAttentionSpec", (), {}),
        SlidingWindowSpec=type("SlidingWindowSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )

    for mod_name in (
        "ucm.integration.vllm.ucm_connector",
        "ucm.integration.vllm.hma_connector",
        "ucm.integration.vllm.hla_connector",
    ):
        sys.modules.pop(mod_name, None)

    ucm_conn = importlib.import_module("ucm.integration.vllm.ucm_connector")
    hma_conn = importlib.import_module("ucm.integration.vllm.hma_connector")
    hla_conn = importlib.import_module("ucm.integration.vllm.hla_connector")
    try:
        yield ucm_conn, hma_conn, hla_conn, pp_group_holder
    finally:
        for name in list(sys.modules):
            if name not in saved_modules:
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _make_direct_worker(ucm_conn, store, *, consistency_enabled: bool, is_mla: bool):
    worker = object.__new__(ucm_conn.UCMDirectConnector)
    worker.store = store
    worker._rank_consistency = ucm_conn.RankConsistencyManager(
        is_scheduler=False, use_consistency_manager=consistency_enabled
    )
    worker._connector_worker_meta = ucm_conn.UCMWorkerMetadata(is_mla=is_mla)
    worker._last_reported_unhealthy_layers = set()
    return worker


def _make_direct_scheduler(ucm_conn, store, *, consistency_enabled: bool):
    sched = object.__new__(ucm_conn.UCMDirectConnector)
    sched.store = store
    sched._rank_consistency = ucm_conn.RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=consistency_enabled
    )
    sched.requests_meta = {}
    sched._bypassed_layers = set()
    return sched


def test_single_rank_unhealthy_sync_and_recovery_without_rank_consistency(
    connector_modules,
):
    ucm_conn, _, _, _ = connector_modules
    w0_store = _FakeStore()
    w1_store = _FakeStore()
    sched_store = _FakeStore()

    w0 = _make_direct_worker(ucm_conn, w0_store, consistency_enabled=False, is_mla=True)
    w1 = _make_direct_worker(ucm_conn, w1_store, consistency_enabled=False, is_mla=True)
    sched = _make_direct_scheduler(ucm_conn, sched_store, consistency_enabled=False)

    # Steady healthy state: neither worker emits metadata.
    assert w0.build_connector_worker_meta() is None
    assert w1.build_connector_worker_meta() is None

    # Rank 1 detects unhealthy Posix layer while rank 0 stays healthy.
    w1_store.local_unhealthy = ["pipeline/0:PosixStore"]
    agg = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg is not None
    assert agg.unhealthy_layers == {"pipeline/0:PosixStore"}
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"]]

    # While rank 1 remains unhealthy, it keeps reporting, and scheduler skips redundant calls.
    agg2 = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg2 is not None
    assert agg2.unhealthy_layers == {"pipeline/0:PosixStore"}
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg2))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"]]

    # Rank 1 recovers: emits one recovery metadata clearing the scheduler bypass.
    w1_store.local_unhealthy = []
    agg3 = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg3 is not None
    assert agg3.unhealthy_layers == set()
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg3))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"], []]

    # After recovery is reported, steady healthy state returns None again.
    assert w0.build_connector_worker_meta() is None
    assert w1.build_connector_worker_meta() is None


def test_partial_recovery_keeps_scheduler_blocked_until_all_ranks_recover(
    connector_modules,
):
    ucm_conn, _, _, _ = connector_modules
    w0_store = _FakeStore(["pipeline/0:PosixStore"])
    w1_store = _FakeStore(["pipeline/0:PosixStore"])
    sched_store = _FakeStore()

    w0 = _make_direct_worker(ucm_conn, w0_store, consistency_enabled=False, is_mla=True)
    w1 = _make_direct_worker(ucm_conn, w1_store, consistency_enabled=False, is_mla=True)
    sched = _make_direct_scheduler(ucm_conn, sched_store, consistency_enabled=False)

    agg = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"]]

    # Rank 0 recovers while rank 1 is still unhealthy: union keeps layer bypassed.
    w0_store.local_unhealthy = []
    agg = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg is not None
    assert agg.unhealthy_layers == {"pipeline/0:PosixStore"}
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"]]

    # Rank 1 recovers too: scheduler re-enables lookup.
    w1_store.local_unhealthy = []
    agg = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg is not None
    assert agg.unhealthy_layers == set()
    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"], []]


def test_pp_applies_unhealthy_layer_across_all_stage_stores(connector_modules):
    ucm_conn, _, _, pp_group_holder = connector_modules
    w_pp0_store = _FakeStore()
    w_pp1_store = _FakeStore(["pipeline/0:PosixStore"])
    s_pp0_store = _FakeStore()
    s_pp1_store = _FakeStore()

    w_pp0 = _make_direct_worker(
        ucm_conn, w_pp0_store, consistency_enabled=True, is_mla=False
    )
    w_pp1 = _make_direct_worker(
        ucm_conn, w_pp1_store, consistency_enabled=True, is_mla=False
    )

    sched = _make_direct_scheduler(ucm_conn, s_pp0_store, consistency_enabled=True)
    sched._pp_stores = [s_pp0_store, s_pp1_store]

    pp_group_holder[0] = _FakePPGroup(0)
    m0 = w_pp0.build_connector_worker_meta()
    pp_group_holder[0] = _FakePPGroup(1)
    m1 = w_pp1.build_connector_worker_meta()

    agg = _aggregate_worker_metas([m0, m1])
    assert agg is not None
    assert agg.unhealthy_layers == {"pipeline/0:PosixStore"}

    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert s_pp0_store.bypass_calls == [["pipeline/0:PosixStore"]]
    assert s_pp1_store.bypass_calls == [["pipeline/0:PosixStore"]]


def test_fawa_applies_unhealthy_layer_across_fa_and_wa_stores(connector_modules):
    ucm_conn, hma_conn, _, _ = connector_modules
    w_fa = _FakeStore()
    w_wa = _FakeStore(["pipeline/0:PosixStore"])
    s_fa = _FakeStore()
    s_wa = _FakeStore()

    worker = object.__new__(hma_conn.UCMFAWAConnector)
    worker.fa_store = w_fa
    worker.wa_store = w_wa
    worker._rank_consistency = ucm_conn.RankConsistencyManager(
        is_scheduler=False, use_consistency_manager=False
    )
    worker._connector_worker_meta = ucm_conn.UCMWorkerMetadata(is_mla=True)
    worker._last_reported_unhealthy_layers = set()

    sched = object.__new__(hma_conn.UCMFAWAConnector)
    sched.fa_store = s_fa
    sched.wa_store = s_wa
    sched._rank_consistency = ucm_conn.RankConsistencyManager(
        is_scheduler=True, use_consistency_manager=False
    )
    sched.requests_meta = {}
    sched._bypassed_layers = set()

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.unhealthy_layers == {"pipeline/0:PosixStore"}

    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
    assert s_fa.bypass_calls == [["pipeline/0:PosixStore"]]
    assert s_wa.bypass_calls == [["pipeline/0:PosixStore"]]


def test_hla_worker_metadata_aggregates_unhealthy_layers(connector_modules):
    _, _, hla_conn, _ = connector_modules
    m0 = hla_conn.HLAWorkerMetadata(
        is_mla=False,
        pp_rank=0,
        unhealthy_layers={"pipeline/0:PosixStore"},
    )
    m1 = hla_conn.HLAWorkerMetadata(
        is_mla=False,
        pp_rank=1,
        unhealthy_layers={"pipeline/1:MooncakeStore"},
    )
    merged = m0.aggregate(m1)
    assert merged.unhealthy_layers == {
        "pipeline/0:PosixStore",
        "pipeline/1:MooncakeStore",
    }


def test_rank_consistency_enabled_combines_dump_and_health_sync(connector_modules):
    ucm_conn, _, _, _ = connector_modules
    w0_store = _FakeStore()
    w1_store = _FakeStore(["pipeline/0:PosixStore"])
    sched_store = _FakeStore()

    w0 = _make_direct_worker(ucm_conn, w0_store, consistency_enabled=True, is_mla=False)
    w1 = _make_direct_worker(ucm_conn, w1_store, consistency_enabled=True, is_mla=False)
    sched = _make_direct_scheduler(ucm_conn, sched_store, consistency_enabled=True)

    common = ("FA", "req", b"b0")
    w0._rank_consistency._dump_succeeded_blocks.update({common, ("FA", "req", b"b1")})
    w1._rank_consistency._dump_succeeded_blocks.add(common)

    agg = _aggregate_worker_metas(
        [w0.build_connector_worker_meta(), w1.build_connector_worker_meta()]
    )
    assert agg is not None
    assert agg.dump_succeeded_blocks == {common}
    assert agg.unhealthy_layers == {"pipeline/0:PosixStore"}

    sched.update_connector_output(SimpleNamespace(kv_connector_worker_meta=agg))
    assert sched_store.bypass_calls == [["pipeline/0:PosixStore"]]


def test_sharded_dump_success_unions_disjoint_writers(connector_modules):
    ucm_conn, _, _, _ = connector_modules
    rank0 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_sharded=True,
        dump_succeeded_blocks={("FA", "r", b"s0", 2)},
    )
    rank1 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_sharded=True,
        dump_succeeded_blocks={("FA", "r", b"s1", 2)},
    )
    assert rank0.aggregate(rank1).dump_succeeded_blocks == {
        ("FA", "r", b"s0", 2),
        ("FA", "r", b"s1", 2),
    }


def test_head_partition_dump_success_still_intersects(connector_modules):
    ucm_conn, _, _, _ = connector_modules
    rank0 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_succeeded_blocks={("FA", "r", b"k", 2), ("FA", "r", b"z", 2)},
    )
    rank1 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_succeeded_blocks={("FA", "r", b"k", 2)},
    )
    assert rank0.aggregate(rank1).dump_succeeded_blocks == {("FA", "r", b"k", 2)}


def test_pp_stages_intersect_sharded_dump_success(connector_modules):
    ucm_conn, _, _, _ = connector_modules
    stage0_rank0 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_sharded=True,
        pp_rank=0,
        dump_succeeded_blocks={("FA", "r", b"s0", 2)},
    )
    stage0_rank1 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_sharded=True,
        pp_rank=0,
        dump_succeeded_blocks={("FA", "r", b"s1", 2)},
    )
    stage1 = ucm_conn.UCMWorkerMetadata(
        is_mla=False,
        dump_sharded=True,
        pp_rank=1,
        dump_succeeded_blocks={("FA", "r", b"s0", 2)},
    )
    merged = stage0_rank0.aggregate(stage0_rank1).aggregate(stage1)
    assert merged.dump_succeeded_blocks == {("FA", "r", b"s0", 2)}
