"""Unit tests for homogeneous MLA and GQA P/D disaggregation in UCM."""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_vllm_stubs() -> None:
    """Install minimal vLLM/UCM C-ext stubs so ucm_connector can be imported on CPU."""
    if "vllm.distributed.kv_transfer.kv_connector.v1.base" in sys.modules:
        return

    def _pkg(name: str, path: Path | None = None) -> ModuleType:
        parent_name, _, child_name = name.rpartition(".")
        if parent_name and parent_name not in sys.modules:
            _pkg(parent_name, path.parent if path is not None else None)
        m = sys.modules.get(name)
        if m is None:
            m = ModuleType(name)
            m.__path__ = [str(path)] if path is not None else []
            sys.modules[name] = m
        if parent_name:
            setattr(sys.modules[parent_name], child_name, m)
        return m

    def _mod(name: str, **attrs) -> ModuleType:
        parent_name, _, child_name = name.rpartition(".")
        if parent_name and parent_name not in sys.modules:
            _pkg(parent_name)
        m = sys.modules.get(name)
        if m is None:
            m = ModuleType(name)
            sys.modules[name] = m
        for k, v in attrs.items():
            setattr(m, k, v)
        if parent_name:
            setattr(sys.modules[parent_name], child_name, m)
        return m

    _pkg("ucm", REPO_ROOT / "ucm")
    _pkg("ucm.integration", REPO_ROOT / "ucm" / "integration")
    _pkg("ucm.integration.vllm", REPO_ROOT / "ucm" / "integration" / "vllm")
    _pkg(
        "ucm.integration.vllm.patch",
        REPO_ROOT / "ucm" / "integration" / "vllm" / "patch",
    )
    _pkg(
        "ucm.integration.vllm.patch.v0300",
        REPO_ROOT / "ucm" / "integration" / "vllm" / "patch" / "v0300",
    )

    class _KVConnectorRole:
        SCHEDULER = "SCHEDULER"
        WORKER = "WORKER"

    class _KVConnectorBase_V1:
        def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata = None

        def bind_connector_metadata(self, metadata):
            self._connector_metadata = metadata

        def clear_connector_metadata(self):
            self._connector_metadata = None

        def has_connector_metadata(self):
            return self._connector_metadata is not None

        def _get_connector_metadata(self):
            return self._connector_metadata

        def get_kv_connector_stats(self):
            return None

    class _KVConnectorMetadata:
        pass

    class _KVConnectorWorkerMetadata:
        pass

    class _SupportsHMA:
        pass

    _mod("vllm.config", VllmConfig=object)
    _mod(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorBase_V1=_KVConnectorBase_V1,
        KVConnectorMetadata=_KVConnectorMetadata,
        KVConnectorRole=_KVConnectorRole,
        KVConnectorWorkerMetadata=_KVConnectorWorkerMetadata,
        KVConnectorTransferResults=SimpleNamespace,
        SupportsHMA=_SupportsHMA,
    )
    _mod(
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
        KVConnectorPromMetrics=object,
        KVConnectorStats=SimpleNamespace,
        PromMetric=object,
        PromMetricT=object,
    )
    _mod(
        "vllm.distributed",
        get_pcp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        get_dcp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    _mod(
        "vllm.distributed.parallel_state",
        get_world_group=lambda: SimpleNamespace(rank=0, local_rank=0, world_size=1),
        get_pp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        get_pcp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
        get_dcp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    _mod(
        "vllm.model_executor.models.utils",
        extract_layer_index=lambda name: int(name.split(".")[1]),
    )
    _mod(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            device_type="npu", is_cuda=lambda: False, is_cuda_alike=lambda: False
        ),
    )
    _mod("vllm.v1.core.sched.output", SchedulerOutput=object)
    _mod(
        "vllm.v1.kv_cache_interface",
        FullAttentionSpec=type("FullAttentionSpec", (), {}),
        KVCacheConfig=type("KVCacheConfig", (), {}),
        KVCacheSpec=type("KVCacheSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        MLAAttentionSpec=type("MLAAttentionSpec", (), {}),
        SlidingWindowSpec=type("SlidingWindowSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    _mod("vllm.v1.outputs", KVConnectorOutput=object)
    _mod(
        "vllm.v1.request",
        RequestStatus=SimpleNamespace(
            PREEMPTED="PREEMPTED", FINISHED_ABORTED="FINISHED_ABORTED"
        ),
    )

    if "torch" not in sys.modules:
        _mod("torch", Tensor=object, dtype=str)

    if "wrapt" not in sys.modules:

        class _ObjectProxy:
            def __init__(self, wrapped):
                self.__wrapped__ = wrapped

        _mod(
            "wrapt",
            ObjectProxy=_ObjectProxy,
            register_post_import_hook=lambda *a, **k: None,
            wrap_function_wrapper=lambda *a, **k: None,
        )

    if "prometheus_client" not in sys.modules:
        _mod(
            "prometheus_client",
            Counter=MagicMock(),
            Gauge=MagicMock(),
            Histogram=MagicMock(),
        )

    class _NoOpLogger:
        def info(self, *args, **kwargs):
            pass

        def info_once(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def warning_once(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    class _FakeConfig:
        def __init__(self, kv_transfer_config):
            extra = getattr(kv_transfer_config, "kv_connector_extra_config", None)
            self._config = dict(extra) if isinstance(extra, dict) else {}

        def get_config(self):
            return self._config

    _mod("ucm.logger", init_logger=lambda name: _NoOpLogger())
    _mod(
        "ucm.integration.vllm.device",
        create_device=lambda *args, **kwargs: None,
        get_cache_device_family=lambda: "npu",
        get_current_device_id=lambda: 0,
        get_ucm_worker_torch_device=lambda local_rank: f"npu:{local_rank}",
    )
    _mod(
        "ucm.shared.metrics",
        __path__=[str(REPO_ROOT / "ucm" / "shared" / "metrics")],
        ucmmetrics=MagicMock(),
    )
    _pkg("ucm.store", REPO_ROOT / "ucm" / "store")
    _mod(
        "ucm.store.factory_v1",
        UcmConnectorFactoryV1=type(
            "UcmConnectorFactoryV1",
            (),
            {"create_connector": staticmethod(lambda *a, **k: None)},
        ),
    )
    _mod(
        "ucm.store.ucmstore_v1",
        Task=type("Task", (), {}),
        UcmKVStoreBaseV1=type("UcmKVStoreBaseV1", (), {}),
    )
    _mod("ucm.utils", Config=_FakeConfig)
    _pkg("ucm.sparse", REPO_ROOT / "ucm" / "sparse")
    _mod("ucm.sparse.state", has_ucm_sparse=lambda *args, **kwargs: False)


_install_vllm_stubs()

from ucm.integration.vllm.patch.v0300.multi_connector_handshake_patch import (
    _patch_multi_connector_pd_context,
)
from ucm.integration.vllm.pd_compat import (
    UCM_PD_SIGNATURE_PARAM,
    patch_ascend_multi_connector_merge_txfer_params,
    patch_multi_connector_merge_txfer_params,
    resolve_pd_role,
    validate_pd_peer_topology,
)
from ucm.integration.vllm.ucm_connector import (
    KVConnectorRole,
    RequestStatus,
    UCMConnector,
    UCMCPConnector,
    UCMDirectConnector,
    UCMLayerWiseConnector,
    build_kv_hash_meta,
)


class _FakeSharedStore:
    """In-memory shared KV store simulating a shared backend across P and D."""

    def __init__(self) -> None:
        self.keys: set[bytes] = set()
        self.lookup_calls = 0
        self.dumped_keys: list[bytes] = []

    def lookup_on_prefix(self, block_ids: list[bytes]) -> int:
        self.lookup_calls += 1
        hit = -1
        for i, key in enumerate(block_ids):
            if key in self.keys:
                hit = i
            else:
                break
        return hit

    def lookup(self, block_ids: list[bytes]) -> list[bool]:
        self.lookup_calls += 1
        return [key in self.keys for key in block_ids]

    def prefetch(self, block_ids: list[bytes]) -> None:
        pass

    def record_dump(self, block_ids: list[bytes]) -> None:
        for key in block_ids:
            self.keys.add(key)
            self.dumped_keys.append(key)


def _make_vllm_config(
    *,
    model: str = "/mnt/model/Qwen3-8B",
    is_mla: bool = False,
    tp_size: int = 2,
    pp_size: int = 1,
    dp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    interleave: int = 1,
    block_size: int = 4,
    dtype: str = "torch.bfloat16",
    spec_method: str | None = None,
    spec_tokens: int = 0,
    cache_dtype: str = "auto",
    kv_role: str = "kv_both",
    use_layerwise: bool = True,
    use_decode_offload: bool = True,
    storage_backend: str = "/shared/kv",
    extra_config: dict | None = None,
    outer_pd_context: dict | None = None,
):
    launch_cfg = {
        "ucm_connectors": [
            {
                "ucm_connector_name": "UcmPipelineStore",
                "ucm_connector_config": {
                    "store_pipeline": "Cache|Posix",
                    "storage_backends": storage_backend,
                    "cache_buffer_capacity_gb": 4,
                    "posix_capacity_gb": 100,
                },
            }
        ],
        "use_layerwise": use_layerwise,
        "use_decode_offload": use_decode_offload,
        "persist_token_threshold": 0,
        "enable_event_sync": False,
        "use_consistency_manager": False,
    }
    if extra_config:
        launch_cfg.update(extra_config)

    ktc = SimpleNamespace(
        kv_role=kv_role,
        engine_id=f"eng-{kv_role}-{dp_size}",
        kv_connector_extra_config=launch_cfg,
        kv_load_failure_policy="fail",
    )
    if outer_pd_context is not None:
        ktc._ucm_pd_context = outer_pd_context

    spec_cfg = (
        SimpleNamespace(method=spec_method, num_speculative_tokens=spec_tokens)
        if spec_method is not None
        else None
    )
    dtype_obj = SimpleNamespace(itemsize=2)
    dtype_obj.__str__ = lambda self=dtype_obj: dtype  # type: ignore[assignment]

    class _Dtype:
        itemsize = 2

        def __str__(self) -> str:
            return dtype

    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model,
            served_model_name=model.rstrip("/").split("/")[-1],
            is_deepseek_mla=is_mla,
            dtype=_Dtype(),
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(num_hidden_layers=4),
            get_num_layers=lambda _pc: 4 // pp_size,
            get_num_kv_heads=lambda _pc: 1 if is_mla else 4 // tp_size,
            get_head_size=lambda: 64,
        ),
        parallel_config=SimpleNamespace(
            rank=0,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            data_parallel_size=dp_size,
            data_parallel_rank=0,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=interleave,
            world_size=tp_size * pp_size * pcp_size,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype=cache_dtype,
        ),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto"),
        additional_config={},
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        speculative_config=spec_cfg,
        kv_transfer_config=ktc,
    )


def _simulate_worker_dump_to_shared_store(
    connector: UCMDirectConnector,
    metadata,
    shared_store: _FakeSharedStore,
    tp_size: int,
    pcp_size: int = 1,
    dcp_size: int = 1,
) -> list[bytes]:
    """Simulate all worker ranks dumping blocks from scheduler metadata."""
    dumped: list[bytes] = []
    vllm_cfg = connector._vllm_config
    is_cp = isinstance(connector, UCMCPConnector)
    for req_meta in metadata.request_meta.values():
        keys, blocks = req_meta.dump_block_ids
        if not keys:
            continue
        if is_cp:
            topo = connector.cp_topology
            for pcp_rank in range(pcp_size):
                for tp_rank in range(tp_size):
                    if dcp_size == 1:
                        dcp_rank = 0
                    elif pcp_size == 1:
                        dcp_rank = tp_rank % dcp_size
                    elif dcp_size == pcp_size:
                        dcp_rank = pcp_rank
                    else:
                        dcp_rank = pcp_rank * tp_size + tp_rank
                    local_keys = topo.local_keys(keys, dcp_rank, blocks)
                    head_part = topo.head_partition(tp_rank)
                    for key in local_keys:
                        if not topo.owns_dump_key(key, tp_rank, pcp_rank):
                            continue
                        store_key = key
                        if head_part != 0 and not connector.is_mla:
                            hasher = connector._other_rank_hashers[head_part - 1]
                            store_key = hasher(key)
                        shared_store.record_dump([store_key])
                        dumped.append(store_key)
        else:
            for tp_rank in range(tp_size):
                if connector.is_mla:
                    start = req_meta.dump_block_start
                    key_slice = slice((tp_rank - start) % tp_size, None, tp_size)
                    rank_keys = keys[key_slice]
                else:
                    rank_keys = keys
                if not rank_keys:
                    continue
                if tp_rank != 0 and not connector.is_mla:
                    hasher = connector._other_rank_hashers[tp_rank - 1]
                    store_keys = [hasher(k) for k in rank_keys]
                else:
                    store_keys = list(rank_keys)
                shared_store.record_dump(store_keys)
                dumped.extend(store_keys)
    return dumped


@pytest.mark.parametrize("is_mla", [False, True], ids=["gqa", "mla"])
@pytest.mark.parametrize("use_layerwise", [True, False], ids=["layerwise", "direct"])
def test_homogeneous_pd_mla_and_gqa_decode_offload_hits_on_prefill(
    monkeypatch, tmp_path, is_mla, use_layerwise
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )

    model = "/mnt/model/DeepSeek-V2-Lite" if is_mla else "/mnt/model/Qwen3-8B"
    p_cfg = _make_vllm_config(
        model=model,
        is_mla=is_mla,
        tp_size=2,
        dp_size=1,
        block_size=4,
        kv_role="kv_producer",
        use_layerwise=use_layerwise,
        use_decode_offload=False,
        storage_backend=str(tmp_path),
    )
    d_cfg = _make_vllm_config(
        model=model,
        is_mla=is_mla,
        tp_size=2,
        dp_size=2,  # Heterogeneous DP size (1P2D) is allowed in homogeneous PD.
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=use_layerwise,
        use_decode_offload=True,
        storage_backend=str(tmp_path),
    )

    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    try:
        assert d_conn.connector._is_kv_consumer is True
        assert p_conn.connector._is_kv_consumer is False

        # Turn 1 on Prefill: 6 prompt tokens -> 1 full block [0..3], 2 tail tokens [4..5].
        prompt_tokens = [10, 11, 12, 13, 14, 15]
        p_req = SimpleNamespace(
            request_id="req-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=6,
            num_prompt_tokens=6,
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-t1", block_ids=([100, 101],), num_computed_tokens=0
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"req-t1": 6},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        assert len(p_meta.request_meta["req-t1"].dump_block_ids[0]) == 1
        _simulate_worker_dump_to_shared_store(
            p_conn.connector, p_meta, shared_store, tp_size=2
        )
        keys_after_prefill = set(shared_store.keys)

        # Turn 1 on Decode: kv_consumer MUST NOT lookup store or re-dump block 0.
        lookup_before_d = shared_store.lookup_calls
        d_req = SimpleNamespace(
            request_id="req-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=6,
            num_prompt_tokens=6,
            num_computed_tokens=5,
            num_output_placeholders=0,
            max_tokens=8,
        )
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert shared_store.lookup_calls == lookup_before_d
        assert d_conn.connector.requests_meta["req-t1"].next_dump_block == 1

        # MultiConnector invokes update_state_after_alloc(..., 0) for non-chosen UCM.
        d_conn.update_state_after_alloc(
            d_req, SimpleNamespace(get_block_ids=lambda: ([],)), 0
        )
        assert d_conn.connector.requests_meta["req-t1"].next_dump_block == 1

        # First decode step after P2P finishes (computed 5 -> 6): no load, no dump of block 0.
        d_meta_0 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-t1", block_ids=([200, 201],), num_computed_tokens=5
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"req-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        assert "req-t1" not in d_meta_0.request_meta

        # Decode generates tokens 6..11 (completing block 1 [4..7] during decode
        # and block 2 [8..11] on request_finished).
        d_req.all_token_ids.extend([16, 17, 18])
        d_req.num_computed_tokens = 8
        d_meta_1 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-t1"],
                    new_block_ids=[([202],)],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[7],
                ),
                num_scheduled_tokens={"req-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        assert d_meta_1.request_meta["req-t1"].load_block_ids == ([], [])
        assert d_meta_1.request_meta["req-t1"].dump_block_ids[1] == [201]
        assert d_meta_1.request_meta["req-t1"].dump_block_start == 1
        _simulate_worker_dump_to_shared_store(
            d_conn.connector, d_meta_1, shared_store, tp_size=2
        )
        assert len(shared_store.keys) > len(keys_after_prefill)

        # Decode computes tokens 8..11 and finishes on EOS token 12 -> final block 2 dump.
        d_req.all_token_ids.extend([19, 20, 21, 22])  # len=13, committed=12
        d_req.num_computed_tokens = 12
        d_conn.connector.requests_meta["req-t1"].token_processed = 12
        assert d_conn.request_finished(d_req, [200, 201, 202, 203]) == (True, None)
        d_meta_final = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={},
                finished_req_ids={"req-t1"},
                preempted_req_ids=set(),
            )
        )
        assert d_meta_final.request_meta["req-t1"].dump_block_ids[1] == [202]
        assert d_meta_final.request_meta["req-t1"].dump_block_start == 2
        _simulate_worker_dump_to_shared_store(
            d_conn.connector, d_meta_final, shared_store, tp_size=2
        )

        # Turn 2 on Prefill: prompt includes all 12 Turn-1 tokens + 3 new follow-up tokens.
        # P MUST HIT ALL 3 full blocks (block 0 from P + blocks 1 & 2 from D)!
        turn2_tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 90, 91, 92]
        p_req2 = SimpleNamespace(
            request_id="req-t2",
            status=None,
            all_token_ids=turn2_tokens,
            num_tokens=len(turn2_tokens),
            num_prompt_tokens=len(turn2_tokens),
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        hit_tokens, load_async = p_conn.get_num_new_matched_tokens(p_req2, 0)
        assert hit_tokens == 12
        assert load_async is (not use_layerwise)
    finally:
        p_conn.shutdown()
        d_conn.shutdown()


@pytest.mark.parametrize(
    ("is_mla", "pcp_size", "dcp_size"),
    [
        (True, 2, 1),
        (True, 1, 2),
        (False, 2, 1),
    ],
    ids=["mla-pcp2", "mla-dcp2", "gqa-pcp2"],
)
def test_homogeneous_pd_cp_connector_hits_across_p_and_d(
    monkeypatch, tmp_path, is_mla, pcp_size, dcp_size
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    model = "/mnt/model/DeepSeek-V2-Lite" if is_mla else "/mnt/model/Qwen3-8B"
    p_cfg = _make_vllm_config(
        model=model,
        is_mla=is_mla,
        tp_size=2,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        block_size=4,
        kv_role="kv_producer",
        use_layerwise=True,
        use_decode_offload=False,
        storage_backend=str(tmp_path),
    )
    d_cfg = _make_vllm_config(
        model=model,
        is_mla=is_mla,
        tp_size=2,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        use_decode_offload=True,
        storage_backend=str(tmp_path),
    )
    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    try:
        assert isinstance(p_conn.connector, UCMCPConnector)
        assert isinstance(d_conn.connector, UCMCPConnector)
        logical_bs = 4 * dcp_size

        # Turn 1 prompt = 1.5 logical blocks
        prompt = list(range(100, 100 + logical_bs + 2))
        p_req = SimpleNamespace(
            request_id="cp-1",
            status=None,
            all_token_ids=list(prompt),
            num_tokens=len(prompt),
            num_prompt_tokens=len(prompt),
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="cp-1", block_ids=([10, 11],), num_computed_tokens=0
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"cp-1": len(prompt)},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        _simulate_worker_dump_to_shared_store(
            p_conn.connector,
            p_meta,
            shared_store,
            tp_size=2,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
        )

        # Decode completes logical block 1 (tokens [logical_bs .. 2*logical_bs))
        d_req = SimpleNamespace(
            request_id="cp-1",
            status=None,
            all_token_ids=list(prompt),
            num_tokens=len(prompt),
            num_prompt_tokens=len(prompt),
            num_computed_tokens=len(prompt) - 1,
            num_output_placeholders=0,
            max_tokens=logical_bs,
        )
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="cp-1",
                        block_ids=([20, 21],),
                        num_computed_tokens=len(prompt) - 1,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"cp-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        # Fill remaining tokens of logical block 1 + 1 extra token
        needed = 2 * logical_bs - len(prompt) + 1
        d_req.all_token_ids.extend(range(200, 200 + needed))
        d_meta_1 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["cp-1"],
                    new_block_ids=[([22],)],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[2 * logical_bs - 1],
                ),
                num_scheduled_tokens={"cp-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        assert d_meta_1.request_meta["cp-1"].dump_block_ids[1] == [21]
        _simulate_worker_dump_to_shared_store(
            d_conn.connector,
            d_meta_1,
            shared_store,
            tp_size=2,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
        )

        # Turn 2 on Prefill hits BOTH logical block 0 (P) and logical block 1 (D)!
        turn2_prompt = list(d_req.all_token_ids[: 2 * logical_bs]) + [301, 302, 303]
        p_req2 = SimpleNamespace(
            request_id="cp-2",
            status=None,
            all_token_ids=turn2_prompt,
            num_tokens=len(turn2_prompt),
            num_prompt_tokens=len(turn2_prompt),
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        hit_tokens, _ = p_conn.get_num_new_matched_tokens(p_req2, 0)
        assert hit_tokens == 2 * logical_bs
    finally:
        p_conn.shutdown()
        d_conn.shutdown()


def test_decode_consumer_preemption_resets_block_table_and_preserves_next_dump_block(
    monkeypatch, tmp_path
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    d_cfg = _make_vllm_config(
        is_mla=False,
        tp_size=1,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        use_decode_offload=True,
        storage_backend=str(tmp_path),
    )
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    try:
        req = SimpleNamespace(
            request_id="req-preempt",
            status=None,
            all_token_ids=[0, 1, 2, 3, 4, 5],
            num_tokens=6,
            num_prompt_tokens=6,
            num_computed_tokens=5,
            num_output_placeholders=0,
            max_tokens=12,
        )
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-preempt",
                        block_ids=([10, 11],),
                        num_computed_tokens=5,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"req-preempt": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        # Complete block 1 [4..7] -> dumps block 1 (vllm block 11), next_dump_block becomes 2.
        req.all_token_ids.extend([6, 7, 8])
        meta1 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-preempt"],
                    new_block_ids=[([12],)],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[7],
                ),
                num_scheduled_tokens={"req-preempt": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        assert meta1.request_meta["req-preempt"].dump_block_ids[1] == [11]
        assert d_conn.connector.requests_meta["req-preempt"].next_dump_block == 2

        # Preempt request and re-admit with fresh physical blocks [30, 31, 32, 33].
        req.status = RequestStatus.PREEMPTED
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        assert d_conn.connector.requests_meta["req-preempt"].next_dump_block == 2

        req.all_token_ids.extend([9, 10, 11])  # 12 tokens -> block 2 ready
        meta_resumed = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-preempt",
                        block_ids=([30, 31, 32],),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"req-preempt": 12},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        # Block table MUST NOT contain stale [10, 11, 12]; block 2 must map to new block 32!
        assert d_conn.connector.requests_meta["req-preempt"].vllm_block_ids == [
            30,
            31,
            32,
        ]
        assert meta_resumed.request_meta["req-preempt"].load_block_ids == ([], [])
        assert meta_resumed.request_meta["req-preempt"].dump_block_ids[1] == [32]
    finally:
        d_conn.shutdown()


def test_multi_connector_patch_propagates_outer_role_and_rejects_heterogeneous_peer():
    class _FakeMultiConnector:
        @classmethod
        def _get_connector_classes_and_configs(cls, vllm_config):
            out = []
            for ktc in vllm_config.kv_transfer_config.kv_connector_extra_config[
                "connectors"
            ]:
                child = copy.copy(vllm_config)
                child.kv_transfer_config = SimpleNamespace(
                    kv_role=ktc["kv_role"],
                    kv_connector_extra_config=ktc["kv_connector_extra_config"],
                )
                out.append((object, child))
            return out

    _patch_multi_connector_pd_context(_FakeMultiConnector)

    # Outer MultiConnector is kv_consumer while inner UCMConnector says kv_both.
    outer_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV1",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "prefill": {"dp_size": 1, "tp_size": 2},
                            "decode": {"dp_size": 2, "tp_size": 2},
                        },
                    },
                    {
                        "kv_connector": "UCMConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {},
                    },
                ]
            },
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    entries = _FakeMultiConnector._get_connector_classes_and_configs(outer_cfg)
    ucm_child_cfg = entries[1][1]
    assert resolve_pd_role(ucm_child_cfg) == "kv_consumer"
    # Same TP=2 with different DP (1 vs 2) passes cleanly!
    validate_pd_peer_topology(ucm_child_cfg, {}, "kv_consumer")

    # Now mismatch prefill tp_size=4 vs decode tp_size=2 -> MUST raise ValueError!
    outer_cfg.kv_transfer_config.kv_connector_extra_config["connectors"][0][
        "kv_connector_extra_config"
    ]["prefill"]["tp_size"] = 4
    entries_bad = _FakeMultiConnector._get_connector_classes_and_configs(outer_cfg)
    with pytest.raises(ValueError, match="tp_size\\(prefill=4, decode=2\\)"):
        validate_pd_peer_topology(entries_bad[1][1], {}, "kv_consumer")


@pytest.mark.parametrize(
    ("base_kwargs", "mismatch_kwargs", "expected_field"),
    [
        ({}, {"tp_size": 4}, "tp_size"),
        ({"is_mla": True}, {"pp_size": 2}, "pp_size"),
        ({}, {"pp_size": 2}, "pp_size"),
        ({}, {"block_size": 8}, "block_size"),
        ({}, {"spec_method": "mtp", "spec_tokens": 1}, "spec_tokens"),
        ({}, {"use_layerwise": False}, "use_layerwise"),
        ({}, {"cache_dtype": "int8"}, "sfa_c8"),
        ({}, {"dtype": "torch.float16"}, "dtype"),
        ({}, {"pcp_size": 2}, "pcp_size"),
        ({"is_mla": True}, {"dcp_size": 2}, "dcp_size"),
        (
            {"is_mla": True, "dcp_size": 2, "pcp_size": 2, "interleave": 4},
            {"pcp_size": 1, "interleave": 4},
            "pcp_size",
        ),
        ({}, {"dcp_size": 2}, "dcp_size"),
        ({}, {"model": "/mnt/model/OtherModel"}, "model_name"),
    ],
    ids=[
        "gqa-tp-mismatch",
        "mla-pp-mismatch",
        "gqa-pp-mismatch",
        "block-size-mismatch",
        "mtp-mismatch",
        "layerwise-mismatch",
        "cache-dtype-mismatch",
        "dtype-mismatch",
        "gqa-pcp-mismatch",
        "mla-dcp-mismatch",
        "mla-pcp-with-dcp-mismatch",
        "gqa-dcp-mismatch",
        "model-mismatch",
    ],
)
def test_pd_txfer_params_handshake_logs_error_and_skips_offload_without_crashing_decode(
    monkeypatch, tmp_path, base_kwargs, mismatch_kwargs, expected_field
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    err_logger = MagicMock()
    monkeypatch.setattr("ucm.integration.vllm.ucm_connector.logger", err_logger)

    is_mla = base_kwargs.get("is_mla", mismatch_kwargs.get("is_mla", False))
    base_model = "/mnt/model/DeepSeek-V2-Lite" if is_mla else "/mnt/model/Qwen3-8B"
    p_kwargs = dict(
        model=base_model,
        is_mla=is_mla,
        tp_size=2,
        pp_size=1,
        block_size=4,
        kv_role="kv_producer",
        use_layerwise=True,
        storage_backend=str(tmp_path),
    )
    p_kwargs.update(base_kwargs)
    d_kwargs = dict(p_kwargs)
    d_kwargs["kv_role"] = "kv_consumer"
    d_kwargs.update(mismatch_kwargs)

    p_conn = UCMConnector(_make_vllm_config(**p_kwargs), KVConnectorRole.SCHEDULER)
    d_conn = UCMConnector(_make_vllm_config(**d_kwargs), KVConnectorRole.SCHEDULER)
    try:
        # No filesystem marker directory should ever be created.
        assert not (tmp_path / ".ucm_pd_compat").exists()

        # P attaches ucm_pd_signature on remote-decode prefill completion.
        p_req = SimpleNamespace(
            request_id="req-bad",
            kv_transfer_params={"do_remote_decode": True, "do_remote_prefill": False},
        )
        _, p_txfer = p_conn.request_finished(p_req, [10])
        assert p_txfer is not None and UCM_PD_SIGNATURE_PARAM in p_txfer

        # Non-remote-decode requests do not attach ucm_pd_signature.
        standalone_req = SimpleNamespace(
            request_id="req-local", kv_transfer_params=None
        )
        _, standalone_txfer = p_conn.request_finished(standalone_req, [10])
        assert standalone_txfer is None

        # Proxy forwards P's kv_transfer_params to D: D stays alive, logs ERROR
        # with the exact mismatched field, skips decode offload, and does NOT
        # cache the incompatible engine id.
        d_req = SimpleNamespace(
            request_id="req-bad",
            status=None,
            all_token_ids=list(range(10, 22)),
            num_tokens=12,
            num_prompt_tokens=12,
            num_computed_tokens=12,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_engine_id": "p-bad-1",
                **p_txfer,
            },
        )
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert "req-bad" not in d_conn.connector.requests_meta
        assert "p-bad-1" not in d_conn._verified_pd_peers
        assert err_logger.error.call_count == 1
        logged_args = " ".join(str(a) for a in err_logger.error.call_args.args)
        assert expected_field in logged_args

        # A second request from the same incompatible peer still skips offload
        # without spamming duplicate error logs.
        d_req2 = SimpleNamespace(**vars(d_req))
        d_req2.request_id = "req-bad-2"
        assert d_conn.get_num_new_matched_tokens(d_req2, 0) == (0, False)
        assert "req-bad-2" not in d_conn.connector.requests_meta
        assert err_logger.error.call_count == 1

        # Restarting P with a compatible config (new engine id) succeeds on the
        # SAME running D instance without restarting D.
        good_p_kwargs = dict(d_kwargs)
        good_p_kwargs["kv_role"] = "kv_producer"
        good_p_conn = UCMConnector(
            _make_vllm_config(**good_p_kwargs), KVConnectorRole.SCHEDULER
        )
        try:
            _, good_txfer = good_p_conn.request_finished(p_req, [10])
            d_req_good = SimpleNamespace(
                request_id="req-good",
                status=None,
                all_token_ids=list(range(10, 22)),
                num_tokens=12,
                num_prompt_tokens=12,
                num_computed_tokens=12,
                kv_transfer_params={
                    "do_remote_prefill": True,
                    "remote_engine_id": "p-good-2",
                    **good_txfer,
                },
            )
            assert d_conn.get_num_new_matched_tokens(d_req_good, 0) == (0, False)
            assert "p-good-2" in d_conn._verified_pd_peers
            assert "req-good" in d_conn.connector.requests_meta
        finally:
            good_p_conn.shutdown()
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_multi_connector_txfer_params_merge_patch_for_mooncake_and_ucm():
    class _FakeBaseMultiConnector:
        def __init__(self, connectors):
            self._connectors = connectors
            self._extra_async_saves = {}
            self._requests_to_connector = {}

        def request_finished(self, request, blocks):
            raise AssertionError("original should be replaced")

    class _FakeAscendMultiConnector(_FakeBaseMultiConnector):
        def __init__(self, connectors, all_support_hma=True):
            super().__init__(connectors)
            self._all_support_hma = all_support_hma

        def request_finished_all_groups(self, request, block_ids):
            raise RuntimeError("Only one connector can produce KV transfer params")

    patch_multi_connector_merge_txfer_params(_FakeBaseMultiConnector)
    patch_ascend_multi_connector_merge_txfer_params(_FakeAscendMultiConnector)

    mooncake = SimpleNamespace(
        request_finished=lambda req, blks: (
            True,
            {"remote_engine_id": "p1", "remote_host": "10.0.0.1"},
        ),
        request_finished_all_groups=lambda req, blks: (
            True,
            {"remote_engine_id": "p1", "remote_host": "10.0.0.1"},
        ),
    )
    ucm = SimpleNamespace(
        request_finished=lambda req, blks: (
            False,
            {UCM_PD_SIGNATURE_PARAM: {"model_name": "DeepSeek-V4.1"}},
        ),
        request_finished_all_groups=lambda req, blks: (
            True,
            {UCM_PD_SIGNATURE_PARAM: {"model_name": "DeepSeek-V4.1"}},
        ),
    )

    mc = _FakeAscendMultiConnector([mooncake, ucm], all_support_hma=True)
    req = SimpleNamespace(request_id="req-merge")
    delay_free, merged = mc.request_finished_all_groups(req, ([1, 2], [3, 4]))
    assert delay_free is True
    assert mc._extra_async_saves["req-merge"] == 1
    assert merged == {
        "remote_engine_id": "p1",
        "remote_host": "10.0.0.1",
        UCM_PD_SIGNATURE_PARAM: {"model_name": "DeepSeek-V4.1"},
    }

    # Key clashes across sibling connectors must still raise RuntimeError.
    clashing = SimpleNamespace(
        request_finished_all_groups=lambda req, blks: (False, {"remote_host": "x"})
    )
    mc_clash = _FakeAscendMultiConnector([mooncake, clashing], all_support_hma=True)
    with pytest.raises(RuntimeError, match="Key clash"):
        mc_clash.request_finished_all_groups(req, ([1],))


def test_decode_consumer_noop_when_decode_offload_disabled_and_skips_prefix_metrics(
    monkeypatch, tmp_path
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    d_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-8B",
        is_mla=False,
        tp_size=2,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        use_decode_offload=False,
        storage_backend=str(tmp_path),
    )
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    metrics_mock = MagicMock()
    monkeypatch.setattr(d_conn, "_record_prefix_cache_token_metrics", metrics_mock)
    try:
        req = SimpleNamespace(
            request_id="req-noop",
            status=None,
            all_token_ids=list(range(100, 112)),
            num_tokens=12,
            num_prompt_tokens=12,
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=16,
        )
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        assert shared_store.lookup_calls == 0
        assert "req-noop" not in d_conn.connector.requests_meta
        metrics_mock.assert_not_called()
    finally:
        d_conn.shutdown()


def test_worker_role_validates_peer_topology_without_starting_compat_guard(
    monkeypatch, tmp_path
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    ok_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-8B",
        is_mla=False,
        tp_size=2,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        storage_backend=str(tmp_path),
    )
    worker_conn = UCMConnector(ok_cfg, KVConnectorRole.WORKER)
    try:
        assert worker_conn._pd_signature is None
    finally:
        worker_conn.shutdown()

    bad_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-8B",
        is_mla=False,
        tp_size=2,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        storage_backend=str(tmp_path),
        extra_config={"prefill": {"tp_size": 4}, "decode": {"tp_size": 2}},
    )
    with pytest.raises(ValueError, match="tp_size"):
        UCMConnector(bad_cfg, KVConnectorRole.WORKER)


@pytest.mark.parametrize(
    (
        "p_tp",
        "p_dp",
        "p_pcp",
        "p_dcp",
        "d_tp",
        "d_dp",
        "d_pcp",
        "d_dcp",
        "use_layerwise",
    ),
    [
        (4, 1, 1, 1, 1, 4, 1, 1, True),
        (4, 1, 1, 1, 2, 2, 1, 1, False),
        (2, 1, 2, 1, 1, 4, 1, 1, True),
        (2, 1, 2, 1, 4, 1, 1, 1, False),
        (4, 1, 1, 2, 2, 2, 1, 2, True),
    ],
    ids=[
        "mla-tp4-to-tp1-layerwise",
        "mla-tp4-to-tp2-direct",
        "mla-pcp2-tp2-to-pcp1-tp1-layerwise",
        "mla-pcp2-tp2-to-pcp1-tp4-direct",
        "mla-tp4-dcp2-to-tp2-dcp2",
    ],
)
def test_mla_heterogeneous_tp_dp_ep_and_pure_pcp_hits_across_p_and_d(
    monkeypatch,
    tmp_path,
    p_tp,
    p_dp,
    p_pcp,
    p_dcp,
    d_tp,
    d_dp,
    d_pcp,
    d_dcp,
    use_layerwise,
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    peer_extra = {
        "prefill": {
            "tp_size": p_tp,
            "dp_size": p_dp,
            "pcp_size": p_pcp,
            "dcp_size": p_dcp,
        },
        "decode": {
            "tp_size": d_tp,
            "dp_size": d_dp,
            "pcp_size": d_pcp,
            "dcp_size": d_dcp,
        },
    }
    p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=p_tp,
        dp_size=p_dp,
        pcp_size=p_pcp,
        dcp_size=p_dcp,
        block_size=4,
        kv_role="kv_producer",
        use_layerwise=use_layerwise,
        use_decode_offload=False,
        storage_backend=str(tmp_path),
        extra_config=peer_extra,
    )
    p_cfg.parallel_config.enable_expert_parallel = True
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=d_tp,
        dp_size=d_dp,
        pcp_size=d_pcp,
        dcp_size=d_dcp,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=use_layerwise,
        use_decode_offload=True,
        storage_backend=str(tmp_path),
        extra_config=peer_extra,
    )
    d_cfg.parallel_config.enable_expert_parallel = False

    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    try:
        assert p_conn.connector.request_hasher.meta_bytes == (
            d_conn.connector.request_hasher.meta_bytes
        )
        assert d_conn.connector._is_kv_consumer is True

        logical_bs = 4 * p_dcp
        prompt_tokens = list(range(10, 10 + logical_bs + 2))
        p_req = SimpleNamespace(
            request_id="req-mla-het-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=len(prompt_tokens),
            num_prompt_tokens=len(prompt_tokens),
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-mla-het-t1",
                        block_ids=([100, 101],),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=[],
                num_scheduled_tokens={"req-mla-het-t1": len(prompt_tokens)},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        p_dumped = _simulate_worker_dump_to_shared_store(
            p_conn.connector, p_meta, shared_store, p_tp, pcp_size=p_pcp, dcp_size=p_dcp
        )
        assert len(p_dumped) == p_dcp

        # Decode node receives prompt via P2P (0 UCM lookup) and generates enough
        # tokens to complete 2 additional logical blocks.
        d_req = SimpleNamespace(
            request_id="req-mla-het-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=len(prompt_tokens),
            num_prompt_tokens=len(prompt_tokens),
            num_computed_tokens=len(prompt_tokens),
            num_output_placeholders=0,
            max_tokens=32,
        )
        lookups_before = shared_store.lookup_calls
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert shared_store.lookup_calls == lookups_before

        # First decode step enters scheduled_new_reqs with prompt blocks.
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-mla-het-t1",
                        block_ids=([200, 201],),
                        num_computed_tokens=len(prompt_tokens),
                    )
                ],
                scheduled_cached_reqs=[],
                num_scheduled_tokens={"req-mla-het-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        # Generate tokens to fill logical blocks 1 and 2 (total 3 * logical_bs tokens).
        extra_tokens = list(range(500, 500 + 2 * logical_bs - 2))
        d_req.all_token_ids.extend(extra_tokens)
        d_req.num_tokens = len(d_req.all_token_ids)
        d_meta = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=[
                    SimpleNamespace(
                        req_id="req-mla-het-t1",
                        new_block_ids=([202, 203],),
                        resumed_from_preemption=False,
                        num_computed_tokens=len(d_req.all_token_ids) - 1,
                    )
                ],
                num_scheduled_tokens={"req-mla-het-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
        )
        d_dumped = _simulate_worker_dump_to_shared_store(
            d_conn.connector, d_meta, shared_store, d_tp, pcp_size=d_pcp, dcp_size=d_dcp
        )
        assert len(d_dumped) == 2 * d_dcp

        # Turn 2 on Prefill: full prompt + decode completion + new follow-up tokens
        # MUST hit ALL 3 logical blocks (1 from P + 2 from D) with heterogeneous TP/PCP!
        turn2_tokens = list(d_req.all_token_ids) + [901, 902, 903]
        p_req2 = SimpleNamespace(
            request_id="req-mla-het-t2",
            status=None,
            all_token_ids=turn2_tokens,
            num_tokens=len(turn2_tokens),
            num_prompt_tokens=len(turn2_tokens),
            num_computed_tokens=0,
            num_output_placeholders=0,
            max_tokens=1,
        )
        matched_tokens, _ = p_conn.get_num_new_matched_tokens(p_req2, 0)
        assert matched_tokens == 3 * logical_bs
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_mla_static_peer_topology_allows_tp_dp_pure_pcp_and_rejects_pp_dcp():
    ok_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=1,
        dp_size=8,
        pcp_size=1,
        dcp_size=1,
        kv_role="kv_consumer",
        extra_config={
            "prefill": {"tp_size": 4, "dp_size": 1, "pcp_size": 2, "dcp_size": 1},
            "decode": {"tp_size": 1, "dp_size": 8, "pcp_size": 1, "dcp_size": 1},
        },
    )
    validate_pd_peer_topology(
        ok_cfg, ok_cfg.kv_transfer_config.kv_connector_extra_config, "kv_consumer"
    )

    bad_pp = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=1,
        pp_size=1,
        kv_role="kv_consumer",
        extra_config={"prefill": {"pp_size": 2}, "decode": {"pp_size": 1}},
    )
    with pytest.raises(ValueError, match="pp_size"):
        validate_pd_peer_topology(
            bad_pp, bad_pp.kv_transfer_config.kv_connector_extra_config, "kv_consumer"
        )

    bad_dcp = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=2,
        dcp_size=1,
        kv_role="kv_consumer",
        extra_config={"prefill": {"dcp_size": 2}, "decode": {"dcp_size": 1}},
    )
    with pytest.raises(ValueError, match="dcp_size"):
        validate_pd_peer_topology(
            bad_dcp, bad_dcp.kv_transfer_config.kv_connector_extra_config, "kv_consumer"
        )

    bad_pcp_with_dcp = _make_vllm_config(
        model="/mnt/model/DeepSeek-V2-Lite",
        is_mla=True,
        tp_size=2,
        pcp_size=1,
        dcp_size=2,
        kv_role="kv_consumer",
        extra_config={
            "prefill": {"pcp_size": 2, "dcp_size": 2},
            "decode": {"pcp_size": 1, "dcp_size": 2},
        },
    )
    with pytest.raises(ValueError, match="pcp_size"):
        validate_pd_peer_topology(
            bad_pcp_with_dcp,
            bad_pcp_with_dcp.kv_transfer_config.kv_connector_extra_config,
            "kv_consumer",
        )


def _make_v41_ascend_kv_cache_config(
    *,
    fa_block_size: int = 16,
    swa_block_size: int = 16,
    prefix_replay_tokens: int = 16,
    swa_bounded_replay: bool = True,
):
    class AscendDeepseekV41Spec:
        def __init__(
            self,
            *,
            block_size: int,
            prefix_cacheable: bool,
            prefix_replay_tokens: int = 0,
            sliding_window: int | None = None,
        ):
            self.model_version = "deepseek_v41"
            self.block_size = block_size
            self.real_page_size_bytes = 4096
            self.page_size_bytes = 4096
            self.prefix_cacheable = prefix_cacheable
            self.prefix_replay_tokens = prefix_replay_tokens
            self.sliding_window = sliding_window
            self.head_size = 576
            self.dtype = "torch.bfloat16"
            self.kv_quant_mode = "int8"

    fa_spec = AscendDeepseekV41Spec(block_size=fa_block_size, prefix_cacheable=True)
    swa_spec = AscendDeepseekV41Spec(
        block_size=swa_block_size,
        prefix_cacheable=not swa_bounded_replay,
        prefix_replay_tokens=prefix_replay_tokens if swa_bounded_replay else 0,
        sliding_window=128,
    )
    fa_layers = [
        "model.layers.0.self_attn.long_kv_cache",
        "model.layers.0.self_attn.indexer.k_cache",
    ]
    swa_layers = ["model.layers.1.self_attn.swa_kv_cache"]
    kv_cache_tensors = [
        SimpleNamespace(
            layers=fa_layers,
            layer_stride=0,
            block_stride=4096,
            offset=0,
        )
    ]
    if not swa_bounded_replay:
        kv_cache_tensors.append(
            SimpleNamespace(
                layers=swa_layers,
                layer_stride=0,
                block_stride=4096,
                offset=0,
            )
        )
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=fa_layers,
                kv_cache_spec=fa_spec,
                enable_kv_transfer=True,
            ),
            SimpleNamespace(
                layer_names=swa_layers,
                kv_cache_spec=swa_spec,
                enable_kv_transfer=not swa_bounded_replay,
            ),
        ],
        kv_cache_tensors=kv_cache_tensors,
    )


def test_fawa_v41_pd_disaggregation_hits_across_heterogeneous_tp_pcp_disables_d_gc_and_guards_mismatch(
    monkeypatch, tmp_path
):
    from ucm.integration.vllm.hma_connector import UCMFAWAConnector

    shared_store = _FakeSharedStore()
    store_gc_flags: dict[str, list[bool]] = {"kv_producer": [], "kv_consumer": []}
    current_role = {"value": ""}

    def _create_store(name, cfg, mod_path=None):
        store_gc_flags[current_role["value"]].append(bool(cfg.get("posix_gc_enable")))
        return shared_store

    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    kv_cache_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16, swa_block_size=16, prefix_replay_tokens=16
    )
    peer_extra = {
        "prefill": {"tp_size": 4, "dp_size": 1, "pcp_size": 2, "dcp_size": 1},
        "decode": {"tp_size": 2, "dp_size": 2, "pcp_size": 1, "dcp_size": 1},
        "load_tokens_threshold": 0,
    }
    p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1-Flash",
        is_mla=True,
        tp_size=4,
        dp_size=1,
        pcp_size=2,
        dcp_size=1,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=False,
        use_decode_offload=False,
        storage_backend=[str(tmp_path)],
        extra_config=peer_extra,
    )
    p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1-Flash",
        is_mla=True,
        tp_size=2,
        dp_size=2,
        pcp_size=1,
        dcp_size=1,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config=peer_extra,
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])

    current_role["value"] = "kv_producer"
    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER, kv_cache_cfg)
    current_role["value"] = "kv_consumer"
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, kv_cache_cfg)
    try:
        assert isinstance(p_conn.connector, UCMFAWAConnector)
        assert isinstance(d_conn.connector, UCMFAWAConnector)
        assert store_gc_flags["kv_producer"] == [True]
        assert store_gc_flags["kv_consumer"] == [False]
        assert (
            p_conn.connector.request_hasher.meta_bytes
            == d_conn.connector.request_hasher.meta_bytes
        )

        # Turn 1 on Prefill: 24 prompt tokens -> dumps block 0 (tokens 0..15).
        prompt_tokens = list(range(100, 124))
        p_req = SimpleNamespace(
            request_id="v41-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=24,
            num_prompt_tokens=24,
            num_computed_tokens=0,
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="v41-t1",
                        block_ids=([10, 11], [20, 21]),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"v41-t1": 24},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        shared_store.record_dump(p_meta.request_meta["v41-t1"].dump_keys)
        assert len(p_meta.request_meta["v41-t1"].dump_keys) == 1

        # Decode node skips external lookup and offloads decode-filled blocks 1 & 2.
        d_req = SimpleNamespace(
            request_id="v41-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=24,
            num_prompt_tokens=24,
            num_computed_tokens=24,
        )
        lookups_before = shared_store.lookup_calls
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert shared_store.lookup_calls == lookups_before
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="v41-t1",
                        block_ids=([30, 31], [40, 41]),
                        num_computed_tokens=24,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"v41-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        d_req.all_token_ids.extend(range(200, 226))  # 50 tokens -> 3 full blocks
        d_req.num_tokens = len(d_req.all_token_ids)
        d_meta = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["v41-t1"],
                    new_block_ids=[([32, 33], [42, 43])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[47],
                ),
                num_scheduled_tokens={"v41-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        d_dumped = d_meta.request_meta["v41-t1"].dump_keys
        assert len(d_dumped) == 2
        shared_store.record_dump(d_dumped)

        # Turn 2 on Prefill hits all 3 full blocks (1 from P + 2 from D = 48 tokens).
        turn2_tokens = list(d_req.all_token_ids) + [901, 902, 903]
        p_req2 = SimpleNamespace(
            request_id="v41-t2",
            status=None,
            all_token_ids=turn2_tokens,
            num_tokens=len(turn2_tokens),
            num_prompt_tokens=len(turn2_tokens),
            num_computed_tokens=0,
        )
        matched_tokens, load_async = p_conn.get_num_new_matched_tokens(p_req2, 0)
        assert matched_tokens == 48
        assert load_async is True

        # Verify P -> D kv_transfer_params handshake on V4.1: compatible P is
        # cached, while incompatible V4.1 P (block_size=32) logs ERROR and skips
        # decode offload without crashing D.
        p_req.kv_transfer_params = {"do_remote_decode": True}
        _, p_txfer = p_conn.request_finished_all_groups(p_req, ([10, 11], [20, 21]))
        assert p_txfer is not None and UCM_PD_SIGNATURE_PARAM in p_txfer
        d_req_ok = SimpleNamespace(
            request_id="v41-ok",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=24,
            num_prompt_tokens=24,
            num_computed_tokens=24,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_engine_id": "v41-p-ok",
                **p_txfer,
            },
        )
        assert d_conn.get_num_new_matched_tokens(d_req_ok, 0) == (0, False)
        assert "v41-p-ok" in d_conn._verified_pd_peers
        assert "v41-ok" in d_conn.connector.requests_meta

        bad_kv_cfg = _make_v41_ascend_kv_cache_config(
            fa_block_size=32, swa_block_size=16, prefix_replay_tokens=16
        )
        bad_p_cfg = _make_vllm_config(
            model="/mnt/model/DeepSeek-V4.1-Flash",
            is_mla=True,
            tp_size=2,
            dp_size=2,
            pcp_size=1,
            dcp_size=1,
            block_size=32,
            kv_role="kv_producer",
            use_layerwise=False,
            use_decode_offload=False,
            storage_backend=[str(tmp_path)],
        )
        bad_p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
        current_role["value"] = "kv_producer"
        bad_p_conn = UCMConnector(bad_p_cfg, KVConnectorRole.SCHEDULER, bad_kv_cfg)
        err_logger = MagicMock()
        monkeypatch.setattr("ucm.integration.vllm.ucm_connector.logger", err_logger)
        try:
            _, bad_txfer = bad_p_conn.request_finished_all_groups(
                p_req, ([10, 11], [20, 21])
            )
            d_req_bad = SimpleNamespace(
                request_id="v41-bad",
                status=None,
                all_token_ids=list(prompt_tokens),
                num_tokens=24,
                num_prompt_tokens=24,
                num_computed_tokens=24,
                kv_transfer_params={
                    "do_remote_prefill": True,
                    "remote_engine_id": "v41-p-bad",
                    **bad_txfer,
                },
            )
            assert d_conn.get_num_new_matched_tokens(d_req_bad, 0) == (0, False)
            assert "v41-bad" not in d_conn.connector.requests_meta
            assert "v41-p-bad" not in d_conn._verified_pd_peers
            assert err_logger.error.call_count == 1
            assert "block_size" in " ".join(
                str(a) for a in err_logger.error.call_args.args
            )
        finally:
            bad_p_conn.shutdown()
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_rank_consistency_has_pending_updates_and_idle_worker_meta_returns_none():
    from ucm.integration.vllm.rank_consistency import RankConsistencyManager
    from ucm.integration.vllm.ucm_connector import (
        UCMDirectConnector,
        UCMWorkerMetadata,
    )

    rc = RankConsistencyManager(is_scheduler=False, use_consistency_manager=True)
    assert rc.has_pending_updates() is False

    worker = object.__new__(UCMDirectConnector)
    worker._rank_consistency = rc
    worker._connector_worker_meta = UCMWorkerMetadata(is_mla=False)

    # Idle decode step must return None so KVConnectorOutput.is_empty() stays True.
    assert worker.build_connector_worker_meta() is None

    rc._dump_succeeded_blocks.add(b"blk-1")
    assert rc.has_pending_updates() is True
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.dump_succeeded_blocks == {b"blk-1"}
    assert rc.has_pending_updates() is False
    assert worker.build_connector_worker_meta() is None


def test_layerwise_decode_offload_wait_for_save_shares_single_event_handle():
    import numpy as np

    from ucm.integration.vllm.ucm_connector import (
        RequestDispatchMeta,
        UCMConnectorMetadata,
        UCMLayerWiseConnector,
    )

    worker = object.__new__(UCMLayerWiseConnector)
    worker.use_decode_offload = True
    worker.use_layerwise = True
    worker.is_mla = True
    worker.tp_rank = 0
    worker.tp_size = 2
    worker.cp_world_size = 1
    worker._is_pp = False
    worker.first_layer_id = 0
    worker.layer_name_to_id = {"layer.0": 0, "layer.1": 1, "layer.2": 2}
    worker._dumped_layer_ids = set()
    worker.load_tasks = {}
    worker.request_data = []
    worker._failure_req_ids = set()
    worker._layerwise_load_start_by_layer = {}
    worker._layerwise_save_bytes = 0
    worker._pending_dump_tasks = []
    worker._async_dump_req_ids = set()
    worker._dump_event_refs = {}
    worker.dump_total_ptrs = None
    worker._step_dump_plan = None
    worker.enable_event_sync = True
    worker._dump_tp_rank = 0
    worker._kv_cache_config = None
    worker.device = SimpleNamespace(
        get_event_handle=MagicMock(return_value=777),
        destroy_event_handle=MagicMock(),
    )
    worker.kv_cache_layout = SimpleNamespace(
        shard_size=128,
        extract_block_addrs=MagicMock(
            return_value=np.zeros((3, 1, 2), dtype=np.uint64)
        ),
    )
    task_done = {"ready": False}
    worker.store = SimpleNamespace(check=lambda task: task_done["ready"])
    worker._rank_consistency = SimpleNamespace(
        submit_dump=MagicMock(side_effect=lambda *a, **kw: object()),
        wait_dump=MagicMock(),
    )

    meta = UCMConnectorMetadata(
        request_meta={
            "req-1": RequestDispatchMeta(
                load_block_ids=([], []), dump_block_ids=([b"k0"], [10])
            )
        }
    )
    worker.bind_connector_metadata(meta)
    worker.wait_for_save()

    # All 3 layers share ONE event handle; none destroyed until all 3 complete.
    assert worker.device.get_event_handle.call_count == 1
    assert worker._rank_consistency.submit_dump.call_count == 3
    assert worker._dump_event_refs == {777: 3}
    assert worker.device.destroy_event_handle.call_count == 0

    task_done["ready"] = True
    worker._poll_pending_dump_tasks()
    assert worker._dump_event_refs == {}
    worker.device.destroy_event_handle.assert_called_once_with(777)


def test_fawa_v41_asymmetric_bounded_replay_pd_hits_skips_wa_and_rejects_reverse(
    monkeypatch, tmp_path
):
    """P with bounded replay ON (FA-only) must hit D with bounded replay OFF (FA+WA),
    D must automatically skip WA dump/pin, and the reverse direction must be rejected.
    """
    import numpy as np

    from ucm.integration.vllm.hma_connector import UCMFAWAConnector

    shared_fa_store = _FakeSharedStore()
    shared_wa_store = _FakeSharedStore()

    def _create_store(name, cfg, mod_path=None):
        backends = cfg.get("storage_backends") or []
        if any(str(b).rstrip("/\\").endswith("wa") for b in backends):
            return shared_wa_store
        return shared_fa_store

    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    p_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=16,
        swa_bounded_replay=True,
    )
    d_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=0,
        swa_bounded_replay=False,
    )
    extra = {"load_tokens_threshold": 0}
    p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=4,
        dp_size=1,
        pcp_size=1,
        dcp_size=1,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=False,
        use_decode_offload=False,
        storage_backend=[str(tmp_path)],
        extra_config=extra,
    )
    p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        dp_size=2,
        pcp_size=1,
        dcp_size=1,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config=extra,
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])

    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER, p_kv_cfg)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)
    try:
        assert p_conn.connector.window_group_ids == []
        assert p_conn.connector.wa_store is None
        assert d_conn.connector.window_group_ids == [1]
        assert d_conn.connector.wa_store is shared_wa_store
        assert (
            p_conn.connector.request_hasher.meta_bytes
            == d_conn.connector.request_hasher.meta_bytes
        )
        assert (
            p_conn.connector.request_hasher.seed == d_conn.connector.request_hasher.seed
        )
        assert p_conn._pd_signature["fawa_has_wa_store"] is False
        assert d_conn._pd_signature["fawa_has_wa_store"] is True

        # Turn 1 on Prefill (bounded replay ON): dumps FA block 0 and emits
        # _ucm_pd_signature with fawa_has_wa_store=False.
        prompt_tokens = list(range(100, 124))
        p_req = SimpleNamespace(
            request_id="v41-asym",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=24,
            num_prompt_tokens=24,
            num_computed_tokens=0,
            kv_transfer_params={"do_remote_decode": True},
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="v41-asym",
                        block_ids=([10, 11], [20, 21]),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"v41-asym": 24},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        shared_fa_store.record_dump(p_meta.request_meta["v41-asym"].dump_keys)
        _, p_txfer = p_conn.request_finished_all_groups(p_req, ([10, 11], [20, 21]))
        assert p_txfer is not None
        assert p_txfer[UCM_PD_SIGNATURE_PARAM]["fawa_has_wa_store"] is False

        # Decode (bounded replay OFF) receives P's signature: handshake passes,
        # peer is recorded as no-WA, and req_meta.dump_wa becomes False.
        d_req = SimpleNamespace(
            request_id="v41-asym",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=24,
            num_prompt_tokens=24,
            num_computed_tokens=24,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_engine_id": "v41-p-replay",
                **p_txfer,
            },
        )
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert "v41-p-replay" in d_conn._verified_pd_peers
        assert "v41-p-replay" in d_conn._no_wa_pd_peers
        assert d_conn.connector.requests_meta["v41-asym"].dump_wa is False

        # Pin spy confirms WA blocks are NOT pinned when dump_wa=False.
        pin_calls = []
        d_conn.connector._pin_dump_blocks = lambda block_ids: (
            pin_calls.append(block_ids) or 99
        )
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="v41-asym",
                        block_ids=([30, 31], [40, 41]),
                        num_computed_tokens=24,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"v41-asym": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        d_req.all_token_ids.extend(range(200, 226))  # 50 tokens -> 3 full blocks
        d_req.num_tokens = len(d_req.all_token_ids)
        d_meta = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["v41-asym"],
                    new_block_ids=[([32, 33], [42, 43])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[47],
                ),
                num_scheduled_tokens={"v41-asym": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        dispatch = d_meta.request_meta["v41-asym"]
        assert dispatch.dump_wa is False
        assert dispatch.dump_vllm_block_ids[1] == []
        assert pin_calls == []
        assert d_meta.dump_batch_id is None
        assert len(dispatch.dump_keys) == 2

        # Worker-side wait_for_save() must dump ONLY to fa_store, never wa_store.
        worker = object.__new__(UCMFAWAConnector)
        worker.fa_group_ids = [0]
        worker.window_group_ids = [1]
        worker.fa_store = object()
        worker.wa_store = object()
        worker.is_ascend_v41_layout = False
        worker._pending_dump_tasks = []
        worker._async_dump_req_ids = set()
        worker._pending_async_load_tasks = []
        worker._dump_tp_rank = 0
        worker.dump_owner_size = 1
        worker.dump_owner_rank = 0
        worker.hash_block_size = 16
        worker.wa_dump_block_wise = True
        worker.file_size = {"FA": 4096, "WA": 4096}
        worker.group_metas = d_conn.connector.group_metas
        worker.group_layouts = {
            0: SimpleNamespace(
                extract_addrs=lambda blocks, **kw: np.zeros(
                    (len(blocks), 1), dtype=np.uint64
                ),
                shard_size=4096,
            ),
            1: SimpleNamespace(
                extract_addrs=MagicMock(
                    side_effect=AssertionError("WA layout must not be extracted")
                ),
                shard_size=4096,
            ),
        }
        worker._get_event_handle = lambda: 0
        worker.device = SimpleNamespace(destroy_event_handle=lambda h: None)
        worker._record_counter = lambda *a, **kw: None
        worker._register_dump_batch = lambda *a, **kw: None
        submitted_stores = []
        worker._submit_dump_task = lambda label, store, keys, ptrs, ev, by_req: (
            submitted_stores.append((label, store, list(keys)))
            or SimpleNamespace(key_count=len(keys))
        )
        worker.bind_connector_metadata(d_meta)
        worker.wait_for_save()
        assert len(submitted_stores) == 1
        assert submitted_stores[0][0] == "FA"
        assert submitted_stores[0][1] is worker.fa_store
        assert submitted_stores[0][2] == dispatch.dump_keys

        shared_fa_store.record_dump(dispatch.dump_keys)

        # Turn 2 on Prefill (bounded replay ON) hits all 3 full blocks (48 tokens).
        turn2_tokens = list(d_req.all_token_ids) + [901, 902, 903]
        p_req2 = SimpleNamespace(
            request_id="v41-asym-t2",
            status=None,
            all_token_ids=turn2_tokens,
            num_tokens=len(turn2_tokens),
            num_prompt_tokens=len(turn2_tokens),
            num_computed_tokens=0,
        )
        assert p_conn.get_num_new_matched_tokens(p_req2, 0) == (48, True)

        # Reverse direction: P needs WA (bounded replay OFF), D is FA-only
        # (bounded replay ON). Handshake MUST reject on fawa_has_wa_store.
        rev_p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)
        rev_d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, p_kv_cfg)
        err_logger = MagicMock()
        monkeypatch.setattr("ucm.integration.vllm.ucm_connector.logger", err_logger)
        try:
            _, rev_txfer = rev_p_conn.request_finished_all_groups(
                p_req, ([10, 11], [20, 21])
            )
            assert rev_txfer[UCM_PD_SIGNATURE_PARAM]["fawa_has_wa_store"] is True
            rev_d_req = SimpleNamespace(
                request_id="v41-rev-bad",
                status=None,
                all_token_ids=list(prompt_tokens),
                num_tokens=24,
                num_prompt_tokens=24,
                num_computed_tokens=24,
                kv_transfer_params={
                    "do_remote_prefill": True,
                    "remote_engine_id": "v41-p-wa",
                    **rev_txfer,
                },
            )
            assert rev_d_conn.get_num_new_matched_tokens(rev_d_req, 0) == (0, False)
            assert "v41-rev-bad" not in rev_d_conn.connector.requests_meta
            assert "v41-p-wa" not in rev_d_conn._verified_pd_peers
            assert err_logger.error.call_count == 1
            assert "fawa_has_wa_store" in " ".join(
                str(a) for a in err_logger.error.call_args.args
            )
        finally:
            rev_d_conn.shutdown()
            rev_p_conn.shutdown()
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_fawa_fa_only_dump_batch_stays_async_on_handle_preemptions_while_unpinned_wa_waits():
    """FA-only dump batches (dump_batch_id=None, has_unpinned_recyclable_blocks=False)
    must NOT host-wait on empty handle_preemptions(), whereas unpinned WA batches
    and explicitly preempted batches MUST host-wait.
    """
    from ucm.integration.vllm.hma_connector import (
        UCMFAWAConnector,
        UCMFAWAConnectorMetadata,
    )
    from ucm.integration.vllm.ucm_connector import UCMWorkerMetadata

    worker = object.__new__(UCMFAWAConnector)
    worker._dump_batches = []
    worker._async_dump_req_ids = set()
    worker._finished_dumping_req_ids = set()
    worker._connector_worker_meta = UCMWorkerMetadata(is_mla=True)
    worker.device = None
    worker._record_counter = lambda *a, **kw: None
    waited_tasks: list[str] = []
    worker._rank_consistency = SimpleNamespace(
        wait_dump=lambda task: waited_tasks.append(task),
        finish_dump=lambda reqs: None,
    )

    in_flight_store = SimpleNamespace(check=lambda task: False)
    fa_task = SimpleNamespace(
        label="FA", store=in_flight_store, task="fa-task", key_count=2, event_handle=0
    )
    wa_unpinned_task = SimpleNamespace(
        label="WA",
        store=in_flight_store,
        task="wa-unpinned",
        key_count=1,
        event_handle=0,
    )
    wa_pinned_task = SimpleNamespace(
        label="WA",
        store=in_flight_store,
        task="wa-pinned",
        key_count=1,
        event_handle=0,
    )

    # 1) FA-only batch: dump_batch_id=None, has_unpinned_recyclable_blocks=False.
    worker._register_dump_batch(
        ("req-fa",), [fa_task], None, has_unpinned_recyclable_blocks=False
    )
    worker.handle_preemptions(UCMFAWAConnectorMetadata({}, set(), dump_batch_id=None))
    assert waited_tasks == []
    assert len(worker._dump_batches) == 1

    # Explicitly preempting req-fa drains it synchronously.
    worker.handle_preemptions(
        UCMFAWAConnectorMetadata({}, {"req-fa"}, dump_batch_id=None)
    )
    assert waited_tasks == ["fa-task"]
    assert worker._dump_batches == []

    # 2) Unpinned WA batch: must host-wait even with empty preempted_req_ids.
    waited_tasks.clear()
    worker._register_dump_batch(
        ("req-wa-unpinned",),
        [wa_unpinned_task],
        None,
        has_unpinned_recyclable_blocks=True,
    )
    worker.handle_preemptions(UCMFAWAConnectorMetadata({}, set(), dump_batch_id=None))
    assert waited_tasks == ["wa-unpinned"]
    assert worker._dump_batches == []

    # 3) Pinned WA batch: stays async on empty preempted_req_ids.
    waited_tasks.clear()
    worker._register_dump_batch(
        ("req-wa-pinned",),
        [wa_pinned_task],
        7,
        has_unpinned_recyclable_blocks=False,
    )
    worker.handle_preemptions(UCMFAWAConnectorMetadata({}, set(), dump_batch_id=None))
    assert waited_tasks == []
    assert len(worker._dump_batches) == 1


def test_kv_consumer_disables_rank_consistency_and_skips_worker_meta(
    monkeypatch, tmp_path
):
    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    p_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-8B",
        is_mla=False,
        tp_size=2,
        block_size=4,
        kv_role="kv_producer",
        use_layerwise=True,
        storage_backend=str(tmp_path),
        extra_config={"use_consistency_manager": True},
    )
    d_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-8B",
        is_mla=False,
        tp_size=2,
        block_size=4,
        kv_role="kv_consumer",
        use_layerwise=True,
        use_decode_offload=True,
        storage_backend=str(tmp_path),
        extra_config={"use_consistency_manager": True},
    )
    p_sched = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER)
    d_sched = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER)
    d_worker = UCMConnector(d_cfg, KVConnectorRole.WORKER)
    try:
        assert p_sched.connector._rank_consistency.enabled is True
        assert d_sched.connector._rank_consistency.enabled is False
        assert d_worker.connector._rank_consistency.enabled is False
        # Even after a dump finishes on D worker, worker_meta stays None.
        d_worker.connector._rank_consistency.finish_dump({"req-1"})
        assert d_worker.build_connector_worker_meta() is None
    finally:
        d_worker.shutdown()
        d_sched.shutdown()
        p_sched.shutdown()


def test_pd_prompt_tail_hash_handoff_skips_prompt_rehash_and_matches_p_keys(
    monkeypatch, tmp_path
):
    """P passes only the last full prompt block hash in kv_transfer_params; D
    skips O(L) prompt hashing on admission and produces identical decode keys.
    """
    from ucm.integration.vllm.hma_connector import UCMFAWAConnector
    from ucm.integration.vllm.pd_compat import UCM_PD_PROMPT_HASH_PARAM

    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    p_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16, swa_block_size=16, prefix_replay_tokens=16
    )
    d_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=0,
        swa_bounded_replay=False,
    )
    extra = {"load_tokens_threshold": 0, "decode_dump_step_interval": 1}
    p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=4,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=False,
        use_decode_offload=False,
        storage_backend=[str(tmp_path)],
        extra_config=extra,
    )
    p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        dp_size=2,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config=extra,
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])

    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER, p_kv_cfg)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)
    try:
        # 5 full prompt blocks + 4 remainder tokens = 84 tokens.
        prompt_tokens = list(range(1000, 1084))
        p_req = SimpleNamespace(
            request_id="handoff-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=len(prompt_tokens),
            num_prompt_tokens=len(prompt_tokens),
            num_computed_tokens=0,
            kv_transfer_params={"do_remote_decode": True},
        )
        assert p_conn.get_num_new_matched_tokens(p_req, 0) == (0, False)
        p_meta = p_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="handoff-t1",
                        block_ids=(list(range(10, 16)), list(range(20, 26))),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"handoff-t1": len(prompt_tokens)},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        shared_store.record_dump(p_meta.request_meta["handoff-t1"].dump_keys)
        _, p_txfer = p_conn.request_finished_all_groups(
            p_req, (list(range(10, 16)), list(range(20, 26)))
        )
        assert p_txfer is not None and UCM_PD_PROMPT_HASH_PARAM in p_txfer
        assert p_txfer[UCM_PD_PROMPT_HASH_PARAM]["num_blocks"] == 5
        assert p_txfer[UCM_PD_PROMPT_HASH_PARAM]["block_size"] == 16

        # Spy on D's request_block_hasher: admission must invoke it ZERO times.
        orig_hasher = d_conn.connector.request_block_hasher
        hasher_calls: list[tuple[int, int]] = []

        def _spy_hasher(req, prev=None):
            hasher_calls.append(
                (len(req.all_token_ids), 0 if prev is None else len(prev))
            )
            return orig_hasher(req, prev)

        d_conn.connector.request_block_hasher = _spy_hasher
        d_req = SimpleNamespace(
            request_id="handoff-t1",
            status=None,
            all_token_ids=list(prompt_tokens),
            num_tokens=len(prompt_tokens),
            num_prompt_tokens=len(prompt_tokens),
            num_computed_tokens=len(prompt_tokens),
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_engine_id": "p-handoff",
                **p_txfer,
            },
        )
        assert d_conn.get_num_new_matched_tokens(d_req, 0) == (0, False)
        assert hasher_calls == []
        assert len(d_conn.connector.requests_meta["handoff-t1"].ucm_block_ids) == 5

        # Decode 2 more full blocks (30 tokens -> 114 total -> 7 full blocks).
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="handoff-t1",
                        block_ids=(list(range(30, 36)), list(range(40, 46))),
                        num_computed_tokens=len(prompt_tokens),
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"handoff-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        d_req.all_token_ids.extend(range(2000, 2030))
        d_req.num_tokens = len(d_req.all_token_ids)
        d_meta = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["handoff-t1"],
                    new_block_ids=[([36, 37], [46, 47])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[111],
                ),
                num_scheduled_tokens={"handoff-t1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        # Hasher was called only incrementally from prev_len=5 (not from 0).
        assert hasher_calls == [(114, 5)]
        d_dumped = d_meta.request_meta["handoff-t1"].dump_keys
        assert len(d_dumped) == 2
        shared_store.record_dump(d_dumped)

        # Turn 2 on P hits all 7 full blocks (112 tokens) -> bit-identical keys.
        p_req2 = SimpleNamespace(
            request_id="handoff-t2",
            status=None,
            all_token_ids=list(d_req.all_token_ids) + [9991, 9992],
            num_tokens=len(d_req.all_token_ids) + 2,
            num_prompt_tokens=len(d_req.all_token_ids) + 2,
            num_computed_tokens=0,
        )
        assert p_conn.get_num_new_matched_tokens(p_req2, 0) == (112, True)
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_kv_consumer_fa_decode_dump_coalesces_steps_and_flushes_on_interval_or_finish(
    monkeypatch, tmp_path
):
    """FA-only decode dumps on kv_consumer coalesce across decode_dump_step_interval
    steps, return empty metadata during cooldown, flush accumulated blocks on
    interval expiry or request_finished, and never defer active WA dumps.
    """
    from ucm.integration.vllm.hma_connector import UCMFAWAConnector

    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16, swa_block_size=16, prefix_replay_tokens=16
    )
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config={"decode_dump_step_interval": 4},
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert d_conn.connector.decode_dump_step_interval == 4
        req = SimpleNamespace(
            request_id="coal-1",
            status=None,
            all_token_ids=list(range(20)),
            num_tokens=20,
            num_prompt_tokens=20,
            num_computed_tokens=20,
        )
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        # Admission step (no decode block ready yet -> cooldown stays 0).
        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="coal-1",
                        block_ids=([10, 11], [20, 21]),
                        num_computed_tokens=20,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"coal-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )

        # Step 1: block 1 completes (32 tokens) -> cooldown==0 flushes immediately.
        req.all_token_ids.extend(range(20, 34))
        req.num_tokens = len(req.all_token_ids)
        m1 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["coal-1"],
                    new_block_ids=[([12], [22])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[31],
                ),
                num_scheduled_tokens={"coal-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert len(m1.request_meta["coal-1"].dump_keys) == 1
        assert m1.dump_batch_id is None

        # Steps 2, 3, 4 (cooldown = 3, 2, 1): even as blocks 2 and 3 complete,
        # metadata stays empty and new block IDs are still accumulated.
        for step_idx, (tok_end, new_fa, new_wa, comp) in enumerate(
            [
                (50, [13], [23], 47),
                (54, None, None, 51),
                (66, [14], [24], 63),
            ],
            start=2,
        ):
            req.all_token_ids.extend(range(len(req.all_token_ids), tok_end))
            req.num_tokens = len(req.all_token_ids)
            meta = d_conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=["coal-1"],
                        new_block_ids=[
                            (new_fa, new_wa) if new_fa is not None else None
                        ],
                        resumed_from_preemption=[False],
                        num_computed_tokens=[comp],
                    ),
                    num_scheduled_tokens={"coal-1": 1},
                    finished_req_ids=set(),
                    preempted_req_ids=None,
                )
            )
            assert meta.request_meta == {}, f"step {step_idx} should be deferred"

        # Step 5 (cooldown == 0): flushes BOTH accumulated blocks (2 & 3) in one batch.
        req.all_token_ids.append(66)
        req.num_tokens = len(req.all_token_ids)
        m5 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["coal-1"],
                    new_block_ids=[None],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[65],
                ),
                num_scheduled_tokens={"coal-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert len(m5.request_meta["coal-1"].dump_keys) == 2

        # Finishing during cooldown flushes block 4 immediately on next step.
        req.all_token_ids.extend(range(len(req.all_token_ids), 82))
        req.num_tokens = len(req.all_token_ids)
        req.num_computed_tokens = 81
        delay_free, _ = d_conn.request_finished_all_groups(
            req, ([10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25])
        )
        assert delay_free is True
        m6 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={},
                finished_req_ids={"coal-1"},
                preempted_req_ids=None,
            )
        )
        assert len(m6.request_meta["coal-1"].dump_keys) == 1
    finally:
        d_conn.shutdown()


def test_fawa_skip_wa_dump_static_config_disables_wa_without_proxy_metadata(
    monkeypatch, tmp_path
):
    """Static skip_wa_dump=True on kv_consumer disables WA store creation,
    enables FA-only coalescing, and matches bounded-replay P FA hashes even
    when the PD proxy never forwards kv_transfer_params from P to D.
    """
    from ucm.integration.vllm.hma_connector import UCMFAWAConnector
    from ucm.integration.vllm.pd_compat import diff_pd_compat_signatures

    created_store_suffixes: list[str] = []
    shared_store = _FakeSharedStore()

    def _create_store(name, cfg, mod_path=None):
        created_store_suffixes.append(str(cfg.get("unique_id", "")))
        return shared_store

    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        _create_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    p_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=16,
        swa_bounded_replay=True,
    )
    d_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=0,
        swa_bounded_replay=False,
    )

    # Reject skip_wa_dump=True on kv_producer (fail fast against misconfig).
    bad_p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=False,
        storage_backend=[str(tmp_path)],
        extra_config={"skip_wa_dump": True},
    )
    bad_p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    with pytest.raises(ValueError, match="skip_wa_dump"):
        UCMConnector(bad_p_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)

    p_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=False,
        storage_backend=[str(tmp_path)],
    )
    p_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])

    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config={"skip_wa_dump": True, "decode_dump_step_interval": 4},
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])

    created_store_suffixes.clear()
    p_conn = UCMConnector(p_cfg, KVConnectorRole.SCHEDULER, p_kv_cfg)
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)
    try:
        assert d_conn.connector.skip_wa_dump is True
        assert d_conn.connector.window_group_ids == []
        assert d_conn.connector.wa_store is None
        assert not any("fawa_wa" in uid for uid in created_store_suffixes)
        assert d_conn._pd_signature["fawa_has_wa_store"] is False
        assert (
            diff_pd_compat_signatures(d_conn._pd_signature, p_conn._pd_signature) == []
        )
        assert (
            d_conn.connector.request_hasher.seed == p_conn.connector.request_hasher.seed
        )

        # Simulate a D-first / concurrent proxy: kv_transfer_params carries NO
        # ucm_pd_signature and NO ucm_pd_prompt_hash.
        req = SimpleNamespace(
            request_id="static-skip-wa-1",
            status=None,
            all_token_ids=list(range(20)),
            num_tokens=20,
            num_prompt_tokens=20,
            num_computed_tokens=20,
            kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://x"},
        )
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        assert d_conn.connector.requests_meta["static-skip-wa-1"].dump_wa is False

        d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="static-skip-wa-1",
                        block_ids=([10, 11], [20, 21]),
                        num_computed_tokens=20,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={"static-skip-wa-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )

        # Complete block 1 -> flushes FA-only with dump_wa=False and no dump_batch_id.
        req.all_token_ids.extend(range(20, 34))
        req.num_tokens = len(req.all_token_ids)
        m1 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["static-skip-wa-1"],
                    new_block_ids=[([12], [22])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[31],
                ),
                num_scheduled_tokens={"static-skip-wa-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        dispatch = m1.request_meta["static-skip-wa-1"]
        assert len(dispatch.dump_keys) == 1
        assert dispatch.dump_wa is False
        assert dispatch.dump_vllm_block_ids[1] == []
        assert m1.dump_batch_id is None

        # Next step inside cooldown is deferred (coalescing active without signature).
        req.all_token_ids.extend(range(34, 50))
        req.num_tokens = len(req.all_token_ids)
        m2 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["static-skip-wa-1"],
                    new_block_ids=[([13], [23])],
                    resumed_from_preemption=[False],
                    num_computed_tokens=[47],
                ),
                num_scheduled_tokens={"static-skip-wa-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert m2.request_meta == {}

        # Final flush succeeds even when transient SWA group has fewer blocks
        # than the FA group (e.g. SWA retired old blocks).
        req.all_token_ids.extend(range(50, 66))
        req.num_tokens = len(req.all_token_ids)
        req.num_computed_tokens = 65
        delay_free, _ = d_conn.request_finished_all_groups(
            req, ([10, 11, 12, 13, 14], [24])
        )
        assert delay_free is True
        m3 = d_conn.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    new_block_ids=[],
                    resumed_from_preemption=[],
                    num_computed_tokens=[],
                ),
                num_scheduled_tokens={},
                finished_req_ids={"static-skip-wa-1"},
                preempted_req_ids=None,
            )
        )
        assert len(m3.request_meta["static-skip-wa-1"].dump_keys) == 2
        assert m3.request_meta["static-skip-wa-1"].dump_vllm_block_ids[1] == []
        assert m3.dump_batch_id is None
    finally:
        d_conn.shutdown()
        p_conn.shutdown()


def test_fawa_info_once_args_hashable_and_noop_layer_hooks_and_single_reap_per_step(
    monkeypatch, tmp_path
):
    """Covers three decode hot-path fixes:
    1. FAWA kv_consumer info_once passes only hashable arguments (no list).
    2. Non-layerwise connectors bypass per-layer timing decorators while
       UCMLayerWiseConnector keeps them.
    3. get_finished(set()) after wait_for_save() does not call store.check()
       a second time in the same step when no request is finishing.
    """
    from functools import lru_cache

    import ucm.integration.vllm.hma_connector as hma_mod
    import ucm.integration.vllm.ucm_connector as ucm_mod
    from ucm.integration.vllm.hma_connector import (
        FAWADumpTask,
        UCMFAWAConnector,
        UCMFAWAConnectorMetadata,
    )

    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    # 1. Verify lru_cache-backed info_once succeeds (raises TypeError on list args).
    seen_logs: list[tuple] = []

    @lru_cache(maxsize=64)
    def _strict_info_once(msg, *args):
        seen_logs.append((msg, args))

    monkeypatch.setattr(hma_mod.logger, "info_once", _strict_info_once)

    d_kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=0,
        swa_bounded_replay=False,
    )
    d_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=2,
        block_size=16,
        kv_role="kv_consumer",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config={"skip_wa_dump": True},
    )
    d_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    d_conn = UCMConnector(d_cfg, KVConnectorRole.SCHEDULER, d_kv_cfg)

    lw_cfg = _make_vllm_config(
        model="/mnt/model/Qwen3-32B",
        is_mla=False,
        tp_size=2,
        block_size=16,
        kv_role="kv_producer",
        use_layerwise=True,
        storage_backend=str(tmp_path),
    )
    lw_conn = UCMConnector(lw_cfg, KVConnectorRole.SCHEDULER)
    try:
        req = SimpleNamespace(
            request_id="hashable-log-1",
            status=None,
            all_token_ids=list(range(20)),
            num_tokens=20,
            num_prompt_tokens=20,
            num_computed_tokens=20,
        )
        assert d_conn.get_num_new_matched_tokens(req, 0) == (0, False)
        assert any("FAWA kv_consumer decode offload active" in m for m, _ in seen_logs)

        # 2. Non-layerwise FAWA bypasses per-layer timing wrapper; layerwise keeps it.
        metric_calls: list[dict] = []
        monkeypatch.setattr(
            ucm_mod.ucmmetrics, "update_stats", lambda d: metric_calls.append(dict(d))
        )
        d_conn._metrics_enabled = True
        lw_conn._metrics_enabled = True
        d_conn.wait_for_layer_load("layer.0")
        d_conn.save_kv_layer("layer.0", None, None)
        assert metric_calls == []

        assert lw_conn.wait_for_layer_load.__name__ == "wait_for_layer_load"
        assert lw_conn.save_kv_layer.__name__ == "save_kv_layer"

        # 3. Single store.check() per step between wait_for_save() and get_finished().
        checks = 0

        class _CountingStore:
            def check(self, task):
                nonlocal checks
                checks += 1
                return False

            def wait(self, task):
                return None

        worker = d_conn.connector
        worker.fa_store = _CountingStore()
        worker.wa_store = None
        worker.device = None
        worker._dump_batches = []
        worker._finished_dumping_req_ids = set()
        worker._async_dump_req_ids = {"req-in-flight"}
        worker._register_dump_batch(
            ("req-in-flight",),
            [FAWADumpTask("FA", worker.fa_store, object(), 1, 0)],
            dump_batch_id=None,
            has_unpinned_recyclable_blocks=False,
        )

        worker.bind_connector_metadata(UCMFAWAConnectorMetadata({}, set()))
        worker.wait_for_save()
        assert checks == 1
        # Same step, no finished requests -> skips duplicate store.check().
        assert worker.get_finished(set()) == (None, None)
        assert checks == 1

        # Direct get_finished() without prior wait_for_save() still polls.
        assert worker.get_finished(set()) == (None, None)
        assert checks == 2

        # With a finished request, get_finished() polls even right after wait_for_save().
        worker.bind_connector_metadata(UCMFAWAConnectorMetadata({}, set()))
        worker.wait_for_save()
        assert checks == 3
        assert worker.get_finished({"req-in-flight"}) == (None, None)
        assert checks == 4
    finally:
        lw_conn.shutdown()
        d_conn.shutdown()


def test_has_pending_block_frees_forwarding_and_fawa_finish_only_wa_worker_dump(
    monkeypatch, tmp_path
):
    """Verify UCMConnector.has_pending_block_frees() forwarding and FAWA worker
    handling of a finish-only WA tail dispatch (dump_fa=False, dump_wa_tail_only=True).
    """
    import ucm.integration.vllm.hma_connector as hma_mod
    import ucm.integration.vllm.ucm_connector as ucm_mod

    FAWARequestDispatchMeta = hma_mod.FAWARequestDispatchMeta
    UCMFAWAConnector = hma_mod.UCMFAWAConnector
    UCMFAWAConnectorMetadata = hma_mod.UCMFAWAConnectorMetadata

    shared_store = _FakeSharedStore()
    monkeypatch.setattr(
        "ucm.integration.vllm.ucm_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector.UcmConnectorFactoryV1.create_connector",
        lambda name, cfg, mod_path=None: shared_store,
    )
    monkeypatch.setattr(
        "ucm.integration.vllm.hma_connector._scheduler_read_block_size",
        lambda **kwargs: 4096,
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )
    monkeypatch.setattr(
        UCMFAWAConnector,
        "can_handle_ascend_kv_cache_config",
        classmethod(lambda cls, cfg: cfg is not None),
    )

    kv_cfg = _make_v41_ascend_kv_cache_config(
        fa_block_size=16,
        swa_block_size=16,
        prefix_replay_tokens=0,
        swa_bounded_replay=False,
    )
    vllm_cfg = _make_vllm_config(
        model="/mnt/model/DeepSeek-V4.1",
        is_mla=True,
        tp_size=1,
        block_size=16,
        kv_role="kv_both",
        use_layerwise=False,
        use_decode_offload=True,
        storage_backend=[str(tmp_path)],
        extra_config={
            "decode_dump_step_interval": 1,
            "decode_dump_state_on_finish_only": True,
        },
    )
    vllm_cfg.model_config.hf_config = SimpleNamespace(compress_ratios=[1, 0])
    sched = ucm_mod.UCMConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        inner = sched.connector
        assert sched.has_pending_block_frees() is False
        assert inner.decode_dump_state_on_finish_only is True

        inner._delay_free_req_ids.add("req-1")
        assert sched.has_pending_block_frees() is True
        sched.update_connector_output(
            SimpleNamespace(kv_connector_worker_meta=None, finished_sending={"req-1"})
        )
        assert sched.has_pending_block_frees() is False

        # Verify FAWA worker wait_for_save skips FA store and writes 1 WA tail
        # snapshot when dump_fa=False and dump_wa_tail_only=True even if
        # wa_dump_block_wise=True.
        fa_dumps: list[list[bytes]] = []
        wa_dumps: list[list[bytes]] = []

        class _DumpRecorder:
            def __init__(self, sink):
                self._sink = sink

            def dump_data(self, keys, shards, ptrs, event):
                self._sink.append(list(keys))
                return object()

            def check(self, task):
                return True

            def wait(self, task):
                return None

        inner.fa_store = _DumpRecorder(fa_dumps)
        inner.wa_store = _DumpRecorder(wa_dumps)
        inner.wa_dump_block_wise = True
        inner.dump_owner_size = 1
        inner.dump_owner_rank = 0
        inner.file_size = {"FA": 16, "WA": 16}
        inner.device = None
        inner._get_event_handle = lambda: 0
        inner._extract_wa_ptr = lambda keys, vllm_ids: np.ones(
            (len(keys), 1), dtype=np.uint64
        )
        inner._dump_batches = []
        inner._finished_dumping_req_ids = set()
        inner._async_dump_req_ids = set()
        inner.bind_connector_metadata(
            UCMFAWAConnectorMetadata(
                {
                    "req-1": FAWARequestDispatchMeta(
                        dump_keys=[b"k1"],
                        dump_hash_start=1,
                        dump_hash_end=2,
                        dump_vllm_block_ids=([], [20, 21]),
                        dump_fa=False,
                        dump_wa=True,
                        dump_wa_tail_only=True,
                    )
                },
                set(),
                dump_batch_id=None,
            )
        )
        inner.wait_for_save()
        assert fa_dumps == []
        assert wa_dumps == [[b"k1"]]
    finally:
        sched.shutdown()
