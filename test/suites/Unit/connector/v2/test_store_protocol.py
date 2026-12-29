"""Connector v2 uses the native Store's snapshots, windows and receipts."""

import hashlib
from dataclasses import replace
from itertools import count
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


@pytest.mark.parametrize(
    ("mode", "eager", "draft_tokens", "expected"),
    [
        ("NONE", False, 3, 1),
        ("PIECEWISE", False, 3, 1),
        ("FULL", False, 0, 2),
        ("FULL_DECODE_ONLY", False, 3, 5),
        ("FULL_AND_PIECEWISE", False, 3, 5),
        ("FULL", True, 3, 1),
    ],
)
def test_connector_sets_recompute_tokens_from_graph_mode(
    monkeypatch, mode, eager, draft_tokens, expected
):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2 import ucm_connector

    context = Mock(launch_config={"enable_metrics": False}, worker_rank=None)
    monkeypatch.setattr(
        ucm_connector.UCMRuntimeContext, "from_vllm_config", Mock(return_value=context)
    )
    scheduler = Mock()
    monkeypatch.setattr(ucm_connector, "UCMConnectorScheduler", scheduler)
    kv_cache_config = NS(kv_cache_groups=())
    config = NS(
        compilation_config=NS(cudagraph_mode=CUDAGraphMode[mode]),
        model_config=NS(enforce_eager=eager),
        speculative_config=(
            NS(num_speculative_tokens=draft_tokens) if draft_tokens else None
        ),
        kv_transfer_config=NS(),
    )

    connector = ucm_connector.UCMConnector(
        config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    scheduler.assert_called_once_with(
        context, recompute_tokens=expected, metrics=connector._store_metrics
    )
    assert not ucm_connector.UCMConnector.requires_piecewise_for_cudagraph({})


@pytest.mark.parametrize(
    ("device_type", "launch_config", "expected", "warn"),
    [
        ("cuda", {}, False, False),
        ("cuda", {"use_layerwise": False}, False, False),
        ("cuda", {"use_layerwise": True}, False, True),
        ("npu", {}, True, False),
        ("npu", {"use_layerwise": True, "use_prefetch": False}, True, False),
        ("npu", {"use_layerwise": False}, False, False),
    ],
)
def test_runtime_resolves_layerwise_mode(
    monkeypatch, device_type, launch_config, expected, warn
):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core import kv_cache_utils

    from ucm.integration.vllm.v2 import runtime

    monkeypatch.setattr(runtime, "_load_launch_config", lambda _: launch_config)
    monkeypatch.setattr(runtime, "_dump_raw_kv_cache_config", Mock())
    monkeypatch.setattr(
        kv_cache_utils, "resolve_kv_cache_block_sizes", lambda *_: (128, 32)
    )
    monkeypatch.setattr(
        runtime.ParallelTopology,
        "from_config",
        Mock(return_value=runtime.ParallelTopology()),
    )
    monkeypatch.setattr(
        runtime,
        "parse_kv_cache_config",
        Mock(return_value=NS(chunk_size=128, groups=())),
    )
    monkeypatch.setattr("vllm.envs.VLLM_KV_CACHE_LAYOUT", "LBHNC")
    logger = Mock()
    monkeypatch.setattr(runtime, "logger", logger)
    config = NS(
        device_config=NS(device_type=device_type),
        model_config=NS(
            hf_text_config=NS(to_dict=lambda: {}),
            hf_config=NS(model_type="qwen3"),
            dtype="float16",
            model="qwen3",
            revision=None,
            code_revision=None,
        ),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        additional_config={},
        cache_config=NS(
            cache_dtype="auto", mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"
        ),
        kv_transfer_config=NS(engine_id="test"),
    )
    context = runtime.UCMRuntimeContext.from_vllm_config(
        config, KVConnectorRole.SCHEDULER, NS(kv_cache_layout="LBHNC")
    )
    assert context.hash_block_size == 32
    assert context.use_prefetch is launch_config.get("use_prefetch", True)
    assert context.use_layerwise is expected
    assert logger.warning.call_count == int(warn)


@pytest.mark.parametrize(
    "coordinates, worker_index",
    [((0, 0, 0), 0), ((1, 0, 1), 3), ((1, 1, 0), 5), ((1, 1, 1), 7)],
)
def test_store_runtime_hashes_engine_id_for_cache_domain(coordinates, worker_index):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2.runtime import (
        ParallelRank,
        ParallelTopology,
        UCMRuntimeContext,
        _worker_rank,
    )

    # Default vLLM UUID followed by the Ascend suffix from the remote repro.
    engine_id = "04807027-2f9b-4387-b71e-5c265a5ac995-" + "a" * 32
    topology = ParallelTopology(tp_size=2, pp_size=2, pcp_size=2)
    rank = ParallelRank(*coordinates)
    worker = UCMRuntimeContext(
        role=KVConnectorRole.WORKER,
        device_type="npu",
        engine_id=engine_id,
        worker_rank=_worker_rank(topology, rank),
        rank=rank,
        parallel_topology=topology,
        launch_config={},
        use_prefetch=True,
        use_layerwise=True,
        spec=NS(),
        fingerprint="",
    )
    scheduler = replace(
        worker, role=KVConnectorRole.SCHEDULER, rank=None, worker_rank=None
    )
    domain_id = hashlib.sha256(engine_id.encode("utf-8")).hexdigest()[:32]

    assert len(domain_id) == 32
    assert "unique_id" not in replace(worker, engine_id=None).store_runtime(4096)
    assert worker.store_runtime(4096)["unique_id"] == domain_id
    assert worker.store_runtime(4096)["worker_index"] == worker_index
    assert scheduler.store_runtime(4096)["unique_id"] == domain_id
    assert scheduler.store_runtime(4096)["worker_number"] == 8
    assert scheduler.store_runtime(4096)["worker_index"] == 0
    other_dp = replace(worker, engine_id=engine_id + "_dp1")
    other_domain_id = other_dp.store_runtime(4096)["unique_id"]
    assert (
        other_domain_id
        == hashlib.sha256((engine_id + "_dp1").encode("utf-8")).hexdigest()[:32]
    )
    assert other_domain_id != domain_id


@pytest.mark.parametrize(
    ("wa_size", "expected_block_size"),
    [
        (8192, 8192),
        (5000, 5000),
    ],
)
def test_cache_worker_reports_largest_shard_without_reducing(
    monkeypatch, wa_size, expected_block_size
):
    import torch.distributed as dist

    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.runtime import ParallelRank, ParallelTopology

    worker = object.__new__(connector_worker.UCMConnectorWorker)
    worker.context = NS(launch_config={}, store_runtime=Mock(), state_shard_ranks={})
    worker.spec = NS()
    worker.parallel_topology = ParallelTopology(tp_size=2, pcp_size=2)
    worker._parallel_rank = ParallelRank()
    worker._kv_cache_config = NS()
    worker._num_hidden_layers = 1
    worker._store_worker = None
    worker._device = None
    layout = Mock(
        cache_block_size=wa_size,
        shards_by_group={0: ((0, 0), (1, 0)), 1: ((0, 0),)},
    )
    monkeypatch.setattr(connector_worker, "UCMKVCacheLayout", Mock(return_value=layout))
    client = Mock()
    monkeypatch.setattr(connector_worker, "StoreWorkerClient", client)
    all_reduce = Mock()
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    worker.register_kv_caches({})

    all_reduce.assert_not_called()
    worker.context.store_runtime.assert_called_once_with(
        expected_block_size, device_id=0
    )
    client.assert_called_once_with({}, worker.context.store_runtime.return_value)
    handshake = worker.get_handshake_metadata()
    assert handshake.cache_block_size == expected_block_size
    assert dict(handshake.shards_by_group) == layout.shards_by_group


@pytest.mark.parametrize("initial_chunk_size", [64, 128])
def test_cache_scheduler_uses_reduced_slot_size_from_handshake(
    monkeypatch, initial_chunk_size
):
    from ucm.integration.vllm.v2 import connector_scheduler
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        RestorePolicy,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.runtime import (
        ParallelRank,
        ParallelTopology,
        UCMStorageHandshake,
    )

    context = NS(
        launch_config={},
        store_runtime=Mock(),
        fingerprint="pp",
        num_hash_lookahead_tokens=0,
        spec=UCMKVCacheSpec((), initial_chunk_size, "cpu"),
        parallel_topology=ParallelTopology(pp_size=2),
    )
    scheduler = connector_scheduler.UCMConnectorScheduler(context)
    original_hasher = scheduler._chunk_hasher
    group = UCMKVCacheGroupSpec(0, 128, frozenset({KVCacheSpecKind.FULL_ATTENTION}))
    shared_spec = UCMKVCacheSpec((group,), 128, "cpu")
    client = Mock()
    monkeypatch.setattr(connector_scheduler, "StoreSchedulerClient", client)
    first = UCMStorageHandshake(ParallelRank(), 8192, shared_spec, ((0, ((0, 0),)),))
    second = replace(first, rank=ParallelRank(pp_rank=1))
    with pytest.raises(ValueError, match="disagree"):
        scheduler.set_xfer_handshake_metadata(
            {0: first, 1: replace(second, shards_by_group=())}
        )
    with pytest.raises(ValueError, match="Missing shards"):
        scheduler.set_xfer_handshake_metadata({0: replace(first, shards_by_group=())})
    with pytest.raises(ValueError, match="one byte"):
        scheduler.set_xfer_handshake_metadata(
            {0: replace(first, shards_by_group=((0, ((256, 0),)),))}
        )
    assert scheduler.spec is context.spec
    assert scheduler._chunk_hasher is original_hasher
    assert not scheduler.groups_by_policy
    assert not scheduler.shards_by_group
    assert not scheduler.shards_by_policy
    client.assert_not_called()

    scheduler.set_xfer_handshake_metadata({0: first, 1: second})
    if initial_chunk_size == shared_spec.chunk_size:
        assert scheduler._chunk_hasher is original_hasher
    else:
        assert scheduler._chunk_hasher is not original_hasher
    scheduler.set_xfer_handshake_metadata({0: first, 1: second})
    assert scheduler.shards_by_policy == {RestorePolicy.FA: ((0, 0, 0),)}
    assert scheduler.shards_by_group == {0: ((0, 0),)}
    scheduler.context.store_runtime.assert_called_once_with(8192)
    client.assert_called_once_with({}, scheduler.context.store_runtime.return_value)
    assert scheduler.spec == shared_spec


def test_pp_stages_write_disjoint_shards_into_the_same_key(monkeypatch):
    import numpy as np
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from ucm.integration.vllm.v2.connector_scheduler import UCMDispatchPlan
    from ucm.integration.vllm.v2.group_layout import GroupLayoutMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        RestorePolicy,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.protocol import (
        JobResult,
        RequestMetadata,
        UCMConnectorMetadata,
        UCMShardPlan,
    )
    from ucm.integration.vllm.v2.runtime import (
        ParallelRank,
        ParallelTopology,
        make_ucm_chunk_ids,
    )
    from ucm.integration.vllm.v2.store_client import PreparedJob
    from ucm.integration.vllm.v2.store_layout import UCMShard

    topology = ParallelTopology(tp_size=2, pp_size=2, pcp_size=2)
    spec = UCMKVCacheSpec(
        tuple(
            UCMKVCacheGroupSpec(i, 16, frozenset({KVCacheSpecKind.FULL_ATTENTION}))
            for i in range(2)
        ),
        32,
        "cpu",
    )
    # One group spans both stages with unequal stage widths. The other has
    # only PP1 layers and uses a TP-replicated shard.
    pp_metadata = [
        {0: GroupLayoutMetadata((64,), (16,), True, 2)},
        {
            0: GroupLayoutMetadata((96,), (16,), True, 2),
            1: GroupLayoutMetadata((32,), (16,), True, 1),
        },
    ]
    reports = [
        {
            group_id: (spec.groups[group_id], metadata)
            for group_id, metadata in stage.items()
        }
        for stage in pp_metadata
    ]
    pp_cpu_group = object()
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: NS(cpu_group=pp_cpu_group),
        raising=False,
    )

    def gather(output, local_report, *, group):
        assert group is pp_cpu_group
        assert local_report in reports
        output[:] = reports

    monkeypatch.setattr(dist, "all_gather_object", gather)

    hashes = (b"a" * 16, b"b" * 16)
    shards_by_group = {0: ((0, 0), (1, 0)), 1: ((0, 0),)}
    shards = tuple(
        UCMShardPlan(
            g, h, d, make_ucm_chunk_ids(hashes, group_id=g, head_shard=h, dcp_shard=d)
        )
        for g, coords in shards_by_group.items()
        for h, d in coords
    )
    plan = UCMDispatchPlan(
        RestorePolicy.FA,
        np.array([0, 32], dtype=np.uint64),
        (np.array([1, 2, 3, 4]), np.array([5, 6, 7, 8])),
        (0, 1),
        shards,
    )
    ranges = {key: [] for key in plan.all_ucm_keys}
    assert len(ranges) == 6
    for pp, stage in enumerate(pp_metadata):
        for tp in range(topology.tp_size):
            for pcp in range(topology.pcp_size):
                rank = ParallelRank(tp_rank=tp, pp_rank=pp, pcp_rank=pcp)
                worker = _shard_worker(monkeypatch, topology, rank, spec, stage)
                layout = worker.layout
                assert layout.cache_block_size == 320
                assert layout.shard_sizes_by_group == {0: 320, 1: 64}
                assert layout.shards_by_group == shards_by_group
                assert layout.store_layouts[0].shard == UCMShard(tp, 0, pp)
                assert layout.store_layouts[0].replica_index == pcp
                assert layout.store_layouts[0].replica_count == 2
                if pp == 1:
                    assert layout.store_layouts[1].replica_index == pcp * 2 + tp
                    assert layout.store_layouts[1].replica_count == 4
                if pp == 0:
                    missing = replace(
                        plan,
                        group_ids=(1,),
                        vllm_block_ids_by_group=plan.vllm_block_ids_by_group[1:],
                        shard_plans=shards[2:],
                        prepared_job=PreparedJob(1, shards[2].ucm_keys),
                    )
                    worker.wait_for_save(
                        UCMConnectorMetadata(
                            requests={"r": RequestMetadata("r", dump_plans=(missing,))}
                        )
                    )
                    assert worker.build_connector_worker_meta().job_results == {
                        JobResult(1, rank, True)
                    }
                batches = worker._build_transfer_batches(plan, is_dump=True)
                expected_keys_by_batch = [(shards[tp].ucm_keys[pcp],)]
                if pp == 1 and pcp == 0:
                    expected_keys_by_batch.append((shards[2].ucm_keys[tp],))
                assert [batch.ucm_keys for batch in batches] == expected_keys_by_batch
                for batch in batches:
                    for key, offsets, sizes in zip(
                        batch.ucm_keys,
                        batch.store_offsets,
                        batch.byte_sizes,
                        strict=True,
                    ):
                        ranges[key].extend(
                            (int(offset), int(size))
                            for offset, size in zip(offsets, sizes, strict=True)
                        )
    for shard in shards:
        expected = (
            [(0, 64), (64, 64), (128, 96), (224, 96)]
            if shard.group_id == 0
            else [(0, 32), (32, 32)]
        )
        for key in shard.ucm_keys:
            assert sorted(ranges[key]) == expected
    reports[0][0] = (spec.groups[0], replace(pp_metadata[0][0], tp_shards=1))
    with pytest.raises(ValueError, match="disagree on shards"):
        layout.build_store_layouts(topology, rank, chunk_size=32)


def test_lookup_checks_boundary_keys_only_within_the_fa_hit():
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_layerwise=True, drop_eagle_block=False)
    scheduler.spec = NS(chunk_size=128)
    scheduler._recompute_tokens = 1
    fa, wa, state = RestorePolicy
    scheduler.groups_by_policy = {fa: (), wa: (), state: ()}
    hashes = (b"a" * 16, b"b" * 16, b"c" * 16, b"d" * 16)
    scheduler.shards_by_policy = {
        p: ((i, 0, 0),) for i, p in enumerate(scheduler.groups_by_policy)
    }
    groups = {p: scheduler._lookup_keys(hashes, p) for p in scheduler.groups_by_policy}
    available = set(groups[fa][:3])
    available.update(groups[wa][i] for i in (0, 2))
    available.update(groups[state][:2])
    store = scheduler._store_scheduler = Mock()
    store.lookup_on_prefix.side_effect = lambda keys: (
        next(
            (i - 1 for i, key in enumerate(keys) if key not in available), len(keys) - 1
        ),
        False,
    )

    def lookup_on_reverse(keys):
        index = next(
            (i for i in reversed(range(len(keys))) if keys[i] in available), -1
        )
        return index, keys == groups[wa][:1]

    store.lookup_on_reverse.side_effect = lookup_on_reverse

    assert scheduler._lookup_hit_tokens(hashes, 513, 0) == (128, (groups[wa][0],))
    store.lookup_on_prefix.assert_called_once_with(groups[fa])
    assert store.lookup_on_reverse.call_args_list == [
        call(groups[wa][:3]),
        call(groups[state][:3]),
        call(groups[wa][:2]),
        call(groups[state][:1]),
        call(groups[wa][:1]),
        call(groups[state][:1]),
    ]
    store.reset_mock()
    available.add(groups[state][2])
    assert scheduler._lookup_hit_tokens(hashes, 513, 128) == (256, ())
    store.lookup_on_prefix.assert_called_once_with(groups[fa][1:])
    assert store.lookup_on_reverse.call_args_list == [
        call(groups[wa][1:3]),
        call(groups[state][1:3]),
    ]
    store.lookup.assert_not_called()


def test_combined_tier_lookup_only_prefetches_final_shared_boundary():
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_layerwise=True, drop_eagle_block=False)
    scheduler.spec = NS(chunk_size=128)
    scheduler._recompute_tokens = 1
    fa, wa = RestorePolicy.FA, RestorePolicy.WA
    scheduler.groups_by_policy = {fa: (), wa: ()}
    hashes = (b"a" * 16, b"b" * 16, b"c" * 16)
    scheduler.shards_by_policy = {
        p: ((i, 0, 0),) for i, p in enumerate(scheduler.groups_by_policy)
    }
    groups = {p: scheduler._lookup_keys(hashes, p) for p in scheduler.groups_by_policy}
    fa_keys = groups[fa]
    boundary_keys = groups[wa]
    store = scheduler._store_scheduler = Mock()
    # Combined hit across Cache+Posix: FA hits all 3 (some from lower), WA hits at index 1 from lower.
    store.lookup_on_prefix.return_value = (2, True)
    store.lookup_on_reverse.return_value = (1, True)

    assert scheduler._lookup_hit_tokens(hashes, 385, 0) == (
        256,
        fa_keys[:2] + (boundary_keys[1],),
    )
    store.lookup_on_prefix.assert_called_once_with(fa_keys)
    store.lookup_on_reverse.assert_called_once_with(boundary_keys)

    # Full miss across all tiers offers nothing to prefetch.
    store.reset_mock()
    store.lookup_on_prefix.return_value = (-1, False)
    assert scheduler._lookup_hit_tokens(hashes, 385, 0) == (0, ())
    store.lookup_on_reverse.assert_not_called()


def test_store_client_packs_prefetch_and_offload_blobs():
    from ucm.integration.vllm.v2.store_client import StoreSchedulerClient

    client = object.__new__(StoreSchedulerClient)
    native_scheduler = client._scheduler = Mock()
    client._proxy = NS(UcmError=RuntimeError)
    keys = (b"a" * 16, b"b" * 16)
    native_scheduler.prepare_prefetch.return_value = keys[1]
    native_scheduler.prepare_offload.return_value = b"".join(keys)
    native_scheduler.prepare_dump.return_value = b"\x00\x01"

    native_scheduler.lookup.return_value = (bytes([0, 1]), True)
    assert client.lookup(keys) == (bytes([0, 1]), True)
    native_scheduler.lookup.assert_called_once_with(b"".join(keys))
    client.touch(keys)
    native_scheduler.touch.assert_called_once_with(b"".join(keys))
    native_scheduler.lookup.return_value = (bytes(1), False)
    with pytest.raises(RuntimeError, match="hit bytes"):
        client.lookup(keys)
    assert client.prepare_prefetch(keys) == (keys[1],)
    native_scheduler.prepare_prefetch.assert_called_once_with(b"".join(keys))
    assert client.prepare_dump(keys) == b"\x00\x01"
    native_scheduler.prepare_dump.assert_called_once_with(b"".join(keys))
    native_scheduler.prepare_dump.return_value = b"\x01"
    with pytest.raises(RuntimeError, match="mask bytes"):
        client.prepare_dump(keys)
    assert client.prepare_offload() == keys
    client.finish_offload(keys, True)
    native_scheduler.finish_offload.assert_called_once_with(b"".join(keys), True)


def test_pack_transfer_batches_passes_contiguous_matrices_zero_copy():
    import numpy as np

    from ucm.integration.vllm.v2.store_client import (
        TransferBatch,
        _pack_transfer_batches,
    )

    device_ptrs = np.asarray([[10, 20], [30, 40]], dtype=np.uint64)
    byte_sizes = np.broadcast_to(np.asarray([[64, 64]], dtype=np.uint64), (2, 2))
    store_offsets = np.broadcast_to(np.asarray([[0, 64]], dtype=np.uint64), (2, 2))
    batch = TransferBatch(
        ucm_keys=(b"a" * 16, b"b" * 16),
        device_ptrs=device_ptrs,
        byte_sizes=byte_sizes,
        store_offsets=store_offsets,
    )

    block_ids, pointers, sizes, offsets = _pack_transfer_batches((batch,))

    assert block_ids == b"a" * 16 + b"b" * 16
    assert pointers is device_ptrs
    for matrix, source in ((sizes, byte_sizes), (offsets, store_offsets)):
        np.testing.assert_array_equal(matrix, source)
        assert matrix.dtype == np.dtype(np.uint64)
        assert matrix.flags["C_CONTIGUOUS"]


def test_pack_transfer_batches_normalizes_foreign_dtypes():
    import numpy as np

    from ucm.integration.vllm.v2.store_client import (
        TransferBatch,
        _pack_transfer_batches,
    )

    batch = TransferBatch(
        ucm_keys=(b"a" * 16,),
        device_ptrs=np.asarray([[7]], dtype=np.int64),
        byte_sizes=np.asarray([[8]], dtype=np.int64),
        store_offsets=np.asarray([[9]], dtype=np.int64),
    )

    _, pointers, sizes, offsets = _pack_transfer_batches((batch,))
    for matrix in (pointers, sizes, offsets):
        assert matrix.dtype == np.dtype(np.uint64)
    np.testing.assert_array_equal(pointers, [[7]])
    np.testing.assert_array_equal(sizes, [[8]])
    np.testing.assert_array_equal(offsets, [[9]])


def test_prefetch_rejection_and_empty_accept_keep_hit_and_failed_prefetch_falls_back():
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation
    from ucm.integration.vllm.v2.connector_worker import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import StoreIOError

    scheduler = _lookup_scheduler({RestorePolicy.FA: ((0, 0, 0),)})
    scheduler.context.use_prefetch = True
    store = scheduler._store_scheduler
    store.lookup_on_prefix.return_value = (0, True)
    hashes = (b"a" * 16,)
    keys = scheduler._lookup_keys(hashes, RestorePolicy.FA)
    store.prepare_prefetch.side_effect = [StoreIOError("no space"), (), keys]
    scheduler._job_ids = count(1, 2)
    scheduler._request_states = {}
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    rank = ParallelRank()
    scheduler._expected_worker_ranks = {rank}
    scheduler._chunk_hasher = Mock(return_value=hashes)
    request = NS(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(257),
        skip_reading_external_kv=False,
    )
    scheduler.on_new_request(request)

    # First call: StoreIOError -> falls through to demand load with current hit.
    assert scheduler.get_num_new_matched_tokens(request, 0) == (128, False)
    store.touch.assert_called_once_with(keys)
    store.prepare_prefetch.assert_called_once_with(keys)
    # Second call: empty accepted keys (already in Cache) -> falls through without parking.
    assert scheduler.get_num_new_matched_tokens(request, 0) == (128, False)
    state = scheduler._request_states["r"]
    assert not state.needs_load
    scheduler.update_state_after_alloc(request, 128)
    assert state.needs_load and state.external_hit_tokens == 128
    scheduler.update_state_after_alloc(request, 0)
    assert not state.needs_load and state.external_hit_tokens == 0

    # Third call: prefetch accepted -> parked; if prefetch fails, next lookup skips external KV.
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert state.prefetch_job_id == 1
    assert scheduler._pending_jobs[1].operation is JobOperation.PREFETCH
    scheduler.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                job_results={JobResult(1, rank, False)}
            )
        )
    )
    store.finish_prefetch.assert_called_once_with(keys, False)
    assert state.prefetch_failed
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)


def test_resume_does_not_wait_for_old_load_and_dump_results():
    from ucm.integration.vllm.v2.connector_scheduler import (
        JobOperation,
        RequestState,
        UCMConnectorScheduler,
    )
    from ucm.integration.vllm.v2.connector_worker import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    request = NS(
        request_id="r",
        num_preemptions=1,
        all_token_ids=range(385),
        skip_reading_external_kv=False,
    )
    state = RequestState(request, num_preemptions=0, prefetch_failed=True)
    scheduler._request_states = {"r": state}
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    rank = ParallelRank()
    scheduler._expected_worker_ranks = {rank}
    dump_keys = (b"d" * 16,)
    load_keys = (b"l" * 16,)
    scheduler._track_prepared_job(1, JobOperation.DUMP, "r", dump_keys)
    scheduler._track_prepared_job(3, JobOperation.LOAD, "r", load_keys)
    scheduler._chunk_hasher = Mock(return_value=(b"a" * 16, b"b" * 16))
    scheduler._lookup_hit_tokens = Mock(return_value=(0, ()))
    scheduler.load_threshold_tokens = 0

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert not state.prefetch_failed
    store.finish_dump.assert_not_called()
    assert scheduler._request_states["r"] is state
    assert state.num_preemptions == request.num_preemptions
    assert len(state.chunk_hashes) == 2
    scheduler.update_state_after_alloc(request, 128)
    scheduler.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                job_results={JobResult(1, rank, True), JobResult(3, rank, True)}
            )
        )
    )
    store.finish_dump.assert_called_once_with(dump_keys, True)
    store.finish_load.assert_called_once_with(load_keys, True)
    assert not scheduler._pending_jobs
    assert state.external_hit_tokens == 128 and state.needs_load


def test_skip_reading_external_kv_does_not_prepare_prefetch():
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    scheduler._request_states = {}
    scheduler._chunk_hasher = Mock(return_value=(b"a" * 16,))
    scheduler._lookup_hit_tokens = Mock(return_value=(128, (b"fa" * 8,)))
    request = NS(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(257),
        skip_reading_external_kv=True,
    )
    scheduler.on_new_request(request)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler._lookup_hit_tokens.assert_not_called()
    store.prepare_prefetch.assert_not_called()
    assert scheduler._request_states["r"].num_tokens == 257


def test_load_failure_only_invalidates_dump_jobs_in_the_same_output():
    from ucm.integration.vllm.v2.connector_scheduler import (
        JobOperation,
        RequestState,
        UCMConnectorScheduler,
    )
    from ucm.integration.vllm.v2.connector_worker import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    store.prepare_dump.side_effect = lambda keys: b"\x01" * len(keys)
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._has_unscheduled_offload = False
    rank = ParallelRank()
    scheduler._expected_worker_ranks = {rank}
    scheduler._request_states = {"r": RequestState(NS(num_computed_tokens=0))}
    failed_keys = (b"o" * 16,)
    other_keys = (b"n" * 16,)
    scheduler._track_prepared_job(1, JobOperation.DUMP, "r", failed_keys)
    scheduler._track_prepared_job(3, JobOperation.DUMP, "r", other_keys)

    scheduler.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                failed_load_request_ids={"r"},
                job_results={JobResult(1, rank, True)},
            )
        )
    )
    store.finish_dump.assert_called_once_with(failed_keys, False)
    assert not scheduler._has_unscheduled_offload

    scheduler.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                job_results={JobResult(3, rank, True)}
            )
        )
    )
    assert store.finish_dump.call_args_list == [
        call(failed_keys, False),
        call(other_keys, True),
    ]
    assert scheduler._has_unscheduled_offload


def test_plans_prepare_separately_without_filtering_dump_keys():
    import numpy as np

    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
        UCMDispatchPlan,
    )
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    store.prepare_dump.side_effect = lambda keys: b"\x01" * len(keys)
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._job_ids = count(1, 2)
    state = RequestState(
        NS(request_id="r", num_computed_tokens=0), num_preemptions=0, num_tokens=256
    )
    scheduler._request_states = {"r": state}
    from ucm.integration.vllm.v2.protocol import UCMShardPlan

    scheduler.spec = NS(blocks_per_chunk=())
    plans = (
        UCMDispatchPlan(
            RestorePolicy.FA,
            np.array([0, 128]),
            (),
            (),
            (UCMShardPlan(0, 0, 0, (b"a" * 16, b"b" * 16)),),
        ),
        UCMDispatchPlan(
            RestorePolicy.WA,
            np.array([128]),
            (),
            (),
            (UCMShardPlan(1, 0, 0, (b"w" * 16,)),),
        ),
    )
    scheduler.build_dispatch_plans = Mock(return_value=plans)
    scheduler._state_dump_plans = Mock(return_value=())

    request = scheduler._build_request_plan("r", state, (), 256)

    assert store.prepare_load.call_args_list == [
        call((b"a" * 16, b"b" * 16)),
        call((b"w" * 16,)),
    ]
    assert store.prepare_dump.call_args_list == [
        call((b"a" * 16, b"b" * 16)),
        call((b"w" * 16,)),
    ]
    jobs = [plan.prepared_job for plan in request.load_plans + request.dump_plans]
    assert [job.ucm_keys for job in jobs] == [
        (b"a" * 16, b"b" * 16),
        (b"w" * 16,),
        (b"a" * 16, b"b" * 16),
        (b"w" * 16,),
    ]
    assert len({job.job_id for job in jobs}) == len(jobs)
    store.lookup.assert_not_called()


def test_bulk_transfer_submits_each_plan_with_its_own_job():
    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestMetadata,
        UCMConnectorMetadata,
    )
    from ucm.integration.vllm.v2.connector_worker import UCMConnectorWorker
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import PreparedJob

    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = ParallelRank()
    worker.use_layerwise = False
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._completion_metadata = NS(failed_load_request_ids=set())
    worker._layer_load_tasks = {}
    worker._device = None
    worker._store_worker = Mock()
    worker._store_worker.load.side_effect = [
        NS(prerequisite_handle=0) for _ in range(2)
    ]
    worker._submit_dump = Mock()
    jobs = tuple(
        PreparedJob(i, (key,))
        for i, key in enumerate((b"fa", b"wa", b"fa", b"wa"), start=1)
    )
    plans = tuple(NS(prepared_job=job, batch=object()) for job in jobs)
    worker._build_transfer_batches = lambda plan, **kwargs: (plan.batch,)
    request = RequestMetadata("r", plans[:2], plans[2:])

    worker.start_load_kv(UCMConnectorMetadata(requests={"r": request}), None)
    worker._submit_request_dumps(request)
    assert worker._store_worker.wait.call_count == 2
    assert worker._store_worker.load.call_args_list == [
        call(
            plan.prepared_job, (plan.batch,), is_layerwise=False, prerequisite_handle=0
        )
        for plan in request.load_plans
    ]
    assert worker._submit_dump.call_args_list == [
        call(plan.prepared_job, (plan.batch,), is_layerwise=False)
        for plan in request.dump_plans
    ]


def test_start_load_kv_leaves_attention_gets_for_layer_hooks():
    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestMetadata,
        UCMConnectorMetadata,
    )
    from ucm.integration.vllm.v2.connector_worker import (
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import TransferTask

    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = ParallelRank()
    worker.use_layerwise = True
    worker._device = None
    worker.layout = NS(layer_ids=(0, 1))
    worker._completion_metadata = UCMWorkerMetadata()
    worker._layer_load_tasks = {}
    tasks = [TransferTask(1, 2), TransferTask(1, 4)]

    def submit(request, plan, layer_id):
        worker._layer_load_tasks[layer_id] = [(request, tasks[layer_id])]

    worker._submit_load = submit
    worker._wait_transfer = Mock()
    metadata = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", load_plans=(NS(),))}
    )
    worker.start_load_kv(metadata, None)

    worker._wait_transfer.assert_not_called()
    assert set(worker._layer_load_tasks) == {0, 1}


@pytest.mark.parametrize("failure", ["submit", "poll"])
def test_dump_reports_failure_after_async_completion(failure):
    from contextlib import nullcontext

    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestMetadata,
        UCMConnectorMetadata,
    )
    from ucm.integration.vllm.v2.connector_worker import (
        JobResult,
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import StoreIOError, TransferTask

    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = ParallelRank()
    worker.use_layerwise = False
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._completion_metadata = UCMWorkerMetadata()
    worker._layer_load_tasks = {}
    worker._prefetch_offload_tasks = {}
    worker._step_dumps = {}
    worker._async_dumps = {}
    worker._device = Mock()
    worker._device.shared_event_scope = nullcontext
    worker._device.acquire_event_handle = Mock(return_value=42)
    worker._store_worker = Mock()
    worker._build_transfer_batches = Mock(return_value=(object(),))
    task = TransferTask(1, None, prerequisite_handle=42)
    if failure == "submit":
        worker._store_worker.dump.side_effect = StoreIOError("rejected")
    else:
        worker._store_worker.dump.return_value = task

    plan = NS(prepared_job=NS(job_id=1, ucm_keys=(b"key",)))
    metadata = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", dump_plans=(plan,))}
    )
    worker.wait_for_save(metadata)
    worker._store_worker.wait.assert_not_called()
    assert not worker._step_dumps
    if failure == "submit":
        assert not worker._async_dumps
        worker._device.release_event_handle.assert_called_once_with(42)
        assert worker.build_connector_worker_meta().job_results == {
            JobResult(1, ParallelRank(), False)
        }
        return

    assert set(worker._async_dumps) == {1}
    worker._device.release_event_handle.assert_not_called()
    assert worker.build_connector_worker_meta() is None

    task.success = False
    worker.poll_finished()
    assert not worker._async_dumps
    worker._device.release_event_handle.assert_called_once_with(42)
    assert worker.build_connector_worker_meta().job_results == {
        JobResult(1, ParallelRank(), False)
    }


@pytest.mark.parametrize("operation", ["load", "dump"])
def test_each_window_finishes_with_its_keys_and_status_after_all_ranks(operation):
    from ucm.integration.vllm.v2.connector_scheduler import (
        JobOperation,
        RequestState,
        UCMConnectorScheduler,
    )
    from ucm.integration.vllm.v2.connector_worker import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import StoreSchedulerClient

    client = object.__new__(StoreSchedulerClient)
    native_scheduler = client._scheduler = Mock()
    client._proxy = NS(UcmError=RuntimeError)
    finish = getattr(native_scheduler, f"finish_{operation}")
    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_layerwise=True)
    scheduler._store_scheduler = client
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._has_unscheduled_offload = False
    rank0, rank1 = ParallelRank(), ParallelRank(pp_rank=1)
    scheduler._expected_worker_ranks = {rank0, rank1}
    scheduler._request_states = {"r": RequestState(NS(request_id="r"))}
    op = JobOperation[operation.upper()]
    fa_key = b"f" * 16
    wa_key = b"w" * 16
    first = scheduler._track_prepared_job(1, op, "r", (fa_key,))
    second = scheduler._track_prepared_job(3, op, "r", (wa_key,))

    def report(job, rank, success):
        scheduler.update_connector_output(
            NS(
                kv_connector_worker_meta=UCMWorkerMetadata(
                    job_results={JobResult(job.job_id, rank, success)}
                )
            )
        )

    report(first, rank0, True)
    report(second, rank0, False)
    finish.assert_not_called()
    report(second, rank1, True)
    assert set(scheduler._pending_jobs) == {first.job_id}
    report(first, rank1, True)
    assert not scheduler._pending_jobs
    assert finish.call_args_list == [
        call(wa_key, False),
        call(fa_key, True),
    ]


@pytest.mark.parametrize("success", [True, False])
def test_offload_runs_without_a_live_request_and_releases_its_pin(success):
    from ucm.integration.vllm.v2.connector_scheduler import (
        JobOperation,
        RequestState,
        UCMConnectorScheduler,
    )
    from ucm.integration.vllm.v2.connector_worker import (
        JobResult,
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    store.prepare_dump.side_effect = lambda keys: b"\x01" * len(keys)
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._job_ids = count(1, 2)
    rank0, rank1 = ParallelRank(), ParallelRank(tp_rank=1)
    scheduler._expected_worker_ranks = {rank0, rank1}
    scheduler._has_unscheduled_offload = False
    scheduler._request_states = {"r": RequestState(NS(request_id="r"), finished=True)}
    offload_keys = (b"k" * 16,)
    store.prepare_offload.side_effect = [offload_keys, ()]
    dump = scheduler._track_prepared_job(
        scheduler._allocate_job_id(), JobOperation.DUMP, "r", offload_keys
    )

    def report(job, rank, succeeded):
        scheduler.update_connector_output(
            NS(
                kv_connector_worker_meta=UCMWorkerMetadata(
                    job_results={JobResult(job.job_id, rank, succeeded)}
                )
            )
        )

    report(dump, rank0, True)
    report(dump, rank1, True)
    store.finish_dump.assert_called_once_with(offload_keys, True)
    assert not scheduler._request_states
    assert scheduler.has_pending_push_work()
    output = NS(
        kv_connector_block_state=NS(req_ids=()),
        preempted_req_ids=set(),
        finished_req_ids=set(),
    )
    metadata = scheduler.build_connector_meta(output)
    (job,) = metadata.offload_jobs
    assert job.ucm_keys == offload_keys
    assert not metadata.requests
    assert scheduler.has_pending_push_work()
    assert not scheduler.build_connector_meta(output).offload_jobs
    store.finish_offload.assert_not_called()

    workers = []
    for rank in (rank0, rank1):
        worker = object.__new__(UCMConnectorWorker)
        worker._parallel_rank = rank
        worker.use_layerwise = False
        worker._device = None
        worker._layer_load_tasks = {}
        worker._prefetch_offload_tasks = {}
        worker._async_dumps = {}
        worker._completion_metadata = UCMWorkerMetadata()
        worker._store_worker = Mock()
        worker._store_worker.offload.return_value = NS(success=None)
        worker.start_load_kv(metadata, None)
        worker._store_worker.offload.assert_called_once_with(job)
        worker.poll_finished()
        assert worker.build_connector_worker_meta() is None
        workers.append(worker)

    for index, worker in enumerate(workers):
        worker._store_worker.offload.return_value.success = (
            success if index == 0 else True
        )
        worker.poll_finished()
        result = NS(kv_connector_worker_meta=worker.build_connector_worker_meta())
        scheduler.update_connector_output(result)
        if index == 0:
            store.finish_offload.assert_not_called()
            assert scheduler.has_pending_push_work()
            # Duplicate receipts cannot stand in for another worker.
            scheduler.update_connector_output(result)
            store.finish_offload.assert_not_called()
    store.finish_offload.assert_called_once_with(offload_keys, success)
    assert not scheduler.has_pending_push_work()


def test_store_worker_client_packs_batches_and_polls_tuple_completions():
    import numpy as np

    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreWorkerClient,
        TransferBatch,
        _store_config,
    )

    assert _store_config({"store_config": {"store_pipeline": "Cache"}}) == {
        "store_pipeline": "Cache"
    }
    assert _store_config({"store_pipeline": "Cache|Posix", "chunk_size": None}) == {
        "store_pipeline": "Cache|Posix"
    }

    client = object.__new__(StoreWorkerClient)
    client._proxy = NS(UcmError=RuntimeError)
    client._worker = Mock()
    client._tasks = {}
    client._sub_job_ids = count(2, 2)
    keys = (b"a" * 16, b"b" * 16)
    job = PreparedJob(1, keys)
    batch0 = TransferBatch(
        ucm_keys=keys,
        device_ptrs=np.asarray([[10, 20], [30, 40]], dtype=np.uint64),
        byte_sizes=np.asarray([[64, 64], [64, 64]], dtype=np.uint64),
        store_offsets=np.asarray([[0, 64], [0, 64]], dtype=np.uint64),
    )
    batch1 = TransferBatch(
        ucm_keys=keys,
        device_ptrs=np.asarray([[100], [500]], dtype=np.uint64),
        byte_sizes=np.asarray([[32], [32]], dtype=np.uint64),
        store_offsets=np.asarray([[128], [128]], dtype=np.uint64),
    )

    task = client.load(job, (batch0, batch1), is_layerwise=True, prerequisite_handle=7)
    assert task.io_job_id == 2
    args, kwargs = client._worker.load.call_args
    assert args[0] == 2
    assert args[1] == b"".join(keys)
    np.testing.assert_array_equal(args[2], [[10, 20, 100], [30, 40, 500]])
    np.testing.assert_array_equal(args[3], [[64, 64, 32], [64, 64, 32]])
    np.testing.assert_array_equal(args[4], [[0, 64, 128], [0, 64, 128]])
    assert kwargs == {"prerequisite_handle": 7}

    # Replicated dump shards can submit a strict subset of PreparedJob.ucm_keys.
    subset_batch = TransferBatch(
        ucm_keys=(keys[1],),
        device_ptrs=np.asarray([[30, 40]], dtype=np.uint64),
        byte_sizes=np.asarray([[64, 64]], dtype=np.uint64),
        store_offsets=np.asarray([[0, 64]], dtype=np.uint64),
    )
    dump_task = client.dump(job, (subset_batch,), is_layerwise=False)
    assert dump_task.io_job_id == 1
    d_args, d_kwargs = client._worker.dump.call_args
    assert d_args[0] == 1
    assert d_args[1] == keys[1]
    np.testing.assert_array_equal(d_args[2], [[30, 40]])
    np.testing.assert_array_equal(d_args[3], [[64, 64]])
    np.testing.assert_array_equal(d_args[4], [[0, 64]])
    assert d_kwargs == {"prerequisite_handle": 0}

    client._worker.get_finished.return_value = [(2, True), (1, True)]
    client.poll_finished()
    assert task.success is True and dump_task.success is True and not client._tasks


@pytest.mark.parametrize(
    ("code_name", "message", "terminal"),
    [
        (None, None, True),
        ("General", "General (-1): IO failure", True),
        ("InvalidParam", "InvalidParam (-50000): unknown job", False),
    ],
)
def test_wait_consumes_a_single_native_job(code_name, message, terminal):
    from ucm.integration.vllm.v2.store_client import (
        StoreWorkerClient,
        TransferTask,
    )

    class ErrorCode:
        General = -1
        InvalidParam = -50000

    class UcmError(RuntimeError):
        def __init__(self, msg: str, code: int) -> None:
            super().__init__(msg)
            self.code = code

    client = object.__new__(StoreWorkerClient)
    client._proxy = NS(UcmError=UcmError, ErrorCode=ErrorCode)
    client._worker = Mock()
    task = TransferTask(1, 2, prerequisite_handle=42)
    client._tasks = {2: task}
    if code_name is None:
        client.wait(task)
        client.wait(task)
    else:
        client._worker.wait.side_effect = UcmError(
            message, getattr(ErrorCode, code_name)
        )
        with pytest.raises(UcmError):
            client.wait(task)
    client._worker.wait.assert_called_once_with(2)
    assert (2 not in client._tasks) is terminal
    assert (task.success is not None) is terminal
    assert task.prerequisite_handle == 42


@pytest.mark.parametrize("layerwise", [False, True])
def test_load_submission_failure_stops_only_the_failed_request(layerwise):
    from ucm.integration.vllm.v2.connector_worker import UCMConnectorWorker
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.store_client import PreparedJob, StoreIOError

    worker = object.__new__(UCMConnectorWorker)
    worker.use_layerwise = layerwise
    worker._device = None
    worker.layout = NS(layer_ids=(0, 1, 2))
    worker._layer_load_tasks = {}
    worker._completion_metadata = NS(failed_load_request_ids=set())
    worker._invalid_vllm_block_ids = set()
    worker._build_transfer_batches = Mock(return_value=(object(),))
    worker._store_worker = Mock()
    first_task = NS(prerequisite_handle=0)
    worker._store_worker.load.side_effect = [
        first_task,
        StoreIOError("rejected"),
        NS(prerequisite_handle=0),
        object(),
        object(),
    ]

    def plan(job_id):
        return NS(
            prepared_job=PreparedJob(job_id, ()),
            group_ids=(),
            vllm_block_ids_by_group=(),
            state_checkpoint_block_ids_by_group=(),
        )

    first = RequestMetadata("r1", load_plans=(plan(1), plan(3), plan(5)))
    second = RequestMetadata("r2", load_plans=(plan(7),))
    metadata = UCMConnectorMetadata(requests={"r1": first, "r2": second})
    worker.start_load_kv(metadata, None)

    submitted = [c.args[0].job_id for c in worker._store_worker.load.call_args_list]
    if layerwise:
        # Failure at layer 1 skips both the last layer and subsequent plans.
        assert submitted == [1, 1, 7, 7, 7]
        assert worker._step_failed_loads() == {"r1"}
        assert worker._layer_load_tasks[0][0] == (first, first_task)
    else:
        assert submitted == [1, 3, 7]
        assert worker._step_failed_loads() == {"r1"}
        assert worker._store_worker.wait.call_count == 2
        assert not worker._layer_load_tasks


@pytest.mark.parametrize("layerwise", [True, False])
def test_sync_prepare_failure_reports_all_loaded_groups_without_group_zero(layerwise):
    from ucm.integration.vllm.v2.connector_worker import UCMConnectorWorker
    from ucm.integration.vllm.v2.protocol import (
        RequestMetadata,
        UCMConnectorMetadata,
        UCMWorkerMetadata,
    )

    worker = object.__new__(UCMConnectorWorker)
    worker.use_layerwise = layerwise
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._completion_metadata = UCMWorkerMetadata()
    worker._invalid_vllm_block_ids = set()

    attention = NS(
        group_ids=(1,),
        vllm_block_ids_by_group=((0, 10, 11),),
        state_checkpoint_block_ids_by_group=(),
    )
    state = NS(
        group_ids=(2, 4),
        vllm_block_ids_by_group=((20,), (40,)),
        state_checkpoint_block_ids_by_group=((21,), (41,)),
    )
    request = RequestMetadata(
        "r", load_plans=(attention, state), prepare_load_failed=True
    )
    worker.begin_step(UCMConnectorMetadata(requests={"r": request}))

    assert worker.get_block_ids_with_load_errors() == {10, 11, 20, 21, 40, 41}


def test_defer_finalize_keeps_load_failure_guard_and_pending_put_work():
    from ucm.integration.vllm.v2.connector_scheduler import (
        JobOperation,
        PendingJob,
        UCMConnectorScheduler,
    )
    from ucm.integration.vllm.v2.connector_worker import (
        JobResult,
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreIOError,
        TransferTask,
    )

    rank = ParallelRank()
    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = rank
    worker.use_layerwise = True
    worker.layout = NS(layer_ids=(0, 1), layer_id_by_name={"layer.0": 0, "layer.1": 1})
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._layer_load_tasks = {}
    worker._step_dumps = {}
    worker._async_dumps = {}
    worker._completion_metadata = UCMWorkerMetadata()
    worker._invalid_vllm_block_ids = set()
    worker._device = None
    worker._store_worker = Mock()
    worker._submit_dump = Mock()
    worker._build_transfer_batches = Mock(return_value=(object(),))

    load_job = PreparedJob(1, (b"k" * 16,))
    dump_job = PreparedJob(3, (b"d" * 16,))
    load_plan = NS(
        prepared_job=load_job,
        group_ids=(0,),
        vllm_block_ids_by_group=((7,),),
        state_checkpoint_block_ids_by_group=(),
    )
    dump_plan = NS(prepared_job=dump_job)
    request = RequestMetadata("r", load_plans=(load_plan,), dump_plans=(dump_plan,))
    metadata = UCMConnectorMetadata(requests={"r": request})

    draft_task = TransferTask(1, 2)

    def fail_wait(task):
        task.success = False
        raise StoreIOError("draft load failed")

    worker._store_worker.wait.side_effect = fail_wait

    # Step 1: target forward finishes, then finish_forward drains draft load
    # before post_forward(defer_finalize=True) drains worker metadata.
    worker.begin_step(metadata)
    worker._layer_load_tasks[1] = [(request, draft_task)]
    worker.finish_forward(metadata)
    step1_meta = worker.build_connector_worker_meta()
    assert step1_meta.failed_load_request_ids == {"r"}
    assert step1_meta.job_results == {JobResult(1, rank, False)}
    assert worker.get_block_ids_with_load_errors() == {7}

    # finalize_step runs wait_for_save after post_forward cleared _completion_metadata.
    # It must still skip dumping dirty KV and buffer dump failure for the next step.
    worker.wait_for_save(metadata)
    worker._submit_dump.assert_not_called()
    step2_meta = worker.build_connector_worker_meta()
    assert step2_meta.failed_load_request_ids == set()
    assert step2_meta.job_results == {JobResult(3, rank, False)}

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler._has_unscheduled_offload = False
    scheduler._request_states = {}
    scheduler._pending_jobs = {3: PendingJob("r", JobOperation.DUMP, dump_job)}
    assert scheduler.has_pending_push_work()
    scheduler._pending_jobs.clear()
    assert not scheduler.has_pending_push_work()


def test_unregister_kv_caches_drains_inflight_device_tasks():
    from ucm.integration.vllm.v2.connector_worker import (
        AsyncDump,
        UCMConnectorWorker,
    )
    from ucm.integration.vllm.v2.store_client import StoreIOError, TransferTask

    worker = object.__new__(UCMConnectorWorker)
    worker._device = None
    worker._layer_load_tasks = {}
    dump_task = TransferTask(5, None)
    worker._step_dumps = {}
    worker._async_dumps = {5: AsyncDump(tasks=[dump_task])}
    ok_task = TransferTask(1, None)
    failed_task = TransferTask(3, None)
    worker._layer_load_tasks[0] = [(NS(), ok_task), (NS(), failed_task)]
    worker._store_worker = Mock()

    def wait(task):
        if task is failed_task:
            task.success = False
            raise StoreIOError("io failed")
        task.success = True

    worker._store_worker.wait.side_effect = wait
    worker.unregister_kv_caches()
    assert worker._store_worker.wait.call_args_list == [
        call(ok_task),
        call(failed_task),
        call(dump_task),
    ]
    assert dump_task.success is True
    assert ok_task.success is True and failed_task.success is False


@pytest.mark.parametrize("success", [True, False])
def test_async_dump_pins_blocks_until_all_ranks_complete(success):
    import numpy as np

    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
        UCMDispatchPlan,
    )
    from ucm.integration.vllm.v2.connector_worker import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import StoreIOError

    class FakeBlock:
        def __init__(self, block_id: int, ref_cnt: int = 0) -> None:
            self.block_id = block_id
            self.ref_cnt = ref_cnt
            self.is_null = block_id == 0

    class FakeBlockPool:
        def __init__(self, num_blocks: int) -> None:
            self.blocks = [FakeBlock(i) for i in range(num_blocks)]
            self.touched_ids: list[list[int]] = []
            self.freed_ids: list[list[int]] = []

        def touch(self, blocks) -> None:
            ids = []
            for block in blocks:
                assert not block.is_null
                block.ref_cnt += 1
                ids.append(block.block_id)
            self.touched_ids.append(ids)

        def free_blocks(self, blocks) -> None:
            ids = []
            for block in blocks:
                assert not block.is_null and block.ref_cnt > 0
                block.ref_cnt -= 1
                ids.append(block.block_id)
            self.freed_ids.append(ids)

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    store.prepare_dump.side_effect = lambda keys: b"\x01" * len(keys)
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._has_unscheduled_offload = False
    scheduler._job_ids = count(1, 2)
    scheduler._gpu_block_pool = None
    rank0, rank1 = ParallelRank(), ParallelRank(tp_rank=1)
    scheduler._expected_worker_ranks = {rank0, rank1}
    scheduler._request_states = {"r": RequestState(NS(request_id="r"))}

    from ucm.integration.vllm.v2.protocol import UCMShardPlan

    scheduler.spec = NS(blocks_per_chunk=(4, 1))
    plan = UCMDispatchPlan(
        restore_policy=RestorePolicy.FA,
        shard_plans=(
            UCMShardPlan(0, 0, 0, (b"a" * 16,)),
            UCMShardPlan(1, 0, 0, (b"b" * 16,)),
        ),
        token_starts=np.array([0], dtype=np.uint64),
        vllm_block_ids_by_group=(
            np.array([0, 2, 5, 2], dtype=np.uint64),
            np.array([9], dtype=np.uint64),
        ),
        group_ids=(0, 1),
    )

    with pytest.raises(RuntimeError, match="GPU block pool"):
        scheduler._prepare_dump_plan("r", plan)
    store.prepare_dump.assert_not_called()

    pool = FakeBlockPool(12)
    for bid in (2, 5, 9):
        pool.blocks[bid].ref_cnt = 1
    scheduler.bind_gpu_block_pool(pool)

    # A failed PrepareDump must not pin any GPU blocks.
    store.prepare_dump.side_effect = [StoreIOError("full"), b"\x01\x01"]
    assert scheduler._prepare_dump_plan("r", plan) is None
    assert not pool.touched_ids
    assert not scheduler.has_pending_block_frees()

    prepared_plan = scheduler._prepare_dump_plan("r", plan)
    assert prepared_plan is not None
    prepared = prepared_plan.prepared_job
    assert prepared is not None
    assert pool.touched_ids == [[2, 5, 9]]
    assert [pool.blocks[bid].ref_cnt for bid in (2, 5, 9)] == [2, 2, 2]
    # Blocks are still held by the live request, so completion would not free them.
    assert not scheduler.has_pending_block_frees()

    # Once the request finishes and releases its own refs, our pin holds them alive.
    scheduler.request_finished("r")
    pool.free_blocks([pool.blocks[bid] for bid in (9, 5, 2)])
    assert [pool.blocks[bid].ref_cnt for bid in (2, 5, 9)] == [1, 1, 1]
    assert scheduler.has_pending_block_frees()
    assert scheduler.has_pending_push_work()

    def report(rank, ok):
        scheduler.update_connector_output(
            NS(
                kv_connector_worker_meta=UCMWorkerMetadata(
                    job_results={JobResult(prepared.job_id, rank, ok)}
                )
            )
        )

    report(rank0, success)
    assert len(pool.freed_ids) == 1  # Only the request's own release so far.
    assert scheduler.has_pending_block_frees()

    report(rank1, True)
    store.finish_dump.assert_called_once_with(plan.all_ucm_keys, success)
    # Tail-first release order after all ranks report terminal IO.
    assert pool.freed_ids[-1] == [9, 5, 2]
    assert [pool.blocks[bid].ref_cnt for bid in (2, 5, 9)] == [0, 0, 0]
    assert not scheduler.has_pending_block_frees()
    assert not scheduler._request_states


def test_async_layerwise_dump_survives_defer_finalize_and_drains_partial_submit():
    from contextlib import nullcontext

    from ucm.integration.vllm.v2.connector_worker import (
        JobResult,
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreIOError,
        TransferTask,
    )

    rank = ParallelRank()
    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = rank
    worker.use_layerwise = False
    worker.layout = NS(
        layer_ids=(0, 1),
        layer_id_by_name={"layer.0": 0, "layer.1": 1},
        block_first_layout=False,
    )
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._layer_load_tasks = {}
    worker._prefetch_offload_tasks = {}
    worker._step_dumps = {}
    worker._async_dumps = {}
    worker._completion_metadata = UCMWorkerMetadata()
    worker._device = Mock()
    worker._device.shared_event_scope = nullcontext
    worker._device.acquire_event_handle = Mock(side_effect=[11, 22, 33, 44])
    worker._store_worker = Mock()
    worker._build_transfer_batches = Mock(return_value=(object(),))

    # Case 1: layer 0 completes before defer_finalize's wait_for_save submits layer 1.
    task0 = TransferTask(1, 2, prerequisite_handle=11)
    task1 = TransferTask(1, 4, prerequisite_handle=22)
    worker._store_worker.dump.side_effect = [task0, task1]
    job = PreparedJob(1, (b"k" * 16,))
    metadata = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", dump_plans=(NS(prepared_job=job),))}
    )
    worker.begin_step(metadata)
    worker.save_kv_layer(metadata, "layer.0", None, None)
    task0.success = True
    # post_forward(defer_finalize=True) polls before wait_for_save runs.
    worker.poll_finished()
    assert worker.build_connector_worker_meta() is None
    assert 1 in worker._step_dumps and 1 not in worker._async_dumps

    # finalize_step runs wait_for_save, catching up layer 1 and moving to _async_dumps.
    worker.wait_for_save(metadata)
    assert not worker._step_dumps
    assert set(worker._async_dumps) == {1}
    worker.poll_finished()
    assert worker.build_connector_worker_meta() is None

    task1.success = True
    worker.poll_finished()
    assert not worker._async_dumps
    assert worker._device.release_event_handle.call_args_list == [call(11), call(22)]
    assert worker.build_connector_worker_meta().job_results == {
        JobResult(1, rank, True)
    }

    # Case 2: layer 0 accepted, layer 1 submit rejected -> wait for task0 before failing.
    task2 = TransferTask(3, 6, prerequisite_handle=33)
    worker._store_worker.dump.side_effect = [task2, StoreIOError("rejected")]
    job2 = PreparedJob(3, (b"m" * 16,))
    metadata2 = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", dump_plans=(NS(prepared_job=job2),))}
    )
    worker.begin_step(metadata2)
    worker.save_kv_layer(metadata2, "layer.0", None, None)
    worker.wait_for_save(metadata2)
    # Event 44 was released immediately on rejected submit; 33 stays until task2 ends.
    assert worker._device.release_event_handle.call_args_list[-1] == call(44)
    worker.poll_finished()
    assert worker.build_connector_worker_meta() is None

    task2.success = True
    worker.poll_finished()
    assert not worker._async_dumps
    assert worker._device.release_event_handle.call_args_list[-1] == call(33)
    assert worker.build_connector_worker_meta().job_results == {
        JobResult(3, rank, False)
    }


def test_mixed_replica_dump_groups_split_into_distinct_sub_jobs():
    import numpy as np

    from ucm.integration.vllm.v2.connector_worker import (
        JobResult,
        UCMConnectorWorker,
        UCMWorkerMetadata,
    )
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreWorkerClient,
        TransferBatch,
    )

    client = object.__new__(StoreWorkerClient)
    client._proxy = NS(UcmError=RuntimeError)
    client._worker = Mock()
    client._tasks = {}
    client._sub_job_ids = count(2, 2)

    rank = ParallelRank(tp_rank=1, pp_rank=1, pcp_rank=0)
    worker = object.__new__(UCMConnectorWorker)
    worker._parallel_rank = rank
    worker.use_layerwise = False
    worker._device = None
    worker._store_worker = client
    worker._dump_submitted_layer_ids = set()
    worker._failed_dump_jobs = set()
    worker._layer_load_tasks = {}
    worker._prefetch_offload_tasks = {}
    worker._step_dumps = {}
    worker._async_dumps = {}
    worker._completion_metadata = UCMWorkerMetadata()

    keys = (b"a" * 16, b"b" * 16)
    job = PreparedJob(1, keys)
    batch_g0 = TransferBatch(
        ucm_keys=(keys[0],),
        device_ptrs=np.asarray([[100]], dtype=np.uint64),
        byte_sizes=np.asarray([[64]], dtype=np.uint64),
        store_offsets=np.asarray([[0]], dtype=np.uint64),
    )
    batch_g1 = TransferBatch(
        ucm_keys=(keys[1],),
        device_ptrs=np.asarray([[200]], dtype=np.uint64),
        byte_sizes=np.asarray([[32]], dtype=np.uint64),
        store_offsets=np.asarray([[64]], dtype=np.uint64),
    )
    worker._build_transfer_batches = Mock(return_value=(batch_g0, batch_g1))
    metadata = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", dump_plans=(NS(prepared_job=job),))}
    )

    worker.begin_step(metadata)
    worker.wait_for_save(metadata)
    assert client._worker.dump.call_count == 2
    sub_ids = [c.args[0] for c in client._worker.dump.call_args_list]
    assert sub_ids == [2, 4]
    assert [c.args[1] for c in client._worker.dump.call_args_list] == [keys[0], keys[1]]
    assert set(worker._async_dumps) == {1}

    client._worker.get_finished.return_value = [(2, True), (4, True)]
    worker.poll_finished()
    assert not worker._async_dumps
    assert worker.build_connector_worker_meta().job_results == {
        JobResult(1, rank, True)
    }


def test_connector_always_loads_synchronously():
    from ucm.integration.vllm.v2.ucm_connector import UCMConnector

    connector = object.__new__(UCMConnector)
    assert connector.may_load_async(NS(skip_reading_external_kv=False)) is False


@pytest.fixture
def hybrid_cache():
    import torch
    from vllm.v1 import kv_cache_interface as kvi
    from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups

    from ucm.integration.vllm.v2.kv_cache_spec import parse_kv_cache_config

    owner, alias = "model.layers.0.attn", "model.layers.1.attn"
    window, replay = "model.layers.2.attn", "model.layers.3.attn"
    attention = dict(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    mla = kvi.MLAAttentionSpec(**attention, tokens_per_state=2)
    state = dict(block_size=64, shapes=((16,),), dtypes=(torch.float32,))

    if hasattr(kvi, "KVCacheGroup"):
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
            SlidingWindowManager,
        )

        full = FullAttentionManager.config()
        checkpoint = MambaManager.config(enable_prefix_caching=True)
        # One physical spec can be shared by distinct manager policies.
        groups = [
            kvi.KVCacheGroup({owner: mla}, full, 16, dcp_sharded=True),
            kvi.KVCacheGroup(
                {replay: mla},
                SlidingWindowManager.config(sliding_window=32, bounded_replay=True),
                16,
                dcp_sharded=True,
            ),
            kvi.KVCacheGroup(
                {window: mla},
                SlidingWindowManager.config(sliding_window=20),
                16,
                dcp_sharded=True,
            ),
            kvi.KVCacheGroup(
                {}, checkpoint, 64, unprojected_specs=(kvi.MambaSpec(**state),)
            ),
            kvi.KVCacheGroup(
                {"model.layers.4.state": kvi.MambaSpec(**state, tp_replicated=True)},
                checkpoint,
                64,
            ),
        ]
    else:
        sharded = kvi.MambaSpec(**state, mamba_cache_mode="align")
        replicated = kvi.MambaSpec(
            **state, mamba_cache_mode="align", tp_replicated=True
        )
        # An empty PP group still carries the remote stage's specs.
        remote = kvi.UniformTypeKVCacheSpecs(
            block_size=64, kv_cache_specs={"model.layers.5.state": sharded}
        )
        groups = [
            kvi.KVCacheGroupSpec(
                [owner],
                kvi.UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={owner: mla}),
            ),
            kvi.KVCacheGroupSpec(
                [replay],
                kvi.SlidingWindowMLASpec(
                    **attention, sliding_window=32, bounded_replay=True
                ),
            ),
            kvi.KVCacheGroupSpec(
                [window], kvi.SlidingWindowMLASpec(**attention, sliding_window=20)
            ),
            kvi.KVCacheGroupSpec([], remote),
            kvi.KVCacheGroupSpec(["model.layers.4.state"], replicated),
        ]

    add_kv_sharing_layers_to_kv_cache_groups({alias: owner}, groups)
    config = kvi.KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups
    )
    spec = parse_kv_cache_config(
        config,
        scheduler_block_size=64,
        hf_text_config=None,
        device_type="cpu",
        dcp_size=2,
    )
    return config, spec


def test_hybrid_group_policies(hybrid_cache):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    _, spec = hybrid_cache
    assert [g.restore_policy for g in spec.groups] == [
        RestorePolicy.FA,
        None,
        RestorePolicy.WA,
        RestorePolicy.STATE,
        RestorePolicy.STATE,
    ]
    assert spec.groups[2].tail_tokens == 20
    assert spec.blocks_per_chunk == (2, 0, 1, 1, 1)


def test_ascend_pcp_mamba_sharding_and_shared_layer_filtering(hybrid_cache):
    from ucm.integration.vllm.v2.engine_compat import (
        resolve_state_shard_ranks,
        shared_kv_cache_layers,
    )
    from ucm.integration.vllm.v2.kv_cache_spec import parse_layer_specs
    from ucm.integration.vllm.v2.runtime import ParallelTopology

    config, spec = hybrid_cache
    owner, alias = "model.layers.0.attn", "model.layers.1.attn"
    assert resolve_state_shard_ranks(
        config, spec, ParallelTopology(tp_size=2, pcp_size=2), device_type="npu"
    ) == {3: (0, 2, 1, 3)}

    context = {
        owner: NS(kv_sharing_target_layer_name=None),
        alias: NS(kv_sharing_target_layer_name=owner),
    }
    shared = shared_kv_cache_layers(
        NS(compilation_config=NS(static_forward_context=context))
    )
    assert shared == frozenset({alias})
    layers = parse_layer_specs(
        spec, config, num_hidden_layers=6, shared_layer_names=shared
    )
    assert list(layers) == [0, 2, 4]
    assert [layer.layer_name for layer in layers[0]] == [owner]
    assert layers[0][0].storage_block_size == 8


def test_request_hasher_lookahead_tokens(monkeypatch):
    from ucm.integration.vllm import request_hasher
    from ucm.integration.vllm.request_hasher import RequestHasher, RequestHashError

    hasher = RequestHasher("lookahead-test")
    no_lookahead = hasher.make_request_block_hasher(4)
    lookahead_1 = hasher.make_request_block_hasher(4, num_hash_lookahead_tokens=1)
    lookahead_2 = hasher.make_request_block_hasher(4, num_hash_lookahead_tokens=2)

    def make_req(token_ids, **extra):
        return NS(
            all_token_ids=token_ids,
            mm_features=None,
            lora_request=None,
            cache_salt=None,
            prompt_embeds=None,
            **extra,
        )

    req_a = make_req([1, 2, 3, 4, 5, 6, 7, 8])
    req_b = make_req([1, 2, 3, 4, 99, 6, 7, 8])
    req_c = make_req([1, 2, 3, 4, 5, 99, 7, 8, 9])

    # L=0 hashes every complete block; L=1 omits the trailing block without a lookahead token.
    assert len(no_lookahead(req_a)) == 2
    assert len(lookahead_1(req_a)) == 1
    assert len(lookahead_1(req_c)) == 2
    assert lookahead_1(req_a)[0] != lookahead_1(req_b)[0]
    assert lookahead_1(req_a)[0] == lookahead_1(req_c)[0]
    assert lookahead_2(req_a)[0] != lookahead_2(req_c)[0]

    # Verify lookahead extra-key hook receives (start, end, end + L, curr_mm_idx).
    calls = []

    def fake_lookahead_extra(request, start, end, hash_end, mm_idx):
        calls.append((start, end, hash_end, mm_idx))
        return ("mm", start, hash_end), mm_idx + 1

    monkeypatch.setattr(
        request_hasher, "generate_lookahead_block_hash_extra_keys", fake_lookahead_extra
    )
    assert len(lookahead_1(req_c)) == 2
    assert calls == [(0, 4, 5, 0), (4, 8, 9, 1)]

    # Missing vLLM lookahead extra-key helper fails fast on MM requests.
    monkeypatch.setattr(
        request_hasher, "generate_lookahead_block_hash_extra_keys", None
    )
    with pytest.raises(RequestHashError):
        lookahead_1(NS(all_token_ids=[1, 2, 3, 4, 5], mm_features=[NS()]))


def test_connector_supports_lookahead_and_runtime_fingerprint(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core import kv_cache_utils

    from ucm.integration.vllm.v2 import runtime, ucm_connector

    assert ucm_connector.UCMConnector.supports_lookahead_block_hashes(NS()) is True

    monkeypatch.setattr(runtime, "_load_launch_config", lambda _: {})
    monkeypatch.setattr(runtime, "_dump_raw_kv_cache_config", Mock())
    monkeypatch.setattr(
        kv_cache_utils, "resolve_kv_cache_block_sizes", lambda *_: (128, 128)
    )
    monkeypatch.setattr(
        runtime.ParallelTopology,
        "from_config",
        Mock(return_value=runtime.ParallelTopology()),
    )
    monkeypatch.setattr(
        runtime,
        "parse_kv_cache_config",
        Mock(return_value=NS(chunk_size=128, groups=())),
    )
    monkeypatch.setattr("vllm.envs.VLLM_KV_CACHE_LAYOUT", "LBHNC")

    def make_config(num_hash_lookahead_tokens):
        return NS(
            device_config=NS(device_type="cuda"),
            model_config=NS(
                hf_text_config=NS(to_dict=lambda: {}),
                hf_config=NS(model_type="qwen3"),
                dtype="float16",
                model="qwen3",
                revision=None,
                code_revision=None,
            ),
            speculative_config=NS(
                method="eagle",
                num_speculative_tokens=1,
                use_eagle_block_drop=lambda: True,
            ),
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            additional_config={},
            cache_config=NS(
                cache_dtype="auto",
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="auto",
            ),
            kv_transfer_config=NS(engine_id="test"),
        )

    lookahead_ctx = runtime.UCMRuntimeContext.from_vllm_config(
        make_config(1), KVConnectorRole.SCHEDULER, NS(kv_cache_layout="LBHNC")
    )
    fallback_ctx = runtime.UCMRuntimeContext.from_vllm_config(
        make_config(0), KVConnectorRole.SCHEDULER, NS(kv_cache_layout="LBHNC")
    )

    assert lookahead_ctx.num_hash_lookahead_tokens == 1
    assert lookahead_ctx.drop_eagle_block is False
    assert fallback_ctx.num_hash_lookahead_tokens == 0
    assert fallback_ctx.drop_eagle_block is True
    assert lookahead_ctx.fingerprint != fallback_ctx.fingerprint

    # 0.35 has zero-lookahead drafts but no EAGLE block-drop API.
    config = make_config(0)
    config.speculative_config = NS(method="dspark", num_speculative_tokens=1)
    context = runtime.UCMRuntimeContext.from_vllm_config(
        config, KVConnectorRole.SCHEDULER, NS(kv_cache_layout="LBHNC")
    )
    assert not context.drop_eagle_block


def test_scheduler_lookahead_bounds_lookup_dump_and_eagle_drop_fallback():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        RestorePolicy,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.runtime import ParallelTopology, UCMRuntimeContext

    spec = UCMKVCacheSpec(
        groups=(
            UCMKVCacheGroupSpec(0, 128, frozenset({KVCacheSpecKind.FULL_ATTENTION})),
            UCMKVCacheGroupSpec(1, 128, frozenset({KVCacheSpecKind.MAMBA})),
        ),
        chunk_size=128,
        device_type="cuda",
    )
    ctx = UCMRuntimeContext(
        role=KVConnectorRole.SCHEDULER,
        device_type="cuda",
        engine_id="test",
        worker_rank=None,
        rank=None,
        parallel_topology=ParallelTopology(),
        launch_config={},
        use_prefetch=True,
        use_layerwise=False,
        spec=spec,
        fingerprint="fp-lookahead",
        num_hash_lookahead_tokens=1,
        drop_eagle_block=False,
    )
    scheduler = UCMConnectorScheduler(ctx)
    scheduler.shards_by_group = {0: ((0, 0),), 1: ((0, 0),)}
    scheduler.shards_by_policy = {
        RestorePolicy.FA: ((0, 0, 0),),
        RestorePolicy.STATE: ((1, 0, 0),),
    }
    scheduler._store_scheduler = Mock()
    scheduler._store_scheduler.lookup_on_prefix.return_value = (0, False)
    scheduler._store_scheduler.lookup_on_reverse.return_value = (0, False)
    scheduler._store_scheduler.prepare_dump.side_effect = lambda keys: b"\x01" * len(
        keys
    )
    pool = NS(blocks=[NS(ref_cnt=1) for _ in range(32)], touch=Mock())
    scheduler.bind_gpu_block_pool(pool)

    # Exact-multiple prompt (256 tokens) has only 1 lookahead-hashable chunk [0:128).
    request = NS(
        request_id="req-1",
        num_preemptions=0,
        all_token_ids=list(range(256)),
        mm_features=None,
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
        skip_reading_external_kv=False,
        num_computed_tokens=0,
    )
    scheduler.on_new_request(request)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (128, False)
    state = scheduler._request_states["req-1"]
    assert len(state.chunk_hashes) == 1

    # Dump planning for a full 256-token prefill must clamp to the 1 hashable chunk
    # for both FA and State offloads (skipping un-hashable boundary 256).
    meta = scheduler._build_request_plan(
        "req-1",
        state,
        block_tables=([1, 2], [3, 4]),
        scheduled_tokens=256,
        state_offloads=[(1, 3, 128), (1, 4, 256)],
    )
    assert [p.restore_policy for p in meta.dump_plans] == [
        RestorePolicy.FA,
        RestorePolicy.STATE,
    ]
    assert len(meta.dump_plans[0].all_ucm_keys) == 1
    assert list(meta.dump_plans[0].token_starts) == [0]
    assert len(meta.dump_plans[1].all_ucm_keys) == 1
    assert list(meta.dump_plans[1].token_starts) == [0]

    # Fallback when disable_lookahead_block_hashes=True: drop 1 trailing chunk.
    fallback_ctx = replace(
        ctx, fingerprint="fp-drop", num_hash_lookahead_tokens=0, drop_eagle_block=True
    )
    fallback_sched = UCMConnectorScheduler(fallback_ctx)
    fallback_sched.shards_by_policy = scheduler.shards_by_policy
    fallback_sched._store_scheduler = Mock()
    fallback_sched._store_scheduler.lookup_on_prefix.return_value = (2, False)
    fallback_sched._store_scheduler.lookup_on_reverse.return_value = (1, False)
    hashes = tuple(bytes([i]) * 16 for i in range(4))
    assert fallback_sched._lookup_hit_tokens(hashes, 513, 0) == (256, ())
    # State lookup saw only the 2 chunks left after dropping chunk 2.
    assert len(fallback_sched._store_scheduler.lookup_on_reverse.call_args.args[0]) == 2


@pytest.mark.parametrize(
    "backends, expected_paths",
    [
        ("/mnt/test", ["/mnt/test"]),
        ("/mnt/a:/mnt/b", ["/mnt/a", "/mnt/b"]),
        (["/mnt/a", "/mnt/b"], ["/mnt/a", "/mnt/b"]),
    ],
)
def test_parse_launch_config_storage_backends(backends, expected_paths):
    from ucm.integration.vllm.v2.runtime import (
        UCM_CONNECTOR_V2_NAME,
        _parse_launch_config,
    )

    parsed = _parse_launch_config(
        {
            "use_layerwise": False,
            "ucm_connectors": [
                {
                    "ucm_connector_name": UCM_CONNECTOR_V2_NAME,
                    "ucm_connector_config": {
                        "store_pipeline": "Cache|Posix",
                        "storage_backends": backends,
                        "load_tokens_threshold": 256,
                        "chunk_size": None,
                    },
                }
            ],
        }
    )
    assert parsed["use_layerwise"] is False
    assert parsed["load_tokens_threshold"] == 256
    assert "ucm_connectors" not in parsed
    assert parsed["store_config"] == {
        "store_pipeline": "Cache|Posix",
        "storage_backends": expected_paths,
        "load_tokens_threshold": 256,
    }


def test_parse_launch_config_validates_ucm_connector_v2_name():
    from ucm.integration.vllm.v2.runtime import (
        UCM_CONNECTOR_V2_NAME,
        _parse_launch_config,
    )

    for bad_config in (
        {},
        {"ucm_connectors": []},
        {"ucm_connectors": [{"ucm_connector_name": "UcmPipelineStore"}]},
        {
            "ucm_connectors": [
                {
                    "ucm_connector_name": "UcmPipelineStore",
                    "ucm_connector_config": {"store_pipeline": "Cache"},
                }
            ]
        },
        {
            "ucm_connectors": [
                {
                    "ucm_connector_name": UCM_CONNECTOR_V2_NAME,
                    "ucm_connector_config": None,
                }
            ]
        },
    ):
        with pytest.raises(ValueError):
            _parse_launch_config(bad_config)


def test_update_state_after_alloc_logs_request_hit_once_per_cycle(caplog):
    import logging

    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
    )

    scheduler = object.__new__(UCMConnectorScheduler)
    request = NS(request_id="req-hit", num_preemptions=0)
    state = RequestState(request, num_preemptions=0, num_tokens=512, hbm_hit_tokens=128)
    scheduler._request_states = {"req-hit": state}

    with caplog.at_level(logging.INFO):
        scheduler.update_state_after_alloc(request, 256)
        scheduler.update_state_after_alloc(request, 0)

    hit_logs = [
        record.getMessage()
        for record in caplog.records
        if "UCM request req-hit matched:" in record.getMessage()
    ]
    assert len(hit_logs) == 1
    assert "total_tokens=512" in hit_logs[0]
    assert "hbm_hit_tokens=128" in hit_logs[0]
    assert "external_hit_tokens=256" in hit_logs[0]


def test_prepare_dump_acceptance_mask_filters_plan_pins_and_finish_keys(monkeypatch):
    import numpy as np

    from ucm.integration.vllm.v2.connector_scheduler import (
        RequestState,
        UCMConnectorScheduler,
        UCMDispatchPlan,
        _dump_plan_block_ids,
        _filter_dump_plan,
    )
    from ucm.integration.vllm.v2.connector_worker import JobResult
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import ParallelRank

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(use_prefetch=True, num_hash_lookahead_tokens=0)
    store = scheduler._store_scheduler = Mock()
    scheduler._pending_jobs = {}
    scheduler._undispatched_prefetch_jobs = {}
    scheduler._has_unscheduled_offload = False
    scheduler._job_ids = count(1, 2)
    scheduler._expected_worker_ranks = {ParallelRank(), ParallelRank(1)}
    state = RequestState(
        NS(request_id="r", num_computed_tokens=0), num_preemptions=0, num_tokens=384
    )
    scheduler._request_states = {"r": state}
    blocks = [NS(block_id=i) for i in range(13)]
    pinned, freed = [], []
    scheduler.bind_gpu_block_pool(
        NS(blocks=blocks, touch=pinned.extend, free_blocks=freed.extend)
    )

    from ucm.integration.vllm.v2.group_layout import GroupLayoutMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.protocol import (
        RequestMetadata,
        UCMConnectorMetadata,
        UCMShardPlan,
    )
    from ucm.integration.vllm.v2.runtime import ParallelTopology

    groups = tuple(
        UCMKVCacheGroupSpec(i, b, frozenset({KVCacheSpecKind.FULL_ATTENTION}))
        for i, b in enumerate((64, 128))
    )
    scheduler.spec = UCMKVCacheSpec(groups, 128, "cpu")
    k0, k1, k2 = b"0" * 16, b"1" * 16, b"2" * 16
    plan = UCMDispatchPlan(
        restore_policy=RestorePolicy.FA,
        shard_plans=(
            UCMShardPlan(0, 0, 0, (b"x" * 16, b"y" * 16, b"z" * 16)),
            UCMShardPlan(0, 1, 0, (k0, k1, k2)),
            UCMShardPlan(1, 0, 0, (b"a" * 16, b"b" * 16, b"c" * 16)),
        ),
        token_starts=np.array([0, 128, 256], dtype=np.uint64),
        vllm_block_ids_by_group=(
            np.array([1, 2, 3, 4, 5, 6], dtype=np.uint64),
            np.array([10, 11, 12], dtype=np.uint64),
        ),
        group_ids=(0, 1),
    )

    # The two shards of group 0 select disjoint rows. Neither needs chunk 1.
    mask = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    filtered = _filter_dump_plan(plan, mask)
    assert _dump_plan_block_ids(filtered, scheduler.spec.blocks_per_chunk) == (
        1,
        2,
        5,
        6,
    )

    # All-zero mask drops the dump plan without pinning blocks or tracking a job.
    store.prepare_dump.return_value = bytes(9)
    assert scheduler._prepare_dump_plan("r", plan) is None
    assert not pinned
    assert not scheduler._pending_jobs
    assert state.pending_job_count == 0

    # Partial mask keeps only accepted chunks, pins only their GPU blocks,
    # and passes only mask-1 keys to FinishDump.
    store.prepare_dump.return_value = bytes([0, 0, 0, 0, 1, 0, 0, 0, 0])
    prepared_plan = scheduler._prepare_dump_plan("r", plan)
    assert prepared_plan is not None
    assert prepared_plan.all_ucm_keys == (k1,)
    assert prepared_plan.token_starts is plan.token_starts
    assert prepared_plan.vllm_block_ids_by_group is plan.vllm_block_ids_by_group
    assert prepared_plan.shard_plans[0].chunk_indices.tolist() == [1]
    assert prepared_plan.prepared_job is not None
    assert prepared_plan.prepared_job.ucm_keys == (k1,)
    assert pinned == [blocks[3], blocks[4]]

    meta = UCMConnectorMetadata(
        requests={"r": RequestMetadata("r", dump_plans=(prepared_plan,))}
    )
    for tp in range(2):
        rank = ParallelRank(tp)
        worker = _shard_worker(
            monkeypatch,
            ParallelTopology(tp_size=2),
            rank,
            scheduler.spec,
            {
                0: GroupLayoutMetadata((64,), (64,), True, 2),
                1: GroupLayoutMetadata((64,), (128,), True, 1),
            },
        )
        worker.wait_for_save(meta)
        native = worker._store_worker._worker
        if tp == 0:
            native.dump.assert_not_called()
        else:
            store.finish_dump.assert_not_called()
            assert not freed
            native.dump.assert_called_once()
            assert native.dump.call_args.args[1] == k1
            assert native.dump.call_args.args[2].tolist() == [[3, 4]]
            native.get_finished.return_value = [
                (prepared_plan.prepared_job.job_id, True)
            ]
            worker.poll_finished()
        result = worker.build_connector_worker_meta()
        assert result.job_results == {
            JobResult(prepared_plan.prepared_job.job_id, rank, True)
        }
        scheduler.update_connector_output(NS(kv_connector_worker_meta=result))
    store.finish_dump.assert_called_once_with((k1,), True)
    assert freed == [blocks[4], blocks[3]]
    assert not scheduler._pending_jobs


def test_shard_keys_append_coordinates_without_rehashing():
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    hashes = (bytes(range(16)), bytes(range(1, 17)))
    keys = make_ucm_chunk_ids(hashes, group_id=255, head_shard=16, dcp_shard=7)
    assert keys == tuple(h[:13] + bytes((255, 16, 7)) for h in hashes)
    assert all(len(key) == 16 for key in keys)


def _lookup_scheduler(shards_by_policy):
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler

    scheduler = object.__new__(UCMConnectorScheduler)
    scheduler.context = NS(drop_eagle_block=False)
    scheduler.spec = NS(chunk_size=128)
    scheduler._recompute_tokens = 1
    scheduler.load_threshold_tokens = 0
    scheduler.shards_by_policy = shards_by_policy
    scheduler.groups_by_policy = dict.fromkeys(shards_by_policy)
    scheduler._store_scheduler = Mock()
    scheduler._store_scheduler._proxy = NS(UcmError=RuntimeError)
    return scheduler


@pytest.mark.parametrize("threshold, expected", [(0, 128), (128, 0)])
def test_touch_covers_all_policies_through_shared_prefix_before_load_threshold(
    threshold, expected
):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    fa, wa, state = RestorePolicy
    scheduler = _lookup_scheduler(
        {fa: ((0, 0, 0), (0, 0, 1)), wa: ((1, 0, 0),), state: ((2, 1, 0),)}
    )
    scheduler.context.use_prefetch = False
    scheduler.load_threshold_tokens = threshold
    hashes = tuple(bytes([i]) * 16 for i in range(4))
    scheduler._chunk_hasher = Mock(return_value=hashes)
    scheduler._request_states = {}
    request = NS(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(513),
        skip_reading_external_kv=False,
    )
    scheduler.on_new_request(request)
    store = scheduler._store_scheduler
    # One HBM chunk, three more FA chunks, but only one shared WA/State hit.
    store.lookup_on_prefix.return_value = (5, False)
    store.lookup_on_reverse.side_effect = [(1, False)] + [(0, False)] * 3
    store.touch.side_effect = RuntimeError("hotness unavailable")
    assert scheduler.get_num_new_matched_tokens(request, 128) == (expected, False)
    store.touch.assert_called_once_with(
        scheduler._lookup_keys(hashes[:2], fa)
        + scheduler._lookup_keys(hashes[:2], wa)
        + scheduler._lookup_keys(hashes[:2], state)
    )
    store.prepare_prefetch.assert_not_called()


@pytest.mark.parametrize("skip", [False, True])
def test_touch_complete_hbm_chunks_on_miss_unless_lookup_skipped(skip):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    fa, wa, state = RestorePolicy
    scheduler = _lookup_scheduler(
        {fa: ((0, 0, 0),), wa: ((1, 0, 0),), state: ((2, 0, 0),)}
    )
    scheduler.context.use_prefetch = True
    hashes = (b"a" * 16, b"b" * 16, b"c" * 16)
    scheduler._chunk_hasher = Mock(return_value=hashes)
    scheduler._request_states = {}
    request = NS(
        request_id="r",
        num_preemptions=0,
        all_token_ids=range(385),
        skip_reading_external_kv=skip,
    )
    scheduler.on_new_request(request)
    store = scheduler._store_scheduler
    store.lookup_on_prefix.return_value = (-1, False)
    assert scheduler.get_num_new_matched_tokens(request, 64) == (0, False)
    store.touch.assert_not_called()
    assert scheduler.get_num_new_matched_tokens(request, 320) == (0, False)
    if skip:
        store.lookup_on_prefix.assert_not_called()
        store.touch.assert_not_called()
    else:
        store.touch.assert_called_once_with(
            scheduler._lookup_keys(hashes[:2], fa)
            + scheduler._lookup_keys(hashes[:2], wa)
            + scheduler._lookup_keys(hashes[:2], state)
        )


def test_dcp_prefix_stops_at_first_incomplete_chunk_before_eagle_drop():
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    fa = RestorePolicy.FA
    scheduler = _lookup_scheduler({fa: tuple((0, 0, i) for i in range(4))})
    hashes = tuple(bytes([i]) * 16 for i in range(3))
    keys = tuple(
        make_ucm_chunk_ids((h,), group_id=0, dcp_shard=d)[0]
        for h in hashes
        for d in range(4)
    )
    scheduler._store_scheduler.lookup_on_prefix.return_value = (5, True)
    assert scheduler._lookup_hit_tokens(hashes, 385, 0) == (128, keys[:4])
    scheduler._store_scheduler.lookup_on_prefix.assert_called_once_with(keys)
    scheduler.context.drop_eagle_block = True
    assert scheduler._lookup_hit_tokens(hashes, 385, 0) == (0, ())


def test_boundary_lookup_intersects_shards_and_prefetches_only_shared_boundary():
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    state, wa = RestorePolicy.STATE, RestorePolicy.WA
    scheduler = _lookup_scheduler(
        {state: ((2, 0, 0), (2, 1, 0), (3, 0, 0)), wa: ((4, 0, 0), (4, 1, 0))}
    )
    hashes = tuple(bytes([i]) * 16 for i in range(20))
    keys = scheduler._lookup_keys(hashes, state)
    windows = scheduler._lookup_keys(hashes, wa)
    # State shard 0 hits boundaries 2 and 4, the others hit 2 and 3.
    available = set(
        keys[3:6] + (keys[9], keys[7], keys[8]) + windows[2:4] + windows[6:8]
    )
    lookup = scheduler._store_scheduler.lookup
    lookup.side_effect = lambda batch: (bytes(k in available for k in batch), True)
    assert scheduler._lookup_boundary_end(hashes, state, 4) == (2, True)
    # State now reaches 3, but WA needs 2 or 4. Both must settle on 2.
    available.update(keys[6:9])
    assert scheduler._lookup_hit_tokens(hashes[:4], 513, 0) == (
        256,
        keys[3:6] + windows[2:4],
    )
    lookup.reset_mock()
    available.update(keys[51:54])
    assert scheduler._lookup_boundary_end(hashes, state, 20) == (18, True)
    lookup.assert_called_once_with(keys[36:])
    available.difference_update(keys[51:54])
    assert scheduler._lookup_boundary_end(hashes, state, 20) == (3, True)

    available.clear()
    lookup.reset_mock()
    assert scheduler._lookup_boundary_end(hashes, state, 20) == (0, False)
    assert lookup.call_args_list == [
        call(keys[36:]),
        call(keys[12:36]),
        call(keys[:12]),
    ]


@pytest.mark.parametrize("dcp", [1, 2, 4, 8])
def test_glm53_flash_mtp3_shard_layout(dcp):
    from ucm.integration.vllm.v2.group_layout import GroupLayoutMetadata
    from ucm.integration.vllm.v2.kv_cache_layout import UCMKVCacheLayout
    from ucm.integration.vllm.v2.kv_cache_spec import KVCacheSpecKind as Kind
    from ucm.integration.vllm.v2.kv_cache_spec import (
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank, ParallelTopology

    groups = (
        UCMKVCacheGroupSpec(0, 640, frozenset({Kind.MLA_ATTENTION}), dcp_size=dcp),
        UCMKVCacheGroupSpec(1, 4, frozenset(), is_persistent=False),
        *(
            UCMKVCacheGroupSpec(i, 640, frozenset({Kind.MAMBA}), dcp_sharded=False)
            for i in (2, 3, 4)
        ),
    )
    layout = object.__new__(UCMKVCacheLayout)
    layout.spec = UCMKVCacheSpec(groups, 640 * dcp, "npu")
    metadata = {0: GroupLayoutMetadata((655360, 40960) * 12, (640, 160) * 12, True, 1)}
    for g, layers in enumerate((12, 11, 11), 2):
        metadata[g] = GroupLayoutMetadata((561152,) * layers, (1,) * layers, False, 8)
    layout.group_layouts = {
        g: NS(export_metadata=Mock(return_value=m)) for g, m in metadata.items()
    }
    layout.build_store_layouts(
        ParallelTopology(tp_size=8, dcp_size=dcp), ParallelRank()
    )
    assert layout.cache_block_size == 8355840
    assert layout.shards_by_group[0] == tuple((0, i) for i in range(dcp))
    assert layout.shard_sizes_by_group == {
        0: 8355840,
        2: 561152 * 12,
        3: 561152 * 11,
        4: 561152 * 11,
    }
    for g in (2, 3, 4):
        assert layout.shards_by_group[g] == tuple((i, 0) for i in range(8))


def _shard_worker(monkeypatch, topology, rank, spec, groups):
    """Use the real planner, layout, and packing with synthetic device addresses."""
    import numpy as np

    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.kv_cache_layout import UCMKVCacheLayout
    from ucm.integration.vllm.v2.store_client import StoreWorkerClient

    monkeypatch.setattr(connector_worker, "create_device", lambda: None)
    context = NS(spec=spec, parallel_topology=topology, rank=rank, use_layerwise=False)
    worker = connector_worker.UCMConnectorWorker(context, None, num_hidden_layers=1)
    layout = worker.layout = object.__new__(UCMKVCacheLayout)
    layout.spec = spec
    layout.group_layouts = {
        g: NS(
            export_metadata=Mock(return_value=meta),
            segment_mask=lambda _: None,
            resolve_ptrs=lambda ids, segment_mask, n=len(meta.sizes): np.repeat(
                np.asarray(ids, dtype=np.uint64)[:, None], n, axis=1
            ),
            tokens_to_bytes=lambda starts, *_: starts[:, None],
        )
        for g, meta in groups.items()
    }
    layout.build_store_layouts(topology, rank, chunk_size=spec.chunk_size)
    client = worker._store_worker = object.__new__(StoreWorkerClient)
    client._worker = Mock()
    client._proxy = NS(UcmError=RuntimeError)
    client._tasks = {}
    client._sub_job_ids = count(2, 2)
    return worker


@pytest.mark.parametrize(
    ("tail_tokens", "wa_blocks", "restore_blocks"),
    [
        (16, [103, 107, 111], [107]),
        (24, [102, 103, 106, 107, 110, 111], [106, 107]),
    ],
)
def test_wa_dump_each_chunk_and_restore_shorter_prefix(
    tail_tokens, wa_blocks, restore_blocks
):
    from ucm.integration.vllm.v2.dispatch_planner import build_dispatch_plans
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
        groups_by_restore_policy,
    )
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    groups = (
        UCMKVCacheGroupSpec(0, 16, frozenset({KVCacheSpecKind.FULL_ATTENTION})),
        UCMKVCacheGroupSpec(
            1, 16, frozenset({KVCacheSpecKind.SLIDING_WINDOW}), tail_tokens=tail_tokens
        ),
    )
    spec = UCMKVCacheSpec(groups, 64, "cpu")
    hashes = tuple(bytes([i]) * 16 for i in range(4))
    args = (
        spec,
        groups_by_restore_policy(spec),
        hashes,
        (range(1, 17), range(100, 116)),
    )
    shards = {0: ((0, 0),), 1: ((0, 0),)}

    # One prefill step completes three chunks and starts a fourth.
    fa_dump, wa_dump = build_dispatch_plans(
        *args, 0, 208, is_load=False, shards_by_group=shards
    )
    assert fa_dump.token_starts.tolist() == [0, 64, 128]
    assert wa_dump.token_starts.tolist() == [0, 64, 128]
    assert wa_dump.all_ucm_keys == make_ucm_chunk_ids(hashes[:3], group_id=1)
    assert wa_dump.vllm_block_ids_by_group[0].tolist() == wa_blocks

    # A step starting inside chunk 2 must not dump chunk 1 again.
    _, wa_resume = build_dispatch_plans(
        *args, 80, 208, is_load=False, shards_by_group=shards
    )
    assert wa_resume.token_starts.tolist() == [64, 128]
    assert wa_resume.all_ucm_keys == wa_dump.all_ucm_keys[1:]
    remaining_blocks = wa_blocks[spec.blocks_per_chunk[1] :]
    assert wa_resume.vllm_block_ids_by_group[0].tolist() == remaining_blocks

    # A shorter request needs both FA chunks but only the second WA window.
    fa_load, wa_load = build_dispatch_plans(
        *args, 0, 128, is_load=True, shards_by_group=shards
    )
    assert fa_load.token_starts.tolist() == [0, 64]
    assert wa_load.token_starts.tolist() == [64]
    assert wa_load.all_ucm_keys == wa_dump.all_ucm_keys[1:2]
    assert wa_load.vllm_block_ids_by_group[0].tolist() == restore_blocks


@pytest.mark.parametrize(
    ("connector_config", "wa_pins"),
    [
        ({}, (103, 107, 111)),
        ({"wa_dump_block_wise": True}, (103, 107, 111)),
        ({"wa_dump_block_wise": False}, (111,)),
    ],
)
def test_wa_dump_block_wise_config_reaches_scheduler_plans(connector_config, wa_pins):
    from ucm.integration.vllm.v2.connector_scheduler import (
        UCMConnectorScheduler,
        _dump_plan_block_ids,
    )
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.runtime import (
        UCM_CONNECTOR_V2_NAME,
        ParallelTopology,
        _parse_launch_config,
    )

    entry = {
        "ucm_connector_name": UCM_CONNECTOR_V2_NAME,
        "ucm_connector_config": connector_config,
    }
    groups = (
        UCMKVCacheGroupSpec(0, 64, frozenset({KVCacheSpecKind.FULL_ATTENTION})),
        UCMKVCacheGroupSpec(
            1, 16, frozenset({KVCacheSpecKind.SLIDING_WINDOW}), tail_tokens=16
        ),
    )
    spec = UCMKVCacheSpec(groups, 64, "cpu")
    context = NS(
        spec=spec,
        parallel_topology=ParallelTopology(),
        launch_config=_parse_launch_config({"ucm_connectors": [entry]}),
        fingerprint="wa-dump",
        num_hash_lookahead_tokens=0,
    )
    scheduler = UCMConnectorScheduler(context)
    scheduler.shards_by_group = {0: ((0, 0),), 1: ((0, 0),)}
    state = NS(chunk_hashes=tuple(bytes([i]) * 16 for i in range(4)))
    tables = ([1, 2, 3, 4], range(100, 116))

    fa, wa = scheduler.build_dispatch_plans(state, tables, 0, 208, is_load=False)
    assert _dump_plan_block_ids(fa, spec.blocks_per_chunk) == (1, 2, 3)
    assert len(wa.all_ucm_keys) == len(wa_pins)
    assert _dump_plan_block_ids(wa, spec.blocks_per_chunk) == wa_pins

    _, load = scheduler.build_dispatch_plans(state, tables, 0, 192, is_load=True)
    assert load.token_starts.tolist() == [128]
    assert load.all_ucm_keys == wa.all_ucm_keys[-1:]
    assert load.vllm_block_ids_by_group[0].tolist() == [111]


def test_filtered_replica_rotation_preserves_absolute_chunks(monkeypatch):
    import numpy as np

    from ucm.integration.vllm.v2.connector_scheduler import _filter_dump_plan
    from ucm.integration.vllm.v2.dispatch_planner import build_dispatch_plans
    from ucm.integration.vllm.v2.group_layout import GroupLayoutMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
        groups_by_restore_policy,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank, ParallelTopology

    topology = ParallelTopology(tp_size=8, dcp_size=4)
    group = UCMKVCacheGroupSpec(
        0, 16, frozenset({KVCacheSpecKind.MLA_ATTENTION}), dcp_size=4
    )
    spec = UCMKVCacheSpec((group,), 64, "cpu")
    hashes = tuple(bytes([i]) * 16 for i in range(6))
    shards = {0: tuple((0, i) for i in range(4))}
    (plan,) = build_dispatch_plans(
        spec,
        groups_by_restore_policy(spec),
        hashes,
        ([10, 11, 12, 13, 14, 15],),
        64,
        384,
        is_load=False,
        shards_by_group=shards,
    )
    accepted = _filter_dump_plan(plan, np.array([1, 0, 1, 1, 0] * 4, dtype=bool))
    for tp in range(8):
        worker = _shard_worker(
            monkeypatch,
            topology,
            ParallelRank(tp),
            spec,
            {0: GroupLayoutMetadata((64,), (16,), True, 1)},
        )
        (batch,) = worker._build_transfer_batches(accepted, is_dump=True)
        keys = plan.shard_plans[tp % 4].ucm_keys
        assert batch.ucm_keys == ((keys[3],) if tp < 4 else (keys[0], keys[2]))
        assert batch.device_ptrs[:, 0].tolist() == ([14] if tp < 4 else [11, 13])


@pytest.mark.parametrize("fail_second_load", [False, True])
def test_bulk_state_groups_share_targets_but_not_io_ids(monkeypatch, fail_second_load):
    from ucm.integration.vllm.v2.dispatch_planner import (
        build_dispatch_plans,
        build_state_dump_plans,
    )
    from ucm.integration.vllm.v2.group_layout import GroupLayoutMetadata
    from ucm.integration.vllm.v2.kv_cache_spec import (
        KVCacheSpecKind,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
        groups_by_restore_policy,
    )
    from ucm.integration.vllm.v2.protocol import (
        JobResult,
        RequestMetadata,
        UCMConnectorMetadata,
    )
    from ucm.integration.vllm.v2.runtime import ParallelRank, ParallelTopology
    from ucm.integration.vllm.v2.store_client import PreparedJob

    groups = tuple(
        UCMKVCacheGroupSpec(
            i, 16, frozenset({KVCacheSpecKind.MAMBA}), dcp_sharded=False
        )
        for i in range(2)
    )
    spec = UCMKVCacheSpec(groups, 16, "cpu")
    worker = _shard_worker(
        monkeypatch,
        ParallelTopology(),
        ParallelRank(),
        spec,
        {
            0: GroupLayoutMetadata((64, 32), (1, 1), False, 1),
            1: GroupLayoutMetadata((32,), (1,), False, 1),
        },
    )
    args = (spec, groups_by_restore_policy(spec), (b"a" * 16,))
    shards = worker.layout.shards_by_group
    (load,) = build_dispatch_plans(
        *args,
        ([1, 2], [3, 4]),
        0,
        16,
        is_load=True,
        scheduled_tokens=1,
        shards_by_group=shards,
    )
    (dump,) = build_state_dump_plans(
        *args,
        num_tokens=16,
        matched_prefix_tokens=0,
        offloads=[(0, 1, 16), (1, 3, 16)],
        shards_by_group=shards,
    )
    assert load.all_ucm_keys == dump.all_ucm_keys
    load = replace(load, prepared_job=PreparedJob(1, load.all_ucm_keys))
    dump = replace(dump, prepared_job=PreparedJob(3, dump.all_ucm_keys))
    meta = UCMConnectorMetadata(requests={"r": RequestMetadata("r", (load,), (dump,))})
    worker.begin_step(meta)
    if fail_second_load:
        native = worker._store_worker._worker
        native.load.side_effect = [None, RuntimeError("second submission failed")]
        worker._acquire_transfer_event = Mock(side_effect=[41, 42])
        worker._release_event_handle = Mock()
        worker.start_load_kv(meta, None)
        native.wait.assert_called_once_with(2)
        assert not worker._store_worker._tasks
        worker.finish_forward(meta)
        assert worker._release_event_handle.call_args_list == [call(42), call(41)]
        assert worker.build_connector_worker_meta().job_results == {
            JobResult(1, ParallelRank(), False)
        }
        return
    worker.start_load_kv(meta, None)
    worker.wait_for_save(meta)
    native = worker._store_worker._worker
    calls = native.load.call_args_list + native.dump.call_args_list
    assert [c.args[0] for c in calls] == [2, 4, 6, 8]
    assert [c.args[1] for c in calls] == list(load.all_ucm_keys) * 2
    assert [c.args[2].tolist() for c in calls] == [
        [[2, 2, 1, 1]],
        [[4, 3]],
        [[1, 1]],
        [[3]],
    ]
    assert [c.args[4].tolist() for c in calls] == [
        [[0, 64, 0, 64]],
        [[0, 0]],
        [[0, 64]],
        [[0]],
    ]
    native.get_finished.return_value = [(i, True) for i in (6, 8)]
    worker.poll_finished()
    assert worker.build_connector_worker_meta().job_results == {
        JobResult(i, ParallelRank(), True) for i in (1, 3)
    }
