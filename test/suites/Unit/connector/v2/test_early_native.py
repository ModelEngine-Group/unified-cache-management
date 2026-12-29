"""Run the vLLM scheduler and Cache|Posix with a matching V2 build.

Set UCM_V2_CUDA_TEST=1 for native CUDA or UCM_V2_SIMU_TEST=1 for CPU.
"""

import os
import time
import uuid
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_DEVICE = "cuda" if os.environ.get("UCM_V2_CUDA_TEST") == "1" else "cpu"

pytestmark = [
    pytest.mark.stage(0),
    pytest.mark.feature("connector_v2"),
]
requires_native = pytest.mark.skipif(
    _DEVICE == "cpu" and os.environ.get("UCM_V2_SIMU_TEST") != "1",
    reason="Requires an opt-in V2 CUDA or CPU simulation environment",
)


def _make_scheduler(
    path,
    *,
    prefetch=None,
    layerwise=True,
    early=True,
    single_slot=False,
    queued=False,
):
    import torch
    from transformers import LlamaConfig
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.platforms import current_platform
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        KVCacheTensor,
        compute_layout_strides,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from ucm.integration.vllm.v2.early_scheduler import EarlyScheduler

    if early and _DEVICE == "cuda":
        pytest.skip("V2 disables layerwise loading on CUDA")
    assert current_platform.device_type == _DEVICE
    LlamaConfig(
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        hidden_size=64,
        intermediate_size=128,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(path)
    model = ModelConfig(
        model=str(path),
        dtype="float16",
        max_model_len=512,
        skip_tokenizer_init=True,
        enforce_eager=True,
    )
    store = {
        "store_pipeline": "Cache|Posix",
        "cache_buffer_capacity_gb": 1,
        "cache_stream_number": 2,
        "storage_backends": [str(path)],
        "posix_io_engine": "psync",
        "posix_capacity_gb": 1,
    }
    if single_slot:
        # The native quota rounds up. This ratio leaves exactly one window
        # in the 1 GiB cache, independent of its aligned slot size.
        store["cache_prefetch_window_ratio"] = 1e-6
    kv = KVTransferConfig(
        kv_connector="UCMConnector",
        kv_connector_module_path=(
            "ucm.integration.vllm.v2.early_adapter"
            if early
            else "ucm.integration.vllm.v2.ucm_connector"
        ),
        kv_role="kv_both",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={
            **({"use_prefetch": prefetch} if prefetch is not None else {}),
            "use_layerwise": layerwise,
            "ucm_connectors": [
                {"ucm_connector_name": "UCMConnectorV2", "ucm_connector_config": store}
            ],
        },
    )
    scheduling = SchedulerConfig(
        is_encoder_decoder=False,
        max_num_seqs=12,
        max_num_batched_tokens=128,
        max_model_len=512,
        enable_chunked_prefill=True,
        async_scheduling=False,
        scheduler_cls=EarlyScheduler if queued else None,
        watermark=0.0,
    )
    cache = CacheConfig(block_size=16, enable_prefix_caching=True)
    config = VllmConfig(
        model_config=model,
        scheduler_config=scheduling,
        cache_config=cache,
        kv_transfer_config=kv,
        device_config=DeviceConfig(device=_DEVICE),
    )
    cache.num_gpu_blocks = 256
    layers = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    # CUDA always uses bulk loads. Exercise both layer-first and block-first
    # allocations there even though their load mode is the same.
    order = KVCacheLayout.LBHNC if layerwise else KVCacheLayout.BLHNC
    stride, blocks, *_ = compute_layout_strides(spec, cache.num_gpu_blocks, 2, order)
    tensor = KVCacheTensor(
        size=cache.num_gpu_blocks * 2 * spec.page_size_bytes,
        layers=layers,
        layer_stride=stride,
        block_stride=blocks,
    )
    layout = KVCacheConfig(
        kv_cache_layout=order.name,
        num_blocks=cache.num_gpu_blocks,
        kv_cache_tensors=[tensor],
        kv_cache_groups=[KVCacheGroupSpec(layers, spec)],
    )
    init_none_hash(sha256)
    return scheduling.get_scheduler_cls()(
        vllm_config=config,
        kv_cache_config=layout,
        block_size=16,
        structured_output_manager=None,
    )


def _request(key, length, token):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, 2)
    return Request(
        request_id=key,
        prompt_token_ids=[token] * length,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def _make_worker(ctx, layout, worker_cls=None):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.runtime import ParallelRank

    if worker_cls is None:
        _, worker_cls = _select_components(ctx, "fail")
    return worker_cls(
        replace(ctx, rank=ParallelRank(), role=KVConnectorRole.WORKER, worker_rank=0),
        layout,
        num_hidden_layers=2,
    )


def _allocate_cache(layout):
    import torch
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    return allocate_kv_cache(
        layout, torch.device(_DEVICE), KVCacheLayout[layout.kv_cache_layout]
    )


def _seed_lower_tier(ctx, keys, size):
    import torch

    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreSchedulerClient,
        StoreWorkerClient,
        TransferBatch,
    )

    # An independent cache domain proves that the tested scheduler cannot
    # satisfy the prefix from the producer's resident slots.
    runtime = ctx.store_runtime(size)
    runtime["unique_id"] = uuid.uuid4().hex
    worker = StoreWorkerClient(ctx.launch_config, dict(runtime, llm_role="worker"))
    store = StoreSchedulerClient(ctx.launch_config, runtime)
    data = np.random.default_rng(100).integers(
        0, 256, size=len(keys) * size, dtype=np.uint8
    )
    source = torch.from_numpy(data).to(_DEVICE)
    if source.is_cuda:
        torch.cuda.synchronize()
    pointers = (
        source.data_ptr() + np.arange(len(keys), dtype=np.uint64) * size
    ).reshape(-1, 1)
    batch = TransferBatch(
        keys, pointers, np.full_like(pointers, size), np.zeros_like(pointers)
    )
    try:
        assert store.prepare_dump(keys) == bytes([1]) * len(keys)
        worker.wait(worker.dump(PreparedJob(1, keys), (batch,)))
        store.finish_dump(keys, True)
        offload = store.prepare_offload()
        assert set(offload) == set(keys)
        worker.wait(worker.offload(PreparedJob(3, offload)))
        store.finish_offload(offload, True)
    finally:
        worker.close()
    return data


def _verify_layers(worker, plan, keys, size, source, tensors):
    import torch

    # Both layers share one allocation. Read it back once, then check the
    # device ranges described by the actual transfer plan against the seed.
    tensor = next(iter(tensors.values()))
    storage = tensor.untyped_storage()
    buf = torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(storage)
    actual = buf.cpu().numpy()
    checked = 0
    for layer in worker.layout.layer_ids if worker.use_layerwise else (None,):
        batches = worker._build_transfer_batches(plan, is_dump=False, layer_id=layer)
        assert batches
        for batch in batches:
            for row, key in enumerate(batch.ucm_keys):
                for pointer, length, offset in zip(
                    batch.device_ptrs[row],
                    batch.byte_sizes[row],
                    batch.store_offsets[row],
                    strict=True,
                ):
                    start = keys.index(key) * size + int(offset)
                    pos = int(pointer) - storage.data_ptr()
                    assert 0 <= pos <= actual.size - int(length)
                    np.testing.assert_array_equal(
                        actual[pos : pos + int(length)],
                        source[start : start + int(length)],
                    )
                    checked += int(length)
    assert checked == source.size


def _complete_step(worker, engine, group, meta):
    worker.begin_step(meta)
    worker.start_load_kv(meta, None)
    for name in group.layer_names:
        worker.wait_for_layer_load(name)
    worker.wait_for_save(meta)
    deadline = time.monotonic() + 10
    while engine._pending_jobs:
        worker.poll_finished()
        reports = worker.build_connector_worker_meta()
        if reports is not None:
            assert all(result.success for result in reports.job_results)
            engine.update_connector_output(
                SimpleNamespace(kv_connector_worker_meta=reports)
            )
        else:
            assert time.monotonic() < deadline, "Missing native completion"
            time.sleep(0.001)


@pytest.mark.parametrize(
    ("normal", "candidate", "admitted", "mode"),
    [
        (0, 80, False, "early"),
        (32, 80, False, "early"),
        (0, 48, False, "queued"),
        (0, 80, False, "queued"),
        (0, 80, False, "expired_hbm"),
        (0, 80, False, "bypass_expiry"),
        (0, 80, False, "resident_tail"),
        (32, 80, False, "queued"),
        (0, 80, False, "retry"),
        (0, 80, False, "shared_retry"),
        (0, 80, False, "bulk"),
        (0, 80, True, "demand"),
        (0, 80, True, "bulk_demand"),
        (0, 80, False, "standard"),
    ],
)
@requires_native
def test_native_same_step_and_transfer(tmp_path, normal, candidate, admitted, mode):
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.connector_worker import UCMConnectorWorker
    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    queued = mode in ("queued", "expired_hbm", "bypass_expiry", "resident_tail")
    retry_capacity = mode in ("retry", "shared_retry")
    prefetch = mode not in ("demand", "bulk_demand")
    early = prefetch and mode not in ("standard", "bulk")
    scheduler = _make_scheduler(
        tmp_path,
        prefetch=None if mode == "early" else prefetch,
        layerwise=not mode.startswith("bulk"),
        early=early,
        single_slot=retry_capacity or mode == "resident_tail",
        queued=queued,
    )
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    ctx = scheduler.connector.context
    engine = scheduler.connector.connector_scheduler
    pending = _request("candidate", candidate, 9)
    keys = make_ucm_chunk_ids(engine._chunk_hasher(pending)[:2], group_id=0)
    size = 2 * group.kv_cache_spec.page_size_bytes
    producer = _request("producer", 17, 9 if mode == "shared_retry" else 7)
    producer_keys = make_ucm_chunk_ids(engine._chunk_hasher(producer)[:1], group_id=0)
    seed = keys + tuple(producer_keys) if mode == "retry" else keys
    source = _seed_lower_tier(ctx, seed, size)[: len(keys) * size]
    tensors = _allocate_cache(layout)
    scheduler_cls, worker_cls = (
        _select_components(ctx, "fail")
        if early
        else (UCMConnectorScheduler, UCMConnectorWorker)
    )
    assert type(engine) is scheduler_cls
    assert scheduler.connector.may_load_async(pending) is False
    assert ctx.use_prefetch is prefetch
    assert ctx.use_layerwise is (_DEVICE == "cpu" and not mode.startswith("bulk"))
    if not early:
        assert scheduler_cls is UCMConnectorScheduler
        assert worker_cls is UCMConnectorWorker
    else:
        assert ctx.use_layerwise
        assert worker_cls is EarlyConnectorWorker
    worker = _make_worker(ctx, layout, worker_cls)
    try:
        worker.register_kv_caches(tensors)
        handshake = worker.get_handshake_metadata()
        assert handshake.cache_block_size == size
        engine.set_xfer_handshake_metadata({0: handshake})
        assert engine._store_scheduler.lookup_on_prefix(keys) == (1, True)
        if retry_capacity:
            engine.on_new_request(producer)
        if mode == "resident_tail":
            from ucm.integration.vllm.v2.store_client import PreparedJob

            # A resident suffix must not consume the sole protection slot
            # needed to fetch the missing head of a contiguous prefix.
            store = engine._store_scheduler
            tail = store.prepare_prefetch(keys[1:])
            assert tuple(tail) == keys[1:]
            io = worker._store_worker
            io.wait(io.prefetch(PreparedJob(100, tail)))
            store.finish_prefetch(tail, True)
            assert store.lookup_on_prefix(keys[1:]) == (0, False)
            assert store.lookup_on_prefix(keys[:1]) == (0, True)
        scheduler.add_request(pending)
        if mode == "expired_hbm":
            # Only the speculative probe sees the cached predecessor. Actual
            # allocation uses the empty KV manager and the real SSD fixture.
            engine._ready.local_prefix = lambda _: 32
            stale = scheduler.schedule()
            assert not stale.num_scheduled_tokens
            assert pending in scheduler.deferred_waiting
            assert not scheduler.waiting and not engine._ready.prefixes
            assert list(engine._ready.preparing) == ["candidate"]
            assert scheduler.has_requests()
            assert not engine.has_pending_push_work()
            assert not engine._pending_jobs
            assert engine._store_scheduler.lookup_on_prefix(keys) == (1, True)
            engine._ready.local_prefix = scheduler._local_prefix
        if retry_capacity:
            assert not (tmp_path / ".ucm_read_leases").exists()
            empty = SimpleNamespace(
                kv_connector_block_state=SimpleNamespace(req_ids=[]),
                num_scheduled_tokens={},
            )
            first = engine.build_connector_meta(empty)
            assert list(first.requests) == ["producer"]
            assert first.requests["producer"].prefetch_job.ucm_keys == tuple(
                producer_keys
            )
            assert "candidate" in engine._capacity_waiters
            engine.request_finished("producer")
            _complete_step(worker, engine, group, first)
            retry = engine.build_connector_meta(empty)
            if mode == "retry":
                assert retry.requests["candidate"].prefetch_job.ucm_keys == keys[:1]
                assert (engine._retry_attempts, engine._retry_grants) == (1, 1)
                _complete_step(worker, engine, group, retry)
            else:
                # The published shared block now owns the sole residency credit.
                # The private suffix must be recomputed, not loaded on demand.
                assert not retry.requests
                assert (engine._retry_attempts, engine._retry_grants) == (1, 0)
            assert engine._resident_windows["candidate"] == keys[:1]
            assert not engine._reserved_prefetch
            assert engine._store_scheduler.lookup_on_prefix(keys) == (1, True)
            demand = scheduler.schedule()
            assert demand.num_scheduled_tokens == {"candidate": candidate - 16}
            assert engine._protected_count == 1
            assert not next(engine._prefetch_windows((b"extra",)), ())
            _complete_step(worker, engine, group, demand.kv_connector_metadata)
            assert next(engine._prefetch_windows((b"extra",)), ()) == (b"extra",)
            assert not engine._load_credits
            plan = demand.kv_connector_metadata.requests["candidate"].load_plans[0]
            assert plan.all_ucm_keys == keys[:1]
            _verify_layers(worker, plan, keys[:1], size, source[:size], tensors)
            # The recomputed suffix can be published by DUMP after the step.
            assert engine._store_scheduler.lookup_on_prefix(keys) == (1, False)
            assert not engine._protection_counts
            assert not engine._capacity_waiters
            assert not (tmp_path / ".ucm_read_leases").exists()
            return
        if normal:
            scheduler.add_request(_request("normal", normal, 5))
        output = scheduler.schedule()
        expected = {"normal": normal} if normal else {}
        if admitted:
            expected["candidate"] = candidate - 32
        assert output.num_scheduled_tokens == expected
        assert list(scheduler.waiting) == ([] if admitted or queued else [pending])
        if queued:
            assert list(engine._ready.preparing) == ["candidate"]
            assert scheduler.get_request_counts() == (int(bool(normal)), 1)
            assert not engine._ready.prefixes
        meta = output.kv_connector_metadata
        entry = meta.requests["candidate"]
        assert (entry.prefetch_job is not None) is prefetch
        assert bool(entry.load_plans) is admitted
        if mode == "resident_tail":
            assert engine._completion_limit == 1
            assert entry.prefetch_job.ucm_keys == keys[:1]
            assert engine._protected_count == 1
            _complete_step(worker, engine, group, meta)
            assert engine._resident_windows["candidate"] == keys[:1]
            assert list(scheduler.waiting) == [pending]
            demand = scheduler.schedule()
            assert demand.num_scheduled_tokens == {"candidate": candidate - 16}
            assert engine._protected_count == 1
            plan = demand.kv_connector_metadata.requests["candidate"].load_plans[0]
            assert tuple(plan.all_ucm_keys) == keys[:1]
            _complete_step(worker, engine, group, demand.kv_connector_metadata)
            _verify_layers(worker, plan, keys[:1], size, source[:size], tensors)
            assert not engine._protected_count and not engine._load_credits
            return
        if mode == "bypass_expiry":
            # Drop the speculative hit at allocation while the original
            # SSD job still owns both slots. Its receipt must be consumed.
            engine._ready.local_prefix = lambda _: 32
            engine.advance(idle=False, model_advanced=True)
            assert list(scheduler.waiting) == [pending]
            engine._ready.local_prefix = scheduler._local_prefix
            retracted = scheduler.schedule()
            assert not retracted.num_scheduled_tokens
            assert not scheduler.waiting and pending in scheduler.deferred_waiting
            assert engine._protected_count == len(keys)
        if queued and not normal:
            # All three prefills fit the 128-token budget. Giving the
            # candidate an earlier gap cannot save a completion step.
            later = _request("later", 16, 3)
            longer = _request("longer", 64, 4)
            scheduler.add_request(later)
            scheduler.add_request(longer)
            engine.advance(idle=True)
            assert list(scheduler.waiting) == [later, longer]
            ready_order = [later, longer, pending]
        _complete_step(worker, engine, group, meta)
        if mode == "bypass_expiry":
            engine.advance(idle=False)
        if queued:
            assert not engine._ready.preparing
            assert list(scheduler.waiting) == ([pending] if normal else ready_order)
            assert pending not in scheduler.deferred_waiting
        assert engine._store_scheduler.lookup_on_prefix(keys) == (1, False)
        if not normal and prefetch:
            # An async prefetch may be the only work in the first step.
            second = scheduler.schedule()
            expected = {"candidate": candidate - 32}
            if queued:
                expected["later"] = 16
                expected["longer"] = 64
                assert list(second.num_scheduled_tokens) == [
                    req.request_id for req in ready_order
                ]
            assert second.num_scheduled_tokens == expected
            meta = second.kv_connector_metadata
            entry = meta.requests["candidate"]
            assert entry.prefetch_job is None
            _complete_step(worker, engine, group, meta)
        if admitted or not normal:
            _verify_layers(worker, entry.load_plans[0], keys, size, source, tensors)
        if queued:
            from vllm.v1.request import RequestStatus

            if normal:
                # Nine completions between model steps must not all spend
                # the same request's eight available bypasses.
                # Use a tight per-step budget so shorter requests really
                # do finish earlier by crossing this multi-step prefill.
                scheduler.max_num_scheduled_tokens = 16
                misses = [_request(f"miss-{i}", 16, i + 10) for i in range(9)]
                for miss in misses:
                    scheduler.add_request(miss)
                engine.advance(idle=False)
                assert list(scheduler.waiting) == [*misses[:8], pending, misses[8]]
                scheduler.finish_requests(
                    [miss.request_id for miss in misses], RequestStatus.FINISHED_ABORTED
                )
                assert not scheduler._ready_order._entries["candidate"].bypasses
            else:
                assert not engine._protected_count
                scheduler.running.remove(pending)
                scheduler._preempt_request(pending, time.monotonic())
                assert pending.request_id in engine._ready.preparing
                assert pending not in scheduler.waiting
            scheduler.finish_requests("candidate", RequestStatus.FINISHED_ABORTED)
            assert not engine._protected_count and not engine._ready.prefixes
            assert not engine._ready.preparing and not scheduler.waiting
            assert not scheduler._ready_order._entries
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()


@requires_native
def test_queued_pause_before_first_advance(tmp_path):
    from vllm.v1.core.sched.interface import PauseState

    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    scheduler = _make_scheduler(tmp_path, prefetch=True, queued=True)
    ctx = scheduler.connector.context
    engine = scheduler.connector.connector_scheduler
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    request = _request("pending", 17, 9)
    keys = make_ucm_chunk_ids(engine._chunk_hasher(request)[:1], group_id=0)
    _seed_lower_tier(ctx, keys, 2 * group.kv_cache_spec.page_size_bytes)
    worker = _make_worker(ctx, layout)
    try:
        tensors = _allocate_cache(layout)
        worker.register_kv_caches(tensors)
        engine.set_xfer_handshake_metadata({0: worker.get_handshake_metadata()})
        scheduler.add_request(request)
        assert scheduler.get_request_counts() == (0, 1)
        assert scheduler.has_requests()

        # A keep pause cannot drain an arrival that needs advance() to run.
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        assert not scheduler.has_requests()
        assert scheduler.get_request_counts() == (0, 1)

        scheduler.set_pause_state(PauseState.UNPAUSED)
        assert scheduler.has_requests()
        meta = scheduler.schedule().kv_connector_metadata
        assert meta.requests["pending"].prefetch_job.ucm_keys == keys
        _complete_step(worker, engine, group, meta)
        assert list(scheduler.waiting) == [request]
        demand = scheduler.schedule()
        assert demand.num_scheduled_tokens == {"pending": 1}
        _complete_step(worker, engine, group, demand.kv_connector_metadata)
        assert not engine._protected_count
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()


@requires_native
def test_native_prefetch_leaves_demand_slots_at_full_ratio(tmp_path):
    from ucm.integration.vllm.v2.runtime import ParallelRank, UCMStorageHandshake
    from ucm.integration.vllm.v2.store_client import StoreWorkerClient

    scheduler = _make_scheduler(tmp_path, prefetch=True)
    engine = scheduler.connector.connector_scheduler
    ctx = scheduler.connector.context
    cfg = ctx.launch_config.get("store_config", ctx.launch_config)
    cfg["cache_prefetch_window_ratio"] = 1.0
    cfg["cache_load_exclusive_buffer_number"] = 2

    # Eight large logical slots make the demand reserve observable without a
    # large key set. The test closes real reservations before any file IO.
    size = 128 << 20
    runtime = dict(ctx.store_runtime(size), llm_role="worker")
    worker = StoreWorkerClient(ctx.launch_config, runtime)
    try:
        handshake = UCMStorageHandshake(
            rank=ParallelRank(),
            cache_block_size=size,
            shards_by_group=((0, ((0, 0),)),),
        )
        engine.set_xfer_handshake_metadata({0: handshake})
        store = engine._store_scheduler
        keys = tuple(i.to_bytes(16, "big") for i in range(1, 10))
        offered = next(engine._prefetch_windows(keys), ())
        assert offered == keys[:8]
        assert engine._window_keys(keys) == keys[:6]

        # A concurrent demand is invisible to the early ledger. The Store
        # must limit this grant using current headroom and keep two slots.
        store.prepare_load(keys[8:])
        try:
            granted = store.prepare_prefetch(offered)
            try:
                assert granted == keys[:5]
                assert not store.prepare_prefetch(keys[5:7])
                store.prepare_load(keys[5:7])
                store.finish_load(keys[5:7], False)
            finally:
                store.finish_prefetch(granted, False)
        finally:
            store.finish_load(keys[8:], False)
    finally:
        worker.close()
        scheduler.connector.shutdown()


@pytest.mark.parametrize(
    ("budget", "layerwise", "held"),
    [
        (1, True, False),
        (2, True, False),
        (2, False, False),
        (1, True, True),
        (2, True, True),
    ],
)
@requires_native
def test_native_prefetch_backfills_past_pending_demand(
    tmp_path, budget, layerwise, held
):
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    if not layerwise:
        with pytest.raises(ValueError, match="layerwise FA"):
            _make_scheduler(tmp_path, prefetch=True, layerwise=False)
        return
    scheduler = _make_scheduler(tmp_path, prefetch=True, layerwise=layerwise)
    engine = scheduler.connector.connector_scheduler
    ctx = scheduler.connector.context
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    size = 2 * group.kv_cache_spec.page_size_bytes
    cfg = ctx.launch_config.get("store_config", ctx.launch_config)
    # With a separate holder the full prefix fits globally, but the initial
    # proposal is one slot short. Only then may backfill reach the last key.
    capacity = budget + int(held)
    cfg["cache_prefetch_window_ratio"] = capacity * size / (1 << 30)
    req = _request("reader", 16 * (budget + 1) + 1, 9)
    keys = make_ucm_chunk_ids(engine._chunk_hasher(req)[: budget + 1], group_id=0)
    holder = _request("holder", 17, 7)
    extra = make_ucm_chunk_ids(engine._chunk_hasher(holder)[:1], group_id=0)
    _seed_lower_tier(ctx, keys + extra if held else keys, size)
    tensors = _allocate_cache(layout)
    worker = _make_worker(ctx, layout)
    try:
        worker.register_kv_caches(tensors)
        engine.set_xfer_handshake_metadata({0: worker.get_handshake_metadata()})
        assert engine._prefetch_budget == capacity
        store = engine._store_scheduler
        empty = SimpleNamespace(
            kv_connector_block_state=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={},
        )
        if held:
            engine.on_new_request(holder)
            _complete_step(worker, engine, group, engine.build_connector_meta(empty))
            assert engine._resident_windows["holder"] == extra
        # Demand leaves the first slot present but unpublished. The early
        # ledger cannot infer this producer from the lower-tier lookup.
        store.prepare_load(keys[:1])
        try:
            assert store.lookup_on_prefix(keys) == (budget, True)
            engine.on_new_request(req)
            meta = engine.build_connector_meta(empty)
            entry = meta.requests.get("reader")
            job = entry.prefetch_job if entry else None
            _complete_step(worker, engine, group, meta)
            assert (job.ucm_keys if job else ()) == keys[1:capacity]
            assert engine._request_states["reader"].prefetch_job_id is None
            assert engine._protected_count == capacity - 1 + int(held)
            if held:
                assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
                engine.request_finished("holder")
            engine.request_finished("reader")
            assert not engine._protected_count
            assert not engine._pending_jobs
            assert store.lookup_on_prefix(keys[1:]) == (budget - 1, not held)
            if capacity > 1:
                assert store.lookup_on_prefix(keys[1:capacity]) == (capacity - 2, False)
            assert store.lookup_on_prefix(keys[:1]) == (0, True)
        finally:
            store.finish_load(keys[:1], False)
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()


@requires_native
def test_native_retry_signal_prefetch_to_pin(tmp_path):
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    scheduler = _make_scheduler(tmp_path, prefetch=True, single_slot=True)
    engine = scheduler.connector.connector_scheduler
    ctx = scheduler.connector.context
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    size = 2 * group.kv_cache_spec.page_size_bytes
    first, other = _request("first", 17, 7), _request("other", 17, 9)
    keys = tuple(
        make_ucm_chunk_ids(engine._chunk_hasher(req)[:1], group_id=0)[0]
        for req in (first, other)
    )
    _seed_lower_tier(ctx, keys, size)
    tensors = _allocate_cache(layout)
    worker = _make_worker(ctx, layout)
    try:
        worker.register_kv_caches(tensors)
        engine.set_xfer_handshake_metadata({0: worker.get_handshake_metadata()})
        assert engine._prefetch_budget == 1
        empty = SimpleNamespace(
            kv_connector_block_state=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={},
        )
        engine.on_new_request(first)
        meta = engine.build_connector_meta(empty)
        assert meta.requests["first"].prefetch_job.ucm_keys == keys[:1]
        engine.on_new_request(other)
        engine.prepare_waiting()
        assert list(engine._capacity_waiters) == ["other"]
        _complete_step(worker, engine, group, meta)
        assert engine._resident_windows["first"] == keys[:1]
        engine.update_state_after_alloc(first, 16)
        engine._lookup_hit_tokens = Mock(wraps=engine._lookup_hit_tokens)
        busy = SimpleNamespace(
            kv_connector_block_state=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={"first": 1},
        )
        assert not engine.build_connector_meta(busy).requests
        engine._lookup_hit_tokens.assert_not_called()
        engine.request_finished("first")
        retry = engine.build_connector_meta(empty)
        assert retry.requests["other"].prefetch_job.ucm_keys == keys[1:]
        _complete_step(worker, engine, group, retry)
        engine.request_finished("other")
        assert not engine._pending_jobs and not engine._protected_count
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()


@requires_native
def test_native_retry_signal_physical_recovery_without_credit_change(tmp_path):
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation
    from ucm.integration.vllm.v2.runtime import ParallelRank, UCMStorageHandshake
    from ucm.integration.vllm.v2.store_client import StoreWorkerClient

    scheduler = _make_scheduler(tmp_path, prefetch=True)
    engine = scheduler.connector.connector_scheduler
    ctx = scheduler.connector.context
    cfg = ctx.launch_config.get("store_config", ctx.launch_config)
    cfg["cache_prefetch_window_ratio"] = 1.0
    cfg["cache_load_exclusive_buffer_number"] = 2
    size = 128 << 20
    runtime = dict(ctx.store_runtime(size), llm_role="worker")
    worker = StoreWorkerClient(ctx.launch_config, runtime)
    try:
        handshake = UCMStorageHandshake(
            rank=ParallelRank(),
            cache_block_size=size,
            shards_by_group=((0, ((0, 0),)),),
        )
        engine.set_xfer_handshake_metadata({0: handshake})
        store = engine._store_scheduler
        keys = tuple(i.to_bytes(16, "big") for i in range(7))
        # Six real write windows leave only the two demand-exclusive slots.
        assert store.prepare_dump(keys[:6]) == bytes([1]) * 6
        job = engine._track_prepared_job(
            engine._allocate_job_id(), JobOperation.DUMP, None, keys[:6]
        )
        engine.on_new_request(_request("other", 17, 9))
        engine._lookup_hit_tokens = Mock(return_value=(16, keys[6:]))
        engine.prepare_waiting()
        assert "other" in engine._capacity_waiters
        assert not engine._reserved_prefetch
        assert not engine._protected_count and not engine._retry_available()
        generation = engine._capacity_generation
        parent = engine._pending_jobs[job.job_id]
        parent.failed = True
        parent.completed_ranks.add(ParallelRank())
        engine._complete_ready_jobs()
        assert engine._capacity_generation == generation
        assert engine._retry_available()
        engine.prepare_waiting()
        assert engine._reserved_prefetch == set(keys[6:])
        assert engine._retry_grants == 1
        engine.request_finished("other")
        assert not engine._pending_jobs and not engine._protected_count
    finally:
        worker.close()
        scheduler.connector.shutdown()


@pytest.mark.skipif(
    os.environ.get("UCM_V2_OBSERVER_TEST") != "1",
    reason="Requires the optional observer and a matching V2 build",
)
def test_real_split_tier_prefix_order_and_transfer(tmp_path):
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids
    from ucm.integration.vllm.v2.store_client import PreparedJob

    scheduler = _make_scheduler(tmp_path)
    ctx = scheduler.connector.context
    ctx.launch_config["store_config"]["store_pipeline"] = "Cache|LookupObserver|Posix"
    engine = scheduler.connector.connector_scheduler
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    size = 2 * group.kv_cache_spec.page_size_bytes
    requests = (_request("cold", 64, 5), _request("near", 64, 9))
    cold, near = (
        tuple(make_ucm_chunk_ids(engine._chunk_hasher(req)[:3], group_id=0))
        for req in requests
    )
    source = _seed_lower_tier(ctx, cold + near, size)
    worker = _make_worker(ctx, layout)
    try:
        tensors = _allocate_cache(layout)
        worker.register_kv_caches(tensors)
        engine.set_xfer_handshake_metadata({0: worker.get_handshake_metadata()})
        store = engine._store_scheduler
        assert engine._observer is not None
        keys = store.prepare_prefetch((near[0], near[2]))
        assert keys == (near[0], near[2])

        def unpublished():
            assert engine._observer.begin()
            assert store.lookup_on_prefix(near) == (2, True)
            return engine._observer.end()

        # Producer ownership already suppresses duplicate prefetch. Even a
        # finished transfer needs the scheduler's successful publication.
        assert unpublished() == b"".join(near)
        assert not store.prepare_prefetch(keys)
        transport = worker._store_worker
        transport.wait(transport.prefetch(PreparedJob(500, keys)))
        assert unpublished() == b"".join(near)
        store.finish_prefetch(keys, True)
        assert store.lookup(near) == (bytes([1, 1, 1]), True)
        assert store.lookup_on_reverse(near) == (2, False)
        assert unpublished() == near[1]
        assert engine._observer.begin()
        assert store.lookup_on_prefix(keys) == (1, False)
        assert engine._observer.end() is None
        for req in requests:
            scheduler.add_request(req)
        engine._ready.entered.update(cold=1.0, near=1.0)
        store.prepare_prefetch = Mock(wraps=store.prepare_prefetch)
        result = scheduler.schedule()
        meta = result.kv_connector_metadata
        assert [call.args[0] for call in store.prepare_prefetch.call_args_list] == [
            near[1:2],
            cold,
        ]
        assert engine._resident_windows["near"] == (near[0], near[2])
        assert not engine._resident_windows.get("cold")
        assert engine._protected_count == 6
        assert meta.requests["near"].prefetch_job.ucm_keys == near[1:2]
        assert meta.requests["cold"].prefetch_job.ucm_keys == cold
        assert (engine._ranked_offers, engine._partial_offers) == (2, 1)
        assert engine._observation_misses == 0
        _complete_step(worker, engine, group, meta)
        assert engine._protected_count == 6
        assert set(engine._resident_windows["near"]) == set(near)
        assert engine._resident_windows["cold"] == cold
        assert store.lookup_on_prefix(near + cold) == (5, False)
        # Another reader must not consume capacity or disturb the original
        # six native windows when it relinquishes its own references.
        engine._prefetch_budget = 6
        engine._pin_confirmed("shared", 1.0, near)
        assert engine._resident_windows["shared"] == near
        assert engine._protected_count == 6
        engine._release_resident("shared")
        assert engine._protected_count == 6
        meta = scheduler.schedule().kv_connector_metadata
        assert engine._protected_count == 6
        assert len(engine._load_credits) == 2
        _complete_step(worker, engine, group, meta)
        assert not engine._load_credits
        assert engine._protected_count == 0
        assert not engine._resident_windows
        for name, part, payload in (
            ("cold", cold, source[: 3 * size]),
            ("near", near, source[3 * size :]),
        ):
            _verify_layers(
                worker, meta.requests[name].load_plans[0], part, size, payload, tensors
            )
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()
