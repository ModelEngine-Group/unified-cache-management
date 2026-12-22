from collections import deque
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass, replace
from queue import Empty, Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from common.sglang_utils import linker_module, load_source

patch_module = load_source(
    "ucm/integration/sglang/patch/v0520/layerwise_put_patch.py",
    ContextVar=ContextVar,
)


@dataclass
class Transfer:
    name: str
    keys: list[str]
    device_indices: np.ndarray
    host_indices: np.ndarray | None = None


def kv(keys, first_page):
    return Transfer(
        "kv", list(keys), np.arange(first_page * 4, (first_page + len(keys)) * 4)
    )


@pytest.fixture
def pipeline(request):
    owner = SimpleNamespace(rank=0, owned_layers=getattr(request, "param", None))
    gate = Event()
    submitted, waited, ordinary_dumps, freed = Queue(), [], [], []
    ready_events = Queue()
    fail_layers = set()

    def init(linker):
        linker._metrics_enabled = False
        linker._metrics_logger = None
        linker.page_size = 4
        linker._tp_rank, linker._dump_ranks = owner.rank, (0,)
        linker._layer_split_enabled = owner.owned_layers is not None
        linker._owned_layers = owner.owned_layers
        layers = (0, 1) if owner.owned_layers is None else owner.owned_layers
        linker._bundles = [SimpleNamespace(layers=layers)] if layers else []
        linker._closed = False
        linker._load_queue, linker._completed_loads = Queue(), Queue()
        linker._pending_loads = {}
        linker._lookup_progress = {}
        linker._lookup_queue, linker._lookup_thread = Queue(), None
        linker._load_results = {}
        linker._offload_queue, linker._offload_results = Queue(), Queue()
        linker.layer_done_counter = Mock()
        linker._expand = lambda transfers, **kwargs: [
            replace(item, host_indices=item.device_indices) for item in transfers
        ]
        linker._page_transfers = lambda transfers, **kwargs: tuple(transfers[0].keys)
        linker._partition_offload = lambda transfers: transfers
        linker._freeze_gc_once = lambda: None
        linker._record_transfer_events = lambda: [
            SimpleNamespace(synchronize=lambda: None)
        ]
        linker.release_source_pages = freed.extend

    def submit(prepared, layer, prerequisite_handle):
        task = (prepared[layer], layer)
        submitted.put(task)
        return [task], RuntimeError("partial submit") if layer in fail_layers else None

    def wait(tasks):
        for task in tasks:
            assert gate.wait(3)
            waited.append(task)

    with (
        patch.multiple(
            linker_module,
            create=True,
            Queue=Queue,
            Empty=Empty,
            deque=deque,
            Future=Future,
            PoolName=SimpleNamespace(KV="kv"),
            torch=SimpleNamespace(cat=np.concatenate),
            device_module=SimpleNamespace(Event=lambda: ready_events.get_nowait()),
        ),
        patch.object(linker_module.UcmDirectLinker, "__init__", init),
    ):
        linker = linker_module.UcmLayerWiseLinker()
        linker.adapter = SimpleNamespace(
            supports_transfer_prerequisite=True,
            prepare_offload=Mock(
                side_effect=lambda keys: dict.fromkeys(linker._save_layers, keys)
            ),
            submit_prepared_offload_layer=submit,
            wait=wait,
            submit_offload=lambda keys, **_: ordinary_dumps.append(keys) or [],
            check=lambda _: True,
            close=Mock(),
        )
        linker._load_thread = Thread(target=linker._load_worker, daemon=True)
        linker._offload_thread = Thread(target=linker._offload_worker, daemon=True)
        linker._load_thread.start()
        linker._offload_thread.start()
        yield SimpleNamespace(
            linker=linker,
            gate=gate,
            submitted=submitted,
            waited=waited,
            ready_events=ready_events,
            fail_layers=fail_layers,
            ordinary=ordinary_dumps,
            freed=freed,
        )
        gate.set()
        closer = Thread(target=linker.close, daemon=True)
        closer.start()
        closer.join(3)
        assert not closer.is_alive()
        assert not linker.put_wait_thread.is_alive()


def queue_layers(pipeline, index, *layers, event=None):
    linker = pipeline.linker
    for _ in layers:
        pipeline.ready_events.put(
            event
            or SimpleNamespace(cuda_event=1, record=lambda: None, query=lambda: True)
        )
    linker.saver.consumer_index = index
    for layer in layers:
        linker.saver.save_layer(layer)
    linker.saver.consumer_index = -1


@pytest.mark.parametrize("pipeline", [(2, 3), ()], indirect=True)
def test_split_save_plan_only_waits_for_owned_layers(pipeline):
    linker = pipeline.linker
    owned_layers = linker._owned_layers
    transfers = [kv("a", 1)]
    index = linker.begin_layerwise_save(transfers)
    assert linker.offload(transfers)
    queue_layers(pipeline, index, 0, 1, 2, 3)
    linker.finish_forward(index, True)
    pipeline.gate.set()
    assert linker._offload_results.get(timeout=2)[0] is True
    assert pipeline.waited == [(("a",), layer) for layer in owned_layers]


def test_wait_thread_does_not_block_submissions_and_releases_sources(pipeline):
    linker = pipeline.linker
    linker.adapter.supports_transfer_prerequisite = False
    ready, waiting = Event(), Event()
    wait = linker.adapter.wait

    def wait_for_tasks(tasks):
        waiting.set()
        wait(tasks)

    linker.adapter.wait = wait_for_tasks
    first = linker.begin_layerwise_save([kv("a", 1)])
    assert linker.offload([kv("a", 1)])
    queue_layers(
        pipeline,
        first,
        0,
        event=SimpleNamespace(record=lambda: None, query=ready.is_set),
    )
    queue_layers(pipeline, first, 1)
    try:
        assert pipeline.submitted.get(timeout=2) == (("a",), 1)
        assert waiting.wait(2)
    finally:
        ready.set()
    assert pipeline.submitted.get(timeout=2) == (("a",), 0)
    linker.finish_forward(first, True)
    assert pipeline.waited == []
    assert linker.filter_free_pages([1, 99]) == [99]
    assert linker.filter_free_pages([1]) == []
    assert linker.num_completed_saves() == 0
    assert linker._offload_results.empty()

    pipeline.gate.set()
    assert linker._offload_results.get(timeout=2)[0] is True
    assert pipeline.ordinary == []
    assert linker.num_completed_saves() == 1
    linker.commit_completed_saves(1)
    assert pipeline.freed == [1]
    assert 1 not in linker._page_receipts
    assert linker.adapter.prepare_offload.call_count == 1


@pytest.mark.parametrize("remote_offload_count", [0, 1])
def test_reduce_offload_results(monkeypatch, remote_offload_count):
    minimum = object()
    monkeypatch.setattr(
        patch_module,
        "torch",
        SimpleNamespace(
            distributed=SimpleNamespace(ReduceOp=SimpleNamespace(MIN=minimum)),
            tensor=lambda values, *, dtype, device: np.array(values, dtype=dtype),
            int=np.int64,
        ),
    )

    receipt = Future()
    wrapper = Mock()
    linker = wrapper.cache_linker
    linker.take_offload_results.return_value = [(True, receipt)]
    linker.num_completed_saves.return_value = 3
    wrapper.num_completed_loads.return_value = 2
    wrapper.num_completed_offloads.return_value = 1
    reductions = []

    def reduce_min(values, op):
        assert op is minimum
        reductions.append(values.tolist())
        remote = [1, remote_offload_count, 2] if len(reductions) == 1 else [0]
        np.minimum(values, remote, out=values)

    cache = SimpleNamespace(linker=wrapper, _all_reduce_attn_groups=reduce_min)
    patch_module._check_hicache_events(cache)
    wrapper.drain_loads.assert_called_once_with(1)
    linker.commit_completed_saves.assert_called_once_with(2)
    if remote_offload_count:
        linker.take_offload_results.assert_called_once_with(1)
        linker.invalidate_failed_receipts.assert_called_once_with([False], (receipt,))
        assert reductions == [[2, 1, 3], [1]]
        wrapper.commit_completed_offloads.assert_called_once_with([False])
    else:
        linker.take_offload_results.assert_not_called()
        linker.invalidate_failed_receipts.assert_not_called()
        assert reductions == [[2, 1, 3]]
        wrapper.commit_completed_offloads.assert_not_called()


def test_node_reuses_one_save_batch_for_multiple_pages(pipeline):
    linker = pipeline.linker
    transfers = [kv("ab", 1)]
    index = linker.begin_layerwise_save(transfers)
    assert linker.offload(transfers)
    assert linker.num_completed_offloads() == 0
    queue_layers(pipeline, index, 0, 1)
    linker.finish_forward(index, True)
    pipeline.gate.set()
    assert linker._offload_results.get(timeout=2)[0] is True
    assert pipeline.ordinary == []


def test_layerwise_ack_stays_behind_an_earlier_ordinary_offload(pipeline):
    linker = pipeline.linker
    ordinary_ready = Event()
    linker.adapter.submit_offload = Mock(return_value=["ordinary"])
    linker.adapter.check = lambda _: ordinary_ready.is_set()
    wait = linker.adapter.wait

    def wait_for_tasks(tasks):
        if tasks == ["ordinary"]:
            raise RuntimeError("ordinary PUT failed")
        wait(tasks)

    linker.adapter.wait = wait_for_tasks
    try:
        assert linker.offload([kv("a", 1)])
        transfers = [kv("b", 2)]
        index = linker.begin_layerwise_save(transfers)
        assert linker.offload(transfers)
        queue_layers(pipeline, index, 0, 1)
        linker.finish_forward(index, True)
        pipeline.gate.set()
        assert linker.save_plans[index].completion.result(timeout=2) is True
        assert linker.num_completed_offloads() == 0
    finally:
        ordinary_ready.set()

    assert linker._offload_results.get(timeout=2)[0] is False
    assert linker._offload_results.get(timeout=2)[0] is True


@pytest.mark.parametrize("different_batches", [False, True])
def test_rejects_partial_or_cross_batch_receipts(pipeline, different_batches):
    linker = pipeline.linker
    linker.begin_layerwise_save([kv("a", 1)])
    if different_batches:
        linker.begin_layerwise_save([kv("b", 2)])
    assert linker.offload([kv("ab", 1)]) is False
    assert linker.num_completed_offloads() == 0
    assert pipeline.ordinary == []


def test_partial_submit_waits_and_fails_the_whole_node(pipeline):
    linker = pipeline.linker
    pipeline.fail_layers.add(1)
    index = linker.begin_layerwise_save([kv("a", 1)])
    assert linker.offload([kv("a", 1)])
    queue_layers(pipeline, index, 0, 1)
    linker.finish_forward(index, True)
    for layer in (0, 1):
        assert pipeline.submitted.get(timeout=2) == (("a",), layer)
    assert linker._offload_results.empty()
    pipeline.gate.set()
    success, receipt = linker._offload_results.get(timeout=2)
    assert success is False
    assert receipt is linker.save_plans[index].completion
    assert pipeline.waited == [(("a",), 0), (("a",), 1)]
    assert pipeline.ordinary == []
    linker.invalidate_failed_receipts([success], (receipt,))
    assert linker.has_saved_pages()
    linker.commit_completed_saves(1)
    pipeline.fail_layers.clear()
    assert linker.offload([kv("a", 1)])
    assert linker._offload_results.get(timeout=2) == (True, None)
    assert pipeline.ordinary == [("a",)]
