"""Run Linker V2 with real executors and controllable Store completions."""

import hashlib
import importlib
import logging
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

X, Y = b"x" * 16, b"y" * 16


def transfers(keys="x", policy="all_pages"):
    return (SimpleNamespace(keys=tuple(keys), hit_policy=policy),)


def block_ids(keys):
    return tuple(key.encode() * 16 for key in keys)


def section(name="FA", shared=False):
    layout = Mock(identity=name, shared_shards=shared)
    layout.name = name
    layout.block_ids.side_effect = block_ids
    layout.prepare.side_effect = lambda items: SimpleNamespace(
        payloads=lambda: list(items[0].keys)
    )
    return layout


@pytest.fixture
def api():
    modules = {}

    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        modules[name] = module
        return module

    package = "sglang_v2_test"
    directory = Path(__file__).resolve().parents[1] / "ucm/integration/sglang/v2"
    stub(package, __path__=[str(directory)])
    stub("ucm.logger", init_logger=logging.getLogger)
    dist = Mock()
    dist.is_initialized.return_value = True
    dist.get_world_size.return_value = 2
    dist.get_global_rank.return_value = 3
    modules["torch.distributed"] = dist
    stub(
        "torch",
        distributed=dist,
        int=int,
        int64=int,
        tensor=lambda values, **kw: np.array(values),
    )
    stub("sglang.srt.utils", get_device_module=Mock())
    stub(
        "sglang.srt.runtime_context",
        get_model=lambda: SimpleNamespace(model_path="test"),
        get_parallel=SimpleNamespace,
    )
    cache = "sglang.srt.mem_cache"
    stub(f"{cache}.hicache_storage", PoolName=SimpleNamespace(MAMBA="mamba"))
    stub(
        f"{cache}.hybrid_cache.linker_pool_assembler",
        resolve_hybrid_device_pool_group=lambda **kw: kw["kvcache"],
    )
    stub(
        f"{cache}.unified_cache.unified_cache_linker",
        UnifiedCacheLinker=object,
        LayerWiseLoadCounter=lambda *args, **kw: Mock(consumer_index=2),
    )
    with patch.dict(sys.modules, modules):
        adapter = importlib.import_module(f"{package}.ucm_direct_store_adapter")
        linker = importlib.import_module(f"{package}.ucm_direct_linker")
    adapter.pack_load_arrays = lambda arrays: (arrays,)
    adapter.pack_dump_payloads = lambda payloads: (payloads,)

    def create_store(config, **facts):
        store = config["store"]
        store.facts = facts
        owner = adapter.SchedulerOwner(store) if facts["worker_index"] == 0 else None
        return owner, store

    adapter.create_store = create_store
    return linker


class Store:
    def __init__(self):
        self.submissions = Queue()
        self.completions = Queue()
        self.receipts = Queue()
        self.plans = Queue()
        self.lock = Lock()
        self.active = set()
        self.reserved = set()
        self.auto_finish = False
        self.prepare_load = Mock()
        self.finish_load = Mock()
        self.finish_dump = Mock(side_effect=self.commit)
        self.prepare_dump = Mock(side_effect=self.reserve)
        self.offload = Mock(side_effect=self.offload_job)
        self.close = Mock()

    def reserve(self, keys):
        mask = []
        for i in range(0, len(keys), 16):
            key = keys[i : i + 16]
            mask.append(key not in self.reserved)
            self.reserved.add(key)
        return bytes(mask)

    def commit(self, keys, success):
        for i in range(0, len(keys), 16):
            self.reserved.remove(keys[i : i + 16])

    def prepare_offload(self):
        try:
            return self.plans.get_nowait()
        except Empty:
            return b""

    def finish_offload(self, plan, success):
        self.receipts.put((plan, success))

    def submit(self, operation, job_id, data):
        with self.lock:
            self.active.add(job_id)
        self.submissions.put((operation, job_id, data))

    def dump(self, job_id, keys, payloads, *, prerequisite_handle):
        self.submit("dump", job_id, (keys, payloads, prerequisite_handle))

    def load(self, job_id, keys, arrays, *, prerequisite_handle):
        self.submit("load", job_id, (keys, arrays, prerequisite_handle))

    def offload_job(self, job_id, plan):
        self.submit("disk", job_id, plan)

    def take(self, operation):
        kind, job_id, data = self.submissions.get(timeout=2)
        assert kind == operation
        return job_id, data

    def finish(self, job_id, success=True):
        self.completions.put((job_id, success))

    def get_finished(self):
        results = []
        with self.lock:
            if self.auto_finish:
                results = [(job, True) for job in self.active]
                self.active.clear()
                return results
            while not self.completions.empty():
                job, ok = self.completions.get_nowait()
                self.active.remove(job)
                results.append((job, ok))
        return results


@pytest.fixture
def store():
    return Store()


@pytest.fixture
def make(api, store, request):
    def build(rank=None, shared=False, mamba=False, legacy_counter=True, **parallel):
        layout = section(shared=shared)
        layout.num_layers = 1
        layout.section_sizes = {"FA": 8192}
        api.get_device_module.return_value.current_device.return_value = 3
        layout.has_shared_shards = shared
        layout.rank_replicated = not shared
        layout.entries = (SimpleNamespace(name="mamba"),) if mamba else ()
        layout.resolve_sections.side_effect = lambda items, **kw: (
            [(layout, items)] if items else []
        )
        params = SimpleNamespace(
            page_size=1,
            attn_tp_cache_group=None,
            tp_cache_group=object() if rank is not None else None,
            pp_rank=0,
            pp_size=parallel.get("pp_size", 1),
            attn_cp_rank=0,
            attn_cp_size=parallel.get("attn_cp_size", 1),
            req_to_token_pool=Mock() if legacy_counter else SimpleNamespace(),
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: layout),
        )
        api.get_parallel = lambda: SimpleNamespace(**parallel)
        api.dist.get_rank.return_value = rank
        with patch.object(api, "DeviceLayout", return_value=layout):
            linker = api.UcmDirectLinker(
                None, params, components=(), extra_config={"store": store}
            )
        linker.record_transfer_ready = Mock(
            return_value=SimpleNamespace(indices_ready=Mock(), forward_done=None)
        )
        linker.registration = getattr(
            params.req_to_token_pool, "register_layer_transfer_counter", None
        )

        def cleanup():
            store.auto_finish = True
            linker.close()

        request.addfinalizer(cleanup)
        return linker

    return build


@pytest.fixture
def linker(make):
    return make()


def enqueue(linker, keys="x"):
    assert linker.offload(transfers(keys) if keys else ())
    return linker._offload_results[-1]


def put(linker, store, keys="x"):
    node = enqueue(linker, keys)
    job, _ = store.take("dump")
    return job, node


def test_cache_domains_and_mamba_counter(make, store):
    domains = []
    for dp, adp, rank in [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0)]:
        linker = make(rank, dp_rank=dp, attn_dp_rank=adp, mamba=True)
        linker.registration.assert_called_once_with(linker.layer_done_counter)
        assert store.facts["device_id"] == 3
        assert store.facts["worker_index"] == rank
        assert store.facts["worker_number"] == 2
        domains.append(store.facts["unique_id"])
    assert domains[0] == domains[1]
    assert len(set(domains)) == 3


def test_mamba_counter_registration_deferred_to_sglang_registry(make):
    linker = make(mamba=True, legacy_counter=False)
    assert linker.layer_done_counter is not None
    linker.layout.register_layer_transfer_counter.assert_not_called()


@pytest.mark.parametrize("boundary", [-1, 0, 1])
def test_lookup_owner_and_peer(linker, store, caplog, boundary):
    store.lookup_on_prefix = Mock(return_value=(boundary, True))
    with caplog.at_level(logging.INFO):
        assert linker.lookup("r", transfers("abc")) == list(range(1, boundary + 2))
        linker._owns_scheduler = False
        assert linker.lookup("r", transfers("abc")) == [1, 2, 3]
    store.lookup_on_prefix.assert_called_once_with(b"".join(block_ids("abc")))
    assert len(caplog.records) == 1
    assert f"hit_pages={boundary+1}" in caplog.text


@pytest.mark.parametrize(
    "case,keys,answers,queries,hits",
    [
        ("extend", "abcd", [2], ["bcd"], 4),
        ("evicted", "abcd", [-1, 0], ["bcd", "abcd"], 1),
        ("changed", "axcd", [0], ["axcd"], 1),
        ("shorter", "a", [0], ["a"], 1),
        ("load", "abcd", [0], ["abcd"], 1),
        ("reset", "abcd", [0], ["abcd"], 1),
    ],
)
def test_resume(linker, store, case, keys, answers, queries, hits, caplog):
    query = store.lookup_on_prefix = Mock(
        side_effect=[(i, False) for i in [1, *answers]]
    )
    assert linker.lookup("r", transfers("ab")) == [1, 2]
    if case == "load":
        assert linker.load("r", transfers("ab"))
        assert linker.cancel_queued_load("r")
    elif case == "reset":
        linker.reset()
    with caplog.at_level(logging.INFO):
        assert linker.lookup("r", transfers(keys)) == list(range(1, hits + 1))
    resume = 2 if case in ("extend", "evicted") else 0
    assert f"resume_from_pages={resume}" in caplog.text
    assert f"restarted_sections={int(case == 'evicted')}" in caplog.text
    assert query.call_args_list == [
        call(b"".join(block_ids(k))) for k in ["ab", *queries]
    ]


def test_sparse_snapshot_rechecked_after_resume(linker, store):
    state = section("MAMBA")
    linker.layout.resolve_sections.side_effect = lambda items: [
        (linker.layout, items),
        (state, transfers("b", "trailing_pages")),
    ]
    store.lookup_on_prefix = Mock(return_value=(1, False))
    store.lookup_on_reverse = Mock(side_effect=[(i, False) for i in [1, -1, 2, 0]])
    assert linker.lookup("r", transfers("ab")) == [2]
    assert linker.lookup("r", transfers("abc")) == [1, 3]
    store.lookup_on_prefix.assert_called_with(b"".join(block_ids("bc")))
    assert store.lookup_on_reverse.call_args_list[-2:] == [
        call(b"".join(block_ids(k))) for k in ["abc", "ab"]
    ]


def test_cancel_load(linker, store):
    assert linker.load("r", transfers())
    store.prepare_load.assert_called_once_with(X)
    store.finish_load.assert_not_called()
    assert linker.cancel_queued_load("r")
    store.finish_load.assert_called_once_with(X, False)
    assert not linker.cancel_queued_load("r")
    assert linker.start_layer_wise_loading() == -1


@pytest.mark.parametrize(
    "rank,case",
    [(rank, case) for rank in (0, 1) for case in ("empty", "success", "open failure")]
    + [(1, "mismatch")],
)
def test_tp_load_open(make, api, store, rank, case):
    linker = make(rank)
    active = case in ("success", "open failure")
    error = "open failed" if case == "open failure" else None
    if active or case == "mismatch":
        linker._pending_loads["r"] = [(None, None, X + Y + X)]
    if error:
        store.prepare_load.side_effect = RuntimeError(error)

    def broadcast(message, **kwargs):
        if rank:
            assert message == [None]
            message[:] = [(active, error)]
        else:
            assert message == [(active, error)]

    api.dist.broadcast_object_list.side_effect = broadcast
    linker.layer_done_counter.update_producer.return_value = 0
    with patch.object(linker._load_executor, "submit") as submit:
        batch = Future()
        batch.set_result(True)
        submit.return_value = batch
        if case == "mismatch":
            with pytest.raises(RuntimeError, match="disagree"):
                linker.start_layer_wise_loading()
        else:
            assert linker.start_layer_wise_loading() == (0 if active else -1)
            if active:
                assert linker.finish_layer_wise_loading(0) == (error is None)
        assert submit.call_count == int(case == "success")

    if active and not rank:
        store.prepare_load.assert_called_once_with(X + Y)
    else:
        store.prepare_load.assert_not_called()
    api.dist.broadcast_object_list.assert_called_once()
    api.dist.all_reduce.assert_not_called()
    api.dist.all_gather_object.assert_not_called()


@pytest.mark.parametrize("failure", [None, "peer", "close"])
def test_empty_owner_loads_peer_blocks(make, api, store, failure):
    linker = make(0, dp_size=2)

    def gather(plans, local, **kwargs):
        assert local == (False, b"")
        plans[:] = [local, (True, X)]

    api.dist.all_gather_object.side_effect = gather
    linker.layer_done_counter.update_producer.return_value = 0
    index = linker.start_layer_wise_loading()
    store.prepare_load.assert_called_once_with(X)
    store.finish_load.assert_not_called()
    assert store.submissions.empty()
    if failure == "peer":
        api.dist.all_reduce.side_effect = lambda votes, **kw: votes.fill(0)
    if failure == "close":
        store.finish_load.side_effect = RuntimeError("finish failed")
    assert linker.finish_layer_wise_loading(index) == (failure is None)
    store.finish_load.assert_called_once_with(X, failure != "peer")
    assert api.dist.broadcast.call_count == int(failure != "peer")
    assert not linker._group_load_windows


@pytest.mark.parametrize(
    "shared,failure",
    [(False, None), (True, None), (True, "peer"), (False, "owner"), (True, "close")],
)
def test_tp_load_verdict(make, api, store, shared, failure):
    owner, peer = make(0, shared=shared), make(1, shared=shared)
    votes = []

    def reduce(value, *, dst, op, group):
        store.finish_load.assert_not_called()
        assert dst == 3 and op == api.dist.ReduceOp.MIN
        votes.append(bool(value.item()))
        # Only the destination can use the reduced tensor.
        value.fill(all(votes) if group is owner._cache_group else not votes[-1])

    api.dist.reduce.side_effect = reduce
    if failure == "close":
        store.finish_load.side_effect = RuntimeError("finish failed")
    for linker, role in ((peer, "peer"), (owner, "owner")):
        batch = Future()
        batch.set_result(failure != role)
        linker._load_batches[0] = batch
        linker._group_load_windows[0] = X if linker is owner else b""
        linker.layer_done_counter.finish.return_value = True

    peer_ok = peer.finish_layer_wise_loading(0)
    owner_ok = owner.finish_layer_wise_loading(0)
    assert votes == [failure != "peer", failure != "owner"]
    assert peer_ok == (failure != "peer")
    assert owner_ok == (failure is None)
    store.finish_load.assert_called_once_with(X, all(votes))
    assert not owner._group_load_windows and not peer._group_load_windows
    api.dist.all_reduce.assert_not_called()
    api.dist.broadcast.assert_not_called()
    api.dist.broadcast_object_list.assert_not_called()
    api.dist.barrier.assert_not_called()


@pytest.mark.parametrize(
    "method,rank,shared",
    [("reset", 0, False), ("close", 1, False), ("close", 0, False), ("reset", 0, True)],
)
def test_tp_load_teardown(make, api, store, method, rank, shared):
    linker = make(rank, shared=shared)
    linker.reset()
    # Shared shards have two existing dump barriers even without a load.
    assert api.dist.barrier.call_count == (2 if shared else 0)
    api.dist.barrier.reset_mock()
    batch = Future()
    landed = method != "reset"
    batch.set_result(landed)
    linker._load_batches[0] = batch
    linker._group_load_windows[0] = b"" if rank else X
    linker.layer_done_counter.finish.return_value = True

    def barrier(*, group):
        assert group is linker._cache_group
        assert not linker._group_load_windows
        if rank:
            store.finish_load.assert_not_called()
        else:
            store.finish_load.assert_called_once_with(X, landed)

    api.dist.barrier.side_effect = barrier
    getattr(linker, method)()
    api.dist.reduce.assert_called_once()
    assert api.dist.barrier.call_count == (2 if shared else 1)
    api.dist.broadcast.assert_not_called()


def test_resolve_sections_preserves_pool_order_and_partial_loads(api):
    kv, draft, state = (SimpleNamespace(name=n) for n in ("kv", "draft", "mamba"))
    fa = SimpleNamespace(entries=(draft, kv))
    mamba = SimpleNamespace(entries=(state,))
    layout = api.DeviceLayout.__new__(api.DeviceLayout)
    layout.sections = {"kv": fa, "mamba": mamba}
    layout.group = Mock()
    layout.group.resolve_transfers.return_value = [kv, state, draft]
    assert layout.resolve_sections([kv, state]) == [
        (fa, (draft, kv)),
        (mamba, (state,)),
    ]

    layout.group.resolve_transfers.return_value = [state]
    options = dict(allow_partial=True, allow_missing_kv=True)
    assert layout.resolve_sections([state], **options) == [(mamba, (state,))]
    layout.group.resolve_transfers.assert_called_with([state], **options)


def test_merge_reads_keeps_conflicting_destinations(api, linker):
    fa, other = Mock(), Mock()
    pending = {}
    for rid, layout, key, row in [
        ("a", fa, X, 1),
        ("b", fa, X, 2),
        ("c", fa, Y, 3),
        ("d", other, Y, 4),
    ]:
        pages = api.PreparedPages(layout, {"kv": np.array([row])})
        layout.prepare.side_effect = lambda value: value
        pending[rid] = [(layout, pages, key)]
    assert [
        (keys, p.locations["kv"].tolist(), p.layout)
        for p, keys in linker._prepare_load_batch(pending)
    ] == [(X + Y, [1, 3], fa), (X, [2], fa), (Y, [4], other)]


@pytest.mark.parametrize("success", [True, False])
def test_layer_ready_after_worker_completion(linker, store, success):
    pages = SimpleNamespace(payload_arrays=lambda *args: "arrays")
    linker.layout.prepare.side_effect = None
    linker.layout.prepare.return_value = pages
    with ThreadPoolExecutor(1) as executor:
        batch = executor.submit(
            linker._run_load_batch, 0, {"r": [(linker.layout, (), X)]}, [Mock()]
        )
        job, data = store.take("load")
        assert data[:2] == (X, "arrays")
        linker.layer_done_counter.complete.assert_not_called()
        store.finish(job, success)
        assert batch.result(timeout=2) == success
    store.finish_load.assert_called_once_with(X, success)
    assert linker.layer_done_counter.complete.called == success


def test_load_drains_partial_submission_before_closing(linker, store):
    pending = Future()
    submitted = Event()

    def fail_after_submit(submissions, handle, jobs):
        jobs.append(pending)
        submitted.set()
        raise RuntimeError("submission failed")

    linker.adapter.submit_load_layer = fail_after_submit
    linker.layout.prepare.side_effect = None
    linker.layout.prepare.return_value = SimpleNamespace(
        payload_arrays=lambda layer: "arrays"
    )
    with ThreadPoolExecutor(1) as executor:
        batch = executor.submit(
            linker._run_load_batch, 0, {"r": [(linker.layout, (), X)]}, [Mock()]
        )
        try:
            assert submitted.wait(timeout=2)
            store.finish_load.assert_not_called()
        finally:
            pending.set_exception(RuntimeError("later job failed"))
        assert not batch.result(timeout=2)
    store.finish_load.assert_called_once_with(X, False)
    assert str(linker.layer_done_counter.fail.call_args.args[1]) == "submission failed"


@pytest.mark.parametrize("rank", [None, 0, 1])
@pytest.mark.parametrize("failure", [None, "prepare", "write", "empty"])
def test_replica_dump(make, store, api, rank, failure):
    linker = make(rank)
    api.dist.reset_mock()
    if failure == "prepare":
        store.prepare_dump.side_effect = RuntimeError("no space")
    if rank is None and failure == "empty":
        assert not linker.offload(())
        return
    node = enqueue(linker, "" if failure == "empty" else "xx")
    writes = rank != 1 and failure in (None, "write")
    success = rank == 1 or failure is None
    if writes:
        job, data = store.take("dump")
        assert data[0] == X
        assert linker.num_completed_offloads() == 0
        store.finish(job, success)
    assert node.result(timeout=2) == success
    assert store.submissions.empty()
    store.finish_dump.assert_not_called()
    assert linker.pop_completed_offload() == success
    assert store.finish_dump.call_args_list == ([call(X, success)] if writes else [])
    if rank == 1:
        store.prepare_dump.assert_not_called()
    assert not store.reserved
    assert not api.dist.mock_calls


@pytest.mark.parametrize(
    "rank,case",
    [
        (0, "ok"),
        (1, "ok"),
        (0, "partial"),
        (1, "partial"),
        (1, "replica"),
        (0, "peer failed"),
        (0, "commit failed"),
        (0, "prepare failed"),
        (1, "prepare failed"),
        (1, "wrong blocks"),
        (1, "wrong node"),
        (1, "event failed"),
    ],
)
def test_shared_dump(make, api, store, rank, case):
    linker = make(rank, shared=True)
    dist = api.dist
    dist.reset_mock()
    assert linker.num_completed_offloads() == 0
    assert not dist.mock_calls
    if case == "replica":
        linker.layout.shared_shards = False
    if case == "event failed":
        linker.record_transfer_ready.side_effect = RuntimeError("event failed")
    error = "no space" if case == "prepare failed" else None
    if error:
        store.prepare_dump.side_effect = RuntimeError(error)
    partial = case == "partial"
    if partial:
        store.reserved.add(X)
    node = enqueue(linker, "xy")
    store.prepare_dump.assert_not_called()
    signature = linker._pending_group_dumps[0].signature
    batch = (node.batch_id, b"bad" if case == "wrong node" else signature)
    digest = hashlib.sha256(X + Y).digest() if case != "wrong blocks" else b"bad"
    outcome = (error, b"\x00\x01" if partial else None)
    message = [(batch, digest, outcome)]
    if rank:

        def receive(values, **kwargs):
            assert values == [None]
            values[0] = message

        dist.broadcast_object_list.side_effect = receive
    linker.num_completed_offloads()
    dist.broadcast_object_list.assert_called_once_with(
        [message], src=3, group=linker._cache_group
    )
    if rank:
        store.prepare_dump.assert_not_called()
    else:
        store.prepare_dump.assert_called_once_with(X + Y)
    local_ok = case not in (
        "prepare failed",
        "wrong blocks",
        "wrong node",
        "event failed",
    )
    keys = Y if partial else X + Y
    if local_ok and case != "replica":
        job, data = store.take("dump")
        assert data[:2] == (keys, ["y"] if partial else ["x", "y"])
        assert linker.num_completed_offloads() == 0
        store.finish(job)
    assert node.result(timeout=2) == local_ok
    assert store.submissions.empty()

    def reduce(votes, **kwargs):
        store.finish_dump.assert_not_called()
        assert kwargs == dict(dst=3, op=dist.ReduceOp.MIN, group=linker._cache_group)
        assert votes.tolist() == [local_ok]
        if case == "peer failed":
            votes[0] = False

    dist.reduce.side_effect = reduce
    if case == "commit failed":
        store.finish_dump.side_effect = RuntimeError("commit failed")
    expected = local_ok and case not in ("peer failed", "commit failed")
    assert linker.pop_completed_offload() == expected
    dist.reduce.assert_called_once()
    dist.broadcast_object_list.assert_called_once()
    dist.all_gather_object.assert_not_called()
    dist.all_reduce.assert_not_called()
    if not rank and local_ok:
        store.finish_dump.assert_called_once_with(keys, case != "peer failed")
    else:
        store.finish_dump.assert_not_called()


@pytest.mark.parametrize(
    "axis", ["pp_size", "attn_cp_size", "attn_dcp_size", "dp_size", "attn_dp_size"]
)
def test_idle_group_skips_plan_gather(make, api, axis):
    linker = make(0, shared=True, **{axis: 2})
    assert linker.num_completed_offloads() == 0
    api.dist.all_reduce.assert_called_once()
    api.dist.all_gather_object.assert_not_called()


def test_cp_failure_reaches_tp_owner_before_commit(make, api, store):
    linker = make(0, shared=True)
    linker._dump_cp_group = object()
    node = enqueue(linker)
    linker.num_completed_offloads()
    store.finish(store.take("dump")[0])
    assert node.result(timeout=2)

    def fail_cp(votes, *, group, op):
        assert group is linker._dump_cp_group
        assert votes.item()
        votes.fill(0)

    api.dist.all_reduce.side_effect = fail_cp
    assert not linker.pop_completed_offload()
    assert not api.dist.reduce.call_args.args[0].item()
    store.finish_dump.assert_called_once_with(X, False)


@pytest.mark.parametrize("rank", [0, 1])
def test_group_dump_empty_peer(make, store, api, rank):
    linker = make(rank, dp_size=2)
    dist = api.dist
    assert linker.num_completed_offloads() == 0
    dist.all_gather_object.assert_not_called()

    def gather(output, local, **kwargs):
        assert local == ([b""] if rank else [X])
        output[:] = [[X], [b"" if rank else Y]]

    dist.all_gather_object.side_effect = gather
    if rank:

        def receive(values, **kw):
            values[0] = [(None, None)]

        dist.broadcast_object_list.side_effect = receive
    node = enqueue(linker)
    linker.num_completed_offloads()
    if rank:
        store.prepare_dump.assert_not_called()
        assert store.submissions.empty()
    else:
        store.prepare_dump.assert_called_once_with(X + Y)
        store.finish(store.take("dump")[0])
        dist.reduce.side_effect = lambda votes, **kw: votes.fill(0)
    assert node.result(timeout=2)
    store.finish_dump.assert_not_called()
    assert linker.pop_completed_offload() == bool(rank)
    dist.reduce.assert_called_once()
    if not rank:
        store.finish_dump.assert_called_once_with(X + Y, False)


@pytest.mark.parametrize("rank", [None, 0])
def test_reset_aborts_pending_dump(make, store, api, rank):
    linker = make(rank, shared=True)
    enqueue(linker)
    linker.num_completed_offloads()
    store.finish(store.take("dump")[0])
    linker.reset()
    store.finish_dump.assert_called_once_with(X, False)
    api.dist.reduce.assert_not_called()


def test_dump_dependency_failure(linker, store):
    event = Mock()
    event.synchronize.side_effect = RuntimeError("event failed")
    linker.record_transfer_ready.return_value = SimpleNamespace(events=[event])
    assert not enqueue(linker).result(timeout=2)
    linker.reset()
    store.finish_dump.assert_called_once_with(X, False)
    assert store.submissions.empty()


@pytest.mark.parametrize("handle", [42, 0])
def test_independent_section_results(linker, store, handle):
    other = section("MAMBA")
    other.prepare.side_effect = lambda items: SimpleNamespace(payloads=lambda: [[1, 2]])
    linker.layout.resolve_sections.side_effect = lambda items, **kw: [
        (linker.layout, items),
        (other, transfers("y")),
    ]
    ready = linker.record_transfer_ready.return_value
    ready.forward_done = Mock(cuda_event=handle)
    submit_dump = Mock(wraps=linker.adapter.submit_dump)
    linker.adapter.submit_dump = submit_dump
    node = enqueue(linker)
    for key, payload in [(X, ["x"]), (Y, [[1, 2]])]:
        job, data = store.take("dump")
        assert data == (key, payload, handle)
        store.finish(job, key == X)
    ready.indices_ready.synchronize.assert_called_once()
    assert not node.result(timeout=2)
    expected_event = ready.forward_done if handle else None
    assert all(call.args[-1] is expected_event for call in submit_dump.call_args_list)
    assert ready.forward_done.synchronize.call_count == (0 if handle else 1)
    assert not linker.pop_completed_offload()
    store.finish_dump.assert_has_calls([call(X, True), call(Y, False)], any_order=True)


@pytest.mark.parametrize("duplicate", [True, False])
def test_dump_publication_order(linker, store, duplicate):
    first, node = put(linker, store)
    second = enqueue(linker, "x" if duplicate else "y")
    if not duplicate:
        store.finish(store.take("dump")[0])
    assert second.result(timeout=2)
    assert store.submissions.empty()
    assert linker.num_completed_offloads() == 0
    store.finish(first)
    assert node.result(timeout=2)
    assert linker.num_completed_offloads() == 2
    assert linker.pop_completed_offload()
    assert linker.pop_completed_offload()
    assert store.finish_dump.call_count == (1 if duplicate else 2)


def start_disk(linker, store):
    store.plans.put("disk")
    linker.num_completed_offloads()
    return store.take("disk")[0]


def submit_read(linker, store):
    jobs = []
    linker.adapter.submit_load_layer([([], X)], 0, jobs)
    return store.take("load")[0], jobs[0]


@pytest.mark.parametrize("trigger", ["idle", "dump"])
def test_background_drain(linker, store, trigger):
    if trigger == "dump":
        job, node = put(linker, store)
        store.finish(job)
        assert node.result(timeout=2)
    for plan in ("first", "second"):
        store.plans.put(plan)
    if trigger == "dump":
        assert linker.pop_completed_offload()
    else:
        assert linker.num_completed_offloads() == 0
    for expected in ("first", "second"):
        job, plan = store.take("disk")
        assert plan == expected
        if trigger == "idle" and plan == "first":
            linker.num_completed_offloads()
            linker.adapter._io_executor.submit(lambda: None).result(timeout=2)
            assert store.submissions.empty()
        store.finish(job)
        assert store.receipts.get(timeout=2) == (plan, True)


def test_independent_completions(linker, store):
    disk = start_disk(linker, store)
    read, result = submit_read(linker, store)
    assert read != disk
    store.finish(read, False)
    assert not result.result(timeout=2)
    job, node = put(linker, store)
    store.finish(job)
    assert node.result(timeout=2)
    assert linker.pop_completed_offload()
    assert store.receipts.empty()
    store.finish(disk, False)
    assert store.receipts.get(timeout=2) == ("disk", False)
    store.finish_dump.assert_called_once_with(X, True)


@contextmanager
def blocked(store, method):
    entered, release = Event(), Event()
    original = getattr(store, method)

    def pause(*args):
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError(method)
        original(*args)

    with patch.object(store, method, pause):
        try:
            yield entered
        finally:
            release.set()


@pytest.mark.parametrize("method", ["finish_dump", "finish_offload"])
def test_slow_commit_allows_reads(linker, store, method):
    with ThreadPoolExecutor(1) as executor:
        with blocked(store, method) as entered:
            if method == "finish_dump":
                job, node = put(linker, store)
                store.finish(job)
                assert node.result(timeout=2)
                assert not entered.is_set()
                published = executor.submit(linker.pop_completed_offload)
            else:
                store.finish(start_disk(linker, store))
            assert entered.wait(timeout=2)
            job, result = submit_read(linker, store)
            store.finish(job)
            assert result.result(timeout=2)
            assert store.receipts.empty()
            if method == "finish_dump":
                assert not published.done()
        if method == "finish_dump":
            assert published.result(timeout=2)
        else:
            assert store.receipts.get(timeout=2) == ("disk", True)


@pytest.mark.parametrize("operation", ["reset", "close"])
def test_wait_for_last_receipt(linker, store, operation):
    with ThreadPoolExecutor(1) as executor:
        with blocked(store, "finish_offload") as entered:
            store.plans.put("last")
            if operation == "close":
                linker.num_completed_offloads()
            draining = executor.submit(getattr(linker, operation))
            store.finish(store.take("disk")[0])
            assert entered.wait(timeout=2)
            assert not draining.done()
            if operation == "close":
                with pytest.raises(RuntimeError, match="closing"):
                    linker.offload(transfers())
        draining.result(timeout=2)
    assert store.receipts.get_nowait() == ("last", True)
    assert linker._closed == (operation == "close")


def test_peer_shutdown(make):
    peer = make(1)
    peer.reset()
    peer.close()
    assert peer._closed


def test_prepare_failure_independent_of_dump(linker, store):
    with patch.object(
        store, "prepare_offload", side_effect=RuntimeError("prepare failed")
    ):
        job, node = put(linker, store)
        store.finish(job)
        assert node.result(timeout=2)
        assert linker.pop_completed_offload()
        with pytest.raises(RuntimeError, match="prepare failed"):
            linker._flush_store_offloads()


@pytest.mark.parametrize("action", ["retry", "close", "receipt failure"])
def test_rejected_offload(linker, store, action):
    store.plans.put("bad")
    store.plans.put("next")
    store.offload.side_effect = RuntimeError("rejected")
    if action == "receipt failure":
        with patch.object(
            store, "finish_offload", side_effect=RuntimeError("receipt failed")
        ):
            with pytest.raises(RuntimeError, match="receipt failed"):
                linker.close()
        assert not linker._closed
        assert store.receipts.empty()
        linker._store_offload_error = None
        return
    if action == "close":
        linker.close()
    else:
        linker.num_completed_offloads()
    assert store.receipts.get(timeout=2) == ("bad", False)
    assert store.submissions.empty()
    if action == "retry":
        store.offload.side_effect = store.offload_job
        linker.num_completed_offloads()
        job, plan = store.take("disk")
        assert plan == "next"
        store.finish(job)
        assert store.receipts.get(timeout=2) == ("next", True)
