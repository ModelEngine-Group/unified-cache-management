"""Request logging without SGLang, GPUs, native UCM or metrics exporters."""

import logging
import sys
import threading
import types
from collections import OrderedDict, deque
from concurrent.futures import Future
from queue import Empty, Queue
from unittest.mock import Mock

import pytest
import test_sglang_workers as workers
from common.sglang_utils import linker_module


@pytest.fixture
def linker(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=linker_module.logger.name)
    monkeypatch.setattr(
        linker_module, "PoolName", types.SimpleNamespace(KV="kv"), raising=False
    )
    obj = object.__new__(linker_module.UcmDirectLinker)
    obj._metrics_enabled = False
    obj._lookup_owner = True
    obj._lookup_progress = OrderedDict()
    obj._pending_loads = {}
    obj._dp_rank, obj._attn_dp_rank, obj._tp_rank = 1, 2, 3
    obj.page_size = 64
    obj._expand = lambda transfers, **kwargs: transfers
    obj._page_transfers = lambda transfers, **kwargs: [
        types.SimpleNamespace(
            store_group="kv",
            source_pool="kv",
            pools=("kv",),
            layers=(0,),
            hit_policy="all_pages",
            page_keys=tuple(transfers[0].keys),
        )
    ]
    obj.adapter = types.SimpleNamespace(lookup=Mock())
    return obj


def transfers():
    return [types.SimpleNamespace(name="kv", keys=["a", "b", "c", "d"])]


@pytest.mark.parametrize("layout", ["legacy", "indices_only", "with_forward"])
def test_record_transfer_events_accepts_sglang_layouts(linker, layout):
    indices_ready, forward_done = object(), object()
    expected = [indices_ready]
    if layout != "indices_only":
        expected.append(forward_done)
    if layout == "legacy":
        ready = types.SimpleNamespace(events=expected)
    else:
        ready = types.SimpleNamespace(
            indices_ready=indices_ready,
            forward_done=forward_done if layout == "with_forward" else None,
        )
    linker.record_transfer_ready = lambda: ready
    assert linker._record_transfer_events() == expected


def test_legacy_linker_skips_async_config_imports(linker, monkeypatch):
    monkeypatch.setattr(linker_module, "UnifiedCacheLinker", object)
    for name in ("linker_config", "linker_factory"):
        monkeypatch.setitem(
            sys.modules, f"sglang.srt.mem_cache.unified_cache.{name}", None
        )
    assert not linker._async_lookup_enabled()


def init_linker(linker, monkeypatch, load_mode, async_lookup):
    config = {"load_mode": load_mode, "prefetch_async_lookup": async_lookup}
    parse = Mock(return_value=(load_mode, "timeout", async_lookup, {}))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.unified_cache.linker_config",
        types.SimpleNamespace(parse_linker_load_options=parse),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.unified_cache.linker_factory",
        types.SimpleNamespace(get_startup_linker_config=lambda: config),
    )
    pools = types.SimpleNamespace(entry_map={}, num_layers=1, rank_replicated=False)
    for name, value in {
        "Future": Future,
        "Empty": Empty,
        "Queue": Queue,
        "OrderedDict": OrderedDict,
        "deque": deque,
        "UnifiedCacheLinker": types.SimpleNamespace(prefetch_async_lookup=False),
        "resolve_hybrid_device_pool_group": lambda **kwargs: pools,
        "get_parallel": lambda: types.SimpleNamespace(tp_size=1),
        "torch": types.SimpleNamespace(distributed=Mock(is_available=lambda: False)),
        "LayerWiseLoadCounter": Mock(),
        "PoolName": types.SimpleNamespace(KV="kv", MAMBA="mamba"),
    }.items():
        monkeypatch.setattr(linker_module, name, value, raising=False)
    linker._init_metrics = Mock()
    linker.adapter.register_device_pools = Mock()
    linker.adapter.close = Mock()
    params = Mock(page_size=64, attn_cp_rank=0, attn_cp_size=1)
    params.token_to_kv_pool_allocator.get_kvcache.return_value.layer_shard_enabled = (
        False
    )
    linker.__init__(None, params, components=[], adapter=linker.adapter)
    parse.assert_called_once_with(config)


@pytest.mark.parametrize(
    "load_mode, async_lookup, enabled",
    [
        ("layer_wise", True, False),
        ("prefetch", False, False),
        ("prefetch", True, True),
        (None, None, True),
    ],
)
def test_lookup_worker_follows_startup_options(
    linker, monkeypatch, load_mode, async_lookup, enabled
):
    linker.load_mode = "prefetch"
    linker.prefetch_async_lookup = True
    init_linker(linker, monkeypatch, load_mode, async_lookup)
    try:
        if enabled:
            assert linker._lookup_thread.is_alive()
        else:
            assert linker._lookup_thread is None
            assert linker.submit_lookup("disabled", transfers()) is None
    finally:
        linker.close()


def test_async_lookup_submits_without_waiting_and_reset_drains(linker, monkeypatch):
    init_linker(linker, monkeypatch, "prefetch", True)
    started = threading.Event()
    release = threading.Event()
    draining = threading.Event()
    queue_join = linker._lookup_queue.join

    def wait_for_lookups():
        draining.set()
        queue_join()

    monkeypatch.setattr(linker._lookup_queue, "join", wait_for_lookups)

    def query(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return [2, 4]

    linker.adapter.lookup.side_effect = query
    try:
        running = linker.submit_lookup("running", transfers())
        assert started.wait(2) and not running.done()
        assert linker.submit_lookup("cancelled", transfers()).cancel()
        queued = linker.submit_lookup("queued", transfers(), peer_hint="peer-a")
        resetting = threading.Thread(target=linker.reset)
        resetting.start()
        assert draining.wait(2) and resetting.is_alive()
        release.set()
        resetting.join(2)
        assert not resetting.is_alive()
        assert running.result(timeout=2) == [2, 4]
        assert queued.done() and queued.result() == [2, 4]
        assert linker.adapter.lookup.call_count == 2
        assert linker._lookup_thread.is_alive()
        linker.adapter.lookup.side_effect = RuntimeError("lookup failed")
        with pytest.raises(RuntimeError, match="lookup failed"):
            linker.submit_lookup("retry", transfers()).result(timeout=2)
    finally:
        release.set()
        linker.close()
    assert not linker._lookup_thread.is_alive()
    assert linker.submit_lookup("closed", transfers()) is None


@pytest.mark.parametrize("boundaries, hit_pages", [([], 0), ([1, 4], 4)])
def test_lookup_preserves_boundaries_without_duplicate_logs(
    linker, monkeypatch, caplog, boundaries, hit_pages
):
    linker.adapter.lookup.return_value = boundaries
    caplog.set_level(logging.DEBUG, logger=linker_module.logger.name)
    clock = Mock(side_effect=AssertionError("lookup logging must not read clock"))
    monkeypatch.setattr(
        linker_module, "time", types.SimpleNamespace(perf_counter=clock)
    )
    for _ in range(2):
        assert linker.lookup("request-a", transfers()) == boundaries
    assert not caplog.records
    clock.assert_not_called()
    assert linker.adapter.lookup.call_count == 2
    assert linker.adapter.lookup.call_args.kwargs["resume_from_pages"] == hit_pages


def test_non_owner_and_empty_lookup_do_not_report_hits(linker, caplog):
    linker._lookup_owner = False
    assert linker.lookup("request-a", transfers()) == [1, 2, 3, 4]
    linker._lookup_owner = True
    assert linker.lookup("request-b", []) == []
    assert linker.lookup("request-c", [types.SimpleNamespace(name="kv", keys=[])]) == []
    linker.adapter.lookup.assert_not_called()
    assert not caplog.records


def test_lookup_failure_does_not_report_success(linker, caplog):
    linker.adapter.lookup.side_effect = RuntimeError("lookup failed")
    with pytest.raises(RuntimeError, match="lookup failed"):
        linker.lookup("request-a", transfers())
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    assert caplog.records[0].exc_info
    assert (
        caplog.records[0]
        .getMessage()
        .startswith("[dp_rank=1 attn_dp_rank=2 tp_rank=3] [CacheLookup]")
    )
    assert "lookup_failed request_id=request-a" in caplog.records[0].getMessage()
    assert "error=RuntimeError('lookup failed')" in caplog.messages[0]
    assert not linker._lookup_progress


def test_disabled_info_does_not_read_clock(linker, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=linker_module.logger.name)
    clock = Mock(side_effect=AssertionError("logging clock must remain unused"))
    monkeypatch.setattr(
        linker_module, "time", types.SimpleNamespace(perf_counter=clock)
    )
    linker.adapter.lookup.return_value = [4]
    assert linker.lookup("request-a", transfers()) == [4]
    workers.LoadWorkerTest().run_worker()
    clock.assert_not_called()
    assert not caplog.records


def test_load_queue_and_rejection_logs(linker, caplog):
    caplog.set_level(logging.DEBUG, logger=linker_module.logger.name)
    assert not linker.load("empty", [])
    assert linker.load("request-a", transfers())
    assert not caplog.records
    with pytest.raises(RuntimeError, match="already queued"):
        linker.load("request-a", transfers())
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.ERROR
    assert "request_id=request-a reason=already_queued" in record.getMessage()
    assert record.getMessage().startswith(
        "[dp_rank=1 attn_dp_rank=2 tp_rank=3] [CacheLoad]"
    )


def test_load_resolution_failure_preserves_exception(linker, caplog):
    linker._expand = Mock(side_effect=RuntimeError("bad transfers"))
    with pytest.raises(RuntimeError, match="bad transfers"):
        linker.load("request-a", transfers())
    assert not linker._pending_loads
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.ERROR and record.exc_info
    assert "load_failed request_id=request-a" in record.getMessage()
    assert "stage=" not in record.getMessage()
    assert "error=RuntimeError('bad transfers')" in record.getMessage()
    assert str(record.exc_info[1]) == "bad transfers"


@pytest.mark.parametrize(
    "failure",
    [
        {},
        {"fail_wait": 1},
        {"fail_submit": 2},
        {"fail_check": 0},
    ],
)
def test_load_only_logs_failures_after_cleanup(monkeypatch, caplog, failure):
    caplog.set_level(logging.DEBUG, logger=linker_module.logger.name)
    clock = Mock(side_effect=AssertionError("load logging must not read clock"))
    monkeypatch.setattr(
        linker_module, "time", types.SimpleNamespace(perf_counter=clock)
    )
    # Existing fixture verifies that every submitted task is reaped, completion
    # ordering is preserved and the batch result reaches the consumer.
    events = workers.LoadWorkerTest().run_worker(**failure)
    success = not failure
    assert events[-1] == ("result", success)
    clock.assert_not_called()
    assert len(caplog.records) == (0 if success else 1)
    if not success:
        errors = [record for record in caplog.records if record.exc_info]
        assert len(errors) == 1
        assert errors[0].levelno == logging.ERROR
        assert "request_ids=['req']" in errors[0].getMessage()
        assert "stage=" not in errors[0].getMessage()
        assert (
            errors[0]
            .getMessage()
            .startswith("[dp_rank=0 attn_dp_rank=0 tp_rank=0] [CacheLoad]")
        )
        assert f"layer={next(iter(failure.values()))}" in errors[0].getMessage()
        assert "load_batch_id=0" in errors[0].getMessage()
        assert f"error={errors[0].exc_info[1]!r}" in errors[0].getMessage()
