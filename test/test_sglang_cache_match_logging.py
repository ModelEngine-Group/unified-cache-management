"""Post-match logging preserves results and observes synchronized token counts."""

import logging
import sys
import types
from contextvars import ContextVar
from functools import wraps
from unittest.mock import Mock

import pytest
from common.sglang_utils import load_source


@pytest.fixture
def setup_patch(caplog):
    class Linker:
        _dp_rank = 1
        _attn_dp_rank = 2
        _tp_rank = 0

    original = Mock()

    class Wrapper:
        def __init__(self):
            self.cache_linker = Linker()

        def match(self, key, req, result):
            return original(self, key, req, result)

    parallel = types.SimpleNamespace(attn_cp_rank=0, pp_rank=0)
    importer = Mock(
        return_value=types.SimpleNamespace(
            UnifiedCacheLinkerWrapper=Wrapper,
            UcmDirectLinker=Linker,
            get_parallel=lambda: parallel,
        )
    )
    module = load_source(
        "ucm/integration/sglang/patch/cache_logging.py",
        importlib=types.SimpleNamespace(import_module=importer),
        wraps=wraps,
        ContextVar=ContextVar,
    )
    module.logger.warning_once = Mock()
    caplog.set_level(logging.INFO, logger=module.logger.name)
    module.install_cache_match_logging()
    module.parallel = parallel
    req = types.SimpleNamespace(
        rid="request-a", origin_input_ids=range(4031), output_ids=[]
    )
    return module, Linker, Wrapper, original, req


@pytest.mark.parametrize(
    "load_mode, async_lookup, expected_lookup",
    [
        ("prefetch", True, "async"),
        ("prefetch", False, "sync"),
        ("layer_wise", True, "sync"),
    ],
)
def test_startup_logs_effective_modes(
    setup_patch, caplog, monkeypatch, load_mode, async_lookup, expected_lookup
):
    _, _, wrapper, _, _ = setup_patch
    monkeypatch.setattr(wrapper, "load_mode", load_mode, raising=False)
    monkeypatch.setattr(wrapper, "prefetch_async_lookup", async_lookup, raising=False)
    wrapper()
    assert len(caplog.records) == 1
    assert (
        caplog.records[0]
        .getMessage()
        .endswith(f"[CacheConfig] load_mode={load_mode} lookup_mode={expected_lookup}")
    )


@pytest.mark.parametrize("legacy_layout", [False, True])
def test_prefetch_match_logs_clipped_span_only_after_admission(
    setup_patch, caplog, monkeypatch, legacy_layout
):
    module, _, Wrapper, _, req = setup_patch
    wrapper = Wrapper()
    wrapper.load_mode = "prefetch"
    monkeypatch.setattr(Wrapper, "_finish_prefetch", Mock(), raising=False)

    class Adder:
        tree_cache = types.SimpleNamespace(linker=wrapper)

        def __init__(self):
            self.can_run_list = []

        def add_one_req(self, request, admit):
            if admit:
                self.can_run_list.append(request)
            return admit

    importer = module.importlib.import_module
    original_module = importer.return_value

    def import_module(name):
        if name.endswith(".scheduler_components.prefill_admission"):
            if legacy_layout:
                raise ModuleNotFoundError(name)
            return types.SimpleNamespace(PrefillAdder=Adder)
        if name.endswith(".schedule_policy"):
            assert legacy_layout
            return types.SimpleNamespace(PrefillAdder=Adder)
        return original_module

    importer.side_effect = import_module
    monkeypatch.delattr(Wrapper.match, "_ucm_cache_match_logging")
    module.install_cache_match_logging()

    req.prefix_len = 3072
    req.storage_hit_start = 2048
    req.storage_hit_length = 1792
    adder = Adder()
    assert adder.add_one_req(req, False) is False
    assert not caplog.records
    assert adder.add_one_req(req, True) is True
    assert adder.add_one_req(req, True) is True
    assert len(caplog.records) == 1
    assert (
        caplog.records[0]
        .getMessage()
        .endswith("hit_hbm_tokens=2048 hit_external_tokens=1024")
    )


@pytest.mark.parametrize("hbm, external", [(2048, 1792), (0, 0), (4030, 0)])
def test_summary_uses_returned_match_not_local_lookup(
    setup_patch, caplog, hbm, external
):
    module, _, Wrapper, original, req = setup_patch
    before = types.SimpleNamespace(device_prefix_len=hbm, host_hit_length=0)
    after = types.SimpleNamespace(device_prefix_len=hbm, host_hit_length=external)
    original.return_value = after if external else before
    wrapper = Wrapper()
    key = object()
    assert wrapper.match(key, req, before) is original.return_value
    original.assert_called_once_with(wrapper, key, req, before)
    assert len(caplog.records) == 1
    assert caplog.records[0].getMessage() == (
        "[dp_rank=1 attn_dp_rank=2 tp_rank=0] "
        f"[CacheMatch] request_id=request-a total_tokens=4031 "
        f"hit_hbm_tokens={hbm} hit_external_tokens={external}"
    )


def test_existing_host_hits_are_not_reported_as_external(setup_patch, caplog):
    _, _, Wrapper, original, req = setup_patch
    before = types.SimpleNamespace(device_prefix_len=64, host_hit_length=128)
    original.return_value = before
    assert Wrapper().match(None, req, before) is before
    assert "hit_external_tokens=0" in caplog.text


def test_total_is_input_length_even_with_generated_tokens(setup_patch, caplog):
    _, _, Wrapper, original, req = setup_patch
    req.output_ids = range(100)
    result = types.SimpleNamespace(device_prefix_len=4096)
    original.return_value = result
    Wrapper().match(None, req, result)
    assert "total_tokens=4031 hit_hbm_tokens=4096" in caplog.text


@pytest.mark.parametrize("skip", ["rank", "attn_cp_rank", "pp_rank", "backend"])
def test_other_ranks_and_backends_are_unaffected(setup_patch, caplog, skip):
    module, _, Wrapper, original, _ = setup_patch
    wrapper = Wrapper()
    if skip == "rank":
        wrapper.cache_linker._tp_rank = 1
    elif skip in ("attn_cp_rank", "pp_rank"):
        setattr(module.parallel, skip, 1)
    elif skip == "backend":
        wrapper.cache_linker = object()

    # Other ranks and backends must not read request fields for UCM logging.
    class NoFields:
        def __getattr__(self, name):
            raise AssertionError("request fields must not be read")

    assert wrapper.match(None, NoFields(), object()) is original.return_value
    assert not caplog.records
    module.logger.warning_once.assert_not_called()


def test_install_is_idempotent_and_only_first_match_is_info(setup_patch, caplog):
    module, Linker, Wrapper, original, req = setup_patch
    installed = Wrapper.match
    module.install_cache_match_logging()
    assert Wrapper.match is installed
    result = types.SimpleNamespace(device_prefix_len=0)
    original.return_value = result
    wrapper = Wrapper()
    for _ in range(2):
        wrapper.match(None, req, result)
    assert original.call_count == 2
    assert len(caplog.records) == 1


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_loaded_hbm_and_generated_tokens_do_not_replace_first_match(
    setup_patch, caplog, level
):
    module, _, Wrapper, original, req = setup_patch
    caplog.set_level(level, logger=module.logger.name)
    wrapper = Wrapper()
    before = types.SimpleNamespace(device_prefix_len=0, host_hit_length=0)
    loaded = types.SimpleNamespace(device_prefix_len=0, host_hit_length=3840)
    original.return_value = loaded
    assert wrapper.match(None, req, before) is loaded
    for generated, hbm in ((1, 3840), (189, 4096)):
        req.output_ids = range(generated)
        result = types.SimpleNamespace(device_prefix_len=hbm, host_hit_length=0)
        original.return_value = result
        assert wrapper.match(None, req, result) is result
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "total_tokens=4031 hit_hbm_tokens=0 hit_external_tokens=3840" in info[0]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert not debug
    assert len(caplog.records) == 1
    assert original.call_count == 3


def test_new_request_with_reused_id_is_not_suppressed(setup_patch, caplog):
    _, _, Wrapper, original, req = setup_patch
    wrapper = Wrapper()
    result = types.SimpleNamespace(device_prefix_len=0)
    original.return_value = result
    wrapper.match(None, req, result)
    replacement = types.SimpleNamespace(
        rid=req.rid, origin_input_ids=range(128), output_ids=[]
    )
    wrapper.match(None, replacement, result)
    assert len(caplog.records) == 2
    assert "total_tokens=128" in caplog.records[1].getMessage()


def test_match_errors_propagate_without_success_log(setup_patch, caplog):
    _, _, Wrapper, original, req = setup_patch
    original.side_effect = RuntimeError("lookup failed")
    with pytest.raises(RuntimeError, match="lookup failed"):
        Wrapper().match(None, req, object())
    assert not caplog.records


def test_missing_fields_do_not_break_match(setup_patch):
    module, _, Wrapper, original, _ = setup_patch
    assert Wrapper().match(None, object(), object()) is original.return_value
    module.logger.warning_once.assert_called_once()


def test_missing_wrapper_skips_install(setup_patch, caplog):
    module, Linker, _, _, _ = setup_patch
    module.importlib.import_module.return_value = types.SimpleNamespace()
    module.install_cache_match_logging()
    assert "cache-match logging skipped" in caplog.text


@pytest.fixture
def hicache_hooks(caplog, monkeypatch):
    class Batch:
        def prepare_for_extend(self):
            return self.reqs

    class Controller:
        dp_rank = 2

        def _page_transfer(self, operation):
            return operation.read()

        def _storage_hit_query(self, operation):
            return operation.lookup()

    class Hybrid(Controller):
        def _page_transfer(self, operation):
            return super()._page_transfer(operation)

        def _storage_hit_query(self, operation, pp_rank=None):
            return operation.lookup(pp_rank)

    modules = {
        "sglang.srt.managers.schedule_batch": types.SimpleNamespace(
            ScheduleBatch=Batch
        ),
        "sglang.srt.managers.cache_controller": types.SimpleNamespace(
            HiCacheController=Controller
        ),
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller": types.SimpleNamespace(
            HybridCacheController=Hybrid
        ),
    }

    class Connector:
        @classmethod
        def from_hicache(cls, storage_config, pool):
            connector = cls()
            connector.tp_rank = storage_config.tp_rank
            connector.pp_rank = 0
            return connector

    module = types.SimpleNamespace(
        SglangUcmConnector=Connector,
        get_parallel=lambda: types.SimpleNamespace(dp_rank=1),
    )
    mod = load_source(
        "ucm/integration/sglang/patch/cache_logging.py",
        sys=sys,
        importlib=types.SimpleNamespace(import_module=Mock(return_value=module)),
        ContextVar=ContextVar,
    )
    caplog.set_level(logging.INFO, logger=mod.logger.name)
    mod.install_hicache_logging()
    installed = Connector.from_hicache.__func__
    mod.install_hicache_logging()
    assert Connector.from_hicache.__func__ is installed
    # The scheduler and controller may load after the patch entry point runs.
    for name, target in modules.items():
        monkeypatch.setitem(sys.modules, name, target)
    connector = Connector.from_hicache(
        storage_config=types.SimpleNamespace(tp_rank=0), pool=None
    )
    controller = Hybrid()
    controller.storage_backend = types.SimpleNamespace(connector=connector)
    batch = Batch()
    batch.tree_cache = types.SimpleNamespace(cache_controller=controller)
    return mod, controller, batch


def test_match_once_per_request_after_breakdown(hicache_hooks, caplog):
    _, _, batch = hicache_hooks
    req = types.SimpleNamespace(
        rid="r",
        origin_input_ids=range(200),
        cached_tokens_device=64,
        cached_tokens_host=32,
        cached_tokens_storage=16,
        _cache_breakdown_computed=False,
    )
    batch.reqs = [req]
    batch.prepare_for_extend()
    assert not caplog.records
    req._cache_breakdown_computed = True
    assert batch.prepare_for_extend() is batch.reqs
    req.cached_tokens_device = 112
    batch.prepare_for_extend()
    assert caplog.messages == [
        "[dp_rank=1 attn_dp_rank=2 tp_rank=0] [CacheMatch] request_id=r "
        "total_tokens=200 hit_hbm_tokens=64 hit_external_tokens=16 hit_host_tokens=32"
    ]


@pytest.mark.parametrize("propagate", [True, False])
def test_hybrid_load_failure_keeps_result_and_clears_request(
    hicache_hooks, caplog, propagate
):
    _, controller, _ = hicache_hooks

    def read():
        try:
            raise RuntimeError("wait failed: -50011")
        except RuntimeError:
            assert controller.storage_backend.connector._log_hicache_load_failure("kv")
            if propagate:
                raise
            return [False]

    op = types.SimpleNamespace(request_id="a", read=read)
    if propagate:
        with pytest.raises(RuntimeError, match="wait failed"):
            controller._page_transfer(op)
    else:
        assert controller._page_transfer(op) == [False]
    assert not controller.storage_backend.connector._log_hicache_load_failure("kv")
    assert len(caplog.records) == 1
    assert "[CacheLoad] load_failed request_id=a pool=kv" in caplog.messages[0]
    assert "error=RuntimeError('wait failed: -50011')" in caplog.messages[0]
    assert caplog.records[0].exc_info


def test_lookup_preserves_version_specific_arguments_and_errors(hicache_hooks, caplog):
    _, controller, _ = hicache_hooks
    op = types.SimpleNamespace(
        request_id="b", lookup=Mock(side_effect=RuntimeError("lookup"))
    )
    with pytest.raises(RuntimeError, match="lookup"):
        controller._storage_hit_query(op, pp_rank=3)
    op.lookup.assert_called_once_with(3)
    assert "[CacheLookup] lookup_failed request_id=b" in caplog.messages[0]
    assert "error=RuntimeError('lookup')" in caplog.messages[0]


def test_skip_other_ranks_and_backends(hicache_hooks, caplog):
    _, controller, batch = hicache_hooks
    connector_cls = type(controller.storage_backend.connector)
    controller.storage_backend.connector = connector_cls.from_hicache(
        types.SimpleNamespace(tp_rank=1, dp_rank=1), None
    )
    batch.reqs = [
        types.SimpleNamespace(
            rid="r",
            origin_input_ids=[],
            cached_tokens_device=0,
            cached_tokens_host=0,
            cached_tokens_storage=0,
        )
    ]
    batch.prepare_for_extend()
    controller.storage_backend = object()
    batch.prepare_for_extend()
    assert not caplog.records
