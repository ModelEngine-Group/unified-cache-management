"""Post-match logging preserves results and observes synchronized token counts."""

import logging
import sys
import types
from contextvars import ContextVar
from functools import wraps
from unittest.mock import Mock

import pytest
from common.sglang_utils import load_source, metrics_module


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
def hicache_hooks(caplog, monkeypatch, request):
    class Batch(types.SimpleNamespace):
        def prepare_for_extend(self):
            return self.reqs

    class Controller(types.SimpleNamespace):
        def _page_transfer(self, operation):
            return operation.read()

    class Hybrid(Controller):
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
    mod = load_source(
        "ucm/integration/sglang/patch/cache_logging.py",
        sys=sys,
        register_post_import_hook=lambda hook, path: hook(modules[path]),
    )
    caplog.set_level(logging.INFO, logger=mod.logger.name)
    module = load_source(
        "ucm/integration/sglang/ucm_connector.py",
        definitions={"SglangUcmConnector"},
        get_parallel=lambda: types.SimpleNamespace(dp_rank=1),
        measure_io=metrics_module.measure_io,
        logger=mod.logger,
        ContextVar=ContextVar,
    )
    monkeypatch.setitem(sys.modules, "ucm.integration.sglang.ucm_connector", module)
    version = getattr(request, "param", "0.5.22+build")
    if version is not None:
        for _ in range(2):
            mod.install_hicache_logging(version)

    config = types.SimpleNamespace(
        tp_rank=0, tp_size=2, model_name="m", is_mla_model=False
    )
    pool = Mock(page_size=1)
    pool.get_page_buffer_meta.return_value = ([123, 456], [16, 16])
    connector = module.SglangUcmConnector(Mock(), pool, config, [])
    controller = Hybrid(
        dp_rank=2,
        storage_config=config,
        storage_backend=types.SimpleNamespace(connector=connector),
    )
    batch = Batch(tree_cache=types.SimpleNamespace(cache_controller=controller))
    return version, controller, batch


@pytest.mark.parametrize(
    "skip", [None, "tp_rank", "pp_rank", "attn_cp_rank", "other_backend"]
)
def test_hicache_match_logging(hicache_hooks, caplog, skip):
    _, controller, batch = hicache_hooks
    if skip == "other_backend":
        controller.storage_backend = object()
    elif skip == "attn_cp_rank":
        controller.storage_config.attn_cp_rank = 1
    elif skip:
        setattr(controller.storage_backend.connector, skip, 1)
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
    if skip:
        assert not caplog.records
        return
    req.cached_tokens_device = 112
    batch.prepare_for_extend()
    assert caplog.messages == [
        "[dp_rank=1 attn_dp_rank=2 tp_rank=0] [CacheMatch] request_id=r "
        "total_tokens=200 hit_hbm_tokens=64 hit_external_tokens=16 hit_host_tokens=32"
    ]


@pytest.mark.parametrize(
    "hicache_hooks, stage, traceback",
    [
        ("0.5.20", "submit", True),
        ("0.5.21.post1", "submit", True),
        ("0.5.22+build", "prepare", False),
        ("0.5.22+build", "submit", False),
        ("0.5.22+build", "wait", True),
        (None, "wait", True),
    ],
    indirect=["hicache_hooks"],
)
def test_load_error_at_storage_boundary(hicache_hooks, caplog, stage, traceback):
    version, controller, _ = hicache_hooks
    connector = controller.storage_backend.connector
    connector.tp_rank = 1  # Match filtering must not suppress failures.
    error = RuntimeError("failed: -50011")
    {
        "prepare": connector.mem_pool_host.get_page_buffer_meta,
        "submit": connector.store.load_data,
        "wait": connector.store.wait,
    }[stage].side_effect = error
    op = types.SimpleNamespace(
        request_id="a", read=lambda: connector.batch_get_v1(["k"], [0])
    )
    if stage == "wait":
        assert controller._page_transfer(op) == [False]
    else:
        with pytest.raises(RuntimeError) as caught:
            controller._page_transfer(op)
        assert caught.value is error
    assert connector.request_log_context.get() is None
    prefix = (
        "[dp_rank=1 attn_dp_rank=2 tp_rank=1] [CacheLoad] load_failed request_id=a"
        if version
        else "UnifiedCache load failed"
    )
    assert caplog.messages == [f"{prefix} pool=kv stage={stage} error={error!r}"]
    assert bool(caplog.records[0].exc_info) == traceback


@pytest.mark.parametrize(
    "name, stage, message",
    [
        ("missing", "prepare", "Unregistered UCM hybrid pool: missing"),
        ("swa", "prepare", "host indices"),
        ("mamba", "prepare", "host indices"),
        ("mamba", "wait", "wait"),
        ("mamba", "restore", "restore"),
    ],
)
def test_hicache_v2_load_failure(hicache_hooks, caplog, name, stage, message):
    _, controller, _ = hicache_hooks
    connector = controller.storage_backend.connector
    pool, store = connector.mem_pool_host, connector.store
    if name != "missing":
        connector.registered_pools[name] = pool
        connector.pool_components[name] = [(store, 16)]
    connector.flattened_pools.add("mamba")
    transfer = types.SimpleNamespace(name=name, keys=["k"], host_indices=[])
    if stage != "prepare":
        transfer.host_indices = [types.SimpleNamespace(item=lambda: 0)]
        page = pool.get_dummy_flat_data_page.return_value
        page.numel.return_value = 4
        page.element_size.return_value = 4
        failure = store.wait if stage == "wait" else pool.set_from_flat_data_page
        failure.side_effect = RuntimeError(message)
    op = types.SimpleNamespace(
        request_id="a", read=lambda: connector.batch_io_v2([transfer], False)
    )
    if stage == "wait":
        error = store.wait.side_effect
        assert controller._page_transfer(op) == {name: [False]}
        pool.set_from_flat_data_page.assert_not_called()
    else:
        error_type = ValueError if stage == "prepare" else RuntimeError
        with pytest.raises(error_type, match=message) as caught:
            controller._page_transfer(op)
        error = caught.value
    assert len(caplog.records) == 1
    expected = f"request_id=a pool={name} stage={stage} error={error!r}"
    assert f"[CacheLoad] load_failed {expected}" in caplog.messages[0]
    assert bool(caplog.records[0].exc_info) == (stage == "wait")


@pytest.mark.parametrize("hicache_hooks", ["0.5.21", "0.5.22"], indirect=True)
def test_lookup_preserves_version_specific_arguments_and_errors(hicache_hooks, caplog):
    _, controller, _ = hicache_hooks
    connector = controller.storage_backend.connector
    connector.store.lookup_on_prefix.side_effect = RuntimeError("lookup")
    op = types.SimpleNamespace(
        request_id="b",
        lookup=Mock(side_effect=lambda pp: connector.batch_exists(["k"])),
    )
    with pytest.raises(RuntimeError, match="lookup"):
        controller._storage_hit_query(op, pp_rank=3)
    op.lookup.assert_called_once_with(3)
    assert "[CacheLookup] lookup_failed request_id=b" in caplog.messages[0]
    assert "error=RuntimeError('lookup')" in caplog.messages[0]
    assert not caplog.records[0].exc_info
    assert connector.request_log_context.get() is None


@pytest.mark.parametrize("deferred", [False, True])
def test_hicache_logging_callback_failure_is_nonfatal(caplog, deferred):
    class ReadOnly(type):
        def __setattr__(cls, name, value):
            raise TypeError("read-only class")

    class Batch(metaclass=ReadOnly):
        def prepare_for_extend(self):
            return "original"

    target = types.ModuleType("sglang.srt.managers.schedule_batch")
    target.ScheduleBatch = Batch
    hooks = []

    def register(hook, path):
        module = target if path == target.__name__ else types.ModuleType(path)
        if deferred:
            hooks.append((hook, module))
        else:
            hook(module)

    module = load_source(
        "ucm/integration/sglang/patch/cache_logging.py",
        register_post_import_hook=register,
    )
    caplog.set_level(logging.ERROR, logger=module.logger.name)
    module.install_hicache_logging("1.0.0")
    if deferred:
        assert not caplog.records
        for hook, target in hooks:
            hook(target)
    assert Batch().prepare_for_extend() == "original"
    assert len(caplog.records) == 1
    assert isinstance(caplog.records[0].exc_info[1], TypeError)
    assert "continuing" in caplog.messages[0]
