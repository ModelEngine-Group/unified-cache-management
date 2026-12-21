import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def patched_ascend():
    return _load_ascend_patch("v0300")


def _load_ascend_patch(version):
    hooks = {}
    utils = ModuleType("ucm.integration.vllm.patch.utils")

    def when_imported(name):
        def register(callback):
            hooks[name] = callback
            return callback

        return register

    utils.when_imported = when_imported
    utils.patch_or_inject = setattr
    logger = ModuleType("ucm.logger")
    logger.init_logger = MagicMock(return_value=MagicMock())
    path = (
        Path(__file__).parents[3]
        / f"ucm/integration/vllm/patch/{version}/vllm_ascend"
        / "mamba_block_aligned_split_patch.py"
    )
    spec = importlib.util.spec_from_file_location("ucm_mamba_split_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {utils.__name__: utils, logger.__name__: logger}):
        spec.loader.exec_module(module)

    def old_split(self, request, num_new_tokens, nlc=0, nec=0):
        return num_new_tokens

    ascend = SimpleNamespace(
        Scheduler=type("Scheduler", (), {"_mamba_block_aligned_split": old_split}),
        _mamba_block_aligned_split=old_split,
        _original_mamba_block_aligned_split=MagicMock(return_value=17),
        _get_sparse_index_kpool=lambda config: 4 if config.sparse else None,
        _skips_eagle_block_drop=lambda config: config is None
        or (config.is_kv_producer and not config.is_kv_consumer),
    )
    hook = hooks["vllm_ascend.patch.platform.patch_mamba_block_aligned_split"]
    hook(ascend)
    assert (
        ascend.Scheduler._mamba_block_aligned_split is ascend._mamba_block_aligned_split
    )
    return ascend, hook, module


def _scheduler(role="kv_both", sparse=True):
    config = (
        None
        if role is None
        else SimpleNamespace(
            kv_role=role,
            is_kv_consumer=role in ("kv_both", "kv_consumer"),
            is_kv_producer=role in ("kv_both", "kv_producer"),
        )
    )
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=config,
            model_config=SimpleNamespace(sparse=sparse),
        ),
        block_size=640,
        use_eagle=False,
        use_eagle_block_drop=False,
    )


def _request(computed=640, prompt=128359, total=128359):
    return SimpleNamespace(
        num_computed_tokens=computed,
        num_prompt_tokens=prompt,
        num_tokens=total,
    )


@pytest.mark.parametrize(
    "computed,local,external", [(640, 0, 0), (0, 640, 0), (0, 0, 640)]
)
@pytest.mark.parametrize("prompt", [128359, 640])
def test_continue_alignment_after_chunk_or_partial_hit(
    patched_ascend, computed, local, external, prompt
):
    ascend, _, _ = patched_ascend
    result = ascend.Scheduler._mamba_block_aligned_split(
        _scheduler(), _request(computed, prompt), 4096, local, external
    )
    assert result == 3840
    assert (computed + local + external + result) % 640 == 0


@pytest.mark.parametrize(
    "computed,local,external", [(1279, 0, 0), (0, 1279, 0), (0, 0, 1279), (1280, 0, 0)]
)
def test_preserve_final_token_verifier_and_decode(
    patched_ascend, computed, local, external
):
    ascend, _, _ = patched_ascend
    result = ascend.Scheduler._mamba_block_aligned_split(
        _scheduler(), _request(computed, 1280, 1280), 8, local, external
    )
    assert result == 8
    ascend._original_mamba_block_aligned_split.assert_not_called()


@pytest.mark.parametrize("role", ["kv_both", "kv_consumer", "kv_producer", None])
def test_nonsparse_prefill_preserves_upstream_flags(patched_ascend, role):
    ascend, _, _ = patched_ascend
    scheduler = _scheduler(role, sparse=False)
    scheduler.use_eagle = scheduler.use_eagle_block_drop = True
    observed = []

    def upstream(*args):
        observed.append((scheduler.use_eagle, scheduler.use_eagle_block_drop))
        return 17

    ascend._original_mamba_block_aligned_split.side_effect = upstream
    assert ascend._mamba_block_aligned_split(scheduler, _request(), 4096) == 17
    expected = role in ("kv_both", "kv_consumer")
    assert observed == [(expected, expected)]
    assert scheduler.use_eagle and scheduler.use_eagle_block_drop


@pytest.mark.parametrize("role", ["kv_both", "kv_consumer"])
@pytest.mark.parametrize("external,expected", [(0, False), (640, True)])
def test_nonsparse_cold_prefill_suppresses_backoff_with_partial_hit(
    patched_ascend, role, external, expected
):
    ascend, _, _ = patched_ascend
    scheduler = _scheduler(role, sparse=False)
    scheduler.use_eagle = scheduler.use_eagle_block_drop = True
    scheduler.mamba_partial_cache_hit = True
    observed = []

    def upstream(*args):
        observed.append((scheduler.use_eagle, scheduler.use_eagle_block_drop))
        return 17

    ascend._original_mamba_block_aligned_split.side_effect = upstream
    assert (
        ascend._mamba_block_aligned_split(scheduler, _request(), 4096, 0, external)
        == 17
    )
    assert observed == [(expected, expected)]
    assert scheduler.use_eagle and scheduler.use_eagle_block_drop


def test_restore_drop_flags_on_upstream_error(patched_ascend):
    ascend, _, _ = patched_ascend
    scheduler = _scheduler("kv_producer", sparse=False)
    scheduler.use_eagle = scheduler.use_eagle_block_drop = True
    ascend._original_mamba_block_aligned_split.side_effect = RuntimeError("test error")
    with pytest.raises(RuntimeError, match="test error"):
        ascend._mamba_block_aligned_split(scheduler, _request(), 4096)
    assert scheduler.use_eagle and scheduler.use_eagle_block_drop


def test_registration_is_idempotent(patched_ascend):
    ascend, hook, _ = patched_ascend
    original = ascend.Scheduler._mamba_block_aligned_split
    hook(ascend)
    assert ascend.Scheduler._mamba_block_aligned_split is original


def _kpool_scheduler(managers, block_size=640, hash_block_size=128):
    scheduler = _scheduler("kv_both", sparse=True)
    scheduler.block_size = block_size
    scheduler.hash_block_size = hash_block_size
    scheduler.mamba_partial_cache_hit = True
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=tuple(managers))
    )
    return scheduler


def _mamba_manager(use_eagle, drop_eagle_checkpoint_block=True):
    return SimpleNamespace(
        use_eagle=use_eagle,
        drop_eagle_checkpoint_block=drop_eagle_checkpoint_block,
    )


def _split_points(ascend, scheduler, prompt):
    request = _request(computed=0, prompt=prompt, total=prompt)
    points = [0]
    while request.num_computed_tokens < prompt:
        num_new = ascend.Scheduler._mamba_block_aligned_split(
            scheduler, request, prompt - request.num_computed_tokens, 0, 0
        )
        assert num_new > 0
        request.num_computed_tokens += num_new
        points.append(request.num_computed_tokens)
    return points


@pytest.mark.parametrize("version,expected", [("0.30.0", True), ("0.32.0", False)])
def test_legacy_tail_rule_follows_vllm_version(patched_ascend, version, expected):
    _, _, module = patched_ascend
    with patch.dict(sys.modules, {"vllm": SimpleNamespace(__version__=version)}):
        assert module._legacy_tail_rule() is expected


@pytest.mark.parametrize(
    "eagle_bits,expected",
    [
        ((False, False), [0, 1280, 1792, 1800]),
        ((True, True), [0, 1280, 1664, 1800]),
        ((False, True), [0, 1280, 1800]),
    ],
)
def test_kpool_tail_stop_follows_manager_eagle_bit(
    patched_ascend, eagle_bits, expected
):
    ascend, _, module = patched_ascend
    module._LEGACY_TAIL_RULE = True
    scheduler = _kpool_scheduler([_mamba_manager(bit) for bit in eagle_bits])
    assert _split_points(ascend, scheduler, 1800) == expected


@pytest.mark.parametrize(
    "prompt,block_size,expected",
    [
        (2048, 896, [0, 1792, 2048]),
        (1800, 896, [0, 1792, 1800]),
    ],
)
def test_kpool_skips_tail_stop_ucm_cannot_key(
    patched_ascend, prompt, block_size, expected
):
    ascend, _, module = patched_ascend
    module._LEGACY_TAIL_RULE = True
    scheduler = _kpool_scheduler([_mamba_manager(False)], block_size=block_size)
    assert _split_points(ascend, scheduler, prompt) == expected


def test_kpool_tail_stop_keeps_checkpoint_rule_on_032(patched_ascend):
    ascend, _, module = patched_ascend
    module._LEGACY_TAIL_RULE = False
    module.get_mamba_prefill_checkpoint_position = (
        lambda num_tokens, hash_block_size, drop_eagle_block: max(
            (num_tokens - 1) // hash_block_size * hash_block_size
            - (hash_block_size if drop_eagle_block else 0),
            0,
        )
    )
    scheduler = _kpool_scheduler([_mamba_manager(False)])
    assert _split_points(ascend, scheduler, 1800) == [0, 1280, 1664, 1800]


def _checkpoint_position(
    num_tokens, block_size, drop_eagle_block, num_hash_lookahead_tokens=0
):
    reserved = block_size if drop_eagle_block else max(1, num_hash_lookahead_tokens)
    return max(num_tokens - reserved, 0) // block_size * block_size


@pytest.fixture
def ascend_034():
    ascend, _, module = _load_ascend_patch("v0340")
    ascend._using_kv_store = lambda config: False
    module.get_mamba_prefill_checkpoint_position = _checkpoint_position
    return ascend


@pytest.mark.parametrize(
    "prompt,role,drop,lookahead,expected",
    [
        (11443, "kv_both", False, 1, 10880),
        (5120, "kv_both", False, 1, 4480),
        (5121, "kv_both", False, 2, 4480),
        (11443, "kv_both", True, 0, 10240),
        (11443, "kv_producer", True, 0, 10880),
    ],
)
def test_kpool_checkpoint_on_034(ascend_034, prompt, role, drop, lookahead, expected):
    scheduler = _scheduler(role)
    scheduler.mamba_partial_cache_hit = False
    scheduler.use_eagle = True
    scheduler.use_eagle_block_drop = drop
    scheduler.num_hash_lookahead_tokens = lookahead
    assert _split_points(ascend_034, scheduler, prompt) == [0, expected, prompt]


def test_kpool_partial_hit_on_034(ascend_034):
    scheduler = _kpool_scheduler([_mamba_manager(True)])
    scheduler.use_eagle = True
    scheduler.use_eagle_block_drop = True
    assert _split_points(ascend_034, scheduler, 1800) == [0, 1280, 1664, 1800]
