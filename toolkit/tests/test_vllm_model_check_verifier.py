# SPDX-License-Identifier: MIT
"""CPU regression tests for the MRV2 restore checks, without a vLLM install."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ucm_toolkit.tools.vllm_model_check import verifier

FULL = "model.layers.0.attn"
WINDOW = "model.layers.1.attn"


class MambaSpec:
    block_size = 4
    has_layer_views = True
    mamba_cache_mode = "align"


@pytest.fixture
def restore(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.v1.kv_cache_interface", NS(MambaSpec=MambaSpec)
    )
    full = NS(block_size=4, sliding_window=None, has_layer_views=True)
    window = NS(block_size=4, sliding_window=6, has_layer_views=True)
    group = NS(
        layer_names=[FULL, WINDOW],
        kv_cache_spec=NS(kv_cache_specs={FULL: full, WINDOW: window}),
    )
    config = NS(num_blocks=8, kv_cache_groups=[group], prefix_cacheable_group_ids=(0,))
    views = {
        name: torch.arange(32, dtype=torch.uint8).reshape(8, 4)
        for name in group.layer_names
    }
    cold = ([1, 2, 3],)
    snapshots = verifier.snapshot_cold_blocks(config, views, cold, device_type="cuda")
    for tensor in views.values():
        tensor[4:7].copy_(tensor[1:4])
    return dict(
        worker_config=config,
        cold_block_snapshots=snapshots,
        cold_tables=cold,
        hot_views=views,
        hot_tables=([4, 5, 6, 7],),
        hit_tokens=12,
        hot_load_step_end=16,
        dcp_size=1,
        device_type="cuda",
        world_rank=1,
        require_state_targets=True,
    )


def test_mixed_group_checks_full_prefix_and_only_live_window(restore):
    views = restore["hot_views"]
    views[WINDOW][4].zero_()
    views[WINDOW][5, :2].zero_()
    assert verifier.verify_cold_vs_hot(**restore) == (5, 18)
    views[WINDOW][5, 2] ^= 1
    with pytest.raises(AssertionError, match="wa_1"):
        verifier.verify_cold_vs_hot(**restore)
    views[WINDOW][5, 2] ^= 1
    views[FULL][4, 0] ^= 1
    with pytest.raises(AssertionError, match="fa_0"):
        verifier.verify_cold_vs_hot(**restore)


@pytest.mark.parametrize("side", ["cold", "hot"])
@pytest.mark.parametrize("bad", [0, -1, 8, None])
def test_required_block_cannot_disappear(restore, side, bad):
    table = restore[side + "_tables"][0]
    if bad is None:
        del table[2:]  # Remove the last hit block and any scheduled suffix.
    else:
        table[1] = bad
    with pytest.raises(AssertionError, match=f"invalid {side} block"):
        verifier.plan_hot_load(**restore)


def test_sliding_window_allows_only_evicted_holes(restore):
    restore["worker_config"].kv_cache_groups[0].layer_names = [WINDOW]
    restore["cold_tables"][0][0] = restore["hot_tables"][0][0] = 0
    assert verifier.verify_cold_vs_hot(**restore) == (2, 6)
    restore["hot_tables"][0][1] = 0
    with pytest.raises(AssertionError, match="wa_1"):
        verifier.plan_hot_load(**restore)


def test_window_spanning_kernel_rows_uses_live_views(restore):
    config = restore["worker_config"]
    config.kv_cache_groups[0].layer_names = [WINDOW]
    tensor = restore["hot_views"][WINDOW].reshape(16, 2)
    restore["hot_views"][WINDOW] = tensor
    restore["cold_block_snapshots"] = verifier.snapshot_cold_blocks(
        config, restore["hot_views"], restore["cold_tables"], device_type="cuda"
    )
    tensor[10].zero_()  # First half of block 5 lies outside the six-token tail.
    plan = verifier.plan_hot_load(**restore)
    assert plan.verify_restored() == (2, 6)
    tensor[11, 0] ^= 1
    with pytest.raises(AssertionError, match="wa_1"):
        plan.verify_layer(WINDOW)


def test_speculative_retention_and_evictable_boundary(restore):
    group = restore["worker_config"].kv_cache_groups[0]
    group.layer_names = [WINDOW]
    spec = group.kv_cache_spec.kv_cache_specs[WINDOW]
    spec.sliding_window = 5
    spec.num_retained_tokens = 4
    restore["hot_tables"][0][1] = 0
    assert verifier.verify_cold_vs_hot(**restore) == (1, 4)
    spec.num_retained_tokens = 6
    with pytest.raises(AssertionError, match="wa_1"):
        verifier.plan_hot_load(**restore)
    restore["hot_tables"][0][1] = 5
    assert verifier.verify_cold_vs_hot(**restore) == (2, 6)


def test_duplicate_physical_block_is_not_two_hits(restore):
    restore["hot_tables"][0][1] = restore["hot_tables"][0][0]
    with pytest.raises(AssertionError, match="Duplicate hot block"):
        verifier.plan_hot_load(**restore)


def test_incomplete_layer_coverage_and_late_overwrite(restore):
    plan = verifier.plan_hot_load(**restore)
    plan.verify_layer(FULL)
    plan.verify_layer(FULL)
    with pytest.raises(AssertionError, match="missing_layers=.*layers.1"):
        plan.finish()
    plan.verify_layer(WINDOW)
    restore["hot_views"][FULL][4, 0] ^= 1
    with pytest.raises(AssertionError, match="fa_0"):
        plan.finish()


def test_missing_component_or_snapshot(restore):
    snapshots = restore["cold_block_snapshots"]
    snapshots[FULL, 1, 1] = snapshots[FULL, 0, 1]
    with pytest.raises(AssertionError, match="Missing hot KV component"):
        verifier.plan_hot_load(**restore)
    del snapshots[FULL, 1, 1], snapshots[FULL, 0, 2]
    with pytest.raises(AssertionError, match="Missing cold snapshot"):
        verifier.plan_hot_load(**restore)


def test_target_and_draft_have_separate_waits(restore):
    restore["draft_layer_names"] = frozenset({WINDOW})
    restore["hot_views"][WINDOW][6].fill_(0xA5)
    target = verifier.plan_hot_load(**restore)
    target.verify_layer(FULL)
    assert target.finish() == (3, 12)
    draft = verifier.plan_hot_load(**restore, draft=True)
    restore["hot_views"][WINDOW][6].copy_(restore["hot_views"][WINDOW][3])
    draft.verify_layer(WINDOW)
    assert draft.finish() == (2, 6)


def test_state_checkpoint_and_running_slot(restore):
    group = restore["worker_config"].kv_cache_groups[0]
    group.layer_names = [FULL]
    group.kv_cache_spec = MambaSpec()
    restore["cold_state_blocks"] = {0: 3}
    state = restore["hot_views"][FULL]
    state[7].copy_(state[6])
    assert verifier.verify_cold_vs_hot(**restore) == (2, 8)
    state[7].zero_()
    with pytest.raises(AssertionError, match="state_run"):
        verifier.verify_cold_vs_hot(**restore)


def test_worker_checks_before_next_wait_even_after_spec_merge(restore, monkeypatch):
    # Load the real worker loop in isolation. Only the engine imports and the
    # transfer hooks are substitutes, all reads use live PyTorch storage.
    waits = []
    views = restore["hot_views"]
    views[FULL][4].fill_(0xA5)

    def wait(name):
        waits.append(name)
        if name == WINDOW:
            views[FULL][4].copy_(views[FULL][1])

    connector = NS(wait_for_layer_load=wait, save_kv_layer=lambda *args: None)
    imports = {
        "vllm.config": NS(set_current_vllm_config=None),
        "vllm.v1.outputs": NS(make_empty_encoder_model_runner_output=None),
        "vllm.v1.worker.worker_base": NS(CompilationTimes=None, WorkerBase=object),
        "vllm.distributed.kv_transfer": NS(get_kv_transfer_group=lambda: connector),
    }
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        f"{verifier.__package__}.worker", Path(verifier.__file__).with_name("worker.py")
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    worker = object.__new__(module.ModelCheckWorker)
    worker.rank = 1
    worker.args = NS(connector="v1", dcp=1, verify_load_guards=False)
    worker.vllm_config = worker.model = None
    worker.model_config = NS(hf_text_config=NS())
    worker.device_config = NS(device_type="cuda")
    worker.config = restore["worker_config"]
    group = worker.config.kv_cache_groups[0]
    specs = group.kv_cache_spec.kv_cache_specs
    monkeypatch.setattr(
        module.native_cache, "collect_specs", lambda *args: (specs, {}, set())
    )
    worker.get_kv_cache_spec()
    group.kv_cache_spec = specs[WINDOW]
    worker.views = views
    worker.native_v1 = True
    worker.checked = set()
    worker.phase = "hot"
    worker.expected_hit = 12
    worker.cold_tables = restore["cold_tables"]
    worker.cold_snapshots = restore["cold_block_snapshots"]
    worker.state_blocks = {}
    worker.verified_bytes = worker.verified_slices = 0
    output = NS(model_check_requests=[("hot-1", 12, 16, restore["hot_tables"], ())])
    with pytest.raises(AssertionError, match="fa_0"):
        worker._run_layers(output, draft=False)
    assert waits == [FULL]
    assert not worker.checked

    views[FULL][4].copy_(views[FULL][1])
    worker._run_layers(output, draft=False)
    assert worker.checked == {False}
    assert (worker.verified_slices, worker.verified_bytes) == (5, 18)


def test_mock_store_implements_the_v1_store_interface():
    """The mock Store must stay a drop-in for the connector's Store calls."""
    from ucm_toolkit.tools.vllm_model_check.diagnostics import mock_store

    from ucm.store.ucmstore_v1 import UcmKVStoreBaseV1

    assert issubclass(mock_store.MockStoreV1, UcmKVStoreBaseV1)
    missing = sorted(
        name
        for name in UcmKVStoreBaseV1.__abstractmethods__
        if not callable(getattr(mock_store.MockStoreV1, name, None))
    )
    assert not missing, f"MockStoreV1 does not implement: {missing}"
    for name in ("get_unhealthy_layers", "set_bypassed_layers"):
        assert callable(getattr(mock_store.MockStoreV1, name, None))


def test_default_32k_tail_schedule_and_max_model_len_cap():
    from ucm_toolkit.tools.vllm_model_check import run

    for alignment in (16, 128, 1024, 8192):
        tokens, batch, hit = run.resolve_schedule_plan(
            requested_tokens=run.DEFAULT_TOKENS,
            requested_batch=run.DEFAULT_BATCH_TOKENS,
            hit_alignment=alignment,
            prefix_percent=75,
            max_model_len=run.DEFAULT_TOKENS + 16,
        )
        assert (tokens, batch, hit) == (32783, 8192, 24576)

    assert run.resolve_schedule_plan(
        requested_tokens=run.DEFAULT_TOKENS,
        requested_batch=run.DEFAULT_BATCH_TOKENS,
        hit_alignment=8192,
        prefix_percent=None,
        max_model_len=run.DEFAULT_TOKENS + 16,
    ) == (32783, 8192, 32768)

    # Cap to max_position_embeddings - 16 when the model context is smaller than 32K.
    assert run.resolve_schedule_plan(
        requested_tokens=run.DEFAULT_TOKENS,
        requested_batch=run.DEFAULT_BATCH_TOKENS,
        hit_alignment=128,
        prefix_percent=75,
        max_model_len=16384,
    ) == (16368, 8192, 12160)

    run.verify_prefill_steps(
        [8192, 16384, 24576, 32768, 32783],
        total_tokens=32783,
        batch_tokens=8192,
        expected_hit=24576,
        has_mamba_layers=False,
        has_state_checkpoint=False,
    )
    with pytest.raises(AssertionError, match="missed checkpoint"):
        run.verify_prefill_steps(
            [8192, 16384, 24000, 32192, 32783],
            total_tokens=32783,
            batch_tokens=8192,
            expected_hit=24576,
            has_mamba_layers=True,
            has_state_checkpoint=False,
        )
