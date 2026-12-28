# SPDX-License-Identifier: MIT
"""The model check: its case spec, its entry point and its CPU restore checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ucm_toolkit.tools.vllm_model_check import run, spec

# The restore checks read live torch tensors; the spec and entry-point tests do
# not, so torch, numpy and the verifier are imported only when all are present.
if (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("numpy") is not None
):
    import torch
    from ucm_toolkit.tools.vllm_model_check import verifier
else:
    torch = verifier = None


# The case spec is the tool's only extension point, so its rules are pinned.
MINIMAL = """platform: ascend
profile: a2
ascend_soc: A2
cases:
  - model: {name: m1, repo: r1}
"""


@pytest.fixture
def model_root(tmp_path):
    """A provisioned metadata root with one verified snapshot per platform."""
    root = tmp_path / "models"
    payload = b'{"architectures": ["Dummy"]}'
    manifest = {}
    for platform in ("ascend", "cuda"):
        snapshot = root / platform / "m1"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(payload)
        manifest[f"{platform}/m1"] = {
            "files_sha256": {"config.json": hashlib.sha256(payload).hexdigest()}
        }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _rule(name):
    """The (kind, default, choices) of one spec field, wherever it is declared."""
    for cls in (*spec.GROUP_CONFIGS.values(), spec.ModelCheckConfig):
        rules = spec.spec_fields(cls)
        if name in rules:
            return rules[name]
    raise KeyError(name)


def _case(**overrides):
    """One case exactly as load_cases_spec builds it, without a YAML round trip."""
    model = spec.ModelCaseConfig(
        name=overrides.pop("model", "m1"),
        repo=overrides.pop("model_repo", "r1"),
        revision=overrides.pop("model_revision", "master"),
        draft=overrides.pop("model_draft", None),
    )
    variant = overrides.pop("variant", "")
    ucm_extra = overrides.pop("ucm_extra", {})
    values = {group: {} for group in spec.GROUP_CONFIGS}
    root = {}
    for name, value in overrides.items():
        for group, cls in spec.GROUP_CONFIGS.items():
            if name in spec.spec_fields(cls):
                values[group][name] = value
                break
        else:
            root[name] = value
    return spec.ModelCheckConfig(
        model=model,
        variant=variant,
        vllm=spec.VllmCaseConfig(**values["vllm"]),
        ucm=spec.UcmCaseConfig(**values["ucm"], extra=ucm_extra),
        model_check=spec.ModelCheckCaseConfig(**values["model_check"]),
        **root,
    )


def _write(tmp_path, text):
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _load(tmp_path, text):
    pytest.importorskip("yaml")
    return spec.load_cases_spec(_write(tmp_path, text))


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("connector", "v2", "v2"),
        ("tokens", "32K", 32 * 1024),
        ("tokens", 4096, 4096),
        ("max_num_batched_tokens", "8k", 8 * 1024),
        ("prefix_percent", 75, 75),
        ("block_size", 128, 128),
        ("cp_kv_cache_interleave_size", "auto", "auto"),
        ("cp_kv_cache_interleave_size", 8, 8),
        ("cp_kv_cache_interleave_size", "8", 8),
        ("ucm_config", "/tmp/ucm.yaml", Path("/tmp/ucm.yaml")),
        ("speculative_config", '{"method": "dspark"}', {"method": "dspark"}),
        ("speculative_config", {"method": "dspark"}, {"method": "dspark"}),
        ("mamba_cache_mode", "align", "align"),
        ("dtype", "bfloat16", "bfloat16"),
        ("pp_partition", "20,20", "20,20"),
        ("enable_expert_parallel", True, True),
        ("trust_remote_code", True, True),
    ],
)
def test_known_values_are_coerced(name, value, expected):
    kind, _, choices = _rule(name)
    assert spec._coerce(name, kind, value, choices) == expected


@pytest.mark.parametrize(
    "name, value",
    [
        ("connector", "v3"),
        ("tokens", True),
        ("tokens", 1.5),
        ("prefix_percent", "75"),
        ("prefix_percent", True),
        ("block_size", "128"),
        ("cp_kv_cache_interleave_size", 0),
        ("cp_kv_cache_interleave_size", False),
        ("speculative_config", "{not json}"),
        ("speculative_config", [1, 2]),
        ("mamba_cache_mode", "sometimes"),
        ("enable_expert_parallel", 1),
    ],
)
def test_unknown_values_are_rejected(name, value):
    kind, _, choices = _rule(name)
    with pytest.raises(spec.SpecError):
        spec._coerce(name, kind, value, choices)


@pytest.mark.parametrize(
    "name, value",
    [("tokens", "many"), ("tokens", "12Q"), ("cp_kv_cache_interleave_size", "off")],
)
def test_unparsable_numbers_surface_as_a_value_error(name, value):
    # The numeric parsers still leak ValueError instead of SpecError; a spec
    # that names a non-number fails the case without the tool's own message.
    kind, _, choices = _rule(name)
    with pytest.raises(ValueError):
        spec._coerce(name, kind, value, choices)


def test_each_spec_field_belongs_to_exactly_one_block():
    blocks = {
        group: set(spec.spec_fields(cls)) for group, cls in spec.GROUP_CONFIGS.items()
    }
    blocks["file"] = set(spec.spec_fields(spec.ModelCheckConfig))
    names = [name for group in blocks.values() for name in group]
    assert len(names) == len(set(names))
    assert blocks["file"] == {"ascend_soc", "cuda_capability"}
    assert spec.CASE_KEYS == {"model", "variant", *spec.GROUP_CONFIGS}
    assert spec.SPEC_KEYS == {"platform", "profile", "cases", *blocks["file"]}


def test_model_block_reads_the_target_and_its_draft():
    model = spec._model_block(
        {"name": "m1", "repo": "r1", "draft": {"name": "d1", "repo": "rd"}},
        Path("s.yaml"),
        0,
    )
    assert model == spec.ModelCaseConfig(
        name="m1",
        repo="r1",
        revision="master",
        draft={"name": "d1", "repo": "rd", "revision": "master"},
    )


@pytest.mark.parametrize(
    "block",
    [
        None,
        "m1",
        {"name": "m1"},
        {"repo": "r1"},
        {"name": "m1", "repo": "r1", "extra": 1},
        {"name": "m1", "repo": "r1", "draft": "d1"},
        {"name": "m1", "repo": "r1", "draft": {"name": "d1"}},
        {"name": "m1", "repo": "r1", "draft": {"name": "d1", "repo": "rd", "x": 1}},
    ],
)
def test_model_block_rejects_incomplete_models(block):
    with pytest.raises(spec.SpecError):
        spec._model_block(block, Path("s.yaml"), 0)


def test_a_block_rejects_unknown_keys():
    with pytest.raises(spec.SpecError):
        spec._coerce_block(
            spec.VllmCaseConfig, {"nope": 1}, Path("s.yaml"), "case 0 vllm"
        )


def test_the_ucm_block_passes_unknown_keys_through():
    values, passthrough = spec._coerce_block(
        spec.UcmCaseConfig,
        {"connector": "v1", "use_layerwise": True, "ucm_connectors": [{"a": 1}]},
        Path("s.yaml"),
        "case 0 ucm",
    )
    assert values == {"connector": "v1"}
    assert passthrough == {"use_layerwise": True, "ucm_connectors": [{"a": 1}]}


def test_the_ucm_block_refuses_the_retired_patch_key():
    with pytest.raises(spec.SpecError):
        spec._coerce_block(
            spec.UcmCaseConfig,
            {"enable_ucm_patch": False},
            Path("s.yaml"),
            "case 0 ucm",
        )


def test_load_cases_spec_fills_defaults_and_platform_fields(tmp_path):
    loaded = _load(tmp_path, MINIMAL)
    assert loaded.platform == "ascend"
    assert loaded.profile == "a2"
    (case,) = loaded.cases
    assert case.model == spec.ModelCaseConfig(
        name="m1", repo="r1", revision="master", draft=None
    )
    assert case.variant == ""
    assert case.ascend_soc == "A2"
    assert case.cuda_capability is None
    assert case.model_check.tokens == spec.DEFAULT_TOKENS
    assert case.model_check.prefix_percent == 75
    assert case.vllm.tp == 1
    assert case.vllm.pp == 1
    assert case.vllm.pcp == 1
    assert case.vllm.dcp == 1
    assert case.vllm.max_num_batched_tokens == spec.DEFAULT_BATCH_TOKENS
    assert case.ucm.connector == "v1"
    assert case.ucm.extra == {}
    assert loaded.case_by_id("ascend-a2-m1") is case


def test_load_cases_spec_passes_the_ucm_block_through(tmp_path):
    loaded = _load(
        tmp_path,
        MINIMAL
        + """    ucm:
      connector: v1
      use_layerwise: false
      ucm_connectors:
        - ucm_connector_name: UcmPipelineStore
          ucm_connector_config:
            cache_rank_capacity_gb: 4
""",
    )
    (case,) = loaded.cases
    assert case.ucm.connector == "v1"
    assert case.ucm.extra == {
        "use_layerwise": False,
        "ucm_connectors": [
            {
                "ucm_connector_name": "UcmPipelineStore",
                "ucm_connector_config": {"cache_rank_capacity_gb": 4},
            }
        ],
    }


def test_load_cases_spec_defaults_the_profile(tmp_path):
    loaded = _load(
        tmp_path,
        "platform: cuda\ncases:\n  - model: {name: m1, repo: r1}\n",
    )
    assert loaded.profile == "custom"


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "platform: ascend\n",
        "platform: ascend\ncases: []\n",
        "platform: tpu\ncases:\n  - model: {name: m1, repo: r1}\n",
        "platform: ascend\nnope: 1\ncases:\n  - model: {name: m1, repo: r1}\n",
        "platform: ascend\ncases:\n  - model: {name: m1, repo: r1}\n    nope: 1\n",
        "platform: ascend\ncases:\n  - m1\n",
        "platform: ascend\ncases:\n  - model: {name: m1, repo: r1}\n    vllm: {nope: 1}\n",
        "platform: ascend\ncases:\n  - model: {name: m1, repo: r1}\n    vllm: [tp]\n",
        "platform: ascend\ncases:\n  - model: {name: m1, repo: r1}\n    ucm: 1\n",
    ],
)
def test_load_cases_spec_rejects_bad_documents(tmp_path, text):
    pytest.importorskip("yaml")
    with pytest.raises(spec.SpecError):
        spec.load_cases_spec(_write(tmp_path, text))


def test_case_id_skips_the_empty_parts():
    assert spec.case_id_of("ascend", "a2", _case(variant="")) == "ascend-a2-m1"
    assert spec.case_id_of("ascend", "a2", _case(variant="w4a8")) == (
        "ascend-a2-m1-w4a8"
    )


def test_case_by_id_reports_an_unknown_id():
    loaded = spec.CasesSpec(Path("s.yaml"), "ascend", "a2", (_case(),))
    with pytest.raises(spec.SpecError):
        loaded.case_by_id("ascend-a2-m2")


def test_resolve_local_model_verifies_the_snapshot(model_root):
    assert spec.resolve_local_model(model_root, "ascend", "m1") == (
        model_root / "ascend" / "m1"
    )


def test_resolve_local_model_skips_an_unknown_alias(model_root):
    with pytest.raises(spec.SkipCase):
        spec.resolve_local_model(model_root, "ascend", "other")


def test_resolve_local_model_needs_a_manifest(tmp_path):
    with pytest.raises(spec.SpecError):
        spec.resolve_local_model(tmp_path, "ascend", "m1")


def test_resolve_local_model_needs_a_config_hash(model_root):
    path = model_root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["ascend/m1"]["files_sha256"] = {}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(spec.SpecError):
        spec.resolve_local_model(model_root, "ascend", "m1")


def test_resolve_local_model_detects_a_changed_file(model_root):
    (model_root / "ascend" / "m1" / "config.json").write_bytes(b"{}")
    with pytest.raises(spec.SpecError):
        spec.resolve_local_model(model_root, "ascend", "m1")


def test_case_env_is_offline_and_keeps_the_layout_overrides(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/inherited")
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "stale")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    env = spec.case_env(_case(pp_partition="20,20", kv_layout=None, ssm_layout="align"))
    assert env["PYTHONPATH"].split(os.pathsep) == [str(spec.TOOLKIT_ROOT), "/inherited"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["MODELSCOPE_OFFLINE"] == "1"
    assert env["VLLM_PP_LAYER_PARTITION"] == "20,20"
    assert env["VLLM_SSM_CONV_STATE_LAYOUT"] == "align"
    assert "VLLM_KV_CACHE_LAYOUT" not in env


def test_build_args_resolves_the_model_and_device(model_root):
    args = spec.build_args("ascend", _case(ascend_soc="A2"), model_root, None)
    assert args.model.name == "m1"
    assert args.model_path == model_root / "ascend" / "m1"
    assert args.platform == "ascend"
    assert args.kv_device == "npu"
    assert args.ucm.connector == "v1"
    assert args.ucm.extra == {}


def test_build_args_moves_a_cpu_run_to_the_simulated_platform(model_root):
    args = spec.build_args("ascend", _case(ascend_soc="A2"), model_root, "cpu")
    assert args.platform == "ascend-sim"
    assert args.kv_device == "cpu"


def test_build_args_fills_the_draft_model_without_touching_the_case(model_root):
    case = _case(
        ascend_soc="A2",
        model_draft={"name": "m1", "repo": "r1"},
        speculative_config={"method": "dspark"},
    )
    args = spec.build_args("ascend", case, model_root, None)
    assert args.vllm.speculative_config == {
        "method": "dspark",
        "model": str(model_root / "ascend" / "m1"),
    }
    assert case.vllm.speculative_config == {"method": "dspark"}


def test_build_args_accepts_pp_with_a_shared_posix_backend(model_root):
    extra = {
        "ucm_connectors": [{"ucm_connector_config": {"store_pipeline": "Cache|Posix"}}]
    }
    args = spec.build_args(
        "ascend", _case(ascend_soc="A2", pp=2, ucm_extra=extra), model_root, None
    )
    assert args.vllm.pp == 2


@pytest.mark.parametrize(
    "platform, case, kv_device",
    [
        ("ascend", _case(), "cpu"),
        ("cuda", _case(), "cpu"),
        ("ascend", _case(ascend_soc="A2"), "cuda"),
        ("cuda", _case(cuda_capability="9.0"), "npu"),
        ("ascend", _case(cuda_capability="9.0"), None),
        ("cuda", _case(ascend_soc="A2"), None),
        ("ascend", _case(ascend_soc="A2", prefix_percent=0), None),
        ("ascend", _case(ascend_soc="A2", prefix_percent=100), None),
        ("ascend", _case(ascend_soc="A2", connector="v2"), None),
        (
            "ascend",
            _case(
                ascend_soc="A2",
                ucm_config="/tmp/ucm.yaml",
                ucm_extra={"use_layerwise": True},
            ),
            None,
        ),
        (
            "ascend",
            _case(
                ascend_soc="A2",
                pp=2,
                ucm_extra={
                    "ucm_connectors": [
                        {"ucm_connector_config": {"store_pipeline": "Cache"}}
                    ]
                },
            ),
            None,
        ),
    ],
)
def test_build_args_rejects_impossible_runs(model_root, platform, case, kv_device):
    with pytest.raises(spec.SpecError):
        spec.build_args(platform, case, model_root, kv_device)


@pytest.mark.parametrize(
    "case",
    [
        _case(ascend_soc="A2", model_draft={"name": "m1", "repo": "r1"}),
        _case(
            ascend_soc="A2",
            model_draft={"name": "m1", "repo": "r1"},
            speculative_config={"model": "somewhere"},
        ),
        _case(ascend_soc="A2", speculative_config={"model": "somewhere"}),
    ],
)
def test_build_args_rejects_a_misdeclared_draft(model_root, case):
    with pytest.raises(spec.SpecError):
        spec.build_args("ascend", case, model_root, None)


def test_worker_options_rebuilds_the_run_from_the_launch_payload(
    model_root, monkeypatch
):
    from dataclasses import asdict

    from ucm_toolkit.tools.vllm_model_check import case as case_module

    args = spec.build_args("ascend", _case(ascend_soc="A2", tp=2), model_root, None)
    monkeypatch.setenv("UCM_MODEL_CHECK_LAUNCH", json.dumps(asdict(args), default=str))
    rebuilt = case_module.worker_options()
    assert rebuilt.platform == args.platform
    assert rebuilt.kv_device == args.kv_device
    assert rebuilt.ucm.connector == args.ucm.connector
    assert rebuilt.vllm.tp == 2
    assert rebuilt.model.name == "m1"
    assert rebuilt.ucm.extra == args.ucm.extra


# The entry point runs cases concurrently and keeps the report shape.
SPEC = """platform: ascend
profile: a2
cases:
  - model: {name: m1, repo: r1}
  - model: {name: m2, repo: r2}
  - model: {name: m3, repo: r3}
"""


def _spec(tmp_path: Path):
    path = tmp_path / "spec.yaml"
    path.write_text(SPEC, encoding="utf-8")
    return run.load_cases_spec(path)


def _fake_runner(monkeypatch, script: str, extra_args) -> None:
    def command(spec, name, model_root, kv_device, stall, timeout):
        return [sys.executable, "-c", script, name, *extra_args(name)]

    monkeypatch.setattr(run, "_case_command", command)


def test_cases_run_concurrently_within_the_cap(tmp_path, monkeypatch):
    script = (
        "import json, sys, time\n"
        "name, path = sys.argv[1], sys.argv[2]\n"
        "start = time.time()\n"
        "time.sleep(0.4)\n"
        "with open(path, 'w', encoding='utf-8') as handle:\n"
        "    json.dump({'name': name, 'start': start, 'end': time.time()}, handle)\n"
    )
    _fake_runner(monkeypatch, script, lambda name: [str(tmp_path / f"{name}.json")])

    results = run.run_cases(
        _spec(tmp_path),
        tmp_path,
        None,
        None,
        300.0,
        0.0,
        concurrency=2,
        log_dir=tmp_path / "logs",
    )

    assert [name for name, _, _, _ in results] == [
        "ascend-a2-m1",
        "ascend-a2-m2",
        "ascend-a2-m3",
    ]
    assert {status for _, status, _, _ in results} == {"passed"}

    spans = []
    for path in sorted(tmp_path.glob("ascend-a2-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        spans.append((record["start"], record["end"]))
    assert len(spans) == 3

    events = sorted(
        [(start, 1) for start, _ in spans] + [(end, -1) for _, end in spans],
        key=lambda item: (item[0], -item[1]),
    )
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    assert peak == 2


def test_status_and_report_mapping(tmp_path, monkeypatch):
    script = (
        "import sys\n"
        "name = sys.argv[1]\n"
        "print('log line from ' + name)\n"
        "sys.exit({'m1': 0, 'm2': 3, 'm3': 1}[name.split('-')[-1]])\n"
    )
    _fake_runner(monkeypatch, script, lambda name: [])

    results = run.run_cases(
        _spec(tmp_path),
        tmp_path,
        None,
        None,
        300.0,
        0.0,
        concurrency=3,
        log_dir=tmp_path / "logs",
    )
    assert {name: status for name, status, _, _ in results} == {
        "ascend-a2-m1": "passed",
        "ascend-a2-m2": "skipped",
        "ascend-a2-m3": "failed",
    }

    report = tmp_path / "report.xml"
    run.write_junit(report, results)
    text = report.read_text(encoding="utf-8")
    assert 'tests="3"' in text
    assert 'failures="1"' in text
    assert 'skipped="1"' in text
    assert (tmp_path / "logs" / "ascend-a2-m1.log").is_file()


# CPU regression tests for the MRV2 restore checks, without a vLLM install.
FULL = "model.layers.0.attn"
WINDOW = "model.layers.1.attn"


class MambaSpec:
    block_size = 4
    has_layer_views = True
    mamba_cache_mode = "align"


@pytest.fixture
def restore(monkeypatch):
    if verifier is None:
        pytest.skip("torch and numpy are required")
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
    worker.args = NS(connector="v1", dcp=1)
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


def test_default_32k_tail_schedule_and_max_model_len_cap():
    from ucm_toolkit.tools.vllm_model_check import case, spec

    for alignment in (16, 128, 1024, 8192):
        plan = case.resolve_schedule_plan(
            requested_tokens=spec.DEFAULT_TOKENS,
            requested_batch=spec.DEFAULT_BATCH_TOKENS,
            hit_alignment=alignment,
            prefix_percent=75,
            max_model_len=spec.DEFAULT_TOKENS + 16,
        )
        assert plan == (32783, 8192, 24587, 24576)

    # Cap to max_position_embeddings - 16 when the model context is smaller than 32K.
    assert case.resolve_schedule_plan(
        requested_tokens=spec.DEFAULT_TOKENS,
        requested_batch=spec.DEFAULT_BATCH_TOKENS,
        hit_alignment=128,
        prefix_percent=75,
        max_model_len=16384,
    ) == (16368, 8192, 12276, 12160)

    case.verify_prefill_steps(
        [8192, 16384, 24576, 32768, 32783],
        total_tokens=32783,
        batch_tokens=8192,
        expected_hit=24576,
        has_mamba_layers=False,
        has_state_checkpoint=False,
    )
    with pytest.raises(AssertionError, match="missed checkpoint"):
        case.verify_prefill_steps(
            [8192, 16384, 24000, 32192, 32783],
            total_tokens=32783,
            batch_tokens=8192,
            expected_hit=24576,
            has_mamba_layers=True,
            has_state_checkpoint=False,
        )
