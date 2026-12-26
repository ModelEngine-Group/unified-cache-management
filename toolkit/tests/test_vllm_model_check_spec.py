# SPDX-License-Identifier: MIT
"""The case spec is the tool's only extension point, so its rules are pinned."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ucm_toolkit.tools.vllm_model_check import spec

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
        ("enable_ucm_patch", False, False),
        ("enable_ucm_patch", None, None),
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
        ("enable_ucm_patch", "yes"),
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
