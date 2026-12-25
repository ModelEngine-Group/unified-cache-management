# SPDX-License-Identifier: MIT
"""Case specs: one YAML file describes the model-check cases to run."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

DEFAULT_TOKENS = 32 * 1024 + 15
DEFAULT_BATCH_TOKENS = 8 * 1024
TOOLKIT_ROOT = Path(__file__).resolve().parents[3]


class SpecError(Exception):
    """The spec, the model root or the environment cannot be used."""


class SkipCase(Exception):
    """This case cannot run here, for example a missing model alias."""


# name -> (kind, default, choices). The names are the model-check run fields.
FIELDS = {
    "connector": ("choice", "v1", ("v1", "v2")),
    "cuda_capability": ("str", None, ()),
    "ascend_soc": ("str", None, ()),
    "tokens": ("tokens", DEFAULT_TOKENS, ()),
    "max_num_batched_tokens": ("tokens", DEFAULT_BATCH_TOKENS, ()),
    "prefix_percent": ("int", 75, ()),
    "block_size": ("int", None, ()),
    "kv_mib": ("int", None, ()),
    "tp": ("int", 1, ()),
    "enable_expert_parallel": ("bool", False, ()),
    "pp": ("int", 1, ()),
    "pcp": ("int", 1, ()),
    "dcp": ("int", 1, ()),
    "cp_kv_cache_interleave_size": ("interleave", None, ()),
    "ucm_config": ("path", None, ()),
    "dtype": ("str", "auto", ()),
    "quantization": ("str", None, ()),
    "kv_cache_dtype": ("str", "auto", ()),
    "indexer_kv_dtype": ("str", "auto", ()),
    "use_prefill_query_quantization": ("bool", False, ()),
    "language_model_only": ("bool", False, ()),
    "mamba_ssm_cache_dtype": ("str", "auto", ()),
    "mamba_cache_mode": ("choice", None, ("align", "all", "none")),
    "use_replayssm": ("bool", False, ()),
    "disable_hybrid_kv_cache_manager": ("bool", False, ()),
    "speculative_config": ("json", None, ()),
    "trust_remote_code": ("bool", False, ()),
    "enable_ucm_patch": ("optbool", None, ()),
    # vLLM environment overrides for this case; they never reach the run.
    "pp_partition": ("str", None, ()),
    "kv_layout": ("str", None, ()),
    "ssm_layout": ("str", None, ()),
}

# Declared once for the whole spec, next to platform and profile.
PLATFORM_FIELDS = {"ascend_soc", "cuda_capability"}

# Every case parameter belongs to the subsystem that owns it.
VLLM_FIELDS = {
    "tp",
    "pp",
    "pcp",
    "dcp",
    "cp_kv_cache_interleave_size",
    "block_size",
    "kv_mib",
    "max_num_batched_tokens",
    "dtype",
    "quantization",
    "kv_cache_dtype",
    "indexer_kv_dtype",
    "use_prefill_query_quantization",
    "language_model_only",
    "disable_hybrid_kv_cache_manager",
    "mamba_ssm_cache_dtype",
    "mamba_cache_mode",
    "use_replayssm",
    "speculative_config",
    "trust_remote_code",
    "enable_expert_parallel",
    "pp_partition",
    "kv_layout",
    "ssm_layout",
}
# The ucm group is UCM's own kv_connector_extra_config: anything beyond these
# few model-check keys is passed through untouched, hierarchy included.
UCM_FIELDS = {
    "connector",
    "ucm_config",
    "enable_ucm_patch",
}
MODEL_CHECK_FIELDS = {
    "tokens",
    "prefix_percent",
}
GROUPS = {"vllm": VLLM_FIELDS, "ucm": UCM_FIELDS, "model_check": MODEL_CHECK_FIELDS}
CASE_KEYS = {"model", "variant", *GROUPS}
SPEC_KEYS = {"platform", "profile", "cases", *PLATFORM_FIELDS}
RUN_FIELDS = set(FIELDS) - {"pp_partition", "kv_layout", "ssm_layout"}

if set(FIELDS) - PLATFORM_FIELDS != VLLM_FIELDS | UCM_FIELDS | MODEL_CHECK_FIELDS:
    raise AssertionError("every case field must belong to exactly one group")


def _token_count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise SpecError(f"{name} must be an integer or a value like 32K")
    text = str(value)
    if text.lower().endswith("k"):
        return int(text[:-1]) * 1024
    return int(text)


def _interleave_size(name: str, value):
    if isinstance(value, bool):
        raise SpecError(f"{name} must be a positive integer or 'auto'")
    if isinstance(value, int):
        parsed = value
    elif str(value).lower() == "auto":
        return "auto"
    else:
        parsed = int(value)
    if parsed <= 0:
        raise SpecError(f"{name} must be a positive integer or 'auto'")
    return parsed


def _coerce(name: str, kind: str, value, choices):
    if value is None and kind != "bool":
        return None
    if kind == "bool":
        if not isinstance(value, bool):
            raise SpecError(f"{name} must be true or false")
        return value
    if kind == "optbool":
        if value is not None and not isinstance(value, bool):
            raise SpecError(f"{name} must be true, false or null")
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecError(f"{name} must be an integer")
        return value
    if kind == "tokens":
        return _token_count(name, value)
    if kind == "interleave":
        return _interleave_size(name, value)
    if kind == "path":
        return None if value is None else Path(str(value))
    if kind == "json":
        if value is None:
            return None
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError as exc:
                raise SpecError(f"{name} must be a mapping or JSON: {exc}")
        if not isinstance(value, dict):
            raise SpecError(f"{name} must be a mapping")
        return value
    if kind == "choice":
        text = str(value)
        if text not in choices:
            raise SpecError(f"{name} must be one of {list(choices)}, got {text!r}")
        return text
    return None if value is None else str(value)


def _case_values(entry: dict, path: Path, index: int) -> tuple[dict, dict]:
    """Flatten one case: known group fields plus the UCM passthrough keys."""
    values: dict = {}
    passthrough: dict = {}
    for group, allowed in GROUPS.items():
        block = entry.get(group)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise SpecError(f"{path}: case {index} {group} must be a mapping")
        if group == "ucm":
            values.update({k: v for k, v in block.items() if k in allowed})
            passthrough.update({k: v for k, v in block.items() if k not in allowed})
            continue
        unknown = sorted(set(block) - allowed)
        if unknown:
            raise SpecError(f"{path}: case {index} {group} has unknown keys {unknown}")
        values.update(block)
    return values, passthrough


@dataclass(frozen=True)
class CasesSpec:
    """One YAML case file: platform settings plus the cases to run."""

    path: Path
    platform: str
    profile: str
    cases: tuple[dict, ...]

    def case_by_id(self, case_id: str) -> dict:
        """Return the case with this id."""
        for case in self.cases:
            if case_id_of(self.platform, self.profile, case) == case_id:
                return case
        raise SpecError(f"{self.path}: no case with id {case_id!r}")


def case_id_of(platform: str, profile: str, case: dict) -> str:
    """The junit test id of one case."""
    return "-".join(
        filter(None, (platform, profile, str(case["model"]), case["variant"]))
    )


MODEL_KEYS = {"name", "repo", "revision", "draft"}


def _model_block(block, path: Path, index: int) -> tuple[str, str, str, dict | None]:
    """Read one case's model group: the target and its optional draft."""
    if not isinstance(block, dict):
        raise SpecError(f"{path}: case {index} model must be a mapping")
    unknown = sorted(set(block) - MODEL_KEYS)
    if unknown:
        raise SpecError(f"{path}: case {index} model has unknown keys {unknown}")
    name = str(block.get("name") or "")
    repo = str(block.get("repo") or "")
    if not name:
        raise SpecError(f"{path}: case {index} model needs a name")
    if not repo:
        raise SpecError(f"{path}: case {index} model needs a repo")
    revision = str(block.get("revision") or "master")
    draft_block = block.get("draft")
    draft = None
    if draft_block is not None:
        if not isinstance(draft_block, dict):
            raise SpecError(f"{path}: case {index} model draft must be a mapping")
        unknown = sorted(set(draft_block) - {"name", "repo", "revision"})
        if unknown:
            raise SpecError(
                f"{path}: case {index} model draft has unknown keys {unknown}"
            )
        draft_name = str(draft_block.get("name") or "")
        draft_repo = str(draft_block.get("repo") or "")
        if not draft_name or not draft_repo:
            raise SpecError(f"{path}: case {index} model draft needs a name and a repo")
        draft = {
            "name": draft_name,
            "repo": draft_repo,
            "revision": str(draft_block.get("revision") or "master"),
        }
    return name, repo, revision, draft


def load_cases_spec(path: Path) -> CasesSpec:
    """Read and validate one YAML case spec."""
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SpecError(f"{path}: the case spec must be a mapping")
    unknown = sorted(set(document) - SPEC_KEYS)
    if unknown:
        raise SpecError(f"{path}: unknown keys {unknown}")
    platform = document.get("platform")
    if platform not in ("ascend", "cuda"):
        raise SpecError(f"{path}: platform must be ascend or cuda")
    platform_values = {
        name: document[name] for name in PLATFORM_FIELDS if name in document
    }
    raw_cases = document.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise SpecError(f"{path}: cases must be a non-empty list")
    cases = []
    for index, entry in enumerate(raw_cases):
        if not isinstance(entry, dict):
            raise SpecError(f"{path}: case {index} must be a mapping")
        unknown = sorted(set(entry) - CASE_KEYS)
        if unknown:
            raise SpecError(f"{path}: case {index} has unknown keys {unknown}")
        values, passthrough = _case_values(entry, path, index)
        merged = {**platform_values, **values}
        case = {
            name: _coerce(name, kind, merged.get(name, default), choices)
            for name, (kind, default, choices) in FIELDS.items()
        }
        (
            case["model"],
            case["model_repo"],
            case["model_revision"],
            case["model_draft"],
        ) = _model_block(entry.get("model"), path, index)
        case["variant"] = str(entry.get("variant") or "")
        case["ucm_extra"] = passthrough
        cases.append(case)
    return CasesSpec(
        path=Path(path),
        platform=platform,
        profile=str(document.get("profile") or "custom"),
        cases=tuple(cases),
    )


def resolve_local_model(root: Path, platform: str, model_id: str) -> Path:
    """Resolve and SHA256-verify a provisioned model snapshot."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise SpecError(f"Model metadata manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = f"{platform}/{model_id}"
    if key not in manifest:
        raise SkipCase(f"Model metadata manifest has no {key} entry")
    model_dir = root / platform / model_id
    files = manifest[key].get("files_sha256", {})
    if "config.json" not in files:
        raise SpecError(f"Model metadata manifest has no config.json hash for {key}")
    for filename, expected_hash in files.items():
        path = model_dir / filename
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise SpecError(f"Model metadata hash mismatch: {path}")
    return model_dir


def case_env(case: dict) -> dict[str, str]:
    """Offline environment plus the per-case vLLM layout overrides."""
    pythonpath = [str(TOOLKIT_ROOT)]
    inherited = os.environ.get("PYTHONPATH")
    if inherited:
        pythonpath.append(inherited)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MODELSCOPE_OFFLINE": "1",
    }
    for name, key in (
        ("VLLM_PP_LAYER_PARTITION", "pp_partition"),
        ("VLLM_KV_CACHE_LAYOUT", "kv_layout"),
        ("VLLM_SSM_CONV_STATE_LAYOUT", "ssm_layout"),
    ):
        if case[key] is None:
            env.pop(name, None)
        else:
            env[name] = case[key]
    return env


def build_args(platform: str, case: dict, model_root: Path, kv_device: str | None):
    """Build the model-check run arguments for one case."""
    args = SimpleNamespace(**{name: case[name] for name in RUN_FIELDS})
    args.ucm_extra = dict(case.get("ucm_extra") or {})
    args.platform = platform
    args.model = resolve_local_model(model_root, platform, str(case["model"]))
    if not (args.model / "config.json").is_file():
        raise SpecError(f"model {args.model} has no config.json")
    draft = case.get("model_draft")
    if draft:
        if not args.speculative_config:
            raise SpecError("model.draft requires vllm.speculative_config")
        if "model" in args.speculative_config:
            raise SpecError(
                "declare the draft under model.draft; speculative_config.model is "
                "filled from it"
            )
        draft_path = resolve_local_model(model_root, platform, draft["name"])
        args.speculative_config = {
            **args.speculative_config,
            "model": str(draft_path),
        }
    elif args.speculative_config and "model" in args.speculative_config:
        raise SpecError(
            "speculative_config.model is resolved from model.draft; declare the "
            "draft there"
        )
    if not 1 <= args.prefix_percent <= 99:
        raise SpecError("prefix_percent must be in [1, 99]")
    device_override = kv_device
    if device_override == "cpu" and not args.platform.endswith("-sim"):
        args.platform += "-sim"
    if args.platform == "cuda-sim" and not args.cuda_capability:
        raise SpecError("cuda-sim requires cuda_capability, e.g. 9.0")
    if args.platform == "ascend-sim" and not args.ascend_soc:
        raise SpecError("ascend-sim requires ascend_soc, e.g. A2")
    if args.cuda_capability and not args.platform.startswith("cuda"):
        raise SpecError("cuda_capability requires cuda or cuda-sim")
    if args.ascend_soc and not args.platform.startswith("ascend"):
        raise SpecError("ascend_soc requires ascend or ascend-sim")
    device = {"ascend": "npu", "cuda": "cuda"}.get(args.platform, "cpu")
    if device_override and device_override != device:
        raise SpecError(f"platform {args.platform} requires kv_device {device}")
    args.kv_device = device
    if args.ucm_config and args.ucm_extra:
        raise SpecError("Choose either ucm_config or inline ucm settings")
    if args.connector != "v1":
        raise SpecError("Store transfers require connector: v1")
    if args.pp > 1:
        for entry in args.ucm_extra.get("ucm_connectors") or ():
            config = entry.get("ucm_connector_config") or {}
            if config.get("store_pipeline") == "Cache":
                raise SpecError(
                    "PP requires a shared Posix backend; use "
                    "store_pipeline: Cache|Posix"
                )
    return args
