# SPDX-License-Identifier: MIT
"""Case specs: one YAML file describes the model-check cases to run."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_TOKENS = 32 * 1024 + 15
DEFAULT_BATCH_TOKENS = 8 * 1024
CONFIG_SCHEMA_VERSION = 1
TOOLKIT_ROOT = Path(__file__).resolve().parents[3]


class SpecError(Exception):
    """The spec, the model root or the environment cannot be used."""


class SkipCase(Exception):
    """This case cannot run here, for example a missing model alias."""


def _spec(kind: str, default=None, choices: tuple = ()):
    """Declare one field of a config block: how a YAML value becomes a value.

    The default lives in the field and the kind and choices in its metadata, so
    spec_fields() reads both back from this one declaration.
    """
    return field(default=default, metadata={"spec": (kind, choices)})


def _passthrough():
    """Declare a block field that carries keys this tool does not own."""
    return field(default_factory=dict, metadata={"passthrough": True})


def spec_fields(cls) -> dict[str, tuple[str, object, tuple]]:
    """name -> (kind, default, choices) for the spec fields of one config."""
    return {
        name: (info.metadata["spec"][0], info.default, info.metadata["spec"][1])
        for name, info in cls.__dataclass_fields__.items()
        if "spec" in info.metadata
    }


@dataclass
class ModelCaseConfig:
    """The case's model block: the target snapshot and its optional draft."""

    name: str
    repo: str
    revision: str
    draft: dict | None


@dataclass
class VllmCaseConfig:
    """The case's vllm block: the knobs handed to vLLM's EngineArgs."""

    tp: int = _spec("int", 1)
    pp: int = _spec("int", 1)
    pcp: int = _spec("int", 1)
    dcp: int = _spec("int", 1)
    cp_kv_cache_interleave_size: int | str | None = _spec("interleave")
    block_size: int | None = _spec("int")
    kv_mib: int | None = _spec("int")
    max_num_batched_tokens: int = _spec("tokens", DEFAULT_BATCH_TOKENS)
    dtype: str | None = _spec("str", "auto")
    quantization: str | None = _spec("str")
    kv_cache_dtype: str | None = _spec("str", "auto")
    indexer_kv_dtype: str | None = _spec("str", "auto")
    use_prefill_query_quantization: bool = _spec("bool", False)
    language_model_only: bool = _spec("bool", False)
    disable_hybrid_kv_cache_manager: bool = _spec("bool", False)
    mamba_ssm_cache_dtype: str | None = _spec("str", "auto")
    mamba_cache_mode: str | None = _spec("choice", None, ("align", "all", "none"))
    use_replayssm: bool = _spec("bool", False)
    speculative_config: dict | None = _spec("json")
    trust_remote_code: bool = _spec("bool", False)
    enable_expert_parallel: bool = _spec("bool", False)
    # vLLM environment overrides for this case; only case_env reads them.
    pp_partition: str | None = _spec("str")
    kv_layout: str | None = _spec("str")
    ssm_layout: str | None = _spec("str")


@dataclass
class UcmCaseConfig:
    """The case's ucm block: UCM's own kv_connector_extra_config.

    The two model-check keys are typed; every other key is UCM's and passes
    through untouched in extra, hierarchy included.
    """

    connector: str = _spec("choice", "v1", ("v1", "v2"))
    ucm_config: Path | None = _spec("path")
    extra: dict = _passthrough()


@dataclass
class ModelCheckCaseConfig:
    """The case's model_check block: the synthetic workload."""

    tokens: int = _spec("tokens", DEFAULT_TOKENS)
    prefix_percent: int = _spec("int", 75)


@dataclass
class ModelCheckConfig:
    """One case as its process and its workers see it.

    vLLM hands one VllmConfig from the client process to every worker; the model
    check does the same with this object: the spec loader fills the four blocks,
    build_args resolves the model snapshot and the KV device, the CLI adds its
    own knobs, and the case process serialises the result into
    UCM_MODEL_CHECK_LAUNCH for the MP workers.
    """

    model: ModelCaseConfig
    variant: str
    vllm: VllmCaseConfig = field(default_factory=VllmCaseConfig)
    ucm: UcmCaseConfig = field(default_factory=UcmCaseConfig)
    model_check: ModelCheckCaseConfig = field(default_factory=ModelCheckCaseConfig)
    # Declared once for the whole spec, next to platform and profile.
    ascend_soc: str | None = _spec("str")
    cuda_capability: str | None = _spec("str")

    # Resolved by build_args and the CLI, then handed to the workers.
    schema_version: int = CONFIG_SCHEMA_VERSION
    platform: str | None = None
    model_path: Path | None = None
    kv_device: str | None = None
    phase_stall_seconds: float = 300.0
    phase_timeout: float = 0.0
    scratch: str | None = None


GROUP_CONFIGS = {
    "vllm": VllmCaseConfig,
    "ucm": UcmCaseConfig,
    "model_check": ModelCheckCaseConfig,
}
CASE_KEYS = {"model", "variant", *GROUP_CONFIGS}
SPEC_KEYS = {"platform", "profile", "cases", *spec_fields(ModelCheckConfig)}

for _group_cls in GROUP_CONFIGS.values():
    for _name, _info in _group_cls.__dataclass_fields__.items():
        if "spec" not in _info.metadata and "passthrough" not in _info.metadata:
            raise AssertionError(
                f"{_group_cls.__name__}.{_name} must declare _spec or _passthrough"
            )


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


def _coerce_block(cls, raw: dict, path: Path, where: str) -> tuple[dict, dict]:
    """Coerce the keys of one YAML block into the fields of its config class.

    An unknown key is an error, except in the ucm block, whose unknown keys are
    UCM's own and pass through untouched. The one retired ucm key is refused
    instead, so an old spec fails loudly rather than silently doing nothing.
    """
    rules = spec_fields(cls)
    if cls is UcmCaseConfig and "enable_ucm_patch" in raw:
        raise SpecError(
            f"{path}: {where} no longer accepts enable_ucm_patch; "
            "set ENABLE_UCM_PATCH in the environment instead"
        )
    unknown = sorted(set(raw) - set(rules))
    if unknown and cls is not UcmCaseConfig:
        raise SpecError(f"{path}: {where} has unknown keys {unknown}")
    values = {
        name: _coerce(name, kind, raw[name], choices)
        for name, (kind, _default, choices) in rules.items()
        if name in raw
    }
    passthrough = {name: value for name, value in raw.items() if name not in rules}
    return values, passthrough


@dataclass(frozen=True)
class CasesSpec:
    """One YAML case file: platform settings plus the cases to run."""

    path: Path
    platform: str
    profile: str
    cases: tuple[ModelCheckConfig, ...]

    def case_by_id(self, case_id: str) -> ModelCheckConfig:
        """Return the case with this id."""
        for case in self.cases:
            if case_id_of(self.platform, self.profile, case) == case_id:
                return case
        raise SpecError(f"{self.path}: no case with id {case_id!r}")


def case_id_of(platform: str, profile: str, case: ModelCheckConfig) -> str:
    """The junit test id of one case."""
    return "-".join(filter(None, (platform, profile, case.model.name, case.variant)))


MODEL_KEYS = {"name", "repo", "revision", "draft"}


def _model_block(block, path: Path, index: int) -> ModelCaseConfig:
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
    return ModelCaseConfig(name=name, repo=repo, revision=revision, draft=draft)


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
    file_values = {
        name: _coerce(name, kind, document[name], choices)
        for name, (kind, _default, choices) in spec_fields(ModelCheckConfig).items()
        if name in document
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
        blocks = {}
        for group, cls in GROUP_CONFIGS.items():
            raw = entry.get(group)
            if raw is None:
                continue
            if not isinstance(raw, dict):
                raise SpecError(f"{path}: case {index} {group} must be a mapping")
            values, passthrough = _coerce_block(cls, raw, path, f"case {index} {group}")
            if passthrough:
                values["extra"] = passthrough
            blocks[group] = cls(**values)
        cases.append(
            ModelCheckConfig(
                model=_model_block(entry.get("model"), path, index),
                variant=str(entry.get("variant") or ""),
                **file_values,
                **blocks,
            )
        )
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


def case_env(case: ModelCheckConfig) -> dict[str, str]:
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
    for name, value in (
        ("VLLM_PP_LAYER_PARTITION", case.vllm.pp_partition),
        ("VLLM_KV_CACHE_LAYOUT", case.vllm.kv_layout),
        ("VLLM_SSM_CONV_STATE_LAYOUT", case.vllm.ssm_layout),
    ):
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def build_args(
    platform: str, case: ModelCheckConfig, model_root: Path, kv_device: str | None
) -> ModelCheckConfig:
    """Resolve one case into the config its process and workers run with."""
    model_path = resolve_local_model(model_root, platform, case.model.name)
    if not (model_path / "config.json").is_file():
        raise SpecError(f"model {model_path} has no config.json")
    vllm = case.vllm
    if case.model.draft:
        if not vllm.speculative_config:
            raise SpecError("model.draft requires vllm.speculative_config")
        if "model" in vllm.speculative_config:
            raise SpecError(
                "declare the draft under model.draft; speculative_config.model is "
                "filled from it"
            )
        draft_path = resolve_local_model(model_root, platform, case.model.draft["name"])
        vllm = replace(
            vllm,
            speculative_config={**vllm.speculative_config, "model": str(draft_path)},
        )
    elif vllm.speculative_config and "model" in vllm.speculative_config:
        raise SpecError(
            "speculative_config.model is resolved from model.draft; declare the "
            "draft there"
        )
    if not 1 <= case.model_check.prefix_percent <= 99:
        raise SpecError("prefix_percent must be in [1, 99]")
    if kv_device == "cpu" and not platform.endswith("-sim"):
        platform = f"{platform}-sim"
    if platform == "cuda-sim" and not case.cuda_capability:
        raise SpecError("cuda-sim requires cuda_capability, e.g. 9.0")
    if platform == "ascend-sim" and not case.ascend_soc:
        raise SpecError("ascend-sim requires ascend_soc, e.g. A2")
    if case.cuda_capability and not platform.startswith("cuda"):
        raise SpecError("cuda_capability requires cuda or cuda-sim")
    if case.ascend_soc and not platform.startswith("ascend"):
        raise SpecError("ascend_soc requires ascend or ascend-sim")
    device = {"ascend": "npu", "cuda": "cuda"}.get(platform, "cpu")
    if kv_device and kv_device != device:
        raise SpecError(f"platform {platform} requires kv_device {device}")
    ucm = case.ucm
    if ucm.ucm_config and ucm.extra:
        raise SpecError("Choose either ucm_config or inline ucm settings")
    if ucm.connector != "v1":
        raise SpecError("Store transfers require connector: v1")
    if vllm.pp > 1:
        for entry in ucm.extra.get("ucm_connectors") or ():
            config = entry.get("ucm_connector_config") or {}
            if config.get("store_pipeline") == "Cache":
                raise SpecError(
                    "PP requires a shared Posix backend; use "
                    "store_pipeline: Cache|Posix"
                )
    return replace(
        case,
        vllm=vllm,
        ucm=replace(ucm, extra=dict(ucm.extra)),
        platform=platform,
        model_path=model_path,
        kv_device=device,
    )
