# SPDX-License-Identifier: MIT
"""Pytest entry points for MRV2 deployment matrix with native Ascend and CUDA Store transfers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

RUNNER = "ucm_toolkit.tools.vllm_model_check.run"
TOOLKIT_ROOT = Path(__file__).resolve().parents[1]


def resolve_local_model(platform: str, model_id: str) -> Path:
    """Resolve and SHA256-verify a provisioned model snapshot from UCM_V2_MODEL_ROOT."""
    root_env = os.environ.get("UCM_V2_MODEL_ROOT")
    if not root_env:
        pytest.skip("Set UCM_V2_MODEL_ROOT to the provisioned model metadata directory")
    root = Path(root_env)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        pytest.fail(f"Model metadata manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = f"{platform}/{model_id}"
    if key not in manifest:
        pytest.skip(f"Model metadata manifest has no {key} entry")
    model_dir = root / platform / model_id
    files = manifest[key].get("files_sha256", {})
    if "config.json" not in files:
        pytest.fail(f"Model metadata manifest has no config.json hash for {key}")
    for filename, expected_hash in files.items():
        path = model_dir / filename
        if not path.is_file():
            pytest.fail(f"Model metadata file is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            pytest.fail(f"Model metadata hash mismatch: {path}")
    return model_dir


def offline_env() -> dict[str, str]:
    pythonpath = [str(TOOLKIT_ROOT)]
    if inherited_pythonpath := os.environ.get("PYTHONPATH"):
        pythonpath.append(inherited_pythonpath)
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MODELSCOPE_OFFLINE": "1",
    }


def selected_platform() -> str:
    platform = os.environ.get("UCM_MODEL_CHECK_PLATFORM", "")
    if not platform:
        pytest.skip("Set UCM_MODEL_CHECK_PLATFORM=ascend|cuda to run parallel matrix")
    if platform not in ("ascend", "cuda"):
        raise ValueError(f"Unsupported UCM_MODEL_CHECK_PLATFORM={platform!r}")
    return platform


@dataclass(frozen=True)
class ModelCheckCase:
    """One deployment command scaled to at most eight ranks per DP replica."""

    model_id: str
    tp: int
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    ep: bool = False
    layerwise: bool = False
    pp_partition: str | None = None
    kv_layout: str | None = None
    ssm_layout: str | None = None
    flags: tuple[str, ...] = ()
    speculative_config: dict[str, bool | int | str] | None = None
    variant: str = ""


# Parallel layouts from vllm-ascend/docs/source/tutorials/models at v0.34.0.
# GLM5.2.md covers GLM-5.3 in sections 5.1.4 and 5.2.
ASCEND_SOC = {"a2": "A2", "a3": "A3", "950dt": "A5"}
ASCEND_CASES = {
    "a2": (
        ModelCheckCase(
            "glm-5.3",
            tp=2,
            pp=4,
            ep=True,
            pp_partition="20,20,20,18",
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "int8",
                "--indexer-kv-dtype",
                "int8",
            ),
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": 1,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "glm-5.3-flash",
            tp=2,
            pp=2,
            pcp=2,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "int8",
                "--indexer-kv-dtype",
                "int8",
            ),
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": 3,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "minimax-m3.1-flash",
            tp=4,
            ep=True,
            flags=("--quantization", "ascend", "--disable-hybrid-kv-cache-manager"),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "deepseek-v4-flash",
            tp=1,
            pcp=8,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--block-size",
                "32",
                "--indexer-kv-dtype",
                "int8",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "deepseek-v4.1-flash-w4a8",
            tp=1,
            pcp=4,
            ep=True,
            flags=("--quantization", "ascend", "--block-size", "128"),
            speculative_config={"method": "dspark", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "kimi-k3",
            tp=8,
            ep=True,
            flags=("--language-model-only", "--dtype", "bfloat16"),
        ),
        ModelCheckCase(
            "qwen3.8-27b",
            tp=2,
            flags=("--quantization", "ascend", "--dtype", "bfloat16"),
            speculative_config={"method": "qwen3_5_mtp", "num_speculative_tokens": 3},
        ),
        ModelCheckCase(
            "qwen3.8-flash-next",
            tp=4,
            pp=2,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--mamba-cache-mode",
                "align",
                "--mamba-ssm-cache-dtype",
                "bfloat16",
            ),
            speculative_config={
                "method": "qwen3_5_mtp",
                "num_speculative_tokens": 3,
                "enforce_eager": True,
            },
        ),
    ),
    "a3": (
        ModelCheckCase(
            "glm-5.3",
            tp=1,
            pp=2,
            pcp=4,
            ep=True,
            layerwise=True,
            pp_partition="41,37",
            kv_layout="HND",
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "int8",
                "--indexer-kv-dtype",
                "int8",
            ),
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 1,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "glm-5.3",
            tp=4,
            pp=2,
            pcp=1,
            dcp=4,
            ep=True,
            pp_partition="41,37",
            kv_layout="HND",
            variant="1m",
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "int8",
                "--indexer-kv-dtype",
                "int8",
                "--cp-kv-cache-interleave-size",
                "128",
            ),
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 1,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "glm-5.3-flash",
            tp=1,
            pcp=8,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "int8",
                "--mamba-ssm-cache-dtype",
                "bfloat16",
            ),
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": 3,
                "enforce_eager": False,
            },
        ),
        ModelCheckCase(
            "minimax-m3",
            tp=2,
            pp=4,
            ep=True,
            pp_partition="16,15,15,14",
            flags=("--quantization", "ascend"),
            speculative_config={
                "method": "eagle3",
                "num_speculative_tokens": 3,
                "model": "minimax-m3-eagle3-gqa",
            },
        ),
        ModelCheckCase(
            "minimax-m3.1-flash",
            tp=2,
            pp=4,
            ep=True,
            pp_partition="15,15,15,15",
            flags=(
                "--quantization",
                "ascend",
                "--dtype",
                "bfloat16",
                "--kv-cache-dtype",
                "bfloat16",
                "--block-size",
                "128",
                "--disable-hybrid-kv-cache-manager",
                "--language-model-only",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "enforce_eager": True,
                "kv_cache_dtype": "bfloat16",
            },
        ),
        ModelCheckCase(
            "deepseek-v4-flash",
            tp=1,
            pcp=8,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--block-size",
                "32",
                "--indexer-kv-dtype",
                "int8",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "deepseek-v4.1-flash-w4a8",
            tp=1,
            pcp=4,
            ep=True,
            layerwise=True,
            flags=("--quantization", "ascend", "--block-size", "128"),
            speculative_config={"method": "dspark", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "kimi-k3",
            tp=2,
            pp=4,
            ep=True,
            pp_partition="25,25,24,19",
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_tensor_parallel_size": 2,
                "draft_sample_method": "greedy",
                "enforce_eager": True,
                "model": "kimi-k3-dspark-mla",
            },
        ),
        ModelCheckCase(
            "qwen3.8-27b",
            tp=2,
            flags=("--quantization", "ascend", "--dtype", "bfloat16"),
            speculative_config={"method": "qwen3_5_mtp", "num_speculative_tokens": 3},
        ),
        ModelCheckCase(
            "qwen3.8-flash-next",
            tp=2,
            pp=2,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--mamba-cache-mode",
                "align",
                "--mamba-ssm-cache-dtype",
                "bfloat16",
            ),
            speculative_config={
                "method": "qwen3_5_mtp",
                "num_speculative_tokens": 3,
                "enforce_eager": True,
            },
        ),
    ),
    "950dt": (
        ModelCheckCase(
            "glm-5.3-950dt",
            tp=1,
            pp=2,
            pcp=4,
            ep=True,
            layerwise=True,
            pp_partition="42,36",
            kv_layout="HND",
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "fp8",
                "--indexer-kv-dtype",
                "fp8",
            ),
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": 1,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "glm-5.3-950dt",
            tp=1,
            pp=2,
            pcp=4,
            ep=True,
            pp_partition="42,36",
            kv_layout="HND",
            variant="1m",
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "fp8",
                "--indexer-kv-dtype",
                "fp8",
            ),
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": 1,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "glm-5.3-flash-950dt",
            tp=1,
            pcp=8,
            ep=True,
            layerwise=True,
            flags=(
                "--quantization",
                "ascend",
                "--kv-cache-dtype",
                "fp8",
                "--indexer-kv-dtype",
                "fp8",
                "--use-replayssm",
            ),
            speculative_config={"method": "deepseek_mtp", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "minimax-m3-950dt",
            tp=4,
            ep=True,
            flags=(
                "--quantization",
                "mxfp8",
                "--kv-cache-dtype",
                "fp8",
                "--dtype",
                "bfloat16",
            ),
            speculative_config={
                "method": "eagle3",
                "num_speculative_tokens": 3,
                "kv_cache_dtype": "bfloat16",
                "model": "minimax-m3-eagle3-gqa",
            },
        ),
        ModelCheckCase(
            "minimax-m3.1-flash-950dt",
            tp=4,
            pp=2,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--dtype",
                "bfloat16",
                "--kv-cache-dtype",
                "fp8",
                "--disable-hybrid-kv-cache-manager",
                "--language-model-only",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "enforce_eager": True,
                "kv_cache_dtype": "bfloat16",
            },
        ),
        ModelCheckCase(
            "deepseek-v4-flash-950dt",
            tp=1,
            pcp=4,
            ep=True,
            layerwise=True,
            flags=(
                "--block-size",
                "32",
                "--kv-cache-dtype",
                "fp8",
                "--indexer-kv-dtype",
                "fp8",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "deepseek-v4.1-flash-950dt",
            tp=1,
            ep=True,
            flags=("--block-size", "128", "--quantization", "deepseek_v4_fp8"),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
        ),
        ModelCheckCase(
            "kimi-k3-950dt",
            tp=2,
            pp=4,
            ep=True,
            pp_partition="24,24,24,21",
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_tensor_parallel_size": 2,
                "draft_sample_method": "greedy",
                "enforce_eager": True,
                "model": "kimi-k3-dspark-950dt",
            },
        ),
        ModelCheckCase(
            "qwen3.8-27b-950dt",
            tp=1,
            flags=("--quantization", "ascend", "--kv-cache-dtype", "mxfp8"),
            speculative_config={"method": "qwen3_5_mtp", "num_speculative_tokens": 3},
        ),
        ModelCheckCase(
            "qwen3.8-flash-next-950dt",
            tp=2,
            ep=True,
            flags=(
                "--quantization",
                "ascend",
                "--mamba-cache-mode",
                "align",
                "--mamba-ssm-cache-dtype",
                "bfloat16",
            ),
            speculative_config={"method": "qwen3_5_mtp", "num_speculative_tokens": 3},
        ),
    ),
}


# vllm/recipes/models at v0.34.0, grouped by CUDA capability. MiniMax-M3
# documents separate H200 TP8 and TP8 + EP commands. Optional add-ons in
# the recipes are omitted unless the selected command enables them.
CUDA_CASES = {
    # H200
    "9.0": (
        ModelCheckCase(
            "glm-5.3",
            tp=8,
            flags=("--kv-cache-dtype", "fp8"),
            speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "glm-5.3-flash",
            tp=4,
            kv_layout="HND",
            ssm_layout="DS",
            speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "minimax-m3",
            tp=8,
            flags=("--block-size", "128"),
        ),
        ModelCheckCase(
            "minimax-m3",
            tp=8,
            ep=True,
            variant="ep",
            flags=("--block-size", "128"),
        ),
        ModelCheckCase(
            "minimax-m3.1-flash",
            tp=8,
            flags=(
                "--block-size",
                "128",
                "--kv-cache-dtype",
                "fp8",
                "--indexer-kv-dtype",
                "fp8",
                "--disable-hybrid-kv-cache-manager",
            ),
        ),
        ModelCheckCase(
            "deepseek-v4-flash",
            tp=8,
            flags=("--kv-cache-dtype", "fp8", "--block-size", "256"),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": "probabilistic",
            },
        ),
        ModelCheckCase(
            "deepseek-v4.1-flash",
            tp=4,
        ),
        ModelCheckCase(
            "qwen3.8-flash-next",
            tp=8,
            ep=True,
            flags=("--kv-cache-dtype", "fp8", "--indexer-kv-dtype", "fp8"),
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        ),
    ),
    # B200 / GB200
    "10.0": (
        ModelCheckCase(
            "glm-5.3",
            tp=8,
            flags=("--kv-cache-dtype", "fp8_e4m3"),
            speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "glm-5.3-flash",
            tp=4,
            flags=("--kv-cache-dtype", "fp8"),
            speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        ),
        ModelCheckCase(
            "minimax-m3-nvfp4",
            tp=8,
            flags=("--block-size", "128", "--language-model-only"),
            speculative_config={
                "method": "eagle3",
                "num_speculative_tokens": 3,
                "model": "minimax-m3-eagle3-gqa",
                "attention_backend": "FLASH_ATTN",
            },
        ),
        ModelCheckCase(
            "minimax-m3.1-flash",
            tp=4,
            flags=(
                "--block-size",
                "128",
                "--kv-cache-dtype",
                "nvfp4",
                "--indexer-kv-dtype",
                "nvfp4",
                "--use-prefill-query-quantization",
                "--disable-hybrid-kv-cache-manager",
            ),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "attention_backend": "FLASHINFER_TS",
                "kv_cache_dtype": "fp8",
                "draft_sample_method": "probabilistic",
                "rejection_sample_method": "block",
            },
        ),
        ModelCheckCase(
            "kimi-k3",
            tp=4,
            pp=2,
            flags=("--kv-cache-dtype", "fp8"),
        ),
    ),
    # GB300
    "10.3": (
        ModelCheckCase(
            "qwen3.8-27b-fp8",
            tp=4,
            flags=("--kv-cache-dtype", "fp8"),
        ),
        ModelCheckCase(
            "qwen3.8-flash-next",
            tp=4,
            ep=True,
            flags=("--kv-cache-dtype", "fp8", "--indexer-kv-dtype", "fp8"),
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        ),
    ),
}


@pytest.mark.stage(2)
@pytest.mark.feature("connector")
def test_custom_parallel_model_check():
    """Run one custom invocation using UCM_MODEL_CHECK_ARGS."""
    raw_args = os.environ.get("UCM_MODEL_CHECK_ARGS")
    if not raw_args:
        pytest.skip("Set UCM_MODEL_CHECK_ARGS to run a custom model-check command")
    subprocess.run(
        [sys.executable, "-m", RUNNER, *shlex.split(raw_args)],
        check=True,
        env=offline_env(),
    )


@pytest.mark.stage(2)
@pytest.mark.feature("connector")
@pytest.mark.parametrize(
    ("platform", "profile", "case"),
    [
        pytest.param(
            platform,
            profile,
            case,
            id="-".join(filter(None, (platform, profile, case.model_id, case.variant))),
            marks=pytest.mark.speculative if case.speculative_config else (),
        )
        for platform, profiles in (("ascend", ASCEND_CASES), ("cuda", CUDA_CASES))
        for profile, cases in profiles.items()
        for case in cases
    ],
)
def test_parallel_roundtrip_matrix(platform, profile, case):
    if selected_platform() != platform:
        pytest.skip(f"Select {platform} to run this deployment")
    if platform == "ascend":
        selected = os.environ.get("UCM_MODEL_CHECK_ASCEND_PROFILE", "a3")
        if selected == "smoke":
            selected = "a2"
        if selected not in ASCEND_CASES:
            pytest.fail(f"Unsupported Ascend profile {selected!r}")
        soc = ASCEND_SOC[selected]
        if os.environ.get("UCM_MODEL_CHECK_ASCEND_SOC", soc) != soc:
            pytest.fail(
                f"The {selected} profile requires UCM_MODEL_CHECK_ASCEND_SOC={soc}"
            )
        native_device = "npu"
        platform_args = ["--ascend-soc", soc]
    else:
        selected = os.environ.get("UCM_MODEL_CHECK_CUDA_CAPABILITY", "9.0")
        if selected not in CUDA_CASES:
            pytest.fail(f"No CUDA deployments for capability {selected!r}")
        native_device = "cuda"
        platform_args = ["--cuda-capability", selected]
    if selected != profile:
        pytest.skip(f"Select the {profile} profile to run this deployment")

    if os.environ.get("UCM_MODEL_CHECK_CONNECTOR", "v1") != "v1":
        pytest.fail("The deployment matrix requires the v1 UcmPipelineStore connector")
    kv_device = os.environ.get("UCM_MODEL_CHECK_KV_DEVICE", native_device)
    if kv_device not in ("cpu", native_device):
        pytest.fail(f"The {platform} matrix supports cpu or {native_device} KV tensors")

    env = offline_env()
    for name, value in (
        ("VLLM_PP_LAYER_PARTITION", case.pp_partition),
        ("VLLM_KV_CACHE_LAYOUT", case.kv_layout),
        ("VLLM_SSM_CONV_STATE_LAYOUT", case.ssm_layout),
    ):
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value

    cmd = [
        sys.executable,
        "-m",
        RUNNER,
        "--platform",
        platform,
        "--kv-device",
        kv_device,
        "--store",
        "native",
        *platform_args,
        "--connector",
        "v1",
        "--trust-remote-code",
        "--model",
        str(resolve_local_model(platform, case.model_id)),
        "--tp",
        str(case.tp),
        "--pp",
        str(case.pp),
        "--pcp",
        str(case.pcp),
        "--dcp",
        str(case.dcp),
        "--tokens",
        os.environ.get("UCM_MODEL_CHECK_TOKENS", "32783"),
        "--max-num-batched-tokens",
        os.environ.get("UCM_MODEL_CHECK_BATCH_TOKENS", "8192"),
        "--use-layerwise" if case.layerwise else "--no-use-layerwise",
        *case.flags,
    ]
    if pipeline := os.environ.get("UCM_MODEL_CHECK_STORE_PIPELINE"):
        cmd.extend(["--store-pipeline", pipeline])
    if case.ep:
        cmd.append("--enable-expert-parallel")
    if case.speculative_config is not None:
        speculative = case.speculative_config.copy()
        if "model" in speculative:
            draft_dir = resolve_local_model(platform, str(speculative["model"]))
            speculative["model"] = str(draft_dir)
        cmd.extend(["--speculative-config", json.dumps(speculative)])
    subprocess.run(cmd, check=True, env=env)
