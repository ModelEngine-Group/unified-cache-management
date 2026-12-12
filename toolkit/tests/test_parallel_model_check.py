# SPDX-License-Identifier: MIT
"""Pytest entry points for card-less MRV2 parallel verification (UCM v1 & v2)."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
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


def platform_flags(platform: str, *, default_soc: str = "A2") -> list[str]:
    if platform == "cuda":
        cap = os.environ.get("UCM_MODEL_CHECK_CUDA_CAPABILITY", "9.0")
        return ["--platform", "cuda-sim", "--cuda-capability", cap]
    if platform == "ascend":
        soc = os.environ.get("UCM_MODEL_CHECK_ASCEND_SOC", default_soc)
        return ["--platform", "ascend-sim", "--ascend-soc", soc]
    raise ValueError(f"Unsupported platform: {platform}")


def selected_connector() -> str:
    connector = os.environ.get("UCM_MODEL_CHECK_CONNECTOR", "v1")
    if connector not in ("v1", "v2"):
        raise ValueError(f"UCM_MODEL_CHECK_CONNECTOR must be v1 or v2, got {connector!r}")
    return connector


def selected_platform() -> str:
    platform = os.environ.get("UCM_MODEL_CHECK_PLATFORM", "")
    if not platform:
        pytest.skip("Set UCM_MODEL_CHECK_PLATFORM=ascend|cuda to run parallel matrix")
    if platform not in ("ascend", "cuda"):
        raise ValueError(f"Unsupported UCM_MODEL_CHECK_PLATFORM={platform!r}")
    return platform


def ascend_prefill_profile() -> str:
    profile = os.environ.get("UCM_MODEL_CHECK_ASCEND_PROFILE", "a3")
    if profile not in ("a3", "950dt", "smoke"):
        raise ValueError(
            f"UCM_MODEL_CHECK_ASCEND_PROFILE must be a3, 950dt or smoke, got {profile!r}"
        )
    return profile


def selected_smoke_platform(*, dcp: int) -> str:
    platform = selected_platform()
    if platform == "ascend" and (ascend_prefill_profile() != "smoke" or dcp > 1):
        pytest.skip("Select the Ascend smoke profile for the DCP1 reduced matrix")
    return platform


@dataclass(frozen=True)
class AscendPrefillCase:
    model_id: str
    tp: int
    spec_method: str
    spec_tokens: int
    pp: int = 1
    pcp: int = 1
    pp_partition: str | None = None
    kv_layout: str | None = None
    draft_model: str | None = None
    spec_options: dict[str, bool | int | str] = field(default_factory=dict)
    flags: tuple[str, ...] = ()
    layerwise: bool = False


@dataclass(frozen=True)
class SpeculativeRecipe:
    ascend_spec: dict[str, bool | int | str]
    cuda_spec: dict[str, bool | int | str]
    ascend_draft_model: str | None = None
    cuda_draft_model: str | None = None
    ascend_extra_args: tuple[str, ...] = ()
    cuda_extra_args: tuple[str, ...] = ()


# vllm-ascend/docs/source/tutorials/models: Prefill in the KV Cache Pool
# examples, and ordinary PD for Qwen3.8-27B. One DP replica; basic DCP1 profiles.
# A3 GLM-5.3 scales PCP from 16 to 4 and Kimi-K3 scales TP (and draft TP) to 4
# so every profile stays within 16 local processes while preserving PP stages.
ASCEND_PREFILL_CASES = {
    "a3": (
        AscendPrefillCase(
            "glm-5.3", 1, "mtp", 1, pp=2, pcp=4, pp_partition="41,37", kv_layout="HND",
            flags=("--quantization", "ascend", "--kv-cache-dtype", "int8",
                   "--indexer-kv-dtype", "int8"),
            spec_options={"enforce_eager": True}, layerwise=True,
        ),
        AscendPrefillCase(
            "glm-5.3-flash", 1, "deepseek_mtp", 3, pcp=16,
            flags=("--quantization", "ascend", "--kv-cache-dtype", "int8",
                   "--mamba-cache-mode", "align", "--mamba-ssm-cache-dtype", "bfloat16"),
            spec_options={"enforce_eager": True},
        ),
        AscendPrefillCase(
            "minimax-m3", 4, "eagle3", 3, pp=4, pp_partition="16,15,15,14",
            flags=("--quantization", "ascend"), draft_model="minimax-m3-eagle3-gqa",
        ),
        AscendPrefillCase(
            "minimax-m3.1-flash", 4, "dspark", 7, pp=4,
            pp_partition="15,15,15,15",
            flags=("--quantization", "ascend", "--dtype", "bfloat16",
                   "--kv-cache-dtype", "bfloat16", "--block-size", "128",
                   "--disable-hybrid-kv-cache-manager"),
            spec_options={"enforce_eager": True, "kv_cache_dtype": "bfloat16"},
        ),
        AscendPrefillCase(
            "deepseek-v4-flash", 1, "dspark", 5, pcp=8,
            flags=("--quantization", "ascend", "--block-size", "32",
                   "--indexer-kv-dtype", "int8"),
            spec_options={"enforce_eager": True},
        ),
        AscendPrefillCase(
            "deepseek-v4.1-flash-w4a8", 1, "dspark", 5, pcp=4,
            flags=("--quantization", "ascend", "--block-size", "128"), layerwise=True,
        ),
        AscendPrefillCase(
            "kimi-k3", 4, "dspark", 7, pp=4, pp_partition="25,25,24,19",
            draft_model="kimi-k3-dspark-mla",
            spec_options={"draft_tensor_parallel_size": 4, "draft_sample_method": "greedy",
                          "enforce_eager": True},
        ),
        AscendPrefillCase(
            "qwen3.8-27b", 2, "qwen3_5_mtp", 3, flags=("--quantization", "ascend"),
        ),
        AscendPrefillCase(
            "qwen3.8-flash-next", 2, "qwen3_5_mtp", 3, pp=2,
            flags=("--quantization", "ascend", "--mamba-cache-mode", "align",
                   "--mamba-ssm-cache-dtype", "bfloat16"),
            spec_options={"enforce_eager": True},
        ),
    ),
    "950dt": (
        AscendPrefillCase(
            "glm-5.3-950dt", 1, "deepseek_mtp", 1, pp=2, pcp=8,
            pp_partition="42,36", kv_layout="HND",
            flags=("--quantization", "ascend", "--kv-cache-dtype", "fp8",
                   "--indexer-kv-dtype", "fp8"),
            spec_options={"enforce_eager": True}, layerwise=True,
        ),
        AscendPrefillCase(
            "glm-5.3-flash-950dt", 1, "deepseek_mtp", 5, pcp=8,
            flags=("--quantization", "ascend", "--kv-cache-dtype", "fp8",
                   "--indexer-kv-dtype", "fp8", "--mamba-cache-mode", "align", "--use-replayssm"),
            layerwise=True,
        ),
        AscendPrefillCase(
            "minimax-m3-950dt", 4, "eagle3", 3, draft_model="minimax-m3-eagle3-gqa",
            flags=("--quantization", "mxfp8", "--kv-cache-dtype", "fp8", "--dtype", "bfloat16"),
            spec_options={"kv_cache_dtype": "bfloat16"},
        ),
        AscendPrefillCase(
            "minimax-m3.1-flash-950dt", 4, "dspark", 7, pp=2,
            flags=("--quantization", "ascend", "--dtype", "bfloat16",
                   "--kv-cache-dtype", "fp8", "--disable-hybrid-kv-cache-manager"),
            spec_options={"enforce_eager": True, "kv_cache_dtype": "bfloat16"},
        ),
        AscendPrefillCase(
            "deepseek-v4-flash-950dt", 1, "dspark", 5, pcp=4,
            flags=("--block-size", "32", "--kv-cache-dtype", "fp8", "--indexer-kv-dtype", "fp8"),
            spec_options={"enforce_eager": True}, layerwise=True,
        ),
        AscendPrefillCase(
            "deepseek-v4.1-flash-950dt", 1, "dspark", 5,
            flags=("--block-size", "128", "--quantization", "deepseek_v4_fp8"),
            spec_options={"enforce_eager": True},
        ),
        AscendPrefillCase(
            "kimi-k3-950dt", 4, "dspark", 7, pp=4, pp_partition="24,24,24,21",
            draft_model="kimi-k3-dspark-950dt",
            spec_options={"draft_tensor_parallel_size": 4, "draft_sample_method": "greedy",
                          "enforce_eager": True},
        ),
        AscendPrefillCase(
            "qwen3.8-27b-950dt", 1, "qwen3_5_mtp", 3,
            flags=("--quantization", "ascend", "--kv-cache-dtype", "mxfp8"),
        ),
        AscendPrefillCase(
            "qwen3.8-flash-next-950dt", 2, "qwen3_5_mtp", 3,
            flags=("--quantization", "ascend", "--mamba-cache-mode", "align",
                   "--mamba-ssm-cache-dtype", "bfloat16"),
        ),
    ),
}


# Smoke cases share a topology and IO policy across both decoding modes.
# Ascend configs follow vllm-ascend/docs/source/tutorials/models/ (v0.34.0);
# CUDA configs follow vllm/recipes/models/ (recipes.vllm.ai). Each platform keeps
# its own speculative_config and KV-layout flags so neither leaks into the other.
# Cases that require an external draft checkpoint skip cleanly if absent from
# manifest.json.
SPECULATIVE_RECIPES = {
    "glm-5.3": SpeculativeRecipe(
        ascend_spec={
            "method": "deepseek_mtp",
            "num_speculative_tokens": 3,
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "mtp",
            "num_speculative_tokens": 5,
        },
        cuda_extra_args=("--kv-cache-dtype", "fp8_e4m3"),
    ),
    "glm-5.3-flash": SpeculativeRecipe(
        ascend_spec={
            "method": "deepseek_mtp",
            "num_speculative_tokens": 3,
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "mtp",
            "num_speculative_tokens": 5,
        },
        ascend_extra_args=(
            "--mamba-cache-mode",
            "align",
            "--mamba-ssm-cache-dtype",
            "bfloat16",
        ),
        cuda_extra_args=("--kv-cache-dtype", "fp8"),
    ),
    "deepseek-v4-flash": SpeculativeRecipe(
        ascend_spec={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
        },
        cuda_extra_args=("--block-size", "256"),
    ),
    "deepseek-v4.1-flash": SpeculativeRecipe(
        ascend_spec={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": True,
        },
    ),
    "qwen3.8-27b": SpeculativeRecipe(
        ascend_spec={
            "method": "qwen3_5_mtp",
            "num_speculative_tokens": 3,
        },
        cuda_spec={
            "method": "mtp",
            "num_speculative_tokens": 3,
        },
    ),
    "qwen3.8-flash-next": SpeculativeRecipe(
        ascend_spec={
            "method": "qwen3_5_mtp",
            "num_speculative_tokens": 3,
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "mtp",
            "num_speculative_tokens": 3,
        },
        ascend_extra_args=(
            "--mamba-cache-mode",
            "align",
            "--mamba-ssm-cache-dtype",
            "bfloat16",
        ),
    ),
    "minimax-m3": SpeculativeRecipe(
        ascend_spec={
            "method": "eagle3",
            "num_speculative_tokens": 3,
        },
        cuda_spec={
            "method": "eagle3",
            "num_speculative_tokens": 3,
            "attention_backend": "FLASH_ATTN",
        },
        ascend_draft_model="minimax-m3-eagle3-gqa",
        cuda_draft_model="minimax-m3-eagle3-gqa",
    ),
    "minimax-m3.1-flash": SpeculativeRecipe(
        ascend_spec={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enforce_eager": True,
            "kv_cache_dtype": "bfloat16",
        },
        cuda_spec={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "kv_cache_dtype": "fp8",
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
        },
    ),
    "kimi-k3": SpeculativeRecipe(
        ascend_spec={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
            "enforce_eager": True,
        },
        cuda_spec={
            "method": "dspark",
            "num_speculative_tokens": 8,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
        },
        ascend_draft_model="kimi-k3-dspark-mla",
        cuda_draft_model="kimi-k3-dspark",
    ),
}


# Parallel topologies for verification across UCMDirect/CP, FAWA
# (hma_connector), and HLA (hla_connector).
# (case_id, model_id, tp, pp, pcp, dcp, extra_args)
# Every case runs with --auto-align-chunks 4 so prompt length and per-step batch
# budget automatically align to the real runtime hit_alignment (including padded
# Mamba/KDA block sizes and FAWA chunks) and create a State checkpoint at 75%.
PARALLEL_CASES = [
    # ---- ucm_connector (GLM-5.3, MiniMax-M3) -------------------------------
    ("glm53-tp2", "glm-5.3", 2, 1, 1, 1, ["--block-size", "128"]),
    ("glm53-pp2-tp2", "glm-5.3", 2, 2, 1, 1, ["--block-size", "128"]),
    ("glm53-pcp2-tp2", "glm-5.3", 2, 1, 2, 1, ["--block-size", "128"]),
    (
        "glm53-dcp2-tp2",
        "glm-5.3",
        2,
        1,
        1,
        2,
        ["--block-size", "128", "--cp-kv-cache-interleave-size", "128"],
    ),
    (
        "glm53-pcp2-dcp2-tp2",
        "glm-5.3",
        2,
        1,
        2,
        2,
        ["--block-size", "128", "--cp-kv-cache-interleave-size", "128"],
    ),
    (
        "glm53-pp2-pcp2-dcp2-tp2",
        "glm-5.3",
        2,
        2,
        2,
        2,
        ["--block-size", "128", "--cp-kv-cache-interleave-size", "128"],
    ),
    # ---- MultiConnector ([MockPDHandshakeConnector, UCMConnector]) ---------
    # Control (PP=1) + PP handshake repro (PP=2), mimicking Ascend Mooncake+UCM.
    (
        "glm53-tp2-multi-pd-first",
        "glm-5.3",
        2,
        1,
        1,
        1,
        ["--block-size", "128", "--multi-connector", "pd-first"],
    ),
    (
        "glm53-pp2-tp2-multi-pd-first",
        "glm-5.3",
        2,
        2,
        1,
        1,
        ["--block-size", "128", "--multi-connector", "pd-first"],
    ),
    ("minimax-m3-tp2", "minimax-m3", 2, 1, 1, 1, ["--block-size", "128"]),
    ("minimax-m3-pp2-tp2", "minimax-m3", 2, 2, 1, 1, ["--block-size", "128"]),
    ("minimax-m3-tp8", "minimax-m3", 8, 1, 1, 1, ["--block-size", "128"]),
    (
        "minimax-m31-flash-tp2",
        "minimax-m3.1-flash",
        2, 1, 1, 1,
        ["--block-size", "128", "--disable-hybrid-kv-cache-manager"],
    ),
    # ---- hma_connector / FAWA (DeepSeek-V4-Flash, DeepSeek-V4.1-Flash) -----
    ("dsv4-flash-tp2", "deepseek-v4-flash", 2, 1, 1, 1, []),
    ("dsv4-flash-tp2-pcp2", "deepseek-v4-flash", 2, 1, 2, 1, []),
    ("dsv41-flash-tp2", "deepseek-v4.1-flash", 2, 1, 1, 1, ["--block-size", "128"]),
    (
        "dsv41-flash-tp2-pcp2",
        "deepseek-v4.1-flash",
        2,
        1,
        2,
        1,
        ["--block-size", "128"],
    ),
    # ---- hla_connector / Hybrid MLA+KDA/Mamba (use production TP to avoid
    #      oversized per-rank state padding) ---------------------------------
    ("glm53-flash-tp4", "glm-5.3-flash", 4, 1, 1, 1, ["--block-size", "128"]),
    ("kimi-k3-tp4", "kimi-k3", 4, 1, 1, 1, ["--block-size", "128"]),
    ("qwen-fn-tp2", "qwen3.8-flash-next", 2, 1, 1, 1, []),
    ("glm53-flash-tp8", "glm-5.3-flash", 8, 1, 1, 1, ["--block-size", "128"]),
    ("glm53-flash-tp8-pcp2", "glm-5.3-flash", 8, 1, 2, 1, ["--block-size", "128"]),
    ("kimi-k3-tp8", "kimi-k3", 8, 1, 1, 1, ["--block-size", "128"]),
    ("kimi-k3-tp8-pcp2", "kimi-k3", 8, 1, 2, 1, ["--block-size", "128"]),
    ("qwen27b-tp2", "qwen3.8-27b", 2, 1, 1, 1, ["--block-size", "128"]),
    ("qwen27b-tp2-pcp2", "qwen3.8-27b", 2, 1, 2, 1, ["--block-size", "128"]),
    ("qwen-fn-tp4", "qwen3.8-flash-next", 4, 1, 1, 1, ["--block-size", "1536"]),
    # ---- Whole-block request-async (--no-use-layerwise, PP=1) --------------
    (
        "glm53-tp2-async",
        "glm-5.3",
        2,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-pcp2-dcp2-tp2-async",
        "glm-5.3",
        2,
        1,
        2,
        2,
        [
            "--block-size",
            "128",
            "--cp-kv-cache-interleave-size",
            "128",
            "--no-use-layerwise",
        ],
    ),
    (
        "glm53-tp2-multi-pd-first-async",
        "glm-5.3",
        2,
        1,
        1,
        1,
        [
            "--block-size",
            "128",
            "--multi-connector",
            "pd-first",
            "--no-use-layerwise",
        ],
    ),
    # PP>1 whole-block async is supported by the direct-PP path.
    (
        "minimax-m3-pp2-tp2-async",
        "minimax-m3",
        2, 2, 1, 1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-pp2-tp2-async",
        "glm-5.3",
        2,
        2,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-pp2-tp2-multi-pd-first-async",
        "glm-5.3",
        2,
        2,
        1,
        1,
        [
            "--block-size",
            "128",
            "--multi-connector",
            "pd-first",
            "--no-use-layerwise",
        ],
    ),
    (
        "glm53-pp2-pcp2-dcp2-tp2-async",
        "glm-5.3",
        2,
        2,
        2,
        2,
        [
            "--block-size",
            "128",
            "--cp-kv-cache-interleave-size",
            "128",
            "--no-use-layerwise",
        ],
    ),
    (
        "qwen27b-tp2-async",
        "qwen3.8-27b",
        2,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-flash-tp8-async",
        "glm-5.3-flash",
        8,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "qwen-fn-tp4-async",
        "qwen3.8-flash-next",
        4,
        1,
        1,
        1,
        ["--block-size", "1536", "--no-use-layerwise"],
    ),
    # ---- Layerwise parity: whole-block async for every PP=1 layerwise case --
    # PP>1 whole-block async is covered by the glm53 PP2 cases above.
    (
        "glm53-pcp2-tp2-async",
        "glm-5.3",
        2,
        1,
        2,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-dcp2-tp2-async",
        "glm-5.3",
        2,
        1,
        1,
        2,
        [
            "--block-size",
            "128",
            "--cp-kv-cache-interleave-size",
            "128",
            "--no-use-layerwise",
        ],
    ),
    (
        "minimax-m3-tp2-async",
        "minimax-m3",
        2,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "minimax-m3-tp8-async",
        "minimax-m3",
        8,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "glm53-flash-tp8-pcp2-async",
        "glm-5.3-flash",
        8,
        1,
        2,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "kimi-k3-tp8-async",
        "kimi-k3",
        8,
        1,
        1,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "kimi-k3-tp8-pcp2-async",
        "kimi-k3",
        8,
        1,
        2,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
    (
        "qwen27b-tp2-pcp2-async",
        "qwen3.8-27b",
        2,
        1,
        2,
        1,
        ["--block-size", "128", "--no-use-layerwise"],
    ),
]

V1_PARTIAL_MISS_CASES = {
    "glm53-pp2-tp2": "pp-stage",
    "glm53-dcp2-tp2": "dcp-shard",
}

V1_LOAD_DELAY_CASES = {
    "glm53-tp2-async": 4,
    "glm53-pcp2-dcp2-tp2-async": 4,
    "glm53-tp2-multi-pd-first-async": 4,
    "glm53-pp2-tp2-async": 4,
    "glm53-pp2-tp2-multi-pd-first-async": 4,
    "glm53-pp2-pcp2-dcp2-tp2-async": 4,
    "dsv41-flash-tp2": 4,
    "qwen27b-tp2-async": 4,
    "glm53-flash-tp8-async": 4,
    "qwen-fn-tp4-async": 4,
    "glm53-pcp2-tp2-async": 4,
    "glm53-dcp2-tp2-async": 4,
    "minimax-m3-pp2-tp2-async": 4,
    "minimax-m3-tp2-async": 4,
    "minimax-m3-tp8-async": 4,
    "glm53-flash-tp8-pcp2-async": 4,
    "kimi-k3-tp8-async": 4,
    "kimi-k3-tp8-pcp2-async": 4,
    "qwen27b-tp2-pcp2-async": 4,
}

# Startup-rejection cases verifying unsupported v1 parallel configs fail fast
# inside UCM connectors instead of silently corrupting external KV cache.
# Only includes topologies that the engine itself permits (engine-banned combos
# such as DeepSeek-V4.1 PP/DCP, Qwen4Exp CP, GLM-Next KPool DCP, and SWA DCP
# are excluded).
# (case_id, model_id, tp, pp, pcp, dcp, extra_args, error_regex)
V1_REJECT_CASES = [
    (
        "hla-pp2-reject",
        "glm-5.3-flash",
        2,
        2,
        1,
        1,
        [],
        "Pipeline parallelism is not supported",
    ),
    (
        "fawa-v4-pp2-reject",
        "deepseek-v4-flash",
        2,
        2,
        1,
        1,
        [],
        "PP=DCP=1|Pipeline parallelism",
    ),
]


def _model_defaults(platform: str, model_id: str, model_dir: Path) -> list[str]:
    """Derive platform/checkpoint flags without clashing with checkpoint quant config."""
    if platform == "ascend":
        defaults = ["--trust-remote-code"]
        # Only pass --quantization ascend when the provisioned directory is an
        # Ascend ModelSlim checkpoint (carries quant_model_description.json).
        if (model_dir / "quant_model_description.json").is_file():
            defaults.extend(["--quantization", "ascend"])
        if model_id in ("glm-5.3", "glm-5.3-flash"):
            defaults.extend(["--kv-cache-dtype", "int8", "--indexer-kv-dtype", "int8"])
        if model_id == "deepseek-v4-flash":
            defaults.extend(["--block-size", "32", "--indexer-kv-dtype", "int8"])
        return defaults

    defaults = ["--trust-remote-code"]
    if model_id in (
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "kimi-k3",
        "qwen3.8-flash-next",
    ):
        defaults.extend(["--kv-cache-dtype", "fp8"])
    if model_id == "qwen3.8-flash-next":
        defaults.extend(["--indexer-kv-dtype", "fp8"])
    if model_id == "kimi-k3":
        defaults.extend(["--mamba-ssm-cache-dtype", "bfloat16"])
    return defaults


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
@pytest.mark.speculative
@pytest.mark.parametrize(
    ("profile", "case"),
    [
        pytest.param(profile, case, id=f"{profile}-{case.model_id.removesuffix('-950dt')}")
        for profile, cases in ASCEND_PREFILL_CASES.items()
        for case in cases
    ],
)
def test_ascend_prefill_model_check(profile, case):
    if selected_platform() != "ascend" or ascend_prefill_profile() != profile:
        pytest.skip(f"Select the Ascend {profile} profile to run this Prefill case")
    if selected_connector() != "v1":
        pytest.skip("Official Ascend Prefill matrix covers Connector v1")
    model_dir = resolve_local_model("ascend", case.model_id)
    speculative = {
        "method": case.spec_method,
        "num_speculative_tokens": case.spec_tokens,
        **case.spec_options,
    }
    if case.draft_model is not None:
        speculative["model"] = str(resolve_local_model("ascend", case.draft_model))

    env = offline_env()
    env.pop("VLLM_PP_LAYER_PARTITION", None)
    if case.pp_partition is not None:
        env["VLLM_PP_LAYER_PARTITION"] = case.pp_partition
    if case.kv_layout is not None:
        env["VLLM_KV_CACHE_LAYOUT"] = case.kv_layout

    cmd = [
        sys.executable,
        "-m",
        RUNNER,
        *platform_flags("ascend", default_soc="A3" if profile == "a3" else "A5"),
        "--connector", "v1",
        "--kv-role", "kv_producer",
        "--multi-connector", "pd-first",
        "--trust-remote-code",
        "--model", str(model_dir),
        "--tp", str(case.tp),
        "--pp", str(case.pp),
        "--pcp", str(case.pcp),
        "--dcp", "1",
        "--tokens", os.environ.get("UCM_MODEL_CHECK_TOKENS", "4096"),
        "--max-num-batched-tokens", os.environ.get("UCM_MODEL_CHECK_BATCH_TOKENS", "2048"),
        "--auto-align-chunks", os.environ.get("UCM_MODEL_CHECK_AUTO_ALIGN_CHUNKS", "4"),
        "--speculative-config", json.dumps(speculative),
        "--use-layerwise" if case.layerwise else "--no-use-layerwise",
        *case.flags,
    ]
    subprocess.run(cmd, check=True, env=env)


def _parallel_cases():
    for case in PARALLEL_CASES:
        case_id, model_id = case[:2]
        yield pytest.param(*case, None, id=case_id)
        recipe = SPECULATIVE_RECIPES[model_id]
        method = recipe.cuda_spec["method"]
        yield pytest.param(
            *case, recipe, id=f"{case_id}-{method}", marks=pytest.mark.speculative
        )


@pytest.mark.stage(2)
@pytest.mark.feature("connector")
@pytest.mark.parametrize(
    ("case_id", "model_id", "tp", "pp", "pcp", "dcp", "extra_args", "recipe"),
    list(_parallel_cases()),
)
def test_parallel_roundtrip_matrix(
    case_id, model_id, tp, pp, pcp, dcp, extra_args, recipe
):
    platform = selected_smoke_platform(dcp=dcp)
    connector = selected_connector()
    model_dir = resolve_local_model(platform, model_id)
    cmd = [
        sys.executable,
        "-m",
        RUNNER,
        "--connector",
        connector,
        *platform_flags(platform),
        *_model_defaults(platform, model_id, model_dir),
        "--model",
        str(model_dir),
        "--tp",
        str(tp),
        "--pp",
        str(pp),
        "--pcp",
        str(pcp),
        "--dcp",
        str(dcp),
        "--tokens",
        os.environ.get("UCM_MODEL_CHECK_TOKENS", "4096"),
        "--max-num-batched-tokens",
        os.environ.get("UCM_MODEL_CHECK_BATCH_TOKENS", "2048"),
        "--auto-align-chunks",
        os.environ.get("UCM_MODEL_CHECK_AUTO_ALIGN_CHUNKS", "4"),
        *extra_args,
    ]
    if platform == "cuda" and model_id == "qwen3.8-flash-next" and "--block-size" not in cmd:
        cmd.extend(["--block-size", "128"])
    if recipe is not None:
        if platform == "ascend":
            speculative = dict(recipe.ascend_spec)
            draft_model = recipe.ascend_draft_model
            cmd.extend(recipe.ascend_extra_args)
        else:
            speculative = dict(recipe.cuda_spec)
            draft_model = recipe.cuda_draft_model
            cmd.extend(recipe.cuda_extra_args)
        if draft_model is not None:
            speculative["model"] = str(resolve_local_model(platform, draft_model))
        if model_id == "kimi-k3":
            speculative["draft_tensor_parallel_size"] = tp
        cmd.extend(["--speculative-config", json.dumps(speculative)])
    if (
        platform == "ascend"
        and connector == "v1"
        and model_id == "kimi-k3"
        and pcp > 1
    ):
        # With sparse state retention, the last replay boundary can fall inside
        # a nominal prefill chunk as PCP changes the native Mamba block size.
        cmd.append("--prefix-at-replay-boundary")
    if connector == "v1" and case_id in V1_PARTIAL_MISS_CASES:
        cmd.extend(
            ["--partial-miss", V1_PARTIAL_MISS_CASES[case_id], "--verify-load-guards"]
        )
    if connector == "v1" and case_id in V1_LOAD_DELAY_CASES:
        cmd.extend(["--load-delay-polls", str(V1_LOAD_DELAY_CASES[case_id])])
    subprocess.run(cmd, check=True, env=offline_env())


@pytest.mark.stage(2)
@pytest.mark.feature("connector")
@pytest.mark.parametrize(
    ("case_id", "model_id", "tp", "pp", "pcp", "dcp", "extra_args", "error_regex"),
    V1_REJECT_CASES,
    ids=[case[0] for case in V1_REJECT_CASES],
)
def test_v1_unsupported_parallel_rejection(
    case_id, model_id, tp, pp, pcp, dcp, extra_args, error_regex
):
    if selected_connector() != "v1":
        pytest.skip("Startup-rejection matrix applies to v1 connector")
    platform = selected_smoke_platform(dcp=dcp)
    if platform == "ascend" and case_id in ("hla-pp2-reject", "fawa-v4-pp2-reject"):
        pytest.skip("Use the official Ascend topology to check HLA and FAWA support")
    model_dir = resolve_local_model(platform, model_id)
    cmd = [
        sys.executable,
        "-m",
        RUNNER,
        "--connector",
        "v1",
        *platform_flags(platform),
        *_model_defaults(platform, model_id, model_dir),
        "--model",
        str(model_dir),
        "--tp",
        str(tp),
        "--pp",
        str(pp),
        "--pcp",
        str(pcp),
        "--dcp",
        str(dcp),
        "--tokens",
        "1024",
        "--max-num-batched-tokens",
        "512",
        *extra_args,
        "--expect-reject",
        error_regex,
    ]
    subprocess.run(cmd, check=True, env=offline_env())
