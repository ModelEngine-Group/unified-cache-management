# SPDX-License-Identifier: MIT
"""CLI entry and engine-neutral lifecycle for one model-check case."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .core.phase_runner import run_roundtrip
from .core.planner import resolve_schedule_plan, verify_prefill_steps
from .registry import create_adapter
from .spec import (
    CONFIG_SCHEMA_VERSION,
    ModelCaseConfig,
    ModelCheckCaseConfig,
    ModelCheckConfig,
    SkipCase,
    SpecError,
    UcmCaseConfig,
    VllmCaseConfig,
    build_args,
    load_cases_spec,
)

__all__ = [
    "main",
    "parse_args",
    "resolve_schedule_plan",
    "run",
    "verify_prefill_steps",
    "worker_options",
]


def parse_args(argv: list[str] | None = None) -> ModelCheckConfig:
    parser = argparse.ArgumentParser(
        prog="python -m ucm_toolkit.tools.vllm_model_check.case",
        description="Run one case of a model-check spec.",
    )
    parser.add_argument("--cases", required=True, type=Path, help="YAML case spec")
    parser.add_argument("--only", required=True, help="case id to run")
    parser.add_argument(
        "--model-root",
        required=True,
        type=Path,
        help="provisioned model metadata root",
    )
    parser.add_argument(
        "--kv-device",
        choices=("cpu", "npu", "cuda"),
        help="KV device for the run; defaults to the platform device",
    )
    parser.add_argument(
        "--phase-stall-seconds",
        type=float,
        default=300.0,
        help="fail a phase after this long without progress (default: 300)",
    )
    parser.add_argument(
        "--phase-timeout",
        type=float,
        default=0.0,
        help="optional total budget per phase; 0 disables it (default: 0)",
    )
    entry = parser.parse_args(argv)
    spec = load_cases_spec(entry.cases)
    case = spec.case_by_id(entry.only)
    args = build_args(spec.platform, case, entry.model_root, entry.kv_device)
    return replace(
        args,
        phase_stall_seconds=entry.phase_stall_seconds,
        phase_timeout=entry.phase_timeout,
    )


def worker_options() -> ModelCheckConfig:
    """Rebuild the same immutable launch description in an MP worker."""
    payload = json.loads(os.environ["UCM_MODEL_CHECK_LAUNCH"])
    schema_version = payload.pop("schema_version", CONFIG_SCHEMA_VERSION)
    if schema_version != CONFIG_SCHEMA_VERSION:
        raise SpecError(
            f"Unsupported model-check schema_version={schema_version}; "
            f"expected {CONFIG_SCHEMA_VERSION}"
        )
    blocks = {
        "model": ModelCaseConfig(**payload.pop("model")),
        "vllm": VllmCaseConfig(**payload.pop("vllm")),
        "ucm": UcmCaseConfig(**payload.pop("ucm")),
        "model_check": ModelCheckCaseConfig(**payload.pop("model_check")),
    }
    return ModelCheckConfig(**blocks, **payload)


def _store_label(args: ModelCheckConfig) -> str:
    if args.ucm.ucm_config:
        return str(args.ucm.ucm_config)
    for entry in args.ucm.extra.get("ucm_connectors") or ():
        pipeline = (entry.get("ucm_connector_config") or {}).get("store_pipeline")
        if pipeline:
            return str(pipeline)
    return "Cache|Posix" if args.vllm.pp > 1 else "Cache"


def run(args: ModelCheckConfig, cleanup: ExitStack) -> dict[str, int]:
    adapter = create_adapter()
    adapter.prepare(args)
    session = adapter.open_session(args, cleanup)
    return run_roundtrip(session, args)


def main(argv: list[str] | None = None) -> None:
    try:
        args = parse_args(argv)
    except SkipCase as exc:
        print(f"skip: {exc}", flush=True)
        raise SystemExit(3)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    os.environ.setdefault("ENABLE_UCM_PATCH", "1")
    if args.kv_device == "cpu":
        os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_DISTRIBUTED_USE_SPLIT_GROUP"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["LOCAL_WORLD_SIZE"] = str(args.vllm.tp * args.vllm.pp * args.vllm.pcp)
    print(f"Model-check arguments: {vars(args)}", flush=True)
    with (
        TemporaryDirectory(prefix="ucm-model-check-") as scratch,
        ExitStack() as cleanup,
    ):
        args.scratch = scratch
        os.environ["UCM_MODEL_CHECK_LAUNCH"] = json.dumps(asdict(args), default=str)
        summary = run(args, cleanup)
    store = _store_label(args)
    print(
        f"PASS: connector={args.ucm.connector}, TP={args.vllm.tp} PP={args.vllm.pp} "
        f"PCP={args.vllm.pcp} DCP={args.vllm.dcp}, kv={args.kv_device}, store={store}, "
        f"hit={summary['external_hit_tokens']}/{summary['tokens']}, {summary}",
        flush=True,
    )


if __name__ == "__mp_main__" and "UCM_MODEL_CHECK_LAUNCH" in os.environ:
    create_adapter().prepare(worker_options())
elif __name__ == "__main__":
    main()
