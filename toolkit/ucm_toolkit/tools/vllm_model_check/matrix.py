# SPDX-License-Identifier: MIT
"""Run every case of a YAML spec, one model-check process per case."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .spec import SpecError, case_env, case_id_of, load_cases_spec

RUNNER = f"{__package__}.run"
SKIP_EXIT_CODE = 3


def write_junit(path: Path, results: list[tuple[str, str, float, str]]) -> None:
    """Write a JUnit report: one testcase per case id."""
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        name="vllm-model-check",
        tests=str(len(results)),
        failures=str(sum(1 for r in results if r[1] == "failed")),
        skipped=str(sum(1 for r in results if r[1] == "skipped")),
        time=f"{sum(r[2] for r in results):.3f}",
    )
    for name, status, elapsed, message in results:
        case = ET.SubElement(
            suite,
            "testcase",
            classname="test_parallel_roundtrip_matrix",
            name=name,
            time=f"{elapsed:.3f}",
        )
        if status == "failed":
            ET.SubElement(case, "failure", message=message or "case failed")
        elif status == "skipped":
            ET.SubElement(case, "skipped", message=message)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run_matrix(
    spec,
    model_root: Path,
    kv_device: str | None,
    only: str | None,
    phase_stall_seconds: float,
    phase_timeout: float,
) -> list[tuple[str, str, float, str]]:
    """Run every selected case and collect (id, status, seconds, message)."""
    results: list[tuple[str, str, float, str]] = []
    for case in spec.cases:
        name = case_id_of(spec.platform, spec.profile, case)
        if only and name != only:
            continue
        cmd = [
            sys.executable,
            "-m",
            RUNNER,
            "--cases",
            str(spec.path),
            "--only",
            name,
            "--model-root",
            str(model_root),
            "--phase-stall-seconds",
            str(phase_stall_seconds),
            "--phase-timeout",
            str(phase_timeout),
        ]
        if kv_device:
            cmd.extend(["--kv-device", kv_device])
        started = time.monotonic()
        completed = subprocess.run(cmd, env=case_env(case))
        elapsed = time.monotonic() - started
        if completed.returncode == SKIP_EXIT_CODE:
            status, message = "skipped", "case skipped"
        elif completed.returncode != 0:
            status, message = "failed", f"exit code {completed.returncode}"
        else:
            status, message = "passed", ""
        results.append((name, status, elapsed, message))
        suffix = f" - {message}" if message else ""
        print(f"[{status}] {name} ({elapsed:.1f}s){suffix}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ucm_toolkit.tools.vllm_model_check",
        description="Run a YAML case spec, one model-check process per case.",
    )
    parser.add_argument("--cases", required=True, type=Path, help="YAML case spec")
    parser.add_argument(
        "--model-root",
        required=True,
        type=Path,
        help="provisioned model metadata root",
    )
    parser.add_argument(
        "--kv-device",
        help="KV device for the run; cpu keeps KV on the host",
    )
    parser.add_argument("--junitxml", type=Path, help="write a JUnit XML report")
    parser.add_argument("--only", help="run exactly this case id")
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
    args = parser.parse_args(argv)
    try:
        spec = load_cases_spec(args.cases)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = run_matrix(
        spec,
        args.model_root,
        args.kv_device,
        args.only,
        args.phase_stall_seconds,
        args.phase_timeout,
    )
    if not results:
        print("error: no case matched", file=sys.stderr)
        return 2
    if args.junitxml:
        write_junit(args.junitxml, results)
    failed = [name for name, status, _, _ in results if status == "failed"]
    print(
        f"{len(results) - len(failed)} passed, {len(failed)} failed, "
        f"{sum(1 for r in results if r[1] == 'skipped')} skipped",
        flush=True,
    )
    return 1 if failed else 0
