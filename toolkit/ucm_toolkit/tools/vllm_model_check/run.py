# SPDX-License-Identifier: MIT
"""Run every case of a YAML spec, one model-check process per case.

Cases run concurrently, at most `--concurrency` at a time. Every case keeps
its own log under `--log-dir` and its output is mirrored to stdout with a
`[case-id]` prefix, so a concurrent run stays readable and attributable.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .spec import SpecError, case_env, case_id_of, load_cases_spec

RUNNER = f"{__package__}.case"
SKIP_EXIT_CODE = 3
DEFAULT_CONCURRENCY = 4
DEFAULT_LOG_DIR = "model-check-logs"
FAILURE_TAIL_LINES = 40
TERMINATE_GRACE_SECONDS = 10.0

_print_lock = threading.Lock()
_active_lock = threading.Lock()
_active: set[subprocess.Popen] = set()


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
            classname="vllm-model-check",
            name=name,
            time=f"{elapsed:.3f}",
        )
        if status == "failed":
            ET.SubElement(case, "failure", message=message or "case failed")
        elif status == "skipped":
            ET.SubElement(case, "skipped", message=message)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _case_command(
    spec,
    name: str,
    model_root: Path,
    kv_device: str | None,
    phase_stall_seconds: float,
    phase_timeout: float,
) -> list[str]:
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
    return cmd


def _signal_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _terminate_children(grace_seconds: float = TERMINATE_GRACE_SECONDS) -> None:
    """Stop every running case so a cancelled run leaves no spinning workers."""
    with _active_lock:
        running = [process for process in _active if process.poll() is None]
    for process in running:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    for process in running:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)


def _install_signal_handlers() -> dict:
    def handler(signum, frame):
        _terminate_children()
        raise KeyboardInterrupt

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):
            continue
    return previous


def _restore_signal_handlers(previous: dict) -> None:
    for sig, old in previous.items():
        try:
            signal.signal(sig, old)
        except (ValueError, OSError):
            continue


def _run_case(
    name: str,
    case: dict,
    spec,
    model_root: Path,
    kv_device: str | None,
    phase_stall_seconds: float,
    phase_timeout: float,
    log_root: Path,
) -> tuple[str, float, str]:
    """Run one case in its own process group and stream its output."""
    cmd = _case_command(
        spec, name, model_root, kv_device, phase_stall_seconds, phase_timeout
    )
    env = {**case_env(case), "PYTHONUNBUFFERED": "1"}
    log_path = log_root / f"{name}.log"
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        with _active_lock:
            _active.add(process)
        try:
            for line in process.stdout:
                log.write(line)
                with _print_lock:
                    sys.stdout.write(f"[{name}] {line}")
                    sys.stdout.flush()
            returncode = process.wait()
        finally:
            with _active_lock:
                _active.discard(process)
    elapsed = time.monotonic() - started
    if returncode == SKIP_EXIT_CODE:
        return "skipped", elapsed, "case skipped"
    if returncode != 0:
        return "failed", elapsed, f"exit code {returncode}"
    return "passed", elapsed, ""


def _print_log_tail(log_path: Path, name: str) -> None:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    print(f"--- {name} log tail ({log_path}) ---", flush=True)
    for line in lines[-FAILURE_TAIL_LINES:]:
        print(line, flush=True)


def run_cases(
    spec,
    model_root: Path,
    kv_device: str | None,
    only: str | None,
    phase_stall_seconds: float,
    phase_timeout: float,
    concurrency: int = DEFAULT_CONCURRENCY,
    log_dir: Path | str = DEFAULT_LOG_DIR,
) -> list[tuple[str, str, float, str]]:
    """Run every selected case, at most `concurrency` at a time."""
    selected = []
    for case in spec.cases:
        name = case_id_of(spec.platform, spec.profile, case)
        if only and name != only:
            continue
        selected.append((name, case))
    if not selected:
        return []
    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, tuple[str, str, float, str]] = {}
    previous = _install_signal_handlers()
    pool = ThreadPoolExecutor(max_workers=max(1, int(concurrency)))
    try:
        futures = {
            pool.submit(
                _run_case,
                name,
                case,
                spec,
                model_root,
                kv_device,
                phase_stall_seconds,
                phase_timeout,
                log_root,
            ): name
            for name, case in selected
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                status, elapsed, message = future.result()
            except Exception as error:  # a case that could not even start
                status, elapsed = "failed", 0.0
                message = f"{type(error).__name__}: {error}"
            results[name] = (name, status, elapsed, message)
            suffix = f" - {message}" if message else ""
            print(f"[{status}] {name} ({elapsed:.1f}s){suffix}", flush=True)
            if status == "failed":
                _print_log_tail(log_root / f"{name}.log", name)
    except KeyboardInterrupt:
        _terminate_children()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    finally:
        _restore_signal_handlers(previous)
    return [results[name] for name, _ in selected if name in results]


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
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="run at most this many cases at once (default: %(default)s)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(DEFAULT_LOG_DIR),
        help="directory for the per-case logs (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    try:
        spec = load_cases_spec(args.cases)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = run_cases(
        spec,
        args.model_root,
        args.kv_device,
        args.only,
        args.phase_stall_seconds,
        args.phase_timeout,
        concurrency=args.concurrency,
        log_dir=args.log_dir,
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
