# SPDX-License-Identifier: MIT
"""The entry point runs cases concurrently and keeps the report shape."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ucm_toolkit.tools.vllm_model_check import run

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
