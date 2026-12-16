"""CPU unit tests for online UCM runtime on/off control.

Covers the control-file/controller layer, the engine-facing HTTP service and
route installation, and the scheduler-side UCMConnector gating.  The
vLLM-heavy stubs come from ``test_ucm_connector_metrics`` so this file runs
without vLLM, CUDA/Ascend, or the native UCM extensions.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "test") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "test"))

import test_ucm_connector_metrics as stubs  # noqa: E402  (installs stubs)

ucm_connector_module = stubs.ucm_connector_module
fake_ucmmetrics = stubs.fake_ucmmetrics

import ucm.runtime_mode as runtime_mode_module  # noqa: E402
from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG  # noqa: E402
from ucm.integration.vllm.ucm_connector import (  # noqa: E402
    UCMConnector,
    UCMDirectConnector,
    UCMPDConnector,
)
from ucm.runtime_mode import (  # noqa: E402
    RuntimeModeController,
    UCMRuntimeMode,
    default_runtime_control_file,
    discover_runtime_targets,
    mode_gauge_value,
    normalize_engine_id,
    parse_runtime_control_content,
    parse_runtime_mode,
    read_runtime_control_file,
    read_runtime_statuses,
    resolve_runtime_control_settings,
    runtime_status_dir,
    runtime_status_file,
    write_runtime_control_file,
)
from ucm.runtime_mode_http import (  # noqa: E402
    RuntimeModeHttpService,
    mode_from_payload,
)


@pytest.fixture(autouse=True)
def _isolate_runtime_env_and_metrics(monkeypatch):
    monkeypatch.delenv("UCM_RUNTIME_CONTROL_FILE", raising=False)
    fake_ucmmetrics.updated.clear()
    yield
    fake_ucmmetrics.updated.clear()


@pytest.fixture
def tmp_path():
    """Per-test temp directory without relying on pytest's basetemp ACL setup.

    Some restricted Windows environments cannot traverse pytest's numbered
    temporary directory tree even though ``tempfile.mkdtemp`` works.  The
    tests only need a private writable directory, so create one directly.
    """
    # Use os.makedirs (default mode) rather than tempfile.mkdtemp: the latter
    # creates a 0o700 directory, which restricted-token Windows sandboxes may
    # not be able to traverse.
    path = Path(tempfile.gettempdir()) / f"ucm_runtime_mode_{uuid.uuid4().hex}"
    os.makedirs(path)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def recorded_update_names():
    return {name for update in fake_ucmmetrics.updated for name in update}


def _control(tmp_path, mode=None):
    path = tmp_path / "ucm_runtime_control_engine-0.json"
    if mode is not None:
        write_runtime_control_file(str(path), mode)
    return str(path)


def _make_controller(config, engine_id="engine-0", **kwargs):
    return RuntimeModeController.from_launch_config(
        config,
        engine_id,
        report_status=kwargs.pop("report_status", True),
        connector_name=kwargs.pop("connector_name", "UCMDirectConnector"),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Parsing, settings and helpers
# ---------------------------------------------------------------------------


class TestRuntimeModeParsing:
    def test_parse_runtime_mode_aliases(self):
        for text in ("enabled", "ENABLED", " enable ", "on", "true", "1", "full"):
            assert parse_runtime_mode(text) is UCMRuntimeMode.ENABLED
        for text in ("disabled", "DISABLE", " off ", "false", "0", "bypass"):
            assert parse_runtime_mode(text) is UCMRuntimeMode.DISABLED
        for value in (None, "", "bogus", "lite", 3, {"mode": "enabled"}):
            assert parse_runtime_mode(value) is None
        assert parse_runtime_mode(UCMRuntimeMode.DISABLED) is UCMRuntimeMode.DISABLED

    def test_parse_runtime_control_content(self):
        assert (
            parse_runtime_control_content('{"mode": "disabled"}')
            is UCMRuntimeMode.DISABLED
        )
        assert (
            parse_runtime_control_content('{"mode": "enabled", "extra": 1}')
            is UCMRuntimeMode.ENABLED
        )
        assert (
            parse_runtime_control_content('{"enabled": false}')
            is UCMRuntimeMode.DISABLED
        )
        assert (
            parse_runtime_control_content('{"enabled": true}') is UCMRuntimeMode.ENABLED
        )
        assert parse_runtime_control_content('"disabled"\n') is UCMRuntimeMode.DISABLED
        assert parse_runtime_control_content("disabled\n") is UCMRuntimeMode.DISABLED
        assert parse_runtime_control_content("  enabled  ") is UCMRuntimeMode.ENABLED
        for content in (
            "",
            "   \n ",
            "garbage",
            '{"mode": "bogus"}',
            '{"enabled": "maybe"}',
            "{}",
            "42",
        ):
            assert parse_runtime_control_content(content) is None

    def test_normalize_engine_id_and_default_path(self):
        assert normalize_engine_id("engine-0_dp3") == "engine-0"
        assert normalize_engine_id("engine-0") == "engine-0"
        assert normalize_engine_id("") == ""
        path = default_runtime_control_file("engine 0/a_dp2")
        assert "ucm_runtime_control_" in path
        assert path.endswith("ucm_runtime_control_engine_0_a.json")

    def test_invalid_initial_mode_raises(self):
        with pytest.raises(ValueError, match="runtime_mode"):
            resolve_runtime_control_settings({"runtime_mode": "bogus"})

    def test_default_settings_enable_control_with_auto_file(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            runtime_mode_module.tempfile, "gettempdir", lambda: str(tmp_path)
        )
        settings = resolve_runtime_control_settings(None, "engine-0")
        assert settings.initial_mode is UCMRuntimeMode.ENABLED
        assert settings.control_file == default_runtime_control_file("engine-0")
        assert settings.poll_interval_s == 1.0

    def test_explicit_config_beats_env_var(self, monkeypatch, tmp_path):
        explicit = str(tmp_path / "explicit.json")
        monkeypatch.setenv("UCM_RUNTIME_CONTROL_FILE", str(tmp_path / "env.json"))
        settings = resolve_runtime_control_settings(
            {"runtime_control_file": explicit}, "engine-0"
        )
        assert settings.control_file == explicit

    def test_env_var_used_when_config_omits_file(self, monkeypatch, tmp_path):
        env_file = str(tmp_path / "env.json")
        monkeypatch.setenv("UCM_RUNTIME_CONTROL_FILE", env_file)
        settings = resolve_runtime_control_settings({}, "engine-0")
        assert settings.control_file == env_file

    def test_control_can_be_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setenv("UCM_RUNTIME_CONTROL_FILE", str(tmp_path / "env.json"))
        for launch_config in (
            {"runtime_control_enabled": False, "runtime_control_file": "/x/y.json"},
            {"runtime_control_file": ""},
            {"runtime_control_enabled": False},
        ):
            settings = resolve_runtime_control_settings(launch_config, "engine-0")
            assert settings.control_file is None

    def test_initial_mode_and_interval_from_config(self, tmp_path):
        settings = resolve_runtime_control_settings(
            {
                "runtime_mode": "disabled",
                "runtime_control_file": str(tmp_path / "ctl.json"),
                "runtime_control_poll_interval_s": 0.5,
            },
            "engine-0",
        )
        assert settings.initial_mode is UCMRuntimeMode.DISABLED
        assert settings.poll_interval_s == 0.5

    def test_invalid_interval_falls_back(self, tmp_path):
        for value in ("bogus", -1, float("nan"), float("inf")):
            settings = resolve_runtime_control_settings(
                {
                    "runtime_control_file": str(tmp_path / "ctl.json"),
                    "runtime_control_poll_interval_s": value,
                },
                "engine-0",
            )
            assert settings.poll_interval_s == 1.0

    def test_control_file_hash_alias_gauge_and_payload(self):
        assert mode_gauge_value(UCMRuntimeMode.ENABLED) == 0.0
        assert mode_gauge_value(UCMRuntimeMode.DISABLED) == 1.0
        assert mode_from_payload({"enabled": False}) is UCMRuntimeMode.DISABLED
        assert mode_from_payload({"enabled": True}) is UCMRuntimeMode.ENABLED
        assert mode_from_payload({"mode": "disable"}) is UCMRuntimeMode.DISABLED
        assert (
            mode_from_payload({"enabled": False, "mode": "off"})
            is UCMRuntimeMode.DISABLED
        )
        for payload in (
            None,
            [],
            {},
            {"enabled": "maybe"},
            {"enabled": 0},
            {"mode": "bogus"},
            {"enabled": True, "mode": "disabled"},
        ):
            with pytest.raises(ValueError):
                mode_from_payload(payload)


# ---------------------------------------------------------------------------
# RuntimeModeController and status records
# ---------------------------------------------------------------------------


class TestRuntimeModeController:
    def test_missing_file_keeps_initial_mode(self, tmp_path):
        controller = RuntimeModeController(
            initial_mode=UCMRuntimeMode.DISABLED,
            control_file=str(tmp_path / "missing.json"),
            report_status=False,
        )
        assert controller.refresh() is UCMRuntimeMode.DISABLED

    def test_initial_mode_is_fallback_when_control_file_exists(self, tmp_path):
        control_file = _control(tmp_path, "enabled")
        controller = RuntimeModeController(
            initial_mode=UCMRuntimeMode.DISABLED,
            control_file=control_file,
            report_status=False,
        )
        assert controller.mode is UCMRuntimeMode.ENABLED

    def test_mode_switch_observed_after_poll_interval(self, tmp_path):
        control_file = tmp_path / "ctl.json"
        controller = RuntimeModeController(
            initial_mode=UCMRuntimeMode.ENABLED,
            control_file=str(control_file),
            poll_interval_s=1.0,
            report_status=False,
        )
        next_due = controller._next_poll_after
        write_runtime_control_file(str(control_file), "disabled")
        # Within the poll interval the switch is not visible yet.
        assert controller.refresh(now=next_due - 0.1) is UCMRuntimeMode.ENABLED
        # Once due, the file is read and the mode changes.
        assert controller.refresh(now=next_due + 0.1) is UCMRuntimeMode.DISABLED
        assert {"connector_runtime_mode_transitions_total": 1.0} in (
            fake_ucmmetrics.updated
        )
        assert {"connector_runtime_mode": 1.0} in fake_ucmmetrics.updated

    def test_unchanged_file_is_not_reread(self, tmp_path, monkeypatch):
        control_file = tmp_path / "ctl.json"
        write_runtime_control_file(str(control_file), "disabled")
        controller = RuntimeModeController(
            control_file=str(control_file),
            poll_interval_s=1.0,
            report_status=False,
        )
        reads = []
        original_read = controller._read_mode

        def counting_read(path):
            reads.append(path)
            return original_read(path)

        monkeypatch.setattr(controller, "_read_mode", counting_read)
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        assert reads == []

    def test_invalid_content_keeps_mode_and_retries(self, tmp_path):
        control_file = tmp_path / "ctl.json"
        control_file.write_text("not-json {{{", encoding="utf-8")
        controller = RuntimeModeController(
            initial_mode=UCMRuntimeMode.ENABLED,
            control_file=str(control_file),
            report_status=False,
        )
        assert controller.mode is UCMRuntimeMode.ENABLED
        assert "connector_runtime_mode_control_read_errors_total" in (
            recorded_update_names()
        )
        # The failed signature is not cached: fixing the file applies at once.
        write_runtime_control_file(str(control_file), "disabled")
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED

    def test_file_appearance_and_disappearance(self, tmp_path):
        control_file = tmp_path / "ctl.json"
        controller = RuntimeModeController(
            control_file=str(control_file), report_status=False
        )
        assert controller.mode is UCMRuntimeMode.ENABLED
        write_runtime_control_file(str(control_file), "disabled")
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        control_file.unlink()
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        write_runtime_control_file(str(control_file), "enabled")
        assert controller.refresh(force=True) is UCMRuntimeMode.ENABLED

    def test_pinned_mode_never_touches_filesystem(self, monkeypatch):
        controller = RuntimeModeController(
            initial_mode=UCMRuntimeMode.DISABLED,
            control_file=None,
            report_status=False,
        )
        monkeypatch.setattr(
            runtime_mode_module.os, "stat", lambda *args, **kwargs: pytest.fail("stat")
        )
        assert controller.refresh() is UCMRuntimeMode.DISABLED
        assert controller.refresh(now=100.0) is UCMRuntimeMode.DISABLED

    def test_bare_string_content_is_accepted(self, tmp_path):
        control_file = tmp_path / "ctl.json"
        control_file.write_text("disabled\n", encoding="utf-8")
        controller = RuntimeModeController(
            control_file=str(control_file), report_status=False
        )
        assert controller.mode is UCMRuntimeMode.DISABLED

    def test_write_runtime_control_file_is_atomic_json(self, tmp_path):
        control_file = tmp_path / "nested" / "ctl.json"
        mode = write_runtime_control_file(str(control_file), UCMRuntimeMode.DISABLED)
        assert mode is UCMRuntimeMode.DISABLED
        payload = json.loads(control_file.read_text(encoding="utf-8"))
        assert payload == {"mode": "disabled"}
        assert list(tmp_path.glob("**/*.tmp.*")) == []
        with pytest.raises(ValueError):
            write_runtime_control_file(str(control_file), "bogus")

    def test_concurrent_refresh_is_safe(self, tmp_path):
        control_file = tmp_path / "ctl.json"
        write_runtime_control_file(str(control_file), "enabled")
        controller = RuntimeModeController(
            control_file=str(control_file),
            poll_interval_s=0.0,
            report_status=False,
        )
        errors = []

        def worker():
            try:
                for _ in range(30):
                    controller.refresh(force=True)
            except Exception as exc:  # pragma: no cover - failure reporting
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors

    def test_from_launch_config_writes_status_fields(self, tmp_path):
        control_file = _control(tmp_path)
        controller = _make_controller(
            {"runtime_control_file": control_file},
            supports=False,
            connector_name="UCMHybridExample",
        )
        # Unsupported connectors keep their behavior; the control file is
        # ignored and the status still reports the support flag.
        assert controller.mode is UCMRuntimeMode.ENABLED
        status = json.loads(
            Path(runtime_status_file(control_file)).read_text(encoding="utf-8")
        )
        assert status["mode"] == "enabled"
        assert status["enabled"] is True
        assert status["supports_runtime_mode_control"] is False
        assert status["connector"] == "UCMHybridExample"
        assert status["engine_id"] == "engine-0"
        assert status["pid"] == os.getpid()
        records = read_runtime_statuses(control_file)
        assert len(records) == 1
        assert records[0]["mode"] == "enabled"
        assert records[0]["supports_runtime_mode_control"] is False
        assert records[0]["stale"] is False

    def test_status_heartbeat_is_throttled(self, tmp_path, monkeypatch):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        writes = []
        real_write = runtime_mode_module._write_json_atomic

        def counting_write(path, payload):
            writes.append(path)
            return real_write(path, payload)

        monkeypatch.setattr(runtime_mode_module, "_write_json_atomic", counting_write)
        controller._last_status_write = 101.0
        controller.refresh(now=105.0, force=True)
        assert writes == []
        controller.refresh(now=110.0, force=True)
        assert len(writes) == 1
        assert Path(writes[0]) == Path(runtime_status_file(control_file))

    def test_mode_change_forces_status_write(self, tmp_path, monkeypatch):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        write_runtime_control_file(control_file, "disabled")
        writes = []
        real_write = runtime_mode_module._write_json_atomic

        def counting_write(path, payload):
            writes.append(path)
            return real_write(path, payload)

        monkeypatch.setattr(runtime_mode_module, "_write_json_atomic", counting_write)
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        assert writes == [runtime_status_file(control_file)]
        assert (
            json.loads(Path(writes[0]).read_text(encoding="utf-8"))["mode"]
            == "disabled"
        )

    def test_status_write_failure_is_tolerated(self, tmp_path, monkeypatch):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        real_write = runtime_mode_module._write_json_atomic
        write_runtime_control_file(control_file, "disabled")

        def failing_write(path, payload):
            raise OSError("disk full")

        monkeypatch.setattr(runtime_mode_module, "_write_json_atomic", failing_write)
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        monkeypatch.setattr(runtime_mode_module, "_write_json_atomic", real_write)

    def test_close_removes_status_file(self, tmp_path):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        status = Path(runtime_status_file(control_file))
        assert status.exists()
        controller.close()
        assert not status.exists()

    def test_read_runtime_statuses_marks_dead_stale_records(self, tmp_path):
        control_file = _control(tmp_path)
        now = 1_000_000.0
        dead_pid = 2_147_483_646
        status_dir = Path(runtime_status_dir(control_file))
        status_dir.mkdir(parents=True, exist_ok=True)

        def write_status(pid, mode, updated_at):
            path = Path(runtime_status_file(control_file, pid))
            runtime_mode_module._write_json_atomic(
                str(path),
                {
                    "mode": mode,
                    "enabled": mode == "enabled",
                    "pid": pid,
                    "updated_at": updated_at,
                    "supports_runtime_mode_control": True,
                    "connector": "UCMDirectConnector",
                    "engine_id": "engine-0",
                },
            )
            return path

        write_status(os.getpid(), "enabled", now - 10_000.0)  # alive: not stale
        write_status(dead_pid, "disabled", now - 10_000.0)  # dead+old: stale
        write_status(dead_pid, "disabled", now - 10.0)  # dead but recent
        records = read_runtime_statuses(control_file, now=now, ttl_s=120.0)
        by_pid = {record["pid"]: record for record in records}
        assert by_pid[os.getpid()]["stale"] is False
        assert by_pid[dead_pid]["stale"] is False

        # Drop the recent record so the old dead record is visible.
        Path(runtime_status_file(control_file, dead_pid)).unlink()
        write_status(dead_pid, "disabled", now - 10_000.0)
        records = read_runtime_statuses(control_file, now=now, ttl_s=120.0)
        by_pid = {record["pid"]: record for record in records}
        assert by_pid[dead_pid]["stale"] is True
        assert by_pid[os.getpid()]["stale"] is False

    def test_same_host_pid_liveness_is_authoritative(self, tmp_path):
        control_file = _control(tmp_path)
        now = time.time()
        dead_pid = 2_147_483_646
        runtime_mode_module._write_json_atomic(
            runtime_status_file(control_file, dead_pid),
            {
                "mode": "disabled",
                "pid": dead_pid,
                "host": socket.gethostname(),
                "updated_at": now,
                "supports_runtime_mode_control": True,
            },
        )
        runtime_mode_module._write_json_atomic(
            runtime_status_file(control_file, os.getpid()),
            {
                "mode": "enabled",
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "updated_at": now - 10_000.0,
                "supports_runtime_mode_control": True,
            },
        )
        records = read_runtime_statuses(control_file, now=now)
        by_pid = {record["pid"]: record for record in records}
        assert by_pid[dead_pid]["stale"] is True
        assert by_pid[os.getpid()]["stale"] is False

    def test_discover_runtime_targets(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            runtime_mode_module.tempfile, "gettempdir", lambda: str(tmp_path)
        )
        control_a = default_runtime_control_file("engine-a")
        control_b = default_runtime_control_file("engine-b")
        controller_a = RuntimeModeController(
            control_file=control_a, engine_id="engine-a"
        )
        controller_b = RuntimeModeController(
            control_file=control_b, engine_id="engine-b"
        )
        targets = discover_runtime_targets()
        by_id = {target["engine_id"]: target for target in targets}
        assert set(by_id) == {"engine-a", "engine-b"}
        assert by_id["engine-a"]["control_file"] == control_a
        assert by_id["engine-a"]["statuses"][0]["mode"] == "enabled"
        controller_a.close()
        controller_b.close()
        assert discover_runtime_targets() == []

    def test_runtime_mode_metrics_are_registered(self):
        counters = {metric["name"] for metric in DEFAULT_METRICS_CONFIG["counter"]}
        gauges = {metric["name"] for metric in DEFAULT_METRICS_CONFIG["gauge"]}
        assert {
            "connector_runtime_mode_bypassed_requests_total",
            "connector_runtime_mode_transitions_total",
            "connector_runtime_mode_control_read_errors_total",
        } <= counters
        assert "connector_runtime_mode" in gauges


# ---------------------------------------------------------------------------
# HTTP service (no FastAPI required)
# ---------------------------------------------------------------------------


class TestRuntimeModeHttpService:
    def test_no_target_returns_404(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            runtime_mode_module.tempfile, "gettempdir", lambda: str(tmp_path)
        )
        service = RuntimeModeHttpService(args=SimpleNamespace())
        code, body = service.get_state()
        assert code == 404
        code, body = service.set_mode({"enabled": False}, wait_s=0)
        assert code == 404

    def test_fixed_mode_when_control_disabled(self, tmp_path):
        service = RuntimeModeHttpService(
            launch_config={
                "runtime_control_enabled": False,
                "runtime_mode": "disabled",
            },
            engine_id="engine-0",
        )
        code, body = service.get_state()
        assert code == 200
        assert body["enabled"] is False
        assert body["mode"] == "disabled"
        assert body["desired_mode"] == "disabled"
        assert body["controllable"] is False
        assert body["pending"] is False
        code, body = service.set_mode({"enabled": True}, wait_s=0)
        assert code == 409
        assert body["applied"] is False
        assert "disabled by configuration" in body["detail"]

    def test_get_state_without_status_reports_unknown(self, tmp_path):
        control_file = _control(tmp_path)
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        code, body = service.get_state()
        assert code == 200
        assert body["enabled"] is None
        assert body["mode"] is None
        assert body["engine_running"] is False
        assert body["desired_mode"] is None
        assert body["pending"] is False
        assert body["controllable"] is True

    def test_args_dict_engine_id_is_normalized_and_config_loaded(self, tmp_path):
        control_file = _control(tmp_path)
        args = SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "UCMConnector",
                "engine_id": "engine-0_dp2",
                "kv_connector_extra_config": {
                    "runtime_control_file": control_file,
                    "runtime_mode": "disabled",
                },
            }
        )
        service = RuntimeModeHttpService(args=args)
        target = service.resolve_target()
        assert target["engine_id"] == "engine-0"
        assert target["control_file"] == control_file
        assert target["initial_mode"] is UCMRuntimeMode.DISABLED
        code, body = service.get_state()
        assert code == 200
        assert body["desired_mode"] is None
        assert body["source"] == "vllm_config"

    def test_args_object_and_ucm_yaml_file(self, tmp_path):
        control_file = _control(tmp_path)
        yaml_path = tmp_path / "ucm.yaml"
        yaml_path.write_text(
            "runtime_mode: disabled\n" f"runtime_control_file: '{control_file}'\n",
            encoding="utf-8",
        )
        args = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="UCMConnector",
                engine_id="engine-0",
                kv_connector_extra_config={"UCM_CONFIG_FILE": str(yaml_path)},
            )
        )
        service = RuntimeModeHttpService(args=args)
        target = service.resolve_target()
        assert target["control_file"] == control_file
        assert target["initial_mode"] is UCMRuntimeMode.DISABLED

    def test_unsupported_connector_is_reported_and_rejects_post(self, tmp_path):
        control_file = _control(tmp_path)
        _make_controller(
            {"runtime_control_file": control_file},
            supports=False,
            connector_name="UCMUnsupported",
        )
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        code, body = service.get_state()
        assert code == 200
        assert body["supported"] is False
        assert body["controllable"] is False
        assert body["enabled"] is None
        assert body["mode"] is None
        assert body["pending"] is False
        code, body = service.set_mode({"enabled": False}, wait_s=0)
        assert code == 409
        assert body["applied"] is False
        assert read_runtime_control_file(control_file) is None

    def test_post_times_out_pending_then_get_sees_effective_mode(self, tmp_path):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        code, body = service.set_mode({"enabled": False}, wait_s=0.05)
        assert code == 202
        assert body["applied"] is False
        assert body["pending"] is True
        assert body["desired_mode"] == "disabled"
        assert body["mode"] == "enabled"
        assert body["changed"] is True
        assert body["previous_mode"] == "enabled"
        assert "message" in body
        assert controller.mode is UCMRuntimeMode.ENABLED

        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        code, body = service.get_state()
        assert code == 200
        assert body["enabled"] is False
        assert body["mode"] == "disabled"
        assert body["desired_mode"] == "disabled"
        assert body["desired_enabled"] is False
        assert body["pending"] is False
        assert body["engine_running"] is True
        assert body["scheduler_pids"] == [os.getpid()]
        assert body["connector"] == "UCMDirectConnector"

    def test_post_waits_for_scheduler_ack_and_round_trips(self, tmp_path):
        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        result = {}

        def call_set(payload):
            result["value"] = service.set_mode(payload, wait_s=3.0)

        thread = threading.Thread(target=call_set, args=({"enabled": False},))
        thread.start()
        deadline = time.time() + 3.0
        while thread.is_alive() and time.time() < deadline:
            if read_runtime_control_file(control_file) is UCMRuntimeMode.DISABLED:
                controller.refresh(force=True)
                break
            time.sleep(0.005)
        thread.join(3.0)
        assert not thread.is_alive()
        code, body = result["value"]
        assert code == 200
        assert body["applied"] is True
        assert body["enabled"] is False
        assert body["mode"] == "disabled"
        assert body["changed"] is True
        assert body["previous_mode"] == "enabled"
        assert controller.mode is UCMRuntimeMode.DISABLED

        # Enable again using the ``mode`` form. The controller must be woken
        # by the HTTP wait loop's polling to get a 200 rather than a 202.
        thread = threading.Thread(target=call_set, args=({"mode": "enable"},))
        thread.start()
        deadline = time.time() + 3.0
        while thread.is_alive() and time.time() < deadline:
            if read_runtime_control_file(control_file) is UCMRuntimeMode.ENABLED:
                controller.refresh(force=True)
                break
            time.sleep(0.005)
        thread.join(3.0)
        assert not thread.is_alive()
        code, body = result["value"]
        assert code == 200
        assert body["applied"] is True
        assert body["enabled"] is True
        assert body["mode"] == "enabled"

    def test_post_idempotent_enabled_default(self, tmp_path):
        control_file = _control(tmp_path)
        _make_controller({"runtime_control_file": control_file})
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        code, body = service.set_mode({"enabled": True}, wait_s=1.0)
        assert code == 200
        assert body["applied"] is True
        assert body["changed"] is False
        assert body["previous_mode"] == "enabled"

    def test_invalid_request_body_does_not_write_control_file(self, tmp_path):
        control_file = _control(tmp_path)
        _make_controller({"runtime_control_file": control_file})
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        for payload in (None, [], {}, {"enabled": "maybe"}, {"mode": "bogus"}):
            code, body = service.set_mode(payload, wait_s=0)
            assert code == 400
            assert "detail" in body
        assert read_runtime_control_file(control_file) is None

    def test_stale_status_reports_unknown_effective_mode(self, tmp_path):
        control_file = _control(tmp_path)
        dead_pid = 2_147_483_646
        status_path = Path(runtime_status_file(control_file, dead_pid))
        runtime_mode_module._write_json_atomic(
            str(status_path),
            {
                "mode": "disabled",
                "pid": dead_pid,
                "updated_at": 1.0,
                "supports_runtime_mode_control": True,
                "connector": "UCMDirectConnector",
                "engine_id": "engine-0",
            },
        )
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        code, body = service.get_state()
        assert code == 200
        assert body["enabled"] is None
        assert body["engine_running"] is False
        assert body["stale"] is True
        assert body["scheduler_pids"] == []

    def test_multiple_discovered_engines_require_engine_id(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            runtime_mode_module.tempfile, "gettempdir", lambda: str(tmp_path)
        )
        control_a = default_runtime_control_file("engine-a")
        control_b = default_runtime_control_file("engine-b")
        RuntimeModeController(control_file=control_a, engine_id="engine-a")
        RuntimeModeController(control_file=control_b, engine_id="engine-b")
        service = RuntimeModeHttpService(args=SimpleNamespace())
        code, body = service.get_state()
        assert code == 409
        assert {c["engine_id"] for c in body["candidates"]} == {
            "engine-a",
            "engine-b",
        }
        code, body = service.get_state(engine_id="engine-a")
        assert code == 200
        assert body["engine_id"] == "engine-a"
        assert body["control_file"] == control_a
        code, body = service.set_mode(
            {"enabled": False}, engine_id="engine-b", wait_s=0
        )
        assert code == 202
        assert read_runtime_control_file(control_b) is UCMRuntimeMode.DISABLED
        assert read_runtime_control_file(control_a) is None

    def test_environment_selected_control_file(self, tmp_path, monkeypatch):
        control_file = _control(tmp_path)
        monkeypatch.setenv("UCM_RUNTIME_CONTROL_FILE", control_file)
        service = RuntimeModeHttpService(args=SimpleNamespace())
        target = service.resolve_target()
        assert target["control_file"] == control_file
        assert target["source"] == "environment"
        code, body = service.get_state()
        assert code == 200
        assert body["controllable"] is True
        assert body["engine_running"] is False


# ---------------------------------------------------------------------------
# Facade gating (stubbed inner connector; no vLLM runtime)
# ---------------------------------------------------------------------------


class DummyInnerConnector:
    supports_runtime_mode_control = True

    def __init__(self, hit=(16, False)):
        self.hit = hit
        self.lookup_calls = []
        self.bypassed = []
        self.meta_calls = []
        self.finished_calls = []
        self.shutdown_called = False

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.lookup_calls.append((request.request_id, num_computed_tokens))
        return self.hit

    def _runtime_mode_bypass_request(self, request):
        self.bypassed.append(request.request_id)

    def get_block_size(self):
        return 16

    def build_connector_meta(self, scheduler_output):
        self.meta_calls.append(scheduler_output)
        return "metadata"

    def get_finished(self, finished_req_ids):
        self.finished_calls.append(set(finished_req_ids))
        return None, None

    def shutdown(self):
        self.shutdown_called = True


def _request(request_id="req-1"):
    return SimpleNamespace(request_id=request_id, num_tokens=64)


def _facade(inner, controller):
    facade = object.__new__(UCMConnector)
    facade.connector = inner
    facade._runtime_mode_controller = controller
    return facade


class TestConnectorFacadeRuntimeMode:
    def test_enabled_delegates_to_inner_lookup(self, tmp_path):
        control_file = _control(tmp_path)
        inner = DummyInnerConnector()
        controller = _make_controller({"runtime_control_file": control_file})
        facade = _facade(inner, controller)
        request = _request()
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)
        assert inner.lookup_calls == [("req-1", 0)]
        assert inner.bypassed == []

    def test_disabled_returns_miss_calls_cleanup_and_records_metric(self, tmp_path):
        control_file = _control(tmp_path, "disabled")
        inner = DummyInnerConnector()
        controller = _make_controller({"runtime_control_file": control_file})
        facade = _facade(inner, controller)
        fake_ucmmetrics.updated.clear()
        request = _request()
        assert facade.get_num_new_matched_tokens(request, 32) == (0, False)
        assert inner.lookup_calls == []
        assert inner.bypassed == ["req-1"]
        assert {"connector_runtime_mode_bypassed_requests_total": 1.0} in (
            fake_ucmmetrics.updated
        )

    def test_mode_transition_roundtrip(self, tmp_path):
        control_file = _control(tmp_path)
        inner = DummyInnerConnector()
        controller = RuntimeModeController(
            control_file=control_file,
            poll_interval_s=0.0,
            connector_name="UCMDirectConnector",
        )
        facade = _facade(inner, controller)
        request = _request()
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)
        write_runtime_control_file(control_file, "disabled")
        assert facade.get_num_new_matched_tokens(request, 0) == (0, False)
        write_runtime_control_file(control_file, "enabled")
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)
        assert len(inner.lookup_calls) == 2
        assert inner.bypassed == ["req-1"]

    def test_unsupported_inner_connector_is_not_gated(self, tmp_path):
        control_file = _control(tmp_path, "disabled")
        inner = DummyInnerConnector()
        inner.supports_runtime_mode_control = False
        controller = _make_controller(
            {"runtime_control_file": control_file},
            supports=False,
            connector_name="UCMDummyUnsupported",
        )
        facade = _facade(inner, controller)
        request = _request()
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)
        assert inner.lookup_calls == [("req-1", 0)]
        assert inner.bypassed == []
        assert controller.mode is UCMRuntimeMode.ENABLED

    def test_no_controller_falls_back_to_enabled(self):
        inner = DummyInnerConnector()
        facade = _facade(inner, None)
        del facade._runtime_mode_controller
        assert facade.get_num_new_matched_tokens(_request(), 0) == (16, False)
        assert inner.lookup_calls == [("req-1", 0)]

    def test_build_connector_meta_polls_control_file_and_delegates(self, tmp_path):
        control_file = _control(tmp_path)
        inner = DummyInnerConnector()
        controller = RuntimeModeController(
            control_file=control_file,
            poll_interval_s=0.0,
            connector_name="UCMDirectConnector",
        )
        facade = _facade(inner, controller)
        write_runtime_control_file(control_file, "disabled")
        sentinel = object()
        assert facade.build_connector_meta(sentinel) == "metadata"
        assert controller.mode is UCMRuntimeMode.DISABLED
        assert inner.meta_calls == [sentinel]

    def test_get_finished_polls_and_delegates(self, tmp_path):
        control_file = _control(tmp_path)
        inner = DummyInnerConnector()
        controller = RuntimeModeController(
            control_file=control_file,
            poll_interval_s=0.0,
            connector_name="UCMDirectConnector",
        )
        facade = _facade(inner, controller)
        write_runtime_control_file(control_file, "disabled")
        assert facade.get_finished({"req-1"}) == (None, None)
        assert controller.mode is UCMRuntimeMode.DISABLED
        assert inner.finished_calls == [{"req-1"}]

    def test_shutdown_closes_controller_and_inner(self, tmp_path):
        control_file = _control(tmp_path)
        inner = DummyInnerConnector()
        controller = _make_controller({"runtime_control_file": control_file})
        facade = _facade(inner, controller)
        status = Path(runtime_status_file(control_file))
        assert status.exists()
        facade.shutdown()
        assert inner.shutdown_called is True
        assert not status.exists()

    def test_direct_connector_bypass_cleanup_clears_request_state(self):
        connector = object.__new__(UCMDirectConnector)
        connector._pending_async_load_dispatches = {
            "req-1": object(),
            "req-2": object(),
        }
        connector._async_load_req_ids = {"req-1", "req-2"}
        connector.requests_meta = {"req-1": object(), "req-2": object()}
        connector._runtime_mode_bypass_request(_request("req-1"))
        assert list(connector._pending_async_load_dispatches) == ["req-2"]
        assert connector._async_load_req_ids == {"req-2"}
        assert list(connector.requests_meta) == ["req-2"]

    def test_support_flags(self):
        assert UCMDirectConnector.supports_runtime_mode_control is True
        assert UCMPDConnector.supports_runtime_mode_control is False
        assert UCMConnector is not None


# ---------------------------------------------------------------------------
# FastAPI route installation (skipped when FastAPI/httpx are unavailable)
# ---------------------------------------------------------------------------


def _fastapi_deps():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    return FastAPI, TestClient


class TestRuntimeModeHttpRoutes:
    def test_when_imported_hooks_cover_both_vllm_api_server_layouts(self):
        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod
        from ucm.integration.vllm.patch import utils as patch_utils

        hooks = patch_utils._POST_IMPORT_HOOKS
        for module_name in (
            "vllm.entrypoints.openai.api_server",
            "vllm.entrypoints.launchers.app",
            "vllm.entrypoints.launchers.api_server.entry",
        ):
            assert module_name in hooks
            assert patch_mod._patch_build_app_module in hooks[module_name]

    def test_routes_get_post_and_idempotent(self, tmp_path):
        FastAPI, TestClient = _fastapi_deps()
        from ucm.integration.vllm.patch.runtime_mode_http_patch import (
            install_runtime_mode_http_routes,
        )
        from ucm.runtime_mode_http import ROUTE_PATH

        control_file = _control(tmp_path)
        controller = _make_controller({"runtime_control_file": control_file})
        service = RuntimeModeHttpService(
            launch_config={"runtime_control_file": control_file},
            engine_id="engine-0",
        )
        app = FastAPI()
        install_runtime_mode_http_routes(app, service=service)
        route_count = len(app.routes)
        install_runtime_mode_http_routes(app, service=service)
        assert len(app.routes) == route_count

        client = TestClient(app)
        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["enabled"] is True

        response = client.post(ROUTE_PATH + "?wait=0", json={"enabled": False})
        assert response.status_code == 202
        assert response.json()["pending"] is True
        assert controller.refresh(force=True) is UCMRuntimeMode.DISABLED
        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["enabled"] is False
        assert response.json()["mode"] == "disabled"

        response = client.post(ROUTE_PATH + "?wait=0", json={"mode": "enabled"})
        assert response.status_code == 202
        assert controller.refresh(force=True) is UCMRuntimeMode.ENABLED
        response = client.get(ROUTE_PATH)
        assert response.json()["enabled"] is True

        response = client.post(
            ROUTE_PATH,
            content="{not-json",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400
        response = client.post(ROUTE_PATH, json={"unknown": 1})
        assert response.status_code == 400

    def test_patch_build_app_wraps_only_once(self, tmp_path):
        FastAPI, TestClient = _fastapi_deps()
        import types

        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod
        from ucm.runtime_mode_http import ROUTE_PATH

        control_file = _control(tmp_path)
        args = SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "UCMConnector",
                "engine_id": "engine-0",
                "kv_connector_extra_config": {"runtime_control_file": control_file},
            }
        )
        module = types.ModuleType("fake_vllm_api_server")

        def build_app(args):
            return FastAPI()

        module.build_app = build_app
        patch_mod._patch_build_app_module(module)
        wrapped = module.build_app
        assert getattr(wrapped, patch_mod._PATCH_MARK, False) is True
        patch_mod._patch_build_app_module(module)
        assert module.build_app is wrapped

        app = module.build_app(args)
        client = TestClient(app)
        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["engine_id"] == "engine-0"
        assert response.json()["enabled"] is None
        assert response.json()["controllable"] is True
