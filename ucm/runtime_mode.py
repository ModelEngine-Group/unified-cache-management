#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""Online runtime on/off control for UCM.

An engine that was started with UCM can switch UCM's externally visible
behavior without a restart:

``enabled``
    Normal behavior. The scheduler queries external storage and plans KV
    loads/dumps, just as before this feature existed.

``disabled``
    Bypass. New scheduling decisions report an external cache miss, so vLLM
    recomputes locally and plans neither UCM loads nor dumps. Work that was
    already planned before the switch (in-flight requests) is still executed
    from the connector metadata by the workers.

The switch is propagated through a small control file shared by the server
and engine processes on one host. Every scheduler-side connector polls it
(throttled, keyed by the file's mtime/size) and validates its content before
changing behavior. ``ucm/runtime_mode_http.py`` exposes the file as the
``/v1/ucm/runtime_mode`` HTTP endpoint on the vLLM API server.

Each scheduler-side controller also writes a liveness/ack record under
``<control_file>.status.d/<pid>.json``. The HTTP endpoint reads those records
to answer the effective (not merely requested) mode and to wait for a mode
switch to be acknowledged. Records from dead processes become stale and are
ignored, so restarting an engine never requires manual cleanup.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from ucm.logger import init_logger

logger = init_logger(__name__)

__all__ = [
    "UCMRuntimeMode",
    "RuntimeControlSettings",
    "RuntimeModeController",
    "STATUS_DIR_SUFFIX",
    "default_runtime_control_file",
    "discover_runtime_targets",
    "mode_gauge_value",
    "normalize_engine_id",
    "parse_runtime_control_content",
    "parse_runtime_mode",
    "read_runtime_control_file",
    "read_runtime_statuses",
    "resolve_runtime_control_settings",
    "runtime_status_dir",
    "runtime_status_file",
    "write_runtime_control_file",
]


class UCMRuntimeMode(str, Enum):
    """Effective UCM behavior at runtime."""

    ENABLED = "enabled"
    DISABLED = "disabled"


_MODE_GAUGE_VALUES: dict[UCMRuntimeMode, float] = {
    UCMRuntimeMode.ENABLED: 0.0,
    UCMRuntimeMode.DISABLED: 1.0,
}


def mode_gauge_value(mode: UCMRuntimeMode) -> float:
    """Map a mode onto the numeric value exported by the Prometheus gauge."""
    return _MODE_GAUGE_VALUES[mode]


_MODE_ALIASES: dict[str, UCMRuntimeMode] = {
    "enabled": UCMRuntimeMode.ENABLED,
    "enable": UCMRuntimeMode.ENABLED,
    "on": UCMRuntimeMode.ENABLED,
    "true": UCMRuntimeMode.ENABLED,
    "1": UCMRuntimeMode.ENABLED,
    "full": UCMRuntimeMode.ENABLED,
    "disabled": UCMRuntimeMode.DISABLED,
    "disable": UCMRuntimeMode.DISABLED,
    "off": UCMRuntimeMode.DISABLED,
    "false": UCMRuntimeMode.DISABLED,
    "0": UCMRuntimeMode.DISABLED,
    "bypass": UCMRuntimeMode.DISABLED,
}

_READ_ERROR_LOG_INTERVAL_S = 60.0
# A liveness heartbeat; mode changes are always written immediately.
_STATUS_WRITE_INTERVAL_S = 5.0
# Records from a process that is no longer alive are ignored even if recent.
# A live process is kept even when it has not scheduled for a long time (e.g.
# a long prefill) so a slow step never makes the effective mode look unknown.
_STATUS_STALE_AFTER_S = 120.0
_UNSET = object()

STATUS_DIR_SUFFIX = ".status.d"


def parse_runtime_mode(value: Any) -> Optional[UCMRuntimeMode]:
    """Return the mode for ``value`` or ``None`` when it is not recognized."""
    if isinstance(value, UCMRuntimeMode):
        return value
    if not isinstance(value, str):
        return None
    return _MODE_ALIASES.get(value.strip().lower())


def parse_runtime_control_content(content: Any) -> Optional[UCMRuntimeMode]:
    """Parse control-file content.

    Accepted forms are a bare mode string (``disabled``), a JSON string
    (``"disabled"``), JSON ``{"mode": "disabled"}`` and JSON
    ``{"enabled": false}``. Unknown or partially written content yields
    ``None`` so the caller keeps its last known good mode.
    """
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        payload = _UNSET
    if isinstance(payload, dict):
        if "mode" in payload:
            return parse_runtime_mode(payload.get("mode"))
        if "enabled" in payload:
            enabled = payload.get("enabled")
            if isinstance(enabled, bool):
                return UCMRuntimeMode.ENABLED if enabled else UCMRuntimeMode.DISABLED
            if isinstance(enabled, str):
                return parse_runtime_mode(enabled)
            if isinstance(enabled, (int, float)) and enabled in (0, 1):
                return UCMRuntimeMode.ENABLED if enabled else UCMRuntimeMode.DISABLED
        return None
    if isinstance(payload, str):
        return parse_runtime_mode(payload)
    return parse_runtime_mode(text)


def normalize_engine_id(engine_id: Any) -> str:
    """Normalize the engine id used for the default control-file path.

    vLLM's data-parallel replicas append an ``_dp<N>`` suffix to
    ``kv_transfer_config.engine_id``. All replicas of one engine must observe
    the same control file, so the suffix is stripped (mirroring the facade's
    own ``engine_id`` normalization).
    """
    text = str(engine_id or "").strip()
    if "_dp" in text:
        text = text.rsplit("_dp", 1)[0]
    return text


def default_runtime_control_file(engine_id: str = "") -> str:
    """Default per-engine control-file path in the system temp directory."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", normalize_engine_id(engine_id))
    safe = safe or "ucm"
    return os.path.join(tempfile.gettempdir(), f"ucm_runtime_control_{safe}.json")


def runtime_status_dir(control_file: str) -> str:
    """Directory holding the per-scheduler-process status files."""
    return f"{control_file}{STATUS_DIR_SUFFIX}"


def runtime_status_file(
    control_file: str,
    pid: Optional[int] = None,
    host: Optional[str] = None,
) -> str:
    """Path of one scheduler process's status/ack record.

    The host is part of the file name because a control file can live on a
    shared filesystem mounted by several hosts; two hosts may legitimately
    have the same pid.
    """
    owner = os.getpid() if pid is None else int(pid)
    hostname = socket.gethostname() if host is None else str(host)
    safe_host = re.sub(r"[^A-Za-z0-9._-]", "_", hostname) or "host"
    return os.path.join(runtime_status_dir(control_file), f"{safe_host}_{owner}.json")


def read_runtime_control_file(control_file: Optional[str]) -> Optional[UCMRuntimeMode]:
    """Read and parse a control file; ``None`` when missing or invalid."""
    if not control_file:
        return None
    try:
        with open(control_file, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError:
        return None
    return parse_runtime_control_content(content)


@dataclass(frozen=True)
class RuntimeControlSettings:
    """Resolved runtime-mode control configuration."""

    # Startup fallback only: a valid control file that exists when the
    # controller is created overrides this value immediately.
    initial_mode: UCMRuntimeMode = UCMRuntimeMode.ENABLED
    # ``None`` means polling is disabled and the mode stays ``initial_mode``.
    control_file: Optional[str] = None
    poll_interval_s: float = 1.0


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_runtime_control_settings(
    launch_config: Optional[dict[str, Any]],
    engine_id: str = "",
) -> RuntimeControlSettings:
    """Resolve runtime-mode settings from the UCM launch config.

    ``initial_mode`` (``runtime_mode``) is only a startup fallback. The
    controller applies an existing valid control file when it is created and
    falls back to ``initial_mode`` only when that file is missing or invalid.
    Deleting the file while the engine runs keeps the last observed mode.

    Precedence for the control file:
    1. ``runtime_control_file`` in the launch config (empty string disables
       polling);
    2. ``UCM_RUNTIME_CONTROL_FILE`` environment variable;
    3. default per-engine path in the system temp directory.

    ``runtime_control_enabled: false`` (or an empty ``runtime_control_file``)
    pins the mode to the ``runtime_mode`` value given at startup.
    """
    launch_config = launch_config or {}
    raw_mode = launch_config.get("runtime_mode")
    initial_mode = (
        parse_runtime_mode(raw_mode) if raw_mode is not None else UCMRuntimeMode.ENABLED
    )
    if initial_mode is None:
        raise ValueError(
            "Invalid 'runtime_mode' value "
            f"{launch_config.get('runtime_mode')!r}; expected one of "
            f"{[mode.value for mode in UCMRuntimeMode]}."
        )

    if not _as_bool(launch_config.get("runtime_control_enabled"), True):
        return RuntimeControlSettings(initial_mode=initial_mode, control_file=None)

    control_file = launch_config.get("runtime_control_file")
    if control_file is None:
        control_file = os.getenv("UCM_RUNTIME_CONTROL_FILE") or None
    if control_file is None:
        control_file = default_runtime_control_file(engine_id)
    control_file = str(control_file).strip()
    if not control_file:
        return RuntimeControlSettings(initial_mode=initial_mode, control_file=None)

    try:
        poll_interval_s = float(
            launch_config.get("runtime_control_poll_interval_s", 1.0)
        )
    except (TypeError, ValueError):
        logger.warning(
            "Invalid runtime_control_poll_interval_s %r; falling back to 1.0s.",
            launch_config.get("runtime_control_poll_interval_s"),
        )
        poll_interval_s = 1.0
    if not math.isfinite(poll_interval_s) or poll_interval_s < 0:
        poll_interval_s = 1.0

    return RuntimeControlSettings(
        initial_mode=initial_mode,
        control_file=control_file,
        poll_interval_s=poll_interval_s,
    )


def _update_stats(stats: dict[str, float]) -> None:
    """Record metrics lazily; the metrics extension is an optional dependency."""
    try:
        from ucm.shared.metrics import ucmmetrics

        ucmmetrics.update_stats(stats)
    except Exception:
        # Observability must never affect the scheduling path.
        return


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def write_runtime_control_file(path: str, mode: UCMRuntimeMode | str) -> UCMRuntimeMode:
    """Atomically write a control file; used by the HTTP API, tools and tests."""
    parsed = parse_runtime_mode(mode)
    if parsed is None:
        raise ValueError(f"Invalid runtime mode: {mode!r}")
    _write_json_atomic(path, {"mode": parsed.value})
    return parsed


def _pid_is_alive(pid: Any) -> bool:
    """Best-effort liveness check used only to age out leftover status files."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            process_query_limited_information = 0x1000
            still_active = 259
            handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok) and code.value == still_active
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_status_stale(
    payload: dict[str, Any],
    pid: int,
    age_s: float,
    ttl_s: float,
    local_host: str,
) -> tuple[bool, bool]:
    """Return ``(stale, pid_alive)`` for one status record.

    On the host that wrote the record, process liveness is authoritative so a
    restarted engine never leaves a dead scheduler's mode in the aggregate.
    Across hosts (a shared filesystem path) pids are not comparable, so the
    heartbeat age is used instead.
    """
    record_host = payload.get("host")
    if record_host and str(record_host) == local_host:
        alive = _pid_is_alive(pid)
        return not alive, alive
    alive = _pid_is_alive(pid)
    if record_host:
        return age_s > ttl_s, False
    return age_s > ttl_s and not alive, alive


def read_runtime_statuses(
    control_file: Optional[str],
    now: Optional[float] = None,
    ttl_s: float = _STATUS_STALE_AFTER_S,
) -> list[dict[str, Any]]:
    """Read all status/ack records for a control file.

    On the record's own host process liveness is authoritative; for records
    from another host (shared filesystem) or records without a host field,
    heartbeat age older than ``ttl_s`` marks the record stale. Corrupt
    records are skipped.
    """
    if not control_file:
        return []
    now = time.time() if now is None else float(now)
    local_host = socket.gethostname()
    directory = runtime_status_dir(control_file)
    try:
        names = os.listdir(directory)
    except OSError:
        return []

    records: dict[Any, dict[str, Any]] = {}
    for name in names:
        if not name.endswith(".json"):
            continue
        path = os.path.join(directory, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        mode = parse_runtime_mode(payload.get("mode"))
        if mode is None:
            continue
        try:
            pid = int(payload.get("pid"))
        except (TypeError, ValueError):
            pid = 0
        try:
            updated_at = float(payload.get("updated_at"))
        except (TypeError, ValueError):
            updated_at = 0.0
        age_s = max(0.0, now - updated_at)
        stale, alive = _is_status_stale(payload, pid, age_s, float(ttl_s), local_host)
        record = dict(payload)
        record.update(
            {
                "mode": mode.value,
                "enabled": mode is UCMRuntimeMode.ENABLED,
                "pid": pid,
                "updated_at": updated_at,
                "age_s": age_s,
                "pid_alive": alive,
                "stale": stale,
                "supports_runtime_mode_control": _as_bool(
                    payload.get("supports_runtime_mode_control"), True
                ),
            }
        )
        key = (str(payload.get("host") or ""), pid) if pid > 0 else path
        previous = records.get(key)
        if previous is None or record["updated_at"] >= previous["updated_at"]:
            records[key] = record
    return sorted(records.values(), key=lambda item: (item["pid"], item["updated_at"]))


def discover_runtime_targets(
    now: Optional[float] = None,
    ttl_s: float = _STATUS_STALE_AFTER_S,
) -> list[dict[str, Any]]:
    """Find control files that have at least one non-stale engine status.

    The HTTP endpoint uses this when it cannot map the vLLM engine args to an
    engine id (for example when vLLM generated the id internally).
    """
    directory = tempfile.gettempdir()
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    targets: list[dict[str, Any]] = []
    for name in sorted(names):
        if not name.endswith(STATUS_DIR_SUFFIX):
            continue
        if not (
            name.startswith("ucm_runtime_control_") and name.endswith(".json.status.d")
        ):
            continue
        control_file = os.path.join(directory, name[: -len(STATUS_DIR_SUFFIX)])
        statuses = read_runtime_statuses(control_file, now=now, ttl_s=ttl_s)
        active = [status for status in statuses if not status["stale"]]
        if not active:
            continue
        engine_ids = sorted(
            {
                str(status.get("engine_id"))
                for status in active
                if status.get("engine_id")
            }
        )
        targets.append(
            {
                "control_file": control_file,
                "engine_id": engine_ids[0] if len(engine_ids) == 1 else None,
                "engine_ids": engine_ids,
                "statuses": statuses,
            }
        )
    return targets


class RuntimeModeController:
    """Thread-safe, throttled poller for the online runtime mode.

    One scheduler-side controller is owned by each UCM engine. It never
    raises into the scheduling path: any read, parse or status-write failure
    keeps the last known good mode.
    """

    def __init__(
        self,
        initial_mode: UCMRuntimeMode | str = UCMRuntimeMode.ENABLED,
        control_file: Optional[str] = None,
        poll_interval_s: float = 1.0,
        *,
        supports: bool = True,
        connector_name: str = "",
        engine_id: str = "",
        report_status: bool = True,
    ):
        if not isinstance(initial_mode, UCMRuntimeMode):
            parsed = parse_runtime_mode(initial_mode)
            if parsed is None:
                raise ValueError(f"Invalid initial runtime mode: {initial_mode!r}")
            initial_mode = parsed
        self._mode: UCMRuntimeMode = initial_mode
        self._control_file = control_file
        self._poll_interval_s = max(0.0, float(poll_interval_s))
        self._supports = bool(supports)
        self._connector_name = str(connector_name or "")
        self._engine_id = normalize_engine_id(engine_id)
        self._report_status = bool(report_status)
        self._status_path = (
            runtime_status_file(control_file)
            if control_file is not None and self._report_status
            else None
        )
        self._lock = threading.Lock()
        self._next_poll_after = -math.inf
        self._last_signature: Any = _UNSET
        self._file_existed = False
        self._last_error_log_after = -math.inf
        self._last_status_error_log_after = -math.inf
        self._last_status_write = -math.inf
        self._gauge_reported = False
        # Read an existing control file at construction time so the persisted
        # mode applies from the first scheduling decision (not only after the
        # first poll interval), and so the initial status is already truthful.
        if self._control_file is not None:
            self.refresh(force=True)

    @classmethod
    def from_launch_config(
        cls,
        launch_config: Optional[dict[str, Any]],
        engine_id: str = "",
        *,
        supports: bool = True,
        connector_name: str = "",
        report_status: bool = True,
    ) -> "RuntimeModeController":
        settings = resolve_runtime_control_settings(launch_config, engine_id)
        return cls(
            initial_mode=settings.initial_mode,
            control_file=settings.control_file,
            poll_interval_s=settings.poll_interval_s,
            supports=supports,
            connector_name=connector_name,
            engine_id=engine_id,
            report_status=report_status,
        )

    @property
    def mode(self) -> UCMRuntimeMode:
        return self._mode

    @property
    def control_file(self) -> Optional[str]:
        return self._control_file

    @property
    def poll_interval_s(self) -> float:
        return self._poll_interval_s

    @property
    def supports_runtime_mode_control(self) -> bool:
        return self._supports

    def refresh(
        self, now: Optional[float] = None, force: bool = False
    ) -> UCMRuntimeMode:
        """Return the current mode, polling the control file when due."""
        if not self._gauge_reported:
            self._gauge_reported = True
            self._report_mode_gauge()

        if self._control_file is None:
            return self._mode

        now = time.monotonic() if now is None else float(now)
        if not force and now < self._next_poll_after:
            return self._mode

        with self._lock:
            if not force and now < self._next_poll_after:
                return self._mode
            self._next_poll_after = now + self._poll_interval_s
            self._poll_control_file()
            self._maybe_write_status(now)
            return self._mode

    # -- internals ---------------------------------------------------------

    def _poll_control_file(self) -> None:
        path = self._control_file
        assert path is not None
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            if self._file_existed:
                self._file_existed = False
                self._last_signature = None
                logger.info(
                    "UCM runtime control file %s disappeared; keeping mode %s.",
                    path,
                    self._mode.name,
                )
            return
        except OSError as exc:
            self._record_read_error(f"stat failed: {exc}")
            return

        self._file_existed = True
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature == self._last_signature:
            return

        mode = self._read_mode(path)
        if mode is None:
            # Keep the previous signature unset: the file is retried on the
            # next tick, so a partially written file only delays the switch.
            self._record_read_error("unreadable or unparsable content")
            return

        self._last_signature = signature
        if not self._supports:
            # This connector does not gate on the mode, so applying the file
            # would make metrics/status claim a mode it does not honor. Record
            # the signature (avoid rereading) but keep the observed behavior.
            return
        self._apply_mode(mode)

    def _read_mode(self, path: str) -> Optional[UCMRuntimeMode]:
        for _attempt in range(2):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
            except OSError:
                return None
            mode = parse_runtime_control_content(content)
            if mode is not None:
                return mode
        return None

    def _apply_mode(self, new_mode: UCMRuntimeMode) -> None:
        if new_mode is self._mode:
            return
        old_mode = self._mode
        self._mode = new_mode
        self._report_mode_gauge()
        logger.info(
            "UCM runtime mode switched %s -> %s (control file: %s).",
            old_mode.name,
            new_mode.name,
            self._control_file,
        )
        _update_stats({"connector_runtime_mode_transitions_total": 1.0})
        if self._status_path is not None:
            # A mode change is the event the HTTP API waits for; publish it
            # immediately instead of waiting for the liveness heartbeat.
            self._write_status(time.monotonic())

    def _report_mode_gauge(self) -> None:
        _update_stats({"connector_runtime_mode": mode_gauge_value(self._mode)})

    def _record_read_error(self, detail: str) -> None:
        _update_stats({"connector_runtime_mode_control_read_errors_total": 1.0})
        now = time.monotonic()
        if now - self._last_error_log_after >= _READ_ERROR_LOG_INTERVAL_S:
            self._last_error_log_after = now
            logger.warning(
                "Failed to read UCM runtime control file %s (%s); keeping mode %s.",
                self._control_file,
                detail,
                self._mode.name,
            )

    def _maybe_write_status(self, now: float) -> None:
        if self._status_path is None:
            return
        if now - self._last_status_write >= _STATUS_WRITE_INTERVAL_S:
            self._write_status(now)

    def _write_status(self, now: float) -> None:
        """Atomically rewrite this process's status record; never raises."""
        path = self._status_path
        if path is None:
            return
        payload = {
            "mode": self._mode.value,
            "enabled": self._mode is UCMRuntimeMode.ENABLED,
            "supports_runtime_mode_control": self._supports,
            "connector": self._connector_name,
            "engine_id": self._engine_id,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "poll_interval_s": self._poll_interval_s,
            "updated_at": time.time(),
        }
        try:
            _write_json_atomic(path, payload)
            self._last_status_write = now
        except OSError as exc:
            self._record_status_error(f"write failed: {exc}")

    def _record_status_error(self, detail: str) -> None:
        now = time.monotonic()
        if now - self._last_status_error_log_after >= _READ_ERROR_LOG_INTERVAL_S:
            self._last_status_error_log_after = now
            logger.warning(
                "Failed to write UCM runtime status file %s (%s).",
                self._status_path,
                detail,
            )

    def close(self) -> None:
        """Remove this process's status record when the connector shuts down."""
        path = self._status_path
        if path is None:
            return
        try:
            os.unlink(path)
        except OSError:
            pass
