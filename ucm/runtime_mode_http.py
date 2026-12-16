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

"""HTTP front-end for UCM's online runtime mode control.

The vLLM API server calls :class:`RuntimeModeHttpService` from the route
installed by ``ucm.integration.vllm.patch.runtime_mode_http_patch``.  Keeping
the logic in this dependency-free module makes the API testable without a
vLLM installation and lets other engines reuse the same HTTP semantics.

Routes:
    GET  /v1/ucm/runtime_mode
    POST /v1/ucm/runtime_mode   {"enabled": true|false} | {"mode": "..."}
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from ucm.logger import init_logger
from ucm.runtime_mode import (
    UCMRuntimeMode,
    discover_runtime_targets,
    normalize_engine_id,
    parse_runtime_mode,
    read_runtime_control_file,
    read_runtime_statuses,
    resolve_runtime_control_settings,
    write_runtime_control_file,
)

logger = init_logger(__name__)

__all__ = [
    "DEFAULT_WAIT_S",
    "ROUTE_PATH",
    "RuntimeModeHttpService",
    "mode_from_payload",
]

ROUTE_PATH = "/v1/ucm/runtime_mode"
DEFAULT_WAIT_S = 5.0
_WAIT_POLL_INTERVAL_S = 0.05


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def mode_from_payload(payload: Any) -> UCMRuntimeMode:
    """Validate an HTTP request body and return the requested mode.

    ``{"enabled": true|false}`` is the primary form; ``{"mode": "enabled" |
    "disabled"}`` (plus the aliases accepted by ``parse_runtime_mode``) is
    equivalent.  Conflicting or empty bodies raise ``ValueError``.
    """
    if not isinstance(payload, dict):
        raise ValueError(
            'request body must be a JSON object like {"enabled": false} '
            'or {"mode": "disabled"}'
        )
    selected: Optional[UCMRuntimeMode] = None
    if "enabled" in payload:
        raw = payload.get("enabled")
        if isinstance(raw, bool):
            candidate = UCMRuntimeMode.ENABLED if raw else UCMRuntimeMode.DISABLED
        elif isinstance(raw, str) and raw.strip().lower() in {"true", "false"}:
            candidate = parse_runtime_mode(raw)
        else:
            raise ValueError("'enabled' must be a JSON boolean (true or false)")
        assert candidate is not None
        selected = candidate
    if "mode" in payload:
        candidate = parse_runtime_mode(payload.get("mode"))
        if candidate is None:
            raise ValueError(
                "'mode' must be one of: "
                + ", ".join(mode.value for mode in UCMRuntimeMode)
            )
        if selected is not None and selected is not candidate:
            raise ValueError("'enabled' and 'mode' conflict")
        selected = candidate
    if selected is None:
        raise ValueError("request body must contain 'enabled' or 'mode'")
    return selected


def _load_ucm_launch_config(extra_config: dict[str, Any]) -> dict[str, Any]:
    """Mirror ``ucm.utils.Config`` YAML/inline launch-config loading."""
    if "UCM_CONFIG_FILE" in extra_config:
        path = extra_config.get("UCM_CONFIG_FILE")
        if not path:
            return {}
        try:
            import yaml

            with open(str(path), "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as exc:
            logger.warning("Failed to read UCM config file %s: %s", path, exc)
            return {}
        return data if isinstance(data, dict) else {}
    return dict(extra_config)


class _ResolutionError(Exception):
    def __init__(self, status_code: int, detail: str, **extra: Any):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.extra = extra

    def response(self) -> tuple[int, dict[str, Any]]:
        body: dict[str, Any] = {"detail": self.detail}
        body.update(self.extra)
        return self.status_code, body


class RuntimeModeHttpService:
    """Resolve an engine's control target, read its state and switch it."""

    def __init__(
        self,
        args: Any = None,
        *,
        launch_config: Optional[dict[str, Any]] = None,
        engine_id: Optional[str] = None,
        connector_name: Optional[str] = None,
    ):
        self._args = args
        self._explicit_launch_config = launch_config
        self._explicit_engine_id = engine_id
        self._explicit_connector_name = connector_name
        self._args_loaded = False
        self._launch_config: Optional[dict[str, Any]] = None
        self._arg_engine_id: Optional[str] = None
        self._arg_connector: Optional[str] = None

    # -- vLLM argument / launch-config extraction --------------------------

    @staticmethod
    def _extract_vllm_config(
        args: Any,
    ) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[str]]:
        raw = getattr(args, "kv_transfer_config", None) if args is not None else None
        if raw is None:
            return None, None, None
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                return None, None, None
        if isinstance(raw, dict):
            extra = raw.get("kv_connector_extra_config") or {}
            engine_id = raw.get("engine_id")
            connector = raw.get("kv_connector")
        else:
            extra = getattr(raw, "kv_connector_extra_config", None) or {}
            engine_id = getattr(raw, "engine_id", None)
            connector = getattr(raw, "kv_connector", None)
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except (TypeError, ValueError):
                extra = {}
        if not isinstance(extra, dict):
            extra = {}
        launch_config = _load_ucm_launch_config(extra)
        return launch_config, engine_id, connector

    def _get_args_info(
        self,
    ) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[str]]:
        if not self._args_loaded:
            self._args_loaded = True
            if self._explicit_launch_config is not None:
                self._launch_config = self._explicit_launch_config
                self._arg_engine_id = self._explicit_engine_id
                self._arg_connector = self._explicit_connector_name
            else:
                (
                    self._launch_config,
                    self._arg_engine_id,
                    self._arg_connector,
                ) = self._extract_vllm_config(self._args)
        return self._launch_config, self._arg_engine_id, self._arg_connector

    # -- target resolution --------------------------------------------------

    @staticmethod
    def _candidate_summary(target: dict[str, Any]) -> dict[str, Any]:
        active = [
            status for status in target.get("statuses", []) if not status.get("stale")
        ]
        return {
            "engine_id": target.get("engine_id"),
            "control_file": target.get("control_file"),
            "scheduler_pids": sorted(
                int(status["pid"])
                for status in active
                if isinstance(status.get("pid"), int)
            ),
        }

    @staticmethod
    def _unique_connector(statuses: list[dict[str, Any]]) -> Optional[str]:
        names = sorted(
            {
                str(status.get("connector"))
                for status in statuses
                if status.get("connector")
            }
        )
        return names[0] if len(names) == 1 else None

    def resolve_target(
        self, engine_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        launch_config, arg_engine_id, arg_connector = self._get_args_info()
        if arg_connector is not None and "ucm" not in str(arg_connector).lower():
            # The route is installed globally by the UCM patch hook. If this
            # engine uses another KV connector, ignore that connector's launch
            # config and only match a live UCM scheduler through discovery.
            launch_config = None
            arg_engine_id = None
            arg_connector = None
        override = normalize_engine_id(engine_id) if engine_id else ""
        arg_id = normalize_engine_id(arg_engine_id) if arg_engine_id else ""
        requested_id = override or arg_id
        env_control = (os.getenv("UCM_RUNTIME_CONTROL_FILE") or "").strip()
        explicit_config_path = (
            launch_config is not None
            and launch_config.get("runtime_control_file") is not None
        )
        control_enabled = (
            _as_bool(launch_config.get("runtime_control_enabled"), True)
            if launch_config is not None
            else True
        )

        if launch_config is not None:
            if (
                requested_id
                or explicit_config_path
                or env_control
                or not control_enabled
            ):
                try:
                    settings = resolve_runtime_control_settings(
                        launch_config, requested_id
                    )
                except ValueError as exc:
                    raise _ResolutionError(500, str(exc)) from exc
                return {
                    "engine_id": requested_id or None,
                    "control_file": settings.control_file,
                    "initial_mode": settings.initial_mode,
                    "poll_interval_s": settings.poll_interval_s,
                    "controllable": settings.control_file is not None,
                    "source": "vllm_config",
                    "connector": arg_connector,
                }
            # The launch config exists but vLLM generated the engine id later.
            # Use the live status records to find the per-engine control file.
            targets = discover_runtime_targets()
            if len(targets) == 1:
                target = targets[0]
                try:
                    settings = resolve_runtime_control_settings(
                        launch_config, target.get("engine_id") or ""
                    )
                except ValueError as exc:
                    raise _ResolutionError(500, str(exc)) from exc
                return {
                    "engine_id": target.get("engine_id"),
                    "control_file": target["control_file"],
                    "initial_mode": settings.initial_mode,
                    "poll_interval_s": settings.poll_interval_s,
                    "controllable": True,
                    "source": "discovered",
                    "connector": arg_connector
                    or self._unique_connector(target.get("statuses", [])),
                }
            if len(targets) > 1:
                raise _ResolutionError(
                    409,
                    "multiple UCM engines are running on this host; pass "
                    "?engine_id=<engine_id> to select one",
                    candidates=[self._candidate_summary(t) for t in targets],
                )
            raise _ResolutionError(
                404,
                "no live UCM scheduler status was found; the UCM connector may "
                "not be using runtime mode control on this engine",
            )

        # No vLLM/UCM launch config was available in args. Fall back to the
        # environment-selected file or to discovery of live engines.
        targets = discover_runtime_targets()
        if env_control:
            targets = [t for t in targets if t["control_file"] == env_control]
        if requested_id:
            targets = [
                t
                for t in targets
                if requested_id == t.get("engine_id")
                or requested_id in (t.get("engine_ids") or [])
            ]
        if len(targets) == 1:
            target = targets[0]
            return {
                "engine_id": target.get("engine_id") or requested_id or None,
                "control_file": target["control_file"],
                "initial_mode": UCMRuntimeMode.ENABLED,
                "poll_interval_s": 1.0,
                "controllable": True,
                "source": "environment" if env_control else "discovered",
                "connector": self._unique_connector(target.get("statuses", [])),
            }
        if len(targets) > 1:
            raise _ResolutionError(
                409,
                "multiple UCM engines match; pass ?engine_id=<engine_id> to "
                "select one",
                candidates=[self._candidate_summary(t) for t in targets],
            )
        if env_control:
            # The env var explicitly selects the file, even before the engine
            # has written its first status record.
            return {
                "engine_id": requested_id or None,
                "control_file": env_control,
                "initial_mode": UCMRuntimeMode.ENABLED,
                "poll_interval_s": 1.0,
                "controllable": True,
                "source": "environment",
                "connector": arg_connector,
            }
        return None

    # -- state --------------------------------------------------------------

    def _state_for_target(
        self, target: dict[str, Any], now: Optional[float] = None
    ) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        control_file = target.get("control_file")
        initial_mode: UCMRuntimeMode = (
            target.get("initial_mode") or UCMRuntimeMode.ENABLED
        )
        if not target.get("controllable") or not control_file:
            return {
                "engine_id": target.get("engine_id"),
                "mode": initial_mode.value,
                "enabled": initial_mode is UCMRuntimeMode.ENABLED,
                "desired_mode": initial_mode.value,
                "desired_enabled": initial_mode is UCMRuntimeMode.ENABLED,
                "pending": False,
                "supported": True,
                "controllable": False,
                "engine_running": False,
                "stale": False,
                "connector": target.get("connector"),
                "connectors": [],
                "scheduler_pids": [],
                "scheduler_statuses": [],
                "updated_at": None,
                "poll_interval_s": target.get("poll_interval_s"),
                "control_file": None,
                "source": "launch_config",
            }

        statuses = read_runtime_statuses(control_file, now=now)
        active = [status for status in statuses if not status["stale"]]
        desired = read_runtime_control_file(control_file)
        desired_mode = desired.value if desired is not None else None

        supported: Optional[bool] = None
        connectors: list[str] = []
        connector = target.get("connector")
        scheduler_pids: list[int] = []
        effective_mode: Optional[str] = None
        enabled: Optional[bool] = None
        pending = desired is not None
        updated_at: Optional[float] = None
        poll_interval_s = target.get("poll_interval_s")
        engine_id = target.get("engine_id")

        if active:
            status_engine_ids = sorted(
                {
                    str(status.get("engine_id"))
                    for status in active
                    if status.get("engine_id")
                }
            )
            if not engine_id and len(status_engine_ids) == 1:
                engine_id = status_engine_ids[0]
            supported = all(
                bool(status.get("supports_runtime_mode_control", True))
                for status in active
            )
            connectors = sorted(
                {
                    str(status.get("connector"))
                    for status in active
                    if status.get("connector")
                }
            )
            scheduler_pids = sorted(
                int(status["pid"])
                for status in active
                if isinstance(status.get("pid"), int) and status.get("pid")
            )
            updated_at = max(status["updated_at"] for status in active)
            intervals = [
                float(status.get("poll_interval_s") or 0.0) for status in active
            ]
            poll_interval_s = max(intervals) if intervals else poll_interval_s
            if supported:
                connector = connectors[0] if len(connectors) == 1 else None
                modes = {status["mode"] for status in active}
                if len(modes) == 1:
                    effective_mode = next(iter(modes))
                    enabled = effective_mode == UCMRuntimeMode.ENABLED.value
                    pending = desired is not None and effective_mode != desired.value
                else:
                    # Scheduler processes are converging on different modes;
                    # report the effective state as unknown until they agree.
                    pending = True
            else:
                pending = False
                connector = connectors[0] if len(connectors) == 1 else connector

        def public_status(status: dict[str, Any]) -> dict[str, Any]:
            return {
                "pid": status.get("pid"),
                "mode": status.get("mode"),
                "enabled": status.get("enabled"),
                "supports_runtime_mode_control": status.get(
                    "supports_runtime_mode_control"
                ),
                "connector": status.get("connector"),
                "engine_id": status.get("engine_id"),
                "updated_at": status.get("updated_at"),
                "age_s": status.get("age_s"),
                "stale": status.get("stale"),
            }

        return {
            "engine_id": engine_id,
            "mode": effective_mode,
            "enabled": enabled,
            "desired_mode": desired_mode,
            "desired_enabled": (
                desired is UCMRuntimeMode.ENABLED if desired is not None else None
            ),
            "pending": bool(pending),
            "supported": supported,
            "controllable": bool(target.get("controllable")) and supported is not False,
            "engine_running": bool(active),
            "stale": bool(statuses) and not active,
            "connector": connector,
            "connectors": connectors,
            "scheduler_pids": scheduler_pids,
            "scheduler_statuses": [public_status(status) for status in statuses],
            "updated_at": updated_at,
            "poll_interval_s": poll_interval_s,
            "control_file": control_file,
            "source": target.get("source"),
        }

    def get_state(self, engine_id: Optional[str] = None) -> tuple[int, dict[str, Any]]:
        """Return ``(http_status, body)`` for a GET request."""
        try:
            target = self.resolve_target(engine_id)
        except _ResolutionError as exc:
            return exc.response()
        if target is None:
            return 404, {
                "detail": (
                    "UCM runtime mode control is not active on this engine "
                    "(no live UCM scheduler status found)"
                )
            }
        return 200, self._state_for_target(target)

    def set_mode(
        self,
        payload: Any,
        engine_id: Optional[str] = None,
        wait_s: float = DEFAULT_WAIT_S,
    ) -> tuple[int, dict[str, Any]]:
        """Write a requested mode and wait for the scheduler to acknowledge it."""
        try:
            mode = mode_from_payload(payload)
        except ValueError as exc:
            return 400, {"detail": str(exc)}
        try:
            target = self.resolve_target(engine_id)
        except _ResolutionError as exc:
            return exc.response()
        if target is None:
            return 404, {
                "detail": (
                    "UCM runtime mode control is not active on this engine "
                    "(no live UCM scheduler status found)"
                )
            }
        if not target.get("controllable") or not target.get("control_file"):
            state = self._state_for_target(target)
            state["detail"] = (
                "runtime mode control is disabled by configuration "
                "(runtime_control_enabled=false or runtime_control_file='')"
            )
            state["applied"] = False
            return 409, state

        before = self._state_for_target(target)
        if before.get("supported") is False:
            before["detail"] = (
                "the UCM connector on this engine does not support online "
                "runtime mode control"
            )
            before["applied"] = False
            return 409, before
        previous_mode = before.get("desired_mode") or before.get("mode")

        try:
            write_runtime_control_file(target["control_file"], mode)
        except (OSError, ValueError) as exc:
            return 500, {"detail": f"failed to write runtime control file: {exc}"}
        changed = previous_mode != mode.value

        try:
            wait_s = max(0.0, float(wait_s))
        except (TypeError, ValueError):
            wait_s = DEFAULT_WAIT_S
        deadline = time.monotonic() + wait_s
        while True:
            state = self._state_for_target(target)
            if (
                state.get("engine_running")
                and state.get("supported") is not False
                and state.get("mode") == mode.value
                and not state.get("pending")
            ):
                state.update(
                    {
                        "applied": True,
                        "pending": False,
                        "changed": changed,
                        "previous_mode": previous_mode,
                    }
                )
                return 200, state
            if state.get("engine_running") and state.get("supported") is False:
                state.update(
                    {
                        "applied": False,
                        "pending": False,
                        "changed": changed,
                        "previous_mode": previous_mode,
                        "detail": (
                            "the UCM connector on this engine does not support "
                            "online runtime mode control"
                        ),
                    }
                )
                return 409, state
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(_WAIT_POLL_INTERVAL_S, remaining))

        state = self._state_for_target(target)
        state.update(
            {
                "applied": False,
                "pending": True,
                "changed": changed,
                "previous_mode": previous_mode,
            }
        )
        state["message"] = (
            f"mode {mode.value!r} was written to the control file, but no live "
            f"UCM scheduler acknowledged it within {wait_s:g}s; check GET "
            f"{ROUTE_PATH} for the effective mode"
        )
        return 202, state
