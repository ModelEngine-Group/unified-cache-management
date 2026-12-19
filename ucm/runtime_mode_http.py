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

"""HTTP front-end for UCM's in-memory runtime on/off switch.

The vLLM API server calls :class:`RuntimeModeHttpService` from the route
installed by ``ucm.integration.vllm.patch.runtime_mode_http_patch``. The
service forwards GET/POST requests to the EngineCore scheduler through vLLM's
existing utility RPC. The scheduler-side UCM connector owns the switch state
in process memory; this module never reads or writes control files.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from ucm.logger import init_logger
from ucm.runtime_mode import UCMRuntimeMode, parse_runtime_mode

logger = init_logger(__name__)

__all__ = [
    "ENGINE_GET_METHOD",
    "ENGINE_SET_METHOD",
    "ROUTE_PATH",
    "RPC_TIMEOUT_S",
    "RuntimeModeHttpService",
    "mode_from_payload",
]

ROUTE_PATH = "/v1/ucm/runtime_mode"
RPC_TIMEOUT_S = 10.0

# EngineCore utility RPC methods installed by runtime_mode_http_patch.py.
ENGINE_GET_METHOD = "ucm_get_runtime_mode"
ENGINE_SET_METHOD = "ucm_set_runtime_mode"


def mode_from_payload(payload: Any) -> UCMRuntimeMode:
    """Validate an HTTP request body and return the requested mode.

    ``{"enabled": true|false}`` is the primary form; ``{"mode": "enabled" |
    "disabled"}`` (plus the aliases accepted by ``parse_runtime_mode``) is
    equivalent. Conflicting or empty bodies raise ``ValueError``.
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


class RuntimeModeRpcError(Exception):
    """A failure to reach the EngineCore runtime-mode utility methods."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail

    def response(self) -> tuple[int, dict[str, Any]]:
        return self.status_code, {"detail": self.detail}


def _engine_core_of(engine_client: Any) -> Any:
    if engine_client is None:
        return None
    return getattr(engine_client, "engine_core", None)


async def _call_engine_utility(
    engine_client: Any, method: str, *args: Any
) -> list[Any]:
    """Call ``method`` on every EngineCore managed by this engine client.

    vLLM exposes those calls through ``EngineCoreClient.call_utility_async``.
    With data parallelism the API server may own more than one EngineCore in
    the same client; call each core explicitly so every scheduler-side switch
    is updated (``call_utility_async`` itself targets only the first core for
    some clients).
    """
    core = _engine_core_of(engine_client)
    if core is None:
        raise RuntimeModeRpcError(
            503,
            "vLLM engine client is unavailable; cannot reach the UCM runtime "
            "mode switch",
        )

    engines = getattr(core, "core_engines", None)
    call_one = getattr(core, "_call_utility_async", None)
    if isinstance(engines, (list, tuple)) and len(engines) > 1 and callable(call_one):
        coros = [call_one(method, *args, engine=engine) for engine in engines]
        try:
            results = await asyncio.wait_for(asyncio.gather(*coros), RPC_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise RuntimeModeRpcError(
                503, f"UCM runtime mode RPC {method!r} timed out"
            ) from exc
        except Exception as exc:
            raise RuntimeModeRpcError(
                503,
                f"UCM runtime mode RPC {method!r} failed: "
                f"{type(exc).__name__}: {exc}",
            ) from exc
        return list(results)

    call = getattr(core, "call_utility_async", None)
    if not callable(call):
        raise RuntimeModeRpcError(
            503, "vLLM engine core does not expose call_utility_async"
        )
    try:
        result = await asyncio.wait_for(call(method, *args), RPC_TIMEOUT_S)
    except asyncio.TimeoutError as exc:
        raise RuntimeModeRpcError(
            503, f"UCM runtime mode RPC {method!r} timed out"
        ) from exc
    except Exception as exc:
        raise RuntimeModeRpcError(
            503,
            f"UCM runtime mode RPC {method!r} failed: " f"{type(exc).__name__}: {exc}",
        ) from exc
    return [result]


def _aggregate_states(states: list[Any]) -> dict[str, Any]:
    """Normalize per-EngineCore switch state and aggregate it for the API."""
    if not states:
        raise ValueError("no EngineCore returned UCM runtime mode state")

    engines: list[dict[str, Any]] = []
    for raw in states:
        if not isinstance(raw, dict):
            raise ValueError("unexpected UCM runtime mode state from EngineCore")
        enabled = raw.get("enabled")
        mode = raw.get("mode")
        if not isinstance(enabled, bool) and isinstance(mode, str):
            parsed = parse_runtime_mode(mode)
            if parsed is not None:
                enabled = parsed is UCMRuntimeMode.ENABLED
        if isinstance(enabled, bool):
            mode = (
                UCMRuntimeMode.ENABLED.value
                if enabled
                else UCMRuntimeMode.DISABLED.value
            )
        if not isinstance(enabled, bool) or not isinstance(mode, str):
            raise ValueError("unexpected UCM runtime mode state from EngineCore")
        engines.append(
            {
                "engine_id": raw.get("engine_id"),
                "mode": mode,
                "enabled": enabled,
                "supported": bool(raw.get("supported", False)),
                "connector": raw.get("connector"),
            }
        )

    modes = {entry["mode"] for entry in engines}
    connectors = sorted({entry["connector"] for entry in engines if entry["connector"]})
    engine_ids = sorted(
        {str(entry["engine_id"]) for entry in engines if entry["engine_id"]}
    )
    unique_mode = next(iter(modes)) if len(modes) == 1 else None
    return {
        "engine_id": engine_ids[0] if len(engine_ids) == 1 else None,
        "engine_ids": engine_ids,
        "engine_count": len(engines),
        "mode": unique_mode,
        "enabled": (
            (unique_mode == UCMRuntimeMode.ENABLED.value)
            if unique_mode is not None
            else None
        ),
        "supported": all(entry["supported"] for entry in engines),
        "connector": connectors[0] if len(connectors) == 1 else None,
        "connectors": connectors,
        "engines": engines,
    }


class RuntimeModeHttpService:
    """Read and switch the scheduler-side UCM runtime mode over EngineCore RPC."""

    def __init__(self, engine_client: Any = None):
        self._engine_client = engine_client

    def _resolve_client(self, engine_client: Any) -> Any:
        return engine_client if engine_client is not None else self._engine_client

    async def get_state(self, engine_client: Any = None) -> tuple[int, dict[str, Any]]:
        """Return ``(http_status, body)`` for a GET request."""
        client = self._resolve_client(engine_client)
        if client is None:
            return 503, {"detail": "vLLM engine client is unavailable"}
        try:
            states = await _call_engine_utility(client, ENGINE_GET_METHOD)
        except RuntimeModeRpcError as exc:
            return exc.response()
        try:
            return 200, _aggregate_states(states)
        except ValueError as exc:
            return 500, {"detail": str(exc)}

    async def set_mode(
        self, payload: Any, engine_client: Any = None
    ) -> tuple[int, dict[str, Any]]:
        """Switch the scheduler-side UCM mode synchronously via EngineCore RPC."""
        try:
            mode = mode_from_payload(payload)
        except ValueError as exc:
            return 400, {"detail": str(exc)}
        client = self._resolve_client(engine_client)
        if client is None:
            return 503, {"detail": "vLLM engine client is unavailable"}
        try:
            states = await _call_engine_utility(
                client, ENGINE_SET_METHOD, mode is UCMRuntimeMode.ENABLED
            )
        except RuntimeModeRpcError as exc:
            return exc.response()
        try:
            body = _aggregate_states(states)
        except ValueError as exc:
            return 500, {"detail": str(exc)}

        raw_states = [state for state in states if isinstance(state, dict)]
        applied = bool(raw_states) and all(
            state.get("applied") is True for state in raw_states
        )
        changed = any(bool(state.get("changed")) for state in raw_states)
        previous_modes = {
            state.get("previous_mode")
            for state in raw_states
            if state.get("previous_mode") is not None
        }
        previous_mode = next(iter(previous_modes)) if len(previous_modes) == 1 else None
        body.update(
            {
                "applied": applied,
                "changed": changed,
                "previous_mode": previous_mode,
            }
        )
        if not applied:
            details = {
                str(state.get("detail")) for state in raw_states if state.get("detail")
            }
            body["detail"] = (
                next(iter(details))
                if len(details) == 1
                else "the UCM connector on this engine does not support online "
                "runtime mode control"
            )
            return 409, body
        return 200, body
