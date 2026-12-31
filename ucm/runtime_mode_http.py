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
from ucm.runtime_mode import UCMRuntimeMode, parse_runtime_mode, runtime_mode_aliases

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
            raise ValueError(
                "'enabled' must be a JSON boolean or the string 'true'/'false'"
            )
        assert candidate is not None
        selected = candidate
    if "mode" in payload:
        candidate = parse_runtime_mode(payload.get("mode"))
        if candidate is None:
            raise ValueError(
                "'mode' must be one of: " + ", ".join(runtime_mode_aliases())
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
) -> tuple[list[Any], list[dict[str, Any]], int]:
    """Call ``method`` on every EngineCore managed by this engine client.

    vLLM exposes those calls through ``EngineCoreClient.call_utility_async``.
    With data parallelism the API server may own more than one EngineCore in
    the same client; call each core explicitly so every scheduler-side switch
    is updated (``call_utility_async`` itself targets only the first core for
    some clients).

    Returns ``(results, failures, total)`` where ``results`` contains the
    successful replies in ``core_engines`` order and ``failures`` contains
    ``{"index": <position in core_engines>, "error": <text>}`` entries. A
    partial fan-out is reported instead of discarding the replies from the
    cores that already completed.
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

        async def _invoke(engine: Any) -> Any:
            return await call_one(method, *args, engine=engine)

        tasks = [asyncio.ensure_future(_invoke(engine)) for engine in engines]
        done, pending = await asyncio.wait(tasks, timeout=RPC_TIMEOUT_S)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        results: list[Any] = []
        failures: list[dict[str, Any]] = []
        for index, task in enumerate(tasks):
            if task in done and not task.cancelled():
                exc = task.exception()
                if exc is None:
                    results.append(task.result())
                else:
                    failures.append(
                        {"index": index, "error": f"{type(exc).__name__}: {exc}"}
                    )
            elif task in pending:
                failures.append(
                    {"index": index, "error": f"timed out after {RPC_TIMEOUT_S:g}s"}
                )
            else:
                failures.append({"index": index, "error": "cancelled"})
        return results, failures, len(engines)

    call = getattr(core, "call_utility_async", None)
    if not callable(call):
        raise RuntimeModeRpcError(
            503, "vLLM engine core does not expose call_utility_async"
        )
    try:
        result = await asyncio.wait_for(call(method, *args), RPC_TIMEOUT_S)
    except asyncio.TimeoutError:
        return [], [{"index": 0, "error": f"timed out after {RPC_TIMEOUT_S:g}s"}], 1
    except Exception as exc:
        return [], [{"index": 0, "error": f"{type(exc).__name__}: {exc}"}], 1
    return [result], [], 1


def _rpc_failure_detail(method: str, failures: list[dict[str, Any]], total: int) -> str:
    details = "; ".join(
        f"engine[{failure['index']}]: {failure['error']}" for failure in failures
    )
    return (
        f"UCM runtime mode RPC {method!r} failed on "
        f"{len(failures)} of {total} EngineCore(s): {details}"
    )


def _apply_summary(states: list[Any]) -> dict[str, Any]:
    """Summarize ``applied`` / ``changed`` / ``previous_mode`` for replies."""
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
    return {
        "applied": applied,
        "changed": changed,
        "previous_mode": previous_mode,
    }


def _aggregate_states(states: list[Any]) -> dict[str, Any]:
    """Normalize per-EngineCore switch state and aggregate it for the API.

    ``enabled`` and ``mode`` are two views of one enum value, so a reply that
    carries both but disagrees is a connector bug and is rejected instead of
    being silently resolved in favour of ``enabled``. A reply that carries
    only one of the two is accepted and completed from the other.
    """
    if not states:
        raise ValueError("no EngineCore returned UCM runtime mode state")

    engines: list[dict[str, Any]] = []
    for raw in states:
        if not isinstance(raw, dict):
            raise ValueError("unexpected UCM runtime mode state from EngineCore")
        enabled = raw.get("enabled")
        mode = raw.get("mode")
        parsed = parse_runtime_mode(mode) if isinstance(mode, str) else None
        if isinstance(mode, str) and parsed is None:
            raise ValueError(
                "EngineCore reported an unknown runtime mode state: " f"mode={mode!r}"
            )
        if isinstance(enabled, bool):
            if parsed is not None and enabled is not (parsed is UCMRuntimeMode.ENABLED):
                raise ValueError(
                    "EngineCore reported a conflicting runtime mode state: "
                    f"enabled={enabled!r}, mode={mode!r}"
                )
        elif parsed is not None:
            enabled = parsed is UCMRuntimeMode.ENABLED
        else:
            raise ValueError("unexpected UCM runtime mode state from EngineCore")
        mode = (
            UCMRuntimeMode.ENABLED.value if enabled else UCMRuntimeMode.DISABLED.value
        )
        entry: dict[str, Any] = {
            "engine_id": raw.get("engine_id"),
            "dp_rank": raw.get("dp_rank"),
            "mode": mode,
            "supported": bool(raw.get("supported", False)),
            "connector": raw.get("connector"),
        }
        # Only present when ``runtime_mode`` was invalid and the connector
        # fell back to enabled; keeps the normal response shape unchanged.
        if raw.get("config_error"):
            entry["config_error"] = raw["config_error"]
        engines.append(entry)

    modes = {entry["mode"] for entry in engines}
    unique_mode = next(iter(modes)) if len(modes) == 1 else None
    return {
        "mode": unique_mode,
        "supported": all(entry["supported"] for entry in engines),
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
            states, failures, total = await _call_engine_utility(
                client, ENGINE_GET_METHOD
            )
        except RuntimeModeRpcError as exc:
            return exc.response()
        if failures:
            body: dict[str, Any] = {
                "detail": _rpc_failure_detail(ENGINE_GET_METHOD, failures, total),
                "failed_engines": failures,
            }
            if states:
                try:
                    body["engines"] = _aggregate_states(states)["engines"]
                except ValueError:
                    pass
            return 503, body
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
            states, failures, total = await _call_engine_utility(
                client, ENGINE_SET_METHOD, mode is UCMRuntimeMode.ENABLED
            )
        except RuntimeModeRpcError as exc:
            return exc.response()
        if failures:
            body = {
                "detail": _rpc_failure_detail(ENGINE_SET_METHOD, failures, total),
                "applied": False,
                "partial_applied": False,
                "failed_engines": failures,
            }
            if states:
                try:
                    aggregated = _aggregate_states(states)
                except ValueError as exc:
                    body["detail"] += f"; invalid EngineCore state: {exc}"
                else:
                    summary = _apply_summary(states)
                    raw_states = [state for state in states if isinstance(state, dict)]
                    body["engines"] = aggregated["engines"]
                    body["partial_applied"] = any(
                        state.get("applied") is True for state in raw_states
                    )
                    body["changed"] = summary["changed"]
                    body["previous_mode"] = summary["previous_mode"]
            return 503, body
        try:
            body = _aggregate_states(states)
        except ValueError as exc:
            return 500, {"detail": str(exc)}

        summary = _apply_summary(states)
        raw_states = [state for state in states if isinstance(state, dict)]
        body.update(summary)
        if not summary["applied"]:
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
