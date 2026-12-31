"""CPU unit tests for UCM's in-memory runtime on/off switch.

The vLLM-heavy stubs come from ``test_ucm_connector_metrics`` so these tests run
without vLLM, CUDA/Ascend, or the native UCM extensions. They cover the
EngineCore utility RPC path, the HTTP service, the scheduler-side connector
switch, and the absence of any file-based control state.
"""

from __future__ import annotations

import asyncio
import sys
import types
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
    UCMRuntimeMode,
    mode_gauge_value,
    parse_runtime_mode,
    resolve_runtime_mode_setting,
)
from ucm.runtime_mode_http import (  # noqa: E402
    ENGINE_GET_METHOD,
    ENGINE_SET_METHOD,
    ROUTE_PATH,
    RuntimeModeHttpService,
    mode_from_payload,
)

KVConnectorRole = ucm_connector_module.KVConnectorRole


@pytest.fixture(autouse=True)
def _clear_metrics():
    fake_ucmmetrics.updated.clear()
    yield
    fake_ucmmetrics.updated.clear()


# ---------------------------------------------------------------------------
# Mode parsing and the single runtime_mode configuration option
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

    def test_resolve_runtime_mode_setting_defaults_to_enabled(self):
        assert resolve_runtime_mode_setting(None) is UCMRuntimeMode.ENABLED
        assert resolve_runtime_mode_setting({}) is UCMRuntimeMode.ENABLED

    def test_resolve_runtime_mode_setting_accepts_enabled_and_disabled(self):
        assert (
            resolve_runtime_mode_setting({"runtime_mode": "enabled"})
            is UCMRuntimeMode.ENABLED
        )
        assert (
            resolve_runtime_mode_setting({"runtime_mode": "disabled"})
            is UCMRuntimeMode.DISABLED
        )

    def test_resolve_runtime_mode_setting_rejects_invalid_value(self):
        with pytest.raises(ValueError, match="runtime_mode"):
            resolve_runtime_mode_setting({"runtime_mode": "bogus"})

    def test_removed_control_options_are_ignored(self):
        mode = resolve_runtime_mode_setting(
            {
                "runtime_mode": "disabled",
                "runtime_control_enabled": False,
                "runtime_control_file": "/does/not/matter.json",
                "runtime_control_poll_interval_s": 0.01,
            }
        )
        assert mode is UCMRuntimeMode.DISABLED

    def test_file_based_control_api_is_gone(self):
        for name in (
            "RuntimeModeController",
            "RuntimeControlSettings",
            "parse_runtime_control_content",
            "read_runtime_control_file",
            "write_runtime_control_file",
            "read_runtime_statuses",
            "runtime_status_file",
            "runtime_status_dir",
            "default_runtime_control_file",
            "discover_runtime_targets",
            "resolve_runtime_control_settings",
            "normalize_engine_id",
        ):
            assert not hasattr(runtime_mode_module, name), name

    def test_mode_gauge_values(self):
        assert mode_gauge_value(UCMRuntimeMode.ENABLED) == 0.0
        assert mode_gauge_value(UCMRuntimeMode.DISABLED) == 1.0

    def test_runtime_mode_metrics_are_registered(self):
        counters = {metric["name"] for metric in DEFAULT_METRICS_CONFIG["counter"]}
        gauges = {metric["name"] for metric in DEFAULT_METRICS_CONFIG["gauge"]}
        assert {
            "connector_runtime_mode_bypassed_requests_total",
            "connector_runtime_mode_transitions_total",
        } <= counters
        assert "connector_runtime_mode_control_read_errors_total" not in counters
        assert "connector_runtime_mode" in gauges


class TestModeFromPayload:
    def test_enabled_boolean(self):
        assert mode_from_payload({"enabled": True}) is UCMRuntimeMode.ENABLED
        assert mode_from_payload({"enabled": False}) is UCMRuntimeMode.DISABLED

    def test_mode_string_and_aliases(self):
        assert mode_from_payload({"mode": "disabled"}) is UCMRuntimeMode.DISABLED
        assert mode_from_payload({"mode": "on"}) is UCMRuntimeMode.ENABLED

    def test_conflicting_or_invalid_payload(self):
        for payload in (
            None,
            [],
            {},
            {"enabled": "maybe"},
            {"mode": "lite"},
            {"enabled": False, "mode": "enabled"},
            {"unknown": 1},
        ):
            with pytest.raises(ValueError):
                mode_from_payload(payload)

    def test_invalid_mode_error_lists_accepted_aliases(self):
        with pytest.raises(ValueError) as exc_info:
            mode_from_payload({"mode": "lite"})
        message = str(exc_info.value)
        for alias in ("enabled", "on", "full", "disabled", "off", "bypass"):
            assert alias in message


# ---------------------------------------------------------------------------
# EngineCore RPC / HTTP service (no FastAPI required)
# ---------------------------------------------------------------------------


def _enabled_state(**overrides):
    state = {
        "engine_id": "engine-0",
        "dp_rank": 0,
        "mode": "enabled",
        "enabled": True,
        "supported": True,
        "connector": "UCMDirectConnector",
    }
    state.update(overrides)
    return state


def _apply_state(state, enabled):
    previous = state["mode"]
    mode = "enabled" if enabled else "disabled"
    state.update({"mode": mode, "enabled": bool(enabled)})
    result = dict(state)
    result.update(
        {
            "applied": True,
            "changed": previous != mode,
            "previous_mode": previous,
        }
    )
    return result


def _unsupported_result(state):
    result = dict(state)
    result.update({"applied": False, "detail": "connector does not support control"})
    return result


class FakeEngineCore:
    def __init__(self, state=None, failure=None):
        self.state = _enabled_state() if state is None else dict(state)
        self.calls = []
        self.failure = failure

    async def call_utility_async(self, method, *args):
        self.calls.append((method, args))
        if self.failure is not None:
            raise RuntimeError(self.failure)
        if method == ENGINE_GET_METHOD:
            return dict(self.state)
        if method == ENGINE_SET_METHOD:
            enabled = args[0]
            if not self.state.get("supported", False):
                return _unsupported_result(self.state)
            return _apply_state(self.state, enabled)
        raise AssertionError(f"unexpected utility method {method}")


class FakeEngineClient:
    def __init__(self, core):
        self.engine_core = core


class FakeMultiCore:
    """EngineCore client exposing several cores like vLLM DP clients do."""

    def __init__(self, states, failing=()):
        self.states = [dict(state) for state in states]
        self.core_engines = list(range(len(states)))
        self.calls = []
        self.failing = set(failing)

    async def _call_utility_async(self, method, *args, engine):
        self.calls.append((engine, method, args))
        if engine in self.failing:
            raise RuntimeError("engine core is dead")
        if method == ENGINE_GET_METHOD:
            return dict(self.states[engine])
        if method == ENGINE_SET_METHOD:
            enabled = args[0]
            if not self.states[engine].get("supported", False):
                return _unsupported_result(self.states[engine])
            return _apply_state(self.states[engine], enabled)
        raise AssertionError(f"unexpected utility method {method}")

    async def call_utility_async(self, method, *args):
        raise AssertionError("multi-core calls must address every core explicitly")


class TestRuntimeModeHttpService:
    def test_get_state_single_engine(self):
        core = FakeEngineCore()
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 200
        assert core.calls == [(ENGINE_GET_METHOD, ())]
        assert set(body) == {"mode", "supported", "engines"}
        assert body["mode"] == "enabled"
        assert body["supported"] is True
        assert body["engines"] == [
            {
                "engine_id": "engine-0",
                "dp_rank": 0,
                "mode": "enabled",
                "supported": True,
                "connector": "UCMDirectConnector",
            }
        ]

    def test_set_mode_updates_state_and_returns_applied(self):
        core = FakeEngineCore()
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 200
        assert body["applied"] is True
        assert body["changed"] is True
        assert body["previous_mode"] == "enabled"
        assert body["mode"] == "disabled"
        assert core.state["enabled"] is False
        assert core.calls[-1] == (ENGINE_SET_METHOD, (False,))

        status, body = asyncio.run(service.get_state())
        assert status == 200
        assert body["mode"] == "disabled"

    def test_set_mode_round_trip_and_idempotence(self):
        core = FakeEngineCore()
        service = RuntimeModeHttpService(FakeEngineClient(core))
        asyncio.run(service.set_mode({"enabled": False}))
        status, body = asyncio.run(service.set_mode({"mode": "disabled"}))
        assert status == 200
        assert body["applied"] is True
        assert body["changed"] is False
        assert body["previous_mode"] == "disabled"
        status, body = asyncio.run(service.set_mode({"enabled": True}))
        assert status == 200
        assert body["changed"] is True
        assert body["mode"] == "enabled"

    def test_invalid_payload_returns_400_without_rpc(self):
        core = FakeEngineCore()
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.set_mode({"unknown": 1}))
        assert status == 400
        assert "detail" in body
        assert core.calls == []

    def test_missing_engine_client_returns_503(self):
        service = RuntimeModeHttpService()
        status, body = asyncio.run(service.get_state())
        assert status == 503
        assert "detail" in body
        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 503

    def test_engine_client_without_core_returns_503(self):
        service = RuntimeModeHttpService(SimpleNamespace())
        status, body = asyncio.run(service.get_state())
        assert status == 503

    def test_rpc_failure_returns_503(self):
        core = FakeEngineCore(failure="engine core is dead")
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 503
        assert "engine core is dead" in body["detail"]
        assert body["failed_engines"] == [
            {"index": 0, "error": "RuntimeError: engine core is dead"}
        ]

    def test_conflicting_enabled_and_mode_state_returns_500(self):
        core = FakeEngineCore(_enabled_state(mode="disabled", enabled=True))
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 500
        assert "conflicting runtime mode state" in body["detail"]
        assert "enabled=True" in body["detail"] and "mode='disabled'" in body["detail"]

    def test_unknown_mode_string_returns_500(self):
        core = FakeEngineCore(_enabled_state(mode="lite", enabled=True))
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 500
        assert "unknown runtime mode state" in body["detail"]

    def test_single_view_of_state_is_completed_from_the_other(self):
        only_mode = FakeEngineCore(_enabled_state(enabled=None, mode="disabled"))
        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(only_mode)).get_state()
        )
        assert status == 200
        assert body["mode"] == "disabled"

        only_enabled = FakeEngineCore(_enabled_state(mode=None, enabled=False))
        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(only_enabled)).get_state()
        )
        assert status == 200
        assert body["mode"] == "disabled"

    def test_config_error_is_reported_only_when_present(self):
        fallen_back = FakeEngineCore(
            _enabled_state(config_error="Invalid 'runtime_mode' value 'bogus'")
        )
        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(fallen_back)).get_state()
        )
        assert status == 200
        assert body["mode"] == "enabled"
        assert "bogus" in body["engines"][0]["config_error"]

        healthy = FakeEngineCore(_enabled_state())
        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(healthy)).get_state()
        )
        assert status == 200
        assert "config_error" not in body["engines"][0]

    def test_409_and_500_boundaries(self):
        """409 = well-formed 'not applied'; 500 = a reply the API cannot trust."""
        unsupported = FakeEngineCore(
            _enabled_state(supported=False, connector="UCMLiteConnector")
        )
        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(unsupported)).set_mode(
                {"enabled": False}
            )
        )
        assert status == 409
        assert body["applied"] is False
        assert body["supported"] is False

        class MalformedCore:
            async def call_utility_async(self, method, *args):
                return {}

        status, body = asyncio.run(
            RuntimeModeHttpService(FakeEngineClient(MalformedCore())).set_mode(
                {"enabled": False}
            )
        )
        assert status == 500
        assert "unexpected UCM runtime mode state" in body["detail"]

    def test_unsupported_connector_get_ok_and_post_409(self):
        core = FakeEngineCore(
            _enabled_state(supported=False, connector="UCMLiteConnector")
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 200
        assert body["supported"] is False
        assert body["mode"] == "enabled"
        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 409
        assert body["applied"] is False
        assert body["supported"] is False
        assert "detail" in body

    def test_multi_core_set_reaches_every_core_and_aggregates(self):
        core = FakeMultiCore(
            [
                _enabled_state(engine_id="engine-0", dp_rank=0),
                _enabled_state(engine_id="engine-1", dp_rank=1),
            ]
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 200
        assert [state["engine_id"] for state in body["engines"]] == [
            "engine-0",
            "engine-1",
        ]
        assert [state["dp_rank"] for state in body["engines"]] == [0, 1]
        assert body["mode"] == "enabled"

        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 200
        assert body["applied"] is True
        assert body["mode"] == "disabled"
        assert [state["mode"] for state in body["engines"]] == [
            "disabled",
            "disabled",
        ]
        assert {call[0] for call in core.calls if call[1] == ENGINE_SET_METHOD} == {
            0,
            1,
        }

    def test_multi_core_disagreement_reports_null_mode(self):
        core = FakeMultiCore(
            [
                _enabled_state(engine_id="engine-0", dp_rank=0),
                _enabled_state(
                    engine_id="engine-1",
                    dp_rank=1,
                    mode="disabled",
                    enabled=False,
                ),
            ]
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 200
        assert body["mode"] is None
        assert len(body["engines"]) == 2

    def test_multi_core_partial_failure_reports_applied_and_failed_cores(self):
        core = FakeMultiCore(
            [
                _enabled_state(engine_id="engine-0", dp_rank=0),
                _enabled_state(engine_id="engine-1", dp_rank=1),
            ],
            failing={1},
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 503
        assert body["applied"] is False
        assert body["partial_applied"] is True
        assert [entry["engine_id"] for entry in body["engines"]] == ["engine-0"]
        assert body["engines"][0]["mode"] == "disabled"
        assert body["failed_engines"] == [
            {"index": 1, "error": "RuntimeError: engine core is dead"}
        ]
        assert "failed on 1 of 2" in body["detail"]
        assert core.states[0]["mode"] == "disabled"
        assert core.states[1]["mode"] == "enabled"

    def test_multi_core_all_failed_returns_503_without_partial_applied(self):
        core = FakeMultiCore(
            [
                _enabled_state(engine_id="engine-0", dp_rank=0),
                _enabled_state(engine_id="engine-1", dp_rank=1),
            ],
            failing={0, 1},
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.set_mode({"enabled": False}))
        assert status == 503
        assert body["applied"] is False
        assert body["partial_applied"] is False
        assert "engines" not in body
        assert [item["index"] for item in body["failed_engines"]] == [0, 1]

    def test_multi_core_get_partial_failure_lists_reached_and_failed(self):
        core = FakeMultiCore(
            [
                _enabled_state(engine_id="engine-0", dp_rank=0),
                _enabled_state(engine_id="engine-1", dp_rank=1),
            ],
            failing={1},
        )
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 503
        assert [entry["engine_id"] for entry in body["engines"]] == ["engine-0"]
        assert body["failed_engines"] == [
            {"index": 1, "error": "RuntimeError: engine core is dead"}
        ]
        assert "mode" not in body

    def test_missing_call_utility_api_returns_503(self):
        core = SimpleNamespace(core_engines=[object()])
        service = RuntimeModeHttpService(FakeEngineClient(core))
        status, body = asyncio.run(service.get_state())
        assert status == 503

    def test_rpc_timeout_returns_503(self, monkeypatch):
        import ucm.runtime_mode_http as runtime_http

        class SlowCore:
            async def call_utility_async(self, method, *args):
                await asyncio.sleep(5)
                return _enabled_state()

        monkeypatch.setattr(runtime_http, "RPC_TIMEOUT_S", 0.01)
        service = RuntimeModeHttpService(FakeEngineClient(SlowCore()))
        status, body = asyncio.run(service.get_state())
        assert status == 503
        assert "timed out" in body["detail"]
        assert body["failed_engines"][0]["index"] == 0
        assert "timed out" in body["failed_engines"][0]["error"]


# ---------------------------------------------------------------------------
# Scheduler-side connector switch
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


def _facade(inner, launch_config=None, role=None, dp_rank=0):
    facade = object.__new__(UCMConnector)
    facade.connector = inner
    facade.launch_config = {} if launch_config is None else launch_config
    facade.engine_id = "engine-0"
    facade._vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=dp_rank)
    )
    facade._setup_runtime_mode_control(
        KVConnectorRole.SCHEDULER if role is None else role
    )
    return facade


class TestConnectorFacadeRuntimeMode:
    def test_default_starts_enabled_and_delegates_lookup(self):
        inner = DummyInnerConnector()
        facade = _facade(inner)
        assert facade.get_runtime_mode_state() == {
            "engine_id": "engine-0",
            "dp_rank": 0,
            "mode": "enabled",
            "enabled": True,
            "supported": True,
            "connector": "DummyInnerConnector",
            "config_error": None,
        }
        assert facade.get_num_new_matched_tokens(_request(), 0) == (16, False)
        assert inner.lookup_calls == [("req-1", 0)]
        assert inner.bypassed == []

    def test_state_exposes_data_parallel_rank(self):
        facade = _facade(DummyInnerConnector(), dp_rank=3)
        assert facade.get_runtime_mode_state()["dp_rank"] == 3

    def test_runtime_mode_disabled_initial_state_gates_lookup(self):
        inner = DummyInnerConnector()
        facade = _facade(inner, {"runtime_mode": "disabled"})
        assert facade.get_runtime_mode_state()["enabled"] is False
        fake_ucmmetrics.updated.clear()
        assert facade.get_num_new_matched_tokens(_request(), 32) == (0, False)
        assert inner.lookup_calls == []
        assert inner.bypassed == ["req-1"]
        assert {
            "connector_runtime_mode_bypassed_requests_total": 1.0
        } in fake_ucmmetrics.updated

    def test_set_runtime_mode_toggles_in_memory_state(self):
        inner = DummyInnerConnector()
        facade = _facade(inner)
        request = _request()
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)

        result = facade.set_runtime_mode(False)
        assert result["applied"] is True
        assert result["changed"] is True
        assert result["previous_mode"] == "enabled"
        assert result["enabled"] is False
        assert facade.get_num_new_matched_tokens(request, 0) == (0, False)
        assert inner.lookup_calls == [("req-1", 0)]
        assert inner.bypassed == ["req-1"]

        result = facade.set_runtime_mode(True)
        assert result["changed"] is True
        assert result["previous_mode"] == "disabled"
        assert result["enabled"] is True
        assert facade.get_num_new_matched_tokens(request, 0) == (16, False)
        assert len(inner.lookup_calls) == 2
        assert {
            "connector_runtime_mode_transitions_total": 1.0
        } in fake_ucmmetrics.updated
        assert {"connector_runtime_mode": 0.0} in fake_ucmmetrics.updated

    def test_bypass_counter_counts_each_request_once(self):
        facade = _facade(DummyInnerConnector(), {"runtime_mode": "disabled"})
        fake_ucmmetrics.updated.clear()
        request = _request("req-1")
        other = _request("req-2")
        for _ in range(3):
            assert facade.get_num_new_matched_tokens(request, 0) == (0, False)
        assert (
            sum(
                1
                for stats in fake_ucmmetrics.updated
                if "connector_runtime_mode_bypassed_requests_total" in stats
            )
            == 1
        )
        assert facade.get_num_new_matched_tokens(other, 0) == (0, False)
        assert (
            sum(
                1
                for stats in fake_ucmmetrics.updated
                if "connector_runtime_mode_bypassed_requests_total" in stats
            )
            == 2
        )
        # A finished request id is retired, so a future request reusing the
        # id is counted again.
        facade.build_connector_meta(SimpleNamespace(finished_req_ids={"req-1"}))
        fake_ucmmetrics.updated.clear()
        assert facade.get_num_new_matched_tokens(request, 0) == (0, False)
        assert {
            "connector_runtime_mode_bypassed_requests_total": 1.0
        } in fake_ucmmetrics.updated

    def test_set_same_mode_is_not_a_transition(self):
        facade = _facade(DummyInnerConnector())
        result = facade.set_runtime_mode(True)
        assert result["applied"] is True
        assert result["changed"] is False
        assert result["previous_mode"] == "enabled"

    def test_unsupported_connector_is_not_gated_or_changed(self):
        inner = DummyInnerConnector()
        inner.supports_runtime_mode_control = False
        facade = _facade(inner, {"runtime_mode": "disabled"})
        state = facade.get_runtime_mode_state()
        assert state["supported"] is False
        assert state["enabled"] is True
        assert facade.get_num_new_matched_tokens(_request(), 0) == (16, False)
        assert inner.lookup_calls == [("req-1", 0)]
        assert inner.bypassed == []

        result = facade.set_runtime_mode(False)
        assert result["applied"] is False
        assert "detail" in result
        assert facade.get_runtime_mode_state()["enabled"] is True

    def test_invalid_runtime_mode_config_keeps_enabled(self):
        facade = _facade(DummyInnerConnector(), {"runtime_mode": "bogus"})
        assert facade.get_runtime_mode_state()["enabled"] is True
        assert "bogus" in facade.get_runtime_mode_state()["config_error"]

    def test_valid_runtime_mode_config_has_no_config_error(self):
        facade = _facade(DummyInnerConnector(), {"runtime_mode": "disabled"})
        assert facade.get_runtime_mode_state()["config_error"] is None
        facade = _facade(DummyInnerConnector(), {})
        assert facade.get_runtime_mode_state()["config_error"] is None

    def test_worker_role_ignores_runtime_mode_config(self):
        inner = DummyInnerConnector()
        facade = _facade(inner, {"runtime_mode": "disabled"}, KVConnectorRole.WORKER)
        assert facade.get_runtime_mode_state()["enabled"] is True

    def test_no_controller_or_file_state_attributes(self):
        facade = _facade(DummyInnerConnector())
        assert not hasattr(facade, "_runtime_mode_controller")
        assert not hasattr(facade, "control_file")
        assert not hasattr(facade, "poll_interval_s")

    def test_build_connector_meta_and_get_finished_delegate_without_polling(self):
        inner = DummyInnerConnector()
        facade = _facade(inner, {"runtime_mode": "disabled"})
        sentinel = object()
        assert facade.build_connector_meta(sentinel) == "metadata"
        assert facade.get_finished({"req-1"}) == (None, None)
        assert inner.meta_calls == [sentinel]
        assert inner.finished_calls == [{"req-1"}]
        assert facade.get_runtime_mode_state()["enabled"] is False

    def test_shutdown_delegates_only(self):
        inner = DummyInnerConnector()
        facade = _facade(inner)
        facade.shutdown()
        assert inner.shutdown_called is True

    def test_direct_connector_bypass_cleanup_clears_request_state(self):
        connector = object.__new__(UCMDirectConnector)
        connector._pending_async_load_dispatches = {
            "req-1": object(),
            "req-2": object(),
        }
        connector._async_load_req_ids = {"req-1", "req-2"}
        connector._load_failed_req_ids = {"req-1", "req-2"}
        connector.requests_meta = {"req-1": object(), "req-2": object()}
        connector._runtime_mode_bypass_request(_request("req-1"))
        assert list(connector._pending_async_load_dispatches) == ["req-2"]
        assert connector._async_load_req_ids == {"req-2"}
        assert connector._load_failed_req_ids == {"req-2"}
        assert list(connector.requests_meta) == ["req-2"]

    def test_direct_connector_bypass_keeps_dump_and_worker_side_state(self):
        """Pin which request-id sets the bypass must leave untouched.

        Final-dump / delayed-free entries belong to a finished request and
        must survive so the release is still tracked; ``_async_dump_req_ids``
        is already updated on the preemption edge; the worker-side sets and
        the HLA/FAWA load containers are not scheduler state.
        """
        connector = object.__new__(UCMDirectConnector)
        final = {"req-1": object()}
        delay_free = {"req-1"}
        async_dump = {"req-1"}
        worker_side = {"req-1"}
        invalid_blocks = {7, 9}
        connector._pending_final_dump_dispatches = final
        connector._delay_free_req_ids = delay_free
        connector._async_dump_req_ids = async_dump
        connector._finished_async_load_req_ids = set(worker_side)
        connector._flushed_final_dump_req_ids = set(worker_side)
        connector._pending_dump_tasks = []
        connector._invalid_block_ids = set(invalid_blocks)
        connector._pending_async_load_dispatches = {"req-1": object()}
        connector._async_load_req_ids = {"req-1"}
        connector._load_failed_req_ids = {"req-1"}
        connector.requests_meta = {"req-1": object()}

        connector._runtime_mode_bypass_request(_request("req-1"))

        assert connector._pending_final_dump_dispatches is final
        assert connector._delay_free_req_ids is delay_free
        assert connector._async_dump_req_ids is async_dump
        assert connector._finished_async_load_req_ids == set(worker_side)
        assert connector._flushed_final_dump_req_ids == set(worker_side)
        assert connector._pending_dump_tasks == []
        assert connector._invalid_block_ids == invalid_blocks
        assert connector._pending_async_load_dispatches == {}
        assert connector._async_load_req_ids == set()
        assert connector._load_failed_req_ids == set()
        assert connector.requests_meta == {}

    def test_support_flags(self):
        assert UCMDirectConnector.supports_runtime_mode_control is True
        assert UCMPDConnector.supports_runtime_mode_control is False
        assert UCMConnector is not None

    def test_parallel_connector_subclasses_inherit_support_flag(self):
        from ucm.integration.vllm.ucm_connector import (
            UCMCPConnector,
            UCMLayerWiseConnector,
            UCMMockConnector,
        )

        for connector_cls in (
            UCMMockConnector,
            UCMCPConnector,
            UCMLayerWiseConnector,
        ):
            assert connector_cls.supports_runtime_mode_control is True


# ---------------------------------------------------------------------------
# EngineCore utility-method patch
# ---------------------------------------------------------------------------


class TestEngineCorePatch:
    def test_patch_adds_get_and_set_utility_methods(self):
        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod

        class FakeEngineCore:
            def __init__(self, connector):
                self.scheduler = SimpleNamespace(connector=connector)

        module = types.SimpleNamespace(EngineCore=FakeEngineCore, __name__="fake_core")
        patch_mod._patch_engine_core_module(module)

        inner = DummyInnerConnector()
        facade = _facade(inner)
        engine = FakeEngineCore(facade)
        state = engine.ucm_get_runtime_mode()
        assert state["enabled"] is True
        assert state["supported"] is True

        result = engine.ucm_set_runtime_mode(False)
        assert result["applied"] is True
        assert result["enabled"] is False
        assert engine.ucm_get_runtime_mode()["enabled"] is False

        invalid = engine.ucm_set_runtime_mode("false")
        assert invalid["applied"] is False
        assert "boolean" in invalid["detail"]

        patched_get = FakeEngineCore.ucm_get_runtime_mode
        patch_mod._patch_engine_core_module(module)
        assert FakeEngineCore.ucm_get_runtime_mode is patched_get

    def test_non_ucm_scheduler_reports_unsupported(self):
        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod

        class FakeEngineCore:
            def __init__(self, connector):
                self.scheduler = SimpleNamespace(connector=connector)

        module = types.SimpleNamespace(EngineCore=FakeEngineCore, __name__="fake_core2")
        patch_mod._patch_engine_core_module(module)
        engine = FakeEngineCore(None)
        state = engine.ucm_get_runtime_mode()
        assert state["supported"] is False
        assert state["enabled"] is True
        result = engine.ucm_set_runtime_mode(False)
        assert result["applied"] is False
        assert "UCMConnector" in result["detail"]

    def test_when_imported_hooks_cover_engine_core_and_api_server_layouts(self):
        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod
        from ucm.integration.vllm.patch import utils as patch_utils

        hooks = patch_utils._POST_IMPORT_HOOKS
        assert patch_mod._patch_engine_core_module in hooks["vllm.v1.engine.core"]
        for module_name in (
            "vllm.entrypoints.openai.api_server",
            "vllm.entrypoints.launchers.app",
            "vllm.entrypoints.launchers.api_server.entry",
        ):
            assert patch_mod._patch_build_app_module in hooks[module_name]


# ---------------------------------------------------------------------------
# FastAPI route installation (skipped when FastAPI/httpx are unavailable)
# ---------------------------------------------------------------------------


def _fastapi_deps():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    return FastAPI, TestClient


def test_json_content_type_helper():
    from ucm.integration.vllm.patch.runtime_mode_http_patch import (
        _is_json_content_type,
    )

    request = SimpleNamespace(
        headers={"content-type": "application/json; charset=utf-8"}
    )
    assert _is_json_content_type(request)
    assert not _is_json_content_type(
        SimpleNamespace(headers={"content-type": "text/plain"})
    )
    assert not _is_json_content_type(SimpleNamespace(headers={}))


class TestRuntimeModeHttpRoutes:
    def test_routes_get_post_and_idempotent(self):
        FastAPI, TestClient = _fastapi_deps()
        from ucm.integration.vllm.patch.runtime_mode_http_patch import (
            install_runtime_mode_http_routes,
        )

        core = FakeEngineCore()
        app = FastAPI()
        app.state.engine_client = FakeEngineClient(core)
        install_runtime_mode_http_routes(app)
        route_count = len(app.routes)
        install_runtime_mode_http_routes(app)
        assert len(app.routes) == route_count

        client = TestClient(app)
        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["mode"] == "enabled"

        response = client.post(ROUTE_PATH, json={"enabled": False})
        assert response.status_code == 200
        assert response.json()["applied"] is True
        assert response.json()["mode"] == "disabled"
        assert response.json()["changed"] is True

        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["mode"] == "disabled"

        response = client.post(ROUTE_PATH, json={"mode": "enabled"})
        assert response.status_code == 200
        assert response.json()["mode"] == "enabled"

        response = client.post(ROUTE_PATH, json={"unknown": 1})
        assert response.status_code == 400
        response = client.post(
            ROUTE_PATH,
            content="{not-json",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400

    def test_post_requires_json_content_type(self):
        FastAPI, TestClient = _fastapi_deps()
        from ucm.integration.vllm.patch.runtime_mode_http_patch import (
            install_runtime_mode_http_routes,
        )

        core = FakeEngineCore()
        app = FastAPI()
        app.state.engine_client = FakeEngineClient(core)
        install_runtime_mode_http_routes(app)
        client = TestClient(app)
        response = client.post(
            ROUTE_PATH,
            content='{"enabled": false}',
            headers={"content-type": "text/plain"},
        )
        assert response.status_code == 415
        assert core.state["mode"] == "enabled"
        response = client.post(
            ROUTE_PATH,
            content='{"enabled": false}',
            headers={"content-type": "application/json; charset=utf-8"},
        )
        assert response.status_code == 200
        assert core.state["mode"] == "disabled"

    def test_route_without_engine_client_returns_503(self):
        FastAPI, TestClient = _fastapi_deps()
        from ucm.integration.vllm.patch.runtime_mode_http_patch import (
            install_runtime_mode_http_routes,
        )

        app = FastAPI()
        install_runtime_mode_http_routes(app)
        client = TestClient(app)
        response = client.get(ROUTE_PATH)
        assert response.status_code == 503
        response = client.post(ROUTE_PATH, json={"enabled": False})
        assert response.status_code == 503

    def test_patch_build_app_wraps_once_and_uses_app_state_engine_client(self):
        FastAPI, TestClient = _fastapi_deps()
        from ucm.integration.vllm.patch import runtime_mode_http_patch as patch_mod

        module = types.ModuleType("fake_vllm_api_server")

        def build_app(args):
            return FastAPI()

        module.build_app = build_app
        patch_mod._patch_build_app_module(module)
        wrapped = module.build_app
        assert getattr(wrapped, patch_mod._PATCH_MARK, False) is True
        patch_mod._patch_build_app_module(module)
        assert module.build_app is wrapped

        app = module.build_app(SimpleNamespace())
        app.state.engine_client = FakeEngineClient(FakeEngineCore())
        client = TestClient(app)
        response = client.get(ROUTE_PATH)
        assert response.status_code == 200
        assert response.json()["mode"] == "enabled"
