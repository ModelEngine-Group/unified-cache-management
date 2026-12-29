"""A KV connector cache reset must not report success while the Store keeps KV.

vLLM runs ``reset_prefix_cache(reset_connector=True)`` around weight updates
and counts any ``reset_cache()`` result other than ``False`` as success.
"""

import importlib
from types import SimpleNamespace as NS

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector")]


@pytest.mark.parametrize(
    "module_name",
    ["ucm.integration.vllm.ucm_connector", "ucm.integration.vllm.v2.ucm_connector"],
)
def test_scheduler_reports_connector_reset_failure(module_name):
    from vllm.v1.core.sched.scheduler import Scheduler

    module = importlib.import_module(module_name)
    # Only the reset hook is exercised; it must not need the inner connector.
    connector = object.__new__(module.UCMConnector)

    assert connector.reset_cache() is False
    # The real vLLM scheduler step that pause/sleep use after a weight update.
    scheduler = NS(connector=connector, collect_stats=False)
    assert Scheduler.reset_connector_cache(scheduler) is False


def test_v1_dispatcher_owns_reset_hook():
    # The vllm-ascend wrapper calls a reserved hook on the dispatcher only when
    # the dispatcher class declares it; otherwise it falls through to the inner
    # connector, which inherits the base class's no-op.
    from ucm.integration.vllm.ucm_connector import UCMConnector

    assert "reset_cache" in UCMConnector.__dict__


def test_monitor_only_reset_succeeds_and_store_reset_still_fails():
    # The inference duration monitor has no Store and does no KV I/O, so a
    # reset (for example from release_kv_cache_memory) has nothing to keep.
    from vllm.v1.core.sched.scheduler import Scheduler

    from ucm.integration.vllm.inference_duration_monitor_connector import (
        UCMInferenceDurationMonitorConnector,
    )
    from ucm.integration.vllm.ucm_connector import UCMConnector, UCMLiteConnector

    connector = object.__new__(UCMConnector)
    # vLLM 0.34 reads log_stats on a successful reset; 0.35 reads collect_stats.
    scheduler = NS(connector=connector, collect_stats=False, log_stats=False)

    connector.connector = object.__new__(UCMInferenceDurationMonitorConnector)
    assert connector.reset_cache() is True
    assert Scheduler.reset_connector_cache(scheduler) is True

    connector.connector = object.__new__(UCMLiteConnector)
    assert connector.reset_cache() is False
    assert Scheduler.reset_connector_cache(scheduler) is False
