"""A repeated layer callback must not resubmit a step's dump plan."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def test_repeated_layer_visits_submit_once_per_step():
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.runtime import ParallelRank

    context = SimpleNamespace(
        spec=None,
        parallel_topology=None,
        rank=ParallelRank(),
        use_layerwise=True,
        shared_kv_cache_layers=frozenset(),
    )
    with patch.object(connector_worker, "create_device", return_value=None):
        worker = connector_worker.UCMConnectorWorker(context, None, num_hidden_layers=2)
    worker.layout = SimpleNamespace(
        layer_id_by_name={"layer.0.attn": 0, "layer.0.indexer": 0, "layer.1": 1},
        layer_ids=(0, 1),
        block_first_layout=False,
    )
    worker._submit_request_dumps = Mock()
    request = SimpleNamespace(prepare_load_failed=False)
    metadata = SimpleNamespace(requests={"r": request})

    worker.begin_step(metadata)
    for name in ("layer.0.attn", "layer.0.indexer", "layer.0.attn", "layer.1"):
        worker.save_kv_layer(metadata, name, None, None)
    assert worker._submit_request_dumps.call_args_list == [
        call(request, 0),
        call(request, 1),
    ]

    worker.begin_step(metadata)
    worker.save_kv_layer(metadata, "layer.0.attn", None, None)
    assert worker._submit_request_dumps.call_args_list[-1] == call(request, 0)
    assert worker._submit_request_dumps.call_count == 3


def test_callback_falls_back_to_layer_index_and_skips_shared_aliases(monkeypatch):
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.runtime import ParallelRank

    monkeypatch.setattr(
        connector_worker,
        "resolve_layer_index",
        lambda name, *_: int(name.split(".")[2]),
    )
    monkeypatch.setattr(connector_worker, "create_device", lambda: None)
    context = SimpleNamespace(
        spec=SimpleNamespace(device_type="npu", num_attn_module=1),
        parallel_topology=None,
        rank=ParallelRank(),
        use_layerwise=True,
        shared_kv_cache_layers=frozenset({"model.layers.1.self_attn.attn"}),
    )
    worker = connector_worker.UCMConnectorWorker(context, None, num_hidden_layers=4)
    worker.layout = SimpleNamespace(
        layer_id_by_name={"model.layers.0.self_attn.swa_cache": 0},
        layer_ids=(0, 1),
        block_first_layout=False,
    )
    worker._wait_layer_load = Mock()
    worker._submit_request_dumps = Mock()
    request = SimpleNamespace(prepare_load_failed=False)
    metadata = SimpleNamespace(requests={"r": request})

    worker.begin_step(metadata)
    worker.wait_for_layer_load("model.layers.0.self_attn.v41_attn")
    worker.save_kv_layer(metadata, "model.layers.0.self_attn.v41_attn", None, None)
    worker.wait_for_layer_load("model.layers.1.self_attn.attn")
    worker.save_kv_layer(metadata, "model.layers.1.self_attn.attn", None, None)
    worker.wait_for_layer_load("")
    worker.save_kv_layer(metadata, "", None, None)

    worker._wait_layer_load.assert_called_once_with(0)
    worker._submit_request_dumps.assert_called_once_with(request, 0)


def test_connector_opts_into_composite_kv_layer_hooks():
    from ucm.integration.vllm.v2.ucm_connector import UCMConnector

    # vLLM-Ascend checks `getattr(connector, ..., False) is True` before
    # dispatching wait_for_layer_load / save_kv_layer on composite layers
    # such as DeepSeek-V4.1's `*.v41_attn`.
    assert UCMConnector.supports_composite_kv_loads is True
    assert UCMConnector.supports_composite_kv_saves is True

    connector = object.__new__(UCMConnector)
    connector._connector_metadata = SimpleNamespace(requests={})
    connector._has_layer_dumps = True
    connector.connector_worker = SimpleNamespace(
        has_layer_loads=True,
        wait_for_layer_load=Mock(),
        save_kv_layer=Mock(),
    )

    connector.wait_for_layer_load("model.layers.2.self_attn.v41_attn")
    connector.save_kv_layer("model.layers.2.self_attn.v41_attn", None, None)

    connector.connector_worker.wait_for_layer_load.assert_called_once_with(
        "model.layers.2.self_attn.v41_attn"
    )
    connector.connector_worker.save_kv_layer.assert_called_once_with(
        connector._connector_metadata,
        "model.layers.2.self_attn.v41_attn",
        None,
        None,
    )
