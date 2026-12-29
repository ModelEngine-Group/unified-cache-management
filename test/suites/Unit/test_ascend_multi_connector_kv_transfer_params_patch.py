"""CPU-only checks for the AscendMultiConnector kv_transfer_params merge patch."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def patch_module(monkeypatch):
    utils = ModuleType("ucm.integration.vllm.patch.utils")
    utils.when_imported = MagicMock(side_effect=lambda _: lambda func: func)
    logger = ModuleType("ucm.logger")
    logger.init_logger = MagicMock()
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, logger.__name__, logger)
    path = (
        Path(__file__).resolve().parents[3]
        / "ucm/integration/vllm/patch/v0300/vllm_ascend"
        / "multi_connector_kv_transfer_params_patch.py"
    )
    spec = importlib.util.spec_from_file_location(
        "ucm_ascend_multi_connector_params_patch_test", path
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    utils.when_imported.assert_called_once_with(
        "vllm_ascend.distributed.kv_transfer.ascend_multi_connector"
    )
    return module


def _make_ascend_module(*, with_aggregate: bool = True, already_fixed: bool = False):
    class BaseMultiConnector:
        def request_finished(self, request, blocks):
            return False, {"single": blocks}

    if with_aggregate:

        def _aggregate_request_finished(self, request, per_connector_fn):
            async_saves = 0
            kv_txfer_params = None
            for connector in self._connectors:
                async_save, txfer_params = per_connector_fn(connector)
                if async_save:
                    async_saves += 1
                if txfer_params is not None:
                    if kv_txfer_params is not None:
                        clashes = set(kv_txfer_params) & set(txfer_params)
                        if clashes:
                            raise RuntimeError(
                                "Key clash in kv_transfer_params from multiple "
                                f"connectors: {clashes}"
                            )
                        kv_txfer_params.update(txfer_params)
                    else:
                        kv_txfer_params = dict(txfer_params)
            if async_saves > 1:
                self._extra_async_saves[request.request_id] = async_saves - 1
            self._requests_to_connector.pop(request.request_id, None)
            return async_saves > 0, kv_txfer_params

        BaseMultiConnector._aggregate_request_finished = _aggregate_request_finished

    if already_fixed:

        class AscendMultiConnector(BaseMultiConnector):
            def request_finished_all_groups(self, request, block_ids):
                return True, {"fixed": True}

    else:

        class AscendMultiConnector(BaseMultiConnector):
            def request_finished_all_groups(self, request, block_ids):
                raise RuntimeError("Only one connector can produce KV transfer params")

    return SimpleNamespace(AscendMultiConnector=AscendMultiConnector)


def _new_connector(mod, connectors, *, all_support_hma: bool = True):
    conn = mod.AscendMultiConnector()
    conn._all_support_hma = all_support_hma
    conn._connectors = connectors
    conn._extra_async_saves = {}
    conn._requests_to_connector = {"req-1": 0}
    conn._load_plans = {"req-1": object()}
    conn._async_load_connectors_to_send = {"req-1": (0, 1)}
    return conn


@pytest.mark.parametrize("with_aggregate", [True, False])
def test_merges_non_overlapping_kv_transfer_params_and_cleans_state(
    patch_module, with_aggregate
):
    mod = _make_ascend_module(with_aggregate=with_aggregate)
    patch_module.patch_ascend_multi_connector_kv_transfer_params(mod)

    mooncake = MagicMock()
    mooncake.request_finished_all_groups.return_value = (
        True,
        {"remote_block_ids": [1, 2]},
    )
    ucm = MagicMock()
    ucm.request_finished_all_groups.return_value = (
        True,
        {"ucm_dump_wa": True, "ucm_prompt_last_hash": "abc"},
    )
    conn = _new_connector(mod, [mooncake, ucm])
    request = SimpleNamespace(request_id="req-1")

    delay_free, params = conn.request_finished_all_groups(request, ([1, 2], [3]))

    assert delay_free is True
    assert params == {
        "remote_block_ids": [1, 2],
        "ucm_dump_wa": True,
        "ucm_prompt_last_hash": "abc",
    }
    assert conn._extra_async_saves == {"req-1": 1}
    assert conn._requests_to_connector == {}
    assert conn._load_plans == {}
    assert conn._async_load_connectors_to_send == {}


@pytest.mark.parametrize("with_aggregate", [True, False])
def test_raises_on_clashing_kv_transfer_params_keys(patch_module, with_aggregate):
    mod = _make_ascend_module(with_aggregate=with_aggregate)
    patch_module.patch_ascend_multi_connector_kv_transfer_params(mod)

    c1 = MagicMock()
    c1.request_finished_all_groups.return_value = (False, {"dup": 1, "a": 2})
    c2 = MagicMock()
    c2.request_finished_all_groups.return_value = (False, {"dup": 3, "b": 4})
    conn = _new_connector(mod, [c1, c2])

    with pytest.raises(RuntimeError, match="dup"):
        conn.request_finished_all_groups(SimpleNamespace(request_id="req-1"), ([1],))


def test_non_hma_delegates_to_super_request_finished(patch_module):
    mod = _make_ascend_module()
    patch_module.patch_ascend_multi_connector_kv_transfer_params(mod)

    conn = _new_connector(mod, [], all_support_hma=False)
    assert conn.request_finished_all_groups(
        SimpleNamespace(request_id="req-1"), ([4, 5],)
    ) == (False, {"single": [4, 5]})


def test_skips_when_override_missing_or_already_fixed(patch_module):
    empty_mod = SimpleNamespace(
        AscendMultiConnector=type("AscendMultiConnector", (), {})
    )
    patch_module.patch_ascend_multi_connector_kv_transfer_params(empty_mod)
    assert "request_finished_all_groups" not in empty_mod.AscendMultiConnector.__dict__

    fixed_mod = _make_ascend_module(already_fixed=True)
    orig = fixed_mod.AscendMultiConnector.__dict__["request_finished_all_groups"]
    patch_module.patch_ascend_multi_connector_kv_transfer_params(fixed_mod)
    assert (
        fixed_mod.AscendMultiConnector.__dict__["request_finished_all_groups"] is orig
    )
