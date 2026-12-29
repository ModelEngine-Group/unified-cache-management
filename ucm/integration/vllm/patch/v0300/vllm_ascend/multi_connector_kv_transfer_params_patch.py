"""Allow AscendMultiConnector HMA completion hooks to merge kv_transfer_params."""

from functools import wraps

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

_SINGLE_PRODUCER_ERROR = "Only one connector can produce KV transfer params"


@when_imported("vllm_ascend.distributed.kv_transfer.ascend_multi_connector")
def patch_ascend_multi_connector_kv_transfer_params(mod):
    cls = getattr(mod, "AscendMultiConnector", None)
    if cls is None:
        return
    original = cls.__dict__.get("request_finished_all_groups")
    if original is None or getattr(original, "_ucm_kv_transfer_params_patched", False):
        return
    # Skip once vllm-ascend replaces the single-producer check with dict merging.
    code = getattr(original, "__code__", None)
    if code is None or _SINGLE_PRODUCER_ERROR not in code.co_consts:
        return

    @wraps(original)
    def request_finished_all_groups(self, request, block_ids):
        if not self._all_support_hma:
            assert len(block_ids) == 1, (
                "HMA with multiple kv_cache_groups requires all "
                "sub-connectors to support HMA"
            )
            return super(cls, self).request_finished(request, block_ids[0])

        aggregate = getattr(self, "_aggregate_request_finished", None)
        if aggregate is not None:
            delay_free, kv_txfer_params = aggregate(
                request,
                lambda c: c.request_finished_all_groups(request, block_ids),
            )
        else:
            async_saves = 0
            kv_txfer_params = None
            for connector in self._connectors:
                async_save, txfer_params = connector.request_finished_all_groups(
                    request, block_ids
                )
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
            delay_free = async_saves > 0

        # Preserve v0.35+ AscendMultiConnector request-state cleanup.
        load_plans = getattr(self, "_load_plans", None)
        if load_plans is not None:
            load_plans.pop(request.request_id, None)
        async_load_connectors_to_send = getattr(
            self, "_async_load_connectors_to_send", None
        )
        if async_load_connectors_to_send is not None:
            async_load_connectors_to_send.pop(request.request_id, None)
        return delay_free, kv_txfer_params

    request_finished_all_groups._ucm_kv_transfer_params_patched = True
    cls.request_finished_all_groups = request_finished_all_groups
    logger.info(
        "UCM vllm-ascend AscendMultiConnector kv_transfer_params merge patch applied"
    )
