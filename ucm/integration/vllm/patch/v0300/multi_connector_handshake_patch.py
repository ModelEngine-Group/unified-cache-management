"""Backport vLLM #67174 to MultiConnector builds that lack the fix."""

from dataclasses import dataclass

from ucm.integration.vllm.patch.utils import when_imported
from ucm.integration.vllm.pd_compat import (
    patch_ascend_multi_connector_merge_txfer_params,
    patch_multi_connector_merge_txfer_params,
)
from ucm.logger import init_logger

logger = init_logger(__name__)


def _patch_multi_connector_pd_context(cls) -> None:
    if getattr(cls, "_ucm_pd_context_patched", False):
        return
    orig = getattr(cls, "_get_connector_classes_and_configs", None)
    if orig is None:
        return
    orig_func = orig.__func__ if hasattr(orig, "__func__") else orig

    @classmethod
    def _get_connector_classes_and_configs_with_pd_context(cls, vllm_config):
        entries = orig_func(cls, vllm_config)
        outer_ktc = getattr(vllm_config, "kv_transfer_config", None)
        outer_role = getattr(outer_ktc, "kv_role", None)
        outer_extra = getattr(outer_ktc, "kv_connector_extra_config", None) or {}
        peer_configs = []
        for ktc in outer_extra.get("connectors", ()) or ():
            if isinstance(ktc, dict):
                extra = ktc.get("kv_connector_extra_config")
                if isinstance(extra, dict):
                    peer_configs.append(extra)
        pd_context = {
            "outer_kv_role": outer_role,
            "peer_configs": tuple(peer_configs),
        }
        for _, child_vllm_config in entries:
            child_ktc = getattr(child_vllm_config, "kv_transfer_config", None)
            if child_ktc is not None:
                setattr(child_ktc, "_ucm_pd_context", pd_context)
        return entries

    cls._get_connector_classes_and_configs = (
        _get_connector_classes_and_configs_with_pd_context
    )
    cls._ucm_pd_context_patched = True


@when_imported("vllm_ascend.distributed.kv_transfer.ascend_multi_connector")
def patch_ascend_multi_connector_txfer_params(mod):
    if hasattr(mod, "AscendMultiConnector"):
        patch_ascend_multi_connector_merge_txfer_params(mod.AscendMultiConnector)


@when_imported("vllm.distributed.kv_transfer.kv_connector.v1.multi_connector")
def patch_multi_connector_handshake(mod):
    cls = mod.MultiConnector
    _patch_multi_connector_pd_context(cls)
    patch_multi_connector_merge_txfer_params(cls)
    if hasattr(mod, "MultiKVConnectorHandshakeMetadata") and hasattr(
        cls, "_sub_connector_handshake_metadata"
    ):
        return

    @dataclass
    class MultiKVConnectorHandshakeMetadata(mod.KVConnectorHandshakeMetadata):
        """One worker's handshake metadata, in sub-connector order."""

        metadata: tuple[object | None, ...]

    # Serialize the wrapper under the same name as the upstream implementation.
    MultiKVConnectorHandshakeMetadata.__module__ = mod.__name__
    MultiKVConnectorHandshakeMetadata.__qualname__ = "MultiKVConnectorHandshakeMetadata"
    mod.MultiKVConnectorHandshakeMetadata = MultiKVConnectorHandshakeMetadata

    def get_handshake_metadata(self):
        metadata = tuple(
            connector.get_handshake_metadata() for connector in self._connectors
        )
        if all(entry is None for entry in metadata):
            return None
        return MultiKVConnectorHandshakeMetadata(metadata=metadata)

    def _sub_connector_handshake_metadata(self, metadata, index):
        selected = {}
        for rank, worker_metadata in metadata.items():
            if not isinstance(worker_metadata, MultiKVConnectorHandshakeMetadata):
                # Preserve the broadcast used by subclasses that report a single
                # sub-connector's metadata without the wrapper.
                return metadata
            entry = worker_metadata.metadata[index]
            if entry is not None:
                selected[rank] = entry
        return selected

    def set_xfer_handshake_metadata(self, metadata):
        for index, connector in enumerate(self._connectors):
            connector.set_xfer_handshake_metadata(
                self._sub_connector_handshake_metadata(metadata, index)
            )

    def set_xfer_handshake_metadata_pp_aware(self, metadata):
        for index, connector in enumerate(self._connectors):
            connector.set_xfer_handshake_metadata_pp_aware(
                self._sub_connector_handshake_metadata(metadata, index)
            )

    cls.get_handshake_metadata = get_handshake_metadata
    cls._sub_connector_handshake_metadata = _sub_connector_handshake_metadata
    cls.set_xfer_handshake_metadata = set_xfer_handshake_metadata
    cls.set_xfer_handshake_metadata_pp_aware = set_xfer_handshake_metadata_pp_aware
    logger.info("UCM vLLM MultiConnector handshake patch applied")
