"""Resolve UCM connectors in vLLM's name-based connector lookup.

vLLM >= 0.18 rebuilds ``MultiConnector`` transfer stats in the frontend
process by connector class name, through
``KVConnectorFactory.get_connector_class_by_name``. That lookup only consults
``KVConnectorFactory._registry``, while connectors loaded through
``kv_connector_module_path`` never enter the registry. With UCM configured as
an external connector, the first non-empty stats payload therefore raises
``ValueError: Connector 'UCMConnector' is not registered.`` inside AsyncLLM's
output handler, which propagates the error to in-flight requests and stops
output processing.

This patch leaves the registry untouched and only adds a fallback for UCM's own
connector classes when the registry misses. vllm-ascend registers
``UCMConnector`` itself without ``override``, so pre-registering the name here
would make that registration raise; a lookup fallback cannot collide.
"""

import importlib

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

_FACTORY_MODULE = "vllm.distributed.kv_transfer.kv_connector.factory"
_BASE_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.base"

# Connector class name -> module that defines it. Only UCM-owned classes belong
# here: every other name must keep raising vLLM's original error.
_UCM_CONNECTOR_MODULES = {
    "UCMConnector": "ucm.integration.vllm.ucm_connector",
}


def _resolve_ucm_connector(connector_name, base_cls):
    """Return the UCM connector class for ``connector_name``, else ``None``."""
    module_path = _UCM_CONNECTOR_MODULES.get(connector_name)
    if module_path is None:
        return None

    try:
        module = importlib.import_module(module_path)
    except Exception as e:
        logger.warning(
            "Cannot import %s to resolve connector '%s': %s",
            module_path,
            connector_name,
            e,
        )
        return None

    connector_cls = getattr(module, connector_name, None)
    if not isinstance(connector_cls, type) or not issubclass(connector_cls, base_cls):
        logger.warning(
            "%s.%s is not a KVConnectorBase_V1 subclass; "
            "keeping vLLM's own lookup result",
            module_path,
            connector_name,
        )
        return None
    return connector_cls


@when_imported(_FACTORY_MODULE)
def patch_connector_name_lookup(mod):
    """Let ``get_connector_class_by_name`` fall back to UCM's own classes."""
    factory = getattr(mod, "KVConnectorFactory", None)
    original = getattr(factory, "get_connector_class_by_name", None)
    if factory is None or original is None:
        logger.debug(
            "%s has no name-based connector lookup; nothing to patch",
            _FACTORY_MODULE,
        )
        return
    if getattr(factory, "_ucm_name_lookup_patched", False):
        return

    try:
        base_cls = importlib.import_module(_BASE_MODULE).KVConnectorBase_V1
    except (ImportError, AttributeError) as e:
        logger.warning("Cannot resolve %s: %s", _BASE_MODULE, e)
        return

    def get_connector_class_by_name(cls, connector_name):
        if connector_name not in cls._registry:
            ucm_cls = _resolve_ucm_connector(connector_name, base_cls)
            if ucm_cls is not None:
                logger.debug("Resolved connector '%s' from UCM", connector_name)
                return ucm_cls
        # Registered names and unknown names keep vLLM's own behaviour,
        # including its ValueError.
        return original(connector_name)

    factory.get_connector_class_by_name = classmethod(get_connector_class_by_name)
    factory._ucm_name_lookup_patched = True
    logger.info("UCM vLLM connector name-lookup patch applied")
