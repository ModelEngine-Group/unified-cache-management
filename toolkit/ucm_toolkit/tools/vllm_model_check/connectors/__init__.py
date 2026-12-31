# SPDX-License-Identifier: MIT
"""Connector adapter selection."""

from __future__ import annotations

from ..ports.connector import ConnectorAdapter


def create_connector_adapter(name: str = "v1") -> ConnectorAdapter:
    if name != "v1":
        raise ValueError(f"Unsupported connector adapter {name!r}; available: v1")
    from .ucm_v1 import UcmV1ConnectorAdapter

    return UcmV1ConnectorAdapter()
