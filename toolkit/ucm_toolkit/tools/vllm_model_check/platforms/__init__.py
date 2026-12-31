# SPDX-License-Identifier: MIT
"""Platform adapter selection for an engine adapter generation.

Every supported generation shares one platform implementation, so the name
only has to be one this tool knows.
"""

from __future__ import annotations

from ..ports.platform import PlatformAdapter


def create_platform_adapter(name: str = "v034") -> PlatformAdapter:
    if name in ("v034", "v035"):
        from ..adapters.vllm.common.platform import VllmPlatformAdapter

        return VllmPlatformAdapter()
    raise ValueError(f"Unsupported platform adapter {name!r}; available: v034, v035")
