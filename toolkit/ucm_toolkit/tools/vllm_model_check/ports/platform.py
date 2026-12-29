# SPDX-License-Identifier: MIT
"""Platform lifecycle contract used by engine adapters and Workers."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..spec import ModelCheckConfig


class PlatformAdapter(Protocol):
    def bootstrap(self, case: "ModelCheckConfig") -> None: ...

    def validate_devices(self, config: Any, case: "ModelCheckConfig") -> None: ...

    def install_connector_device(self, cleanup: ExitStack) -> None: ...

    def synchronize(self, device: Any) -> None: ...
