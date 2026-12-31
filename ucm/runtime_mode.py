#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""In-memory runtime on/off state for UCM.

The scheduler-side UCM connector keeps a process-local enabled/disabled mode.
It is initialized from the single ``runtime_mode`` launch-config option and
changed at runtime through the EngineCore utility RPC used by
``ucm/runtime_mode_http.py``. No control or status files are involved.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

__all__ = [
    "UCMRuntimeMode",
    "mode_gauge_value",
    "parse_runtime_mode",
    "resolve_runtime_mode_setting",
    "runtime_mode_aliases",
]


class UCMRuntimeMode(str, Enum):
    """Effective UCM behavior at runtime."""

    ENABLED = "enabled"
    DISABLED = "disabled"


_MODE_GAUGE_VALUES: dict[UCMRuntimeMode, float] = {
    UCMRuntimeMode.ENABLED: 0.0,
    UCMRuntimeMode.DISABLED: 1.0,
}


def mode_gauge_value(mode: UCMRuntimeMode) -> float:
    """Map a mode onto the numeric value exported by the Prometheus gauge."""
    return _MODE_GAUGE_VALUES[mode]


_MODE_ALIASES: dict[str, UCMRuntimeMode] = {
    "enabled": UCMRuntimeMode.ENABLED,
    "enable": UCMRuntimeMode.ENABLED,
    "on": UCMRuntimeMode.ENABLED,
    "true": UCMRuntimeMode.ENABLED,
    "1": UCMRuntimeMode.ENABLED,
    "full": UCMRuntimeMode.ENABLED,
    "disabled": UCMRuntimeMode.DISABLED,
    "disable": UCMRuntimeMode.DISABLED,
    "off": UCMRuntimeMode.DISABLED,
    "false": UCMRuntimeMode.DISABLED,
    "0": UCMRuntimeMode.DISABLED,
    "bypass": UCMRuntimeMode.DISABLED,
}


def runtime_mode_aliases() -> tuple[str, ...]:
    """Return every string value accepted by :func:`parse_runtime_mode`."""
    return tuple(_MODE_ALIASES)


def parse_runtime_mode(value: Any) -> Optional[UCMRuntimeMode]:
    """Return the mode for ``value`` or ``None`` when it is not recognized.

    ``value`` is matched case-insensitively after stripping whitespace against
    :func:`runtime_mode_aliases`; canonical values are ``enabled`` and
    ``disabled``.
    """
    if isinstance(value, UCMRuntimeMode):
        return value
    if not isinstance(value, str):
        return None
    return _MODE_ALIASES.get(value.strip().lower())


def resolve_runtime_mode_setting(
    launch_config: Optional[dict[str, Any]],
) -> UCMRuntimeMode:
    """Resolve the single ``runtime_mode`` launch-config option.

    ``runtime_mode`` is the initial state of the scheduler-side switch; it is
    not a control-file fallback. When omitted, UCM starts enabled. Runtime
    changes made through the HTTP API are in-memory only and reset to this
    startup value when the engine restarts.
    """
    launch_config = launch_config or {}
    raw_mode = launch_config.get("runtime_mode")
    if raw_mode is None:
        return UCMRuntimeMode.ENABLED
    mode = parse_runtime_mode(raw_mode)
    if mode is None:
        raise ValueError(
            "Invalid 'runtime_mode' value "
            f"{raw_mode!r}; expected 'enabled' or 'disabled' "
            f"(accepted aliases: {', '.join(runtime_mode_aliases())})."
        )
    return mode
