# SPDX-License-Identifier: MIT
"""Package entry: run a YAML case spec."""

from __future__ import annotations

import sys

from .run import main

if __name__ == "__main__":
    raise SystemExit(main())
