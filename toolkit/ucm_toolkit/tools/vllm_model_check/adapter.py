# SPDX-License-Identifier: MIT
"""Toolkit entry point for the MRV2 parallel model-check."""

from __future__ import annotations

import argparse
import importlib.util
import sys

from ...registry import ToolAdapter
from ...runner import run_command


class VllmModelCheckTool(ToolAdapter):
    name = "vllm-model-check"
    aliases = ("vllm_model_check",)
    description = (
        "Check MRV2 parallel KV layout and UCM cache roundtrips on CPU, Ascend or CUDA."
    )

    def run(self, tool_args: list[str]) -> int:
        return run_command([sys.executable, "-m", f"{__package__}.run", *tool_args])

    def doctor(self, args: argparse.Namespace | None = None) -> int:
        missing = [
            module
            for module in ("torch", "vllm", "ucm")
            if importlib.util.find_spec(module) is None
        ]
        if missing:
            print(f"{self.name}: missing Python modules: {', '.join(missing)}")
            return 1
        print(f"{self.name}: found PyTorch, vLLM and UCM Python modules")
        return 0
