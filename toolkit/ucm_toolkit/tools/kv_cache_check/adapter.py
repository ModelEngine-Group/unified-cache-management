"""Toolkit entry point for the offline KV cache checker."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from ...registry import ToolAdapter

INSTALL_NUMPY = (
    'Install the checker dependency with pip install "ucm-toolkit[kv-cache-check]".'
)


class KVCacheCheckTool(ToolAdapter):
    name = "kv-cache-check"
    description = "Check completed Posix KV cache blocks for NaN, Inf and all-zero data"

    def add_run_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--metadata", type=Path, required=True, help="Metadata JSON"
        )
        parser.add_argument(
            "--jobs",
            type=int,
            default=4,
            help="Number of files inspected concurrently (default: 4).",
        )
        parser.add_argument(
            "files",
            nargs="+",
            type=Path,
            help="Posix backend roots, data shards or completed block files.",
        )

    def run(self, tool_args: list[str]) -> int:
        parser = argparse.ArgumentParser(
            prog="ucm-toolkit run kv-cache-check", description=self.description
        )
        self.add_run_args(parser)
        try:
            args = parser.parse_args(tool_args)
            if args.jobs < 1:
                parser.error("--jobs must be >= 1")
            if find_spec("numpy") is None:
                parser.error(INSTALL_NUMPY)
        except SystemExit as error:
            return int(error.code)

        from .checker import scan

        return scan(args.metadata, args.files, args.jobs)

    def doctor(self, args: argparse.Namespace = None) -> int:
        if find_spec("numpy") is None:
            print(f"{self.name}: {INSTALL_NUMPY}")
            return 1
        print(f"{self.name}: NumPy is available")
        return 0
