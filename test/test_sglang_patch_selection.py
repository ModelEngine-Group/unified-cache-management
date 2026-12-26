"""Version and opt-in behavior without an installed SGLang package."""

import importlib
import importlib.abc
import importlib.metadata
import logging
import os
import sys
import threading
import types
import unittest
from concurrent.futures import Future
from copy import deepcopy
from unittest.mock import Mock, patch

from common.sglang_utils import load_source

patch_module = load_source(
    "ucm/integration/sglang/patch/apply_patch.py",
    importlib=importlib,
    os=os,
    init_logger=lambda name: logging.getLogger(name),
    install_cache_match_logging=Mock(),
    install_hicache_logging=Mock(),
)
boot_module = load_source(
    "ucm/integration/sglang/patch/boot_patch.py", importlib=importlib, sys=sys
)


class PatchSelectionTest(unittest.TestCase):
    def setUp(self):
        patch_module.install_cache_match_logging.reset_mock()
        patch_module.install_hicache_logging.reset_mock()
        self.env = patch.dict(os.environ, {"ENABLE_UCM_PATCH": "1"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_compatibility_counter_waits_for_layer_completion(self):
        counter_cls = load_source(
            "ucm/integration/sglang/patch/v0520/layerwise_load_counter.py",
            Future=Future,
        ).LayerWiseLoadCounter
        counter = counter_cls(2)
        index = counter.update_producer()
        counter.set_consumer(index)
        finished = threading.Event()

        def consume():
            counter.wait_until(0)
            finished.set()

        thread = threading.Thread(target=consume)
        thread.start()
        try:
            self.assertFalse(finished.wait(0.02))
            counter.complete(index, 0)
            self.assertTrue(finished.wait(2))
        finally:
            counter.complete(index, 0)
            thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_release_suffixes_select_the_base_patch(self):
        for version, expected in (
            ("0.5.20", "v0520"),
            ("0.5.21", "v0521"),
            ("0.5.22+build", "v0521"),
            ("0.5.21rc1", "v0521"),
            ("0.5.21.post1", "v0521"),
            (" 0.5.22rc1+build ", "v0521"),
            ("0.5.20.post1+build", "v0520"),
            ("0.5.19.post1", None),
            ("0.5.18", None),
        ):
            with self.subTest(version=version):
                self.assertEqual(patch_module.patch_package_for(version), expected)

    def test_disabled_hook_does_not_probe_framework(self):
        os.environ["ENABLE_UCM_PATCH"] = "0"
        with patch.object(importlib.metadata, "version") as version:
            patch_module.apply_all_patches()
        version.assert_not_called()
        patch_module.install_hicache_logging.assert_not_called()
        patch_module.install_cache_match_logging.assert_not_called()

    def test_unsupported_version_does_not_break_import(self):
        for version in ("0.5.18", "0.5.19.post1", "0.5.99rc1"):
            with (
                self.subTest(version=version),
                patch.object(importlib.metadata, "version", return_value=version),
                patch.object(
                    patch_module, "_has_native_external_linker", return_value=False
                ),
                patch.object(importlib, "import_module") as importer,
                self.assertLogs(patch_module.logger, level="WARNING"),
                patch.dict(
                    sys.modules,
                    {"ucm.integration.sglang.patch.apply_patch": patch_module},
                ),
            ):
                patch_module.install_hicache_logging.reset_mock()
                framework = types.SimpleNamespace()
                loader = Mock()
                loader.exec_module.side_effect = lambda module: setattr(
                    module, "existing_backend", True
                )
                boot_module._SGLangPatchLoader(loader).exec_module(framework)
                self.assertTrue(framework.existing_backend)
                patch_module.install_hicache_logging.assert_called_once_with(version)
                importer.assert_not_called()
                patch_module.install_cache_match_logging.assert_not_called()

    def test_supported_patch_runs(self):
        for version, package in (
            ("0.5.20", "v0520"),
            ("0.5.21", "v0521"),
            ("0.5.22", "v0521"),
            ("0.5.21rc1", "v0521"),
            ("0.5.21.post1+build", "v0521"),
        ):
            with (
                self.subTest(version=version),
                patch.object(importlib.metadata, "version", return_value=version),
                patch.object(
                    patch_module, "_has_native_external_linker", return_value=False
                ),
                patch.object(
                    importlib,
                    "import_module",
                    return_value=types.SimpleNamespace(apply=Mock()),
                ) as importer,
            ):
                patch_module.install_cache_match_logging.reset_mock()
                patch_module.install_hicache_logging.reset_mock()
                importer.return_value.apply.side_effect = (
                    lambda: patch_module.install_cache_match_logging.assert_not_called()
                )
                patch_module.apply_all_patches()
                importer.assert_called_once_with(
                    f"ucm.integration.sglang.patch.{package}"
                )
                importer.return_value.apply.assert_called_once_with()
                patch_module.install_hicache_logging.assert_called_once_with(version)
                patch_module.install_cache_match_logging.assert_called_once_with()

    def test_native_support_installs_logging_without_compatibility_patch(self):
        with (
            patch.object(importlib.metadata, "version", return_value="0.5.99"),
            patch.object(
                patch_module, "_has_native_external_linker", return_value=True
            ),
            patch.object(importlib, "import_module") as importer,
        ):
            patch_module.apply_all_patches()
            importer.assert_not_called()
            patch_module.install_hicache_logging.assert_called_once_with("0.5.99")
            patch_module.install_cache_match_logging.assert_called_once_with()

    def test_hicache_logging_failure_does_not_break_import(self):
        with (
            patch.object(importlib.metadata, "version", return_value="1.0.0"),
            patch.object(
                patch_module, "_has_native_external_linker", return_value=True
            ),
            patch.object(
                patch_module,
                "install_hicache_logging",
                side_effect=RuntimeError("logging installation failed"),
            ),
            patch.dict(
                sys.modules, {"ucm.integration.sglang.patch.apply_patch": patch_module}
            ),
            self.assertLogs(patch_module.logger, level="ERROR") as logs,
        ):
            loader = Mock()
            boot_module._SGLangPatchLoader(loader).exec_module(
                types.ModuleType("sglang")
            )
            loader.exec_module.assert_called_once()
            patch_module.install_cache_match_logging.assert_called_once()
        self.assertEqual(len(logs.records), 1)
        self.assertIsNotNone(logs.records[0].exc_info)
        self.assertIn("continuing", logs.output[0])

    def test_supported_patch_failure_is_not_hidden(self):
        with (
            patch.object(importlib.metadata, "version", return_value="0.5.22"),
            patch.object(
                patch_module, "_has_native_external_linker", return_value=False
            ),
            patch.object(
                importlib, "import_module", side_effect=ValueError("API drift")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to apply"):
                patch_module.apply_all_patches()
            patch_module.install_cache_match_logging.assert_not_called()

    def test_explicit_version_pin_still_fails(self):
        os.environ["UCM_SGLANG_VERSION"] = "0.5.22"
        with patch.object(importlib.metadata, "version", return_value="0.5.21"):
            with self.assertRaisesRegex(RuntimeError, "version mismatch"):
                patch_module.apply_all_patches()

    def test_missing_distribution_skips_patch(self):
        with (
            patch.object(
                importlib.metadata,
                "version",
                side_effect=importlib.metadata.PackageNotFoundError,
            ),
            self.assertLogs(patch_module.logger, level="WARNING"),
        ):
            patch_module.apply_all_patches()

    def test_layerwise_linker_config_is_forwarded_to_server_args(self):
        linker_config = load_source(
            "ucm/integration/sglang/patch/v0520/linker_config.py"
        )
        args_patch = load_source(
            "ucm/integration/sglang/patch/v0520/server_args_patch.py",
            UnifiedCacheLinkerConfig=linker_config.UnifiedCacheLinkerConfig,
            deepcopy=deepcopy,
        )

        class ServerArgs:
            @classmethod
            def from_cli_args(cls, args):
                return cls()

        server_args_module = types.SimpleNamespace(
            ServerArgs=ServerArgs, add_cli_args_from_dataclass=Mock(_ucm_patched=False)
        )
        config = {
            "linker": "UcmLayerWiseLinker",
            "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
        }
        cli = types.SimpleNamespace(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="dynamic",
            unified_cache_external_linker_config=config,
        )
        with patch.dict(
            sys.modules,
            {"sglang.srt": types.SimpleNamespace(server_args=server_args_module)},
        ):
            args_patch.apply()
            args = ServerArgs.from_cli_args(cli)
            self.assertEqual(args._ucm_linker_config, config)


if __name__ == "__main__":
    unittest.main()
