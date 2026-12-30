"""Version and opt-in behavior without an installed SGLang package."""

import argparse
import importlib
import importlib.abc
import importlib.metadata
import inspect
import logging
import os
import sys
import threading
import types
import unittest
from concurrent.futures import Future
from copy import deepcopy
from unittest.mock import Mock, call, patch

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


def prefetch_hooks(**extra):
    return types.SimpleNamespace(
        linker_prefetch_patch=Mock(),
        **extra,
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

    def test_pd_and_prefetch_are_independent_on_shared_releases(self):
        patches = Mock()
        entry = load_source(
            "ucm/integration/sglang/patch/v0521/__init__.py",
            importlib=importlib,
            inspect=inspect,
            os=os,
            patch_package_for=patch_module.patch_package_for,
            server_args_patch=patches.server_args,
            linker_config=patches.config,
            registry_patch=patches.registry,
        )
        entry.__package__ = "_test_pd_switches"
        ns = types.SimpleNamespace
        registry = ns(create_unified_radix_cache=lambda ctx, cache_class: None)
        for version in ("0.5.21", "0.5.22"):
            for pd in (False, True):
                hooks = prefetch_hooks(pd_backend_patch=Mock())
                stubs = {
                    entry.__package__: hooks,
                    "sglang.srt": ns(server_args=Mock()),
                    "sglang.srt.mem_cache": ns(registry=registry),
                    "sglang.srt.mem_cache.unified_cache": ns(
                        unified_cache_linker=Mock()
                    ),
                }
                with (
                    self.subTest(version=version, pd=pd),
                    patch.dict(os.environ, ENABLE_UCM_PD_PATCH=str(int(pd))),
                    patch.dict(sys.modules, stubs),
                    patch.object(importlib.metadata, "version", return_value=version),
                ):
                    patches.reset_mock()
                    entry.apply()
                    self.assertEqual(
                        patches.mock_calls,
                        [
                            call.server_args.apply(),
                            call.config.apply(),
                            call.registry.apply(),
                        ],
                    )
                    if pd:
                        hooks.pd_backend_patch.apply.assert_called_once_with()
                    else:
                        hooks.pd_backend_patch.apply.assert_not_called()
                    hooks.linker_prefetch_patch.apply.assert_not_called()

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

    def test_prefill_prefetch_with_layerwise_put(self):
        ns = types.SimpleNamespace
        entry = load_source("ucm/integration/sglang/patch/v0521/registry_patch.py")
        entry.__package__ = "_test_prefill_registry"
        registry = ns(create_unified_radix_cache=lambda ctx: None)
        disagg = ns(disaggregation_decode_retraction_backup=None)
        memory = ns(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="dynamic",
        )
        ctx = ns(
            enable_hierarchical_cache=False,
            is_hybrid_swa=False,
            is_hybrid_ssm=False,
            tp_worker=Mock(),
            params=Mock(req_to_token_pool=ns()),
            server_args=ns(),
        )
        hooks = prefetch_hooks(prefill_linker_prefetch_patch=Mock())
        common = hooks.linker_prefetch_patch.apply
        prefill = hooks.prefill_linker_prefetch_patch.apply

        class LayerWise:
            pass

        linker = LayerWise()
        poll_put = Mock()
        cache = Mock(components={"full": object()})

        def install_put(cache, worker, linker):
            cache.check_hicache_events = poll_put

        modules = {
            entry.__package__: hooks,
            "sglang.srt.mem_cache": ns(registry=registry),
            "sglang.srt.runtime_context": ns(
                get_memory=lambda: memory, get_disagg=lambda: disagg
            ),
            "sglang.srt.hardware_backend.mlx.runtime": ns(use_mlx=lambda: False),
            "sglang.srt.mem_cache.unified_cache.components": ns(
                ComponentType=ns(FULL="full")
            ),
            "sglang.srt.mem_cache.unified_radix_cache": ns(
                UnifiedRadixCache=lambda params: cache
            ),
            "ucm.integration.sglang.patch.v0520": ns(
                layerwise_put_patch=ns(apply=install_put)
            ),
            "ucm.integration.sglang.patch.v0520.linker_factory": ns(
                create_dynamic_linker=Mock(return_value=linker)
            ),
            "ucm.integration.sglang.ucm_direct_linker": ns(
                UcmLayerWiseLinker=LayerWise
            ),
        }
        with patch.dict(sys.modules, modules):
            entry.apply()
            create = registry.create_unified_radix_cache
            args = ctx.server_args
            disagg.disaggregation_mode = "prefill"
            original_match = cache.linker.match
            create(ctx)
            self.assertIs(cache.linker.match, original_match)
            common.assert_not_called()
            prefill.assert_not_called()
            cache.check_hicache_events()
            poll_put.assert_called_once()
            cache.linker.check_prefetch_events.assert_not_called()

            args._ucm_linker_load_options = ("prefetch", "best_effort")
            create(ctx)
            common.assert_called_once_with()
            prefill.assert_called_once_with(cache, linker)
            self.assertEqual(linker.prefetch_policy, "best_effort")
            cache.check_hicache_events()
            self.assertEqual(poll_put.call_count, 2)
            cache.linker.check_prefetch_events.assert_called_once()

            disagg.disaggregation_mode = "decode"
            prefill.reset_mock()
            common.reset_mock()
            create(ctx)
            prefill.assert_not_called()
            common.assert_not_called()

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
            config["load_mode"] = "prefetch"
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                ServerArgs.from_cli_args(cli)
            del config["load_mode"]
            prefetch = load_source(
                "ucm/integration/sglang/patch/v0521/linker_config.py"
            )
            prefetch.apply()
            prefetch.apply()
            parser = argparse.ArgumentParser()
            parser.add_argument("--unified-cache-external-linker-backend")
            server_args_module.add_cli_args_from_dataclass(parser, ServerArgs)
            self.assertIn("prefetch_policy", parser.format_help())
            self.assertNotIn("--linker-load-mode", parser._option_string_actions)
            args = ServerArgs.from_cli_args(cli)
            self.assertEqual(args._ucm_linker_config, config)
            self.assertEqual(args._ucm_linker_load_options, ("layer_wise", "timeout"))
            for key in ("load_mode", "prefetch_policy"):
                config[key] = "invalid"
                with self.assertRaisesRegex(ValueError, key):
                    ServerArgs.from_cli_args(cli)
                del config[key]
            config["linker_extra_config"] = {"backend": 1}
            backend = deepcopy(config)
            config.update(load_mode="prefetch", prefetch_policy="wait_complete")
            args = ServerArgs.from_cli_args(cli)
            self.assertEqual(args._ucm_linker_config, backend)
            self.assertEqual(
                args._ucm_linker_load_options, ("prefetch", "wait_complete")
            )
            self.assertIs(cli.unified_cache_external_linker_config, config)
            factory = load_source(
                "ucm/integration/sglang/patch/v0520/linker_factory.py",
                UnifiedCacheLinkerConfig=linker_config.UnifiedCacheLinkerConfig,
                importlib=importlib,
                inspect=inspect,
                deepcopy=deepcopy,
            )

            class Linker:
                def __init__(self, *args, extra_config, **kwargs):
                    self.extra_config = extra_config

            with patch.dict(
                sys.modules,
                {
                    config["linker_module_path"]: types.SimpleNamespace(
                        UcmLayerWiseLinker=Linker
                    ),
                    "sglang.srt.mem_cache.unified_cache.unified_cache_linker": types.SimpleNamespace(
                        UnifiedCacheLinker=object
                    ),
                },
            ):
                linker = factory.create_dynamic_linker(args, None, components=set())
            self.assertEqual(linker.extra_config, {"backend": 1})


if __name__ == "__main__":
    unittest.main()
