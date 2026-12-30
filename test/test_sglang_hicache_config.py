"""HiCache YAML configuration without SGLang or native UCM dependencies."""

import logging
import os
import re
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import Mock, patch

import yaml
from common.sglang_utils import load_source

config_module = load_source(
    "ucm/integration/sglang/ucm_connector.py",
    definitions={"_load_extra_config_from_yaml", "UnifiedCacheStoreConfig"},
    re=re,
    dataclass=dataclass,
    Path=Path,
    Any=Any,
    Dict=Dict,
    Optional=Optional,
    yaml=yaml,
    logger=logging.getLogger("test_hicache_config"),
    get_parallel=None,
    get_tensor_model_parallel_rank=lambda: 0,
    get_world_group=lambda: types.SimpleNamespace(local_rank=3),
)


class HiCacheConfigTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.connector = {
            "ucm_connector_name": "UcmPipelineStore",
            "ucm_connector_module_path": "custom.store",
            "ucm_connector_config": {
                "store_pipeline": "Posix",
                "storage_backends": "/cache-a:/cache-b",
                "io_direct": False,
                "posix_io_engine": "psync",
            },
        }

    def test_split_store_configs(self):
        config = config_module.UnifiedCacheStoreConfig(
            module_path="custom.store",
            name="UcmPipelineStore",
            config={"storage_backends": [str(self.root)], "posix_capacity_gb": 7},
            split_sizes=(2, 0, 1, 1),
        )
        stores = config.split_store_configs()
        self.assertEqual([s["posix_capacity_gb"] for s in stores], [3, 2, 2])
        self.assertEqual(
            [Path(s["storage_backends"][0]).name for s in stores],
            ["kv_split_0_2", "kv_split_2_1", "kv_split_3_1"],
        )
        self.assertTrue(all(s["io_direct"] is False for s in stores))
        self.assertNotIn("io_direct", config.config)

        config.config.update(posix_capacity_gb=6, io_direct=True)
        stores = config.split_store_configs()
        self.assertEqual([s["posix_capacity_gb"] for s in stores], [3, 2, 1])
        self.assertTrue(all(s["io_direct"] for s in stores))

    def write_yaml(self, document, name="ucm_config.yaml"):
        path = self.root / name
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        return str(path)

    def load(self, extra=None, *, logical=False, dp_rank=0):
        storage_config = types.SimpleNamespace(
            extra_config=extra, is_mla_model=True, tp_rank=0, dp_rank=dp_rank
        )
        host_pool = types.SimpleNamespace(
            kv_buffer=None if logical else object(),
            page_size=4,
            get_size_per_token=lambda: 16,
        )
        return config_module.UnifiedCacheStoreConfig.load_from_config(
            storage_config, host_pool
        )

    def test_gc_owner(self):
        extra = {"kv_connector_extra_config": self.connector}
        cfg = self.connector["ucm_connector_config"]
        cfg["posix_capacity_gb"] = 8
        for tp, dp in ((0, 0), (1, 0), (0, 1)):
            with self.subTest(tp=tp, dp=dp):
                with patch.object(
                    config_module, "get_tensor_model_parallel_rank", return_value=tp
                ):
                    config = self.load(extra, dp_rank=dp)
                config.config["storage_backends"] = [str(self.root)]
                config.split_sizes = (1, 1)
                for store in config.split_store_configs():
                    self.assertIs(store["posix_gc_enable"], tp == dp == 0)
                    self.assertIs(store["posix_hotness_enable"], tp == dp == 0)

        cfg["posix_gc_enable"] = False
        self.assertFalse(self.load(extra).config["posix_gc_enable"])
        cfg["posix_gc_enable"] = "false"
        with self.assertRaisesRegex(ValueError, "posix_gc_enable"):
            self.load(extra)

    def test_runtime_ranks_override_hicache_local_ranks_for_gc(self):
        extra = {"kv_connector_extra_config": self.connector}
        with patch.object(config_module, "get_parallel") as parallel:
            for tp, dp in ((0, None), (0, 0), (1, None), (0, 1)):
                with self.subTest(tp=tp, dp=dp):
                    parallel.return_value = types.SimpleNamespace(
                        tp_rank=tp, dp_rank=dp
                    )
                    store = self.load(extra).config
                    self.assertIs(store["posix_gc_enable"], tp == 0 and not dp)
                    self.assertFalse(store["posix_hotness_enable"])

    def test_yaml_file_preserves_hicache_sizing(self):
        self.connector["ucm_connector_config"]["enable_metrics"] = True
        launch = {
            "enable_metrics": False,
            "metrics_config_path": "/metrics.yaml",
            "ucm_connectors": [self.connector],
        }
        path = self.write_yaml(launch)
        config = self.load({"kv_connector_extra_config": {"UCM_CONFIG_FILE": path}})
        self.assertEqual(config.launch_config, launch)
        self.assertEqual(config.name, "UcmPipelineStore")
        self.assertEqual(config.module_path, "custom.store")
        self.assertEqual(config.config["storage_backends"], ["/cache-a", "/cache-b"])
        self.assertEqual(config.config["posix_io_engine"], "psync")
        self.assertIs(config.config["io_direct"], False)
        self.assertEqual(config.config["store_pipeline"], "Posix")
        self.assertEqual(config.config["device_id"], 3)
        for key in ("tensor_size", "shard_size", "block_size"):
            self.assertEqual(config.config[key], 64)

    def store_with_metrics(self, counters=()):
        """Load UnifiedCacheStore with its metrics and connector peers faked."""

        class Storage:
            def register_mem_pool_host(self, pool):
                self.mem_pool_host = pool

        self.logger = Mock(config={"counter": [{"name": name} for name in counters]})
        self.create_logger = Mock(return_value=self.logger)
        self.shutdown = Mock()
        self.enable_prefetch_wait = Mock()
        self.record = Mock()
        return load_source(
            "ucm/integration/sglang/unifiedcache_store.py",
            definitions={"UnifiedCacheStore"},
            HiCacheStorage=Storage,
            HostKVCache=Storage,
            UnifiedCacheStoreConfig=Mock(),
            SglangUcmConnector=Mock(),
            create_metrics_logger=self.create_logger,
            shutdown_metrics_logger=self.shutdown,
            enable_hicache_prefetch_wait_metrics=self.enable_prefetch_wait,
            record_metrics=self.record,
            get_model=Mock(return_value=types.SimpleNamespace(model_path="model")),
            _record_interface_duration=lambda fn: fn,
        )

    def test_metrics_register_before_store_construction(self):
        events = []
        launch = {"enable_metrics": True, "metrics_config_path": "/metrics.yaml"}
        store_config = types.SimpleNamespace(
            name="UcmPipelineStore",
            module_path=None,
            config={"store_pipeline": "Cache|Posix"},
            launch_config=launch,
        )
        connector = types.SimpleNamespace(store=object())

        def build_store(config, pool, resolved):
            self.assertIs(resolved, store_config)
            events.append("store")
            return connector

        module = self.store_with_metrics(
            counters=(
                "hicache_load_requests_total",
                "hicache_dump_requests_total",
                "hicache_interface_batch_get_v1_duration_ms",
            )
        )
        module.UnifiedCacheStoreConfig.load_from_config.return_value = store_config
        module.SglangUcmConnector.from_hicache.side_effect = build_store
        self.create_logger.side_effect = lambda **kwargs: (
            events.append("logger") or self.logger
        )
        storage_config = types.SimpleNamespace(
            enable_storage_metrics=True, tp_rank=1, pp_rank=0, dp_rank=2
        )
        for module_path, pipeline in ((None, "Cache|Posix"), ("custom.store", None)):
            with self.subTest(module_path=module_path):
                store_config.module_path = module_path
                events.clear()
                self.enable_prefetch_wait.reset_mock()
                self.record.reset_mock()
                backend = module.UnifiedCacheStore(storage_config)
                backend.register_mem_pool_host(
                    types.SimpleNamespace(layout="page_first")
                )
                # The Store may register UCM metrics itself, so the logger comes first.
                self.assertEqual(events, ["logger", "store"])
                self.assertEqual(
                    self.create_logger.call_args.kwargs,
                    {
                        "enabled": True,
                        "integration": "hicache",
                        "store_pipeline": pipeline,
                        "model_name": "model",
                        "rank_labels": {"tp_rank": 1, "pp_rank": 0, "dp_rank": 2},
                        "launch_config": launch,
                    },
                )
                self.enable_prefetch_wait.assert_called_once_with(self.logger)
                self.record.assert_called_once_with(
                    {"hicache_load_requests_total": 0, "hicache_dump_requests_total": 0}
                )
                self.assertTrue(connector.metrics_enabled)
                self.assertIs(backend.store, connector.store)
                self.assertIs(backend._metrics_logger, self.logger)
        # Disabled metrics leave the Store free of metrics hooks.
        for storage_metrics, logger in ((True, None), (False, self.logger)):
            with self.subTest(enable_storage_metrics=storage_metrics, logger=logger):
                self.create_logger.side_effect = None
                self.create_logger.return_value = logger
                self.enable_prefetch_wait.reset_mock()
                self.record.reset_mock()
                storage_config.enable_storage_metrics = storage_metrics
                backend = module.UnifiedCacheStore(storage_config)
                backend.register_mem_pool_host(
                    types.SimpleNamespace(layout="page_first")
                )
                self.assertFalse(connector.metrics_enabled)
                self.assertFalse(backend._metrics_enabled)
                self.enable_prefetch_wait.assert_not_called()
                self.record.assert_not_called()
                self.assertIs(backend.store, connector.store)
        self.shutdown.assert_not_called()

    def test_failed_store_creation_releases_metrics_logger(self):
        launch = {"enable_metrics": True, "metrics_config_path": "/metrics.yaml"}
        store_config = Mock(name="store_config", launch_config=launch)

        def fail_store(config, pool, resolved):
            self.assertIs(resolved, store_config)
            self.assertEqual(
                self.create_logger.call_args.kwargs["launch_config"], launch
            )
            raise RuntimeError("Store failed")

        module = self.store_with_metrics()
        module.UnifiedCacheStoreConfig.load_from_config.return_value = store_config
        module.SglangUcmConnector.from_hicache.side_effect = fail_store
        backend = module.UnifiedCacheStore(
            types.SimpleNamespace(enable_storage_metrics=True, tp_rank=1, pp_rank=0)
        )
        with self.assertRaisesRegex(RuntimeError, "Store failed"):
            backend.register_mem_pool_host(types.SimpleNamespace(layout="page_first"))
        self.shutdown.assert_called_once_with(self.logger)
        self.assertIsNone(backend.connector)
        self.assertIsNone(backend._metrics_logger)
        self.assertFalse(backend._metrics_enabled)

        module.SglangUcmConnector.from_hicache.reset_mock()
        self.create_logger.side_effect = ValueError("invalid metrics config")
        with self.assertRaisesRegex(ValueError, "invalid metrics config"):
            backend.register_mem_pool_host(types.SimpleNamespace(layout="page_first"))
        module.SglangUcmConnector.from_hicache.assert_not_called()

    def test_yaml_file_takes_precedence_over_inline_config(self):
        path = self.write_yaml({"ucm_connectors": [self.connector]})
        config = self.load(
            {
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": path,
                    "ucm_connectors": [],
                }
            }
        )
        self.assertEqual(config.name, "UcmPipelineStore")

    def test_inline_connector_list(self):
        config = self.load(
            {"kv_connector_extra_config": {"ucm_connectors": [self.connector]}}
        )
        self.assertEqual(config.name, "UcmPipelineStore")
        self.assertEqual(config.config["store_pipeline"], "Posix")
        self.assertEqual(config.config["posix_io_engine"], "psync")
        self.assertIs(config.config["io_direct"], False)

    def test_omitted_pipeline_defaults_to_posix(self):
        del self.connector["ucm_connector_config"]["store_pipeline"]
        with self.assertNoLogs(config_module.logger, level="WARNING"):
            config = self.load({"kv_connector_extra_config": self.connector})
        self.assertEqual(config.config["store_pipeline"], "Posix")
        self.assertNotIn("store_pipeline", self.connector["ucm_connector_config"])

    def test_non_posix_pipeline_is_preserved_with_warning_for_json_and_yaml(self):
        for pipeline in ("Cache|Posix", "Cache", "", None):
            with self.subTest(pipeline=pipeline):
                self.connector["ucm_connector_config"]["store_pipeline"] = pipeline
                document = {"ucm_connectors": [self.connector]}
                path = self.write_yaml(document)
                for extra in (document, {"UCM_CONFIG_FILE": path}):
                    with self.assertLogs(config_module.logger, level="WARNING") as logs:
                        config = self.load({"kv_connector_extra_config": extra})
                    self.assertEqual(config.config["store_pipeline"], pipeline)
                    self.assertIn("startup to fail", logs.output[0])

    def test_legacy_inline_config_remains_supported(self):
        config = self.load({"kv_connector_extra_config": self.connector})
        self.assertEqual(config.name, "UcmPipelineStore")

    def test_legacy_yaml_and_logical_pool_remain_supported(self):
        path = self.write_yaml({"kv_connector_extra_config": self.connector})
        config = self.load(
            {"kv_connector_extra_config": {"UCM_CONFIG_FILE": path}}, logical=True
        )
        self.assertEqual(config.name, "UcmPipelineStore")
        self.assertEqual(config.config["tensor_size"], 0)
        self.assertEqual(config.config["block_size"], 0)

    def test_invalid_legacy_yaml_wrapper_reports_mapping_error(self):
        for value in (None, "invalid", [], 1, False):
            with self.subTest(value=value):
                path = self.write_yaml({"kv_connector_extra_config": value})
                with self.assertRaisesRegex(
                    ValueError,
                    "kv_connector_extra_config in UCM YAML must be a mapping",
                ):
                    self.load({"kv_connector_extra_config": {"UCM_CONFIG_FILE": path}})

    def test_rejects_ambiguous_or_invalid_connector_entries(self):
        for connectors in ([], [self.connector, self.connector], {}, ["invalid"]):
            with self.subTest(connectors=connectors):
                path = self.write_yaml({"ucm_connectors": connectors})
                for config in (
                    {"UCM_CONFIG_FILE": path},
                    {"ucm_connectors": connectors},
                ):
                    with self.assertRaises(ValueError):
                        self.load({"kv_connector_extra_config": config})

    def test_environment_and_top_level_config_file_are_not_used(self):
        path = self.write_yaml({"ucm_connectors": [self.connector]})
        os.environ["UNIFIEDCACHE_CONFIG_FILE"] = path
        for extra in (None, {"UCM_CONFIG_FILE": path}):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, "kv_connector_extra_config"):
                    self.load(extra)

    def test_missing_file_reports_the_path(self):
        path = str(self.root / "missing.yaml")
        with self.assertRaises(FileNotFoundError) as error:
            self.load({"kv_connector_extra_config": {"UCM_CONFIG_FILE": path}})
        self.assertEqual(error.exception.filename, path)


if __name__ == "__main__":
    unittest.main()
