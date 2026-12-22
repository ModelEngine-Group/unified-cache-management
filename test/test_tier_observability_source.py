import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TierObservabilitySourceTest(unittest.TestCase):
    def test_yuanrong_records_final_shard_sources(self):
        source = (REPO_ROOT / "ucm/store/yuanrongstore/cc/load_queue.cc").read_text(
            encoding="utf-8"
        )

        self.assertIn('"yuanrong_load_success_shards_total"', source)
        self.assertIn('"yuanrong_lookup_miss_posix_load_success_shards_total"', source)
        self.assertIn(
            '"yuanrong_load_fallback_posix_load_success_shards_total"', source
        )
        self.assertIn("RecoverySource::LOOKUP_MISS", source)
        self.assertIn("RecoverySource::LOAD_FALLBACK", source)
        self.assertIn("stats.yuanrongSuccess +=", source)
        self.assertIn("if (status.Success())", source)

    def test_cache_records_each_shard_without_tp_adjustment(self):
        source = (REPO_ROOT / "ucm/store/cache/v2/load_queue.h").read_text(
            encoding="utf-8"
        )

        source_assignment = (
            "shardTask.fromCache = handle.GetState() == SlotState::Ready;"
        )
        owner_branch = "if (handle.Owner() && !shardTask.fromCache)"
        self.assertLess(source.index(source_assignment), source.index(owner_branch))
        self.assertIn('"cache_load_shards_total"', source)
        self.assertIn('"cache_load_wait_shards_total"', source)
        self.assertIn("if (!shardTask.fromCache) { ++waitShardCount; }", source)
        self.assertIn('"cache_load_success_shards_total"', source)
        self.assertIn('"cache_posix_load_success_shards_total"', source)
        self.assertNotIn("tpSize", source)

    def test_cache_exports_per_worker_capacity_bytes(self):
        cache_config_source = (
            REPO_ROOT / "ucm/integration/vllm/cache_config.py"
        ).read_text(encoding="utf-8")
        connector_source = (
            REPO_ROOT / "ucm/integration/vllm/ucm_connector.py"
        ).read_text(encoding="utf-8")
        hma_source = (REPO_ROOT / "ucm/integration/vllm/hma_connector.py").read_text(
            encoding="utf-8"
        )
        hla_source = (REPO_ROOT / "ucm/integration/vllm/hla_connector.py").read_text(
            encoding="utf-8"
        )
        trans_source = (REPO_ROOT / "ucm/store/cache/v2/trans_manager.h").read_text(
            encoding="utf-8"
        )

        self.assertIn("def worker_cache_capacity_bytes(", cache_config_source)
        self.assertIn('"cache_store_capacity_bytes"', connector_source)
        self.assertIn("self._record_cache_capacity(", connector_source)
        self.assertIn("self._record_cache_capacity(label, config)", hma_source)
        self.assertIn('self._record_cache_capacity("KV", config)', hla_source)
        self.assertNotIn("cache_store_capacity_bytes", trans_source)

    def test_posix_gc_exports_logical_capacity(self):
        source = (REPO_ROOT / "ucm/store/posix/cc/shard_gc.cc").read_text(
            encoding="utf-8"
        )

        self.assertIn('"posix_store_used_bytes"', source)
        self.assertIn('"posix_store_capacity_bytes"', source)
        self.assertIn('"posix_store_usage_ratio"', source)
        self.assertIn("estimatedFiles", source)

    def test_yuanrong_resource_reporter_is_owned_by_yuanrong_store(self):
        connector_source = (
            REPO_ROOT / "ucm/integration/vllm/ucm_connector.py"
        ).read_text(encoding="utf-8")
        pipeline_source = (REPO_ROOT / "ucm/store/pipeline/connector.py").read_text(
            encoding="utf-8"
        )
        reporter_source = (
            REPO_ROOT / "ucm/store/yuanrongstore/resource_reporter.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn("yuanrong_resource", connector_source)
        self.assertEqual(
            pipeline_source.count("_stack_yuanrong_store(config, pipeline)"), 2
        )
        self.assertIn("ucm.store.yuanrongstore.resource_reporter", pipeline_source)
        self.assertIn("start_yuanrong_resource_reporter(config)", pipeline_source)
        self.assertIn('config.get("device_id", -1)', reporter_source)


if __name__ == "__main__":
    unittest.main()
