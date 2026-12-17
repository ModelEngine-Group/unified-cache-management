"""CPU-only contract tests for the connector's vLLM group adapter."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
compat = runpy.run_path(str(ROOT / "ucm/integration/vllm/kv_cache_compat.py"))
adapt = compat["connector_cache_config"]


class TestCacheConfig(unittest.TestCase):
    def setUp(self):
        self.managers = NS(
            **{
                name: type(name, (), {})
                for name in (
                    "FullAttentionManager",
                    "SlidingWindowManager",
                    "MambaManager",
                    "CircularBufferManager",
                )
            }
        )
        self.layouts = NS(
            MLAAttentionSpec=type("MLAAttentionSpec", (NS,), {}),
            MambaSpec=type("MambaSpec", (NS,), {}),
        )
        modules = patch.dict(
            sys.modules,
            {
                "vllm.v1.core.single_type_kv_cache_manager": self.managers,
                "vllm.v1.kv_cache_interface": self.layouts,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

    def group(self, policy, **params):
        return NS(
            manager_cls=getattr(self.managers, policy),
            manager_config=NS(params=NS(**params)),
            kv_cache_specs={"a": self.layouts.MLAAttentionSpec(block_size=128)},
            block_size=128,
            prefix_cacheable=True,
            prefix_replay_tokens=0,
            enable_kv_transfer=True,
        )

    def test_legacy_identity(self):
        cfg = NS(kv_cache_groups=[NS(kv_cache_spec=NS(block_size=16))])
        self.assertIs(adapt(cfg), cfg)
        self.assertIsNone(adapt(None))

    def test_per_layer_geometry_and_original_group_ids(self):
        fa = self.group("FullAttentionManager")
        fa.kv_cache_specs["a"].num_states = 32
        fa.kv_cache_specs["b"] = self.layouts.MLAAttentionSpec(num_states=16)
        swa = self.group(
            "SlidingWindowManager", sliding_window=128, rebuilt_by_replay=False
        )
        swa.prefix_cacheable = False
        swa.prefix_replay_tokens = 128
        cfg = NS(kv_cache_groups=[fa, swa])
        result = adapt(cfg)
        self.assertIs(adapt(result), result)
        self.assertFalse(hasattr(fa, "kv_cache_spec"))
        full, window = [g.kv_cache_spec for g in result.kv_cache_groups]
        self.assertTrue(full.kv_cache_specs["a"].is_full_attention)
        self.assertEqual([s.num_states for s in full.kv_cache_specs.values()], [32, 16])
        self.assertEqual(full.block_size, 128)
        layer = window.kv_cache_specs["a"]
        self.assertTrue(layer.is_window_mla)
        self.assertEqual(layer.sliding_window, 128)
        self.assertFalse(layer.prefix_cacheable)
        self.assertEqual(window.prefix_replay_tokens, 128)

    def test_rebuilt_window_and_exported_layout(self):
        group = self.group(
            "SlidingWindowManager", sliding_window=128, rebuilt_by_replay=True
        )
        group.prefix_cacheable = False
        cfg = adapt(NS(kv_cache_groups=[group]))
        layer = cfg.kv_cache_groups[0].kv_cache_spec.kv_cache_specs["a"]
        self.assertTrue(layer.rebuilt_by_replay)
        metadata = runpy.run_path(
            str(ROOT / "ucm/integration/vllm/kv_cache_metadata.py")
        )
        fields = metadata["_spec_metadata"](layer)
        self.assertTrue(fields["type"].endswith(".MLAAttentionSpec"))
        self.assertFalse(fields["prefix_cacheable"])
        self.assertEqual(fields["prefix_replay_tokens"], 0)
        self.assertEqual(fields["sliding_window"], 128)

    def test_state_and_ring_groups(self):
        ring = self.group("CircularBufferManager")
        ring.prefix_cacheable = False
        for enabled in (False, True):
            state = self.group("MambaManager", enable_prefix_caching=enabled)
            state.kv_cache_specs["a"] = self.layouts.MambaSpec()
            cfg = adapt(NS(kv_cache_groups=[state, ring]))
            mamba, circular = [
                g.kv_cache_spec.kv_cache_specs["a"] for g in cfg.kv_cache_groups
            ]
            self.assertEqual(mamba.is_mamba_align, enabled)
            self.assertTrue(circular.is_circular)
            self.assertFalse(circular.prefix_cacheable)
