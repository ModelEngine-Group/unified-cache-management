"""CPU-only contract tests for the connector's vLLM group adapter."""

import ast
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
compat = runpy.run_path(str(ROOT / "ucm/integration/vllm/kv_cache_compat.py"))
adapt = compat["connector_cache_config"]


def connector_methods(module, names, **namespace):
    """Exercise production routing helpers without importing GPU dependencies."""
    path = ROOT / "ucm/integration/vllm" / (module + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    methods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            methods.append(node)
    source = ast.Module(body=methods, type_ignores=[])
    # Only the selected definitions from the repository's connector files.
    exec(
        "from __future__ import annotations\n" + ast.unparse(source), namespace
    )  # noqa: S102
    return NS(**namespace)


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

    def test_projected_empty_mamba_group_keeps_id_and_lite_block_size(self):
        hla = connector_methods(
            "hla_connector",
            {
                "state_group_ids",
                "group_state_flags",
                "is_mamba_align_kv_cache_spec",
                "block_size_from_kv_cache_spec",
                "supports_kv_cache_layout",
                "_compute_hla_block_data_size",
                "participates_in_prefix_caching",
            },
            UniformTypeKVCacheSpecs=compat["GroupSpec"],
            FullAttentionSpec=(),
            MambaSpec=self.layouts.MambaSpec,
            current_platform=NS(device_type="npu"),
            is_cuda_blnhc_layout=lambda _: False,
            is_npu_layer_major_blnhc=lambda _: False,
            _BLNHC_UNHASHED_ROLES=(),
            UCMHLALiteConnector=NS(is_glm53_flash_architecture=lambda _: False),
        )
        fa = self.group("FullAttentionManager")
        local = self.group("MambaManager", enable_prefix_caching=True)
        local.kv_cache_specs = {"m": self.layouts.MambaSpec()}
        remote = self.group("MambaManager", enable_prefix_caching=True)
        remote.kv_cache_specs = {}
        remote.block_size = 256
        cfg = adapt(NS(kv_cache_groups=[fa, local, remote]))
        self.assertTrue(hla.supports_kv_cache_layout(None, cfg))
        self.assertEqual(hla.state_group_ids(cfg), {1, 2})
        empty = cfg.kv_cache_groups[2].kv_cache_spec
        self.assertEqual(empty.kv_cache_specs, {})
        self.assertEqual(hla.block_size_from_kv_cache_spec(empty), 256)
        dcp = NS(parallel_config=NS(decode_context_parallel_size=2))
        self.assertEqual(hla.block_size_from_kv_cache_spec(empty, dcp), 256)
        fa.kv_cache_specs = {}
        fa.dcp_sharded = True
        projected = adapt(NS(kv_cache_groups=[fa])).kv_cache_groups[0]
        self.assertEqual(
            hla.block_size_from_kv_cache_spec(projected.kv_cache_spec, dcp), 256
        )
        hf = NS(
            num_full_attn_layers=1,
            num_linear_layers=2,
            head_dim=64,
            num_key_value_heads=1,
        )
        engine = NS(
            model_config=NS(hf_text_config=hf),
            parallel_config=NS(tensor_parallel_size=1),
            speculative_config=None,
        )
        self.assertEqual(
            hla._compute_hla_block_data_size(engine, cfg, False), 256 * 2 * 64 * 2
        )
        remote.manager_config.params.enable_prefix_caching = False
        self.assertTrue(remote.prefix_cacheable)
        cfg = adapt(NS(kv_cache_groups=[fa, remote]))
        self.assertEqual(hla.state_group_ids(cfg), set())
        self.assertFalse(
            hla.participates_in_prefix_caching(cfg.kv_cache_groups[1].kv_cache_spec)
        )

    def test_fawa_requires_deepseek_window_layout(self):
        hma = connector_methods(
            "hma_connector",
            {
                "can_handle_kv_cache_config",
                "can_handle_ascend_kv_cache_config",
                "_specs_for_group",
            },
        )
        cls = NS(_specs_for_group=hma._specs_for_group)
        cls.can_handle_ascend_kv_cache_config = lambda cfg: (
            hma.can_handle_ascend_kv_cache_config(cls, cfg)
        )
        legacy = NS(
            layer_names=["a"], kv_cache_spec=type("SlidingWindowMLASpec", (), {})()
        )
        self.assertTrue(
            hma.can_handle_kv_cache_config(cls, NS(kv_cache_groups=[legacy]))
        )
        for name in ("MLAAttentionSpec", "AscendMLAAttentionSpec"):
            layout = type(name, (self.layouts.MLAAttentionSpec,), {})
            for version in (None, "hy_v4_flash", "deepseek_v4", "deepseek_v41"):
                group = self.group(
                    "SlidingWindowManager", sliding_window=512, rebuilt_by_replay=False
                )
                group.layer_names = ["a"]
                group.kv_cache_specs["a"] = layout(model_version=version)
                cfg = adapt(NS(kv_cache_groups=[group]))
                expected = version in ("deepseek_v4", "deepseek_v41")
                self.assertEqual(hma.can_handle_kv_cache_config(cls, cfg), expected)
                self.assertEqual(
                    cls.can_handle_ascend_kv_cache_config(cfg),
                    expected and name.startswith("Ascend"),
                )
                # A stage with no local window layers must make the same routing
                # decision, without registering any remote layer for local IO.
                group.distinct_specs = tuple(group.kv_cache_specs.values())
                group.kv_cache_specs = {}
                group.layer_names = []
                projected = adapt(NS(kv_cache_groups=[group]))
                view = projected.kv_cache_groups[0]
                self.assertEqual(hma._specs_for_group(view), [])
                self.assertEqual(view.kv_cache_spec.sliding_window, 512)
                self.assertTrue(view.kv_cache_spec.is_window_mla)
                self.assertEqual(
                    hma.can_handle_kv_cache_config(cls, projected), expected
                )
                self.assertEqual(
                    cls.can_handle_ascend_kv_cache_config(projected),
                    expected and name.startswith("Ascend"),
                )

    def test_empty_transient_groups_retain_manager_policy(self):
        ring = self.group("CircularBufferManager")
        window = self.group(
            "SlidingWindowManager", sliding_window=128, rebuilt_by_replay=True
        )
        for group in (ring, window):
            group.kv_cache_specs = {}
            group.prefix_cacheable = False
        cfg = adapt(NS(kv_cache_groups=[ring, window]))
        circular, rebuilt = [g.kv_cache_spec for g in cfg.kv_cache_groups]
        self.assertTrue(circular.is_circular)
        self.assertTrue(rebuilt.rebuilt_by_replay)
        self.assertEqual(rebuilt.sliding_window, 128)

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
            self.assertTrue(state.prefix_cacheable)
            self.assertEqual(mamba.prefix_cacheable, enabled)
            self.assertEqual(
                cfg.kv_cache_groups[0].kv_cache_spec.prefix_cacheable, enabled
            )
            self.assertTrue(circular.is_circular)
            self.assertFalse(circular.prefix_cacheable)
