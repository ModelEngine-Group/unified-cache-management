"""Exercise Python preparation without SGLang, torch or native UCM libraries."""

import array
import os
import queue
import sys
import types
import unittest
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml
from common.sglang_utils import adapter_module, linker_module, pipeline_module


class LayoutPreparationTest(unittest.TestCase):
    def test_linker_resolves_geometry_before_registering_native_stores(self):
        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={"store_pipeline": "Cache|Posix"},
            identity={},
        )

        def create_adapter(config, identity):
            adapter._identity = identity
            return adapter

        def register(pools):
            self.assertEqual(adapter._identity["cache_local_rank_size"], 8)
            self.assertEqual(adapter._identity["context_tokens"], 32768)
            self.assertEqual(adapter._identity["step_tokens"], 8192)

        adapter.register_device_pools = Mock(side_effect=register)
        distributed = types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_rank=lambda **kwargs: 8,
            get_world_size=lambda **kwargs: 16,
            all_gather_object=Mock(),
        )
        parallel = types.SimpleNamespace(
            tp_size=16, pp_size=1, nnodes=2, tp_rank=8, pp_rank=0
        )
        pools = types.SimpleNamespace(entry_map={}, num_layers=1, rank_replicated=True)
        params = types.SimpleNamespace(
            page_size=4,
            chunked_prefill_size=1024,
            token_to_kv_pool_allocator=types.SimpleNamespace(
                get_kvcache=lambda: object()
            ),
            attn_tp_cache_group=object(),
            attn_cp_size=1,
            attn_cp_rank=0,
            pp_rank=0,
            pp_size=1,
        )
        with (
            patch.multiple(
                linker_module,
                create=True,
                Queue=queue.Queue,
                OrderedDict=OrderedDict,
                get_parallel=lambda: parallel,
                get_model=lambda: types.SimpleNamespace(
                    model_path="model", context_length=32768
                ),
                runtime_context=types.SimpleNamespace(
                    get_schedule=lambda: types.SimpleNamespace(max_prefill_tokens=8192)
                ),
                device_module=types.SimpleNamespace(current_device=lambda: 0),
                resolve_hybrid_device_pool_group=lambda **kwargs: pools,
                LayerWiseLoadCounter=Mock(),
                PoolName=types.SimpleNamespace(MAMBA="mamba"),
                torch=types.SimpleNamespace(distributed=distributed),
            ),
            patch.object(
                adapter_module.UcmDirectStoreAdapter,
                "from_config",
                side_effect=create_adapter,
            ),
            patch.object(linker_module.threading, "Thread"),
            patch.object(
                linker_module.UcmDirectLinker,
                "_async_lookup_enabled",
                return_value=False,
            ),
            patch.object(linker_module.UcmDirectLinker, "_build_pool_bundles"),
            patch.object(linker_module.UcmDirectLinker, "_build_layer_pointer_layouts"),
            patch.object(linker_module.UcmDirectLinker, "_log_pool_topology"),
            patch.object(
                linker_module.UcmDirectLinker, "_pool_metadata", return_value=[]
            ),
            patch.object(linker_module.UcmDirectLinker, "_select_store_ranks"),
        ):
            linker_module.UcmDirectLinker(None, params, components=[])
        adapter.register_device_pools.assert_called_once_with([])
        distributed.all_gather_object.assert_not_called()

    def test_schedule_not_ready_keeps_context_for_load_validation(self):
        linker = object.__new__(linker_module.UcmDirectLinker)
        linker._tp_rank = linker._dp_rank = linker._attn_dp_rank = 0
        linker._tp_size = 1
        linker.pool_group = types.SimpleNamespace(rank_replicated=False)
        params = types.SimpleNamespace(
            pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1
        )
        for error in (RuntimeError, AssertionError):
            with (
                self.subTest(error=error),
                patch.multiple(
                    linker_module,
                    create=True,
                    get_parallel=lambda: types.SimpleNamespace(
                        tp_size=1, pp_size=1, nnodes=1
                    ),
                    get_model=lambda: types.SimpleNamespace(context_length=32768),
                    device_module=types.SimpleNamespace(current_device=lambda: 0),
                    runtime_context=types.SimpleNamespace(
                        get_schedule=Mock(side_effect=error)
                    ),
                ),
                patch.object(
                    adapter_module.UcmDirectStoreAdapter,
                    "from_config",
                    side_effect=lambda config, identity: identity,
                ),
            ):
                identity = linker._create_adapter(params, {})
                self.assertEqual(identity["context_tokens"], 32768)
                self.assertEqual(identity["step_tokens"], 0)

    def test_cache_geometry_follows_node_placement_and_attention_subgroups(self):
        # TP size, PP size, nodes, Cache group size, replicated KV.
        topologies = (
            (16, 1, 2, 16, True),
            (8, 1, 1, 4, True),
            (8, 1, 1, 8, True),
            (8, 2, 2, 8, True),
            (16, 2, 4, 16, True),
            (4, 4, 2, 4, True),
            (16, 1, 2, 4, True),
            (16, 1, 4, 8, True),
            (1, 1, 1, 1, True),
            (16, 1, 2, 16, False),
        )
        for tp_size, pp_size, nnodes, group_size, replicated in topologies:
            # Enumerate the launcher's node assignment to verify Cache membership.
            node_ranks = np.array_split(np.arange(tp_size), max(nnodes // pp_size, 1))
            for rank in range(tp_size):
                with self.subTest(
                    topology=(tp_size, pp_size, nnodes, group_size, replicated),
                    rank=rank,
                ):
                    group = range(
                        rank // group_size * group_size,
                        (rank // group_size + 1) * group_size,
                    )
                    node = next(ranks.tolist() for ranks in node_ranks if rank in ranks)
                    expected_count = (
                        len(set(node).intersection(group)) if replicated else 1
                    )
                    linker = object.__new__(linker_module.UcmDirectLinker)
                    linker._tp_rank, linker._tp_size = rank % group_size, group_size
                    linker._dp_rank = 0
                    linker._attn_dp_rank = rank // group_size
                    linker.pool_group = types.SimpleNamespace(
                        rank_replicated=replicated
                    )
                    parallel = types.SimpleNamespace(
                        tp_size=tp_size, pp_size=pp_size, nnodes=nnodes, tp_rank=rank
                    )
                    params = types.SimpleNamespace(
                        pp_rank=0, pp_size=pp_size, attn_cp_rank=0, attn_cp_size=1
                    )
                    adapter = adapter_module.UcmDirectStoreAdapter(
                        connector_name="UcmPipelineStore",
                        module_path=None,
                        store_config={
                            "store_pipeline": "Cache|Posix",
                            "local_rank_size": 99,
                        },
                        identity={},
                    )

                    def create_adapter(config, identity):
                        adapter._identity = identity
                        return adapter

                    with (
                        patch.multiple(
                            linker_module,
                            create=True,
                            get_parallel=lambda: parallel,
                            get_model=lambda: types.SimpleNamespace(model_path="model"),
                            device_module=types.SimpleNamespace(
                                current_device=lambda: node.index(rank)
                            ),
                            torch=Mock(),
                        ),
                        patch.object(
                            adapter_module.UcmDirectStoreAdapter,
                            "from_config",
                            side_effect=create_adapter,
                        ),
                    ):
                        linker._create_adapter(params, {})
                        linker_module.torch.distributed.all_gather_object.assert_not_called()
                    adapter._backend_paths_by_group["kv"] = ["/cache"]
                    factory = types.SimpleNamespace(
                        create_connector=lambda _name, config, _module: config
                    )
                    with (
                        patch.object(
                            adapter_module,
                            "UcmConnectorFactoryV1",
                            factory,
                            create=True,
                        ),
                        patch.object(Path, "mkdir"),
                    ):
                        config = adapter._ensure_store_schema(
                            "kv",
                            ((4096, 0),),
                            shard_size=4096,
                            tensor_size_list=(4096,),
                        )
                    self.assertEqual(config["local_rank_size"], expected_count)
                    self.assertEqual(config["device_id"], node.index(rank))

    def test_replicated_cache_domains_are_isolated_by_dp(self):
        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={},
            identity={"rank_replicated": True, "tp_size": 4},
        )

        def store_id():
            return adapter._store_unique_id(
                "kv",
                schema=((4096, 0),),
                shard_size=4096,
                tensor_size_list=(4096,),
                block_size=4096,
            )

        first = store_id()
        adapter._identity["tp_rank"] = 1
        self.assertEqual(first, store_id())
        adapter._identity["dp_rank"] = 1
        second = store_id()
        self.assertNotEqual(first, second)
        adapter._identity["attn_dp_rank"] = 1
        self.assertNotEqual(second, store_id())

    def test_linker_yaml_path_requires_explicit_config(self):
        linker = object.__new__(linker_module.UcmDirectLinker)
        linker._tp_rank = linker._dp_rank = linker._attn_dp_rank = 0
        linker._tp_size = 1
        linker.pool_group = types.SimpleNamespace(rank_replicated=True)
        params = types.SimpleNamespace(
            pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1
        )
        with (
            patch.dict(os.environ, {"UNIFIEDCACHE_CONFIG_FILE": "environment.yaml"}),
            # Let a regression reading os.environ reach the assertions below.
            patch.object(linker_module, "os", os, create=True),
            patch.object(
                linker_module,
                "get_parallel",
                lambda: types.SimpleNamespace(
                    tp_size=1, pp_size=1, nnodes=1, tp_rank=0
                ),
                create=True,
            ),
            patch.object(
                linker_module,
                "get_model",
                lambda: types.SimpleNamespace(model_path="model"),
                create=True,
            ),
            patch.object(
                linker_module,
                "device_module",
                types.SimpleNamespace(current_device=lambda: 0),
            ),
            patch.object(
                adapter_module.UcmDirectStoreAdapter, "from_config"
            ) as factory,
        ):
            linker._create_adapter(params, None)
            self.assertEqual(factory.call_args.args[0], {})
            linker._create_adapter(params, {"UCM_CONFIG_FILE": "explicit.yaml"})
            self.assertEqual(
                factory.call_args.args[0], {"UCM_CONFIG_FILE": "explicit.yaml"}
            )
        with self.assertRaisesRegex(ValueError, "linker_extra_config.UCM_CONFIG_FILE"):
            adapter_module.UcmDirectStoreAdapter.from_config({}, {})
        with self.assertRaisesRegex(ValueError, "renamed to.*UCM_CONFIG_FILE"):
            adapter_module.UcmDirectStoreAdapter.from_config(
                {"config_file": "legacy.yaml"}, {}
            )

    def test_group_name_uses_shortest_pool_and_shard_geometry(self):
        self.assertEqual(
            linker_module._pool_group_name(
                ("deepseek_v4_c4_indexer", "deepseek_v4_c4"), 4096, 32
            ),
            "deepseek_v4_c4_4096x32",
        )
        self.assertEqual(linker_module._pool_group_name(("bb", "aa"), 8, 2), "aa_8x2")
        self.assertEqual(
            linker_module._pool_group_name(("indexer", "kv"), 16, 4), "kv_16x4"
        )

    def test_equal_geometry_group_names_include_layout_hash(self):
        linker = object.__new__(linker_module.UcmDirectLinker)
        linker.num_layers = 2
        linker.pools = {
            "kv": types.SimpleNamespace(
                name="kv",
                indices_from_pool="kv",
                layer_mapping={0: 0, 1: 1},
                buffer_meta=[[(100, 4, 4), (200, 8, 8)], [(300, 12, 12), (400, 8, 8)]],
                _component_offsets=[[0, 0], [0, 0]],
            )
        }
        bundles = linker._build_pool_bundles()
        names = [bundle.name for bundle in bundles]
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)
        self.assertTrue(all(name.startswith("kv_16x1__h") for name in names))
        self.assertEqual(
            names, [bundle.name for bundle in linker._build_pool_bundles()]
        )

    def test_asu_namespaces_follow_v41_bundle_layout(self):
        kv_ns_ids = {"swa1": "100", "swa2": "101", "c1": "102", "c2": "103"}

        def pool(group, name, sizes):
            return adapter_module.UcmPoolMetadata(
                name=f"{group}:{name}",
                pool_name=name,
                source_pool="swa" if name == "swa" else "kv",
                store_group=group,
                page_size=256,
                layer_schemas=((0, tuple((size, 0) for size in sizes)),),
                device_buffers=((100, 4096),),
            )

        groups = {
            "c2": ("deepseek_v4_c2_83584x3", "deepseek_v4_c2", (74880, 8704)),
            "swa1": ("swa_149760x37", "swa", (149760,)),
            "c1": ("deepseek_v4_c1_167168x1", "deepseek_v4_c1", (149760, 17408)),
            "swa2": ("swa_299520x3", "swa", (149760, 149760)),
        }

        def make_adapter():
            return adapter_module.UcmDirectStoreAdapter(
                connector_name="UcmPipelineStore",
                module_path=None,
                store_config={
                    "store_pipeline": "ASU",
                    "storage_backends": "/mnt/ucm-cache",
                    "kv_ns_ids": kv_ns_ids,
                },
                identity={},
            )

        for active in (set(groups), {"swa1", "c1", "c2"}, {"c1", "c2"}):
            pools = []
            expected = {}
            for suffix, (group, name, sizes) in groups.items():
                if suffix not in active:
                    continue
                expected[group] = suffix
                if name == "swa":
                    pools.append(pool(group, name, sizes))
                else:
                    pools.append(pool(group, name, sizes[:1]))
                    pools.append(pool(group, name + "_indexer", sizes[1:]))
            with (
                self.subTest(active=active),
                patch.object(
                    adapter_module, "UcmConnectorFactoryV1", create=True
                ) as factory,
                patch.object(Path, "mkdir"),
            ):
                make_adapter().register_device_pools(pools)
                calls = factory.create_connector.call_args_list
                self.assertEqual(len(calls), len(expected))
                for call in calls:
                    config = call.args[1]
                    group = Path(config["storage_backends"][0]).name
                    self.assertEqual(config["kv_ns_ids"], kv_ns_ids)
                    self.assertRegex(
                        config["unique_id"], r"^[0-9a-f]{32}_" + expected[group] + "$"
                    )

        swa = pool("first", "swa", (512,))
        other = pool("second", "swa", (1024,))
        with (
            patch.object(
                adapter_module, "UcmConnectorFactoryV1", create=True
            ) as factory,
            patch.object(Path, "mkdir"),
        ):
            with self.assertRaisesRegex(ValueError, "Duplicate Store suffix swa1"):
                make_adapter().register_device_pools([swa, other])

            # Missing rules must reach AsuStore for native validation.
            adapter = make_adapter()
            del adapter._store_config["kv_ns_ids"]["swa1"]
            factory.create_connector.reset_mock()
            adapter.register_device_pools([swa])
            factory.create_connector.assert_called_once()
            config = factory.create_connector.call_args.args[1]
            self.assertNotIn("swa1", config["kv_ns_ids"])
            self.assertTrue(config["unique_id"].endswith("_swa1"))

            adapter = make_adapter()
            adapter._store_config["kv_ns_ids"] = "100"
            adapter.register_device_pools([swa])
            config = factory.create_connector.call_args.args[1]
            self.assertRegex(config["unique_id"], r"^[0-9a-f]{32}_swa1$")

    def test_registered_backend_paths_use_group_names(self):
        adapter = self.adapter()
        del adapter._ensure_store_schema
        roots = ["cache-a", "cache-b"]
        adapter._store_config["storage_backends"] = roots
        pools = []
        for group, names, layers, size in (
            ("kv_8x2", ("kv",), (0, 1), 8),
            ("kv_16x2", ("kv",), (0, 1), 16),
            ("kv_8x3", ("kv",), (4, 6, 8), 8),
            ("swa_8x2", ("swa",), (0, 1), 8),
            (
                "deepseek_v4_c4_16x2",
                ("deepseek_v4_c4", "deepseek_v4_c4_indexer"),
                (0, 1),
                8,
            ),
        ):
            for name in names:
                pools.append(
                    adapter_module.UcmPoolMetadata(
                        name=f"{group}:{name}",
                        pool_name=name,
                        source_pool="kv",
                        store_group=group,
                        page_size=4,
                        layer_schemas=tuple((layer, ((size, 0),)) for layer in layers),
                        device_buffers=((100, 4096),),
                    )
                )
        configs = []

        def create_connector(name, config, module_path):
            configs.append(config)
            return object()

        factory = types.SimpleNamespace(create_connector=create_connector)
        with (
            patch.object(adapter_module, "UcmConnectorFactoryV1", factory, create=True),
            patch.object(Path, "mkdir") as mkdir,
        ):
            adapter.register_device_pools(pools)
        expected = {
            group: [str(Path(root) / "sglang_linker" / group) for root in roots]
            for group in adapter._stores
        }
        self.assertEqual(adapter._backend_paths_by_group, expected)
        for group, config in zip(adapter._stores, configs):
            suffix = "_swa1" if group == "swa_8x2" else ""
            self.assertRegex(config["unique_id"], r"^[0-9a-f]{32}" + suffix + "$")
        self.assertEqual(
            {
                group: config["storage_backends"]
                for group, config in zip(adapter._stores, configs)
            },
            expected,
        )
        self.assertEqual(mkdir.call_count, len(expected) * len(roots))

    def test_gc_zero_weight_does_not_restore_full_budget_per_group(self):
        adapter = self.adapter()
        adapter._store_config["posix_capacity_gb"] = 100
        member = types.SimpleNamespace(
            capacity_pages=0, layer_schemas=((0, ((8, 0),)),)
        )
        with self.assertRaisesRegex(ValueError, "no positive estimated pool capacity"):
            adapter._estimate_gc_capacities({"a": [member], "b": [member]})
        member.capacity_pages = 10
        member.layer_schemas = ()
        with self.assertRaisesRegex(ValueError, "no positive estimated pool capacity"):
            adapter._estimate_gc_capacities({"a": [member]})

    def test_only_stock_cache_pipeline_accepts_transfer_events(self):
        for name, module, pipeline, expected in (
            ("UcmPipelineStore", None, "Cache|Posix", True),
            ("UcmPipelineStore", "custom.backend", "Cache|Posix", False),
            ("UcmPipelineStore", None, "Posix", False),
            ("CustomStore", None, "Cache|Posix", False),
        ):
            with self.subTest(name=name, module=module, pipeline=pipeline):
                adapter = adapter_module.UcmDirectStoreAdapter(
                    connector_name=name,
                    module_path=module,
                    store_config={"store_pipeline": pipeline},
                    identity={},
                )
                self.assertEqual(adapter.supports_transfer_prerequisite, expected)

    def transfer(self, **changes):
        transfer = adapter_module.UcmLayerTransfer(
            store_group="g",
            source_pool="kv",
            pools=("kv",),
            layers=(0, 2),
            shard_size=8,
            tensor_size_list=(8,),
            page_keys=("a", "b"),
            addresses=np.array([[[100], [108]], [[200], [208]]], dtype=np.uint64),
            fragments=((8, 0), (8, 0)),
        )
        return replace(transfer, **changes)

    def adapter(self):
        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name="test",
            module_path=None,
            store_config={},
            identity={},
        )
        self.schema_calls = 0

        def ensure(*args, **kwargs):
            self.schema_calls += 1
            return self

        adapter._ensure_store_schema = ensure
        return adapter

    def test_layout_reused_but_dynamic_addresses_checked(self):
        adapter = self.adapter()
        first = adapter.prepare_load([self.transfer()])[0][0]
        second = adapter.prepare_load([self.transfer(page_keys=("c", "d"))])[0][0]
        self.assertEqual(self.schema_calls, 1)
        self.assertIs(first.shards_by_layer, second.shards_by_layer)
        self.assertNotEqual(first.block_ids, second.block_ids)
        with self.assertRaisesRegex(ValueError, "address/schema"):
            adapter.prepare_load(
                [self.transfer(addresses=np.zeros((1, 2, 1), dtype=np.uint64))]
            )
        for addresses in (None, ((100, 200), (108, 208))):
            with self.subTest(addresses=addresses):
                with self.assertRaisesRegex(ValueError, "address/schema"):
                    adapter.prepare_load([self.transfer(addresses=addresses)])
        with self.assertRaisesRegex(ValueError, "changed its layout"):
            adapter.prepare_load([self.transfer(layers=(0, 1))])

    def test_bundle_cache_preserves_composite_addresses(self):
        linker = object.__new__(linker_module.UcmDirectLinker)

        def entry(name, base, size):
            return types.SimpleNamespace(
                name=name,
                indices_from_pool="kv",
                layer_mapping={0: 0, 1: 1},
                packed=True,
                buffer_meta=[[(base, size, size), (base + 1000, size, size)]],
                _component_offsets=[[0, 0]],
                prepare_locations=lambda indices: indices,
            )

        linker.pools = {"kv": entry("kv", 100, 8), "indexer": entry("indexer", 200, 4)}
        linker.num_layers = 2
        linker._bundles = linker._build_pool_bundles()
        linker._layer_pointer_layouts = linker._build_layer_pointer_layouts()
        # Request preparation must use the cached schema, not rebuild it.
        linker._entry_layer_schema = lambda *args: self.fail("schema rebuilt")
        indices = types.SimpleNamespace(
            detach=lambda: types.SimpleNamespace(cpu=lambda: [0, 2])
        )
        transfers = [
            types.SimpleNamespace(
                name=name, keys=("a", "b"), hit_policy="all_pages", host_indices=indices
            )
            for name in linker.pools
        ]
        result = linker._page_transfers(transfers, for_io=True)[0]
        self.assertEqual(result.tensor_size_list, (4, 8))
        self.assertEqual(result.shard_size, 12)
        np.testing.assert_array_equal(
            result.addresses,
            [
                [[200, 100], [208, 116]],
                [[1200, 1100], [1208, 1116]],
            ],
        )
        lookup = linker._page_transfers(transfers, for_io=False)[0]
        self.assertIs(lookup.fragments, result.fragments)
        self.assertIsNone(lookup.addresses)

        calls = []
        original = linker._entry_layer_rows

        def rows(entry, layer, locations):
            calls.append((entry.name, layer))
            return original(entry, layer, locations)

        linker._entry_layer_rows = rows
        lazy = linker._page_transfers(transfers, for_io=True, lazy_addresses=True)[0]
        self.assertIsNone(lazy.addresses)
        self.assertEqual(calls, [])
        adapter = self.adapter()
        prepared = adapter.prepare_load([lazy])
        self.assertEqual(calls, [])
        submitted = []
        self.load_data = lambda ids, indexes, addresses: submitted.append(addresses)
        for i, layer in enumerate(lazy.layers):
            tasks = adapter.submit_prepared_load_layer(prepared, layer)
            np.testing.assert_array_equal(submitted[-1], result.addresses[i])
            self.assertIs(tasks[0].addresses, submitted[-1])
        self.assertEqual(len(calls), len(linker.pools) * len(lazy.layers))

        linker.pools["kv"].prepare_locations = lambda indices: indices[:1]
        with self.assertRaisesRegex(ValueError, "missing kv layer"):
            linker._page_transfers(transfers, for_io=True)

    def test_cpu_index_snapshot_is_shared_but_pool_rows_are_independent(self):
        copies = []
        values = [0, 1, 4, 5]

        def indices():
            source = types.SimpleNamespace()

            def cpu():
                copies.append(source)
                return np.array(values)

            source.detach = lambda: source
            source.cpu = cpu
            return source

        linker = object.__new__(linker_module.UcmDirectLinker)

        def entry(name, base, stride, divisor):
            return types.SimpleNamespace(
                name=name,
                indices_from_pool="kv",
                layer_mapping={0: 0},
                packed=True,
                buffer_meta=[[(base, stride, stride)]],
                _component_offsets=[[0]],
                prepare_locations=lambda cpu: cpu[::2] // divisor,
            )

        linker.pools = {
            "kv": entry("kv", 100, 8, 1),
            "indexer": entry("indexer", 200, 4, 2),
        }
        linker.num_layers = 1
        linker._bundles = linker._build_pool_bundles()
        linker._layer_pointer_layouts = linker._build_layer_pointer_layouts()
        shared = indices()
        transfers = [
            types.SimpleNamespace(
                name=name,
                keys=("a", "b"),
                hit_policy="all_pages",
                host_indices=shared,
            )
            for name in linker.pools
        ]
        eager = linker._page_transfers(transfers, for_io=True)[0]
        self.assertEqual(len(copies), 1)
        np.testing.assert_array_equal(eager.addresses, [[[200, 100], [208, 132]]])
        lazy = linker._page_transfers(transfers, for_io=True, lazy_addresses=True)[0]
        self.assertEqual(len(copies), 2)
        np.testing.assert_array_equal(lazy.address_builder(0), eager.addresses[0])
        linker._page_transfers(transfers, for_io=False)
        self.assertEqual(len(copies), 2)
        # An equal-valued but distinct tensor must have its own snapshot.
        transfers[1].host_indices = indices()
        linker._page_transfers(transfers, for_io=True)
        self.assertEqual(len(copies), 4)
        # Never reuse a previous call's snapshot after indices change.
        values[:] = [2, 3, 6, 7]
        fresh = linker._page_transfers(transfers, for_io=True)[0]
        np.testing.assert_array_equal(fresh.addresses, [[[204, 116], [212, 148]]])

    def test_lookup_reuses_layout_and_preserves_resume_fallback(self):
        hits = {"a", "b", "c"}
        calls = []

        class Store:
            def lookup_on_prefix(self, ids):
                calls.append(len(ids))
                return next(
                    (i - 1 for i, key in enumerate(ids) if key not in hits),
                    len(ids) - 1,
                )

        adapter = self.adapter()
        store = Store()
        adapter._ensure_store_schema = lambda *args, **kwargs: store
        adapter._block_ids = lambda transfer, keys: list(keys)
        transfer = self.transfer(addresses=None)
        keys = ["a", "b", "c", "d"]
        self.assertEqual(adapter.lookup([transfer], keys), [1, 2, 3])
        layout = adapter._transfer_layouts["g"]
        self.assertEqual(
            adapter.lookup([transfer], keys, resume_from_pages=3), [1, 2, 3]
        )
        hits.remove("c")
        self.assertEqual(adapter.lookup([transfer], keys, resume_from_pages=3), [1, 2])
        self.assertEqual(calls, [4, 2, 2, 4])
        self.assertIs(adapter._transfer_layouts["g"], layout)

    def test_central_schema_validation_rejects_empty_and_negative_sizes(self):
        adapter = self.adapter()
        del adapter._ensure_store_schema
        invalid = [
            self.transfer(layers=(), fragments=()),
            self.transfer(
                tensor_size_list=(-8,),
                shard_size=-8,
                fragments=((-8, 0), (-8, 0)),
            ),
        ]
        for transfer in invalid:
            with self.subTest(transfer=transfer):
                with self.assertRaisesRegex(ValueError, "no valid fragments"):
                    adapter._transfer_layout(transfer)
        self.assertEqual(adapter._schemas, {})
        self.assertEqual(adapter._transfer_layouts, {})

    def test_prepared_pipeline_reuses_ids_and_preserves_shards_and_event(self):
        calls = []

        class Native:
            def Load(self, ids, indexes, addresses, event, distribute_backend_load):
                calls.append((ids, indexes, addresses, event, distribute_backend_load))
                return len(calls)

            def Dump(self, ids, indexes, addresses, event):
                calls.append((ids, indexes, addresses, event))
                return len(calls)

        store = object.__new__(pipeline_module.UcmPipelineStore)
        store.store_ = Native()
        adapter = self.adapter()
        adapter._connector_name = "UcmPipelineStore"
        adapter._ensure_store_schema = lambda *args, **kwargs: store
        transfer = self.transfer()
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            prepared = adapter.prepare_load([transfer])
        self.assertIs(prepared[0][0], prepared[2][0])
        self.assertEqual(adapter.submit_prepared_load_layer(prepared, 1), [])
        adapter.submit_prepared_load_layer(prepared, 0, prerequisite_handle=43)
        adapter.submit_prepared_load_layer(prepared, 2, prerequisite_handle=43)
        self.assertEqual([call[3] for call in calls], [43, 43])
        self.assertIs(calls[0][0], calls[1][0])
        self.assertFalse(calls[0][0].flags.writeable)
        self.assertEqual(calls[0][0].tobytes(), b"".join(adapter._block_ids(transfer)))
        np.testing.assert_array_equal(calls[0][1], [0, 0])
        np.testing.assert_array_equal(calls[1][1], [1, 1])
        np.testing.assert_array_equal(calls[0][2], transfer.addresses[0])
        np.testing.assert_array_equal(calls[1][2], transfer.addresses[1])
        self.assertTrue(np.shares_memory(calls[0][2], transfer.addresses))
        self.assertTrue(np.shares_memory(calls[1][2], transfer.addresses))
        self.assertEqual([call[3:] for call in calls], [(43, False), (43, False)])
        adapter._identity["rank_replicated"] = True
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            shared_prepared = adapter.prepare_load([transfer])
        adapter.submit_prepared_load_layer(shared_prepared, 0, prerequisite_handle=44)
        self.assertEqual(calls[-1][3:], (44, True))
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            adapter.submit_offload([transfer], prerequisite_handle=42)
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[3][3], 42)
        self.assertEqual(
            calls[3][0].tobytes(), b"".join(adapter._block_ids(transfer)) * 2
        )
        np.testing.assert_array_equal(calls[3][1], [0, 0, 1, 1])
        np.testing.assert_array_equal(calls[3][2], transfer.addresses.reshape(4, 1))
        self.assertTrue(np.shares_memory(calls[3][2], transfer.addresses))

    def test_inherited_pipeline_public_load_receives_replication_option(self):
        calls = []

        class Native:
            def Load(self, ids, indexes, addresses, event, distribute_backend_load):
                calls.append((event, distribute_backend_load))
                return len(calls)

        class InheritedPipeline(pipeline_module.UcmPipelineStore):
            pass

        store = object.__new__(InheritedPipeline)
        store.store_ = Native()
        adapter = self.adapter()
        adapter._connector_name = "UcmPipelineStore"
        adapter._ensure_store_schema = lambda *args, **kwargs: store
        transfer = self.transfer()
        for replicated in (False, True):
            for event in (0, 43):
                with self.subTest(replicated=replicated, event=event):
                    adapter._identity["rank_replicated"] = replicated
                    with (
                        patch.dict(
                            sys.modules,
                            {"ucm.store.pipeline.connector": pipeline_module},
                        ),
                        patch.object(pipeline_module, "array", array, create=True),
                    ):
                        prepared = adapter.prepare_load([transfer])
                        self.assertIsNone(prepared[0][0].prepared_io)
                        adapter.submit_prepared_load_layer(
                            prepared, 0, prerequisite_handle=event
                        )
                    self.assertEqual(calls[-1], (event, replicated))

    def dump_adapter(self, fail_call=None):
        calls, waited = [], []

        class Native:
            def Dump(self, ids, indexes, addresses, event):
                calls.append((ids, indexes, addresses, event))
                if len(calls) == fail_call:
                    raise RuntimeError("dump submit failed")
                return len(calls)

            def Wait(self, task_id):
                waited.append(task_id)

        store = object.__new__(pipeline_module.UcmPipelineStore)
        store.store_ = Native()
        adapter = self.adapter()
        adapter._connector_name = "UcmPipelineStore"
        adapter._store_config["store_pipeline"] = "Cache|Posix"
        adapter._ensure_store_schema = lambda *args, **kwargs: store
        return adapter, calls, waited

    def test_dump_keeps_node_and_group_task_boundaries(self):
        adapter, calls, waited = self.dump_adapter()
        first, second = self.transfer(), self.transfer(store_group="other")
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            tasks = adapter.submit_offload([first, second], prerequisite_handle=42)
            following = adapter.submit_offload([first], prerequisite_handle=43)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(len(following), 1)
        self.assertEqual([call[3] for call in calls], [42, 42, 43])
        for call, transfer in zip(calls, (first, second, first)):
            self.assertEqual(
                call[0].tobytes(), b"".join(adapter._block_ids(transfer)) * 2
            )
            np.testing.assert_array_equal(call[1], [0, 0, 1, 1])
            np.testing.assert_array_equal(call[2], transfer.addresses.reshape(4, 1))
            self.assertTrue(np.shares_memory(call[2], transfer.addresses))
        self.assertIs(tasks[0].addresses, calls[0][2])
        adapter.wait(tasks + following)
        self.assertEqual(waited, [1, 2, 3])

    def test_dump_submit_failure_drains_previous_groups(self):
        adapter, calls, waited = self.dump_adapter(fail_call=2)
        transfers = [self.transfer(), self.transfer(store_group="other")]
        with (
            patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}),
            self.assertLogs(adapter_module.logger, level="ERROR"),
        ):
            with self.assertRaisesRegex(RuntimeError, "dump submit failed"):
                adapter.submit_offload(transfers, prerequisite_handle=42)
        self.assertEqual(waited, [1])
        self.assertEqual(len(calls), 2)

    def test_generic_dump_submits_all_shards_through_public_method(self):
        calls = []

        class Store:
            def dump_data(self, ids, indexes, addresses):
                calls.append((ids, indexes, addresses))
                return 1

        adapter = self.adapter()
        adapter._ensure_store_schema = lambda *args, **kwargs: Store()
        transfer = self.transfer()
        tasks = adapter.submit_offload([transfer])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(calls[0][0], adapter._block_ids(transfer) * 2)
        self.assertEqual(calls[0][1], [0, 0, 1, 1])
        np.testing.assert_array_equal(calls[0][2], transfer.addresses.reshape(4, 1))

    def test_split_asu_page_uses_global_shards_with_local_addresses(self):
        linker = object.__new__(linker_module.UcmDirectLinker)
        linker.num_layers = 4
        linker.pools = {
            name: types.SimpleNamespace(
                name=name, indices_from_pool="kv", layer_mapping={2: 0, 3: 1}
            )
            for name in ("indexer", "kv")
        }
        linker._entry_layer_schema = lambda entry, layer: (
            (8 if entry.name == "indexer" else 16, 0),
        )
        self.assertEqual(linker._build_pool_bundles()[0].name, "kv_24x2")
        linker._layer_split_enabled = True
        (bundle,) = linker._build_pool_bundles()
        self.assertEqual(bundle.name, "kv_24x4")
        self.assertEqual(bundle.layers, (2, 3))

        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={"store_pipeline": "ASU"},
            identity={
                "rank_replicated": True,
                "layer_split_enabled": True,
                "num_layers": 4,
                "tensor_size_list": (8, 16),
            },
        )
        addresses = np.arange(8, dtype=np.uint64).reshape(2, 2, 2)
        transfer = self.transfer(
            store_group=bundle.name,
            pools=("indexer", "kv"),
            layers=(2, 3),
            shard_size=24,
            tensor_size_list=(8, 16),
            addresses=addresses,
            fragments=((8, 0), (16, 0)) * 2,
        )
        replica = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={"store_pipeline": "ASU"},
            identity={"rank_replicated": True},
        )
        full_page = replace(transfer, store_group="kv_24x4", layers=(0, 1, 2, 3))
        self.assertEqual(adapter._block_ids(transfer), replica._block_ids(full_page))

        native = types.SimpleNamespace(
            Dump=Mock(return_value=1), Load=Mock(return_value=2)
        )
        store = object.__new__(pipeline_module.UcmPipelineStore)
        store.store_ = native
        factory = Mock(return_value=store)
        adapter._backend_paths_by_group[transfer.store_group] = ["cache"]
        with (
            patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}),
            patch.object(Path, "mkdir"),
            patch.object(
                adapter_module,
                "UcmConnectorFactoryV1",
                types.SimpleNamespace(create_connector=factory),
                create=True,
            ),
        ):
            adapter.submit_offload([transfer])
            self.assertEqual(factory.call_args.args[1]["block_size"], 4 * 24)
            np.testing.assert_array_equal(native.Dump.call_args.args[1], [2, 2, 3, 3])
            np.testing.assert_array_equal(
                native.Dump.call_args.args[2], addresses.reshape(4, 2)
            )

            lazy = replace(
                transfer, addresses=None, address_builder=lambda row: addresses[row]
            )
            put = adapter.prepare_offload([lazy])
            _, error = adapter.submit_prepared_offload_layer(put, 3)
            self.assertIsNone(error)
            np.testing.assert_array_equal(native.Dump.call_args.args[1], [3, 3])
            np.testing.assert_array_equal(native.Dump.call_args.args[2], addresses[1])

            get = adapter.prepare_load([lazy])
            adapter.submit_prepared_load_layer(get, 2)
            np.testing.assert_array_equal(native.Load.call_args.args[1], [2, 2])
            np.testing.assert_array_equal(native.Load.call_args.args[2], addresses[0])

    def test_custom_pipeline_stores_keep_their_public_methods(self):
        calls, dumped = [], []

        class CustomPipeline(pipeline_module.UcmPipelineStore):
            def load_data(self, block_ids, indexes, addresses):
                calls.append((block_ids, indexes, addresses))
                return pipeline_module.UcmPipelineStoreTransTask(1)

            def dump_data(self, block_ids, indexes, addresses):
                dumped.append((block_ids, indexes, addresses))
                return pipeline_module.UcmPipelineStoreTransTask(2)

        store = object.__new__(CustomPipeline)
        adapter = self.adapter()
        adapter._connector_name = "UcmPipelineStore"
        adapter._ensure_store_schema = lambda *args, **kwargs: store
        transfer = self.transfer()
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            prepared = adapter.prepare_load([transfer])
        self.assertIsNone(prepared[0][0].prepared_io)
        adapter.submit_prepared_load_layer(prepared, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], [0, 0])
        np.testing.assert_array_equal(calls[0][2], transfer.addresses[0])
        self.assertTrue(np.shares_memory(calls[0][2], transfer.addresses))
        with patch.dict(sys.modules, {"ucm.store.pipeline.connector": pipeline_module}):
            dumped_tasks = adapter.submit_offload([transfer])
        self.assertEqual(len(dumped_tasks), 1)
        self.assertEqual(len(dumped), 1)
        self.assertEqual(dumped[0][0], adapter._block_ids(transfer) * 2)
        self.assertEqual(dumped[0][1], [0, 0, 1, 1])
        np.testing.assert_array_equal(dumped[0][2], transfer.addresses.reshape(4, 1))
        adapter._module_path = "custom.backend"
        self.assertIsNone(adapter._prepare_pipeline_io(store, [b"a" * 16]))

    def test_generic_fallback_and_partial_submit_drains_tasks(self):
        calls, waited = [], []

        class Store:
            def load_data(self, ids, indexes, addresses):
                calls.append((ids, indexes, addresses))
                if len(calls) == 2:
                    raise RuntimeError("submission failed")
                return 1

            def wait(self, task):
                waited.append(task)

        adapter = self.adapter()
        adapter._ensure_store_schema = lambda *args, **kwargs: Store()
        transfer = self.transfer(layers=(0, 0))
        prepared = adapter.prepare_load([transfer])
        with self.assertLogs(adapter_module.logger, level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                adapter.submit_prepared_load_layer(prepared, 0)
        self.assertEqual(waited, [1])
        self.assertEqual(calls[0][0], adapter._block_ids(transfer))
        self.assertEqual(calls[1][1], [1, 1])

    def test_load_index_contains_only_relevant_groups(self):
        adapter = self.adapter()
        first = self.transfer()
        second = self.transfer(store_group="other", layers=(1, 3))
        prepared = adapter.prepare_load([first, second])
        self.assertEqual(set(prepared), {0, 1, 2, 3})
        self.assertEqual([x.transfer.store_group for x in prepared[0]], ["g"])
        self.assertEqual([x.transfer.store_group for x in prepared[1]], ["other"])


class DirectCacheCapacityTest(unittest.TestCase):
    @staticmethod
    def _pool(
        group: str,
        *,
        shard_bytes: int = 1 << 20,
        layers: tuple[int, ...] = (0, 1),
        capacity_pages: int = 100,
        pool_name: str | None = None,
    ):
        name = pool_name or group
        return adapter_module.UcmPoolMetadata(
            name=f"{group}:{name}",
            pool_name=name,
            source_pool="kv",
            store_group=group,
            page_size=4,
            layer_schemas=tuple((layer, ((shard_bytes, 0),)) for layer in layers),
            device_buffers=((100, 4096),),
            capacity_pages=capacity_pages,
        )

    def _register(
        self,
        pools,
        *,
        store_config: dict | None = None,
        identity: dict | None = None,
        connector_name: str = "UcmPipelineStore",
        module_path: str | None = None,
        device_family: str = "unknown",
    ):
        cfg = {
            "store_pipeline": "Cache|Posix",
            "storage_backends": ["/cache"],
        }
        if store_config is not None:
            cfg.update(store_config)
        ident = {
            "model": "deepseek-v4.1",
            "context_tokens": 8192,
            "step_tokens": 512,
            "rank_replicated": True,
            "cache_local_rank_size": 4,
            "tp_size": 4,
            "tp_rank": 0,
            "dp_rank": 0,
            "attn_dp_rank": 0,
            "device_id": 0,
        }
        if identity is not None:
            ident.update(identity)
        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name=connector_name,
            module_path=module_path,
            store_config=cfg,
            identity=ident,
        )
        created: list[dict] = []

        def create_connector(name, config, mod_path):
            created.append(config)
            return object()

        factory = Mock()
        factory.create_connector.side_effect = create_connector
        with (
            patch.object(
                adapter_module,
                "_get_cache_device_family",
                return_value=device_family,
            ),
            patch.object(adapter_module, "UcmConnectorFactoryV1", factory, create=True),
            patch.object(Path, "mkdir"),
        ):
            adapter.register_device_pools(pools)
        by_group = {
            Path(config["storage_backends"][0]).name: config for config in created
        }
        return adapter, by_group, factory

    def test_four_store_worked_example_and_log_fields(self):
        # 10 GiB/rank * 4 ranks = 40 GiB; 4 stores with 1 MiB/layer (min 2 GiB each, M=8);
        # remaining 32 GiB split 4:2:1:1 -> 16, 8, 4, 4 -> final 18, 10, 6, 6 GiB.
        pools = [
            self._pool("g0", shard_bytes=1 << 20, layers=(0, 1), capacity_pages=400),
            self._pool("g1", shard_bytes=1 << 20, layers=(0, 1), capacity_pages=200),
            self._pool("g2", shard_bytes=1 << 20, layers=(0, 1), capacity_pages=100),
            self._pool("g3", shard_bytes=1 << 20, layers=(0, 1), capacity_pages=100),
        ]
        with self.assertLogs(adapter_module.logger, level="INFO") as logs:
            adapter, by_group, factory = self._register(
                pools,
                store_config={"cache_rank_capacity_gb": 10},
                identity={
                    "dp_rank": 1,
                    "attn_dp_rank": 2,
                    "tp_rank": 3,
                    "device_id": 5,
                },
                device_family="A3",
            )
        self.assertEqual(factory.create_connector.call_count, 4)
        got = {g: cfg["cache_buffer_capacity_gb"] for g, cfg in by_group.items()}
        self.assertEqual(got, {"g0": 18, "g1": 10, "g2": 6, "g3": 6})
        self.assertEqual(adapter._cache_capacity_by_group, got)
        self.assertEqual(sum(got.values()), 40)
        for cfg in by_group.values():
            self.assertEqual(cfg["local_rank_size"], 4)
            self.assertNotIn("cache_rank_capacity_gb", cfg)
            self.assertGreater(cfg["cache_buffer_capacity_gb"], 0)
            # 2 GiB/group for Load, plus 2 GiB/group for eight Dump steps.
            # The smallest groups get 1/8 of the extra budget, so 16 GiB
            # extra covers all groups. (8 + 16) / 4 = 6 GiB per rank.
            hint = cfg["cache_registration_hint"]
            self.assertIn("longest Load=2 GiB/rank", hint)
            self.assertIn("recommended minimum (Load + 8 Dump steps)=6 GiB/rank", hint)

        joined = "\n".join(logs.output)
        for line in (
            "Cache capacity: platform=A3 per_rank=10GiB(configured) local_ranks=4 store=g0 capacity=18GiB",
            "Cache capacity: platform=A3 per_rank=10GiB(configured) local_ranks=4 store=g1 capacity=10GiB",
            "Cache capacity: platform=A3 per_rank=10GiB(configured) local_ranks=4 store=g2 capacity=6GiB",
            "Cache capacity: platform=A3 per_rank=10GiB(configured) local_ranks=4 store=g3 capacity=6GiB",
        ):
            self.assertIn(line, joined)
        self.assertIn(
            "store=g0 capacity=18GiB slots_per_rank=4608 slots_for_max_len_request=512",
            joined,
        )
        self.assertNotIn("min_slots_per_rank=", joined)
        self.assertNotIn("deprecated", joined)

        # Repeated registration reuses existing stores without calling factory again.
        with (
            patch.object(adapter_module, "_get_cache_device_family", return_value="A3"),
            patch.object(adapter_module, "UcmConnectorFactoryV1", factory, create=True),
            patch.object(Path, "mkdir"),
        ):
            adapter.register_device_pools(pools)
        self.assertEqual(factory.create_connector.call_count, 4)

    def test_single_and_two_stores_and_remainder_tie_and_shuffle_and_cross_rank(self):
        # Single store, shared domain N=4.
        _, one, _ = self._register(
            [self._pool("kv", shard_bytes=1 << 20, capacity_pages=100)],
            store_config={"cache_rank_capacity_gb": 10},
        )
        self.assertEqual(one["kv"]["cache_buffer_capacity_gb"], 40)

        # Two stores, uneven split.
        _, two, _ = self._register(
            [
                self._pool("fa", shard_bytes=4096, capacity_pages=300),
                self._pool("wa", shard_bytes=4096, capacity_pages=100),
            ],
            store_config={"cache_rank_capacity_gb": 10},
            identity={
                "rank_replicated": False,
                "tp_size": 8,
                "cache_local_rank_size": 8,
            },
        )
        # N=1, B=10, min=1 each (M=2), remaining=8 split 3:1 -> 6, 2 -> 7, 3.
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in two.items()},
            {"fa": 7, "wa": 3},
        )
        self.assertTrue(all(cfg["local_rank_size"] == 1 for cfg in two.values()))

        # Remainder tie breaks by ascending group name, independent of input order.
        pools = [
            self._pool("g_c", shard_bytes=4096, capacity_pages=10),
            self._pool("g_b", shard_bytes=4096, capacity_pages=10),
            self._pool("g_a", shard_bytes=4096, capacity_pages=10),
        ]
        # N=1, B=5, min=1 each (M=3), remaining=2 split 1:1:1 -> g_a +1, g_b +1, g_c +0.
        _, tied, _ = self._register(
            pools,
            store_config={"cache_rank_capacity_gb": 5},
            identity={"rank_replicated": False},
        )
        expected_tied = {"g_a": 2, "g_b": 2, "g_c": 1}
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in tied.items()},
            expected_tied,
        )
        _, shuffled, _ = self._register(
            list(reversed(pools)),
            store_config={"cache_rank_capacity_gb": 5},
            identity={"rank_replicated": False},
        )
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in shuffled.items()},
            expected_tied,
        )

        # Cross-rank consistency: different tp_rank / device_id in same domain match.
        _, rank0, _ = self._register(
            pools,
            store_config={"cache_rank_capacity_gb": 5},
            identity={"rank_replicated": True, "tp_rank": 0, "device_id": 0},
        )
        _, rank3, _ = self._register(
            list(reversed(pools)),
            store_config={"cache_rank_capacity_gb": 5},
            identity={"rank_replicated": True, "tp_rank": 3, "device_id": 3},
        )
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in rank0.items()},
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in rank3.items()},
        )

    def test_load_target_and_physical_budget_bounds(self):
        # Direct Dump overlaps 16 layers. The preferred split covers one Load.
        pools = [
            self._pool(
                f"g{i}",
                shard_bytes=1 << 20,
                layers=tuple(range(16)),
                capacity_pages=0,
            )
            for i in range(4)
        ]
        # 8192 tokens / 4 tokens per page at 1 MiB each = 2 GiB per group.
        # B == M (2 GiB/rank * 4 = 8 GiB) succeeds directly even with 0 capacity_pages.
        _, exact, factory = self._register(
            pools,
            store_config={"cache_rank_capacity_gb": 2},
        )
        self.assertEqual(factory.create_connector.call_count, 4)
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in exact.items()},
            {"g0": 2, "g1": 2, "g2": 2, "g3": 2},
        )

        # Halving context halves the Load target even with larger prefill steps.
        _, smaller, _ = self._register(
            pools,
            store_config={
                "cache_rank_capacity_gb": 1,
                "cache_load_exclusive_buffer_number": 256,
            },
            identity={"context_tokens": 4096, "step_tokens": 4096},
        )
        self.assertEqual(
            {g: cfg["cache_buffer_capacity_gb"] for g, cfg in smaller.items()},
            {"g0": 1, "g1": 1, "g2": 1, "g3": 1},
        )
        for cfg in smaller.values():
            self.assertEqual(cfg["cache_load_exclusive_buffer_number"], 256)

        # A long context alone cannot block Store creation.
        with self.assertLogs(adapter_module.logger, level="WARNING") as logs:
            _, small, factory = self._register(
                pools, store_config={"cache_rank_capacity_gb": 1}
            )
        self.assertEqual(factory.create_connector.call_count, 4)
        self.assertTrue(
            all(cfg["cache_buffer_capacity_gb"] == 1 for cfg in small.values())
        )
        self.assertEqual(sum("single Load" in line for line in logs.output), 4)
        self.assertNotIn("8 Dump steps", " ".join(logs.output))
        self.assertIn("longest Load=2 GiB/rank", " ".join(logs.output))

        # With an explicit reserve of 256 slots/rank, 1 GiB/group has no public slot.
        factory_fail = Mock()
        adapter = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={
                "store_pipeline": "Cache|Posix",
                "storage_backends": ["/cache"],
                "cache_rank_capacity_gb": 1,
                "cache_load_exclusive_buffer_number": 1024,
            },
            identity={
                "rank_replicated": True,
                "cache_local_rank_size": 4,
                "tp_size": 4,
                "context_tokens": 8192,
                "step_tokens": 512,
            },
        )
        with (
            patch.object(adapter_module, "_get_cache_device_family", return_value="A3"),
            patch.object(
                adapter_module, "UcmConnectorFactoryV1", factory_fail, create=True
            ),
            patch.object(Path, "mkdir"),
        ):
            with self.assertRaisesRegex(
                ValueError,
                r"4 GiB.*local_rank_size=4.*8 GiB.*g0=2 GiB.*at least 2 GiB",
            ):
                adapter.register_device_pools(pools)
        self.assertEqual(factory_fail.create_connector.call_count, 0)

        # A high rank count still preserves the complete domain budget.
        _, high_n, _ = self._register(
            [self._pool("kv", shard_bytes=1 << 20, capacity_pages=10)],
            store_config={
                "cache_rank_capacity_gb": 1,
            },
            identity={
                "rank_replicated": True,
                "cache_local_rank_size": 2048,
                "tp_size": 2048,
            },
        )
        self.assertEqual(high_n["kv"]["cache_buffer_capacity_gb"], 2048)

        # Invalid local_rank_size N <= 0 fails before creating any Store.
        for bad_n in (0, -2):
            with self.subTest(bad_n=bad_n):
                adapter_bad_n = adapter_module.UcmDirectStoreAdapter(
                    connector_name="UcmPipelineStore",
                    module_path=None,
                    store_config={
                        "store_pipeline": "Cache|Posix",
                        "storage_backends": ["/cache"],
                        "cache_rank_capacity_gb": 10,
                    },
                    identity={
                        "rank_replicated": True,
                        "cache_local_rank_size": bad_n,
                        "tp_size": 4,
                    },
                )
                with (
                    patch.object(
                        adapter_module, "_get_cache_device_family", return_value="A3"
                    ),
                    patch.object(
                        adapter_module,
                        "UcmConnectorFactoryV1",
                        factory_fail,
                        create=True,
                    ),
                    patch.object(Path, "mkdir"),
                ):
                    with self.assertRaisesRegex(
                        ValueError, "Invalid Cache local_rank_size"
                    ):
                        adapter_bad_n.register_device_pools(pools)
                self.assertEqual(factory_fail.create_connector.call_count, 0)

        # B > M with zero total weight raises before creating any Store.
        adapter_zero = adapter_module.UcmDirectStoreAdapter(
            connector_name="UcmPipelineStore",
            module_path=None,
            store_config={
                "store_pipeline": "Cache|Posix",
                "storage_backends": ["/cache"],
                "cache_rank_capacity_gb": 10,
            },
            identity={
                "rank_replicated": True,
                "cache_local_rank_size": 4,
                "tp_size": 4,
                "context_tokens": 8192,
                "step_tokens": 512,
            },
        )
        with (
            patch.object(adapter_module, "_get_cache_device_family", return_value="A3"),
            patch.object(
                adapter_module, "UcmConnectorFactoryV1", factory_fail, create=True
            ),
            patch.object(Path, "mkdir"),
        ):
            with self.assertRaisesRegex(
                ValueError, "no positive estimated pool capacity"
            ):
                adapter_zero.register_device_pools(pools)
        self.assertEqual(factory_fail.create_connector.call_count, 0)

    def test_load_shortfall_falls_back_to_weighted_split(self):
        pools = [
            self._pool("g0", capacity_pages=300),
            self._pool("g1", capacity_pages=100),
        ]
        # Two 4 GiB Load targets exceed the 4 GiB budget. Reserve 1 GiB each,
        # then split the remaining 2 GiB by weight with deterministic rounding.
        with self.assertLogs(adapter_module.logger, level="WARNING") as logs:
            _, stores, _ = self._register(
                pools,
                identity={"context_tokens": 16384},
                store_config={"cache_rank_capacity_gb": 1},
            )
        self.assertEqual(
            {name: cfg["cache_buffer_capacity_gb"] for name, cfg in stores.items()},
            {"g0": 3, "g1": 1},
        )
        self.assertEqual(sum("single Load" in line for line in logs.output), 2)
        hint = stores["g0"]["cache_registration_hint"]
        self.assertIn("longest Load=2 GiB/rank", hint)
        self.assertIn("recommended minimum (Load + 8 Dump steps)=4 GiB/rank", hint)
        self.assertEqual(sum(line.endswith(hint) for line in logs.output), 2)

    def test_slot_bounds_load_and_dump_are_advisory(self):
        pool = self._pool("kv", layers=(0, 1, 2, 3))
        with self.assertLogs(adapter_module.logger, level="WARNING") as logs:
            adapter, _, _ = self._register(
                [pool],
                identity={"step_tokens": 32768},
                store_config={"cache_rank_capacity_gb": 1},
            )
        self.assertIn("8 Dump steps", " ".join(logs.output))
        self.assertEqual(
            adapter._cache_slot_bounds(pool, 4), (1, 512, 512 + 8 * 2048 * 4)
        )
        adapter._identity["layerwise_save"] = True
        self.assertEqual(
            adapter._cache_slot_bounds(pool, 4), (1, 512, 512 + 8 * 8192 * 4)
        )
        adapter._identity["window_tokens"] = 128
        self.assertEqual(
            adapter._cache_slot_bounds(replace(pool, source_pool="swa"), 4).load, 8
        )
        for pipeline in ("Cache", "Cache|Empty"):
            with self.assertLogs(adapter_module.logger, level="INFO") as logs:
                _, stores, _ = self._register(
                    [pool],
                    identity={"context_tokens": 1048576},
                    store_config={
                        "cache_rank_capacity_gb": 1,
                        "store_pipeline": pipeline,
                    },
                )
            self.assertIn("slots_per_rank=1024", " ".join(logs.output))
            self.assertNotIn("slots_for_max_len_request=", " ".join(logs.output))
            self.assertEqual(stores["kv"]["cache_buffer_capacity_gb"], 4)
            self.assertNotIn("cache_registration_hint", stores["kv"])

    def test_memory_only_skips_missing_sizing_hints_and_swa_window_warnings(self):
        pool = replace(self._pool("swa"), source_pool="swa")
        for pipeline in ("Cache", "Cache|Empty", "Cache|Posix"):
            with (
                self.subTest(pipeline=pipeline),
                patch.object(adapter_module.logger, "warning") as warning,
            ):
                adapter, _, _ = self._register(
                    [pool],
                    identity={"context_tokens": 0, "step_tokens": 0},
                    store_config={
                        "store_pipeline": pipeline,
                        "cache_load_exclusive_buffer_number": 5,
                    },
                )
                if pipeline == "Cache|Posix":
                    messages = " ".join(call.args[0] for call in warning.call_args_list)
                    self.assertIn("Incomplete SGLang", messages)
                    self.assertIn("unknown SWA window", messages)
                else:
                    self.assertEqual(adapter._cache_slot_bounds(pool, 4), (3, 0, 3))
                    warning.assert_not_called()

    def test_platform_defaults_legacy_keys_and_invalid_values(self):
        pool = [self._pool("kv", shard_bytes=4096, capacity_pages=100)]
        for family, expected_per_rank in (
            ("A2", 20),
            ("A3", 10),
            ("A5", 40),
            ("CUDA", 30),
            ("unknown", 20),
        ):
            for explicit_none in (False, True):
                with self.subTest(family=family, explicit_none=explicit_none):
                    extra = {"cache_buffer_capacity_gb": 999}
                    if explicit_none:
                        extra["cache_rank_capacity_gb"] = None
                    with self.assertLogs(adapter_module.logger, level="INFO") as logs:
                        _, by_group, _ = self._register(
                            pool,
                            store_config=extra,
                            identity={
                                "rank_replicated": True,
                                "tp_size": 2,
                                "cache_local_rank_size": None,
                            },
                            device_family=family,
                        )
                    self.assertEqual(
                        by_group["kv"]["cache_buffer_capacity_gb"],
                        expected_per_rank * 2,
                    )
                    self.assertNotIn("cache_rank_capacity_gb", by_group["kv"])
                    joined = "\n".join(logs.output)
                    self.assertIn(
                        "cache_buffer_capacity_gb is deprecated and ignored", joined
                    )
                    self.assertIn("cache_rank_capacity_gb", joined)
                    self.assertIn(
                        f"Cache capacity: platform={family} "
                        f"per_rank={expected_per_rank}GiB(default) "
                        f"local_ranks=2 store=kv capacity={expected_per_rank * 2}GiB",
                        joined,
                    )

        # New key + legacy key: new key wins, legacy warns and is overwritten.
        with self.assertLogs(adapter_module.logger, level="WARNING") as warn_logs:
            _, both, _ = self._register(
                pool,
                store_config={
                    "cache_buffer_capacity_gb": 999,
                    "cache_rank_capacity_gb": 7,
                },
                identity={"rank_replicated": False},
                device_family="A2",
            )
        self.assertEqual(both["kv"]["cache_buffer_capacity_gb"], 7)
        self.assertNotIn("cache_rank_capacity_gb", both["kv"])
        warn_text = "\n".join(warn_logs.output)
        self.assertIn("cache_buffer_capacity_gb is deprecated and ignored", warn_text)
        self.assertIn("using 7GiB(configured) per rank", warn_text)

        # Reject bool, float, str, 0, negative.
        for bad in (True, False, 0, -1, 2.0, "10"):
            with self.subTest(bad=bad):
                factory_fail = Mock()
                adapter = adapter_module.UcmDirectStoreAdapter(
                    connector_name="UcmPipelineStore",
                    module_path=None,
                    store_config={
                        "store_pipeline": "Cache|Posix",
                        "storage_backends": ["/cache"],
                        "cache_rank_capacity_gb": bad,
                    },
                    identity={"rank_replicated": False},
                )
                with (
                    patch.object(
                        adapter_module, "_get_cache_device_family", return_value="A2"
                    ),
                    patch.object(
                        adapter_module,
                        "UcmConnectorFactoryV1",
                        factory_fail,
                        create=True,
                    ),
                    patch.object(Path, "mkdir"),
                ):
                    with self.assertRaisesRegex(ValueError, "cache_rank_capacity_gb"):
                        adapter.register_device_pools(pool)
                self.assertEqual(factory_fail.create_connector.call_count, 0)

    def test_posix_allocation_independent_and_non_cache_backends_skip_validation(self):
        pools = [
            self._pool("g0", shard_bytes=4096, capacity_pages=300),
            self._pool("g1", shard_bytes=4096, capacity_pages=100),
        ]
        _, small, _ = self._register(
            pools,
            store_config={
                "cache_rank_capacity_gb": 5,
                "posix_capacity_gb": 100,
            },
            identity={"rank_replicated": False},
        )
        _, large, _ = self._register(
            pools,
            store_config={
                "cache_rank_capacity_gb": 40,
                "posix_capacity_gb": 100,
            },
            identity={"rank_replicated": False},
        )
        self.assertEqual(
            {g: cfg["posix_capacity_gb"] for g, cfg in small.items()},
            {g: cfg["posix_capacity_gb"] for g, cfg in large.items()},
        )
        self.assertEqual(
            {g: cfg["posix_capacity_gb"] for g, cfg in small.items()},
            {"g0": 75, "g1": 25},
        )

        # Pure Posix and custom backends skip Cache capacity validation and mutation.
        for name, mod, pipeline in (
            ("UcmPipelineStore", None, "Posix"),
            ("UcmPipelineStore", "custom.pipeline", "Cache|Posix"),
            ("CustomStore", None, "Cache|Posix"),
        ):
            with self.subTest(name=name, mod=mod, pipeline=pipeline):
                _, by_group, factory = self._register(
                    [self._pool("g0", shard_bytes=4096, capacity_pages=0)],
                    store_config={
                        "store_pipeline": pipeline,
                        "cache_buffer_capacity_gb": 77,
                        "cache_rank_capacity_gb": "ignored",
                    },
                    connector_name=name,
                    module_path=mod,
                )
                self.assertEqual(factory.create_connector.call_count, 1)
                self.assertEqual(by_group["g0"]["cache_buffer_capacity_gb"], 77)
                self.assertEqual(by_group["g0"]["cache_rank_capacity_gb"], "ignored")

    def test_device_family_detection_uses_sglang_or_torch_without_vllm(self):
        # Numeric SoC codes from torch_npu
        for soc, expected in ((222, "A2"), (251, "A3"), (260, "A5")):
            with self.subTest(soc=soc):
                fake_npu = types.ModuleType("torch_npu")
                fake_npu.npu = types.SimpleNamespace(
                    is_available=lambda: True,
                    get_soc_version=lambda: soc,
                )
                with patch.dict(
                    sys.modules,
                    {"torch_npu": fake_npu, "sglang.srt.utils": None},
                ):
                    self.assertEqual(
                        adapter_module._get_cache_device_family(0), expected
                    )

        # String device names fallback when get_soc_version raises
        for dev_name, expected in (
            ("Ascend910B3", "A2"),
            ("Ascend910_9391", "A3"),
            ("Ascend950DT", "A5"),
        ):
            with self.subTest(dev_name=dev_name):
                fake_npu = types.ModuleType("torch_npu")
                fake_npu.npu = types.SimpleNamespace(
                    is_available=lambda: True,
                    get_soc_version=Mock(side_effect=RuntimeError("no soc")),
                    get_device_name=lambda *_args: dev_name,
                )
                with patch.dict(
                    sys.modules,
                    {"torch_npu": fake_npu, "sglang.srt.utils": None},
                ):
                    self.assertEqual(
                        adapter_module._get_cache_device_family(0), expected
                    )

        # CUDA fallback via torch.cuda when no NPU is available
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        with patch.dict(
            sys.modules,
            {
                "torch_npu": None,
                "torch": fake_torch,
                "sglang.srt.utils": None,
            },
        ):
            self.assertEqual(adapter_module._get_cache_device_family(0), "CUDA")

        # Unknown when neither NPU nor CUDA is available
        fake_torch_cpu = types.ModuleType("torch")
        fake_torch_cpu.cuda = types.SimpleNamespace(is_available=lambda: False)
        with patch.dict(
            sys.modules,
            {
                "torch_npu": None,
                "torch": fake_torch_cpu,
                "sglang.srt.utils": None,
            },
        ):
            self.assertEqual(adapter_module._get_cache_device_family(0), "unknown")


if __name__ == "__main__":
    unittest.main()
