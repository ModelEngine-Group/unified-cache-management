import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

sglang_hicache = pytest.importorskip("sglang.srt.mem_cache.hicache_storage")

from ucm.integration.sglang.ucm_connector import (  # noqa: E402
    SglangUcmConnector,
    UnifiedCacheStoreConfig,
)
from ucm.integration.sglang.unifiedcache_store import UnifiedCacheStore  # noqa: E402


def assert_address_call(calls, expected_keys, expected_pointers):
    [(keys, shards, addresses)] = calls
    assert keys == expected_keys
    assert shards == [0] * len(keys)
    assert addresses.dtype == np.uint64
    assert addresses.flags.c_contiguous
    np.testing.assert_array_equal(addresses, expected_pointers)


class FakeStore:
    def __init__(self, config):
        self.config = config
        self.objects = set()
        self.dump_calls = []
        self.load_calls = []
        self.lookup_calls = []
        self.lookup_on_prefix_calls = []
        self.closed = False
        self.wait_error = None

    def dump_data(self, keys, shard_indices, pointers):
        self.dump_calls.append((keys, shard_indices, pointers))
        self.objects.update(keys)
        return object()

    def load_data(self, keys, shard_indices, pointers):
        self.load_calls.append((keys, shard_indices, pointers))
        if not all(key in self.objects for key in keys):
            raise RuntimeError("missing object")
        return object()

    def wait(self, task):
        if self.wait_error is not None:
            raise self.wait_error
        return None

    def lookup(self, keys):
        self.lookup_calls.append(keys)
        return [key in self.objects for key in keys]

    def lookup_on_prefix(self, keys):
        self.lookup_on_prefix_calls.append(keys)
        last = -1
        for index, key in enumerate(keys):
            if key not in self.objects:
                break
            last = index
        return last

    def lookup_on_reverse(self, keys):
        for index in range(len(keys) - 1, -1, -1):
            if keys[index] in self.objects:
                return index
        return -1

    def close(self):
        self.closed = True


class FakeHostPool:
    layout = "page_first"
    dtype = torch.bfloat16
    kv_buffer = object()

    def __init__(self, page_size, component_sizes):
        self.page_size = page_size
        self.component_sizes = component_sizes
        self.restored_pages = []

    def get_page_buffer_meta(self, host_indices):
        page_count = len(host_indices) // self.page_size
        pointers = []
        sizes = []
        for page in range(page_count):
            for component, size in enumerate(self.component_sizes):
                pointers.append(10_000 + page * 1_000 + component * 100)
                sizes.append(size)
        return pointers, sizes

    def get_data_page(self, offset, flat=True):
        return torch.full((sum(self.component_sizes),), offset, dtype=torch.uint8)

    def get_dummy_flat_data_page(self):
        return torch.zeros(sum(self.component_sizes), dtype=torch.uint8)

    def set_from_flat_data_page(self, offset, page):
        self.restored_pages.append((offset, page))


@pytest.fixture
def connector(monkeypatch, tmp_path):
    stores = []

    def create_connector(name, config, module_path):
        store = FakeStore(config)
        stores.append(store)
        return store

    monkeypatch.setattr(
        "ucm.integration.sglang.ucm_connector.UcmConnectorFactoryV1.create_connector",
        create_connector,
    )
    main_pool = FakeHostPool(page_size=2, component_sizes=[400])
    storage_config = SimpleNamespace(
        model_name="org/model",
        is_mla_model=False,
        tp_rank=1,
        tp_size=2,
        pp_rank=0,
        pp_size=1,
    )
    main_store = FakeStore({})
    value = SglangUcmConnector(main_store, main_pool, storage_config, [str(tmp_path)])
    value.ucm_store_config = UnifiedCacheStoreConfig(
        module_path="fake.module",
        name="FakePosix",
        config={"storage_backends": [str(tmp_path)]},
    )
    return value, stores


def make_v1_connector(*, is_mla=False, tp_rank=0, tp_size=1, pp_rank=0, pp_size=1):
    component_sizes = [128] if is_mla else [64, 64]
    host_pool = FakeHostPool(page_size=2, component_sizes=component_sizes)
    storage_config = SimpleNamespace(
        model_name="org/model",
        is_mla_model=is_mla,
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
    )
    store = FakeStore({})
    value = SglangUcmConnector(store, host_pool, storage_config, [])
    return value, store


def test_split_gc_capacity_limits():
    config = UnifiedCacheStoreConfig(
        module_path=None,
        name="FakePosix",
        config={"posix_capacity_gb": 2},
        split_sizes=(7, 7, 2),
    )
    with pytest.raises(ValueError, match="posix_capacity_gb >= 3"):
        config.split_gc_capacities()
    config.config["posix_gc_enable"] = False
    assert config.split_gc_capacities() == {}
    config.config = {"posix_capacity_gb": 0}
    assert config.split_gc_capacities() == {}


@pytest.mark.parametrize(
    "sizes, budget, expected",
    [
        ((7, 3, 2), None, [None, None, None]),
        ((7, 0, 2), 90, [70, 20]),
        ((7, 7, 2), 128, [56, 56, 16]),
        ((100, 1, 1), 10, [8, 1, 1]),
    ],
)
def test_split_mla_v1_multi_store(sizes, budget, expected, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    pool = FakeHostPool(page_size=2, component_sizes=sizes)
    pool.layout = "page_first_kv_split"
    cfg = {"storage_backends": "."}
    if budget is not None:
        cfg["posix_capacity_gb"] = budget
    config = SimpleNamespace(
        model_name="split",
        is_mla_model=True,
        tp_rank=0,
        tp_size=1,
        extra_config={
            "kv_connector_extra_config": {
                "ucm_connector_name": "UcmPipelineStore",
                "ucm_connector_config": cfg,
            }
        },
    )
    stores = []

    def create_store(name, config, module_path):
        store = FakeStore(config)
        store.wait = Mock(wraps=store.wait)
        stores.append(store)
        return store

    module = "ucm.integration.sglang.ucm_connector"
    monkeypatch.setattr(
        f"{module}.get_world_group", lambda: SimpleNamespace(local_rank=0)
    )
    monkeypatch.setattr(f"{module}.get_parallel", lambda: SimpleNamespace(tp_rank=0))
    factory = f"{module}.UcmConnectorFactoryV1.create_connector"
    monkeypatch.setattr(factory, create_store)
    connector = SglangUcmConnector.from_hicache(config, pool)
    assert [s.config.get("posix_capacity_gb") for s in stores] == expected

    keys = ["page-0", "page-1"]
    encoded = connector._encode_keys(connector._get_physical_keys(keys))
    indices = torch.arange(4)
    assert connector.batch_set_v1(keys, indices) == [True, True]

    # Restore into reversed host pages, preserving the original key order.
    source, lengths = pool.get_page_buffer_meta(indices)
    width = len(sizes)
    ptrs = source[width:] + source[:width]
    pool.get_page_buffer_meta = Mock(return_value=(ptrs, lengths))
    assert connector.batch_get_v1(keys, indices) == [True, True]
    segments = [i for i, size in enumerate(sizes) if size]
    for i, store in zip(segments, stores, strict=True):
        assert store.config["tensor_size"] == sizes[i] == store.config["shard_size"]
        pointers = [[source[i]], [source[width + i]]]
        assert_address_call(store.dump_calls, encoded, pointers)
        assert_address_call(store.load_calls, encoded, pointers[::-1])

    assert connector.batch_exists(keys) == 2
    stores[-1].objects.remove(encoded[1])
    assert connector.exists(keys[0]) and not connector.exists(keys[1])
    assert connector.batch_exists(keys) == 1
    stores[-1].objects.add(encoded[1])

    # A failed wait or submission must still drain the other submitted tasks.
    stores[-1].wait_error = RuntimeError("incomplete read")
    assert connector.batch_get_v1(keys, indices) == [False, False]
    assert all(s.wait.call_count == 3 for s in stores)
    stores[-1].dump_data = Mock(side_effect=RuntimeError("submit failed"))
    assert connector.batch_set_v1(keys, indices) == [False, False]
    assert all(s.wait.call_count == 4 for s in stores[:-1])
    assert stores[-1].wait.call_count == 3

    ptrs[0] = 0
    with pytest.raises(ValueError, match="Missing buffer"):
        connector.batch_get_v1(keys, indices)
    if 0 in sizes:
        lengths[0], lengths[1] = lengths[1], lengths[0]
        with pytest.raises(ValueError, match="metadata changed"):
            connector.batch_set_v1(keys, indices)
    connector.close()
    assert all(s.closed for s in stores)

    first = FakeStore({})
    monkeypatch.setattr(
        factory, Mock(side_effect=[first, RuntimeError("store creation failed")])
    )
    with pytest.raises(RuntimeError, match="store creation failed"):
        SglangUcmConnector.from_hicache(config, pool)
    assert first.closed


def test_v1_non_mla_round_trip_uses_physical_keys_and_paired_pointers():
    value, store = make_v1_connector(tp_rank=1, tp_size=2)
    keys = ["page-0", "page-1"]
    host_indices = torch.tensor([0, 1, 2, 3])
    expected_keys = value._encode_keys(value._get_physical_keys(keys))
    expected_pointers = [[10_000, 10_100], [11_000, 11_100]]

    assert value.batch_set_v1(keys, host_indices) == [True, True]
    assert_address_call(store.dump_calls, expected_keys, expected_pointers)

    assert value.batch_get_v1(keys, host_indices) == [True, True]
    assert_address_call(store.load_calls, expected_keys, expected_pointers)


def test_v1_mla_uses_one_buffer_per_page_and_tp_shared_keys():
    tp0, store = make_v1_connector(is_mla=True, tp_rank=0, tp_size=4)
    tp3, _ = make_v1_connector(is_mla=True, tp_rank=3, tp_size=4)
    keys = ["page-0", "page-1"]
    host_indices = torch.tensor([0, 1, 2, 3])

    assert tp0._get_physical_keys(keys) == tp3._get_physical_keys(keys)
    assert tp0.batch_set_v1(keys, host_indices) == [True, True]
    expected_keys = tp0._encode_keys(tp0._get_physical_keys(keys))
    assert_address_call(store.dump_calls, expected_keys, [[10_000], [11_000]])


def test_rejects_invalid_pp_topology():
    with pytest.raises(ValueError, match="Invalid pipeline-parallel topology"):
        make_v1_connector(pp_rank=2, pp_size=2)


def test_pp_scopes_storage_backend_root(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "ucm.integration.sglang.ucm_connector.get_world_group",
        lambda: SimpleNamespace(local_rank=0),
    )
    monkeypatch.setattr(
        "ucm.integration.sglang.ucm_connector.get_parallel",
        lambda: SimpleNamespace(tp_rank=0),
    )
    storage_config = SimpleNamespace(
        is_mla_model=False,
        pp_rank=1,
        pp_size=2,
        extra_config={
            "kv_connector_extra_config": {
                "ucm_connector_name": "FakePosix",
                "ucm_connector_module_path": "fake.module",
                "ucm_connector_config": {"storage_backends": str(tmp_path)},
            }
        },
    )
    logical_pool = FakeHostPool(page_size=2, component_sizes=[])
    logical_pool.kv_buffer = None

    config = UnifiedCacheStoreConfig.load_from_config(storage_config, logical_pool)

    assert config.config["posix_gc_enable"] is True
    assert config.config["storage_backends"] == [str(tmp_path / "sglang_pp" / "pp_1_2")]


@pytest.mark.parametrize("operation", ["get", "set"])
def test_v1_batch_io_reports_wait_failures(operation):
    value, store = make_v1_connector()
    keys = ["page-0", "page-1"]
    host_indices = torch.tensor([0, 1, 2, 3])
    store.objects.update(value._encode_keys(value._get_physical_keys(keys)))
    store.wait_error = RuntimeError("transfer failed")

    method = value.batch_get_v1 if operation == "get" else value.batch_set_v1

    assert method(keys, host_indices) == [False, False]


def test_v1_exists_and_batch_exists_use_the_physical_key_prefix():
    value, store = make_v1_connector(tp_rank=1, tp_size=2)
    keys = ["page-0", "page-1", "page-2"]
    encoded_keys = value._encode_keys(value._get_physical_keys(keys))
    store.objects.update(encoded_keys[:2])

    assert value.exists("page-0")
    assert not value.exists("page-2")
    assert value.batch_exists(keys) == 2
    assert value.batch_exists([]) == 0


def test_v1_non_owner_mla_rank_treats_primary_cache_as_available():
    value, store = make_v1_connector(is_mla=True, tp_rank=1, tp_size=2)

    assert value.exists("page-0")
    assert value.batch_exists(["page-0", "page-1"]) == 2
    assert store.objects == set()


def test_store_v1_methods_delegate_to_connector_with_extra_info():
    store = UnifiedCacheStore(storage_config=SimpleNamespace())
    store.mem_pool_host = object()
    store.connector = Mock()
    store.connector.batch_get_v1.return_value = [True]
    store.connector.batch_set_v1.return_value = [False]
    keys = ["page-0"]
    host_indices = torch.tensor([0, 1])
    extra_info = object()

    assert store.batch_get_v1(keys, host_indices, extra_info) == [True]
    assert store.batch_set_v1(keys, host_indices, extra_info) == [False]
    store.connector.batch_get_v1.assert_called_once_with(keys, host_indices, extra_info)
    store.connector.batch_set_v1.assert_called_once_with(keys, host_indices, extra_info)


def test_v2_creates_one_fixed_size_store_per_pool(connector):
    value, stores = connector
    value.register_pool_v2(FakeHostPool(2, [64, 64]), sglang_hicache.PoolName.SWA)
    value.register_pool_v2(FakeHostPool(1, [128]), sglang_hicache.PoolName.INDEXER)

    assert [store.config["tensor_size"] for store in stores] == [64, 128]
    assert [store.config["shard_size"] for store in stores] == [128, 128]
    assert [store.config["block_size"] for store in stores] == [128, 128]
    assert "sglang_v2" in stores[0].config["storage_backends"][0]


def test_v2_rejects_unequal_non_mamba_components(connector):
    value, _ = connector

    with pytest.raises(ValueError, match="asymmetric pools are not supported"):
        value.register_pool_v2(FakeHostPool(2, [64, 96]), sglang_hicache.PoolName.SWA)


def test_logical_anchor_defers_store_creation_to_v2_pool(monkeypatch, tmp_path):
    stores = []

    def create_connector(name, config, module_path):
        store = FakeStore(config)
        stores.append(store)
        return store

    store_config = UnifiedCacheStoreConfig(
        module_path="fake.module",
        name="FakePosix",
        config={"storage_backends": [str(tmp_path)]},
    )
    monkeypatch.setattr(
        "ucm.integration.sglang.ucm_connector.UnifiedCacheStoreConfig.load_from_config",
        lambda storage_config, mem_pool_host: store_config,
    )
    monkeypatch.setattr(
        "ucm.integration.sglang.ucm_connector.UcmConnectorFactoryV1.create_connector",
        create_connector,
    )
    logical_pool = FakeHostPool(page_size=2, component_sizes=[])
    logical_pool.kv_buffer = None
    storage_config = SimpleNamespace(
        model_name="org/deepseek-v4", is_mla_model=True, tp_rank=0, tp_size=1
    )

    value = SglangUcmConnector.from_hicache(storage_config, logical_pool)

    assert value.store is None
    assert stores == []
    assert value.batch_set_v1(["page-0"], torch.tensor([0, 1])) == [True]
    assert value.batch_get_v1(["page-0"], torch.tensor([0, 1])) == [True]
    assert value.exists("page-0")
    assert value.batch_exists(["page-0", "page-1"]) == 2
    value.register_pool_v2(
        FakeHostPool(2, [128]), sglang_hicache.PoolName.DEEPSEEK_V4_C4
    )
    assert len(stores) == 1


@pytest.mark.parametrize(
    "layout", ["page_first", "page_first_direct", "page_first_kv_split"]
)
def test_store_unwraps_host_pool_group_to_physical_kv_anchor(monkeypatch, layout):
    anchor_pool = FakeHostPool(page_size=2, component_sizes=[64, 64])
    anchor_pool.layout = layout
    host_pool_group = SimpleNamespace(
        anchor_entry=SimpleNamespace(host_pool=anchor_pool),
        layout=anchor_pool.layout,
    )
    connector = SimpleNamespace(store=object(), mem_pool_host=None)
    seen = []

    monkeypatch.setattr(UnifiedCacheStoreConfig, "load_from_config", Mock())

    def from_hicache(cls, storage_config, mem_pool_host, store_config):
        seen.append(mem_pool_host)
        connector.mem_pool_host = mem_pool_host
        return connector

    monkeypatch.setattr(SglangUcmConnector, "from_hicache", classmethod(from_hicache))
    value = UnifiedCacheStore(storage_config=SimpleNamespace(is_mla_model=True))

    value.register_mem_pool_host(host_pool_group)

    assert seen == [anchor_pool]
    assert value.mem_pool_host is anchor_pool
    assert value.connector.mem_pool_host is anchor_pool


def test_store_rejects_unsupported_host_layout():
    anchor_pool = FakeHostPool(page_size=2, component_sizes=[64, 64])
    anchor_pool.layout = "layer_first"
    host_pool_group = SimpleNamespace(
        anchor_entry=SimpleNamespace(host_pool=anchor_pool),
        layout=anchor_pool.layout,
    )
    value = UnifiedCacheStore(storage_config=SimpleNamespace())

    with pytest.raises(ValueError, match="layer_first"):
        value.register_mem_pool_host(host_pool_group)


def test_v2_round_trip_groups_component_results_by_logical_page(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(2, [64, 64]), pool_name)
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["page-0", "page-1"],
        host_indices=torch.tensor([0, 1, 2, 3]),
    )

    assert value.batch_io_v2([transfer], is_set=True) == {pool_name: [True, True]}
    assert len(stores[0].dump_calls[0][2]) == 2
    assert len(stores) == 1
    assert stores[0].dump_calls[0][2] == [
        [10_000, 10_100],
        [11_000, 11_100],
    ]
    assert value.batch_io_v2([transfer], is_set=False) == {pool_name: [True, True]}


def test_mamba_uses_one_flattened_store_and_restores_pages(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.MAMBA
    host_pool = FakeHostPool(2, [64, 96])
    value.register_pool_v2(host_pool, pool_name)
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["page-0", "page-1"],
        host_indices=torch.tensor([0, 1, 2, 3]),
    )

    assert len(stores) == 1
    assert stores[0].config["tensor_size"] == 160
    assert value.batch_io_v2([transfer], is_set=True) == {pool_name: [True, True]}
    assert len(stores[0].dump_calls[0][2]) == 2
    assert value.batch_io_v2([transfer], is_set=False) == {pool_name: [True, True]}
    assert [offset for offset, _ in host_pool.restored_pages] == [0, 2]


def legacy_component_key(connector, key, pool_name):
    """Build the on-disk key independently of the new suffix cache."""
    tp = (
        ""
        if connector._pool_is_replicated(pool_name)
        else f"__v2_tp_{connector.tp_rank}_{connector.tp_size}"
    )
    physical = f"{key}{connector.config_suffix}{tp}__pool_{pool_name.value}__component_0"
    return hashlib.md5(physical.encode()).digest()


def test_v2_exists_intersects_all_required_components(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.INDEXER
    value.register_pool_v2(FakeHostPool(1, [64, 64]), pool_name)
    keys = ["page-0", "page-1", "page-2"]
    stores[0].objects.update(
        legacy_component_key(value, key, pool_name) for key in keys
    )
    stores[0].objects.remove(legacy_component_key(value, "page-1", pool_name))
    value.mem_pool_host.kv_buffer = None  # logical KV anchor
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        hit_policy=sglang_hicache.PoolHitPolicy.ALL_PAGES,
    )

    result = value.batch_exists_v2(keys, [transfer])

    assert result.kv_hit_pages == 1
    assert result.restorable_prefix_pages == [1]
    assert stores[0].lookup_calls == []
    assert len(stores[0].lookup_on_prefix_calls) == 1


@pytest.mark.parametrize("logical", [False, True])
def test_mla_side_pool_keys_follow_native_writer_policy(tmp_path, logical):
    logical_pool = FakeHostPool(page_size=2, component_sizes=[])
    if logical:
        logical_pool.kv_buffer = None
    pool_name = sglang_hicache.PoolName.DEEPSEEK_V4_C4

    def make_connector(tp_rank):
        storage_config = SimpleNamespace(
            model_name="org/hybrid-model",
            is_mla_model=True,
            tp_rank=tp_rank,
            tp_size=4,
        )
        return SglangUcmConnector(None, logical_pool, storage_config, [str(tmp_path)])

    tp0 = make_connector(0)
    tp3 = make_connector(3)

    assert (
        tp0._build_pool_key_info(pool_name)[0] == tp3._build_pool_key_info(pool_name)[0]
    )
    pool_name = sglang_hicache.PoolName.INDEXER
    assert (
        tp0._build_pool_key_info(pool_name)[0] == tp3._build_pool_key_info(pool_name)[0]
    )
    pool_name = sglang_hicache.PoolName.MAMBA
    assert (
        tp0._build_pool_key_info(pool_name)[0] != tp3._build_pool_key_info(pool_name)[0]
    )


def test_replicated_indexer_write_lookup_and_load_across_tp():
    shared = FakeStore({})
    pool_name = sglang_hicache.PoolName.INDEXER
    keys = ["page-0", "page-1"]
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=keys,
        host_indices=torch.arange(4),
        hit_policy=sglang_hicache.PoolHitPolicy.ALL_PAGES,
    )
    ranks = [
        make_v1_connector(is_mla=True, tp_rank=rank, tp_size=2)[0] for rank in range(2)
    ]
    for rank in ranks:
        rank.registered_pools[pool_name] = FakeHostPool(2, [64])
        rank.pool_components[pool_name] = [(shared, 64)]
        rank._pool_key_info[pool_name] = rank._build_pool_key_info(pool_name)
        rank.pool_component_sizes[pool_name] = [64]
        rank.batch_exists = lambda keys, extra_info=None: len(keys)
        assert rank.batch_exists_v2(keys, [transfer]).kv_hit_pages == 0
    assert ranks[1].batch_io_v2([transfer], True)[pool_name] == [True, True]
    assert not shared.dump_calls
    assert ranks[0].batch_io_v2([transfer], True)[pool_name] == [True, True]
    for rank in ranks:
        assert rank.batch_exists_v2(keys, [transfer]).kv_hit_pages == 2
        assert rank.batch_io_v2([transfer], False)[pool_name] == [True, True]
    assert all(call[0] == shared.dump_calls[0][0] for call in shared.load_calls)


def test_physical_anchor_v2_keys_remain_isolated_by_tp_rank(tmp_path):
    physical_pool = FakeHostPool(page_size=2, component_sizes=[64])
    pool_name = sglang_hicache.PoolName.SWA

    def make_connector(tp_rank):
        storage_config = SimpleNamespace(
            model_name="org/hybrid-model",
            is_mla_model=False,
            tp_rank=tp_rank,
            tp_size=4,
        )
        return SglangUcmConnector(
            FakeStore({}), physical_pool, storage_config, [str(tmp_path)]
        )

    tp0 = make_connector(0)
    tp3 = make_connector(3)

    assert (
        tp0._build_pool_key_info(pool_name)[0] != tp3._build_pool_key_info(pool_name)[0]
    )


def test_trailing_pool_restores_prefix_from_persisted_tail_window(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(1, [64]), pool_name)
    value.mem_pool_host.kv_buffer = None  # logical anchor: v2 pools own the payload
    keys = ["page-0", "page-1", "page-2"]
    tail_key = keys[-1]
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=[tail_key],
        hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
    )
    stores[0].objects.add(legacy_component_key(value, tail_key, pool_name))

    result = value.batch_exists_v2(keys, [transfer])

    assert result.kv_hit_pages == 3
    assert result.extra_pool_hit_pages[pool_name] == 3
    assert result.restorable_prefix_pages == [3]
    assert len(stores[0].lookup_calls) == 1
    assert stores[0].lookup_on_prefix_calls == []


def test_trailing_pool_miss_rejects_current_prefix(connector):
    value, _ = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(1, [64]), pool_name)
    value.mem_pool_host.kv_buffer = None
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["missing-tail-state"],
        hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
    )

    result = value.batch_exists_v2(["page-0", "page-1"], [transfer])

    assert result.kv_hit_pages == 0
    assert result.restorable_prefix_pages == []


def test_trailing_pool_sparse_lookup_falls_back_to_older_checkpoint(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(1, [64]), pool_name)
    value.mem_pool_host.kv_buffer = None
    keys = ["page-0", "page-1", "page-2", "page-3"]
    stores[0].objects.add(legacy_component_key(value, "page-1", pool_name))
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["__placeholder__"],
        hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
    )

    result = value.batch_exists_v2(keys, [transfer])

    assert result.kv_hit_pages == 2
    assert result.extra_pool_hit_pages[pool_name] == 2
    assert result.restorable_prefix_pages == [2]


def test_trailing_pool_requires_complete_multi_page_window(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(1, [64]), pool_name)
    value.mem_pool_host.kv_buffer = None
    keys = ["page-0", "page-1", "page-2", "page-3"]
    # Page 3 is a candidate endpoint, but page 2 is absent.  The older
    # two-page window ending at page 1 is the latest complete one.
    for key in ("page-0", "page-1", "page-3"):
        stores[0].objects.add(legacy_component_key(value, key, pool_name))
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["__placeholder__", "__placeholder__"],
        hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
    )

    result = value.batch_exists_v2(keys, [transfer])

    assert result.kv_hit_pages == 2
    assert result.extra_pool_hit_pages[pool_name] == 2
    assert result.restorable_prefix_pages == [1, 2]


def test_trailing_pool_placeholders_use_the_candidate_end_checkpoint(connector):
    value, stores = connector
    pool_name = sglang_hicache.PoolName.SWA
    value.register_pool_v2(FakeHostPool(1, [64]), pool_name)
    value.mem_pool_host.kv_buffer = None
    keys = ["page-0", "page-1", "page-2"]
    transfer = sglang_hicache.PoolTransfer(
        name=pool_name,
        keys=["__placeholder__", "__placeholder__", "__placeholder__"],
        hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
    )
    for key in keys:
        stores[0].objects.add(legacy_component_key(value, key, pool_name))

    result = value.batch_exists_v2(keys, [transfer])

    assert result.kv_hit_pages == 3
    assert result.extra_pool_hit_pages[pool_name] == 3
    assert result.restorable_prefix_pages == [3]


def test_trailing_placeholder_uses_common_all_pages_boundary(connector):
    value, stores = connector
    value.mem_pool_host.kv_buffer = None
    swa = sglang_hicache.PoolName.SWA
    c4 = sglang_hicache.PoolName.DEEPSEEK_V4_C4
    value.register_pool_v2(FakeHostPool(1, [64]), swa)
    value.register_pool_v2(FakeHostPool(1, [64]), c4)
    keys = ["page-0", "page-1", "page-2"]

    # The C4 pool limits the common primary prefix to two pages.
    for key in keys[:2]:
        stores[1].objects.add(legacy_component_key(value, key, c4))
    # The two-page SWA window must end at that same common boundary.
    for key in keys[:2]:
        stores[0].objects.add(legacy_component_key(value, key, swa))

    result = value.batch_exists_v2(
        keys,
        [
            sglang_hicache.PoolTransfer(
                name=c4, hit_policy=sglang_hicache.PoolHitPolicy.ALL_PAGES
            ),
            sglang_hicache.PoolTransfer(
                name=swa,
                keys=["__placeholder__", "__placeholder__"],
                hit_policy=sglang_hicache.PoolHitPolicy.TRAILING_PAGES,
            ),
        ],
    )

    assert result.kv_hit_pages == 2
    assert result.extra_pool_hit_pages[c4] == 2
    assert result.extra_pool_hit_pages[swa] == 2
    assert result.restorable_prefix_pages == [2]


def test_close_closes_primary_and_all_dynamic_stores(connector):
    value, stores = connector
    value.register_pool_v2(FakeHostPool(1, [64, 64]), sglang_hicache.PoolName.SWA)

    value.close()

    assert value.store.closed
    assert all(store.closed for store in stores)
