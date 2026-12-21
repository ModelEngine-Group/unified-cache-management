"""CPU-only checks for the PP-aware connector store wiring.

Like test_hla_connector.py, extract the reviewed methods from
ucm_connector.py with AST so the tests run without torch, vLLM or NPU
libraries. The filesystem is faked as well, so the tests only assert the
stage directory layout the connector *asks for* rather than touching a real
backend. They do not exercise the C++ stores, shard-index mapping or
end-to-end PP accuracy.

Run with ``--noconftest``; the repository conftest pulls in the end-to-end
harness (pynvml, evaluator configs) which these tests do not need.
"""

import ast
import copy
import posixpath
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
CONNECTOR_PATH = ROOT / "ucm/integration/vllm/ucm_connector.py"

CLASS_NAME = "UCMDirectConnector"
METHODS = {
    "_pp_stage_name",
    "_pp_stage_paths",
    "_configure_pp_store",
    "_lookup_all_stages",
    "_rank_store_block_ids",
    "_get_lookup_pool",
    "shutdown",
    "get_handshake_metadata",
    "set_xfer_handshake_metadata_pp_aware",
}

DIRECT_CLASS = "UCMDirectConnector"
DIRECT_METHODS = {
    "_lookup_all_stages",
    "_lookup_one_stage",
    "_record_load_error",
    "get_block_ids_with_load_errors",
    "shutdown",
}

BACKEND = "/data/ucm"


class FakePath:
    """Minimal os.path stand-in; records the directories the code creates."""

    def __init__(self, existing=()):
        self.existing = set(existing)
        self.created: list[str] = []

    def isdir(self, path) -> bool:
        return str(path) in self.existing

    def join(self, *parts) -> str:
        return posixpath.join(*parts)

    def makedirs(self, path, exist_ok: bool = False) -> None:
        path = str(path)
        if path in self.existing:
            if exist_ok:
                return
            raise FileExistsError(path)
        self.existing.add(path)
        self.created.append(path)


class FakeOs:
    def __init__(self, existing=()):
        self.path = FakePath(existing)

    def makedirs(self, path, exist_ok: bool = False) -> None:
        self.path.makedirs(path, exist_ok=exist_ok)


def _load_connector_class(existing=(BACKEND,)):
    nodes = []
    for node in ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.ClassDef) and node.name == CLASS_NAME:
            node.bases = []
            node.body = [
                item for item in node.body if getattr(item, "name", None) in METHODS
            ]
            nodes.append(node)
    if not nodes:
        raise AssertionError(f"{CLASS_NAME} missing from ucm_connector.py")

    factory = MagicMock()
    fake_os = FakeOs(existing)
    logger = MagicMock()
    cache_config = CONNECTOR_PATH.with_name("cache_config.py")
    capacity_names = {
        "cache_rank_count",
        "cache_stage_rank_count",
        "configure_cache_capacity",
    }
    nodes[:0] = [
        node
        for node in ast.parse(cache_config.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in capacity_names
    ]
    namespace = {
        "__name__": __name__,
        "Any": Any,
        "Optional": Optional,
        "get_cache_device_family": lambda: "unknown",
        "os": fake_os,
        "copy": copy,
        "logger": logger,
        "UcmConnectorFactoryV1": SimpleNamespace(create_connector=factory),
        "ThreadPoolExecutor": ThreadPoolExecutor,
    }
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(CONNECTOR_PATH), "exec"), namespace)
    connector_cls = namespace[CLASS_NAME]
    connector_cls._test_logger = logger
    return connector_cls, factory, fake_os


def _load_direct_class():
    """Extract the base connector's load-error bookkeeping and lookup helpers."""
    nodes = []
    for node in ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.ClassDef) and node.name == DIRECT_CLASS:
            node.bases = []
            node.body = [
                item
                for item in node.body
                if getattr(item, "name", None) in DIRECT_METHODS
            ]
            nodes.append(node)
    if not nodes:
        raise AssertionError(f"{DIRECT_CLASS} missing from ucm_connector.py")

    namespace = {
        "__name__": __name__,
        "Any": Any,
        "Optional": Optional,
        "ucmmetrics": MagicMock(),
        "logger": MagicMock(),
        "os": FakeOs(),
        "ThreadPoolExecutor": ThreadPoolExecutor,
    }
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(CONNECTOR_PATH), "exec"), namespace)
    return namespace[DIRECT_CLASS]


def _make_connector(
    cls,
    *,
    pp_size: int = 2,
    world_size: int = 8,
    tp_size: int = 4,
    is_mla: bool = False,
    gc_owner: bool = False,
    per_rank_gib: int = 16,
    posix_gb: int = 0,
    store_name: str = "UcmPipelineStore",
    module_path: Optional[str] = None,
    storage_backends: Any = BACKEND,
):
    connector_config = {
        "store_pipeline": "Cache|Posix",
        "share_buffer_enable": True,
        "cache_rank_capacity_gb": per_rank_gib,
        "posix_capacity_gb": posix_gb,
    }
    if storage_backends is not None:
        connector_config["storage_backends"] = storage_backends

    entry = {
        "ucm_connector_name": store_name,
        "ucm_connector_config": connector_config,
    }
    if module_path is not None:
        entry["ucm_connector_module_path"] = module_path

    conn = cls.__new__(cls)
    conn._vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            world_size=world_size,
        )
    )
    conn.tp_size = tp_size
    conn.is_mla = is_mla
    conn.unique_id = "engine"
    conn._gc_owner = gc_owner
    conn.connector_configs = [entry]
    return conn


def _metadata(allocations: list[tuple[int, int]]) -> dict:
    """Handshake metadata keyed by (pp_rank, 0), as vLLM delivers it."""
    return {
        (rank, 0): {
            "block_size": 12288 + rank,
            "shard_size": 4096,
            "layer_start": start,
            "layer_count": count,
        }
        for rank, (start, count) in enumerate(allocations)
    }


# --------------------------------------------------------------------------
# stage naming / directories
# --------------------------------------------------------------------------


def test_stage_name_encodes_layer_allocation():
    cls, _, _ = _load_connector_class()

    assert cls._pp_stage_name(1, 4, 4) == "pp_1_l4-4"
    assert cls._pp_stage_name(0, 0, 2) == "pp_0_l0-2"


def test_stage_name_separates_repartitioned_stages():
    """The 4,4,4 -> 2,4,6 case: stage 1 keeps 4 layers but starts at 2."""
    cls, _, _ = _load_connector_class()

    before = cls._pp_stage_name(1, 4, 4)
    after = cls._pp_stage_name(1, 2, 4)

    assert before != after


def test_stage_paths_creates_layer_scoped_directory():
    cls, _, fake_os = _load_connector_class()

    paths = cls._pp_stage_paths(BACKEND, 1, 4, 4)

    assert paths == [f"{BACKEND}/pp_1_l4-4"]
    assert fake_os.path.created == [f"{BACKEND}/pp_1_l4-4"]


def test_stage_paths_do_not_reuse_directory_after_repartition():
    cls, _, fake_os = _load_connector_class()

    cls._pp_stage_paths(BACKEND, 1, 4, 4)
    cls._pp_stage_paths(BACKEND, 1, 2, 4)

    assert fake_os.path.created == [
        f"{BACKEND}/pp_1_l4-4",
        f"{BACKEND}/pp_1_l2-4",
    ]


def test_stage_paths_is_idempotent_for_existing_directory():
    cls, _, fake_os = _load_connector_class(existing={BACKEND, f"{BACKEND}/pp_0_l0-4"})

    paths = cls._pp_stage_paths(BACKEND, 0, 0, 4)

    assert paths == [f"{BACKEND}/pp_0_l0-4"]
    # exist_ok=True: an already present stage directory is reused, not an error.
    assert fake_os.path.created == []


def test_stage_paths_rejects_empty_root():
    cls, _, _ = _load_connector_class()

    with pytest.raises(ValueError, match="nonempty shared Posix roots"):
        cls._pp_stage_paths("", 0, 0, 4)


def test_stage_paths_rejects_missing_root():
    cls, _, _ = _load_connector_class(existing={BACKEND})

    with pytest.raises(FileNotFoundError, match="does not exist"):
        cls._pp_stage_paths("/data/absent", 0, 0, 4)


def test_stage_paths_supports_multiple_roots():
    cls, _, fake_os = _load_connector_class(existing={"/data/a", "/data/b"})

    paths = cls._pp_stage_paths("/data/a:/data/b", 3, 6, 2)

    assert paths == ["/data/a/pp_3_l6-2", "/data/b/pp_3_l6-2"]
    assert fake_os.path.created == ["/data/a/pp_3_l6-2", "/data/b/pp_3_l6-2"]


# --------------------------------------------------------------------------
# _configure_pp_store
# --------------------------------------------------------------------------


def test_configure_pp_store_splits_budget_per_stage():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2, world_size=8, tp_size=4, posix_gb=1024)
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    conn._configure_pp_store(config, 1, 4, 4)

    # Each stage gets 16 GiB for each of its four local workers.
    assert config["cache_buffer_capacity_gb"] == 64
    # Disk capacity is split across all PP stages, not just the local ones.
    assert config["posix_capacity_gb"] == 512
    assert config["storage_backends"] == [f"{BACKEND}/pp_1_l4-4"]
    assert config["local_rank_size"] == 4


@pytest.mark.parametrize(
    "node_rank,pp_rank,local_stage_ranks", [(0, 0, 4), (0, 1, 2), (1, 1, 2), (1, 2, 4)]
)
def test_configure_pp_store_counts_only_stage_workers_on_the_node(
    node_rank, pp_rank, local_stage_ranks
):
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=3, world_size=6, tp_size=2)
    parallel = conn._vllm_config.parallel_config
    parallel.prefill_context_parallel_size = 2
    parallel.distributed_executor_backend = "mp"
    parallel.nnodes_within_dp = 2
    parallel.node_rank_within_dp = node_rank
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    conn._configure_pp_store(config, pp_rank, pp_rank * 4, 4)

    assert config["local_rank_size"] == local_stage_ranks
    assert config["cache_buffer_capacity_gb"] == local_stage_ranks * 16


def test_hla_pp_store_uses_only_its_workers_on_a_split_stage():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=3, world_size=6, tp_size=4)
    parallel = conn._vllm_config.parallel_config
    parallel.distributed_executor_backend = "mp"
    parallel.nnodes_within_dp = 2
    parallel.node_rank_within_dp = 1
    conn.pp_rank = 1
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    hla_path = CONNECTOR_PATH.with_name("hla_connector.py")
    hla_class = next(
        node
        for node in ast.parse(hla_path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef)
        and node.name == "UCMHybridLinearAttentionConnector"
    )
    method = next(
        node
        for node in hla_class.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_configure_host_cache_for_stage"
    )
    scope = cls._configure_pp_store.__globals__.copy()
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(hla_path), "exec"),
        scope,
    )
    scope[method.name](conn, config)

    assert config["local_rank_size"] == 2
    assert config["cache_buffer_capacity_gb"] == 32
    assert config["unique_id"] == "engine_pp1"


def test_configure_pp_store_counts_odd_local_stage_workers():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=5, world_size=5, tp_size=4)
    parallel = conn._vllm_config.parallel_config
    parallel.distributed_executor_backend = "mp"
    parallel.nnodes_within_dp = 4
    parallel.node_rank_within_dp = 1
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    conn._configure_pp_store(config, 1, 8, 8)

    assert config["local_rank_size"] == 3


def test_configure_pp_store_uses_stage_workers_on_middle_node():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=5, world_size=10, tp_size=6, per_rank_gib=12)
    parallel = conn._vllm_config.parallel_config
    parallel.distributed_executor_backend = "mp"
    parallel.nnodes_within_dp = 3
    parallel.node_rank_within_dp = 1
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    conn._configure_pp_store(config, 2, 8, 4)

    assert config["local_rank_size"] == 6
    assert config["cache_buffer_capacity_gb"] == 72


def test_configure_pp_store_namespaces_cache_id_by_layer_allocation():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls)
    before = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])
    after = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    conn._configure_pp_store(before, 1, 4, 4)
    conn._configure_pp_store(after, 1, 2, 4)

    assert before["unique_id"] == "engine_pp_1_l4-4"
    assert after["unique_id"] == "engine_pp_1_l2-4"


def test_configure_pp_store_rejects_zero_buffer_capacity():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2, world_size=8, tp_size=4, per_rank_gib=0)
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    with pytest.raises(ValueError, match="cache_rank_capacity_gb must be an integer"):
        conn._configure_pp_store(config, 0, 0, 4)


def test_configure_pp_store_rejects_zero_posix_capacity():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=4, posix_gb=3)
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    with pytest.raises(ValueError, match="posix_capacity_gb=3 is too small"):
        conn._configure_pp_store(config, 0, 0, 3)


def test_configure_pp_store_requires_storage_backends():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, storage_backends=None)
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])

    with pytest.raises(ValueError, match="storage_backends"):
        conn._configure_pp_store(config, 0, 0, 4)


def test_configure_pp_store_splits_domain_budget_with_legacy_share_flag_disabled():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, per_rank_gib=1)
    config = copy.deepcopy(conn.connector_configs[0]["ucm_connector_config"])
    config["share_buffer_enable"] = False

    conn._configure_pp_store(config, 0, 0, 4)

    assert config["cache_buffer_capacity_gb"] == 4


# --------------------------------------------------------------------------
# get_handshake_metadata
# --------------------------------------------------------------------------


def test_get_handshake_metadata_is_none_without_pp():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=1)
    conn._is_pp = False

    assert conn.get_handshake_metadata() is None


def test_get_handshake_metadata_publishes_geometry_and_allocation():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls)
    conn._is_pp = True
    conn._pp_store_sizes = {
        "block_size": 12288,
        "shard_size": 4096,
        "layer_start": 4,
        "layer_count": 4,
    }

    assert conn.get_handshake_metadata() == {
        "block_size": 12288,
        "shard_size": 4096,
        "layer_start": 4,
        "layer_count": 4,
    }


# --------------------------------------------------------------------------
# set_xfer_handshake_metadata_pp_aware
# --------------------------------------------------------------------------


def test_handshake_creates_one_store_per_stage():
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2)
    conn._is_pp = True

    conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4), (4, 4)]))

    assert factory.call_count == 2
    assert len(conn._pp_stores) == 2
    assert conn.store is conn._pp_stores[0]


def test_handshake_is_idempotent():
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2)
    conn._is_pp = True
    metadata = _metadata([(0, 4), (4, 4)])

    conn.set_xfer_handshake_metadata_pp_aware(metadata)
    first_stores = list(conn._pp_stores)
    conn.set_xfer_handshake_metadata_pp_aware(metadata)

    # A re-sent handshake after sleep/wake_up must not rebuild (and leak) stores.
    assert factory.call_count == 2
    assert conn._pp_stores == first_stores


def test_handshake_uses_configured_connector_and_module_path():
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(
        cls, pp_size=1, store_name="CustomStore", module_path="custom.store"
    )
    conn._is_pp = True

    conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4)]))

    args = factory.call_args
    assert args.args[0] == "CustomStore"
    assert args.args[2] == "custom.store"


def test_handshake_reports_missing_stage_metadata():
    cls, _, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2)
    conn._is_pp = True

    # Stage 0 is complete, stage 1 never reported.
    with pytest.raises(ValueError, match=r"PP stage 1, worker coordinates zero"):
        conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4)]))


def test_handshake_requires_layer_allocation():
    """Without the allocation the scheduler cannot name the stage directory."""
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=1)
    conn._is_pp = True
    metadata = {(0, 0): {"block_size": 12288, "shard_size": 4096}}

    with pytest.raises(ValueError, match="missing required fields:.*layer_start"):
        conn.set_xfer_handshake_metadata_pp_aware(metadata)

    assert factory.call_count == 0


def test_handshake_keeps_layer_allocation_out_of_store_config():
    """layer_start/layer_count are scheduler inputs, not store options."""
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=1)
    conn._is_pp = True

    conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4)]))

    store_config = factory.call_args.args[1]
    assert "layer_start" not in store_config
    assert "layer_count" not in store_config


def test_handshake_only_pp0_keeps_cache_pipeline():
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=2)
    conn._is_pp = True

    conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4), (4, 4)]))

    pp0_config = factory.call_args_list[0].args[1]
    pp1_config = factory.call_args_list[1].args[1]
    # PP0 keeps the configured Cache|Posix pipeline and owns hit decisions.
    assert pp0_config["store_pipeline"] == "Cache|Posix"
    # Later stages are Posix-only: they serve GC and hotness, never hits.
    assert pp1_config["store_pipeline"] == "Posix"
    assert pp1_config["unique_id"] == "engine_pp_1_l4-4"
    assert pp1_config["storage_backends"] == [f"{BACKEND}/pp_1_l4-4"]
    # Geometry comes from the handshake, not from a per-layer size estimate.
    assert pp1_config["block_size"] == 12289
    assert pp1_config["shard_size"] == 4096


def test_handshake_is_noop_without_pp():
    cls, factory, _ = _load_connector_class()
    conn = _make_connector(cls, pp_size=1)
    conn._is_pp = False

    conn.set_xfer_handshake_metadata_pp_aware(_metadata([(0, 4)]))

    assert factory.call_count == 0


# --------------------------------------------------------------------------
# Hits require every PP stage to hold the block
# --------------------------------------------------------------------------


def _store_with_hit(hit: int):
    return SimpleNamespace(lookup_on_prefix=lambda block_ids: hit)


def _lookup_connector(hits: list[int]):
    """Build a connector whose stage stores report the hit indices."""
    cls, _, _ = _load_connector_class()
    connector = cls.__new__(cls)
    stores = [_store_with_hit(hit) for hit in hits]
    connector.store = stores[0]
    connector._pp_stores = stores
    connector._is_pp = True
    # _lookup_one_stage lives on the base class, which is not extracted here.
    connector._lookup_one_stage = lambda store, block_ids: store.lookup_on_prefix(
        block_ids
    )
    # shutdown() releases the async-load event, which this fixture never binds.
    connector._release_bound_async_load_event = lambda: None
    return connector


def _direct_lookup_connector(hit: int):
    """Build a non-PP connector, which keeps the base single-store lookup."""
    cls = _load_direct_class()
    connector = cls.__new__(cls)
    connector.store = _store_with_hit(hit)
    connector._rank_consistency = SimpleNamespace(
        lookup_on_prefix=lambda store, block_ids: store.lookup_on_prefix(block_ids)
    )
    return connector


def test_lookup_reports_the_minimum_hit_across_stages():
    connector = _lookup_connector([5, 5, 5])
    try:
        assert connector._lookup_all_stages([b"k"] * 8) == 5
    finally:
        connector.shutdown()

    connector = _lookup_connector([5, 2, 4])
    try:
        assert connector._lookup_all_stages([b"k"] * 8) == 2
    finally:
        connector.shutdown()


def test_lookup_queries_every_stage_in_parallel():
    hits = [5, 2, 4]
    connector = _lookup_connector(hits)
    try:
        assert connector._lookup_all_stages([b"k"] * 8) == 2
        pool = connector._lookup_pool
        assert pool is not None
        # One worker per stage, so the remote queries overlap.
        assert pool._max_workers == len(hits)
        # The same pool is reused across lookups (threads are not per-call).
        assert connector._lookup_all_stages([b"k"] * 8) == 2
        assert connector._lookup_pool is pool
    finally:
        connector.shutdown()
    assert connector._lookup_pool is None


def test_lookup_misses_when_any_stage_misses():
    """PP0 holds the block, PP1 does not -> the block must not be a hit."""
    connector = _lookup_connector([7, -1])
    try:
        assert connector._lookup_all_stages([b"k"] * 8) == -1
    finally:
        connector.shutdown()

    connector = _lookup_connector([-1, 7])
    assert connector._lookup_all_stages([b"k"] * 8) == -1


def test_lookup_stops_early_only_on_a_full_miss():
    calls: list[int] = []

    def make(hit: int, index: int):
        def lookup(block_ids):
            calls.append(index)
            return hit

        return SimpleNamespace(lookup_on_prefix=lookup)

    cls, _, _ = _load_connector_class()
    connector = cls.__new__(cls)
    connector._is_pp = True
    connector._lookup_one_stage = lambda store, block_ids: store.lookup_on_prefix(
        block_ids
    )
    connector.store = make(0, 0)
    connector._pp_stores = [make(0, 0), make(9, 1)]

    # PP0 hitting the first block is not a final answer: a later stage can
    # still miss everything, which makes the common prefix empty.
    assert connector._lookup_all_stages([b"k"] * 8) == 0
    assert calls == [0, 1]

    calls.clear()
    connector._pp_stores = [make(0, 0), make(0, 1), make(-1, 2)]
    # A later stage hitting only the first block must not stop the scan before
    # the stage that misses everything is reached.
    assert connector._lookup_all_stages([b"k"] * 8) == -1
    assert calls == [0, 1, 2]

    calls.clear()
    connector._pp_stores = [make(-1, 0), make(9, 1)]
    # A full miss on PP0 stops the scan before its successors are queried.
    assert connector._lookup_all_stages([b"k"] * 8) == -1
    assert calls == [0]


def test_lookup_without_pp_uses_the_single_store():
    connector = _direct_lookup_connector(3)

    assert connector._lookup_all_stages([b"k"] * 4) == 3


def test_lookup_propagates_store_errors():
    """The caller records the error and treats the lookup as a miss."""

    def boom(block_ids):
        raise OSError("posix lookup failed")

    cls, _, _ = _load_connector_class()
    connector = cls.__new__(cls)
    connector._is_pp = True
    connector._lookup_one_stage = lambda store, block_ids: store.lookup_on_prefix(
        block_ids
    )
    connector.store = _store_with_hit(3)
    connector._pp_stores = [_store_with_hit(3), SimpleNamespace(lookup_on_prefix=boom)]
    connector._release_bound_async_load_event = lambda: None

    try:
        with pytest.raises(OSError, match="posix lookup failed"):
            connector._lookup_all_stages([b"k"] * 4)
    finally:
        connector.shutdown()


def test_partial_stage_load_error_still_surfaces_as_a_safety_net():
    """Even with intersection a block can be evicted between lookup and load;
    that stage load error must still reach vLLM exactly once."""
    cls = _load_direct_class()
    connector = cls.__new__(cls)
    connector._invalid_block_ids = set()

    connector._record_load_error("connector_load_wait_errors_total", [7])

    assert connector.get_block_ids_with_load_errors() == {7}
    # vLLM consumed the report; the same block must not be reported twice.
    assert connector.get_block_ids_with_load_errors() == set()


# --------------------------------------------------------------------------
# CP + PP uses the layer-wise parent
# --------------------------------------------------------------------------


def test_cp_connector_accepts_pp_and_reaches_layerwise_parent():
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig"))
    cp_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMCPConnector"
    )
    init = next(
        node
        for node in cp_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )

    class ParentReached(RuntimeError):
        pass

    class Parent:
        def __init__(self, *args):
            raise ParentReached("layerwise parent reached")

    node = ast.ClassDef(
        name="CPUnderTest",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=[init],
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    namespace = {"Parent": Parent}
    exec(
        compile(ast.fix_missing_locations(module), str(CONNECTOR_PATH), "exec"),
        namespace,
    )
    config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
    with pytest.raises(ParentReached, match="layerwise parent reached"):
        namespace["CPUnderTest"](config, None)


# --------------------------------------------------------------------------
# Store keys follow the TP rank, not the global rank
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tp_size,global_rank,is_mla,rekeyed",
    [
        (2, 0, False, False),  # stage 0, TP rank 0
        (2, 1, False, True),  # stage 0, TP rank 1
        (2, 2, False, False),  # stage 1, TP rank 0: global rank 2 must not re-key
        (2, 3, False, True),  # stage 1, TP rank 1
        (1, 1, False, False),  # stage 1 with TP=1
        (2, 3, True, False),  # MLA keys are shared by every rank
    ],
)
def test_store_keys_follow_tp_rank_not_global_rank(
    tp_size, global_rank, is_mla, rekeyed
):
    cls, _, _ = _load_connector_class()
    connector = cls.__new__(cls)
    connector.tp_size = tp_size
    connector.tp_rank = global_rank
    connector.is_mla = is_mla
    connector.request_hasher = lambda block_id: b"rank-" + block_id
    keys = [b"a", b"b"]

    store_keys = connector._rank_store_block_ids(keys)

    assert store_keys == ([b"rank-a", b"rank-b"] if rekeyed else keys)


def test_dspark_draft_shards_load_and_save_without_attention_hooks():
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMLayerWiseConnector"
    )
    cls.bases = [ast.copy_location(ast.Name(id="Base", ctx=ast.Load()), cls)]
    cls.body = [
        node
        for node in cls.body
        if getattr(node, "name", None)
        in {"_dspark_draft_layers", "finish_forward", "wait_for_save"}
    ]
    base = type("Base", (), {"finish_forward": lambda self: None})
    layout_type = type("MiniMaxM3KVCacheLayout", (), {})
    namespace = {
        "Base": base,
        "MiniMaxM3KVCacheLayout": layout_type,
        "time": SimpleNamespace(perf_counter=lambda: 1),
        "ucmmetrics": MagicMock(),
    }
    exec(
        compile(ast.Module(body=[cls], type_ignores=[]), "<dspark>", "exec"), namespace
    )
    connector = namespace["UCMLayerWiseConnector"]()
    connector._vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark")
    )
    connector.kv_cache_layout = layout_type()
    connector.kv_cache_layout.num_hidden_layers = 60
    connector.layer_name_to_id = {
        f"model.layers.{layer_id}.self_attn.attn": layer_id
        for layer_id in range(30, 65)
    }
    connector.load_tasks = {60: {"req": object()}}
    loaded = []

    def wait(name):
        layer_id = connector.layer_name_to_id[name]
        loaded.append(layer_id)
        connector.load_tasks.pop(layer_id)
        if layer_id < 64:
            connector.load_tasks[layer_id + 1] = {"req": object()}

    connector.wait_for_layer_load = wait
    connector.finish_forward()
    assert loaded == list(range(60, 65))
    assert not connector.load_tasks

    connector._dumped_layer_ids = set(range(30, 60))
    saved = []

    def save(name, *args):
        layer_id = connector.layer_name_to_id[name]
        saved.append(layer_id)
        connector._dumped_layer_ids.add(layer_id)

    connector.save_kv_layer = save
    connector._pending_dump_tasks = []
    connector._poll_pending_dump_tasks = lambda: None
    connector._layerwise_save_bytes = 0
    connector._connector_metadata = None
    connector.wait_for_save()
    connector.wait_for_save()
    assert saved == list(range(60, 65))
    assert connector._dumped_layer_ids == set(range(30, 65))


def test_dispatcher_forwards_finish_forward():
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UCMConnector"
    )
    method = next(
        node for node in cls.body if getattr(node, "name", None) == "finish_forward"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), "<dispatch>", "exec"),
        namespace,
    )
    child = SimpleNamespace(finish_forward=MagicMock())
    namespace["finish_forward"](SimpleNamespace(connector=child))
    child.finish_forward.assert_called_once_with()
