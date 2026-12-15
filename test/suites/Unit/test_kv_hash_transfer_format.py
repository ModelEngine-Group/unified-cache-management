"""CPU-only checks that the transfer format is part of the KV key namespace.

Whole-block stores one aligned shard per block, layer-wise one shard per
layer. The two layouts only coincide when every layer is a multiple of the
Store I/O alignment, so a block written in one format must never be looked
up in the other, with or without PP.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
CONNECTOR_PATH = ROOT / "ucm/integration/vllm/ucm_connector.py"
HASHER_PATH = ROOT / "ucm/integration/vllm/request_hasher.py"


def _load_request_hasher():
    """Execute the pure-Python hasher module without importing ``ucm``."""
    namespace = {"__name__": "request_hasher"}
    source = HASHER_PATH.read_text(encoding="utf-8-sig")
    exec(compile(source, str(HASHER_PATH), "exec"), namespace)
    return namespace["RequestHasher"]


def _load_build_kv_hash_meta():
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_kv_hash_meta"
    )
    namespace = {
        "_get_sparse_c8_flags": lambda config: (False, False),
        "request_hasher_module": SimpleNamespace(
            _layout_source_digest=lambda: "layout"
        ),
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(CONNECTOR_PATH), "exec"),
        namespace,
    )
    return namespace["build_kv_hash_meta"]


def _config(extra_config):
    """``extra_config`` is what the dispatcher leaves in ``kv_transfer_config``."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(model="org/model", dtype="bfloat16"),
        speculative_config=None,
        additional_config={},
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra_config),
    )


def _request():
    return SimpleNamespace(
        all_token_ids=list(range(16)),
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )


@pytest.mark.parametrize(
    "extra_config",
    [
        None,  # connector built without the dispatcher
        {},  # use_layerwise defaults to true
        {"use_layerwise": True},
        {"UCM_CONFIG_FILE": "/etc/ucm/ucm.yaml"},  # not resolved yet
    ],
)
def test_layer_wise_namespace_is_unchanged(extra_config):
    build = _load_build_kv_hash_meta()

    meta = build(_config(extra_config), 0)

    assert ":use_layerwise=" not in meta
    assert meta == build(_config({}), 0)


def test_main_kv_dtype_namespace_uses_effective_dtype():
    build = _load_build_kv_hash_meta()
    config = _config({})
    config.model_config.dtype = type(
        "FakeTorchDtype", (), {"__str__": lambda self: "torch.bfloat16"}
    )()
    config.cache_config = SimpleNamespace(cache_dtype="auto")
    auto_meta = build(config, 0)

    config.cache_config.cache_dtype = "bfloat16"
    assert build(config, 0) == auto_meta

    config.cache_config.cache_dtype = "fp8_e4m3"
    fp8_meta = build(config, 0)
    assert fp8_meta != auto_meta
    config.cache_config.kv_cache_dtype_skip_layers = ["1"]
    assert build(config, 0) != fp8_meta


def test_whole_block_namespace_names_its_format():
    build = _load_build_kv_hash_meta()

    meta = build(_config({"use_layerwise": False}), 1)

    assert meta.endswith(":use_layerwise=0")
    assert meta != build(_config({}), 1)


def test_same_tokens_hash_differently_across_formats():
    """Switching use_layerwise on one storage root must not hit the blocks
    the other format wrote."""
    build = _load_build_kv_hash_meta()
    request_hasher_cls = _load_request_hasher()
    block_ids = {}
    for use_layerwise in (True, False):
        meta = build(_config({"use_layerwise": use_layerwise}), 0)
        hasher = request_hasher_cls(meta)
        block_ids[use_layerwise] = hasher.make_request_block_hasher(4)(_request())

    assert len(block_ids[True]) == 4
    assert set(block_ids[True]).isdisjoint(block_ids[False])


def test_dispatcher_publishes_the_launch_config_before_building_connectors():
    """The key namespace is read from kv_connector_extra_config, so every
    connector that builds request hashers must see the resolved config."""
    store_connectors = {
        "UCMDirectConnector",
        "UCMLayerWiseConnector",
        "UCMCPConnector",
        "UCMMockConnector",
        "UCMFAWAConnector",
        "UCMHybridLinearAttentionConnector",
        "UCMHybridLinearAttentionLayerWiseConnector",
    }
    tree = ast.parse(CONNECTOR_PATH.read_text(encoding="utf-8-sig"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UCMConnector"
    )
    init = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    published_at = [
        node.lineno
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0])
        == "vllm_config.kv_transfer_config.kv_connector_extra_config"
    ]
    built_at = [
        node.lineno
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in store_connectors
    ]

    assert published_at and built_at
    assert max(published_at) < min(built_at)
