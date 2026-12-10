"""Export the byte layout of vLLM KV caches after Posix Store setup."""

import hashlib
import itertools
import json
import logging
import os
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

logger = logging.getLogger(__name__)
POSIX_PIPELINES = ("Cache|Posix", "Posix")
METADATA_DIRECTORY = ".ucm_kv_metadata"
# Typed encodings understood by the offline checker for schema_version 1.
NUMERIC_DTYPES = {
    "torch.bfloat16",
    "torch.float16",
    "torch.float32",
    "torch.float64",
    "torch.float8_e4m3fn",
    "torch.float8_e5m2",
    "torch.float8_e4m3fnuz",
    "torch.float8_e5m2fnuz",
    "torch.float8_e8m0fnu",
    "torch.bool",
    "torch.int16",
    "torch.int32",
    "torch.int64",
    "torch.int8",
}
SPEC_FIELDS = (
    "block_size",
    "storage_block_size",
    "tokens_per_state",
    "dtype",
    "head_size",
    "num_kv_heads",
    "scale_dim",
    "scale_dtype",
    "cache_dtype_str",
    "model_version",
    "state_content_size_bytes",
    "page_size_bytes",
    "unpadded_page_size_bytes",
    "page_size_padded",
    "sliding_window",
    "prefix_cacheable",
    "prefix_replay_tokens",
    "kv_quant_mode",
    "cache_sparse_sfa_c8",
    "cache_sparse_sfa_turboquant",
    "cache_sparse_li_c8",
    "cache_sparse_li_c4",
    "is_quantized",
)


def _spec_metadata(spec):
    result = {"type": f"{type(spec).__module__}.{type(spec).__qualname__}"}
    for field in SPEC_FIELDS:
        value = getattr(spec, field, None)
        if value is not None:
            result[field] = (
                value if isinstance(value, (bool, int, float, str)) else str(value)
            )
    return result


def _views(kv_caches, group):
    """Keep typed aliases even when the transfer uses a whole-page byte view."""
    result = []
    nested = getattr(group.kv_cache_spec, "kv_cache_specs", None)
    for name in group.layer_names:
        value = kv_caches[name]
        tensors = value if isinstance(value, (tuple, list)) else (value,)
        spec = nested[name] if nested else group.kv_cache_spec
        for component, tensor in enumerate(tensors):
            blocks = (
                (tensor[0], tensor[1])
                if tensor.dim() == 5 and tensor.shape[0] == 2
                else (tensor,)
            )
            for part, block_view in enumerate(blocks):
                width = int(block_view.element_size())
                dtype = str(block_view.dtype)
                packed_float8 = "float8" in dtype and (
                    getattr(spec, "model_version", None)
                    in ("deepseek_v4", "deepseek_v41")
                    or getattr(spec, "cache_dtype_str", None)
                    in ("fp8_ds_mla", "nvfp4_ds_mla")
                )
                result.append(
                    {
                        "name": name,
                        "component": f"{component}.{part}",
                        "dtype": dtype,
                        "element_bytes": width,
                        "shape": list(block_view.shape),
                        "stride_bytes": [int(n) * width for n in block_view.stride()],
                        "storage_offset_bytes": int(block_view.storage_offset())
                        * width,
                        "storage_id": f"{block_view.device}:{block_view.untyped_storage().data_ptr()}",
                        "address": int(block_view.data_ptr()),
                        "numeric": not packed_float8 and dtype in NUMERIC_DTYPES,
                    }
                )
    return result


def _view_ranges(view):
    """Yield dense runs in block zero, preserving holes in strided views."""
    if not all(view["shape"]):
        return
    dimensions = sorted(
        (stride, size)
        for stride, size in zip(view["stride_bytes"][1:], view["shape"][1:])
        if size > 1
    )
    length = view["element_bytes"]
    while dimensions and dimensions[0][0] == length:
        _, size = dimensions.pop(0)
        length *= size
    for indices in itertools.product(*(range(size) for _, size in dimensions)):
        start = view["address"] + sum(
            i * stride for i, (stride, _) in zip(indices, dimensions)
        )
        yield start, start + length


def _union_size(ranges):
    total, end = 0, -1
    for start, stop in sorted(ranges):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def _segment_regions(views, start, size, block_stride):
    all_ranges, numeric = [], {}
    stop = start + size
    for view in views:
        if view["stride_bytes"][0] != block_stride:
            continue
        for lo, hi in _view_ranges(view):
            lo, hi = max(start, lo), min(stop, hi)
            if hi <= lo:
                continue
            all_ranges.append((lo - start, hi - start))
            if view["numeric"]:
                width = view["element_bytes"]
                if (lo - view["address"]) % width or (hi - lo) % width:
                    raise ValueError(f"Unaligned typed KV region for {view['name']}")
                numeric.setdefault(
                    (lo, hi, view["dtype"]),
                    {
                        "offset_bytes": lo - start,
                        "size_bytes": hi - lo,
                        "dtype": view["dtype"],
                        "name": view["name"],
                        "component": view["component"],
                    },
                )
    regions = [numeric[key] for key in sorted(numeric)]
    end = 0
    for region in regions:
        if region["offset_bytes"] < end:
            raise ValueError("Overlapping typed KV aliases need an explicit decoder")
        end = region["offset_bytes"] + region["size_bytes"]
    known = sum(region["size_bytes"] for region in regions)
    described = _union_size(all_ranges)
    if size and not described:
        raise ValueError("No registered KV view covers the Store segment")
    return regions, described - known, size - described


def build_fawa_metadata(connector, label, store_config):
    """Use the connector's exact segment sizes and ordering for one record."""
    group_ids = connector.fa_group_ids if label == "FA" else connector.window_group_ids
    groups, segments, offset = [], [], 0
    for group_id in group_ids:
        layout = connector.group_layouts.get(group_id)
        meta = connector.group_metas[group_id]
        if layout is None or not meta.tail_tokens:
            continue
        group = connector._kv_cache_config.kv_cache_groups[group_id]
        views = _views(connector.kv_caches, group)
        specs = getattr(group.kv_cache_spec, "kv_cache_specs", None)
        groups.append(
            {
                "group_id": group_id,
                "token_block_size": meta.token_block_size,
                "tail_tokens": meta.tail_tokens,
                "tail_blocks": meta.tail_blocks,
                "specs": {
                    name: _spec_metadata(specs[name] if specs else group.kv_cache_spec)
                    for name in group.layer_names
                },
                "registered_views": views,
            }
        )
        sizes = layout.segment_tensor_size_list(
            meta.tail_tokens // meta.tail_blocks, meta.token_block_size
        )
        token_offset = (
            meta.token_block_size - meta.tail_tokens
            if label == "WA" and meta.tail_blocks == 1
            else 0
        )
        for tail_block in range(meta.tail_blocks):
            for column, size in enumerate(sizes):
                source = int(layout.base_ptrs[column]) + (
                    token_offset
                    * int(layout.tensor_block_sizes[column])
                    // meta.token_block_size
                ) * int(layout.tensor_token_strides[column])
                size = int(size)
                regions, opaque, padding = _segment_regions(
                    views, source, size, int(layout.block_strides[column])
                )
                segments.append(
                    {
                        "group_id": group_id,
                        "tail_block": tail_block,
                        "transfer_view": column,
                        "name": layout.view_meta[column]["name"],
                        "file_offset_bytes": offset,
                        "size_bytes": size,
                        "source_address_block_zero": source,
                        "source_block_stride_bytes": int(layout.block_strides[column]),
                        "regions": regions,
                        "opaque_bytes": opaque,
                        "padding_bytes": padding,
                    }
                )
                offset += size
    if [segment["size_bytes"] for segment in segments] != list(
        store_config["tensor_size_list"]
    ):
        raise ValueError("KV metadata segments differ from Store tensor_size_list")
    config = connector._vllm_config
    packages = {}
    for package in ("uc-manager", "vllm", "vllm-ascend", "torch"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    parallel = config.parallel_config
    pipeline = str(store_config.get("store_pipeline", ""))
    pp_size, pp_rank = _pp_info(config)
    return {
        "schema_version": 1,
        "connector": type(connector).__name__,
        "model": config.model_config.model,
        "model_dtype": str(config.model_config.dtype),
        "cache_dtype": config.cache_config.cache_dtype,
        "indexer_kv_dtype": getattr(
            getattr(config, "attention_config", None), "indexer_kv_dtype", None
        ),
        "byte_order": sys.byteorder,
        "packages": packages,
        "runtime": {
            "engine_id": str(connector.engine_id),
            "rank": parallel.rank,
            "dp_rank": parallel.data_parallel_rank,
            "tp_size": parallel.tensor_parallel_size,
            "pcp_size": getattr(parallel, "prefill_context_parallel_size", 1),
            "dcp_size": getattr(parallel, "decode_context_parallel_size", 1),
            "pp_size": pp_size,
            "pp_rank": pp_rank,
        },
        "hash_block_tokens": connector.hash_block_size,
        "excluded_group_ids": sorted(connector.transient_group_ids),
        "store": {
            "label": label,
            "pipeline": pipeline,
            "storage_backends": store_config.get("storage_backends", []),
            "data_dir_shard_bytes": int(store_config.get("data_dir_shard_bytes", 3)),
            "layerwise": False,
            "shard_size_bytes": int(store_config.get("shard_size", 0)),
            "block_size_bytes": int(store_config.get("block_size", 0)),
        },
        "identity": dict(
            zip(("namespace", "digest"), _metadata_identity(connector, label))
        ),
        "groups": groups,
        "segments": segments,
    }


def _pp_info(config):
    parallel = config.parallel_config
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    pp_rank = int(getattr(parallel, "pipeline_parallel_rank", 0))
    if pp_size > 1:
        try:
            from vllm.distributed.parallel_state import get_pp_group

            pp_rank = int(get_pp_group().rank_in_group)
        except Exception:
            pass
    return pp_size, pp_rank


def _metadata_identity(connector, label):
    """Stable identity for a worker/store, independent of process lifetime."""
    from ucm.integration.vllm.ucm_connector import build_kv_hash_meta

    config = connector._vllm_config
    parallel = config.parallel_config
    meta = build_kv_hash_meta(config, int(getattr(parallel, "rank", 0)))
    pp_size, pp_rank = _pp_info(config)
    meta += (
        f":label={label}"
        f":dpr={parallel.data_parallel_rank}"
        f":pp={pp_size}"
        f":ppr={pp_rank}"
        f":cache={getattr(getattr(config, 'cache_config', None), 'cache_dtype', None)}"
        f":quant={getattr(getattr(config, 'model_config', None), 'quantization', None)}"
    )
    digest = hashlib.sha256(meta.encode("utf-8")).hexdigest()[:16]
    return meta, digest


def _common_metadata(connector, label, store_config, *, layerwise):
    config = connector._vllm_config
    packages = {}
    for package in ("uc-manager", "vllm", "vllm-ascend", "torch"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    parallel = config.parallel_config
    pipeline = str(store_config.get("store_pipeline", ""))
    pp_size, pp_rank = _pp_info(config)
    return {
        "schema_version": 1,
        "connector": type(connector).__name__,
        "model": config.model_config.model,
        "model_dtype": str(config.model_config.dtype),
        "cache_dtype": config.cache_config.cache_dtype,
        "indexer_kv_dtype": getattr(
            getattr(config, "attention_config", None), "indexer_kv_dtype", None
        ),
        "byte_order": sys.byteorder,
        "packages": packages,
        "runtime": {
            "engine_id": str(getattr(connector, "engine_id", "")),
            "rank": parallel.rank,
            "dp_rank": parallel.data_parallel_rank,
            "tp_size": parallel.tensor_parallel_size,
            "pcp_size": getattr(parallel, "prefill_context_parallel_size", 1),
            "dcp_size": getattr(parallel, "decode_context_parallel_size", 1),
            "pp_size": pp_size,
            "pp_rank": pp_rank,
        },
        "hash_block_tokens": int(getattr(connector, "hash_block_size", 0)),
        "excluded_group_ids": sorted(getattr(connector, "transient_group_ids", ())),
        "store": {
            "label": label,
            "pipeline": pipeline,
            "storage_backends": store_config.get("storage_backends", []),
            "data_dir_shard_bytes": int(store_config.get("data_dir_shard_bytes", 3)),
            "layerwise": bool(layerwise),
            "shard_size_bytes": int(store_config.get("shard_size", 0)),
            "block_size_bytes": int(store_config.get("block_size", 0)),
        },
        "identity": dict(
            zip(("namespace", "digest"), _metadata_identity(connector, label))
        ),
        "groups": [],
        "segments": [],
    }


def build_layout_metadata(connector, label, store_config, layout):
    """Best-effort metadata for UCMDirect/HLA stores.

    The layout exposes column sizes but not the FAWA per-region typed aliases.
    Keep one segment per column and mark the bytes opaque; the offline checker
    will report them as opaque rather than guessing a dtype.
    """
    sizes = [int(size) for size in store_config["tensor_size_list"]]
    layout_sizes = layout.tensor_size_list
    layerwise = bool(getattr(layout, "use_layerwise", False))
    metadata = _common_metadata(connector, label, store_config, layerwise=layerwise)
    kv_cache_config = getattr(connector, "_kv_cache_config", None) or getattr(
        layout, "kv_cache_config", None
    )
    if kv_cache_config is not None:
        for gid, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
            specs = getattr(group.kv_cache_spec, "kv_cache_specs", None)
            try:
                views = _views(connector.kv_caches, group)
            except Exception:
                views = []
            metadata["groups"].append(
                {
                    "group_id": gid,
                    "token_block_size": int(
                        getattr(group.kv_cache_spec, "block_size", 0)
                    ),
                    "specs": {
                        name: _spec_metadata(
                            specs[name] if specs else group.kv_cache_spec
                        )
                        for name in group.layer_names
                    },
                    "registered_views": views,
                }
            )
    base_ptrs = getattr(layout, "base_ptrs", None)
    strides = getattr(layout, "block_stride_lists", None)
    flat_ptrs = base_ptrs.reshape(-1).tolist() if base_ptrs is not None else []
    flat_strides = strides.reshape(-1).tolist() if strides is not None else []
    offset = 0
    for column, size in enumerate(sizes):
        # Only the first logical block has registered block-zero pointers.
        layout_column = column < len(layout_sizes) and size == layout_sizes[column]
        metadata["segments"].append(
            {
                "group_id": None,
                "tail_block": 0,
                "transfer_view": column,
                "name": f"column_{column}",
                "file_offset_bytes": offset,
                "size_bytes": size,
                "source_address_block_zero": (
                    int(flat_ptrs[column])
                    if layout_column and column < len(flat_ptrs)
                    else 0
                ),
                "source_block_stride_bytes": (
                    int(flat_strides[column])
                    if layout_column and column < len(flat_strides)
                    else 0
                ),
                "regions": [],
                "opaque_bytes": size,
                "padding_bytes": 0,
            }
        )
        offset += size
    expected = int(
        store_config["shard_size"] if layerwise else store_config["block_size"]
    )
    if offset > expected:
        raise ValueError("KV metadata layout sizes exceed the Store record size")
    return metadata


def _write_backend_metadata(metadata):
    """Publish a complete JSON independently on each configured backend."""
    store = metadata["store"]
    name = f"kv-cache-{store['label']}-{metadata['identity']['digest']}.json"
    paths = []
    for backend in store["storage_backends"]:
        directory = Path(backend) / METADATA_DIRECTORY
        path = directory / name
        try:
            directory.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
            ) as output:
                temporary = Path(output.name)
                try:
                    json.dump(metadata, output, separators=(",", ":"))
                    output.write("\n")
                    output.close()
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Failed to write KV cache metadata to %s: %s", path, error)
            continue
        paths.append(path)
    return paths


def _is_metadata_writer(connector, store_config):
    """Choose one worker per pipeline stage for shared Posix metadata."""
    if store_config.get("store_pipeline") not in POSIX_PIPELINES:
        return False

    parallel = connector._vllm_config.parallel_config
    if parallel.data_parallel_rank != 0:
        return False

    if parallel.tensor_parallel_size > 1:
        from vllm.distributed.parallel_state import get_tp_group

        if get_tp_group().rank_in_group != 0:
            return False

    if getattr(parallel, "prefill_context_parallel_size", 1) > 1:
        from vllm.distributed.parallel_state import get_pcp_group

        return get_pcp_group().rank_in_group == 0
    return True


def write_layout_metadata(connector, label, store_config, layout):
    if not _is_metadata_writer(connector, store_config):
        return []
    return _write_backend_metadata(
        build_layout_metadata(connector, label, store_config, layout)
    )


def write_fawa_metadata(connector, label, store_config):
    if not _is_metadata_writer(connector, store_config):
        return []
    return _write_backend_metadata(build_fawa_metadata(connector, label, store_config))
