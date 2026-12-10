"""Export FAWA/UCMDirect/HLA byte layouts and inspect completed Posix files.

Set UCM_KV_CACHE_METADATA=1 to publish one versioned JSON per worker/Store
in each effective Posix backend. The offline CLI requires NumPy.

    python ucm/integration/vllm/kv_cache_metadata.py \
        --metadata /cache/fawa_fa/.ucm_kv_metadata/kv-cache-FA-<digest>.json \
        /cache/fawa_fa

The scanner checks record size, typed numeric regions, and all-zero payloads
in records whose data is opaque.
"""

import argparse
import hashlib
import itertools
import json
import logging
import os
import re
import stat
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)
POSIX_PIPELINES = ("Cache|Posix", "Posix")
METADATA_DIRECTORY = ".ucm_kv_metadata"
CHUNK_BYTES = 1 << 20
BLOCK_NAME = re.compile(r"[0-9a-f]{32}")
SHARD_NAME = re.compile(r"[0-9a-f]{1,5}")

# Unsigned bit representation, sign mask, largest non-NaN encoding, infinity.
FLOAT_FORMATS = {
    "torch.bfloat16": ("u2", 0x7FFF, 0x7F80, 0x7F80),
    "torch.float16": ("u2", 0x7FFF, 0x7C00, 0x7C00),
    "torch.float32": ("u4", 0x7FFFFFFF, 0x7F800000, 0x7F800000),
    "torch.float64": ("u8", 0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000, 0x7FF0000000000000),
    "torch.float8_e4m3fn": ("u1", 0x7F, 0x7E, None),
    "torch.float8_e5m2": ("u1", 0x7F, 0x7C, 0x7C),
    "torch.float8_e4m3fnuz": ("u1", 0xFF, None, None),
    "torch.float8_e5m2fnuz": ("u1", 0xFF, None, None),
    "torch.float8_e8m0fnu": ("u1", 0xFF, 0xFE, None),
}
INTEGER_DTYPES = {
    "torch.int8",
    "torch.int16",
    "torch.int32",
    "torch.int64",
    "torch.bool",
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
                        "numeric": not packed_float8
                        and dtype in (FLOAT_FORMATS.keys() | INTEGER_DTYPES),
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


def write_layout_metadata(connector, label, store_config, layout):
    if store_config.get("store_pipeline") not in POSIX_PIPELINES:
        return []
    return _write_backend_metadata(
        build_layout_metadata(connector, label, store_config, layout)
    )


def write_fawa_metadata(connector, label, store_config):
    if store_config.get("store_pipeline") not in POSIX_PIPELINES:
        return []
    return _write_backend_metadata(build_fawa_metadata(connector, label, store_config))


def _open_record(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def _read_chunk(source, length):
    data = source.read(length)
    if len(data) != length:
        raise ValueError("Short read while inspecting KV file")
    return data


def _all_zero_bytes(source, length):
    for offset in range(0, length, CHUNK_BYTES):
        data = _read_chunk(source, min(CHUNK_BYTES, length - offset))
        if np.frombuffer(data, dtype=np.uint8).any():
            return False
    return True


def _inspect_region(source, position, length, dtype, byte_order):
    code, mask, limit, infinity = FLOAT_FORMATS[dtype]
    word_type = np.dtype(byte_order + code)
    width = word_type.itemsize
    if length % width:
        raise ValueError("KV region size is not aligned to dtype")
    nan_count = inf_count = 0
    first_nan = first_inf = None
    # E8M0 has no zero encoding. The FNUZ formats encode zero only as 0x00.
    all_zero = dtype != "torch.float8_e8m0fnu"
    for chunk_start in range(position, position + length, CHUNK_BYTES):
        data = _read_chunk(source, min(CHUNK_BYTES, position + length - chunk_start))
        bits = np.frombuffer(data, dtype=word_type)
        values = bits if mask == (1 << (8 * width)) - 1 else bits & mask
        if all_zero:
            all_zero = not values.any()
        matches = values == 0x80 if limit is None else values > limit
        count = int(np.count_nonzero(matches))
        if count:
            nan_count += count
            if first_nan is None:
                first_nan = chunk_start + int(matches.argmax()) * width
        if infinity is not None:
            matches = values == infinity
            count = int(np.count_nonzero(matches))
            if count:
                inf_count += count
                if first_inf is None:
                    first_inf = chunk_start + int(matches.argmax()) * width
    return nan_count, inf_count, first_nan, first_inf, all_zero


def inspect_file(metadata, path):
    """Report NaN, Inf, zero-filled data and coverage of one Posix record."""
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported KV metadata schema")
    if metadata["store"].get("pipeline") not in POSIX_PIPELINES:
        raise ValueError(
            "This metadata does not describe an uncompressed Cache|Posix or Posix record"
        )
    path = Path(path)
    if path.name.endswith(".tmp"):
        raise ValueError("Inspect a completed Posix record after Dump finishes")
    result = {
        "file": str(path),
        "store": metadata["store"]["label"],
        "nan_count": 0,
        "inf_count": 0,
        "all_zero_regions": 0,
        "all_zero_payload": False,
        "checked_float_bytes": 0,
        "integer_bytes": 0,
        "opaque_bytes": 0,
        "padding_bytes": 0,
        "issues": [],
    }
    store = metadata["store"]
    if "layerwise" in store:
        expected = int(
            store["shard_size_bytes"]
            if store["layerwise"]
            else store["block_size_bytes"]
        )
    else:
        # Backward compatibility with metadata written before layerwise/shard
        # fields were added.
        expected = int(store["record_size_bytes"])
    with open(path, "rb", opener=_open_record) as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Input is not a regular file")
        if before.st_size != expected:
            return {
                **result,
                "status": "invalid_size",
                "expected_bytes": expected,
                "actual_bytes": before.st_size,
            }
        offset = 0
        prefix = "<" if metadata["byte_order"] == "little" else ">"
        for segment in metadata["segments"]:
            size = segment["size_bytes"]
            if segment["file_offset_bytes"] != offset or size < 0:
                raise ValueError("Invalid KV metadata segment offsets")
            region_end = 0
            for region in segment["regions"]:
                start, length = region["offset_bytes"], region["size_bytes"]
                if start < region_end or length <= 0 or start + length > size:
                    raise ValueError("Invalid KV metadata typed region")
                region_end = start + length
                dtype = region["dtype"]
                position = offset + start
                source.seek(position)
                if dtype in INTEGER_DTYPES:
                    result["integer_bytes"] += length
                    nan_count = inf_count = 0
                    first_nan = first_inf = None
                    all_zero = _all_zero_bytes(source, length)
                else:
                    nan_count, inf_count, first_nan, first_inf, all_zero = (
                        _inspect_region(source, position, length, dtype, prefix)
                    )
                    result["checked_float_bytes"] += length
                result["nan_count"] += nan_count
                result["inf_count"] += inf_count
                result["all_zero_regions"] += all_zero
                if nan_count or inf_count or all_zero:
                    result["issues"].append(
                        {
                            "group_id": segment["group_id"],
                            "tail_block": segment["tail_block"],
                            "name": region["name"],
                            "component": region["component"],
                            "dtype": dtype,
                            "nan_count": nan_count,
                            "inf_count": inf_count,
                            "first_nan_byte": first_nan,
                            "first_inf_byte": first_inf,
                            "all_zero": all_zero,
                            "file_offset_bytes": position,
                        }
                    )
            known = sum(region["size_bytes"] for region in segment["regions"])
            if (
                min(segment["opaque_bytes"], segment["padding_bytes"]) < 0
                or known + segment["opaque_bytes"] + segment["padding_bytes"] != size
            ):
                raise ValueError("Invalid KV metadata byte coverage")
            result["opaque_bytes"] += segment["opaque_bytes"]
            result["padding_bytes"] += segment["padding_bytes"]
            offset += size
        tail = expected - offset
        if tail < 0 or offset + tail != expected:
            raise ValueError("Invalid KV metadata record size")
        result["padding_bytes"] += tail
        # Without typed regions, only an entirely zero raw payload can be
        # flagged. Individual opaque columns may be alignment or packed data.
        if result["opaque_bytes"] and not (
            result["checked_float_bytes"] or result["integer_bytes"]
        ):
            source.seek(0)
            result["all_zero_payload"] = _all_zero_bytes(source, offset)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("KV file changed during inspection")
    result["status"] = "no_nan_in_typed_regions"
    if result["opaque_bytes"]:
        result["status"] = "incomplete"
    if result["all_zero_regions"] or result["all_zero_payload"]:
        result["status"] = "all_zero_found"
    if result["inf_count"]:
        result["status"] = "inf_found"
    if result["nan_count"]:
        result["status"] = "nan_found"
    return result


def _is_data_directory(name, shard_width):
    if name == "data":
        return shard_width in (0, None)
    return (shard_width is None or len(name) == shard_width) and bool(
        SHARD_NAME.fullmatch(name)
    )


def _block_files(directory):
    """Stream regular files in one Posix data directory."""
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                block_name = entry.name.removesuffix(".tmp")
                if not BLOCK_NAME.fullmatch(block_name):
                    continue
                if directory.name != "data" and not block_name.startswith(
                    directory.name
                ):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        yield Path(entry.path), None
                except OSError as error:
                    yield Path(entry.path), error
    except OSError as error:
        yield directory, error


def _input_files(paths, store):
    """Scan the Posix layout one directory entry at a time."""
    shard_width = store.get("data_dir_shard_bytes")
    backend_roots = {Path(root).resolve() for root in store.get("storage_backends", [])}
    for path in paths:
        if not path.is_dir():
            yield path, None
            continue
        if (
            _is_data_directory(path.name, shard_width)
            and path.resolve() not in backend_roots
        ):
            yield from _block_files(path)
            continue
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    if not _is_data_directory(entry.name, shard_width):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            yield from _block_files(Path(entry.path))
                    except OSError as error:
                        yield Path(entry.path), error
        except OSError as error:
            yield path, error


def _inspect_one(item, metadata, recursive):
    path, traversal_error = item
    if traversal_error is not None:
        return {
            "file": str(path),
            "status": "error",
            "error": str(traversal_error),
            "directory_error": True,
        }
    try:
        if path.name.endswith(".tmp"):
            if recursive:
                return {"status": "skipped_tmp"}
            raise ValueError("Inspect a completed Posix record after Dump finishes")
        if not BLOCK_NAME.fullmatch(path.name):
            raise ValueError(
                "Expected a Posix block filename (32 lowercase hex digits)"
            )
        return inspect_file(metadata, path)
    except (OSError, ValueError, KeyError) as error:
        return {"file": str(path), "status": "error", "error": str(error)}


def _bounded_results(pool, items, metadata, recursive, limit):
    # Retain at most one running and one queued task per worker, including
    # results waiting behind a slower file.
    items = iter(items)
    pending = deque(
        pool.submit(_inspect_one, item, metadata, recursive)
        for item in itertools.islice(items, limit)
    )
    for item in items:
        yield pending.popleft().result()
        pending.append(pool.submit(_inspect_one, item, metadata, recursive))
    while pending:
        yield pending.popleft().result()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Number of files inspected concurrently (default: 4).",
    )
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="Files or directories to inspect. Use a Posix backend root or a data shard.",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    with args.metadata.open(encoding="utf-8") as source:
        metadata = json.load(source)
    recursive = any(path.is_dir() for path in args.files)
    statuses = Counter()
    summary = {
        "type": "summary",
        "scanned_files": 0,
        "skipped_tmp_files": 0,
        "nan_count": 0,
        "inf_count": 0,
        "all_zero_regions": 0,
        "all_zero_payload_files": 0,
        "opaque_bytes": 0,
        "directory_errors": 0,
        "jobs": args.jobs,
    }
    items = _input_files(args.files, metadata["store"])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = _bounded_results(pool, items, metadata, recursive, 2 * args.jobs)
        for result in results:
            if result["status"] == "skipped_tmp":
                summary["skipped_tmp_files"] += 1
                continue
            if result.get("directory_error"):
                summary["directory_errors"] += 1
            else:
                summary["scanned_files"] += 1
            if result["status"] != "no_nan_in_typed_regions":
                print(json.dumps(result, ensure_ascii=False))
            statuses[result["status"]] += 1
            for field in ("nan_count", "inf_count", "all_zero_regions", "opaque_bytes"):
                summary[field] += result.get(field, 0)
            summary["all_zero_payload_files"] += result.get("all_zero_payload", False)
    if recursive:
        print(json.dumps({**summary, "statuses": dict(statuses)}, ensure_ascii=False))
    return int(
        not summary["scanned_files"]
        or any(status != "no_nan_in_typed_regions" for status in statuses)
    )


if __name__ == "__main__":
    sys.exit(main())
