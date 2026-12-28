# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Export the byte layout of vLLM KV caches after Posix Store setup."""

import hashlib
import itertools
import json
import logging
import os
import sys
import tempfile
from bisect import bisect_left, bisect_right
from collections import defaultdict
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
    layout = getattr(spec, "source", spec)
    result = {"type": f"{type(layout).__module__}.{type(layout).__qualname__}"}
    for field in SPEC_FIELDS:
        value = getattr(spec, field, None)
        if value is not None:
            result[field] = (
                value if isinstance(value, (bool, int, float, str)) else str(value)
            )
    return result


def _group_metadata(group_id, group, views, *, token_block_size, **tail):
    spec = group.kv_cache_spec
    nested = getattr(spec, "kv_cache_specs", None)
    return {
        "group_id": group_id,
        "token_block_size": token_block_size,
        **tail,
        "specs": {
            name: _spec_metadata(nested[name] if nested else spec)
            for name in group.layer_names
        },
        "registered_views": views,
    }


def _views(kv_caches, group, *, split_kv_first=True, direct=False):
    """Keep typed aliases even when the transfer uses a whole-page byte view."""
    nested = getattr(group.kv_cache_spec, "kv_cache_specs", None)
    return [
        view
        for name in group.layer_names
        if not direct or name in kv_caches
        for view in _tensor_views(
            name,
            kv_caches[name],
            nested[name] if nested else group.kv_cache_spec,
            split_kv_first=split_kv_first,
        )
    ]


def _tensor_views(name, value, spec, *, split_kv_first):
    tensors = value if isinstance(value, (tuple, list)) else (value,)
    for component, tensor in enumerate(tensors):
        if tensor.dim() == 5 and split_kv_first and tensor.shape[0] == 2:
            blocks = (tensor[0], tensor[1])
        elif tensor.dim() == 5 and not split_kv_first and tensor.shape[1] == 2:
            blocks = (tensor[:, 0], tensor[:, 1])
        else:
            blocks = (tensor,)
        for part, block_view in enumerate(blocks):
            width = int(block_view.element_size())
            dtype = str(block_view.dtype)
            packed_float8 = "float8" in dtype and (
                getattr(spec, "model_version", None) in ("deepseek_v4", "deepseek_v41")
                or getattr(spec, "cache_dtype_str", None)
                in ("fp8_ds_mla", "nvfp4_ds_mla")
            )
            yield {
                "name": name,
                "component": f"{component}.{part}",
                "dtype": dtype,
                "element_bytes": width,
                "shape": list(block_view.shape),
                "stride_bytes": [int(n) * width for n in block_view.stride()],
                "storage_offset_bytes": int(block_view.storage_offset()) * width,
                "storage_id": f"{block_view.device}:{block_view.untyped_storage().data_ptr()}",
                "address": int(block_view.data_ptr()),
                "numeric": not packed_float8 and dtype in NUMERIC_DTYPES,
            }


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


def _merged_ranges(ranges):
    """Combine overlapping aliases while preserving gaps in a padded page."""
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _typed_regions(ranges, start, size):
    all_ranges, numeric = [], {}
    stop = start + size
    for lo, hi, view in ranges:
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
    return regions, _merged_ranges(all_ranges)


def _segment_regions(index, start, size, stride):
    starts, ends, ranges = index.get(stride, ((), (), ()))
    first = bisect_right(ends, start)
    last = bisect_left(starts, start + size)
    return _typed_regions(ranges[first:last], start, size)


def build_fawa_metadata(connector, label, store_config):
    """Use the connector's exact segment sizes and ordering for one record."""
    group_ids = connector.fa_group_ids if label == "FA" else connector.window_group_ids
    metadata = _common_metadata(connector, label, store_config, layerwise=False)
    segments = metadata["segments"]
    offset = 0
    for group_id in group_ids:
        layout = connector.group_layouts.get(group_id)
        meta = connector.group_metas[group_id]
        if layout is None or not meta.tail_tokens:
            continue
        group = connector._kv_cache_config.kv_cache_groups[group_id]
        views = _views(connector.kv_caches, group)
        index = _index_views(views)
        metadata["groups"].append(
            _group_metadata(
                group_id,
                group,
                views,
                token_block_size=meta.token_block_size,
                tail_tokens=meta.tail_tokens,
                tail_blocks=meta.tail_blocks,
            )
        )
        sizes = layout.segment_tensor_size_list(
            meta.tail_tokens // meta.tail_blocks, meta.token_block_size
        )
        token_offset = (
            meta.token_block_size - meta.tail_tokens
            if label == "WA" and meta.tail_blocks == 1
            else 0
        )
        # Each tail block uses the same physical layout at a different file offset.
        columns = []
        for column, size in enumerate(sizes):
            source = int(layout.base_ptrs[column]) + (
                token_offset
                * int(layout.tensor_block_sizes[column])
                // meta.token_block_size
            ) * int(layout.tensor_token_strides[column])
            size = int(size)
            regions, spans = _segment_regions(
                index, source, size, int(layout.block_strides[column])
            )
            if size and not spans:
                raise ValueError("No registered KV view covers the Store segment")
            described = sum(hi - lo for lo, hi in spans)
            segment = {
                "group_id": group_id,
                "transfer_view": column,
                "name": layout.view_meta[column]["name"],
                "size_bytes": size,
                "regions": regions,
                "opaque_bytes": described - sum(r["size_bytes"] for r in regions),
                "padding_bytes": size - described,
            }
            if not regions and described < size:
                segment["payload_ranges"] = spans
            columns.append(segment)
        for tail_block in range(meta.tail_blocks):
            for segment in columns:
                segments.append(
                    dict(segment, tail_block=tail_block, file_offset_bytes=offset)
                )
                offset += segment["size_bytes"]
    if [segment["size_bytes"] for segment in segments] != list(
        store_config["tensor_size_list"]
    ):
        raise ValueError("KV metadata segments differ from Store tensor_size_list")
    metadata["store"]["payload_size_bytes"] = offset
    return _finalize_metadata(connector, metadata)


def _pp_info(config):
    parallel = config.parallel_config
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    pp_rank = int(getattr(parallel, "pipeline_parallel_rank", 0))
    if pp_size > 1:
        try:
            from vllm.distributed.parallel_state import get_pp_group

            pp_rank = int(get_pp_group().rank_in_group)
        except (ImportError, AssertionError, RuntimeError) as error:
            if not hasattr(parallel, "pipeline_parallel_rank"):
                raise ValueError("Cannot determine PP stage for KV metadata") from error
    return pp_size, pp_rank


def _finalize_metadata(connector, metadata):
    """Identify a layout by the actual worker namespace and its on-disk geometry."""
    store = metadata["store"]
    runtime = metadata["runtime"]
    namespace = connector.request_hasher.meta_bytes.decode("utf-8")
    for attr in ("_stage_hasher", "_pcp_shard_hasher"):
        hasher = getattr(connector, attr, None)
        if hasher is not None:
            namespace += f":{attr}={hasher.meta_bytes.decode('utf-8')}"

    # Keep diagnostic addresses only for HLA. They change across restarts.
    if store["label"] != "HLA":
        for group in metadata["groups"]:
            for view in group["registered_views"]:
                del view["address"], view["storage_id"]
    identity = {
        "namespace": namespace,
        "pp": (runtime["pp_size"], runtime["pp_rank"]),
        "quantization": getattr(
            connector._vllm_config.model_config, "quantization", None
        ),
        "hash_block_tokens": metadata["hash_block_tokens"],
        "indexer_kv_dtype": metadata["indexer_kv_dtype"],
        "byte_order": metadata["byte_order"],
        "store": {k: v for k, v in store.items() if k != "storage_backends"},
        "segments": [
            {k: v for k, v in segment.items() if k != "source_address_block_zero"}
            for segment in metadata["segments"]
        ],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    metadata["identity"] = {
        "namespace": namespace,
        "digest": hashlib.sha256(encoded).hexdigest()[:16],
    }
    return metadata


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
        "groups": [],
        "segments": [],
    }


def _index_views(views, dcp_size=1):
    """Index registered block-zero addresses by the stride used for transfer."""
    ranges_by_stride = defaultdict(list)
    for view in views:
        stride = view["stride_bytes"][0]
        for lo, hi in _view_ranges(view):
            ranges_by_stride[stride].append((lo, hi, view))
            if dcp_size > 1 and stride > 0:
                # A replicated Indexer column can transfer multiple physical
                # pages per logical block, including split columns.
                for page in range(min(dcp_size, view["shape"][0])):
                    shift = page * stride
                    ranges_by_stride[stride * dcp_size].append(
                        (lo + shift, hi + shift, view)
                    )

    index = {}
    for stride, ranges in ranges_by_stride.items():
        ranges.sort(key=lambda item: item[0])
        starts = [lo for lo, _, _ in ranges]
        ends = list(itertools.accumulate((hi for _, hi, _ in ranges), max))
        index[stride] = (starts, ends, ranges)
    return index


def _ucm_column_regions(index, source, size, stride):
    try:
        regions, _ = _segment_regions(index, source, size, stride)
    except ValueError as error:
        logger.warning("Leaving ambiguous KV column opaque: %s", error)
        return []
    return regions


def _add_ucm_segments(metadata, connector, store_config, layout):
    store = metadata["store"]
    shard_size = store["shard_size_bytes"]
    block_size = store["block_size_bytes"]
    shard_count = len(layout.base_ptrs) if store["layerwise"] else 1
    if shard_size <= 0 or block_size != shard_size * shard_count:
        raise ValueError("UCM layout rows differ from the Store block geometry")

    sizes = [int(size) for size in store_config["tensor_size_list"]]
    chunk_sizes = list(layout.tensor_size_list)
    chunk_count = connector.blocks_per_chunk
    if sizes != chunk_sizes * chunk_count or sum(sizes) > shard_size:
        raise ValueError("UCM copy sizes differ from the Store shard geometry")
    views = [view for group in metadata["groups"] for view in group["registered_views"]]
    index = _index_views(views, metadata["runtime"]["dcp_size"])
    store["record_size_bytes"] = block_size

    pointers = layout.base_ptrs.reshape(shard_count, len(chunk_sizes))
    strides = layout.block_stride_lists.reshape(shard_count, len(chunk_sizes))
    for shard_id, (ptr_row, stride_row) in enumerate(zip(pointers, strides)):
        offset = shard_id * shard_size
        for chunk in range(chunk_count):
            for column, (ptr, size, stride) in enumerate(
                zip(ptr_row, chunk_sizes, stride_row)
            ):
                source = int(ptr)
                stride = int(stride)
                regions = (
                    _ucm_column_regions(index, source, size, stride) if source else []
                )
                padding = size if source == 0 else 0
                typed_bytes = sum(region["size_bytes"] for region in regions)
                metadata["segments"].append(
                    {
                        "group_id": None,
                        "shard_index": shard_id,
                        "tail_block": chunk,
                        "transfer_view": column,
                        "name": f"column_{column}",
                        "file_offset_bytes": offset,
                        "size_bytes": size,
                        "regions": regions,
                        "opaque_bytes": size - typed_bytes - padding,
                        "padding_bytes": padding,
                    }
                )
                offset += size
        padding = (shard_id + 1) * shard_size - offset
        if padding:
            metadata["segments"].append(
                {
                    "group_id": None,
                    "shard_index": shard_id,
                    "tail_block": 0,
                    "name": "io_alignment",
                    "file_offset_bytes": offset,
                    "size_bytes": padding,
                    "regions": [],
                    "opaque_bytes": 0,
                    "padding_bytes": padding,
                }
            )


def build_layout_metadata(
    connector, label, store_config, layout, *, split_kv_first=True
):
    """Describe UCM file ranges or export the HLA Store layout for diagnostics."""
    layerwise = bool(getattr(layout, "use_layerwise", False))
    metadata = _common_metadata(connector, label, store_config, layerwise=layerwise)
    kv_cache_config = getattr(connector, "_kv_cache_config", None) or getattr(
        layout, "kv_cache_config", None
    )
    for gid, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
        try:
            views = _views(
                connector.kv_caches,
                group,
                split_kv_first=split_kv_first,
                direct=label == "UCMDirect",
            )
        except (KeyError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            logger.warning(
                "Cannot resolve %s KV views for group %s: %s", label, gid, error
            )
            views = []
        metadata["groups"].append(
            _group_metadata(
                gid,
                group,
                views,
                token_block_size=int(getattr(group.kv_cache_spec, "block_size", 0)),
            )
        )
    if label == "UCMDirect":
        _add_ucm_segments(metadata, connector, store_config, layout)
        return _finalize_metadata(connector, metadata)

    sizes = [int(size) for size in store_config["tensor_size_list"]]
    layout_sizes = layout.tensor_size_list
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
    return _finalize_metadata(connector, metadata)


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
    if not connector.launch_config.get("enable_kv_cache_metadata", True):
        return False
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


def export_kv_cache_metadata(
    connector, label, store_config, layout=None, *, split_kv_first=True
):
    """Best-effort worker export. A diagnostic failure must not stop the Store."""
    try:
        if not _is_metadata_writer(connector, store_config):
            return []
        if label in ("FA", "WA"):
            metadata = build_fawa_metadata(connector, label, store_config)
        else:
            metadata = build_layout_metadata(
                connector, label, store_config, layout, split_kv_first=split_kv_first
            )
        paths = _write_backend_metadata(metadata)
        for path in paths:
            logger.info("Wrote %s KV cache metadata to %s", label, path)
        return paths
    except Exception as error:
        logger.warning("Failed to export %s KV cache metadata: %s", label, error)
        return []
