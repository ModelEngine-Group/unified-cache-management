"""Check the contents of completed Posix KV cache records."""

import itertools
import json
import os
import re
import stat
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

POSIX_PIPELINES = ("Cache|Posix", "Posix")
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


def _expected_record_size(metadata):
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported KV metadata schema")
    if metadata["store"].get("pipeline") not in POSIX_PIPELINES:
        raise ValueError(
            "This metadata does not describe an uncompressed Cache|Posix or Posix record"
        )
    store = metadata["store"]
    if store["label"] == "HLA":
        raise ValueError("HLA metadata does not map block keys to KV cache groups")
    if "record_size_bytes" in store:
        return int(store["record_size_bytes"])
    if store["layerwise"]:
        raise ValueError("Re-export layerwise metadata with the complete block layout")
    return int(store["block_size_bytes"])


def inspect_file(metadata, path):
    """Report NaN, Inf, zero-filled data and coverage of one Posix record."""
    expected = _expected_record_size(metadata)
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
                    issue = {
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
                    if "shard_index" in segment:
                        issue["shard_index"] = segment["shard_index"]
                    result["issues"].append(issue)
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


def scan(metadata_path, paths, jobs):
    """Read metadata once and stream the scan results as JSON lines."""
    with metadata_path.open(encoding="utf-8") as source:
        metadata = json.load(source)
    try:
        _expected_record_size(metadata)
    except ValueError as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False))
        return 1
    recursive = any(path.is_dir() for path in paths)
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
        "jobs": jobs,
    }
    items = _input_files(paths, metadata["store"])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = _bounded_results(pool, items, metadata, recursive, 2 * jobs)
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
