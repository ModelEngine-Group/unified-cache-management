"""Check the contents of completed Posix KV cache records."""

import itertools
import json
import os
import re
import stat
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from typing import NamedTuple, Optional

import numpy as np

POSIX_PIPELINES = ("Cache|Posix", "Posix")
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
INTEGER_WIDTHS = {
    "torch.int8": 1,
    "torch.int16": 2,
    "torch.int32": 4,
    "torch.int64": 8,
    "torch.bool": 1,
}


class CheckRegion(NamedTuple):
    offset: int
    length: int
    word_type: Optional[np.dtype]
    details: dict


class CheckPlan(NamedTuple):
    label: str
    expected: int
    regions: tuple[CheckRegion, ...]
    opaque_ranges: tuple[tuple[int, int], ...]
    coverage: dict


def _open_record(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def _all_zero_bytes(data, offset, length):
    return not np.frombuffer(data, dtype=np.uint8, offset=offset, count=length).any()


def _inspect_region(data, region):
    position, length, word_type, details = region
    if word_type is None:
        return 0, 0, None, None, _all_zero_bytes(data, position, length)

    dtype = details["dtype"]
    _, mask, limit, infinity = FLOAT_FORMATS[dtype]
    width = word_type.itemsize
    bits = np.frombuffer(data, dtype=word_type, offset=position, count=length // width)
    # E8M0 has no zero encoding. The FNUZ formats encode zero only as 0x00.
    all_zero = dtype != "torch.float8_e8m0fnu"
    nan_count = inf_count = 0
    first_nan = first_inf = None
    # Bound NumPy scratch space for large regions without issuing more reads.
    batch = 256 * 1024
    for start in range(0, bits.size, batch):
        values = bits[start : start + batch]
        if mask != (1 << (8 * width)) - 1:
            values = values & mask
        if all_zero:
            all_zero = not values.any()
        matches = values == 0x80 if limit is None else values > limit
        nan_count += int(np.count_nonzero(matches))
        if nan_count and first_nan is None:
            first_nan = position + (start + int(matches.argmax())) * width
        if infinity is not None:
            np.equal(values, infinity, out=matches)
            inf_count += int(np.count_nonzero(matches))
            if inf_count and first_inf is None:
                first_inf = position + (start + int(matches.argmax())) * width
    return nan_count, inf_count, first_nan, first_inf, all_zero


def _size(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a non-negative integer byte count")
    return value


def _compile_region(segment, region, offset, prefix):
    dtype = region["dtype"]
    length = _size(region["size_bytes"])
    if dtype in FLOAT_FORMATS:
        word_type = np.dtype(prefix + FLOAT_FORMATS[dtype][0])
        width = word_type.itemsize
    elif dtype in INTEGER_WIDTHS:
        word_type = None
        width = INTEGER_WIDTHS[dtype]
    else:
        raise ValueError(f"Unsupported KV dtype: {dtype}")
    if not length or length % width:
        raise ValueError("KV region size is not aligned to dtype")
    details = {
        "group_id": segment["group_id"],
        "tail_block": segment["tail_block"],
        "name": region["name"],
        "component": region["component"],
        "dtype": dtype,
        "file_offset_bytes": offset,
    }
    if "shard_index" in segment:
        details["shard_index"] = segment["shard_index"]
    return CheckRegion(offset, length, word_type, details)


def _opaque_ranges(segment, offset):
    # Legacy padded pages do not say where their holes are. In that case
    # leave the record incomplete instead of testing the padding for zeros.
    size = segment["size_bytes"]
    if not segment["padding_bytes"]:
        return [(offset, size)]
    if "payload_ranges" not in segment:
        return []
    ranges = []
    end = 0
    for lo, hi in segment["payload_ranges"]:
        if not end <= _size(lo) < _size(hi) <= size:
            raise ValueError("Invalid KV payload ranges")
        ranges.append((offset + lo, hi - lo))
        end = hi
    if sum(length for _, length in ranges) != segment["opaque_bytes"]:
        raise ValueError("Invalid KV payload coverage")
    return ranges


def build_check_plan(metadata):
    """Validate the layout and resolve all offsets once for the whole scan."""
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported KV metadata schema")
    store = metadata["store"]
    if store.get("pipeline") not in POSIX_PIPELINES:
        raise ValueError("Expected an uncompressed Cache|Posix or Posix record")
    label = store["label"]
    if label == "HLA":
        raise ValueError("HLA metadata does not map block keys to KV cache groups")
    if label not in ("FA", "WA", "UCMDirect"):
        raise ValueError(f"Unknown KV Store label: {label}")
    if store.get("layerwise") and "record_size_bytes" not in store:
        raise ValueError("Re-export layerwise metadata with the complete block layout")
    expected = _size(store.get("record_size_bytes", store.get("block_size_bytes")))
    if not expected or store.get("block_size_bytes", expected) != expected:
        raise ValueError("Invalid KV metadata record size")
    if metadata["byte_order"] not in ("little", "big"):
        raise ValueError("Invalid KV byte order")
    prefix = "<" if metadata["byte_order"] == "little" else ">"
    regions, opaque_ranges = [], []
    offset = floats = integers = opaque = padding = 0
    for segment in metadata["segments"]:
        size = _size(segment["size_bytes"])
        if _size(segment["file_offset_bytes"]) != offset or offset + size > expected:
            raise ValueError("Invalid KV metadata segment offsets")
        end = known = 0
        for region in segment["regions"]:
            start = _size(region["offset_bytes"])
            item = _compile_region(segment, region, offset + start, prefix)
            if start < end or start + item.length > size:
                raise ValueError("Invalid KV metadata typed region")
            end = start + item.length
            known += item.length
            if item.word_type is None:
                integers += item.length
            else:
                floats += item.length
            regions.append(item)
        raw = _size(segment["opaque_bytes"])
        pad = _size(segment["padding_bytes"])
        if known + raw + pad != size:
            raise ValueError("Invalid KV metadata byte coverage")
        if raw and not known:
            opaque_ranges.extend(_opaque_ranges(segment, offset))
        opaque += raw
        padding += pad
        offset += size

    # UCMDirect emits alignment segments. FAWA rounds its record to 4 KiB.
    tail = expected - offset
    if tail and (label == "UCMDirect" or tail >= 4096 or expected % 4096):
        raise ValueError("Incomplete KV metadata record coverage")
    if store.get("payload_size_bytes", offset) != offset or not (regions or opaque):
        raise ValueError("Missing KV payload or inconsistent payload size")
    if regions or sum(length for _, length in opaque_ranges) != opaque:
        opaque_ranges = []
    coverage = dict(
        checked_float_bytes=floats,
        integer_bytes=integers,
        opaque_bytes=opaque,
        padding_bytes=padding + tail,
    )
    return CheckPlan(label, expected, tuple(regions), tuple(opaque_ranges), coverage)


def inspect_file(metadata, path):
    """Validate metadata for a standalone inspection."""
    return _inspect_file(build_check_plan(metadata), path)


def _inspect_file(plan, path):
    path = Path(path)
    if path.name.endswith(".tmp"):
        raise ValueError("Inspect a completed Posix record after Dump finishes")
    result = {
        "file": str(path),
        "store": plan.label,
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
        if before.st_size != plan.expected:
            return {
                **result,
                "status": "invalid_size",
                "expected_bytes": plan.expected,
                "actual_bytes": before.st_size,
            }
        # All regions share this record buffer, including noncontiguous opaque spans.
        data = source.read(plan.expected)
        if len(data) != plan.expected:
            raise ValueError("Short read while inspecting KV file")
        result.update(plan.coverage)
        for region in plan.regions:
            nan, inf, first_nan, first_inf, zero = _inspect_region(data, region)
            result["nan_count"] += nan
            result["inf_count"] += inf
            result["all_zero_regions"] += zero
            if nan or inf or zero:
                result["issues"].append(
                    {
                        **region.details,
                        "nan_count": nan,
                        "inf_count": inf,
                        "first_nan_byte": first_nan,
                        "first_inf_byte": first_inf,
                        "all_zero": zero,
                    }
                )
        if plan.opaque_ranges:
            result["all_zero_payload"] = all(
                _all_zero_bytes(data, offset, length)
                for offset, length in plan.opaque_ranges
            )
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
                        yield Path(entry.path), None, True
                except OSError as error:
                    yield Path(entry.path), error, True
    except OSError as error:
        yield directory, error, True


def _input_files(paths, store):
    """Scan the Posix layout one directory entry at a time."""
    shard_width = store.get("data_dir_shard_bytes")
    backend_roots = {Path(root).resolve() for root in store.get("storage_backends", [])}
    for path in paths:
        if not path.is_dir():
            yield path, None, False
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
                        yield Path(entry.path), error, True
        except OSError as error:
            yield path, error, True


def _inspect_one(item, plan):
    path, traversal_error, from_directory = item
    if traversal_error is not None:
        return {
            "file": str(path),
            "status": "error",
            "error": str(traversal_error),
            "directory_error": True,
        }
    try:
        if path.name.endswith(".tmp"):
            if from_directory:
                return {"status": "skipped_tmp"}
            raise ValueError("Inspect a completed Posix record after Dump finishes")
        if not BLOCK_NAME.fullmatch(path.name):
            raise ValueError(
                "Expected a Posix block filename (32 lowercase hex digits)"
            )
        return _inspect_file(plan, path)
    except MemoryError:
        return {
            "file": str(path),
            "status": "error",
            "error": "Insufficient memory to inspect KV block. Try a lower --jobs value.",
        }
    except (OSError, ValueError, KeyError) as error:
        return {"file": str(path), "status": "error", "error": str(error)}


def _bounded_results(pool, items, plan, limit):
    # Each consumed result frees a slot, even if an earlier read is still running.
    completed = SimpleQueue()
    items = iter(items)
    in_flight = 0
    for item in itertools.islice(items, limit):
        pool.submit(_inspect_one, item, plan).add_done_callback(completed.put)
        in_flight += 1
    for item in items:
        yield completed.get().result()
        pool.submit(_inspect_one, item, plan).add_done_callback(completed.put)
    for _ in range(in_flight):
        yield completed.get().result()


def scan(metadata_path, paths, jobs):
    """Read metadata once and stream the scan results as JSON lines."""
    try:
        with metadata_path.open(encoding="utf-8") as source:
            metadata = json.load(source)
        plan = build_check_plan(metadata)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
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
        results = _bounded_results(pool, items, plan, 2 * jobs)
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
