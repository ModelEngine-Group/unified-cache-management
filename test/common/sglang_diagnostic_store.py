"""Test-only HiCache backend with pointer diagnostics; never dereference raw pointers."""

import ctypes
import json
import mmap
import os
import tempfile
from pathlib import Path

from ucm.integration.sglang.unifiedcache_store import UnifiedCacheStore as BaseStore


def _emit(event, **values):
    print(
        "[UCM_PTR_DIAG] "
        + json.dumps(dict(event=event, pid=os.getpid(), **values), default=str),
        flush=True,
    )


def _probe_write(directory, label, address, size, direct):
    """Pass addresses to the kernel without dereferencing them in Python."""
    fd, path = tempfile.mkstemp(prefix="ucm-diag-", dir=directory)
    try:
        if direct:
            os.close(fd)
            fd = -1
            fd = os.open(path, os.O_WRONLY | os.O_DIRECT)
        libc = ctypes.CDLL(None, use_errno=True)
        write = libc.pwrite
        write.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        ]
        write.restype = ctypes.c_ssize_t
        ctypes.set_errno(0)
        written = write(fd, address, size, 0)
        error = ctypes.get_errno() if written < 0 else 0
        _emit(
            "write_probe",
            source=label,
            direct=direct,
            address=hex(address),
            requested=size,
            written=written,
            errno=error,
            error=os.strerror(error) if error else None,
        )
    except OSError as exc:
        _emit("probe_error", source=label, direct=direct, error=repr(exc))
    finally:
        if fd >= 0:
            os.close(fd)
        os.unlink(path)


def _probe_failed_dump(connector, host_indices):
    pool = connector.mem_pool_host
    config = connector.ucm_store_config.config
    ptrs, sizes = pool.get_page_buffer_meta(host_indices)
    directory = connector.storage_backends[0]
    _emit(
        "io_config",
        io_direct=config.get("io_direct", True),
        io_engine=config.get("posix_io_engine", "psync"),
        allocator=repr(getattr(pool, "allocator", None)),
        pin_memory=getattr(pool, "pin_memory", None),
    )
    maps = Path("/proc/self/maps").read_text().splitlines()
    # Sample the first K/V pair only, after the real write has already failed.
    for ptr, size in list(zip(ptrs, sizes))[:2]:
        ptr, size = int(ptr), int(size)
        entries = []
        for line in maps:
            start, end = [int(x, 16) for x in line.split()[0].split("-")]
            if start < ptr + size and end > ptr:
                entries.append(line)
        _emit("memory_maps", address=hex(ptr), size=size, entries=entries)
        for direct in (False, True):
            _probe_write(directory, "original", ptr, size, direct)
        # /proc/self/mem reports inaccessible memory as an IO error rather than
        # risking a Python-process crash from ctypes.string_at/memcpy.
        try:
            fd = os.open("/proc/self/mem", os.O_RDONLY)
            try:
                data = os.pread(fd, size, ptr)
            finally:
                os.close(fd)
            _emit("copy_probe", requested=size, copied=len(data))
        except OSError as exc:
            _emit("copy_probe", error=repr(exc))
            data = None
        with mmap.mmap(-1, size) as ordinary:
            if data is not None and len(data) == size:
                ordinary[:] = data
                label = "ordinary_copy"
            else:
                label = "ordinary_zero_control"
            anchor = ctypes.c_char.from_buffer(ordinary)
            address = ctypes.addressof(anchor)
            for direct in (False, True):
                _probe_write(directory, label, address, size, direct)
            del anchor


class UnifiedCacheStore(BaseStore):
    def _diagnose(self, operation, keys, host_indices):
        try:
            connector = self._ensure_initialized()
            pool = connector.mem_pool_host
            buffer = pool.kv_buffer
            buffers = list(buffer) if isinstance(buffer, (list, tuple)) else [buffer]
            ranges = []
            for tensor in buffers:
                if tensor is None:
                    continue
                storage = tensor.untyped_storage()
                ranges.append(
                    {
                        "base": storage.data_ptr(),
                        "bytes": storage.nbytes(),
                        "device": str(tensor.device),
                        "shape": list(tensor.shape),
                        "stride": list(tensor.stride()),
                        "contiguous": tensor.is_contiguous(),
                        "data_ptr": tensor.data_ptr(),
                        "dtype": str(tensor.dtype),
                    }
                )
            config = connector.ucm_store_config.config
            indices = host_indices.detach().cpu().tolist()
            ptrs, sizes = pool.get_page_buffer_meta(host_indices)
            expected = int(config["tensor_size"])
            _emit(
                "batch",
                operation=operation,
                pool_type=type(pool).__name__,
                layout=pool.layout,
                page_size=pool.page_size,
                pool_size=getattr(pool, "size", None),
                keys=len(keys),
                indices_count=len(indices),
                indices_min=min(indices) if indices else None,
                indices_max=max(indices) if indices else None,
                tensor_size=expected,
                shard_size=config.get("shard_size"),
                buffers=ranges,
                pointer_count=len(ptrs),
                size_count=len(sizes),
            )
            for i, (ptr, size) in enumerate(zip(ptrs, sizes)):
                ptr, size = int(ptr), int(size)
                contained = any(
                    r["device"] == "cpu"
                    and r["base"] <= ptr
                    and ptr + expected <= r["base"] + r["bytes"]
                    for r in ranges
                )
                _emit(
                    "page",
                    operation=operation,
                    component=i,
                    address=hex(ptr),
                    actual_bytes=size,
                    configured_bytes=expected,
                    size_matches=size == expected,
                    in_cpu_storage=contained,
                )
        except Exception as exc:
            _emit("diagnostic_error", operation=operation, error=repr(exc))

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        self._diagnose("dump", keys, host_indices)
        result = super().batch_set_v1(keys, host_indices, extra_info)
        if keys and not all(result) and not getattr(self, "_write_probe_done", False):
            self._write_probe_done = True
            try:
                _probe_failed_dump(self._ensure_initialized(), host_indices)
            except Exception as exc:
                _emit("probe_error", error=repr(exc))
        _emit(
            "result",
            operation="dump",
            pages=len(keys),
            success=sum(bool(x) for x in result),
        )
        return result

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        self._diagnose("load", keys, host_indices)
        result = super().batch_get_v1(keys, host_indices, extra_info)
        _emit(
            "result",
            operation="load",
            pages=len(keys),
            success=sum(bool(x) for x in result),
        )
        return result
