"""Test-only HiCache backend with pointer diagnostics; never dereference raw pointers."""

import json
import os

from ucm.integration.sglang.unifiedcache_store import UnifiedCacheStore as BaseStore


def _emit(event, **values):
    print(
        "[UCM_PTR_DIAG] "
        + json.dumps(dict(event=event, pid=os.getpid(), **values), default=str),
        flush=True,
    )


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
