# -*- coding: utf-8 -*-
#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
import array
import copy
import ctypes
import importlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from ucm.store.ucmstore_v1 import Task, UcmKVStoreBaseV1

logger = logging.getLogger(__name__)

_preloaded_libraries: Dict[Path, ctypes.CDLL] = {}


def _preload_library(path: Path) -> None:
    if os.name != "posix" or not path.exists():
        return
    resolved = path.resolve()
    if resolved in _preloaded_libraries:
        return
    _preloaded_libraries[resolved] = ctypes.CDLL(
        str(resolved),
        mode=getattr(os, "RTLD_NOW", 0) | getattr(os, "RTLD_GLOBAL", 0),
    )


def _preload_metrics(store_dir: Path) -> None:
    _preload_library(store_dir.parent / "shared/metrics/libmetrics.so")


_preload_metrics(Path(__file__).resolve().parent.parent)
ucmpipelinestore = importlib.import_module("ucm.store.pipeline.ucmpipelinestore")
StoreNotFoundError = ucmpipelinestore.StoreNotFoundError
StoreUnhealthyError = ucmpipelinestore.StoreUnhealthyError


class UcmPipelineStoreBuilder:
    registry_: Dict[
        str, Callable[[Dict[str, object], ucmpipelinestore.PipelineStore], None]
    ] = {}

    @classmethod
    def register(
        cls,
        name: str,
        builder: Callable[[Dict[str, object], ucmpipelinestore.PipelineStore], None],
    ) -> None:
        if name in cls.registry_:
            raise ValueError(f"Builder '{name}' is already registered.")
        cls.registry_[name] = builder

    @classmethod
    def get(
        cls, name: str
    ) -> Callable[[Dict[str, object], ucmpipelinestore.PipelineStore], None]:
        return cls.registry_.get(name)


@dataclass
class UcmPipelineStoreTransTask(Task):
    task_id: int


class UcmPipelineStore(UcmKVStoreBaseV1):
    @property
    def supports_distributed_backend_load(self) -> bool:
        """Custom load overrides keep their original submission interface."""
        return getattr(self.load_data, "__func__", None) is UcmPipelineStore.load_data

    def __init__(self, config: Dict[str, object]) -> None:
        super().__init__(config)
        self.store_ = ucmpipelinestore.PipelineStore()
        self._pending_prefetch_tasks: List[int] = []
        self._tensor_count = len(config.get("tensor_size_list") or [])
        builder = UcmPipelineStoreBuilder.get(config["store_pipeline"])
        if builder is None:
            raise ValueError(f"unknown store pipeline: {config['store_pipeline']}")
        builder(config, self.store_)

    def cc_store(self) -> int:
        return self.store_.Self()

    def lookup(self, block_ids: List[bytes]) -> List[bool]:
        flat = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        res = self.store_.Lookup(flat)
        return np.frombuffer(res, dtype=bool)

    def lookup_on_prefix(self, block_ids: List[bytes]) -> int:
        flat = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        return self.store_.LookupOnPrefix(flat)

    def lookup_on_reverse(self, block_ids: List[bytes]) -> int:
        flat = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        return self.store_.LookupOnReverse(flat)

    def prefetch(self, block_ids: List[bytes]) -> None:
        flat = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        self.store_.Prefetch(flat)

    def prefetch_data(self, block_ids: List[bytes]) -> None:
        if not block_ids:
            return
        if self._tensor_count <= 0:
            raise RuntimeError("prefetch_data requires tensor_size_list")
        # Prefetch is best-effort: a key can be gone by the time we warm it
        # (POSIX GC / capacity eviction, or a tail that was never persisted by
        # the dump). A single missing key aborts the whole async load batch, so
        # warm only the keys the backend still holds.
        block_ids = [
            block_id
            for block_id, hit in zip(block_ids, self.lookup(block_ids))
            if hit
        ]
        if not block_ids:
            return
        flat = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        # Reuse the regular Load path with an all-null destination pointer
        # matrix. Every copy backend skips null fragments, so the blocks are
        # read from the slow backend into the DDR cache buffer without H2D.
        rows = len(block_ids)
        indexes = array.array("Q", [0] * rows)
        addrs = np.zeros((rows, self._tensor_count), dtype=np.uint64)
        # The task is asynchronous, like load/dump. No one waits on it here, so
        # reap finished handles lazily on later calls to keep
        # TransManager::tasks_ bounded.
        self._reap_prefetch_tasks()
        self._pending_prefetch_tasks.append(self.store_.Load(flat, indexes, addrs))

    def _reap_prefetch_tasks(self) -> None:
        if not self._pending_prefetch_tasks:
            return
        pending = []
        for task_id in self._pending_prefetch_tasks:
            try:
                if self.store_.Check(task_id):
                    self.store_.Wait(task_id)
                else:
                    pending.append(task_id)
            except Exception as exc:  # best-effort: drop finished handles
                # Native Wait() removes the handle before reporting the IO
                # result, and a missing key can also fail Check(). Either way
                # the handle is dead: keeping it pending would make every
                # later Check() report NotFound and block new prefetches, and
                # a POSIX GC between lookup() and the actual read can trigger
                # this path long after the prefetch was submitted.
                logger.warning("Failed to reap prefetch task %s: %s", task_id, exc)
        self._pending_prefetch_tasks = pending

    def close(self) -> None:
        """Drain pending prefetch tasks so no handle outlives the store."""
        pending = self._pending_prefetch_tasks
        self._pending_prefetch_tasks = []
        for task_id in pending:
            try:
                self.store_.Wait(task_id)
            except Exception as exc:  # best-effort: never block teardown
                logger.warning("Failed to wait for prefetch task %s: %s", task_id, exc)

    def __del__(self) -> None:
        # Prefetch is fire-and-forget; reap the last batch on destruction so
        # TransManager::tasks_ does not keep completed tasks alive.
        try:
            self.close()
        except Exception:
            pass

    def _tensor_normalize(self, tensors: List[List[torch.Tensor]]) -> np.ndarray:
        n_rows = len(tensors)
        n_cols = len(tensors[0])
        flat = np.fromiter(
            (t for row in tensors for t in row), dtype=object, count=n_rows * n_cols
        )
        ptrs = np.vectorize(torch.Tensor.data_ptr, otypes=[np.uint64])(flat)
        return ptrs.reshape(n_rows, n_cols)

    def load(
        self,
        block_ids: List[bytes],
        shard_index: List[int],
        dst_tensor: List[List[torch.Tensor]],
        *,
        distribute_backend_load: bool = False,
    ) -> Task:
        ids = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        indexes = array.array("Q", shard_index)
        addrs = self._tensor_normalize(dst_tensor)
        task_id = self.store_.Load(ids, indexes, addrs, 0, distribute_backend_load)
        return UcmPipelineStoreTransTask(task_id)

    def dump(
        self,
        block_ids: List[bytes],
        shard_index: List[int],
        src_tensor: List[List[torch.Tensor]],
    ) -> Task:
        ids = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        indexes = array.array("Q", shard_index)
        addrs = self._tensor_normalize(src_tensor)
        task_id = self.store_.Dump(ids, indexes, addrs)
        return UcmPipelineStoreTransTask(task_id)

    def load_data(
        self,
        block_ids: List[bytes],
        shard_index: List[int],
        dst_addr: List[List[int]] | np.ndarray,
        prerequisite_handle: int = 0,
        *,
        distribute_backend_load: bool = False,
    ) -> Task:
        ids = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        indexes = array.array("Q", shard_index)
        if isinstance(dst_addr, np.ndarray):
            addrs = dst_addr
        else:
            addrs = np.array(dst_addr, dtype=np.uint64)
        task_id = self.store_.Load(
            ids, indexes, addrs, prerequisite_handle, distribute_backend_load
        )
        return UcmPipelineStoreTransTask(task_id)

    def dump_data(
        self,
        block_ids: List[bytes],
        shard_index: List[int],
        src_addr: List[List[int]] | np.ndarray,
        prerequisite_handle: int = 0,
    ) -> Task:
        ids = np.frombuffer(b"".join(block_ids), dtype=np.uint8)
        indexes = array.array("Q", shard_index)
        if isinstance(src_addr, np.ndarray):
            addrs = src_addr
        else:
            addrs = np.array(src_addr, dtype=np.uint64)
        task_id = self.store_.Dump(ids, indexes, addrs, prerequisite_handle)
        return UcmPipelineStoreTransTask(task_id)

    def wait(self, task: Task) -> None:
        return self.store_.Wait(task.task_id)

    def check(self, task: Task) -> bool:
        return self.store_.Check(task.task_id)


def _cache_ds3fs_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    ds3fs_config = copy.deepcopy(config)
    if config.get("device_id", -1) >= 0:
        ds3fs_config |= {"tensor_size": config["shard_size"]}
    pipeline.Stack("Ds3fs", str(store_dir / "ds3fs/libds3fsstore.so"), ds3fs_config)
    _preload_metrics(store_dir)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _cache_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    _preload_metrics(store_dir)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _cache_empty_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack("Empty", str(store_dir / "empty/libemptystore.so"), config)
    _preload_metrics(store_dir)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _cache_posix_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    posix_config = copy.deepcopy(config)
    if config.get("device_id", -1) >= 0:
        posix_config |= {"tensor_size": config["shard_size"]}
    _preload_metrics(store_dir)
    pipeline.Stack("Posix", str(store_dir / "posix/libposixstore.so"), posix_config)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _build_cache_compress_posix_pipeline(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
) -> None:
    store_dir = Path(__file__).resolve().parent.parent
    posix_config = copy.deepcopy(config)

    if config.get("device_id", -1) >= 0:
        if (posix_config["block_size"] % posix_config["shard_size"]) != 0:
            print(
                "_build_cache_compress_posix_pipeline: error paraments "
                f"{posix_config['block_size']} {posix_config['shard_size']}"
            )
            return
        layers = posix_config["block_size"] // posix_config["shard_size"]
        posix_config["shard_size"] = (
            (posix_config["shard_size"] * posix_config["compress_ratio"] // 32)
            // 4096
            * 4096
        )
        posix_config["tensor_size"] = int(posix_config["shard_size"])
        posix_config["block_size"] = int(posix_config["shard_size"] * layers)

    _preload_metrics(store_dir)
    pipeline.Stack("Posix", str(store_dir / "posix/libposixstore.so"), posix_config)
    pipeline.Stack("Compress", str(store_dir / "compress/libcompressor.so"), config)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _empty_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack("Empty", str(store_dir / "empty/libemptystore.so"), config)


def _fake_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    fake_config = copy.deepcopy(config)
    fake_config["share_buffer_enable"] = True
    pipeline.Stack("Fake", str(store_dir / "fake/libfakestore.so"), fake_config)


def _posix_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    _preload_metrics(store_dir)
    pipeline.Stack("Posix", str(store_dir / "posix/libposixstore.so"), config)


def _asu_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack("Asu", str(store_dir / "asu/libasustore.so"), config)


def _cache_fake_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    fake_config = copy.deepcopy(config)
    fake_config["share_buffer_enable"] = True
    pipeline.Stack("Fake", str(store_dir / "fake/libfakestore.so"), fake_config)
    _preload_metrics(store_dir)
    pipeline.Stack("Cache", str(store_dir / "cache/libcachestore.so"), config)


def _mooncake_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack(
        "Mooncake", str(store_dir / "mooncakestore/libmooncakestore.so"), config
    )


def _mooncake_posix_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    posix_config = copy.deepcopy(config)
    if config.get("device_id", -1) >= 0:
        posix_config |= {"tensor_size": config["shard_size"]}
    _preload_metrics(store_dir)
    pipeline.Stack("Posix", str(store_dir / "posix/libposixstore.so"), posix_config)
    pipeline.Stack(
        "Mooncake", str(store_dir / "mooncakestore/libmooncakestore.so"), config
    )


def _delegator_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack(
        "Delegator",
        str(store_dir / "delegator/libdelegator_store.so"),
        config,
    )


def _yuanrong_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    _stack_yuanrong_store(config, pipeline)


def _stack_yuanrong_store(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
) -> None:
    from ucm.store.yuanrongstore.resource_reporter import (
        start_yuanrong_resource_reporter,
    )

    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack(
        "YuanRong",
        str(store_dir / "yuanrongstore/libyuanrongstore.so"),
        config,
    )
    start_yuanrong_resource_reporter(config)


def _yuanrong_posix_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    io_engine = config.get("posix_io_engine", "psync")
    if io_engine not in ("psync", "aio"):
        raise ValueError(f"invalid posix_io_engine={io_engine} for YuanRong|Posix")
    if io_engine == "aio" and not config.get("io_direct", False):
        raise ValueError("YuanRong|Posix posix_io_engine=aio requires io_direct=true")
    store_dir = Path(__file__).resolve().parent.parent
    posix_config = copy.deepcopy(config)
    tensor_sizes = config.get("tensor_size_list")
    if config.get("device_id", -1) >= 0:
        if not tensor_sizes:
            raise ValueError("tensor_size_list is required for YuanRong|Posix")
        shard_size = int(config["shard_size"])
        block_size = int(config["block_size"])
        if shard_size <= 0 or block_size % shard_size != 0:
            raise ValueError("invalid shard_size/block_size for YuanRong|Posix")
        object_size = sum(int(size) for size in tensor_sizes)
        if config.get("io_direct", False):
            if object_size % 4096:
                raise ValueError(
                    "YuanRong object size must be aligned to 4096 bytes for "
                    "io_direct"
                )
        shards_per_block = block_size // shard_size
        posix_config["tensor_size"] = object_size
        posix_config["shard_size"] = object_size
        posix_config["block_size"] = object_size * shards_per_block
    pipeline.Stack("Posix", str(store_dir / "posix/libposixstore.so"), posix_config)
    _stack_yuanrong_store(config, pipeline)


def _dram_pipeline_builder(
    config: Dict[str, object], pipeline: ucmpipelinestore.PipelineStore
):
    from ucm.store.dram.resource_reporter import start_drampool_resource_reporter

    store_dir = Path(__file__).resolve().parent.parent
    pipeline.Stack("Dram", str(store_dir / "dram/libdramstore.so"), config)
    start_drampool_resource_reporter(config)


UcmPipelineStoreBuilder.register("Cache|Ds3fs", _cache_ds3fs_pipeline_builder)
UcmPipelineStoreBuilder.register("Cache|Empty", _cache_empty_pipeline_builder)
UcmPipelineStoreBuilder.register("Cache", _cache_pipeline_builder)
UcmPipelineStoreBuilder.register("Cache|Posix", _cache_posix_pipeline_builder)
UcmPipelineStoreBuilder.register("Empty", _empty_pipeline_builder)
UcmPipelineStoreBuilder.register("Fake", _fake_pipeline_builder)
UcmPipelineStoreBuilder.register("Posix", _posix_pipeline_builder)
UcmPipelineStoreBuilder.register("ASU", _asu_pipeline_builder)
UcmPipelineStoreBuilder.register(
    "Cache|Compress|Posix", _build_cache_compress_posix_pipeline
)
UcmPipelineStoreBuilder.register("Cache|Fake", _cache_fake_pipeline_builder)
UcmPipelineStoreBuilder.register("Mooncake", _mooncake_pipeline_builder)
UcmPipelineStoreBuilder.register("Mooncake|Posix", _mooncake_posix_pipeline_builder)
UcmPipelineStoreBuilder.register("Delegator", _delegator_pipeline_builder)
UcmPipelineStoreBuilder.register("YuanRong", _yuanrong_pipeline_builder)
UcmPipelineStoreBuilder.register("YuanRong|Posix", _yuanrong_posix_pipeline_builder)
UcmPipelineStoreBuilder.register("Dram", _dram_pipeline_builder)
