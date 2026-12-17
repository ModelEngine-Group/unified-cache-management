# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise native staged dumps on a Linux CUDA host with the UCM stores built."""

import argparse
import mmap
import secrets
import tempfile
import time

import numpy as np
import torch

from ucm.store.pipeline.connector import UcmPipelineStore

SHARD_SIZE = 4096


def create_store(directory, pipeline, engine, layout, shards):
    return UcmPipelineStore(
        {
            "store_pipeline": pipeline,
            "storage_backends": [directory],
            "posix_io_engine": engine,
            "posix_capacity_gb": 1,
            "posix_gc_enable": False,
            "posix_load_handle_cache_size": 16,
            "device_id": 0,
            "local_rank_size": 1,
            "tensor_layout": layout,
            "share_buffer_enable": layout == "mla",
            "unique_id": secrets.token_hex(8),
            "tensor_size_list": [SHARD_SIZE],
            "block_size": SHARD_SIZE * shards,
            "shard_size": SHARD_SIZE,
            "cache_buffer_capacity_gb": 1,
        }
    )


def stage(cache, key, generation, value, shards):
    source = torch.full((SHARD_SIZE,), value, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    pending = [
        cache.dump_staged_data([key], [shard], [[source.data_ptr()]], 0, generation)
        for shard in range(shards)
    ]
    for task, _ in pending:
        cache.wait(task)
    deadline = time.monotonic() + 15
    while any(ticket.result() == 0 for _, ticket in pending):
        if time.monotonic() >= deadline:
            raise TimeoutError("staged backend transfers did not finish")
        time.sleep(0.01)
    assert all(ticket.result() == 1 for _, ticket in pending)
    return [ticket for _, ticket in pending]


def read_posix(posix, key, shards, value):
    with mmap.mmap(-1, shards * SHARD_SIZE) as aligned:
        data = np.frombuffer(aligned, dtype=np.uint8)
        posix.wait(
            posix.load_data(
                [key] * shards,
                list(range(shards)),
                [[data.ctypes.data + i * SHARD_SIZE] for i in range(shards)],
            )
        )
        assert np.all(data == value)
        del data


def run(engine, layout, shards):
    with tempfile.TemporaryDirectory() as root:
        cache = create_store(root, "Cache|Posix", engine, layout, shards)
        posix = create_store(root, "Posix", engine, layout, shards)
        assert cache.supports_staged_dump()
        key = secrets.token_bytes(16)
        aborted = stage(cache, key, 1, 7, shards)
        assert not cache.lookup([key])[0]
        assert not posix.lookup([key])[0]
        assert cache.finish_staged_files([key], 1, False)
        for ticket in aborted:
            ticket.finish(False)
        assert not posix.lookup([key])[0], "an aborted generation was archived"

        for generation, value in ((2, 11), (3, 19)):
            tickets = stage(cache, key, generation, value, shards)
            assert cache.finish_staged_files([key], generation, True)
            for ticket in reversed(tickets):
                ticket.finish(True)
            assert cache.lookup([key])[0]
            # Keep this reader alive across rename to exercise its file descriptor cache.
            read_posix(posix, key, shards, value)
        discarded = stage(cache, key, 4, 27, shards)
        assert cache.finish_staged_files([key], 4, False)
        for ticket in discarded:
            ticket.finish(False)
        read_posix(posix, key, shards, 19)
        del cache
        # A separate, empty Cache instance must refill from the replacement archive.
        cold = create_store(root, "Cache|Posix", engine, layout, shards)
        output = torch.empty((shards, SHARD_SIZE), dtype=torch.uint8, device="cuda")
        cold.wait(
            cold.load_data(
                [key] * shards, list(range(shards)), [[row.data_ptr()] for row in output]
            )
        )
        assert torch.all(output == 19).item()
        del cold, posix


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("aio", "psync"), required=True)
    engine = parser.parse_args().engine
    for tensor_layout in ("mla", "gqa"):
        for shard_count in (1, 2):
            run(engine, tensor_layout, shard_count)
