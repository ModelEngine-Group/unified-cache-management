# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise native staged dumps on a Linux CUDA host with the UCM stores built."""

import argparse
import mmap
import multiprocessing as mp
import secrets
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ucm.integration.vllm.staged_dump import DumpPublications, WorkerDump
from ucm.store.pipeline.connector import UcmPipelineStore
from ucm.store.pipeline.errors import StoreNotFoundError

SHARD_SIZE = 4096


def create_store(
    directory, pipeline, engine, layout, shards, device_id=0, unique_id=None, ranks=1,
    shared_quarantine=False,
):
    return UcmPipelineStore(
        {
            "store_pipeline": pipeline,
            "storage_backends": [directory],
            "posix_io_engine": engine,
            "posix_capacity_gb": 1,
            "posix_gc_enable": False,
            "posix_load_handle_cache_size": 16,
            "posix_shared_quarantine": shared_quarantine,
            "device_id": device_id,
            "local_rank_size": ranks,
            "tensor_layout": layout,
            "share_buffer_enable": layout == "mla",
            "unique_id": unique_id or secrets.token_hex(8),
            "tensor_size_list": [SHARD_SIZE],
            "compress_ratio": 32,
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
        try:
            posix.wait(
                posix.load_data(
                    [key] * shards,
                    list(range(shards)),
                    [[data.ctypes.data + i * SHARD_SIZE] for i in range(shards)],
                )
            )
            assert np.all(data == value)
        finally:
            del data


def read_cold_cache(cache, key, shards, value):
    output = torch.empty((shards, SHARD_SIZE), dtype=torch.uint8, device="cuda")
    cache.wait(
        cache.load_data(
            [key] * shards, list(range(shards)), [[row.data_ptr()] for row in output]
        )
    )
    assert torch.all(output == value).item()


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
        read_cold_cache(cold, key, shards, 19)
        del cold, posix


def run_shared_quarantine(engine, pipeline):
    with tempfile.TemporaryDirectory() as root:
        writer = create_store(root, pipeline, engine, "mla", 2, shared_quarantine=True)
        reader = create_store(root, pipeline, engine, "mla", 2, shared_quarantine=True)
        posix = create_store(root, "Posix", engine, "mla", 2, shared_quarantine=True)
        key = secrets.token_bytes(16)
        seed = stage(writer, key, 1, 3, 2)
        assert writer.finish_staged_files([key], 1, True)
        for ticket in reversed(seed):
            ticket.finish(True)
        read_cold_cache(reader, key, 2, 3)
        read_posix(posix, key, 2, 3)

        obsolete = stage(writer, key, 2, 7, 2)
        writer.quarantine_blocks([key])
        assert not reader.lookup([key])[0], "an independent Cache still served the old key"
        assert not posix.lookup([key])[0]
        assert not writer.finish_staged_files([key], 2, True)
        assert writer.finish_staged_files([key], 2, False)
        for ticket in obsolete:
            ticket.finish(False)

        restarted = create_store(root, pipeline, engine, "mla", 2, shared_quarantine=True)
        assert not restarted.lookup([key])[0], "quarantine did not survive Store restart"
        healed = stage(writer, key, 3, 19, 2)
        assert writer.finish_staged_files([key], 3, True)
        for ticket in reversed(healed):
            ticket.finish(True)
        assert reader.lookup([key])[0]
        read_cold_cache(reader, key, 2, 19)
        read_cold_cache(restarted, key, 2, 19)
        read_posix(posix, key, 2, 19)


def serve_rank(pipe, root, engine, layout, shards, device_id, key, cache_id):
    try:
        torch.cuda.set_device(device_id)
        cache = create_store(
            root, "Cache|Posix", engine, layout, shards, device_id, cache_id, ranks=2
        )
        posix = create_store(root, "Posix", engine, layout, shards, device_id)
        staged = {}
        with ThreadPoolExecutor(1) as executor:
            pipe.send((True, None))
            while True:
                command, *args = pipe.recv()
                if command == "stop":
                    for dump in staged.values():
                        dump.close(cache)
                    return
                if command == "stage":
                    generation, value = args
                    tickets = stage(cache, key, generation, value, shards) if key else []
                    staged[generation] = WorkerDump(
                        generation,
                        [key] if key else [],
                        len(tickets),
                        time.monotonic() + 60,
                        shards=set(range(len(tickets))),
                        tickets=dict(enumerate(tickets)),
                        sealed=True,
                    )
                    result = len(tickets)
                elif command == "missing_load":
                    try:
                        read_posix(posix, args[0], shards, 0)
                    except StoreNotFoundError:
                        result = False
                    else:
                        raise AssertionError("the injected Posix load unexpectedly succeeded")
                elif command == "decision":
                    generation, decision = args
                    dump = staged.pop(generation)
                    dump.decision = decision
                    dump.advance(cache, executor)
                    result = dump.finalizing.result(timeout=30)
                elif command == "check_archive":
                    if key:
                        read_posix(posix, key, shards, args[0])
                    result = None
                elif command == "evict_cache":
                    assert not staged
                    del cache
                    result = None
                elif command == "check_after_cache_eviction":
                    if key:
                        cold = create_store(
                            root, "Cache|Posix", engine, layout, shards, device_id
                        )
                        read_cold_cache(cold, key, shards, args[0])
                    result = None
                else:
                    raise ValueError(command)
                pipe.send((True, result))
    except BaseException:
        pipe.send((False, traceback.format_exc()))
        raise
    finally:
        pipe.close()


def receive(pipe):
    if not pipe.poll(60):
        raise TimeoutError("native worker did not respond")
    success, result = pipe.recv()
    if not success:
        raise RuntimeError(result)
    return result


def run_two_ranks(engine, layout, shards, devices):
    context = mp.get_context("spawn")
    logical_key = secrets.token_bytes(16)
    rank_keys = [logical_key, None if layout == "mla" else secrets.token_bytes(16)]
    cache_id = secrets.token_hex(8)
    with tempfile.TemporaryDirectory() as root:
        workers = []
        try:
            for device, key in zip(devices, rank_keys):
                parent, child = context.Pipe()
                process = context.Process(
                    target=serve_rank,
                    args=(child, root, engine, layout, shards, device, key, cache_id),
                )
                process.start()
                child.close()
                workers.append((parent, process))
            pipes = [pipe for pipe, _ in workers]
            for pipe in pipes:
                receive(pipe)

            scheduler = DumpPublications(2, 60)
            for label, value, fail in (
                ("seed", 3, False),
                ("failed", 7, True),
                ("recomputed", 19, False),
            ):
                if fail:
                    scheduler.quarantine([logical_key])
                generation = scheduler.reserve(label, [logical_key], fail)
                assert generation is not None
                for pipe in pipes:
                    pipe.send(("stage", generation, value))
                submitted = [receive(pipe) for pipe in pipes]
                assert submitted == [shards, 0 if layout == "mla" else shards]
                assert scheduler.prefix([logical_key]) == []
                scheduler.update({generation: {0: True}}, {})
                assert generation not in scheduler.decisions()
                second_vote = True
                if fail:
                    # The writing rank has already finished every native shard.
                    # Only rank 1 sees the load failure. In MLA it owns no dump shards.
                    pipes[1].send(("missing_load", secrets.token_bytes(16)))
                    second_vote = receive(pipes[1])
                scheduler.update({generation: {1: second_vote}}, {})
                decision = scheduler.decisions()[generation]
                assert decision == (not fail)
                # From this point the workers process only control messages.
                for pipe in pipes:
                    pipe.send(("decision", generation, decision))
                for rank, pipe in enumerate(pipes):
                    result = receive(pipe)
                    assert result is decision
                    scheduler.update({}, {generation: {rank: result}})
                    if rank == 0:
                        assert scheduler.prefix([logical_key]) == []
                assert not scheduler.needs_control_step()
                assert scheduler.prefix([logical_key]) == ([] if fail else [logical_key])
                assert not list(Path(root).rglob(f"*.tmp.{generation}"))
                for pipe in pipes:
                    pipe.send(("check_archive", 3 if fail else value))
                for pipe in pipes:
                    receive(pipe)
            for pipe in pipes:
                pipe.send(("evict_cache",))
            for pipe in pipes:
                receive(pipe)
            for pipe in pipes:
                pipe.send(("check_after_cache_eviction", 19))
            for pipe in pipes:
                receive(pipe)
        finally:
            for pipe, process in workers:
                try:
                    if process.is_alive():
                        pipe.send(("stop",))
                except (BrokenPipeError, EOFError):
                    pass
                finally:
                    pipe.close()
            for _, process in workers:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("aio", "psync"), required=True)
    parser.add_argument("--devices", type=int, nargs=2, metavar=("RANK0", "RANK1"))
    parser.add_argument(
        "--shared-quarantine",
        choices=("Cache|Posix", "Cache|Compress|Posix"),
        metavar="PIPELINE",
        help="verify durable quarantine and recovery across independent Store instances",
    )
    args = parser.parse_args()
    if args.devices is not None and args.devices[0] % 2 == args.devices[1] % 2:
        parser.error("use CUDA_VISIBLE_DEVICES to map the test GPUs to local CUDA indices 0 and 1")
    if args.shared_quarantine:
        run_shared_quarantine(args.engine, args.shared_quarantine)
        raise SystemExit(0)
    for tensor_layout in ("mla", "gqa"):
        for shard_count in (1, 2):
            if args.devices is None:
                run(args.engine, tensor_layout, shard_count)
            else:
                run_two_ranks(args.engine, tensor_layout, shard_count, args.devices)
