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
"""Posix hotness utime rate test.

Measures how fast the store's hotness workers refresh file mtimes, so runs with
different posix_hotness_concurrency values can be compared.

How it works. A hotness update is just a utime call, so the test writes empty
files straight into the store layout (<backend>/<shard>/<32 hex chars>); that
keeps file creation cheap enough to make hundreds of thousands of blocks. Every
file starts with an mtime of one hour ago. The test then calls prefetch() on all
the blocks, which is one hotness touch per block, and polls stat until no file
has been touched for idle_second.

What it reports:
  rate        touched / utime time
  utime time  how long the store's workers spent on utime. utime(path, NULL)
              stamps each file with the moment it was touched, so the spread of
              the new mtimes is the workers' own time, with no polling in it.
  query time  how long this test spent in stat while polling. On a mount with
              slow stat this can be many times the utime time, which is why the
              rate is not derived from it.
  total time  wall clock from the first prefetch() to the end of polling.
              Polling runs while the workers are still touching files, so
              utime time and query time overlap and need not add up to it.

With cleanup = True the test works in a new subdirectory of storage_backend and
removes only that subdirectory at the end, so existing data is left alone.
With cleanup = False it uses storage_backend itself, which must then be missing
or empty, and keeps the files.

Edit the parameters below, or override any of them on the command line.
"""
import argparse
import os
import secrets
import shutil
import sys
import tempfile
import time

from ucm.store.factory_v1 import UcmConnectorFactoryV1, UcmKVStoreBaseV1

# -- what to run ------------------------------------------------------------
storage_backend = "/mnt/data"
cleanup = True  # True: work in a new subdirectory and remove it at the end

# -- store config -----------------------------------------------------------
block_size = 16384
data_dir_shard_bytes = 3  # shard dir name length; 0 puts every file under data/
posix_hotness_concurrency = 32  # utime worker count
posix_lookup_concurrency = 8

# -- workload ---------------------------------------------------------------
block_number = 163840  # files to create and touch
prefetch_batch = 1024  # block ids per prefetch() call
idle_second = 3.0  # stop after this long with no newly touched file

# Touches beyond this many pending blocks are dropped (kMaxPendingBlocks in
# ucm/store/posix/cc/hotness_tracker.cc). Only used to explain the output.
MAX_PENDING_BLOCKS = 655360

# Directory the store actually uses; set by prepare_backend().
backend_dir = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--storage-backend", default=storage_backend)
    parser.add_argument(
        "--cleanup", action=argparse.BooleanOptionalAction, default=cleanup
    )
    parser.add_argument("--block-size", type=int, default=block_size)
    parser.add_argument(
        "--data-dir-shard-bytes", type=int, default=data_dir_shard_bytes
    )
    parser.add_argument(
        "--posix-hotness-concurrency", type=int, default=posix_hotness_concurrency
    )
    parser.add_argument(
        "--posix-lookup-concurrency", type=int, default=posix_lookup_concurrency
    )
    parser.add_argument("--block-number", type=int, default=block_number)
    parser.add_argument("--prefetch-batch", type=int, default=prefetch_batch)
    parser.add_argument("--idle-second", type=float, default=idle_second)
    return parser.parse_args(argv)


def apply_args(args):
    global storage_backend
    global cleanup
    global block_size
    global data_dir_shard_bytes
    global posix_hotness_concurrency
    global posix_lookup_concurrency
    global block_number
    global prefetch_batch
    global idle_second

    storage_backend = os.path.abspath(args.storage_backend)
    cleanup = args.cleanup
    block_size = args.block_size
    data_dir_shard_bytes = args.data_dir_shard_bytes
    posix_hotness_concurrency = args.posix_hotness_concurrency
    posix_lookup_concurrency = args.posix_lookup_concurrency
    block_number = args.block_number
    prefetch_batch = args.prefetch_batch
    idle_second = args.idle_second


def create_store() -> UcmKVStoreBaseV1:
    module_path = "ucm.store.pipeline.connector"
    class_name = "UcmPipelineStore"
    config = {}
    config["store_pipeline"] = "Posix"
    config["storage_backends"] = [backend_dir]
    config["tensor_size"] = block_size
    config["shard_size"] = block_size
    config["block_size"] = block_size
    config["posix_io_engine"] = "psync"
    config["io_direct"] = False
    # device_id -1 always runs the hotness tracker, so there is no switch to turn
    # it off here.
    config["device_id"] = -1
    config["data_dir_shard_bytes"] = data_dir_shard_bytes
    config["posix_lookup_concurrency"] = posix_lookup_concurrency
    config["posix_hotness_enable"] = True
    config["posix_hotness_concurrency"] = posix_hotness_concurrency
    # GC would delete files while they are being touched, so keep it off here.
    config["posix_gc_enable"] = False
    return UcmConnectorFactoryV1.create_connector(class_name, config, module_path)


def prepare_backend():
    global backend_dir
    if cleanup:
        os.makedirs(storage_backend, exist_ok=True)
        backend_dir = tempfile.mkdtemp(prefix="ucm_hotness_test_", dir=storage_backend)
    else:
        if os.path.exists(storage_backend) and os.listdir(storage_backend):
            sys.exit(
                f"backend {storage_backend} is not empty; use cleanup = True "
                "to work in a subdirectory, or pick a new or empty directory"
            )
        os.makedirs(storage_backend, exist_ok=True)
        backend_dir = storage_backend
    print(f"working in {backend_dir}")
    if data_dir_shard_bytes == 0:
        os.makedirs(os.path.join(backend_dir, "data"))
        return
    for i in range(16**data_dir_shard_bytes):
        os.makedirs(os.path.join(backend_dir, f"{i:0{data_dir_shard_bytes}x}"))


def file_path(block_id):
    name = block_id.hex()
    shard = name[:data_dir_shard_bytes] if data_dir_shard_bytes > 0 else "data"
    return os.path.join(backend_dir, shard, name)


def create_files(count, mtime_ns):
    """Creates empty block files, all with the same mtime."""
    ids, paths = [], []
    for _ in range(count):
        block_id = secrets.token_bytes(16)
        path = file_path(block_id)
        with open(path, "wb"):
            pass
        os.utime(path, ns=(mtime_ns, mtime_ns))
        ids.append(block_id)
        paths.append(path)
    return ids, paths


def run_store(ids, paths, old_ns):
    store = create_store()
    time.sleep(1)  # let the hotness workers start

    tp = time.perf_counter()
    for begin in range(0, len(ids), prefetch_batch):
        store.prefetch(ids[begin : begin + prefetch_batch])

    # A touched file has a new mtime. Keep polling until no file was touched
    # for idle_second, so a run with dropped touches still ends. Only the time
    # actually spent inside os.stat counts as query time.
    remaining = list(range(len(paths)))
    new_mtimes = []
    query_time = 0.0
    last_progress = time.perf_counter()
    while remaining and time.perf_counter() - last_progress < idle_second:
        still = []
        tq = time.perf_counter()
        for i in remaining:
            mtime = os.stat(paths[i]).st_mtime_ns
            if mtime == old_ns:
                still.append(i)
            else:
                new_mtimes.append(mtime)
        query_time += time.perf_counter() - tq
        if len(still) < len(remaining):
            last_progress = time.perf_counter()
        remaining = still
        if remaining:
            time.sleep(0.05)

    total_time = time.perf_counter() - tp
    touched = len(new_mtimes)
    # utime(path, NULL) stamps each file with the moment it was touched, so the
    # spread of the new mtimes is how long the workers spent on utime, with no
    # polling in it. Linux stamps files with a coarse clock (a few ms), so a run
    # that finishes in a few milliseconds reads less precisely.
    utime_time = (max(new_mtimes) - min(new_mtimes)) / 1e9 if touched > 1 else 0.0
    print(f"hotness_concurrency : {posix_hotness_concurrency}")
    print(f"blocks              : {len(paths)}")
    print(f"touched             : {touched}")
    print(f"not_touched         : {len(remaining)}")
    rate = touched / utime_time if utime_time > 0 else 0
    print(f"rate                : {rate:.0f} utime/s")
    print(f"utime time          : {utime_time:.3f}s   (store workers calling utime)")
    print(f"query time          : {query_time:.3f}s   (this test calling stat)")
    print(f"total time          : {total_time:.3f}s   (prefetch to end of polling)")
    if remaining:
        print(
            f"\nnot_touched > 0: touches were dropped because the queue was full "
            f"(limit {MAX_PENDING_BLOCKS}), or no file was touched for "
            f"{idle_second}s; check the 'Dropped N hotness touch(es)' log."
        )
    del store


def run():
    prepare_backend()
    old_ns = time.time_ns() - 3600 * 10**9
    print(f"creating {block_number} files ...")
    ids, paths = create_files(block_number, old_ns)
    run_store(ids, paths, old_ns)


if __name__ == "__main__":
    os.environ.setdefault("UC_LOGGER_LEVEL", "info")
    apply_args(parse_args())
    try:
        run()
    finally:
        # Only the subdirectory this run created is removed.
        if cleanup and backend_dir and backend_dir != storage_backend:
            shutil.rmtree(backend_dir, ignore_errors=True)
