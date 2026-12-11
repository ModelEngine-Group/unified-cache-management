"""Exercise FAWA V2.8 through the real pipeline extension and ASU plugin."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
from functools import wraps
import gc
import importlib
import importlib.util
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace as NS
import weakref

import numpy as np


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def use_connector(repo, installed, metrics):
    if installed:
        import ucm.integration.vllm.hma_connector as hma
        return hma.UCMFAWAConnector, hma.KVConnectorRole, hma.UCMFAWAConnectorMetadata, hma.FAWARequestDispatchMeta
    # Use the production method bodies with the real native binding, without starting vLLM.
    tree = ast.parse((repo / "ucm/integration/vllm/hma_connector.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", "") == "UCMFAWAConnector")
    names = {
        "_configure_shared_asu_client", "_create_stores", "_close_asu_shared_client",
        "_store_gpu_buffers", "start_load_kv", "_submit_load_task", "_record_fawa_load_error",
        "_poll_pending_fawa_loads", "_wait_all_load_task", "_drain_best_effort_dump_tasks",
        "shutdown", "_get_finished", "get_transfer_results",
    }
    cls.body = [node for node in cls.body if getattr(node, "name", "") in names]
    direct = ast.parse((repo / "ucm/integration/vllm/ucm_connector.py").read_text(encoding="utf-8"))
    parent = next(node for node in direct.body if getattr(node, "name", "") == "UCMDirectConnector")
    cls.body.extend(node for node in parent.body
                    if getattr(node, "name", "") in {"_get_event_handle", "_poll_load_task"})
    cls.bases = []
    extras = {"_fawa_io_entry", "FAWALoadTask", "FAWAPendingLoad", "UCMFAWAConnectorMetadata", "FAWARequestDispatchMeta"}
    body = [node for node in tree.body if getattr(node, "name", "") in extras] + [cls]
    role = NS(WORKER="worker", SCHEDULER="scheduler")
    scope = {
        "logger": logging.getLogger("fawa-test"), "importlib": importlib,
        "KVConnectorRole": role, "threading": threading, "wraps": wraps, "dataclass": dataclass,
        "field": field, "KVConnectorMetadata": object, "KVConnectorTransferResults": NS,
        "Task": object, "UcmKVStoreBaseV1": object, "np": np, "time": time,
        "Optional": __import__("typing").Optional, "ucmmetrics": NS(update_stats=metrics.append),
    }
    scope["torch"] = __import__("torch")
    exec(compile(ast.Module(body=body, type_ignores=[]), "hma_connector.py", "exec"), scope)
    return scope["UCMFAWAConnector"], role, scope["UCMFAWAConnectorMetadata"], scope["FAWARequestDispatchMeta"]


def reject(call, message):
    try:
        call()
    except (RuntimeError, ValueError) as error:
        assert message in str(error), str(error)
        return
    raise AssertionError(f"expected failure containing {message!r}")


def run(args, directory):
    repo, plugin = args.repo.resolve(), args.plugin.resolve()
    if args.connector:
        importlib.import_module("ucm")
    else:
        package = ModuleType("ucm")
        package.__path__ = [str(repo / "ucm")]
        sys.modules["ucm"] = package
        logger_shim = ModuleType("ucm.logger")
        logger_shim.init_logger = logging.getLogger
        sys.modules["ucm.logger"] = logger_shim
    if args.windows_shims:
        os.add_dll_directory(os.environ["FAWA_TOOLCHAIN_BIN"])
        torch = ModuleType("torch")
        torch.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = torch
    host = load_file("ucm.store.pipeline.ucmpipelinestore", args.extension.resolve())
    from ucm.store.pipeline.connector import UcmPipelineStore
    from ucm.integration.vllm.rank_consistency import RankConsistencyManager

    metrics = []
    cls, roles, metadata_type, dispatch_type = use_connector(repo, args.connector, metrics)

    def connector(*, event=False, ids=None, scheduler=False, fa_only=False):
        engine = object.__new__(cls)
        engine._role = roles.SCHEDULER if scheduler else roles.WORKER
        engine.launch_config = {"enable_event_sync": event}
        engine.enable_event_sync = event
        engine.window_group_ids = () if fa_only else (1,)
        engine._asu_shared_client_handle = None
        engine.store = engine.fa_store = engine.wa_store = None
        engine.connector_configs = [
            {"ucm_connector_name": "UcmPipelineStore", "ucm_connector_config": {
                "store_pipeline": "ASU", "asu_shared_client": True,
                "kv_ns_ids": [0, 2**32 - 1] if ids is None else ids,
            }}
        ]
        return engine

    block = b"x" * 16

    def configs(engine, member, regions=(), client_id="ucm-asu-store"):
        cfg = engine.connector_configs[0]["ucm_connector_config"].copy()
        cfg.update(
            asu_shared_client_handle=engine._asu_shared_client_handle,
            unique_id=f"engine_fawa_{member}", device_id=-1 if engine._role == roles.SCHEDULER else 0,
            tensor_size=512, shard_size=512, block_size=512, store_health={"enabled": False},
        )
        if member == "fa":
            cfg.update(asu_ids=[1], asu_ips=["fake_backend"], asu_ports=[19001],
                       asu_trans_provider_backend="fake", asu_fake_backend_path=str(directory),
                       asu_client_id=client_id)
        if regions:
            cfg.update(gpu_kv_buffer_addrs=[mem.ctypes.data for mem in regions],
                       gpu_kv_buffer_sizes=[mem.nbytes for mem in regions],
                       asu_shared_memory_owner=regions)
        return cfg

    def stack(cfg, library=plugin):
        binding = host.PipelineStore()
        binding.Stack("Asu", str(library), cfg)
        store = UcmPipelineStore.__new__(UcmPipelineStore)
        store.store_ = binding
        return store

    def fail_wa():
        raise RuntimeError("WA failed before Setup")

    for ids in ([1, 1], [-1, 6], [1, 2**32], [True, 6], [1.0, 6], ["1", 6]):
        bad = connector(ids=ids)
        reject(lambda: bad._create_stores(fail_wa, fail_wa), "uint32")
        assert bad._asu_shared_client_handle is None
    bad = connector(event=True)
    reject(lambda: bad._create_stores(fail_wa, fail_wa), "enable_event_sync=false")

    a, b = (np.zeros(4096, dtype=np.uint8) for _ in range(2))
    engine = connector()

    def fa():
        cfg = configs(engine, "fa", (a, b))
        reject(lambda: stack(cfg | {"asu_shared_client_handle": 42}), "native AsuSharedClientHandle")
        result = stack(cfg)
        assert engine.fa_store is engine.wa_store is None
        return result

    engine._create_stores(fa, lambda: stack(configs(engine, "wa")))
    syncs = []
    engine.device = NS(synchronize=lambda: syncs.append(True))
    for store, memory, byte in [(engine.fa_store, a, 0x11), (engine.wa_store, b, 0x22)]:
        memory[:512] = byte
        event = engine._get_event_handle()
        assert event == 0
        store.wait(store.dump_data([block], [0], [[memory.ctypes.data]], event))
    for store, byte in [(engine.fa_store, 0x11), (engine.wa_store, 0x22)]:
        assert store.lookup([block]).tolist() == [True]
        a[1024:1536] = 0
        store.wait(store.load_data([block], [0], [[a.ctypes.data + 1024]], prerequisite_handle=0))
        assert np.all(a[1024:1536] == byte)
    assert syncs == [True, True]
    for nsid in (0, 2**32 - 1):
        assert len(list((directory / f"asu-{nsid}").glob("*.bin"))) == 1
    print("PASS T1 identical key and SQE NSIDs 0/4294967295, byte-for-byte reads, invalid IDs rejected")

    engine._close_asu_shared_client()
    engine._close_asu_shared_client()
    reject(lambda: stack(configs(engine, "wa")), "stopped")
    for fa_only in (False, True):
        scheduler = connector(scheduler=True, fa_only=fa_only)
        scheduler._create_stores(
            lambda: stack(configs(scheduler, "fa")),
            fail_wa if fa_only else lambda: stack(configs(scheduler, "wa")),
        )
        assert scheduler._asu_shared_client_handle is not engine._asu_shared_client_handle
        assert scheduler.fa_store.lookup([block]).tolist() == [True]
        assert bool(scheduler.wa_store) != fa_only
        scheduler._close_asu_shared_client()
    print("PASS T2 typed Stack, worker and independent Scheduler/FA-only, no partial publication")

    if args.fault_plugin:
        fault = args.fault_plugin.resolve()

        def verify_failure(client_id, member_count, original_error, cleanup_error, probe_file):
            def construct():
                broken = connector()
                mem = tuple(np.zeros(4096, dtype=np.uint8) for _ in range(member_count))
                weak_owner = weakref.ref(mem[0])
                wa_calls = []

                def wa():
                    wa_calls.append(True)
                    return fail_wa()

                reject(lambda: broken._create_stores(
                    lambda: stack(configs(broken, "fa", mem, client_id), probe_file), wa), original_error)
                assert broken.fa_store is broken.wa_store is None
                assert wa_calls == ([True] if original_error.startswith("WA") else [])
                reject(lambda: stack(configs(broken, "wa"), probe_file), "stopped")
                if cleanup_error:
                    reject(broken._close_asu_shared_client, cleanup_error)
                return weak_owner

            weak_owner = construct()
            gc.collect()
            assert (weak_owner() is not None) == bool(cleanup_error)

        # Use two copies so the pre-load check is meaningful for both retained failure paths.
        for client_id, original in (
            ("fawa-partial-register", "injected registration failure for B"),
            ("fawa-wa-construction", "WA failed before Setup"),
        ):
            probe = directory / (client_id + f"-{os.getpid()}" + fault.suffix)
            # Keep the plugin alongside its dependencies (its ELF may use $ORIGIN).
            probe = fault.with_name(probe.name)
            if probe.exists():
                raise RuntimeError(f"fault fixture already exists: {probe}")
            probe.write_bytes(fault.read_bytes())
            try:
                if hasattr(os, "RTLD_NOLOAD"):
                    try:
                        ctypes.CDLL(str(probe), mode=os.RTLD_NOLOAD)
                    except OSError:
                        pass
                    else:
                        raise AssertionError("test plugin mapped before failure")
                verify_failure(client_id, 2 if client_id == "fawa-partial-register" else 1,
                               original, "injected unregistration failure", probe)
                if hasattr(os, "RTLD_NOLOAD"):
                    ctypes.CDLL(str(probe), mode=os.RTLD_NOLOAD)
            finally:
                if os.name != "nt":
                    probe.unlink()
        verify_failure("fawa-failed-init", 1, "injected init failure", None, fault)
        print("PASS T3 first partially failed batch and failed WA construction retain FA owner after unwind")

    class PausingStore:
        def __init__(self, store, before_wait):
            self.store = store
            self.before_wait = before_wait
            self.waits = 0

        def __getattr__(self, name):
            return getattr(self.store, name)

        def check(self, task):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if self.store.check(task):
                    return True
                time.sleep(0.001)
            return False

        def wait(self, task):
            self.waits += 1
            self.before_wait()
            return self.store.wait(task)

    for poll_first in (False, True):
        race = connector(fa_only=not poll_first)
        race._create_stores(
            lambda: stack(configs(race, "fa", (a, b))),
            lambda: stack(configs(race, "wa")),
        )
        reached, release = threading.Event(), threading.Event()

        def pause():
            reached.set()
            assert release.wait(10)

        fa_store = PausingStore(race.fa_store, pause if poll_first else lambda: None)
        race.fa_store = fa_store
        if poll_first:
            race.wa_store = NS(load_data=lambda *args, **kwargs: fail_wa())
        race._rank_consistency = RankConsistencyManager(is_scheduler=False, use_consistency_manager=False)
        race._pending_fawa_loads, race.tp_dump_tasks = {}, {}
        race._finished_async_load_req_ids, race._failed_fawa_loads, race._async_dump_req_ids = set(), set(), set()
        race._connector_worker_meta = NS(mark_failed=lambda request: None)
        race._async_load_timeout_s = 0
        race.is_mla = False
        race.file_size = {"FA": 512, "WA": 512}
        race.device = NS(synchronize=lambda: None)
        race._extract_fa_ptr = race._extract_wa_ptr = lambda *args: [[a.ctypes.data + 1024]]
        md = metadata_type(request_meta={"r": dispatch_type(load_keys=[block], load_async=True)})
        race._get_connector_metadata = lambda: md
        original_submit = race._submit_load_task

        def submit(*pos, **kw):
            result = original_submit(*pos, **kw)
            pause()
            return result

        if not poll_first:
            race._submit_load_task = submit
        shutdowns = []
        native = race._asu_shared_client_handle

        def close():
            assert not race._pending_fawa_loads
            assert fa_store.waits == 1
            assert np.all(a[1024:1536] == 0x11)
            shutdowns.append("close")
            return native.close()

        race._asu_shared_client_handle = NS(close=close)
        a[1024:1536] = 0
        if poll_first:
            race.start_load_kv(None)
        with ThreadPoolExecutor(2) as pool:
            operation = (pool.submit(race.get_transfer_results, set()) if poll_first
                         else pool.submit(race.start_load_kv, None))
            try:
                assert reached.wait(5), "operation did not hit the barrier"
                assert bool(race._pending_fawa_loads) == poll_first
                closing = pool.submit(race.shutdown)
                with race._asu_io_cv:
                    assert race._asu_io_cv.wait_for(lambda: race._asu_io_stopped, timeout=5)
                assert not closing.done() and not shutdowns
                reject(lambda: race.get_transfer_results(set()), "stopping")
            finally:
                release.set()
            result = operation.result(timeout=10)
            closing.result(timeout=10)
        race.shutdown()
        assert shutdowns == ["close"] and fa_store.waits == 1
        if poll_first:
            assert result.finished_recving == result.failed_recving == {"r"}
            if not args.connector:
                assert {"load_bytes_total": 512} in metrics
        print(f"PASS T4{'b' if poll_first else 'a'} real FA Wait exactly once before Shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("repo", "extension", "plugin"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--fault-plugin", type=Path)
    parser.add_argument("--connector", action="store_true", help="import the Connector with installed vLLM")
    parser.add_argument("--windows-shims", action="store_true")
    with tempfile.TemporaryDirectory(prefix="fawa-native-") as directory:
        run(parser.parse_args(), Path(directory))
