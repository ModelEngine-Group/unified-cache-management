"""Exercise the SGLang adapter against the rebuilt Store V2 binding contract."""

import importlib
import logging
import sys
import tempfile
import types
import unittest
from array import array
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import yaml

directory = Path(__file__).resolve().parents[1] / "ucm/integration/sglang/v2"
package = types.ModuleType("sglang_v2_store_test")
package.__path__ = [str(directory)]
with patch.dict(
    sys.modules,
    {
        package.__name__: package,
        "ucm.logger": types.SimpleNamespace(init_logger=logging.getLogger),
    },
):
    store_api = importlib.import_module(f"{package.__name__}.ucm_direct_store_adapter")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.worker = object()
        self.worker_role = types.SimpleNamespace(get_worker=lambda: self.worker)
        self.scheduler_role = types.SimpleNamespace(get_scheduler=object)
        self.assembler = Mock()
        native = types.SimpleNamespace(Assembler=self.assembler)
        native_patch = patch.dict(sys.modules, {"ucm._libs.ucm_proxy": native})
        native_patch.start()
        self.addCleanup(native_patch.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config_file = Path(directory.name) / "ucm.yaml"

    def open_store(self, config=None, **topology):
        if config is None:
            config = {"store_pipeline": "Cache|Posix", "storage_backends": ["/cache"]}
        self.config_file.write_text(
            yaml.safe_dump({"ucm_connectors": [{"ucm_connector_config": config}]}),
            encoding="utf-8",
        )
        return store_api.create_store(
            {"UCM_CONFIG_FILE": str(self.config_file)},
            unique_id="rank-domain",
            block_size=6000,
            device_id=3,
            **topology,
        )

    def test_wait_fallback(self):
        class UcmError(Exception):
            def __init__(self, code):
                super().__init__(code)
                self.code = code

        proxy = sys.modules["ucm._libs.ucm_proxy"]
        proxy.UcmError = UcmError
        proxy.ErrorCode = types.SimpleNamespace(InvalidParam="invalid")
        for error, recovered, waits in (
            (UcmError("transfer"), False, 1),
            (UcmError("invalid"), True, 1),
            (UcmError("invalid"), False, 2),
            (RuntimeError("unexpected"), False, 2),
        ):
            with self.subTest(error=error, recovered=recovered):
                worker = Mock()
                worker.wait.side_effect = error
                worker.get_finished.side_effect = [
                    RuntimeError("poll"),
                    [(1, True)] if recovered else [],
                ]
                adapter = store_api.UcmStoreAdapter(
                    None, worker, device_id=0, set_device=None
                )
                completion = Future()
                buffers = object()
                try:
                    with self.assertLogs(store_api.logger, level="ERROR") as logs:
                        adapter._submit_job(
                            "load", worker.load, completion, resources=buffers
                        )
                        self.assertEqual(completion.result(timeout=2), recovered)
                    self.assertEqual(worker.wait.call_args_list, [call(1)] * waits)
                    self.assertEqual(
                        adapter._unconfirmed_resources, [buffers] if waits == 2 else []
                    )
                    self.assertIn("operation=load job_id=1", logs.output[1])
                    self.assertIn(str(error), logs.output[1])
                finally:
                    adapter.close()
                self.assertFalse(adapter._unconfirmed_resources)

    def test_worker_creates_domain_before_scheduler_attaches(self):
        facts = dict(
            unique_id="rank-domain",
            block_size=6000,
            device_id=3,
            worker_index=0,
            worker_number=1,
        )
        cases = (
            ("/cache", ["/cache"]),
            ("/cache:/other", ["/cache", "/other"]),
            (["/cache", "/other"], ["/cache", "/other"]),
        )
        for configured, roots in cases:
            with self.subTest(storage_backends=configured):
                config = {
                    "store_pipeline": "Cache|Posix",
                    "storage_backends": configured,
                    "posix_io_engine": "psync",
                    "posix_io_depth": 128,
                    "io_direct": True,
                    "cache_buffer_capacity_gb": 64,
                    "cache_stream_number": 8,
                }
                self.assembler.reset_mock()
                self.assembler.side_effect = [self.worker_role, self.scheduler_role]
                self.open_store(config)
                expected = dict(config, storage_backends=roots)
                self.assertEqual(
                    self.assembler.call_args_list,
                    [
                        call(expected, dict(facts, llm_role="worker")),
                        call(expected, dict(facts, llm_role="scheduler")),
                    ],
                )

    def test_rank_zero_is_the_only_native_scheduler(self):
        self.assembler.side_effect = [
            self.worker_role,
            self.scheduler_role,
            self.worker_role,
        ]
        leader, leader_worker = self.open_store(worker_number=2)
        peer, peer_worker = self.open_store(worker_index=1, worker_number=2)
        self.assertIsInstance(leader, store_api.SchedulerOwner)
        self.assertIs(leader_worker, self.worker)
        self.assertIsNone(peer)
        self.assertIsNotNone(peer_worker)
        roles = [
            (args.args[1]["worker_index"], args.args[1]["llm_role"])
            for args in self.assembler.call_args_list
        ]
        self.assertEqual(roles, [(0, "worker"), (0, "scheduler"), (1, "worker")])
        for args in self.assembler.call_args_list:
            self.assertEqual(args.args[1]["unique_id"], "rank-domain")
            self.assertEqual(args.args[1]["worker_number"], 2)

    def test_native_initialization_errors_propagate(self):
        worker_error = RuntimeError("worker failed")
        attach_error = RuntimeError("attach failed")
        cases = (
            (0, [worker_error], worker_error),
            (0, [self.worker_role, attach_error], attach_error),
            (1, [worker_error], worker_error),
        )
        for rank, steps, error in cases:
            with self.subTest(rank=rank, error=error):
                self.assembler.reset_mock()
                self.assembler.side_effect = steps
                with self.assertRaises(RuntimeError) as caught:
                    self.open_store(worker_index=rank, worker_number=2)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.assembler.call_count, len(steps))

    def test_load_and_dump_pack_rows(self):
        pointers = np.array([[11, 12], [21, 22]], dtype=np.uint64)
        sizes, offsets = array("Q", [4, 8]), array("Q", [0, 4])
        single = store_api.pack_load_arrays((pointers[:1], sizes, offsets))
        self.assertIs(single[1], sizes)
        self.assertIs(single[2], offsets)
        load = store_api.pack_load_arrays((pointers, sizes, offsets))
        self.assertIs(load[0], pointers)
        payloads = [
            types.SimpleNamespace(pointers=[11, 12], sizes=[4, 8], offsets=[0, 4]),
            types.SimpleNamespace(pointers=[21, 22], sizes=[8, 4], offsets=[0, 8]),
        ]
        dump = store_api.pack_dump_payloads(payloads)
        for buffers, lengths, positions in (
            (load, [4, 8, 4, 8], [0, 4, 0, 4]),
            (dump, [4, 8, 8, 4], [0, 4, 0, 8]),
        ):
            for buffer, expected in zip(
                buffers, ([11, 12, 21, 22], lengths, positions)
            ):
                view = memoryview(buffer)
                self.assertTrue(view.c_contiguous)
                self.assertEqual(view.itemsize, 8)
                self.assertEqual(
                    np.frombuffer(view, dtype=np.uint64).tolist(), expected
                )


if __name__ == "__main__":
    unittest.main()
