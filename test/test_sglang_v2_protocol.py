"""Exercise the SGLang adapter against the rebuilt Store V2 binding contract."""

import importlib
import logging
import sys
import tempfile
import types
import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock, call, patch

import yaml

directory = Path(__file__).resolve().parents[1] / "ucm/integration/sglang/v2"
package = types.ModuleType("sglang_v2_store_test")
package.__path__ = [str(directory)]
dist = Mock()
torch = types.ModuleType("torch")
torch.distributed = dist
with patch.dict(
    sys.modules,
    {
        package.__name__: package,
        "torch": torch,
        "torch.distributed": dist,
        "ucm.logger": types.SimpleNamespace(init_logger=logging.getLogger),
    },
):
    store_api = importlib.import_module(f"{package.__name__}.ucm_direct_store_adapter")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.worker = Mock()
        self.scheduler = Mock(
            prepare_load=Mock(return_value=None), finish_load=Mock(return_value=None)
        )
        self.assembler = Mock(
            side_effect=[
                Mock(get_worker=Mock(return_value=self.worker)),
                Mock(get_scheduler=Mock(return_value=self.scheduler)),
            ]
        )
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

    def test_worker_creates_domain_before_scheduler_attaches(self):
        facts = dict(
            unique_id="rank-domain",
            block_size=6000,
            device_id=3,
            worker_index=0,
            worker_number=1,
        )
        worker = Mock(get_worker=Mock(return_value=self.worker))
        scheduler = Mock(get_scheduler=Mock(return_value=self.scheduler))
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
                    "posix_data_trans_concurrency": 128,
                    "posix_io_direct": False,
                    "io_direct": True,
                    "cache_buffer_capacity_gb": 64,
                    "cache_stream_number": 8,
                }
                self.assembler.reset_mock()
                self.assembler.side_effect = [worker, scheduler]
                self.open_store(config)
                expected = dict(config, storage_backends=roots)
                expected["posix_io_depth"] = expected.pop(
                    "posix_data_trans_concurrency"
                )
                del expected["posix_io_direct"]
                self.assertEqual(
                    self.assembler.call_args_list,
                    [
                        call(expected, dict(facts, llm_role="worker")),
                        call(expected, dict(facts, llm_role="scheduler")),
                    ],
                )

    def test_rank_zero_is_the_only_native_scheduler(self):
        self.assembler.side_effect = [
            Mock(get_worker=Mock(return_value=self.worker)),
            Mock(get_scheduler=Mock(return_value=self.scheduler)),
            Mock(get_worker=Mock(return_value=Mock())),
        ]
        dist.reset_mock()
        leader, leader_worker = self.open_store(worker_number=2)
        peer, peer_worker = self.open_store(worker_index=1, worker_number=2)
        self.assertEqual(dist.mock_calls, [])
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

    def test_native_initialization_errors_propagate_without_a_collective(self):
        worker = Mock(get_worker=Mock(return_value=self.worker))
        worker_error = RuntimeError("worker failed")
        attach_error = RuntimeError("attach failed")
        cases = (
            (0, [worker_error], worker_error),
            (0, [worker, attach_error], attach_error),
            (1, [worker_error], worker_error),
        )
        for rank, steps, error in cases:
            with self.subTest(rank=rank, error=error):
                self.assembler.reset_mock()
                self.assembler.side_effect = steps
                dist.reset_mock()
                with self.assertRaises(RuntimeError) as caught:
                    self.open_store(worker_index=rank, worker_number=2)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.assembler.call_count, len(steps))
                self.assertEqual(dist.mock_calls, [])

    def test_failed_native_prepare_does_not_register_partial_dump(self):
        owner = store_api.SchedulerOwner(self.scheduler)
        first, second = b"x" * 16, b"y" * 16
        self.scheduler.prepare_dump.return_value = b"\x01"
        self.assertEqual(owner.call("prepare_dump", first), b"\x01")
        self.scheduler.prepare_dump.side_effect = RuntimeError("out of space")
        with self.assertRaisesRegex(RuntimeError, "out of space"):
            owner.call("prepare_dump", first + second)
        owner.call("finish_dump", first, True)
        self.scheduler.finish_dump.assert_called_once_with(first, True)

    def test_metadata_windows_use_block_ids_and_completion_status(self):
        scheduler, _ = self.open_store()
        keys = b"x" * 16
        self.scheduler.lookup_on_prefix.return_value = (0, True)
        self.assertEqual(scheduler.call("lookup_on_prefix", keys), (0, True))
        scheduler.call("prepare_load", keys)
        scheduler.call("finish_load", keys, False)
        scheduler.call("prepare_dump", keys)
        scheduler.call("finish_dump", keys, True)
        self.scheduler.prepare_prefetch.return_value = keys
        accepted = scheduler.call("prepare_prefetch", keys)
        scheduler.call("finish_prefetch", accepted, True)
        self.scheduler.prepare_offload.return_value = keys
        self.assertEqual(scheduler.call("prepare_offload"), keys)
        scheduler.call("finish_offload", keys, False)
        self.assertEqual(
            self.scheduler.mock_calls,
            [
                call.lookup_on_prefix(keys),
                call.prepare_load(keys),
                call.finish_load(keys, False),
                call.prepare_dump(keys),
                call.finish_dump(keys, True),
                call.prepare_prefetch(keys),
                call.finish_prefetch(keys, True),
                call.prepare_offload(),
                call.finish_offload(keys, False),
            ],
        )

    def test_load_and_dump_pack_rows(self):
        def blob(*words):
            return array("Q", words).tobytes()

        pointers = Mock()
        pointers.__len__ = Mock(return_value=2)
        pointers.tobytes.return_value = blob(11, 12, 21, 22)
        self.assertEqual(
            store_api.pack_load_arrays((pointers, blob(4, 8), blob(0, 4))),
            (blob(11, 12, 21, 22), blob(4, 8, 4, 8), blob(0, 4, 0, 4)),
        )
        payloads = [
            types.SimpleNamespace(pointers=[11, 12], sizes=[4, 8], offsets=[0, 4]),
            types.SimpleNamespace(pointers=[21, 22], sizes=[8, 4], offsets=[0, 8]),
        ]
        self.assertEqual(
            store_api.pack_dump_payloads(payloads),
            (blob(11, 12, 21, 22), blob(4, 8, 8, 4), blob(0, 4, 0, 8)),
        )


if __name__ == "__main__":
    unittest.main()
