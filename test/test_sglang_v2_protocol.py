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
package = types.ModuleType("sglang_v2_runtime_test")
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
    runtime = importlib.import_module(f"{package.__name__}.runtime")
    rpc = importlib.import_module(f"{package.__name__}.scheduler_rpc")


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.worker = Mock()
        self.scheduler = Mock(prepare_load=Mock(return_value=None), finish_load=Mock(return_value=None))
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

    def open_runtime(self, config=None, **topology):
        if config is None:
            config = {"store_pipeline": "Cache|Posix", "posix_roots": ["/cache"]}
        self.config_file.write_text(
            yaml.safe_dump({"ucm_connectors": [{"ucm_connector_config": config}]}),
            encoding="utf-8",
        )
        return runtime.Runtime(
            {"UCM_CONFIG_FILE": str(self.config_file)},
            unique_id="rank-domain",
            block_size=6000,
            device_id=3,
            **topology,
        )

    def test_worker_creates_domain_before_scheduler_attaches(self):
        self.open_runtime()
        config = {
            "store_pipeline": "Cache|Posix",
            "posix_roots": ["/cache"],
        }
        facts = dict(
            unique_id="rank-domain",
            block_size=8192,
            device_id=3,
            worker_index=0,
            worker_number=1,
        )
        self.assertEqual(
            self.assembler.call_args_list,
            [
                call(config, dict(facts, llm_role="worker")),
                call(config, dict(facts, llm_role="scheduler")),
            ],
        )

    def test_rank_zero_is_the_only_native_scheduler(self):
        group = object()
        self.assembler.side_effect = [
            Mock(get_worker=Mock(return_value=self.worker)),
            Mock(get_scheduler=Mock(return_value=self.scheduler)),
            Mock(get_worker=Mock(return_value=Mock())),
        ]
        endpoint = None

        def exchange(endpoints, local_endpoint, **kwargs):
            nonlocal endpoint
            if local_endpoint is not None:
                endpoint = local_endpoint
            endpoints[0] = endpoint

        with patch.object(dist, "all_gather_object", side_effect=exchange):
            leader = self.open_runtime(worker_number=2, group=group)
            self.addCleanup(leader.close)
            peer = self.open_runtime(worker_index=1, worker_number=2, group=group)
            self.addCleanup(peer.close)
        roles = [(args.args[1]["worker_index"], args.args[1]["llm_role"])
                 for args in self.assembler.call_args_list]
        self.assertEqual(roles, [(0, "worker"), (0, "scheduler"), (1, "worker")])
        for args in self.assembler.call_args_list:
            self.assertEqual(args.args[1]["unique_id"], "rank-domain")
            self.assertEqual(args.args[1]["worker_number"], 2)

        keys = b"x" * 16
        self.scheduler.lookup.return_value = (b"\x01", False)
        self.assertEqual(peer.lookup(keys), (b"\x01", False))
        self.assertEqual(peer.prepare_get(keys), keys)
        peer.complete_get(keys, True)
        self.scheduler.prepare_load.assert_called_once_with(keys)
        self.scheduler.finish_load.assert_called_once_with(keys, True)

        leader_token = leader.prepare_put(keys, batch_id=1)
        peer_token = peer.prepare_put(keys, batch_id=1)
        with self.assertRaisesRegex(RuntimeError, "another dump batch"):
            peer.prepare_put(keys, batch_id=2)
        self.scheduler.prepare_dump.assert_called_once_with(keys)
        leader.complete_put(leader_token, True)
        self.scheduler.finish_dump.assert_not_called()
        peer.complete_put(peer_token, False)
        self.scheduler.finish_dump.assert_called_once_with(keys, False)
        self.scheduler.finish_dump.reset_mock()
        leader_token = leader.prepare_put(keys, batch_id=2)
        peer_token = peer.prepare_put(keys, batch_id=2)
        peer.complete_put(peer_token, True)
        self.scheduler.finish_dump.assert_not_called()
        leader.complete_put(leader_token, True)
        self.scheduler.finish_dump.assert_called_once_with(keys, True)
        self.assertEqual(peer.prepare_offload(), ())
        self.scheduler.prepare_offload.assert_not_called()

    def test_failed_native_prepare_does_not_register_partial_dump(self):
        owner = rpc.SchedulerOwner(self.scheduler)
        first, second = b"x" * 16, b"y" * 16
        owner.call("prepare_dump", first, 1)
        self.scheduler.prepare_dump.side_effect = RuntimeError("out of space")
        with self.assertRaisesRegex(RuntimeError, "out of space"):
            owner.call("prepare_dump", first + second, 1)
        owner.call("finish_dump", first, True, 1)
        self.scheduler.finish_dump.assert_called_once_with(first, True)

    def test_legacy_single_branch_config(self):
        self.open_runtime({
            "branches": [{
                "pipe": [
                    {"store": "cache", "config": {"cache_buffer_capacity_gb": 16,
                                                  "llm_role": "both"}},
                    {"store": "posix", "config": {"posix_roots": ["/cache"],
                                                  "posix_io_direct": False}},
                ],
            }],
        })
        config, facts = self.assembler.call_args_list[0].args
        self.assertEqual(config["store_pipeline"], "Cache|Posix")
        self.assertEqual(config["cache_capacity_gb"], 16)
        self.assertNotIn("llm_role", config)
        self.assertEqual(facts["block_size"], 6000)

    def test_multiple_legacy_branches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one store_pipeline"):
            self.open_runtime({"branches": [{}, {}]})
        self.assembler.assert_not_called()

    def test_metadata_windows_use_block_ids_and_completion_status(self):
        store = self.open_runtime()
        keys = b"x" * 16
        self.scheduler.lookup_on_prefix.return_value = (0, True)
        self.assertEqual(store.lookup_on_prefix(keys), (0, True))
        store.complete_get(store.prepare_get(keys), False)
        store.complete_put(store.prepare_put(keys), True)
        self.scheduler.prepare_prefetch.return_value = keys
        store.complete_prefetch(store.prepare_prefetch(keys), True)
        self.scheduler.prepare_offload.return_value = keys
        self.assertEqual(store.prepare_offload(), (keys,))
        store.complete_offload(keys, False)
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

    def test_load_and_dump_pack_rows_and_forward_cuda_event(self):
        store = self.open_runtime()
        keys = b"x" * 16 + b"y" * 16
        context = runtime.IoContext(123)

        def blob(*words):
            return array("Q", words).tobytes()

        pointers = Mock()
        pointers.__len__ = Mock(return_value=2)
        pointers.tobytes.return_value = blob(11, 12, 21, 22)
        store.submit_get_arrays(1, (pointers, [4, 8], [0, 4]), keys, context)
        store.submit_put(
            2,
            [runtime.BlockPayload([11, 12], [4, 8], [0, 4]),
             runtime.BlockPayload([21, 22], [8, 4], [0, 8])],
            (keys, None),
            context,
        )
        self.worker.load.assert_called_once_with(
            1, keys, blob(11, 12, 21, 22), blob(4, 8, 4, 8), blob(0, 4, 0, 4),
            prerequisite_handle=123,
        )
        self.worker.dump.assert_called_once_with(
            2, keys, blob(11, 12, 21, 22), blob(4, 8, 8, 4), blob(0, 4, 0, 8),
            prerequisite_handle=123,
        )
        self.worker.get_finished.return_value = [(1, False), (2, True)]
        self.assertEqual(store.get_finished(), [(1, False), (2, True)])
        self.worker.get_finished.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
