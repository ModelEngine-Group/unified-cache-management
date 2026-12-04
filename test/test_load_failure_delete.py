"""Scheduler-side decisions for deleting blocks after a load failure."""

import importlib.util
import unittest
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "ucm/integration/vllm/load_failure_delete.py"
)
_spec = importlib.util.spec_from_file_location("load_failure_delete", _MODULE_PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
LoadFailureDeletes = _module.LoadFailureDeletes
dumps_after_failure = _module.dumps_after_failure
is_rank0_delete_worker = _module.is_rank0_delete_worker


class RankGateTests(unittest.TestCase):
    def test_rank0_without_pipeline_parallel(self):
        self.assertTrue(is_rank0_delete_worker(0, 0, 1))
        self.assertFalse(is_rank0_delete_worker(1, 0, 1))

    def test_only_pipeline_stage0_rank0(self):
        self.assertTrue(is_rank0_delete_worker(0, 0, 4))
        self.assertFalse(is_rank0_delete_worker(0, 1, 4))
        self.assertFalse(is_rank0_delete_worker(2, 0, 4))


class LoadFailureDeletesTests(unittest.TestCase):
    def test_failure_records_each_block_once(self):
        tracker = LoadFailureDeletes()
        self.assertEqual(tracker.on_failure([b"a", b"a", b"b"]), [b"a", b"b"])
        self.assertEqual(tracker.on_failure([]), [])

    def test_same_step_dump_of_the_failed_blocks_stays_deleting(self):
        """The dump reported with the failure is the bad copy and must be removed."""
        tracker = LoadFailureDeletes()
        failed = tracker.on_failure([b"bad", b"other"])
        later = dumps_after_failure(failed, [b"bad", b"later"])
        self.assertEqual(later, [b"later"])
        self.assertEqual(tracker.on_dump_success(later), [])
        self.assertEqual(tracker.on_dump_success([b"bad"]), [b"bad"])
        self.assertEqual(tracker.on_dump_success([b"bad"]), [])

    def test_later_dump_cancels_only_deleting_blocks(self):
        tracker = LoadFailureDeletes()
        tracker.on_failure([b"bad"])
        self.assertEqual(tracker.on_dump_success([b"fresh", b"bad"]), [b"bad"])
        self.assertEqual(tracker.on_dump_success([b"fresh"]), [])

    def test_lookup_prefix_stops_at_deleting_block(self):
        tracker = LoadFailureDeletes()
        tracker.on_failure([b"bad"])
        self.assertEqual(
            tracker.prefix_before_deleting([b"ok", b"bad", b"tail"]), [b"ok"]
        )
        self.assertEqual(tracker.prefix_before_deleting([b"bad", b"tail"]), [])
        self.assertEqual(tracker.prefix_before_deleting([b"ok"]), [b"ok"])
        tracker.on_dump_success([b"bad"])
        self.assertEqual(
            tracker.prefix_before_deleting([b"ok", b"bad"]), [b"ok", b"bad"]
        )
        self.assertFalse(tracker.is_deleting(b"bad"))

    def test_is_deleting_matches_failure_set(self):
        tracker = LoadFailureDeletes()
        tracker.on_failure([b"bad"])
        self.assertTrue(tracker.is_deleting(b"bad"))
        self.assertFalse(tracker.is_deleting(b"ok"))


if __name__ == "__main__":
    unittest.main()
