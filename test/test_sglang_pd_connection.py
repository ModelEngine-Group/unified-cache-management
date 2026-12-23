# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ctypes
import queue
import threading
import unittest
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import field
from functools import wraps
from types import SimpleNamespace
from typing import NamedTuple, Sequence
from unittest.mock import patch

import numpy as np
from common.sglang_utils import linker_module, load_source

poll = SimpleNamespace(
    Failed=0, Bootstrapping=1, WaitingForInput=2, Transferring=3, Success=4
)
pool_name = SimpleNamespace(KV="kv")
pool_transfer = lambda name, **kwargs: SimpleNamespace(name=name, **kwargs)
torch_stub = SimpleNamespace(
    arange=lambda start, end, device=None: np.arange(start, end, dtype=np.int64)
)
tail_patch = load_source(
    "ucm/integration/sglang/patch/v0521/tail_offload_patch.py",
    Future=Future,
    Sequence=Sequence,
    wraps=wraps,
)
tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    deque=deque,
    Future=Future,
    Sequence=Sequence,
    wraps=wraps,
    PoolName=pool_name,
    PoolTransfer=pool_transfer,
)
class _KVTransferError(Exception):
    def __init__(self, room, message, is_from_another_rank=False):
        super().__init__(message)
        self.bootstrap_room = room
        self.is_from_another_rank = is_from_another_rank


class _CommonEndpoint:
    def clear(self):
        pass


pd = load_source(
    "ucm/integration/sglang/patch/v0521/pd_conn.py",
    ctypes=ctypes,
    field=field,
    Future=Future,
    KVPoll=poll,
    KVArgs=object,
    CommonKVManager=type(
        "CommonKVManager", (), {"__init__": lambda self, *a, **kw: None}
    ),
    CommonKVBootstrapServer=object,
    CommonKVReceiver=_CommonEndpoint,
    CommonKVSender=_CommonEndpoint,
    KVTransferError=_KVTransferError,
    DisaggregationMode=SimpleNamespace(PREFILL="prefill", DECODE="decode"),
    KVTransferDestination=SimpleNamespace(DEVICE="device"),
    PoolName=pool_name,
    PoolTransfer=pool_transfer,
    OffloadWriteTracker=tracker_module.OffloadWriteTracker,
    torch=torch_stub,
)


def _monotonic_update_status(request_status, room, status):
    current = request_status.get(room)
    if current is None:
        if status in (poll.Bootstrapping, poll.WaitingForInput):
            request_status[room] = status
        return
    if status == poll.Failed:
        request_status[room] = poll.Failed
        return
    if current == poll.Failed:
        return
    request_status[room] = max(current, status)


class _PendingNode(NamedTuple):
    lock_node_id: int
    lock_params: str
    publish_node_ids: list[int]


def _make_wrapper_cls():
    class _FakeWrapper:
        def __init__(self, cache, cache_linker):
            self.cache = cache
            self.cache_linker = cache_linker
            self.pending_loads = {}
            self.pending_offloads = []

        def offload_node(self, node_id, transfers):
            queued = self.cache_linker.offload(transfers)
            if queued:
                self.pending_offloads.append(
                    _PendingNode(node_id, f"lock-{node_id}", [node_id])
                )
            return queued

        def num_completed_offloads(self):
            return self.cache_linker.num_completed_offloads()

        def take_completed_offloads(self, count):
            return [self.cache_linker.pop_completed_offload() for _ in range(count)]

        def commit_completed_offloads(self, successes):
            assert len(successes) <= len(self.pending_offloads)
            for success in successes:
                pending = self.pending_offloads.pop(0)
                self.cache.tree_core.finish_external_linker_offload(
                    pending.publish_node_ids, pending.lock_node_id, success
                )
                self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

        def replace_pending_offload_node(self, ack_id, old_node_id, new_node_ids):
            for index, pending in enumerate(self.pending_offloads):
                if pending.lock_node_id != ack_id:
                    continue
                updated = []
                for nid in pending.publish_node_ids:
                    updated.extend(new_node_ids if nid == old_node_id else [nid])
                self.pending_offloads[index] = pending._replace(
                    publish_node_ids=updated
                )
                return

        def _release_pending_locks(self):
            self.pending_loads.clear()
            self.pending_offloads.clear()

    tail_patch.install_tail_offload_patch(_FakeWrapper)
    return _FakeWrapper


class UcmPDTest(unittest.TestCase):
    def setUp(self):
        self.room = 1
        self.manager = object.__new__(pd.UcmKVManager)
        self.manager.prefill_rooms = {}
        self.manager.decode_rooms = {}
        self.manager.request_status = {self.room: poll.Bootstrapping}
        self.manager.req_to_decode_prefix_len = {}
        self.manager.check_status = self.manager.request_status.__getitem__
        self.manager.update_status = lambda r, s: _monotonic_update_status(
            self.manager.request_status, r, s
        )
        self.manager.record_failure = lambda room, reason: None
        self.manager.kv_args = SimpleNamespace(page_size=64)

    def test_mla_write_owner_waits_for_extra_data_subscriber(self):
        mgr, room = self.manager, self.room
        mgr.is_mla_backend = True
        mgr.attn_tp_rank = 0
        handshake = {
            "ip": "127.0.0.1",
            "port": 5000,
            "prefix": 64,
            "control": True,
            "controls": 1,
            "subscribe": True,
            "subscribers": 2,
        }
        mgr._handle_prefill(b"HANDSHAKE", room, handshake)
        mgr._accept_prefill(room)
        self.assertEqual(mgr.check_status(room), poll.Bootstrapping)
        mgr._handle_prefill(
            b"HANDSHAKE", room, dict(handshake, port=5001, control=False)
        )
        mgr._accept_prefill(room)
        self.assertEqual(mgr.check_status(room), poll.WaitingForInput)
        self.assertEqual(mgr.req_to_decode_prefix_len[room], 64)

    def test_terminal_chunk_waits_for_prior_chunk_and_gpu_completion(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        mgr.decode_rooms[room] = pd._DecodeRoom(np.arange(128).reshape(2, 64), 0)
        metadata = []
        mgr._write_aux = lambda index, aux: metadata.append((index, aux))
        loads = []

        def prefetch(transfers):
            future = Future()
            loads.append((transfers[0], future))
            return future

        mgr.linker = SimpleNamespace(prefetch=prefetch)
        mgr._handle_decode(
            b"KV_DONE", room, {"chunk": 1, "start": 1, "keys": ["b"]}, [b"aux"]
        )
        loads[0][1].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)
        mgr._handle_decode(
            b"KV_CHUNK_READY", room, {"chunk": 0, "start": 0, "keys": ["a"]}, []
        )
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)
        self.assertEqual(loads[0][0].device_indices[0], 64)
        self.assertEqual(metadata, [(0, [b"aux"])])
        loads[1][1].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.Success)

    def test_abort_cancels_queued_io_and_releases_once_done(self):
        mgr, room = self.manager, self.room
        state = mgr.decode_rooms[room] = pd._DecodeRoom(np.empty(0), 0)
        running, queued = Future(), Future()
        running.set_running_or_notify_cancel()
        state.chunks = {0: running, 1: queued}
        mgr.abort_decode(room, "test")
        self.assertTrue(queued.cancelled())
        self.assertFalse(mgr.is_abort_release_safe(room, 0))
        running.set_result(False)
        self.assertTrue(mgr.is_abort_release_safe(room, 0))

    def test_prefill_aborted_tail_settles_to_failed_once_done(self):
        mgr, room = self.manager, self.room
        tail = Future()
        chunk = pd._OffloadChunk(0, ["tail"], None, tail, True, 0)
        state = pd._PrefillRoom(chunks=[chunk], aborted=True)
        self.assertEqual(mgr.poll_prefill(room, state), poll.Transferring)
        tail.set_result(False)
        self.assertEqual(mgr.poll_prefill(room, state), poll.Failed)
        self.assertEqual(mgr.check_status(room), poll.Failed)

    def test_prefill_init_attaches_write_tracker_and_registers_manager(self):
        linker = SimpleNamespace(
            adapter=SimpleNamespace(_store_config={"store_pipeline": "ASU"}),
            offload=lambda transfers: True,
            pop_completed_offload=lambda: True,
            reset=lambda: None,
            close=lambda: None,
        )
        wrapper = SimpleNamespace(
            cache_linker=linker,
            commit_completed_offloads=lambda successes: None,
            pending_offloads=[],
        )
        tree_cache = SimpleNamespace()
        args = SimpleNamespace(
            linker_wrapper=wrapper,
            shared_linker=linker,
            num_draft_entries=0,
            tree_cache=tree_cache,
            aux_data_ptrs=[123],
            bootstrap_room_pointer=123,
        )
        mgr = object.__new__(pd.UcmKVManager)
        mgr.pp_size = 1
        mgr.dcp_size = 1
        mgr.attn_cp_size = 1
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.request_status = {}
        mgr.prefill_rooms = {}
        mgr.decode_rooms = {}
        pd.UcmKVManager.__init__(
            mgr, args, pd.DisaggregationMode.PREFILL, SimpleNamespace()
        )
        self.assertTrue(mgr.write_tracker._attached)
        self.assertIs(tree_cache._ucm_pd_manager, mgr)

    def _make_tp_rank(
        self, tp_rank, *, dump_ranks=(0,), ready_tasks=None, wait_fail=None
    ):
        submitted = []
        tree_finished = []
        sent_messages = []
        ready_tasks = ready_tasks if ready_tasks is not None else set()
        wait_fail = wait_fail if wait_fail is not None else set()

        linker = object.__new__(linker_module.UcmDirectLinker)
        linker._closed = False
        linker._gc_frozen = True
        linker._layer_split_enabled = False
        linker._metrics_enabled = False
        linker._metrics_logger = None
        linker._tp_rank = tp_rank
        linker._dp_rank = 0
        linker._attn_dp_rank = 0
        linker._dump_ranks = dump_ranks
        linker._lookup_queue = queue.Queue()
        linker._lookup_thread = None
        linker._lookup_progress = OrderedDict()
        linker._pending_loads = {}
        linker._load_results = {}
        linker._load_queue = queue.Queue()
        linker._completed_loads = queue.Queue()
        linker._offload_queue = queue.Queue()
        linker._offload_results = queue.Queue()
        linker.layer_done_counter = SimpleNamespace(reset=lambda: None)

        def submit_offload(transfers, prerequisite_handle=0):
            key = transfers[0].keys[0]
            submitted.append(key)
            return [key]

        def wait(tasks):
            for key in tasks:
                if key in wait_fail:
                    raise RuntimeError("wait failed")

        linker.adapter = SimpleNamespace(
            supports_transfer_prerequisite=True,
            lookup=lambda probes, keys: [len(keys)],
            submit_offload=submit_offload,
            check=lambda task: task in ready_tasks,
            wait=wait,
            close=lambda: None,
        )
        linker._expand = lambda transfers, **kwargs: list(transfers)
        linker._partition_offload = lambda expanded: (
            list(expanded) if tp_rank in dump_ranks else []
        )
        linker._page_transfers = lambda transfers, for_io=False: list(transfers)
        linker._record_transfer_events = lambda: [
            SimpleNamespace(cuda_event=1, synchronize=lambda: None)
        ]
        linker._wait_transfer_events = lambda events: events[0].cuda_event
        linker._stop_workers = lambda: (
            linker._offload_queue.put(None),
            linker._offload_thread.join(),
        )
        linker._offload_thread = threading.Thread(
            target=linker._offload_worker, daemon=True
        )
        linker._offload_thread.start()
        self.addCleanup(linker.close)

        fake_cache = SimpleNamespace(
            tree_core=SimpleNamespace(
                finish_external_linker_offload=lambda pub, lock_id, ok: (
                    tree_finished.append((list(pub), lock_id, ok))
                )
            ),
            dec_lock_ref=lambda lock_id, params: None,
        )
        wrapper = _make_wrapper_cls()(fake_cache, linker)
        tracker = tracker_module.OffloadWriteTracker(wrapper).attach()

        mgr = object.__new__(pd.UcmKVManager)
        mgr.is_mla_backend = True
        mgr.attn_tp_rank = tp_rank
        mgr.linker = linker
        mgr.write_tracker = tracker
        mgr.kv_args = SimpleNamespace(page_size=64, device="cpu")
        mgr.prefill_rooms = {}
        mgr.decode_rooms = {}
        mgr.request_status = {self.room: poll.WaitingForInput}
        mgr.check_status = mgr.request_status.__getitem__
        mgr.update_status = lambda r, s: _monotonic_update_status(
            mgr.request_status, r, s
        )
        mgr.record_failure = lambda room, reason: reason
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr._aux_rows = lambda idx: (
            [(ctypes.addressof(ctypes.create_string_buffer(b"ok", 2)), 2)]
            if idx is not None
            else (_ for _ in ()).throw(AssertionError("unexpected _aux_rows(None)"))
        )
        mgr._send = lambda peer, kind, room, payload, aux=(): sent_messages.append(
            (peer, kind, room, payload, aux)
        )

        sender = object.__new__(pd.UcmKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = self.room
        sender.prefix_len = 0
        sender.aux_index = 0 if tp_rank == 0 else None
        sender.page_hashes = ["full_page_0"]
        sender._prepare_send_indices = lambda kv_indices: (
            kv_indices,
            slice(0, len(kv_indices)),
            True,
            False,
        )
        return mgr, sender, wrapper, submitted, tree_finished, sent_messages

    def test_mla_tp2_tail_offload_stays_aligned_with_cross_rank_min_reduction(self):
        patches = [
            patch.object(linker_module, name, value, create=True)
            for name, value in (
                ("Empty", queue.Empty),
                ("Future", Future),
                ("PoolName", pool_name),
                ("PoolTransfer", pool_transfer),
                ("deque", deque),
                ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
            )
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        ready_tasks = {"pd_tmp_1_tail", "node_b"}
        wait_fail_r0 = {"node_b"}
        mgr0, sender0, w0, sub0, tree0, sent0 = self._make_tp_rank(
            0, ready_tasks=ready_tasks, wait_fail=wait_fail_r0
        )
        mgr1, sender1, w1, sub1, tree1, sent1 = self._make_tp_rank(
            1, ready_tasks=ready_tasks
        )
        mgr0.prefill_rooms[self.room] = pd._PrefillRoom(
            subscribers={("127.0.0.1", 6000)}
        )
        mgr1.prefill_rooms[self.room] = pd._PrefillRoom()

        # Both ranks send 65 tokens (1 full page + 1 tail page) and then offload tree node B.
        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)
        self.assertTrue(
            w0.offload_node(20, [pool_transfer(pool_name.KV, keys=["node_b"])])
        )
        self.assertTrue(
            w1.offload_node(20, [pool_transfer(pool_name.KV, keys=["node_b"])])
        )

        mgr0.linker._offload_queue.join()
        mgr1.linker._offload_queue.join()

        # Simulate SGLang check_hicache_events() cross-rank MIN reduction.
        count = min(w0.num_completed_offloads(), w1.num_completed_offloads())
        self.assertEqual(count, 2)
        verdicts = [
            a and b
            for a, b in zip(
                w0.take_completed_offloads(count),
                w1.take_completed_offloads(count),
                strict=True,
            )
        ]
        self.assertEqual(verdicts, [True, False])
        w0.commit_completed_offloads(verdicts)
        w1.commit_completed_offloads(verdicts)

        # Only rank 0 wrote to storage; both ranks agree tail succeeded and node B failed.
        self.assertEqual(sub0, ["pd_tmp_1_tail", "node_b"])
        self.assertEqual(sub1, [])
        self.assertEqual(tree0, [([20], 20, False)])
        self.assertEqual(tree1, [([20], 20, False)])
        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(
            mgr1.poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(len(sent0), 1)
        self.assertEqual(sent0[0][1], b"KV_DONE")
        self.assertEqual(sent1, [])

    def test_mla_tp2_aborted_room_still_aligns_tail_fifo_and_holds_until_settled(self):
        patches = [
            patch.object(linker_module, name, value, create=True)
            for name, value in (
                ("Empty", queue.Empty),
                ("Future", Future),
                ("PoolName", pool_name),
                ("PoolTransfer", pool_transfer),
                ("deque", deque),
                ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
            )
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        ready_tasks = set()
        mgr0, sender0, w0, _, _, _ = self._make_tp_rank(0, ready_tasks=ready_tasks)
        mgr1, sender1, w1, _, _, _ = self._make_tp_rank(1, ready_tasks=ready_tasks)
        mgr0.prefill_rooms[self.room] = pd._PrefillRoom(aborted=True)
        mgr1.prefill_rooms[self.room] = pd._PrefillRoom()

        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Rank 0 holds Transferring until the enqueued tail completes.
        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]),
            poll.Transferring,
        )

        ready_tasks.add("pd_tmp_1_tail")
        mgr0.linker._offload_queue.join()
        mgr1.linker._offload_queue.join()

        count = min(w0.num_completed_offloads(), w1.num_completed_offloads())
        self.assertEqual(count, 1)
        verdicts = [
            a and b
            for a, b in zip(
                w0.take_completed_offloads(count),
                w1.take_completed_offloads(count),
                strict=True,
            )
        ]
        w0.commit_completed_offloads(verdicts)
        w1.commit_completed_offloads(verdicts)

        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Failed
        )
        self.assertEqual(
            mgr1.poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(w0.pending_offloads, [])
        self.assertEqual(w1.pending_offloads, [])

    def test_mla_tp2_wait_keys_error_still_aligns_tail_fifo(self):
        patches = [
            patch.object(linker_module, name, value, create=True)
            for name, value in (
                ("Empty", queue.Empty),
                ("Future", Future),
                ("PoolName", pool_name),
                ("PoolTransfer", pool_transfer),
                ("deque", deque),
                ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
            )
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        ready_tasks = set()
        mgr0, sender0, w0, _, _, _ = self._make_tp_rank(0, ready_tasks=ready_tasks)
        mgr1, sender1, w1, _, _, _ = self._make_tp_rank(1, ready_tasks=ready_tasks)
        mgr0.prefill_rooms[self.room] = pd._PrefillRoom(
            subscribers={("127.0.0.1", 6000)}
        )
        mgr1.prefill_rooms[self.room] = pd._PrefillRoom()

        def fail_wait_keys(keys):
            raise RuntimeError("transient wait_keys failure")

        mgr0.write_tracker.wait_keys = fail_wait_keys

        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Rank 0 aborted on lookup failure, but still enqueued tail to keep FIFO aligned.
        self.assertTrue(mgr0.prefill_rooms[self.room].aborted)
        self.assertEqual(len(w0.pending_offloads), 1)
        self.assertEqual(len(w1.pending_offloads), 1)
        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]),
            poll.Transferring,
        )

        ready_tasks.add("pd_tmp_1_tail")
        mgr0.linker._offload_queue.join()
        mgr1.linker._offload_queue.join()

        count = min(w0.num_completed_offloads(), w1.num_completed_offloads())
        self.assertEqual(count, 1)
        verdicts = [
            a and b
            for a, b in zip(
                w0.take_completed_offloads(count),
                w1.take_completed_offloads(count),
                strict=True,
            )
        ]
        w0.commit_completed_offloads(verdicts)
        w1.commit_completed_offloads(verdicts)

        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Failed
        )
        self.assertEqual(
            mgr1.poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(w0.pending_offloads, [])
        self.assertEqual(w1.pending_offloads, [])

    def test_dummy_cp_rank_aligns_tail_fifo_with_cross_rank_min_reduction(self):
        patches = [
            patch.object(linker_module, name, value, create=True)
            for name, value in (
                ("Empty", queue.Empty),
                ("Future", Future),
                ("PoolName", pool_name),
                ("PoolTransfer", pool_transfer),
                ("deque", deque),
                ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
            )
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        ready_tasks = set()
        mgr0, sender0, w0, _, _, sent0 = self._make_tp_rank(0, ready_tasks=ready_tasks)
        mgr1, sender1, w1, _, _, sent1 = self._make_tp_rank(
            0, dump_ranks=(0,), ready_tasks=ready_tasks
        )
        mgr0.is_dummy_cp_rank = False
        mgr1.is_dummy_cp_rank = True
        mgr0.prefill_rooms[self.room] = pd._PrefillRoom(
            subscribers={("127.0.0.1", 6000)}
        )

        # Simulate SGLang CommonKVSender._prepare_send_indices() on dummy CP rank:
        # sets KVPoll.Success and returns skip=True on the last chunk.
        def dummy_prepare(kv_indices):
            mgr1.update_status(self.room, poll.Success)
            return kv_indices, slice(0, len(kv_indices)), True, True

        sender1._prepare_send_indices = dummy_prepare

        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Monotonic update_status keeps dummy CP rank status at Success, while
        # poll_prefill() explicitly holds Transferring until the tail settles.
        self.assertEqual(mgr1.check_status(self.room), poll.Success)
        self.assertEqual(
            mgr1.poll_prefill(self.room, mgr1.prefill_rooms[self.room]),
            poll.Transferring,
        )
        self.assertEqual(len(w0.pending_offloads), 1)
        self.assertEqual(len(w1.pending_offloads), 1)

        ready_tasks.add("pd_tmp_1_tail")
        mgr0.linker._offload_queue.join()
        mgr1.linker._offload_queue.join()

        count = min(w0.num_completed_offloads(), w1.num_completed_offloads())
        self.assertEqual(count, 1)
        verdicts = [
            a and b
            for a, b in zip(
                w0.take_completed_offloads(count),
                w1.take_completed_offloads(count),
                strict=True,
            )
        ]
        w0.commit_completed_offloads(verdicts)
        w1.commit_completed_offloads(verdicts)

        self.assertEqual(
            mgr0.poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(
            mgr1.poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(len(sent0), 1)
        self.assertEqual(sent0[0][1], b"KV_DONE")
        self.assertEqual(sent1, [])
        self.assertEqual(w0.pending_offloads, [])
        self.assertEqual(w1.pending_offloads, [])

    def test_poll_decode_does_not_mark_success_when_future_fails_mid_poll(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        state = mgr.decode_rooms[room] = pd._DecodeRoom(np.arange(64).reshape(1, 64), 0)
        state.total_chunks = 1
        state.ranges[0] = (0, 1)

        class _RacingFailFuture:
            def __init__(self):
                self.calls = 0

            def done(self):
                self.calls += 1
                return self.calls > 1

            def result(self):
                return False

            def cancel(self):
                return False

        state.chunks[0] = _RacingFailFuture()
        # First poll sees done() == False and must NOT re-check done() as Success.
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)
        # Second poll sees done() == True, inspects result() == False, and fails.
        self.assertEqual(mgr.poll_decode(room), poll.Failed)

    def test_tail_enqueue_failure_raises_instead_of_silently_drifting_fifo(self):
        mgr = object.__new__(pd.UcmKVManager)
        mgr.is_mla_backend = True
        mgr.attn_tp_rank = 1
        mgr.kv_args = SimpleNamespace(page_size=64, device="cpu")
        mgr.write_tracker = SimpleNamespace(submit_offload=lambda transfers: None)
        mgr.prefill_rooms = {
            self.room: pd._PrefillRoom(
                prefix=0, required_controls=1, required_subscribers=1
            )
        }
        sender = object.__new__(pd.UcmKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = self.room
        sender.prefix_len = 0
        sender.aux_index = None
        sender.page_hashes = ["full_page_0"]
        sender._prepare_send_indices = lambda kv_indices: (
            kv_indices,
            slice(0, len(kv_indices)),
            True,
            False,
        )
        with self.assertRaises(RuntimeError):
            sender.send([0, 1], num_kv_tokens=65)

    def test_sender_init_sets_init_time_for_bootstrap_timeout(self):
        sender = pd.UcmKVSender()
        self.assertIsInstance(sender.init_time, float)

    def test_sender_clear_clears_failure_records_and_preserves_failure_exception(self):
        mgr = object.__new__(pd.UcmKVManager)
        mgr.prefill_rooms = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}

        # Case 1: aborted waiting request retired via clear() without failure_exception().
        sender1 = pd.UcmKVSender()
        sender1.kv_mgr = mgr
        sender1.bootstrap_room = 10
        sender1.abort()
        self.assertIn(10, mgr.failure_records)
        sender1.clear()
        self.assertNotIn(10, mgr.failure_records)

        # Case 2: failure_exception() calls clear() first and still reports the reason.
        sender2 = pd.UcmKVSender()
        sender2.kv_mgr = mgr
        sender2.bootstrap_room = 11
        sender2.abort()
        with self.assertRaises(_KVTransferError) as ctx:
            sender2.failure_exception()
        self.assertIn("Prefill aborted UCM PD", str(ctx.exception))
        self.assertFalse(ctx.exception.is_from_another_rank)
        self.assertNotIn(11, mgr.failure_records)
