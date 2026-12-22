# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ctypes
import unittest
from collections import deque
from concurrent.futures import Future
from dataclasses import field
from functools import wraps
from types import SimpleNamespace
from typing import Sequence

import numpy as np
from common.sglang_utils import load_source

poll = SimpleNamespace(
    Failed=0, Bootstrapping=1, WaitingForInput=2, Transferring=3, Success=4
)
pool_name = SimpleNamespace(KV="kv")
pool_transfer = lambda name, **kwargs: SimpleNamespace(name=name, **kwargs)
tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    deque=deque,
    Future=Future,
    Sequence=Sequence,
    wraps=wraps,
    PoolName=pool_name,
    PoolTransfer=pool_transfer,
)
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
    DisaggregationMode=SimpleNamespace(PREFILL="prefill", DECODE="decode"),
    PoolName=pool_name,
    PoolTransfer=pool_transfer,
    OffloadWriteTracker=tracker_module.OffloadWriteTracker,
)


class UcmPDTest(unittest.TestCase):
    def setUp(self):
        self.room = 1
        self.manager = object.__new__(pd.UcmKVManager)
        self.manager.prefill_rooms = {}
        self.manager.decode_rooms = {}
        self.manager.request_status = {self.room: poll.Bootstrapping}
        self.manager.req_to_decode_prefix_len = {}
        self.manager.check_status = self.manager.request_status.__getitem__
        self.manager.update_status = self.manager.request_status.__setitem__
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
        mgr.accept_prefill(room)
        self.assertEqual(mgr.check_status(room), poll.Bootstrapping)
        mgr._handle_prefill(
            b"HANDSHAKE", room, dict(handshake, port=5001, control=False)
        )
        mgr.accept_prefill(room)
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
