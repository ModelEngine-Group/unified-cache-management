# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ctypes
import enum
import queue
import sys
import threading
import unittest
from collections import OrderedDict, deque
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import field
from functools import wraps
from types import SimpleNamespace
from typing import NamedTuple, Sequence
from unittest.mock import Mock, patch

import numpy as np
from common.sglang_utils import linker_module, load_source

poll = SimpleNamespace(
    Failed=0, Bootstrapping=1, WaitingForInput=2, Transferring=3, Success=4
)


class _PoolName(str, enum.Enum):
    KV = "kv"
    SWA = "swa"
    MAMBA = "mamba"
    INDEXER = "indexer"


class _StateType(str, enum.Enum):
    MAMBA = "mamba"
    SWA = "swa"
    DSA = "dsa"


pool_name = _PoolName
pool_transfer = lambda name, **kwargs: SimpleNamespace(name=name, **kwargs)
torch_stub = SimpleNamespace(
    arange=lambda *args, device=None: np.arange(*args, dtype=np.int64),
    as_tensor=lambda data, device=None, dtype=None: np.asarray(data, dtype=np.int64),
    int64=np.int64,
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
    def init(self, prefill_dp_rank):
        pass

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
        "CommonKVManager",
        (),
        {
            "__init__": lambda self, *a, **kw: None,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "enable_all_cp_ranks_for_transfer": False,
        },
    ),
    CommonKVBootstrapServer=object,
    CommonKVReceiver=_CommonEndpoint,
    CommonKVSender=_CommonEndpoint,
    KVTransferError=_KVTransferError,
    DisaggregationMode=SimpleNamespace(PREFILL="prefill", DECODE="decode"),
    KVTransferDestination=SimpleNamespace(DEVICE="device"),
    StateType=_StateType,
    PoolName=pool_name,
    PoolTransfer=pool_transfer,
    OffloadWriteTracker=tracker_module.OffloadWriteTracker,
    torch=torch_stub,
)


def _done_future(value=True):
    fut = Future()
    fut.set_result(value)
    return fut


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
        self.aux_buffer = ctypes.create_string_buffer(b"ok", 2)
        self.manager = object.__new__(pd.UcmKVManager)
        self.manager.pp_size = 1
        self.manager.prefill_rooms = {}
        self.manager.decode_rooms = {}
        self.manager.failure_lock = threading.Lock()
        self.manager.failure_records = {}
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
        self.assertEqual(mgr._poll_decode(room), poll.WaitingForInput)
        mgr._handle_decode(
            b"KV_CHUNK_READY", room, {"chunk": 0, "start": 0, "keys": ["a"]}, []
        )
        self.assertEqual(mgr._poll_decode(room), poll.WaitingForInput)
        self.assertEqual(loads[0][0].device_indices[0], 64)
        self.assertEqual(metadata, [(0, [b"aux"])])
        loads[1][1].set_result(True)
        self.assertEqual(mgr._poll_decode(room), poll.Success)

    def test_abort_cancels_queued_io_and_releases_once_done(self):
        mgr, room = self.manager, self.room
        state = mgr.decode_rooms[room] = pd._DecodeRoom(np.empty(0), 0)
        running, queued = Future(), Future()
        running.set_running_or_notify_cancel()
        state.chunks = {0: running, 1: queued}
        mgr._abort_decode(room, "test")
        self.assertTrue(queued.cancelled())
        self.assertFalse(mgr.is_abort_release_safe(room, 0))
        running.set_result(False)
        self.assertTrue(mgr.is_abort_release_safe(room, 0))

    def test_prefill_aborted_tail_settles_to_failed_once_done(self):
        mgr, room = self.manager, self.room
        tail = Future()
        chunk = pd._OffloadChunk(0, ["tail"], None, tail, True, 0)
        state = pd._PrefillRoom(chunks=[chunk], aborted=True)
        self.assertEqual(mgr._poll_prefill(room, state), poll.Transferring)
        tail.set_result(False)
        self.assertEqual(mgr._poll_prefill(room, state), poll.Failed)
        self.assertEqual(mgr.check_status(room), poll.Failed)

    def _make_manager_init_args(self, *, sources=None, pools=None, state_types=()):
        sources = sources or {pool_name.KV: pool_name.KV}
        pools = pools or {pool: object() for pool in sources}
        linker = SimpleNamespace(
            adapter=SimpleNamespace(_store_config={"store_pipeline": "ASU"}),
            pools=pools,
            pool_group=SimpleNamespace(sources=sources),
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
        return SimpleNamespace(
            linker_wrapper=wrapper,
            shared_linker=linker,
            num_draft_entries=0,
            state_types=state_types,
            tree_cache=SimpleNamespace(),
            aux_data_ptrs=[123],
            bootstrap_room_pointer=123,
        )

    def _init_manager(
        self,
        args,
        *,
        mode=None,
        pp_size=1,
        pp_rank=0,
        is_mla=False,
        deferred_release=True,
    ):
        mgr = object.__new__(pd.UcmKVManager)
        mgr.pp_size = pp_size
        mgr.pp_rank = pp_rank
        mgr.dcp_size = 1
        mgr.attn_cp_size = 1
        mgr.attn_tp_size = 2
        mgr.is_mla_backend = is_mla
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.enable_deferred_decode_kv_release = deferred_release
        mgr.request_status = {}
        mgr.prefill_rooms = {}
        mgr.decode_rooms = {}
        pd.UcmKVManager.__init__(
            mgr,
            args,
            mode or pd.DisaggregationMode.PREFILL,
            SimpleNamespace(),
            is_mla,
        )
        return mgr

    def _make_prefill_sender(
        self,
        *,
        page_hashes,
        num_kv_indices,
        prefix_len=0,
        state_types=(),
        attn_cp_size=1,
        attn_cp_rank=0,
        all_cp=False,
        write_tracker=None,
        page_slice=None,
    ):
        submitted = []
        wait_calls = []
        sent = []
        if write_tracker is None:
            write_tracker = SimpleNamespace(
                submit_offload=lambda transfers: (
                    submitted.append(list(transfers)) or _done_future(True)
                ),
                wait_keys=lambda keys, pool=pool_name.KV: (
                    wait_calls.append((pool, list(keys))) or _done_future(True)
                ),
            )
        mgr = object.__new__(pd.UcmKVManager)
        mgr.is_mla_backend = False
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = attn_cp_size
        mgr.attn_cp_rank = attn_cp_rank
        mgr.enable_all_cp_ranks_for_transfer = all_cp
        mgr.kv_args = SimpleNamespace(
            page_size=64, device="cpu", state_types=state_types
        )
        mgr.state_sources = [pd._STATE_SOURCES[t] for t in state_types]
        mgr.write_tracker = write_tracker
        mgr.prefill_rooms = {
            self.room: pd._PrefillRoom(subscribers={("127.0.0.1", 6000)})
        }
        mgr.request_status = {self.room: poll.WaitingForInput}
        mgr.check_status = mgr.request_status.__getitem__
        mgr.update_status = lambda r, s: _monotonic_update_status(
            mgr.request_status, r, s
        )
        mgr._aux_rows = lambda idx: [(ctypes.addressof(self.aux_buffer), 2)]
        mgr._send = lambda peer, kind, room, payload, aux=(): sent.append(
            (peer, kind, room, payload, aux)
        )
        sender = pd.UcmKVSender()
        sender.kv_mgr = mgr
        sender.bootstrap_room = self.room
        sender.prefix_len = prefix_len
        sender.aux_index = 0
        sender.num_kv_indices = num_kv_indices
        sender.page_hashes = list(page_hashes)
        if page_slice is None:
            sender._prepare_send_indices = lambda kv_indices: (
                kv_indices,
                slice(0, len(kv_indices)),
                True,
                False,
            )
        else:
            sender._prepare_send_indices = lambda kv_indices: (
                kv_indices[page_slice],
                page_slice,
                True,
                False,
            )
        return mgr, sender, submitted, wait_calls, sent

    def _patch_linker(self):
        for name, value in (
            ("Empty", queue.Empty),
            ("Future", Future),
            ("PoolName", pool_name),
            ("PoolTransfer", pool_transfer),
            ("deque", deque),
            ("_OFFLOAD_POLL_INTERVAL_S", 0.001),
        ):
            p = patch.object(linker_module, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)

    def _settle_pair(self, mgr0, w0, mgr1, w1, expected_count):
        mgr0.linker._offload_queue.join()
        mgr1.linker._offload_queue.join()
        count = min(w0.num_completed_offloads(), w1.num_completed_offloads())
        self.assertEqual(count, expected_count)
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
        return verdicts

    def test_prefill_init_attaches_write_tracker_and_registers_manager(self):
        args = self._make_manager_init_args()
        mgr = self._init_manager(args)
        self.assertTrue(mgr.write_tracker._attached)
        self.assertIs(args.tree_cache._ucm_pd_manager, mgr)

    def _offload_tail(self, sender, length, kv_page, swa_page=None):
        page_size = sender.kv_mgr.kv_args.page_size
        offset = (length - 1) // page_size
        slots = np.arange(length)[None, :]
        scheduler = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=slots),
            token_to_kv_pool_allocator=SimpleNamespace(
                translate_kv_indices_for_transfer=lambda raw: (
                    raw + (kv_page - offset) * page_size
                ),
                translate_swa_indices_for_transfer=lambda raw: (
                    raw + (swa_page - offset) * page_size
                ),
            ),
        )
        req = SimpleNamespace(
            disagg_kv_sender=sender,
            origin_input_ids=range(length),
            kv=SimpleNamespace(req_pool_idx=0),
        )
        pd.maybe_offload_tail(scheduler, req)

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
        mgr.state_sources = []
        mgr.kv_args = SimpleNamespace(page_size=64, device="cpu", state_types=())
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
            [(ctypes.addressof(self.aux_buffer), 2)]
            if idx is not None
            else (_ for _ in ()).throw(AssertionError("unexpected _aux_rows(None)"))
        )
        mgr._send = lambda peer, kind, room, payload, aux=(): sent_messages.append(
            (peer, kind, room, payload, aux)
        )

        sender = pd.UcmKVSender()
        sender.kv_mgr = mgr
        sender.bootstrap_room = self.room
        sender.prefix_len = 0
        sender.aux_index = 0 if tp_rank == 0 else None
        sender.num_kv_indices = 2
        sender.page_hashes = ["full_page_0"]
        sender._prepare_send_indices = lambda kv_indices: (
            kv_indices,
            slice(0, len(kv_indices)),
            True,
            False,
        )
        return mgr, sender, wrapper, submitted, tree_finished, sent_messages

    def test_mla_tp2_tail_offload_stays_aligned_with_cross_rank_min_reduction(self):
        self._patch_linker()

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
        self._offload_tail(sender0, 65, 1)
        self._offload_tail(sender1, 65, 1)
        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)
        self.assertTrue(
            w0.offload_node(20, [pool_transfer(pool_name.KV, keys=["node_b"])])
        )
        self.assertTrue(
            w1.offload_node(20, [pool_transfer(pool_name.KV, keys=["node_b"])])
        )

        # Simulate SGLang check_hicache_events() cross-rank MIN reduction.
        verdicts = self._settle_pair(mgr0, w0, mgr1, w1, 2)
        self.assertEqual(verdicts, [True, False])

        # Only rank 0 wrote to storage; both ranks agree tail succeeded and node B failed.
        self.assertEqual(sub0, ["pd_tmp_1_tail", "node_b"])
        self.assertEqual(sub1, [])
        self.assertEqual(tree0, [([20], 20, False)])
        self.assertEqual(tree1, [([20], 20, False)])
        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(len(sent0), 1)
        self.assertEqual(sent0[0][1], b"KV_DONE")
        self.assertEqual(sent1, [])

    def test_mla_tp2_aborted_room_still_aligns_tail_fifo_and_holds_until_settled(self):
        self._patch_linker()

        ready_tasks = set()
        mgr0, sender0, w0, _, _, _ = self._make_tp_rank(0, ready_tasks=ready_tasks)
        mgr1, sender1, w1, _, _, _ = self._make_tp_rank(1, ready_tasks=ready_tasks)
        mgr0.prefill_rooms[self.room] = pd._PrefillRoom(aborted=True)
        mgr1.prefill_rooms[self.room] = pd._PrefillRoom()

        self._offload_tail(sender0, 65, 1)
        self._offload_tail(sender1, 65, 1)
        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Rank 0 holds Transferring until the enqueued tail completes.
        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]),
            poll.Transferring,
        )

        ready_tasks.add("pd_tmp_1_tail")
        self._settle_pair(mgr0, w0, mgr1, w1, 1)

        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Failed
        )
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(w0.pending_offloads, [])
        self.assertEqual(w1.pending_offloads, [])

    def test_mla_tp2_wait_keys_error_still_aligns_tail_fifo(self):
        self._patch_linker()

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

        self._offload_tail(sender0, 65, 1)
        self._offload_tail(sender1, 65, 1)
        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Rank 0 aborted on lookup failure, but still enqueued tail to keep FIFO aligned.
        self.assertTrue(mgr0.prefill_rooms[self.room].aborted)
        self.assertEqual(len(w0.pending_offloads), 1)
        self.assertEqual(len(w1.pending_offloads), 1)
        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]),
            poll.Transferring,
        )

        ready_tasks.add("pd_tmp_1_tail")
        self._settle_pair(mgr0, w0, mgr1, w1, 1)

        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Failed
        )
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(w0.pending_offloads, [])
        self.assertEqual(w1.pending_offloads, [])

    def test_dummy_cp_rank_aligns_tail_fifo_with_cross_rank_min_reduction(self):
        self._patch_linker()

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

        self._offload_tail(sender0, 65, 1)
        self._offload_tail(sender1, 65, 1)
        sender0.send([0, 1], num_kv_tokens=65)
        sender1.send([0, 1], num_kv_tokens=65)

        # Monotonic update_status keeps dummy CP rank status at Success, while
        # _poll_prefill() explicitly holds Transferring until the tail settles.
        self.assertEqual(mgr1.check_status(self.room), poll.Success)
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]),
            poll.Transferring,
        )
        self.assertEqual(len(w0.pending_offloads), 1)
        self.assertEqual(len(w1.pending_offloads), 1)

        ready_tasks.add("pd_tmp_1_tail")
        self._settle_pair(mgr0, w0, mgr1, w1, 1)

        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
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
        state.total_chunks = {0: 1}
        state.ranges[(0, 0)] = (0, 1)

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

        state.chunks[(0, 0)] = _RacingFailFuture()
        # First poll sees done() == False and must NOT re-check done() as Success.
        self.assertEqual(mgr._poll_decode(room), poll.WaitingForInput)
        # Second poll sees done() == True, inspects result() == False, and fails.
        self.assertEqual(mgr._poll_decode(room), poll.Failed)

    def test_tail_enqueue_failure_aborts_room_instead_of_raising(self):
        mgr, sender, _, _, sent = self._make_prefill_sender(
            page_hashes=["h0"], num_kv_indices=2
        )
        mgr.failure_lock = self.manager.failure_lock
        mgr.failure_records = {}
        mgr.write_tracker.submit_offload = lambda transfers: None
        self._offload_tail(sender, 65, 1)
        state = mgr.prefill_rooms[self.room]
        self.assertIsNone(state.tail_offload_future)
        self.assertTrue(state.aborted)
        self.assertIn("tail offload was not queued", mgr.failure_records[self.room])
        self.assertEqual(sent[0][1], b"ABORT")
        self.assertEqual(mgr._poll_prefill(self.room, state), poll.Failed)

    def test_sender_delegates_filtered_shard_before_registering_writes(self):
        mgr, sender, submitted, waits, sent = self._make_prefill_sender(
            page_hashes=["cached", "full"],
            prefix_len=64,
            num_kv_indices=2,
            page_slice=slice(0, 1),
        )
        with patch.object(mgr, "add_transfer_request") as register:
            sender.send([7, 8], num_kv_tokens=65)
        register.assert_called_once_with(
            self.room,
            [7],
            slice(0, 1),
            True,
            page_hashes=sender.page_hashes,
            prefix_len=64,
            aux_index=sender.aux_index,
            state_indices=None,
            tail_page=1,
            drain_only=False,
        )
        self.assertFalse(
            submitted or waits or sent or mgr.prefill_rooms[self.room].chunks
        )

    def test_send_missing_tail_offload_aborts_room_without_resubmitting(self):
        mgr, sender, submitted, waits, sent = self._make_prefill_sender(
            page_hashes=["h0"], num_kv_indices=2
        )
        mgr.failure_lock = self.manager.failure_lock
        mgr.failure_records = {}
        self.assertIsNone(mgr.prefill_rooms[self.room].tail_offload_future)
        sender.send([0, 1], num_kv_tokens=65)
        state = mgr.prefill_rooms[self.room]
        self.assertTrue(state.aborted)
        self.assertIn("Missing early tail offload", mgr.failure_records[self.room])
        self.assertEqual(mgr._poll_prefill(self.room, state), poll.Failed)
        self.assertFalse(submitted or waits or state.chunks)
        self.assertEqual(sent[0][1], b"ABORT")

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

    def test_bind_scheduler_and_manager_init_validate_eagle_and_linker_pools(self):
        def make_scheduler(*, is_eagle=False):
            linker = SimpleNamespace(
                prefetch=lambda transfers: Future(),
                offload=lambda transfers: True,
            )
            return SimpleNamespace(
                tree_cache=SimpleNamespace(
                    linker=SimpleNamespace(cache_linker=linker),
                    token_to_kv_pool_allocator=SimpleNamespace(
                        device="cuda:0",
                        get_kvcache=lambda: SimpleNamespace(
                            start_layer=20, layer_num=20
                        ),
                    ),
                    tree_core=SimpleNamespace(is_eagle=is_eagle),
                )
            )

        metadata_buffers = SimpleNamespace(
            bootstrap_room=SimpleNamespace(
                data_ptr=lambda: 1234, device=SimpleNamespace(type="cpu")
            )
        )
        args = pd.UcmKVArgs()
        args.bind_scheduler(make_scheduler(), metadata_buffers)
        self.assertEqual((args.device, args.layer_range), ("cuda:0", (20, 40)))
        with self.assertRaises(ValueError):
            pd.UcmKVArgs().bind_scheduler(
                make_scheduler(is_eagle=True), metadata_buffers
            )

        # Accepts KV + SWA source pools with StateType.SWA.
        self._init_manager(
            self._make_manager_init_args(
                sources={pool_name.KV: pool_name.KV, pool_name.SWA: pool_name.SWA},
                state_types=[_StateType.SWA],
            )
        )
        # Rejects unsupported state types (e.g., MAMBA / non-page states).
        with self.assertRaises(ValueError):
            self._init_manager(
                self._make_manager_init_args(state_types=[_StateType.MAMBA])
            )
        # Rejects StateType.SWA when linker does not expose PoolName.SWA.
        with self.assertRaises(ValueError):
            self._init_manager(
                self._make_manager_init_args(state_types=[_StateType.SWA])
            )

    def test_kv_alias_preserves_window_position_without_duplicate_transfer(self):
        sources = {
            pool_name.KV: pool_name.KV,
            pool_name.INDEXER: pool_name.KV,
            pool_name.SWA: pool_name.SWA,
        }
        types = [_StateType.DSA, _StateType.SWA]
        resolved = pd._resolve_state_sources(types, sources)
        pages = pd._extract_state_pages(resolved, [[0, 1], [8]])
        self.assertEqual(list(pages), [pool_name.SWA])
        np.testing.assert_array_equal(pages[pool_name.SWA], [8])
        with self.assertRaises(ValueError):
            pd._extract_state_pages(resolved, [[8]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pd._resolve_state_sources(types * 2, sources)

    def test_window_tail_only_does_not_wait_on_prompt_hashes(self):
        mgr, sender, submitted, waits, sent = self._make_prefill_sender(
            page_hashes=["h0"], num_kv_indices=2, state_types=[_StateType.SWA]
        )
        self._offload_tail(sender, 65, 1, 8)
        sender.send([0, 1], state_indices=[[8]], num_kv_tokens=65)
        self.assertEqual(len(submitted), 1)
        self.assertEqual(waits, [(pool_name.KV, ["h0"])])
        state = mgr.prefill_rooms[self.room]
        self.assertEqual(mgr._poll_prefill(self.room, state), poll.Success)
        self.assertEqual(sent[0][3]["swa_keys"], ["pd_tmp_1_swa_tail"])

    def test_abort_detaches_shared_state_writes_and_drains_tail(self):
        shared, tail = Future(), Future()
        tail.set_running_or_notify_cancel()
        chunk = pd._OffloadChunk(0, [], None, tail, True, 0)
        chunk.state_futures[pool_name.SWA] = shared
        room = pd._PrefillRoom(chunks=[chunk])
        room.cancel_handoff()
        self.assertFalse(chunk.state_futures)
        self.assertFalse(shared.done())
        self.assertEqual(self.manager._poll_prefill(self.room, room), poll.Transferring)
        tail.set_result(True)
        self.assertEqual(self.manager._poll_prefill(self.room, room), poll.Failed)

    def test_tail_offload_follows_cache_and_holds_failed_bootstrap(self):
        class TransferBackend(enum.Enum):
            DEFAULT = "default"

        backend = load_source(
            "ucm/integration/sglang/patch/v0521/pd_backend_patch.py",
            ContextVar=ContextVar,
        )
        backend.__package__ = "_test_pd"
        cache = Mock()
        mixin = SimpleNamespace(
            cache_unfinished_disagg_prefill=cache,
            release_aborted_prefill_waiting_req=Mock(),
            _retire_aborted_prefill_result=Mock(),
        )
        prefill = SimpleNamespace(
            PrefillBootstrapQueue=Mock(),
            SchedulerDisaggregationPrefillMixin=mixin,
            poll_and_all_reduce_attn_cp_tp_group=Mock(return_value=[poll.Failed]),
        )
        utils = SimpleNamespace(
            TransferBackend=TransferBackend,
            KVClassType=Mock(),
            get_kv_class=Mock(_ucm_pd=False),
            DisaggregationMode=pd.DisaggregationMode,
        )
        modules = {
            "_test_pd": SimpleNamespace(pd_conn=pd, tail_offload_patch=tail_patch),
            "torch": SimpleNamespace(
                zeros=lambda n, **_: np.zeros(n, dtype=int),
                int=int,
                distributed=SimpleNamespace(get_world_size=lambda group: 1),
            ),
            "sglang.srt.arg_groups": SimpleNamespace(choices=Mock()),
            "sglang.srt.disaggregation": SimpleNamespace(
                decode=Mock(), prefill=prefill, utils=utils
            ),
            "sglang.srt.disaggregation.base": SimpleNamespace(KVPoll=poll),
            "sglang.srt.disaggregation.utils": utils,
            "sglang.srt.managers": SimpleNamespace(disagg_service=Mock()),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_disagg=lambda: SimpleNamespace(
                    disaggregation_transfer_backend="ucm"
                ),
                get_memory=Mock(),
            ),
        }
        with patch.dict(sys.modules, modules):
            backend.apply()

        sender = pd.UcmKVSender()
        sender.kv_mgr = self.manager
        sender.bootstrap_room = self.room
        req = SimpleNamespace(disagg_kv_sender=sender, output_ids=[7])
        order = []
        cache.side_effect = lambda *a, **kw: order.append("cache")
        with patch.object(
            pd, "maybe_offload_tail", side_effect=lambda *a: order.append("tail")
        ):
            mixin.cache_unfinished_disagg_prefill(mixin, req, chunked=True)
            cache.assert_called_once_with(mixin, req, chunked=False)
            mixin.cache_unfinished_disagg_prefill(mixin, req)
        self.assertEqual(order, ["cache", "cache", "tail"])

        check = prefill.poll_and_all_reduce_attn_cp_tp_group
        future = Future()
        future.set_running_or_notify_cancel()
        self.manager.prefill_rooms[self.room] = pd._PrefillRoom(
            tail_offload_future=future
        )
        self.assertEqual(check([sender], None, None), [poll.Bootstrapping])
        future.set_result(True)
        self.assertEqual(check([sender], None, None), [poll.Failed])

    def test_sender_drains_registered_tail_after_peer_failure(self):
        sender = pd.UcmKVSender()
        sender.kv_mgr = self.manager
        sender.bootstrap_room = self.room
        tail = Future()
        tail.set_running_or_notify_cancel()
        chunk = pd._OffloadChunk(0, ["tail"], None, tail, True, 0)
        state = pd._PrefillRoom(chunks=[chunk])
        self.manager.prefill_rooms[self.room] = state

        self.assertEqual(sender.poll_after_failure(), poll.Transferring)
        self.assertTrue(state.aborted)
        tail.set_result(True)
        self.assertEqual(sender.poll_after_failure(), poll.Failed)

    def test_tail_offload_future_reused_after_bootstrap_and_held_until_done(self):
        mgr, sender, submitted, waits, sent = self._make_prefill_sender(
            page_hashes=["full_page_0"], num_kv_indices=2, state_types=[_StateType.SWA]
        )
        future = Future()
        mgr.write_tracker.submit_offload = lambda ts: submitted.append(ts) or future
        mgr.prefill_rooms.clear()
        mgr.request_status[self.room] = poll.Bootstrapping
        mgr.req_to_decode_prefix_len = {}
        mgr.pp_size = 1
        self._offload_tail(sender, 64, 1, 2)
        self.assertFalse(submitted)
        self.assertNotIn(self.room, mgr.prefill_rooms)
        self._offload_tail(sender, 65, 2, 3)
        state = mgr.prefill_rooms[self.room]
        self.assertIs(state.tail_offload_future, future)
        mgr._accept_prefill(self.room)
        self.assertEqual(mgr.check_status(self.room), poll.Bootstrapping)
        self.assertNotIn(self.room, mgr.req_to_decode_prefix_len)

        handshake = {
            "ip": "127.0.0.1",
            "port": 6000,
            "prefix": 0,
            "control": True,
            "controls": 1,
            "subscribe": True,
            "subscribers": 1,
        }
        mgr._handle_prefill(b"HANDSHAKE", self.room, handshake)
        self.assertIs(mgr._accept_prefill(self.room), state)
        self.assertEqual(mgr.check_status(self.room), poll.WaitingForInput)
        self.assertEqual(mgr.req_to_decode_prefix_len[self.room], 0)
        self._offload_tail(sender, 65, 2, 3)
        self.assertEqual(len(submitted), 1)
        kv, swa = submitted[0]
        np.testing.assert_array_equal(kv.device_indices, np.arange(128, 192))
        np.testing.assert_array_equal(swa.device_indices, np.arange(192, 256))
        self.assertFalse(state.chunks or waits or sent)
        sender.send([1, 2], state_indices=[[2, 3]], num_kv_tokens=65)
        self.assertIsNone(state.tail_offload_future)
        self.assertEqual(len(submitted), 1)
        self.assertIs(state.chunks[0].tail, future)
        self.assertEqual(mgr._poll_prefill(self.room, state), poll.Transferring)
        self.assertFalse(sent)
        future.set_result(True)
        self.assertEqual(mgr._poll_prefill(self.room, state), poll.Success)
        self.assertEqual(len(sent), 1)

    def test_swa_full_page_wait_and_tail_offload_prefetch_roundtrip(self):
        submitted, wait_calls = [], []
        swa_full_future = Future()
        tracker = SimpleNamespace(
            submit_offload=lambda transfers: (
                submitted.append(list(transfers)) or _done_future(True)
            ),
            wait_keys=lambda keys, pool=pool_name.KV: (
                wait_calls.append((pool, list(keys)))
                or (swa_full_future if pool == pool_name.SWA else _done_future(True))
            ),
        )
        mgr, sender, _, _, sent = self._make_prefill_sender(
            page_hashes=["full_page_0"],
            num_kv_indices=2,
            state_types=[_StateType.SWA],
            write_tracker=tracker,
        )

        # Last chunk: 1 full + 1 tail KV page, and 1 full + 1 tail SWA page.
        self._offload_tail(sender, 65, 1, 3)
        sender.send(
            [0, 1], state_indices=[np.array([2, 3], dtype=np.int64)], num_kv_tokens=65
        )
        self.assertEqual(len(submitted), 1)
        self.assertEqual([t.name for t in submitted[0]], [pool_name.KV, pool_name.SWA])
        self.assertEqual(submitted[0][0].keys, ["pd_tmp_1_tail"])
        self.assertEqual(submitted[0][1].keys, ["pd_tmp_1_swa_tail"])
        self.assertEqual(submitted[0][1].device_indices[0], 192)
        self.assertEqual(
            wait_calls,
            [(pool_name.KV, ["full_page_0"]), (pool_name.SWA, ["full_page_0"])],
        )

        # Holds Transferring while SWA full-page write confirmation is pending.
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]),
            poll.Transferring,
        )
        swa_full_future.set_result(True)
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]), poll.Success
        )
        _, kind, _, payload, _ = sent[0]
        self.assertEqual(kind, b"KV_DONE")
        self.assertEqual(payload["keys"], ["full_page_0", "pd_tmp_1_tail"])
        self.assertEqual(payload["swa_keys"], ["full_page_0", "pd_tmp_1_swa_tail"])

        # Decode side receives KV_DONE and issues one combined KV + SWA prefetch.
        decode_mgr = self.manager
        decode_mgr.request_status[self.room] = poll.WaitingForInput
        decode_mgr.decode_rooms[self.room] = pd._DecodeRoom(
            np.arange(128).reshape(2, 64),
            0,
            state_slots={pool_name.SWA: pd._pages_to_slots([10, 11], 64, "cpu")},
        )
        decode_mgr._write_aux = lambda idx, aux: None
        prefetched = []
        decode_mgr.linker = SimpleNamespace(
            prefetch=lambda transfers: (
                prefetched.append(list(transfers)) or _done_future(True)
            )
        )
        decode_mgr._handle_decode(b"KV_DONE", self.room, payload, [b"ok"])
        self.assertEqual(len(prefetched), 1)
        self.assertEqual([t.name for t in prefetched[0]], [pool_name.KV, pool_name.SWA])
        self.assertEqual(prefetched[0][1].device_indices[0], 640)
        self.assertEqual(decode_mgr._poll_decode(self.room), poll.Success)

    def test_decode_rejects_mismatched_swa_payload(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        mgr._write_aux = lambda idx, aux: None
        for extra in ({}, {"swa_keys": ["a", "b"]}, {"other_keys": ["a"]}):
            with self.subTest(extra=extra):
                mgr.decode_rooms[room] = pd._DecodeRoom(
                    np.arange(64).reshape(1, 64),
                    0,
                    state_slots={pool_name.SWA: pd._pages_to_slots([10], 64, "cpu")},
                )
                message = {"chunk": 0, "start": 0, "keys": ["a"], **extra}
                with self.assertRaisesRegex(ValueError, "Incompatible UCM PD"):
                    mgr._handle_decode(b"KV_DONE", room, message, [b"ok"])

    def test_swa_full_page_wait_with_real_offload_write_tracker(self):
        offload_calls = []
        fake_linker = SimpleNamespace(
            offload=lambda transfers: offload_calls.append(list(transfers)) or True,
            reset=lambda: None,
            close=lambda: None,
        )
        fake_cache = SimpleNamespace(
            tree_core=SimpleNamespace(
                finish_external_linker_offload=lambda pub, lock_id, ok: None
            ),
            dec_lock_ref=lambda lock_id, params: None,
        )
        wrapper = _make_wrapper_cls()(fake_cache, fake_linker)
        tracker = tracker_module.OffloadWriteTracker(wrapper).attach()
        mgr, sender, _, _, sent = self._make_prefill_sender(
            page_hashes=["full_page_0"],
            num_kv_indices=1,
            state_types=[_StateType.SWA],
            write_tracker=tracker,
        )

        # Enqueue KV and SWA in separate PC offloads so each pool has its own receipt.
        self.assertTrue(
            wrapper.offload_node(
                10, [pool_transfer(pool_name.KV, keys=["full_page_0"])]
            )
        )
        self.assertTrue(
            wrapper.offload_node(
                11, [pool_transfer(pool_name.SWA, keys=["full_page_0"])]
            )
        )

        # Page-aligned last chunk (64 tokens): no tail offload, waits on KV then SWA.
        sender.send(
            [0], state_indices=[np.array([2], dtype=np.int64)], num_kv_tokens=64
        )
        self.assertEqual(len(offload_calls), 2)
        wrapper.commit_completed_offloads([True])
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]),
            poll.Transferring,
        )
        self.assertEqual(sent, [])

        wrapper.commit_completed_offloads([True])
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]), poll.Success
        )
        _, kind, _, payload, _ = sent[0]
        self.assertEqual(kind, b"KV_DONE")
        self.assertEqual(payload["keys"], ["full_page_0"])
        self.assertEqual(payload["swa_keys"], ["full_page_0"])

    def test_swa_multi_chunk_with_prefix_hit_and_window_suffix_slice(self):
        mgr, sender, submitted, wait_calls, sent = self._make_prefill_sender(
            page_hashes=["h0", "h1", "h2", "h3"],
            num_kv_indices=3,
            prefix_len=128,
            state_types=[_StateType.SWA],
        )

        # Chunk 0 (non-final): 1 full page (h2), no state_indices.
        sender._prepare_send_indices = lambda kv: (kv, slice(0, 1), False, False)
        sender.send([2], state_indices=None, num_kv_tokens=64)
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]),
            poll.Transferring,
        )
        _, kind0, _, payload0, _ = sent[0]
        self.assertEqual((kind0, payload0["keys"]), (b"KV_CHUNK_READY", ["h2"]))
        self.assertNotIn("swa_keys", payload0)

        # Chunk 1 (final): 1 full page (h3) + 32-token tail, SWA window covers 2 full + 1 tail.
        sender._prepare_send_indices = lambda kv: (kv, slice(1, 3), True, False)
        self._offload_tail(sender, 288, 4, 12)
        sender.send(
            [3, 4],
            state_indices=[np.array([10, 11, 12], dtype=np.int64)],
            num_kv_tokens=96,
        )
        self.assertEqual([t.name for t in submitted[0]], [pool_name.KV, pool_name.SWA])
        self.assertEqual(
            wait_calls,
            [
                (pool_name.KV, ["h2"]),
                (pool_name.KV, ["h3"]),
                (pool_name.SWA, ["h2", "h3"]),
            ],
        )
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]), poll.Success
        )
        _, kind1, _, payload1, _ = sent[1]
        self.assertEqual(kind1, b"KV_DONE")
        self.assertEqual(payload1["keys"], ["h3", "pd_tmp_1_tail"])
        self.assertEqual(payload1["swa_keys"], ["h2", "h3", "pd_tmp_1_swa_tail"])

    def test_homogeneous_pp_handshake_routing_and_heterogeneous_pp_rejection(self):
        mgr = self._init_manager(
            self._make_manager_init_args(),
            mode=pd.DisaggregationMode.DECODE,
            pp_size=2,
            pp_rank=1,
            is_mla=True,
        )
        mgr.local_ip, mgr.rank_port = "127.0.0.1", 7001
        mgr.kv_args = SimpleNamespace(
            page_size=64, device="cpu", state_types=(), layer_range=(20, 40)
        )
        mgr.request_status = {self.room: poll.Bootstrapping}
        mgr.check_status = mgr.request_status.__getitem__
        mgr.update_status = lambda r, s: _monotonic_update_status(
            mgr.request_status, r, s
        )
        mgr.failure_lock, mgr.failure_records = threading.Lock(), {}

        # Receiver accepts matching pp_size=2 and queries MLA write owner with mgr.pp_rank=1.
        receiver = object.__new__(pd.UcmKVReceiver)
        receiver.kv_mgr = mgr
        receiver.bootstrap_room = self.room
        receiver.conclude_state = None
        receiver.prefill_dp_rank = 0
        receiver.target_cp_ranks = [0]
        receiver.required_dst_info_num = 1
        receiver.prefill_info = SimpleNamespace(
            pp_size=2, enable_dsa_cache_layer_split=False, attn_tp_size=2
        )
        receiver.init(0)
        self.assertNotEqual(mgr.check_status(self.room), poll.Failed)

        owner_queries, sent_messages = [], []
        receiver.bootstrap_infos = [{"rank_ip": "127.0.0.1", "rank_port": 6001}]
        receiver._get_bootstrap_info_from_server = lambda dp, cp, tp, pp: (
            owner_queries.append((dp, cp, tp, pp))
            or {"rank_ip": "127.0.0.1", "rank_port": 6000}
        )
        mgr._send = lambda peer, kind, room, payload, aux=(): sent_messages.append(
            (peer, kind, room, payload)
        )
        receiver.send_metadata([0], aux_index=0, decode_prefix_len=0)
        self.assertEqual(owner_queries, [(0, 0, 0, 1)])
        self.assertEqual(sent_messages[0][3]["layer_range"], (20, 40))

        # Prefill accepts matching layer_range, rejects mismatch/missing, and sends ABORT.
        prefill_mgr = self.manager
        prefill_mgr.pp_size = 2
        prefill_mgr.kv_args = SimpleNamespace(page_size=64, layer_range=(20, 40))
        prefill_mgr.record_failure = lambda room, reason: (
            prefill_mgr.failure_records.setdefault(room, reason)
        )
        aborts_sent = []
        prefill_mgr._send = lambda peer, kind, room, payload, aux=(): (
            aborts_sent.append((peer, kind, room, payload))
        )
        prefill_mgr._handle_prefill(b"HANDSHAKE", self.room, sent_messages[0][3])

        with self.assertRaises(ValueError):
            prefill_mgr._handle_prefill(
                b"HANDSHAKE", 3, dict(sent_messages[0][3], layer_range=[22, 42])
            )
        prefill_mgr._abort_prefill(3, "layer mismatch")
        self.assertEqual(
            (aborts_sent[0][0], aborts_sent[0][1]), (("127.0.0.1", 7001), b"ABORT")
        )
        # Late handshake on an already-aborted room also gets ABORT.
        prefill_mgr._handle_prefill(
            b"HANDSHAKE", 3, dict(sent_messages[0][3], port=7002)
        )
        self.assertEqual(aborts_sent[1][0], ("127.0.0.1", 7002))
        with self.assertRaises(KeyError):
            prefill_mgr._handle_prefill(
                b"HANDSHAKE",
                4,
                {k: v for k, v in sent_messages[0][3].items() if k != "layer_range"},
            )

        # Receiver rejects heterogeneous PP allowed by upstream (prefill pp=4, decode pp=1).
        decode_pp1_mgr = self._init_manager(
            self._make_manager_init_args(),
            mode=pd.DisaggregationMode.DECODE,
            pp_size=1,
            is_mla=True,
        )
        decode_pp1_mgr.request_status = {2: poll.Bootstrapping}
        decode_pp1_mgr.check_status = decode_pp1_mgr.request_status.__getitem__
        decode_pp1_mgr.update_status = lambda r, s: _monotonic_update_status(
            decode_pp1_mgr.request_status, r, s
        )
        decode_pp1_mgr.failure_lock, decode_pp1_mgr.failure_records = (
            threading.Lock(),
            {},
        )
        receiver_mismatch = object.__new__(pd.UcmKVReceiver)
        receiver_mismatch.kv_mgr = decode_pp1_mgr
        receiver_mismatch.bootstrap_room = 2
        receiver_mismatch.conclude_state = None
        receiver_mismatch.target_cp_ranks = [0]
        receiver_mismatch.prefill_info = SimpleNamespace(
            pp_size=4, enable_dsa_cache_layer_split=False, attn_tp_size=2
        )
        receiver_mismatch.init(0)
        self.assertEqual(decode_pp1_mgr.check_status(2), poll.Failed)

    def test_multi_cp_all_ranks_transfer_out_of_order_single_tail_and_aux(self):
        # attn_cp_size=2, 3 total pages (h0, h1, tail): CP0 owns [0, 2) + aux, CP1 owns [2, 3) + tail.
        mgr0, sender0, sub0, _, sent0 = self._make_prefill_sender(
            page_hashes=["h0", "h1"],
            num_kv_indices=3,
            attn_cp_size=2,
            attn_cp_rank=0,
            all_cp=True,
            page_slice=slice(0, 2),
        )
        mgr1, sender1, sub1, _, sent1 = self._make_prefill_sender(
            page_hashes=["h0", "h1"],
            num_kv_indices=3,
            attn_cp_size=2,
            attn_cp_rank=1,
            all_cp=True,
            page_slice=slice(2, 3),
        )
        self._offload_tail(sender0, 160, 12)
        self._offload_tail(sender1, 160, 12)
        sender0.send([10, 11, 12], num_kv_tokens=160)
        sender1.send([10, 11, 12], num_kv_tokens=160)
        self.assertEqual((len(sub0), len(sub1)), (1, 1))
        self.assertEqual(
            mgr0._poll_prefill(self.room, mgr0.prefill_rooms[self.room]), poll.Success
        )
        self.assertEqual(
            mgr1._poll_prefill(self.room, mgr1.prefill_rooms[self.room]), poll.Success
        )
        _, kind0, _, payload0, aux0 = sent0[0]
        _, kind1, _, payload1, aux1 = sent1[0]
        self.assertEqual(
            (kind0, payload0["cp_rank"], payload0["keys"], aux0),
            (b"KV_DONE", 0, ["h0", "h1"], [b"ok"]),
        )
        self.assertEqual(
            (kind1, payload1["cp_rank"], payload1["keys"], aux1),
            (b"KV_DONE", 1, ["pd_tmp_1_tail"], []),
        )

        # Decode receives CP1 first (out of order), then CP0.
        decode_mgr = self.manager
        decode_mgr.request_status[self.room] = poll.WaitingForInput
        decode_mgr.decode_rooms[self.room] = pd._DecodeRoom(
            np.arange(192).reshape(3, 64), 0, expected_cp_ranks={0, 1}
        )
        aux_writes, prefetched = [], []
        decode_mgr._write_aux = lambda idx, aux: aux_writes.append((idx, aux))
        decode_mgr.linker = SimpleNamespace(
            prefetch=lambda transfers: (
                prefetched.append(list(transfers)) or _done_future(True)
            )
        )
        decode_mgr._handle_decode(kind1, self.room, payload1, aux1)
        self.assertEqual(aux_writes, [])
        self.assertEqual(decode_mgr._poll_decode(self.room), poll.WaitingForInput)

        decode_mgr._handle_decode(kind0, self.room, payload0, aux0)
        self.assertEqual(aux_writes, [(0, [b"ok"])])
        self.assertEqual(decode_mgr._poll_decode(self.room), poll.Success)
        self.assertEqual(len(prefetched), 2)

        # Receiver with MLA and multiple target_cp_ranks subscribes to every CP owner.
        mla_mgr = self._init_manager(
            self._make_manager_init_args(),
            mode=pd.DisaggregationMode.DECODE,
            is_mla=True,
        )
        mla_mgr.local_ip, mla_mgr.rank_port = "127.0.0.1", 7000
        mla_mgr.kv_args = SimpleNamespace(page_size=64, device="cpu", state_types=())
        mla_mgr.request_status = {9: poll.Bootstrapping}
        mla_mgr.check_status = mla_mgr.request_status.__getitem__
        mla_mgr.update_status = lambda r, s: _monotonic_update_status(
            mla_mgr.request_status, r, s
        )
        mla_mgr.failure_lock, mla_mgr.failure_records = threading.Lock(), {}
        mla_handshakes, owner_queries = [], []
        mla_mgr._send = lambda peer, kind, room, payload, aux=(): mla_handshakes.append(
            (peer, kind, room, payload)
        )
        receiver = object.__new__(pd.UcmKVReceiver)
        receiver.kv_mgr = mla_mgr
        receiver.bootstrap_room = 9
        receiver.conclude_state = None
        receiver.prefill_dp_rank = 0
        receiver.target_cp_ranks = [0, 1]
        receiver.required_dst_info_num = 2
        receiver.prefill_info = SimpleNamespace(
            pp_size=1, enable_dsa_cache_layer_split=False, attn_tp_size=2
        )
        receiver.init(0)
        self.assertNotEqual(mla_mgr.check_status(9), poll.Failed)
        receiver.bootstrap_infos = [
            {"rank_ip": "127.0.0.1", "rank_port": 6000},
            {"rank_ip": "127.0.0.1", "rank_port": 6001},
        ]
        receiver._get_bootstrap_info_from_server = lambda dp, cp, tp, pp: (
            owner_queries.append((dp, cp, tp, pp))
            or {"rank_ip": "127.0.0.1", "rank_port": 6000 + cp}
        )
        receiver.send_metadata([0, 1, 2], aux_index=0, decode_prefix_len=0)
        self.assertEqual(owner_queries, [(0, 0, 0, 0), (0, 1, 0, 0)])
        self.assertEqual(mla_mgr.decode_rooms[9].expected_cp_ranks, {0, 1})
        self.assertEqual(mla_handshakes[0][3]["cp_count"], 2)

    def test_multi_cp_empty_shards_skip_non_final_and_enforce_cp_count_and_aux(self):
        # R1: Prefill rejects handshake when cp_count mismatches local CP transfer config.
        self.manager.attn_cp_size = 4
        self.manager.enable_all_cp_ranks_for_transfer = True
        with self.assertRaises(ValueError):
            self.manager._handle_prefill(
                b"HANDSHAKE",
                20,
                {
                    "ip": "127.0.0.1",
                    "port": 7000,
                    "prefix": 0,
                    "control": True,
                    "controls": 1,
                    "subscribe": True,
                    "subscribers": 1,
                    "cp_count": 1,
                },
            )

        # R3: non-final empty shard on CP2 is skipped without enqueuing a control message.
        mgr2_nf, sender2_nf, _, _, sent2_nf = self._make_prefill_sender(
            page_hashes=["h0"],
            num_kv_indices=2,
            attn_cp_size=4,
            attn_cp_rank=2,
            all_cp=True,
        )
        sender2_nf._prepare_send_indices = lambda kv: (
            kv[:0],
            slice(0, 0),
            False,
            False,
        )
        sender2_nf.send([10], num_kv_tokens=64)
        self.assertEqual((mgr2_nf.prefill_rooms[self.room].chunks, sent2_nf), ([], []))

        # R5: CP=4, Page=2 complete roundtrip with empty KV_DONE on CP2/CP3.
        ranks = [
            self._make_prefill_sender(
                page_hashes=["h0"],
                num_kv_indices=2,
                attn_cp_size=4,
                attn_cp_rank=r,
                all_cp=True,
                page_slice=s,
            )
            for r, s in (
                (0, slice(0, 1)),
                (1, slice(1, 2)),
                (2, slice(0, 0)),
                (3, slice(0, 0)),
            )
        ]
        decode_mgr = object.__new__(pd.UcmKVManager)
        decode_mgr.decode_rooms = {
            self.room: pd._DecodeRoom(
                np.arange(128).reshape(2, 64), 0, expected_cp_ranks={0, 1, 2, 3}
            )
        }
        decode_mgr.request_status = {self.room: poll.WaitingForInput}
        decode_mgr.check_status = decode_mgr.request_status.__getitem__
        decode_mgr.update_status = lambda r, s: _monotonic_update_status(
            decode_mgr.request_status, r, s
        )
        decode_mgr._write_aux = lambda idx, aux: None
        decode_mgr.linker = SimpleNamespace(prefetch=lambda t: _done_future(True))
        for mgr, sender, _, _, sent in ranks:
            self._offload_tail(sender, 96, 11)
            sender.send([10, 11], num_kv_tokens=96)
            self.assertEqual(
                mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]), poll.Success
            )
            _, kind, _, payload, aux = sent[0]
            decode_mgr._handle_decode(kind, self.room, payload, aux)
        self.assertEqual(decode_mgr._poll_decode(self.room), poll.Success)

        # R4: CP0 missing aux or non-CP0 sending aux must be rejected.
        bad_mgr = object.__new__(pd.UcmKVManager)
        bad_mgr.decode_rooms = {
            30: pd._DecodeRoom(
                np.arange(64).reshape(1, 64), 0, expected_cp_ranks={0, 1}
            ),
            31: pd._DecodeRoom(
                np.arange(64).reshape(1, 64), 0, expected_cp_ranks={0, 1}
            ),
        }
        bad_mgr._write_aux = lambda idx, aux: None
        with self.assertRaises(ValueError):
            bad_mgr._handle_decode(
                b"KV_DONE", 30, {"cp_rank": 0, "chunk": 0, "start": 0, "keys": []}, []
            )
        with self.assertRaises(ValueError):
            bad_mgr._handle_decode(
                b"KV_DONE",
                31,
                {"cp_rank": 1, "chunk": 0, "start": 0, "keys": []},
                [b"ok"],
            )

    def test_aborted_room_cancels_and_holds_tail_offload_future_before_send(self):
        tail_future = Future()
        tail_future.set_running_or_notify_cancel()
        cancelled = []
        orig_cancel = tail_future.cancel

        def track_cancel():
            cancelled.append(True)
            return orig_cancel()

        tail_future.cancel = track_cancel
        tracker = SimpleNamespace(
            submit_offload=lambda transfers: tail_future,
            wait_keys=lambda keys, pool=pool_name.KV: _done_future(True),
        )
        mgr, sender, _, _, _ = self._make_prefill_sender(
            page_hashes=["h0"],
            num_kv_indices=2,
            write_tracker=tracker,
        )
        mgr.failure_lock = self.manager.failure_lock
        mgr.failure_records = {}
        mgr.request_status[self.room] = poll.Bootstrapping
        self._offload_tail(sender, 96, 11)
        mgr._abort_prefill(self.room, "Decode aborted early")
        self.assertEqual(cancelled, [True])
        # _poll_prefill holds Bootstrapping without prematurely flipping status to Failed.
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]),
            poll.Bootstrapping,
        )
        self.assertEqual(mgr.request_status[self.room], poll.Bootstrapping)
        tail_future.set_result(False)
        self.assertEqual(
            mgr._poll_prefill(self.room, mgr.prefill_rooms[self.room]),
            poll.Failed,
        )
        self.assertEqual(mgr.request_status[self.room], poll.Failed)

    def test_request_level_errors_are_isolated_without_crashing_scheduler(self):
        # 1. Invalid state_indices in Decode send_metadata() aborts only that room.
        dmgr = object.__new__(pd.UcmKVManager)
        dmgr.kv_args = SimpleNamespace(page_size=64, device="cpu")
        dmgr.state_sources = (pool_name.KV, pool_name.SWA)
        dmgr.decode_rooms = {}
        dmgr.failure_lock = self.manager.failure_lock
        dmgr.failure_records = {}
        dmgr.request_status = {}
        dmgr.update_status = lambda r, s: dmgr.request_status.__setitem__(r, s)
        receiver = pd.UcmKVReceiver()
        receiver.kv_mgr = dmgr
        receiver.bootstrap_room = 55
        receiver.target_cp_ranks = [0]
        receiver.send_metadata([0], aux_index=0, state_indices=[[0]])
        self.assertEqual(dmgr.request_status[55], poll.Failed)
        self.assertNotIn(55, dmgr.decode_rooms)

        # 2. ZMQError in _pump_control() is swallowed instead of escaping poll().
        class _FakeZMQError(Exception):
            pass

        class _FakeAgain(_FakeZMQError):
            pass

        fake_zmq = SimpleNamespace(NOBLOCK=1, Again=_FakeAgain, ZMQError=_FakeZMQError)

        class _FailingSocket:
            def recv_multipart(self, flags):
                raise _FakeZMQError("transient socket error")

        pmgr = object.__new__(pd.UcmKVManager)
        pmgr._closed = False
        pmgr.disaggregation_mode = pd.DisaggregationMode.DECODE
        pmgr.server_socket = _FailingSocket()
        with patch.object(pd, "zmq", fake_zmq, create=True):
            pmgr._pump_control()
