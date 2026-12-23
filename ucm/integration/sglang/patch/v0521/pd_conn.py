# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared-store PD transport for SGLang 0.5.21."""

from __future__ import annotations

import ctypes
import json
import logging
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
import torch
import zmq
from sglang.srt.disaggregation.base import KVArgs, KVPoll
from sglang.srt.disaggregation.base.conn import KVTransferDestination
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
    KVTransferError,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.utils.network import NetworkAddress

from ucm.integration.sglang.offload_write_tracker import OffloadWriteTracker

logger = logging.getLogger(__name__)
# Bound non-blocking control drains per poll() to avoid starving the scheduler loop.
_MAX_CONTROL_MESSAGES_PER_PUMP = 256


class UcmKVArgs(KVArgs):
    def bind_scheduler(self, scheduler, metadata_buffers):
        self.tree_cache = scheduler.tree_cache
        wrapper = getattr(self.tree_cache, "linker", None)
        self.linker_wrapper = wrapper
        self.shared_linker = getattr(wrapper, "cache_linker", None)
        if not (
            callable(getattr(self.shared_linker, "prefetch", None))
            and callable(getattr(self.shared_linker, "offload", None))
        ):
            raise TypeError("UCM PD requires the shared UcmDirectLinker on P and D")
        self.bootstrap_room_pointer = metadata_buffers.bootstrap_room.data_ptr()
        if metadata_buffers.bootstrap_room.device.type != "cpu":
            raise ValueError("UCM PD requires host metadata buffers")
        self.device = self.tree_cache.token_to_kv_pool_allocator.device
        if len(self.tree_cache.components) != 1 or self.tree_cache.tree_core.is_eagle:
            raise ValueError("UCM PD requires an unsharded full-attention radix tree")


@dataclass
class _PrefillRoom:
    created: float = field(default_factory=time.monotonic)
    controls: set[tuple[str, int]] = field(default_factory=set)
    subscribers: set[tuple[str, int]] = field(default_factory=set)
    chunks: list[_OffloadChunk] = field(default_factory=list)
    prefix: int | None = None
    required_controls: int = 0
    required_subscribers: int = 0
    published: int = 0
    aborted: bool = False

    def cancel_handoff(self):
        self.aborted = True
        for chunk in self.chunks:
            # The linker still owns the PC writes, which can serve other rooms.
            chunk.full = None
            if chunk.tail is not None:
                chunk.tail.cancel()


@dataclass
class _OffloadChunk:
    start: int
    keys: list[str]
    full: Future | None
    tail: Future | None
    last: bool
    aux_index: int | None


@dataclass
class _DecodeRoom:
    slots: torch.Tensor
    aux_index: int
    chunks: dict[int, Future] = field(default_factory=dict)
    ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    total_chunks: int | None = None
    aborted: bool = False

    def cancel_handoff(self):
        if self.aborted:
            return
        self.aborted = True
        for future in self.chunks.values():
            future.cancel()


class UcmKVManager(CommonKVManager):
    supports_deferred_decode_kv_release = True

    def __init__(self, args, disaggregation_mode, server_args, is_mla_backend=False):
        self.linker = args.shared_linker
        config = self.linker.adapter._store_config
        if str(config.get("store_pipeline", "")).strip().upper() != "ASU":
            raise ValueError("UCM PD requires store_pipeline=ASU")
        if args.num_draft_entries:
            raise ValueError("UCM PD cannot hand off separately allocated draft KV")
        if disaggregation_mode == DisaggregationMode.PREFILL:
            self.write_tracker: OffloadWriteTracker | None = OffloadWriteTracker(
                args.linker_wrapper
            ).attach()
        else:
            self.write_tracker = None
        args.tree_cache._ucm_pd_manager = self
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        if (
            self.pp_size != 1
            or self.dcp_size != 1
            or (self.attn_cp_size > 1 and self.enable_all_cp_ranks_for_transfer)
        ):
            raise ValueError(
                "UCM PD requires PP=1, DCP=1 and a single authoritative CP rank"
            )
        if (
            disaggregation_mode == DisaggregationMode.DECODE
            and not self.enable_deferred_decode_kv_release
        ):
            raise ValueError("UCM PD requires deferred Decode KV release")
        self.prefill_rooms: dict[int, _PrefillRoom] = {}
        self.decode_rooms: dict[int, _DecodeRoom] = {}
        self.room_pointer_index = args.aux_data_ptrs.index(args.bootstrap_room_pointer)
        self._closed = False
        self._prune_after = time.monotonic()

    def get_kv_replica_factor(self) -> int:
        # Shared-store PD writes one copy regardless of Decode fan-out.
        return 1

    def _send(self, peer, kind, room, payload, aux=()):
        addr = NetworkAddress(*peer)
        self._send_multipart_locked(
            addr.to_tcp(),
            [
                kind,
                str(room).encode("ascii"),
                json.dumps(payload).encode("utf-8"),
                *aux,
            ],
            is_ipv6=addr.is_ipv6,
        )

    def _pump_control(self):
        # Both sockets and request tables are scheduler-thread owned. The
        # linker workers handle native I/O while the scheduler polls control.
        if self._closed:
            return
        now = time.monotonic()
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and now >= self._prune_after
        ):
            self._prune_after = now + self.bootstrap_timeout
            self.prefill_rooms = {
                room: state
                for room, state in self.prefill_rooms.items()
                if room in self.request_status
                or now - state.created < self.bootstrap_timeout
            }
        for _ in range(_MAX_CONTROL_MESSAGES_PER_PUMP):
            try:
                kind, room, data, *aux = self.server_socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            except ValueError:
                logger.warning("Ignoring malformed UCM PD control message")
                continue
            room_id = None
            try:
                room_id = int(room)
                payload = json.loads(data)
                if self.disaggregation_mode == DisaggregationMode.PREFILL:
                    self._handle_prefill(kind, room_id, payload)
                else:
                    self._handle_decode(kind, room_id, payload, aux)
            except Exception as error:
                reason = f"UCM PD control handling failed: {error}"
                logger.exception("%s room=%s", reason, room_id)
                if self.disaggregation_mode == DisaggregationMode.PREFILL:
                    self.abort_prefill(room_id, reason)
                elif room_id in self.decode_rooms:
                    self.abort_decode(room_id, reason)

    def _handle_prefill(self, kind, room, message):
        if kind == b"ABORT":
            self.abort_prefill(room, message.get("reason") or "Decode aborted UCM PD")
            return
        if kind != b"HANDSHAKE":
            return
        state = self.prefill_rooms.setdefault(room, _PrefillRoom())
        if state.aborted:
            return
        peer = (message["ip"], message["port"])
        prefix = message["prefix"]
        if prefix < 0 or prefix % self.kv_args.page_size:
            raise ValueError("UCM PD prefix must be page-aligned")
        if state.prefix is not None and state.prefix != prefix:
            raise ValueError("Decode ranks reported different UCM prefix lengths")
        state.prefix = prefix
        if message["control"]:
            state.controls.add(peer)
            state.required_controls = message["controls"]
        if message["subscribe"]:
            state.subscribers.add(peer)
            state.required_subscribers = message["subscribers"]

    def _handle_decode(self, kind, room, message, aux):
        state = self.decode_rooms.get(room)
        if state is None:
            return
        if kind == b"ABORT":
            self.abort_decode(room, message.get("reason") or "Prefill aborted UCM PD")
            return
        if state.aborted or kind not in (b"KV_CHUNK_READY", b"KV_DONE"):
            return
        chunk, start, keys = message["chunk"], message["start"], message["keys"]
        if chunk in state.chunks:
            return
        end = start + len(keys)
        if chunk < 0 or start < 0 or end > len(state.slots):
            raise ValueError("UCM PD chunk is outside its allocated page range")
        if any(start < right and left < end for left, right in state.ranges.values()):
            raise ValueError("Overlapping UCM PD chunks")
        if kind == b"KV_DONE":
            if state.total_chunks is not None:
                raise ValueError("Repeated UCM PD final chunk")
            self._write_aux(state.aux_index, aux)
            state.total_chunks = chunk + 1
        state.ranges[chunk] = (start, end)
        if keys:
            transfer = PoolTransfer(
                PoolName.KV,
                device_indices=state.slots[start:end].reshape(-1),
                keys=keys,
            )
            try:
                future = self.linker.prefetch([transfer])
                if future is None:
                    raise RuntimeError("read was not queued")
            except Exception as error:
                reason = (
                    f"UCM PD Decode shared-store read submission failed "
                    f"room={room} chunk={chunk}: {error}"
                )
                logger.exception("%s", reason)
                self.abort_decode(room, reason)
                return
        else:
            future = Future()
            future.set_result(True)
        state.chunks[chunk] = future

    def _aux_rows(self, index):
        for ptr, size, row_size in zip(
            self.kv_args.aux_data_ptrs,
            self.kv_args.aux_data_lens,
            self.kv_args.aux_item_lens,
            strict=True,
        ):
            if index < 0 or (index + 1) * row_size > size:
                raise ValueError("UCM PD metadata row is out of bounds")
            yield ptr + index * row_size, row_size

    def _write_aux(self, index, aux):
        rows = list(self._aux_rows(index))
        if [size for _, size in rows] != [len(item) for item in aux]:
            raise ValueError("Incompatible UCM PD metadata layouts")
        order = [i for i in range(len(rows)) if i != self.room_pointer_index]
        order.append(self.room_pointer_index)
        for i in order:
            pointer, size = rows[i]
            ctypes.memmove(pointer, aux[i], size)

    def _accept_prefill(self, room):
        state = self.prefill_rooms.setdefault(room, _PrefillRoom())
        if (
            not state.aborted
            and state.required_controls > 0
            and len(state.controls) >= state.required_controls
            and (
                not self.is_mla_backend
                or self.attn_tp_rank != 0
                or (
                    state.required_subscribers > 0
                    and len(state.subscribers) >= state.required_subscribers
                )
            )
        ):
            self.req_to_decode_prefix_len[room] = state.prefix
            self.update_status(room, KVPoll.WaitingForInput)
        return state

    def record_failure(self, bootstrap_room: int, failure_reason: str) -> str:
        with self.failure_lock:
            return self.failure_records.setdefault(bootstrap_room, failure_reason)

    def abort_prefill(self, room, reason):
        state = self.prefill_rooms.get(room)
        if state is None or state.aborted:
            return
        if reason is not None:
            reason = self.record_failure(room, reason)
        else:
            with self.failure_lock:
                reason = self.failure_records.get(room)
        state.cancel_handoff()
        if reason is None:
            # The failing rank sends its own reason; a peer only drains its room.
            return
        for peer in state.controls | state.subscribers:
            try:
                self._send(peer, b"ABORT", room, {"reason": reason})
            except zmq.ZMQError:
                logger.warning("Could not notify Decode of UCM PD abort: %s", peer)

    def poll_prefill(self, room, state):
        if state.aborted:
            for chunk in state.chunks:
                if chunk.tail and not chunk.tail.done():
                    return KVPoll.Transferring
            self.update_status(room, KVPoll.Failed)
            return KVPoll.Failed

        while state.published < len(state.chunks):
            chunk = state.chunks[state.published]
            pending = False
            try:
                for phase, future, failure in (
                    (
                        "PC full-page confirmation",
                        chunk.full,
                        "PC offload failed or a required page lookup missed",
                    ),
                    ("tail write", chunk.tail, "offload returned failure"),
                ):
                    if future is None:
                        continue
                    if not future.done():
                        pending = True
                    elif not future.result():
                        raise RuntimeError(failure)
                if pending:
                    return KVPoll.Transferring
                phase = "chunk publication"
                aux = (
                    [
                        ctypes.string_at(ptr, size)
                        for ptr, size in self._aux_rows(chunk.aux_index)
                    ]
                    if chunk.last and state.subscribers
                    else []
                )
                payload = {
                    "chunk": state.published,
                    "start": chunk.start,
                    "keys": chunk.keys,
                }
                for peer in state.subscribers:
                    self._send(
                        peer,
                        b"KV_DONE" if chunk.last else b"KV_CHUNK_READY",
                        room,
                        payload,
                        aux,
                    )
            except Exception as error:
                reason = (
                    f"UCM PD Prefill {phase} failed "
                    f"room={room} chunk={state.published}: {error}"
                )
                logger.exception("%s", reason)
                self.abort_prefill(room, reason)
                return self.poll_prefill(room, state)
            state.published += 1
            if chunk.last:
                self.update_status(room, KVPoll.Success)
        return self.check_status(room)

    def abort_decode(self, room, reason):
        state = self.decode_rooms.get(room)
        if state is not None:
            state.cancel_handoff()
        self.record_failure(room, reason)
        self.update_status(room, KVPoll.Failed)

    def poll_decode(self, room):
        state = self.decode_rooms.get(room)
        status = self.check_status(room)
        if state is None or state.aborted or status == KVPoll.Failed:
            return status
        pending = False
        for chunk, future in state.chunks.items():
            if not future.done():
                pending = True
                continue
            try:
                if not future.result():
                    raise RuntimeError("prefetch returned failure")
            except Exception as error:
                reason = f"UCM PD Decode shared-store read failed room={room} chunk={chunk}: {error}"
                logger.exception("%s", reason)
                self.abort_decode(room, reason)
                return KVPoll.Failed
        total = state.total_chunks
        if total is not None and len(state.chunks) == total and not pending:
            if set(state.chunks) != set(range(total)) or sum(
                end - start for start, end in state.ranges.values()
            ) != len(state.slots):
                self.abort_decode(room, "Incomplete UCM PD page coverage")
            else:
                self.update_status(room, KVPoll.Success)
        return self.check_status(room)

    def is_abort_release_safe(self, bootstrap_room, required_acks):
        state = self.decode_rooms.get(bootstrap_room)
        return state is None or all(future.done() for future in state.chunks.values())

    def prepare_reset(self):
        if self.request_status or self.decode_rooms:
            raise RuntimeError("Cannot reset UCM PD with live requests")
        self.prefill_rooms.clear()

    def teardown(self):
        if self._closed:
            return
        self._closed = True
        for state in self.decode_rooms.values():
            state.cancel_handoff()
        for state in self.prefill_rooms.values():
            state.cancel_handoff()
        self._zmq_ctx.destroy(linger=0)


class _UcmRequest:
    _ucm_failure_reason: str | None = None

    def _pop_failure_reason(self):
        with self.kv_mgr.failure_lock:
            reason = self.kv_mgr.failure_records.pop(self.bootstrap_room, None)
        if self._ucm_failure_reason is None:
            self._ucm_failure_reason = reason
        return self._ucm_failure_reason

    def failure_exception(self):
        self.conclude_state = KVPoll.Failed
        reason = self._pop_failure_reason()
        raise KVTransferError(
            self.bootstrap_room,
            reason or "UCM PD failed on another rank",
            is_from_another_rank=reason is None,
        )


class UcmKVSender(_UcmRequest, CommonKVSender):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_time = time.time()

    def failure_exception(self):
        self.clear()
        super().failure_exception()

    def set_request(self, req):
        cache = self.kv_mgr.kv_args.tree_cache
        key = RadixKey(req.origin_input_ids, req.extra_key, cache_salt=req.cache_salt)
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        self.page_hashes = get_storage_hash_str(
            key.page_aligned(cache.page_size), None, page_size=cache.page_size
        )

    def pop_decode_prefix_len(self):
        self.prefix_len = super().pop_decode_prefix_len()
        return self.prefix_len

    def send(self, kv_indices, state_indices=None, num_kv_tokens=None):
        mgr, room = self.kv_mgr, self.bootstrap_room
        state = mgr.prefill_rooms.get(room)
        kv_indices, indices, last, skip = self._prepare_send_indices(kv_indices)
        self._early_send_wait_event = None
        page = mgr.kv_args.page_size
        has_tail = bool(last and num_kv_tokens and num_kv_tokens % page)

        def record_tail(target_state):
            tail_key = f"pd_tmp_{room}_tail"
            start = int(kv_indices[-1]) * page
            slots = torch.arange(start, start + page, device=mgr.kv_args.device)
            tail_future = mgr.write_tracker.submit_offload(
                [PoolTransfer(PoolName.KV, device_indices=slots, keys=[tail_key])]
            )
            if tail_future is None:
                # Failing to enqueue breaks cross-rank pending_offloads FIFO alignment;
                # fail fast instead of aborting a single room with a drifted queue.
                raise RuntimeError(
                    f"UCM PD tail offload was not queued for room={room}"
                )
            entry = _OffloadChunk(
                indices.start, [tail_key], None, tail_future, last, None
            )
            target_state.chunks.append(entry)
            return entry

        if skip:
            # Dummy CP ranks return skip=True on the last chunk in SGLang, but
            # check_hicache_events() still all-reduces pending_offloads across
            # attn_cp_cpu_group. Enqueue the tail in lockstep so CP0 can settle.
            if has_tail and len(kv_indices) and getattr(mgr, "is_dummy_cp_rank", False):
                dummy_state = mgr.prefill_rooms.setdefault(room, _PrefillRoom())
                record_tail(dummy_state)
            return

        if state is not None and state.aborted:
            # Keep wrapper.pending_offloads aligned across TP ranks even when an
            # asynchronous ABORT arrived locally before this send().
            if has_tail:
                record_tail(state)
            return
        if state is None:
            raise RuntimeError("UCM PD send started before its handshake")
        if mgr.is_mla_backend and mgr.attn_tp_rank != 0:
            if has_tail:
                record_tail(state)
                mgr.update_status(room, KVPoll.Transferring)
                return
            mgr.update_status(room, KVPoll.Success if last else KVPoll.Transferring)
            return

        offset = self.prefix_len // page + indices.start
        keys = self.page_hashes[offset : offset + len(kv_indices) - int(has_tail)]
        chunk = len(state.chunks)
        # Enqueue and register tail before validating hashes or calling wait_keys()
        # so cross-rank pending_offloads stays aligned and abort waits for tail I/O.
        entry = record_tail(state) if has_tail else None
        if len(keys) != len(kv_indices) - int(has_tail):
            mgr.abort_prefill(room, "Missing UCM PD content hashes")
            return
        try:
            full = mgr.write_tracker.wait_keys(keys)
        except Exception as error:
            reason = (
                f"UCM PD Prefill PC full-page confirmation submission failed "
                f"room={room} chunk={chunk}: {error}"
            )
            logger.exception("%s", reason)
            mgr.abort_prefill(room, reason)
            return
        if entry is not None:
            entry.keys = [*keys, *entry.keys]
            entry.full = full
            entry.aux_index = self.aux_index
        else:
            state.chunks.append(
                _OffloadChunk(indices.start, keys, full, None, last, self.aux_index)
            )
        mgr.update_status(room, KVPoll.Transferring)

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr._pump_control()
        status = mgr.check_status(room)
        if status == KVPoll.Bootstrapping:
            state = mgr._accept_prefill(room)
            if state.aborted:
                return mgr.poll_prefill(room, state)
            timeout = self._check_bootstrap_timeout()
            return mgr.check_status(room) if timeout is None else timeout
        state = mgr.prefill_rooms.get(room)
        return mgr.poll_prefill(room, state) if state is not None else status

    def abort(self):
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr.prefill_rooms.setdefault(room, _PrefillRoom())
        mgr.abort_prefill(room, "Prefill aborted UCM PD")

    def clear(self):
        self.kv_mgr.prefill_rooms.pop(self.bootstrap_room, None)
        self._pop_failure_reason()
        super().clear()


class UcmKVReceiver(_UcmRequest, CommonKVReceiver):
    def _register_kv_args(self):
        return True

    def init(self, prefill_dp_rank):
        super().init(prefill_dp_rank)
        if self.conclude_state == KVPoll.Failed:
            return
        info = self.prefill_info
        if (
            info.pp_size != 1
            or len(self.target_cp_ranks) != 1
            or info.enable_dsa_cache_layer_split
            or (
                not self.kv_mgr.is_mla_backend
                and info.attn_tp_size != self.kv_mgr.attn_tp_size
            )
        ):
            self.kv_mgr.abort_decode(
                self.bootstrap_room, "Unsupported UCM PD rank mapping"
            )

    def send_metadata(
        self,
        kv_indices,
        aux_index=None,
        state_indices=None,
        decode_prefix_len=None,
        destination=KVTransferDestination.DEVICE,
    ):
        mgr, room = self.kv_mgr, self.bootstrap_room
        if destination != KVTransferDestination.DEVICE or aux_index is None:
            mgr.abort_decode(room, "UCM PD requires device KV and host metadata")
            return
        page = mgr.kv_args.page_size
        device = mgr.kv_args.device
        pages = torch.as_tensor(
            np.asarray(kv_indices), device=device, dtype=torch.int64
        )
        slots = pages[:, None] * page + torch.arange(page, device=device)
        mgr.decode_rooms[room] = _DecodeRoom(slots, aux_index)
        self.init_time = time.time()
        self._ucm_peers = set()
        try:
            controls = [
                (info["rank_ip"], info["rank_port"]) for info in self.bootstrap_infos
            ]
            subscribers = set(controls)
            if mgr.is_mla_backend:
                owner = self._get_bootstrap_info_from_server(
                    self.prefill_dp_rank, self.target_cp_ranks[0], 0, 0
                )
                if owner is None:
                    raise RuntimeError("UCM PD write owner could not be located")
                subscribers = {(owner["rank_ip"], owner["rank_port"])}
            for peer in set(controls) | subscribers:
                self._ucm_peers.add(peer)
                mgr._send(
                    peer,
                    b"HANDSHAKE",
                    room,
                    {
                        "ip": mgr.local_ip,
                        "port": mgr.rank_port,
                        "prefix": decode_prefix_len or 0,
                        "control": peer in controls,
                        "controls": self.required_dst_info_num,
                        "subscribe": peer in subscribers,
                        "subscribers": mgr.attn_tp_size if mgr.is_mla_backend else 1,
                    },
                )
        except Exception as error:
            logger.exception("UCM PD handshake failed for room %s", room)
            mgr.abort_decode(room, str(error))

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr._pump_control()
        status = mgr.poll_decode(room)
        if status not in (KVPoll.Success, KVPoll.Failed) and self.init_time is not None:
            timeout = self._check_waiting_timeout()
            return KVPoll.Transferring if timeout is None else timeout
        return status

    def _send_abort_notification(self, *, force_arm=False):
        mgr, room = self.kv_mgr, self.bootstrap_room
        with mgr.failure_lock:
            reason = mgr.failure_records.get(room)
        reason = self._ucm_failure_reason or reason or "Decode aborted UCM PD"
        state = mgr.decode_rooms.get(room)
        if state is not None:
            state.cancel_handoff()
        for peer in getattr(self, "_ucm_peers", ()):
            try:
                mgr._send(peer, b"ABORT", room, {"reason": reason})
            except zmq.ZMQError:
                logger.warning("Could not notify Prefill of UCM PD abort: %s", peer)

    def clear(self):
        self.kv_mgr.decode_rooms.pop(self.bootstrap_room, None)
        self._pop_failure_reason()
        super().clear()


class UcmKVBootstrapServer(CommonKVBootstrapServer):
    pass
