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
from sglang.srt.disaggregation.base.conn import KVTransferDestination, StateType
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


# KV-backed components are expanded by the linker. Other supported sources
# must describe a contiguous suffix of prompt pages on the final chunk.
_STATE_SOURCES = {StateType.DSA: PoolName.KV, StateType.SWA: PoolName.SWA}


def _resolve_state_sources(state_types, sources):
    # Preserve SGLang's positional state_indices layout, including KV aliases.
    result = []
    for state_type in state_types:
        pool = _STATE_SOURCES.get(state_type)
        if pool is None or pool not in sources.values():
            raise ValueError(
                f"Unsupported UCM PD state or missing linker source: {state_type}"
            )
        if pool != PoolName.KV and pool in result:
            raise ValueError(f"Duplicate UCM PD state source: {pool}")
        result.append(pool)
    return tuple(result)


def _extract_state_pages(sources, state_indices):
    pages = {}
    if state_indices is None:
        return pages
    for pool, raw in zip(sources, state_indices, strict=True):
        if pool == PoolName.KV or raw is None:
            continue
        indices = np.asarray(raw, dtype=np.int64).reshape(-1)
        if indices.size:
            pages[pool] = indices
    return pages


def _get_tail_bases(allocator, tail_start_indices, sources):
    bases = {
        PoolName.KV: allocator.translate_kv_indices_for_transfer(tail_start_indices)
    }
    if PoolName.SWA in sources:
        bases[PoolName.SWA] = allocator.translate_swa_indices_for_transfer(
            tail_start_indices
        )
    return bases


def _tail_key(room, pool):
    suffix = "" if pool == PoolName.KV else f"_{pool.value}"
    return f"pd_tmp_{room}{suffix}_tail"


def maybe_offload_tail(scheduler, req) -> None:
    sender = req.disagg_kv_sender
    mgr = sender.kv_mgr
    page_size = mgr.kv_args.page_size
    end = len(req.origin_input_ids)
    if end % page_size == 0:
        return
    room = sender.bootstrap_room
    state = mgr.prefill_rooms.get(room)
    if state is None:
        state = mgr.prefill_rooms[room] = _PrefillRoom()
    # Bootstrap completion can revisit the same final prefill result.
    if state.tail_offload_future is not None:
        return
    try:
        start = end - end % page_size
        tail_start_indices = scheduler.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, start : start + 1
        ]
        allocator = scheduler.token_to_kv_pool_allocator
        # Keep the page base on device to avoid a host synchronization.
        bases = _get_tail_bases(allocator, tail_start_indices, mgr.state_sources)
        offsets = torch.arange(page_size, device=mgr.kv_args.device)
        transfers = [
            PoolTransfer(
                pool, device_indices=offsets + base, keys=[_tail_key(room, pool)]
            )
            for pool, base in bases.items()
        ]
        future = mgr.write_tracker.submit_offload(transfers)
        if future is None:
            raise RuntimeError("tail offload was not queued")
    except Exception as error:
        reason = f"UCM PD tail offload submission failed room={room}: {error}"
        logger.exception("%s", reason)
        mgr._abort_prefill(room, reason)
        return
    state.tail_offload_future = future


def _pages_to_slots(pages, page_size, device):
    tensor = torch.as_tensor(
        np.asarray(pages, dtype=np.int64).reshape(-1),
        device=device,
        dtype=torch.int64,
    )
    return tensor[:, None] * page_size + torch.arange(page_size, device=device)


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
        allocator = self.tree_cache.token_to_kv_pool_allocator
        self.device = allocator.device
        pool = allocator.get_kvcache()
        self.layer_range = (pool.start_layer, pool.start_layer + pool.layer_num)
        if self.tree_cache.tree_core.is_eagle:
            raise ValueError("UCM PD does not support EAGLE radix trees")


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
    # Held here until add_transfer_request() transfers ownership to the final chunk.
    tail_offload_future: Future | None = None

    def cancel_handoff(self):
        self.aborted = True
        if self.tail_offload_future is not None:
            self.tail_offload_future.cancel()
        for chunk in self.chunks:
            # The linker still owns the PC writes, which can serve other rooms.
            chunk.full = None
            chunk.state_futures.clear()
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
    state_futures: dict[PoolName, Future] = field(default_factory=dict)
    state_keys: dict[PoolName, list[str]] = field(default_factory=dict)

    def confirmations(self):
        yield (
            "PC full-page confirmation",
            self.full,
            "PC offload failed or a required page lookup missed",
        )
        for pool, future in self.state_futures.items():
            yield f"PC {pool.value} full-page confirmation", future, "PC offload failed"
        yield "tail write", self.tail, "offload returned failure"


@dataclass
class _DecodeRoom:
    slots: torch.Tensor
    aux_index: int
    state_slots: dict[PoolName, torch.Tensor] = field(default_factory=dict)
    expected_cp_ranks: set[int] = field(default_factory=lambda: {0})
    chunks: dict[tuple[int, int], Future] = field(default_factory=dict)
    ranges: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    total_chunks: dict[int, int] = field(default_factory=dict)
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
        self.state_sources = _resolve_state_sources(
            getattr(args, "state_types", ()), self.linker.pool_group.sources
        )
        if disaggregation_mode == DisaggregationMode.PREFILL:
            self.write_tracker: OffloadWriteTracker | None = OffloadWriteTracker(
                args.linker_wrapper
            ).attach()
        else:
            self.write_tracker = None
        args.tree_cache._ucm_pd_manager = self
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        if self.dcp_size != 1:
            raise ValueError("UCM PD requires DCP=1")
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
            except zmq.ZMQError:
                logger.exception("UCM PD control receive failed")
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
                    self._abort_prefill(room_id, reason)
                elif room_id in self.decode_rooms:
                    self._abort_decode(room_id, reason)

    def _handle_prefill(self, kind, room, message):
        if kind == b"ABORT":
            self._abort_prefill(room, message.get("reason") or "Decode aborted UCM PD")
            return
        if kind != b"HANDSHAKE":
            return
        state = self.prefill_rooms.setdefault(room, _PrefillRoom())
        peer = (message["ip"], message["port"])
        if state.aborted:
            with self.failure_lock:
                reason = self.failure_records.get(room) or "Prefill aborted UCM PD"
            try:
                self._send(peer, b"ABORT", room, {"reason": reason})
            except zmq.ZMQError:
                logger.warning("Could not notify Decode of UCM PD abort: %s", peer)
            return
        if message["control"]:
            state.controls.add(peer)
            state.required_controls = message["controls"]
        if message["subscribe"]:
            state.subscribers.add(peer)
            state.required_subscribers = message["subscribers"]
        prefix = message["prefix"]
        if prefix < 0 or prefix % self.kv_args.page_size:
            raise ValueError("UCM PD prefix must be page-aligned")
        if state.prefix is not None and state.prefix != prefix:
            raise ValueError("Decode ranks reported different UCM prefix lengths")
        state.prefix = prefix
        expected_cp_count = (
            self.attn_cp_size if self.enable_all_cp_ranks_for_transfer else 1
        )
        if message.get("cp_count", 1) != expected_cp_count:
            raise ValueError("Incompatible UCM PD CP transfer counts")
        if (
            self.pp_size > 1
            and tuple(message["layer_range"]) != self.kv_args.layer_range
        ):
            raise ValueError(
                f"UCM PD requires identical PP layer partitions "
                f"(local={self.kv_args.layer_range}, "
                f"remote={tuple(message['layer_range'])})"
            )

    def _handle_decode(self, kind, room, message, aux):
        state = self.decode_rooms.get(room)
        if state is None:
            return
        if kind == b"ABORT":
            self._abort_decode(room, message.get("reason") or "Prefill aborted UCM PD")
            return
        if state.aborted or kind not in (b"KV_CHUNK_READY", b"KV_DONE"):
            return
        cp_rank = int(message.get("cp_rank", 0))
        chunk, start, keys = message["chunk"], message["start"], message["keys"]
        chunk_key = (cp_rank, chunk)
        if chunk_key in state.chunks:
            return
        if cp_rank not in state.expected_cp_ranks:
            raise ValueError(f"Unexpected UCM PD CP rank {cp_rank}")
        end = start + len(keys)
        if chunk < 0 or start < 0 or end > len(state.slots):
            raise ValueError("UCM PD chunk is outside its allocated page range")
        if start < end and any(
            start < right and left < end
            for left, right in state.ranges.values()
            if left < right
        ):
            raise ValueError("Overlapping UCM PD chunks")
        is_state_owner = cp_rank == 0
        if kind == b"KV_DONE":
            if cp_rank in state.total_chunks:
                raise ValueError("Repeated UCM PD final chunk")
            if bool(aux) != is_state_owner:
                raise ValueError("Missing or unexpected UCM PD metadata")
            if aux:
                self._write_aux(state.aux_index, aux)
            state.total_chunks[cp_rank] = chunk + 1
        state.ranges[chunk_key] = (start, end)
        transfers: list[PoolTransfer] = []
        if keys:
            transfers.append(
                PoolTransfer(
                    PoolName.KV,
                    device_indices=state.slots[start:end].reshape(-1),
                    keys=keys,
                )
            )
        if kind == b"KV_DONE":
            expected = state.state_slots if is_state_owner else {}
            # Keep the existing <pool>_keys wire format, including swa_keys.
            received = {key for key in message if key.endswith("_keys")}
            if received != {f"{pool.value}_keys" for pool in expected}:
                raise ValueError("Incompatible UCM PD state pools")
            for pool, slots in expected.items():
                pool_keys = message[f"{pool.value}_keys"]
                if len(pool_keys) != len(slots):
                    raise ValueError(f"Incompatible UCM PD {pool.value} payload length")
                transfers.append(
                    PoolTransfer(pool, device_indices=slots.reshape(-1), keys=pool_keys)
                )
        if transfers:
            try:
                future = self.linker.prefetch(transfers)
                if future is None:
                    raise RuntimeError("read was not queued")
            except Exception as error:
                reason = (
                    f"UCM PD Decode shared-store read submission failed "
                    f"room={room} chunk={chunk_key}: {error}"
                )
                logger.exception("%s", reason)
                self._abort_decode(room, reason)
                return
        else:
            future = Future()
            future.set_result(True)
        state.chunks[chunk_key] = future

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

    def _abort_prefill(self, room, reason):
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

    def add_transfer_request(
        self,
        room: int,
        kv_indices,
        index_slice: slice,
        is_last_chunk: bool,
        *,
        page_hashes: list[str],
        prefix_len: int,
        aux_index: int | None,
        state_indices=None,
        tail_page: int | None = None,
        drain_only: bool = False,
    ) -> None:
        """Register a CP shard and its pending store writes for publication."""
        state = self.prefill_rooms.get(room)
        if state is None:
            raise RuntimeError("UCM PD send started before its handshake")

        chunk_id = len(state.chunks)
        has_tail = tail_page is not None
        owns_tail_key = has_tail and index_slice.start <= tail_page < index_slice.stop
        entry = None
        if has_tail:
            # Register the write before any early return or validation failure.
            future = state.tail_offload_future
            if future is None:
                if not state.aborted:
                    reason = f"Missing early tail offload for room={room}"
                    logger.error("%s", reason)
                    self._abort_prefill(room, reason)
                return
            entry = _OffloadChunk(
                index_slice.start,
                [_tail_key(room, PoolName.KV)] if owns_tail_key else [],
                None,
                future,
                is_last_chunk,
                None,
            )
            state.chunks.append(entry)
            state.tail_offload_future = None

        # Dummy CP ranks and aborted rooms still have to drain their tail.
        if drain_only or state.aborted:
            return
        if self.is_mla_backend and self.attn_tp_rank != 0:
            self.update_status(
                room,
                (
                    KVPoll.Success
                    if is_last_chunk and not has_tail
                    else KVPoll.Transferring
                ),
            )
            return
        if not is_last_chunk and not len(kv_indices):
            self.update_status(room, KVPoll.Transferring)
            return

        state_pages = (
            _extract_state_pages(self.state_sources, state_indices)
            if is_last_chunk
            else {}
        )

        offset = prefix_len // self.kv_args.page_size + index_slice.start
        full_count = len(kv_indices) - int(owns_tail_key)
        keys = page_hashes[offset : offset + full_count]
        if len(keys) != full_count:
            self._abort_prefill(room, "Missing UCM PD content hashes")
            return
        if entry is None:
            entry = _OffloadChunk(
                index_slice.start, keys, None, None, is_last_chunk, None
            )
        else:
            entry.keys = [*keys, *entry.keys]
        owns_aux = not self.enable_all_cp_ranks_for_transfer or self.attn_cp_rank == 0
        entry.aux_index = aux_index if owns_aux else None
        if owns_aux:
            for pool, pages in state_pages.items():
                count = len(pages) - int(has_tail)
                if count > len(page_hashes):
                    self._abort_prefill(
                        room, f"Missing UCM PD {pool.value} content hashes"
                    )
                    return
                entry.state_keys[pool] = page_hashes[-count:] if count else []
        try:
            entry.full = self.write_tracker.wait_keys(keys) if keys else None
            for pool, pool_keys in entry.state_keys.items():
                if pool_keys:
                    entry.state_futures[pool] = self.write_tracker.wait_keys(
                        pool_keys, pool=pool
                    )
                if has_tail:
                    entry.state_keys[pool] = [*pool_keys, _tail_key(room, pool)]
        except Exception as error:
            reason = (
                f"UCM PD Prefill PC full-page confirmation submission failed "
                f"room={room} chunk={chunk_id}: {error}"
            )
            logger.exception("%s", reason)
            self._abort_prefill(room, reason)
            return
        if not has_tail:
            state.chunks.append(entry)
        self.update_status(room, KVPoll.Transferring)

    def _poll_prefill(self, room, state):
        if state.aborted:
            future = state.tail_offload_future
            if future is not None and not future.done():
                # Before send(), the scheduler cannot accept Transferring.
                return KVPoll.Bootstrapping
            for chunk in state.chunks:
                if chunk.tail and not chunk.tail.done():
                    return KVPoll.Transferring
            self.update_status(room, KVPoll.Failed)
            return KVPoll.Failed

        while state.published < len(state.chunks):
            chunk = state.chunks[state.published]
            pending = False
            try:
                for phase, future, failure in chunk.confirmations():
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
                    if chunk.last and state.subscribers and chunk.aux_index is not None
                    else []
                )
                payload = {
                    "cp_rank": self.attn_cp_rank,
                    "chunk": state.published,
                    "start": chunk.start,
                    "keys": chunk.keys,
                }
                for pool, keys in chunk.state_keys.items():
                    payload[f"{pool.value}_keys"] = keys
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
                self._abort_prefill(room, reason)
                return self._poll_prefill(room, state)
            state.published += 1
            if chunk.last:
                self.update_status(room, KVPoll.Success)
        return self.check_status(room)

    def _abort_decode(self, room, reason):
        state = self.decode_rooms.get(room)
        if state is not None:
            state.cancel_handoff()
        self.record_failure(room, reason)
        self.update_status(room, KVPoll.Failed)

    def _poll_decode(self, room):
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
                self._abort_decode(room, reason)
                return KVPoll.Failed
        if (
            not pending
            and set(state.total_chunks) == state.expected_cp_ranks
            and len(state.chunks) == sum(state.total_chunks.values())
        ):
            expected_keys = {
                (cp_rank, idx)
                for cp_rank, total in state.total_chunks.items()
                for idx in range(total)
            }
            if set(state.chunks) != expected_keys or sum(
                end - start for start, end in state.ranges.values()
            ) != len(state.slots):
                self._abort_decode(room, "Incomplete UCM PD page coverage")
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
        # Tail presence is shared by all ranks, even those with an empty CP shard.
        has_pages = len(kv_indices) > 0
        kv_indices, index_slice, is_last_chunk, should_skip = (
            self._prepare_send_indices(kv_indices)
        )
        self._early_send_wait_event = None
        has_tail = bool(
            is_last_chunk
            and has_pages
            and num_kv_tokens
            and num_kv_tokens % self.kv_mgr.kv_args.page_size
        )
        if should_skip and not has_tail:
            return

        self.kv_mgr.add_transfer_request(
            self.bootstrap_room,
            kv_indices,
            index_slice,
            is_last_chunk,
            page_hashes=self.page_hashes,
            prefix_len=self.prefix_len,
            aux_index=self.aux_index,
            state_indices=state_indices,
            tail_page=self.num_kv_indices - 1 if has_tail else None,
            drain_only=should_skip,
        )

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr._pump_control()
        status = mgr.check_status(room)
        if status == KVPoll.Bootstrapping:
            state = mgr._accept_prefill(room)
            if state.aborted:
                return mgr._poll_prefill(room, state)
            timeout = self._check_bootstrap_timeout()
            return mgr.check_status(room) if timeout is None else timeout
        state = mgr.prefill_rooms.get(room)
        return mgr._poll_prefill(room, state) if state is not None else status

    def poll_after_failure(self):
        """Drain local writes after a rank reports a failed transfer."""
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr._abort_prefill(room, reason=None)
        state = mgr.prefill_rooms.get(room)
        if state is None:
            return KVPoll.Failed
        return mgr._poll_prefill(room, state)

    def abort(self):
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr.prefill_rooms.setdefault(room, _PrefillRoom())
        mgr._abort_prefill(room, "Prefill aborted UCM PD")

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
            info.pp_size != self.kv_mgr.pp_size
            or not self.target_cp_ranks
            or info.enable_dsa_cache_layer_split
            or (
                not self.kv_mgr.is_mla_backend
                and info.attn_tp_size != self.kv_mgr.attn_tp_size
            )
        ):
            self.kv_mgr._abort_decode(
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
            mgr._abort_decode(room, "UCM PD requires device KV and host metadata")
            return
        self.init_time = time.time()
        self._ucm_peers = set()
        try:
            page_size = mgr.kv_args.page_size
            device = mgr.kv_args.device
            slots = _pages_to_slots(kv_indices, page_size, device)
            state_pages = _extract_state_pages(mgr.state_sources, state_indices)
            mgr.decode_rooms[room] = _DecodeRoom(
                slots,
                aux_index,
                state_slots={
                    pool: _pages_to_slots(pages, page_size, device)
                    for pool, pages in state_pages.items()
                },
                expected_cp_ranks=set(self.target_cp_ranks),
            )
            controls = [
                (info["rank_ip"], info["rank_port"]) for info in self.bootstrap_infos
            ]
            subscribers = set(controls)
            if mgr.is_mla_backend:
                subscribers = set()
                for cp_rank in self.target_cp_ranks:
                    owner = self._get_bootstrap_info_from_server(
                        self.prefill_dp_rank, cp_rank, 0, mgr.pp_rank
                    )
                    if owner is None:
                        raise RuntimeError("UCM PD write owner could not be located")
                    subscribers.add((owner["rank_ip"], owner["rank_port"]))
            for peer in set(controls) | subscribers:
                self._ucm_peers.add(peer)
                handshake_payload = {
                    "ip": mgr.local_ip,
                    "port": mgr.rank_port,
                    "prefix": decode_prefix_len or 0,
                    "control": peer in controls,
                    "controls": self.required_dst_info_num,
                    "subscribe": peer in subscribers,
                    "subscribers": mgr.attn_tp_size if mgr.is_mla_backend else 1,
                    "cp_count": len(self.target_cp_ranks),
                }
                if mgr.pp_size > 1:
                    handshake_payload["layer_range"] = mgr.kv_args.layer_range
                mgr._send(peer, b"HANDSHAKE", room, handshake_payload)
        except Exception as error:
            logger.exception("UCM PD handshake failed for room %s", room)
            mgr._abort_decode(room, str(error))

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr._pump_control()
        status = mgr._poll_decode(room)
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
