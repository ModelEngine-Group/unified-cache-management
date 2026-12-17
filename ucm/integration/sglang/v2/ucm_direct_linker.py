"""SGLang direct linker for Store V2.

Lookup and layerwise transfers use windows owned by the Cache domain scheduler.
Supports replicated DSA and DeepSeek V4 device pools.
"""

import hashlib
import json
import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import count, islice
from threading import Lock
from time import perf_counter

import torch
import torch.distributed as dist
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import get_device_module

from ucm.logger import init_logger

from .device_layout import DeviceLayout, PreparedPages, fingerprint
from .ucm_direct_store_adapter import UcmStoreAdapter

logger = init_logger(__name__)
_DUMP_PLAN_LIMIT = 16
_PLAN_DIGEST_WORDS = 8
_DUMP_PLAN_WIDTH = 1 + 2 * _PLAN_DIGEST_WORDS


def _plan_digest_vote(plan):
    digest = hashlib.sha256(plan).digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, len(digest), 4)]
    return (*words, *(-word for word in words))


def _plan_votes_match(votes):
    low, negative_high = votes[:_PLAN_DIGEST_WORDS], votes[_PLAN_DIGEST_WORDS:]
    return all(a == -b for a, b in zip(low, negative_high))


class _DumpResult(Future):
    def __init__(self, batch_id=None):
        super().__init__()
        self.batch_id = batch_id
        self.reserved_keys = b""
        self.write_results = []


@dataclass
class _DumpPlan:
    prepared: list
    events: tuple | list
    result: _DumpResult
    keys: bytes
    failed: bool
    signature: bytes = b""

    def apply_mask(self, mask):
        """Keep local rows for accepted blocks and return the ordered group keys."""
        if mask is None:
            return self.keys
        accepted = {
            self.keys[i * 16 : i * 16 + 16]: None
            for i, bit in enumerate(mask) if bit
        }
        filtered = []
        for section, transfers, rows, keys in self.prepared:
            kept_rows, kept_keys = [], []
            for i, row in enumerate(rows):
                key = keys[i * 16 : i * 16 + 16]
                if key in accepted:
                    kept_rows.append(row)
                    kept_keys.append(key)
            if kept_rows:
                filtered.append((section, transfers, kept_rows, b"".join(kept_keys)))
        self.prepared = filtered
        return b"".join(accepted)


class UcmDirectLinker(UnifiedCacheLinker):
    load_mode = "layer_wise"
    prefetch_policy = "timeout"

    def __init__(
        self, server_args, params, *, components, extra_config=None, forward_stream=None
    ):
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        # Store V2 Cache domains are host-local shared memory, so each DP
        # replica's cache axes (TP, attention TP, attention CP, PP) must run
        # on one host. Enforcement is deferred: cross-node cache groups are
        # not supported yet and may misbehave.
        pool_group = resolve_hybrid_device_pool_group(
            kvcache=params.token_to_kv_pool_allocator.get_kvcache(),
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.layout = DeviceLayout(
            pool_group, "sglang", get_model().model_path, tp_group=tp_group
        )
        self.pools = {entry.name: entry for entry in self.layout.entries}
        worker_index, worker_number = 0, 1
        if tp_group is not None and dist.is_initialized():
            worker_index = dist.get_rank(tp_group)
            worker_number = dist.get_world_size(tp_group)
        self._cache_group = tp_group if worker_number > 1 else None
        self._owns_scheduler = worker_index == 0
        extra_config = extra_config or {}
        parallel = get_parallel()
        self._tp_only = (
            params.pp_size == params.attn_cp_size == 1
            and all(
                (getattr(parallel, dimension, 1) or 1) == 1
                for dimension in ("dp_size", "attn_dp_size", "attn_dcp_size")
            )
            and not any(
                getattr(entry, "dcp_sharded", False)
                or getattr(entry, "placement", None) is not None
                for entry in self.layout.entries
            )
        )
        self._replicated_group_dump = (
            self._cache_group is not None
            and self._tp_only
            and not self.layout.has_shared_shards
        )
        self._coordinated_puts = self.layout.has_shared_shards or (
            self._cache_group is not None and not self._replicated_group_dump
        )
        self._dump_cp_group = (
            getattr(params, "attn_cp_cache_group", None)
            if params.attn_cp_size > 1
            else None
        )
        unique_id = fingerprint(
            (
                self.layout.identity,
                getattr(parallel, "dp_rank", None) or 0,
                getattr(parallel, "attn_dp_rank", None) or 0,
                worker_number if pool_group.rank_replicated else 1,
                params.pp_rank,
                params.pp_size,
                params.attn_cp_rank,
                params.attn_cp_size,
                self.layout.section_sizes,
            )
        )[:32]
        self.adapter = UcmStoreAdapter.from_config(
            extra_config,
            unique_id=unique_id,
            block_size=max(self.layout.section_sizes.values()),
            device_id=self.layout.device_id,
            set_device=get_device_module().set_device,
            worker_index=worker_index,
            worker_number=worker_number,
        )
        self.layer_done_counter = LayerWiseLoadCounter(self.layout.num_layers)
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self._pending_loads = {}
        self._load_batches = {}
        self._group_load_windows = {}
        self._offload_results = deque()
        self._pending_group_dumps = deque()
        self._store_offload_drain = None
        self._store_offload_error = None
        self._store_offload_lock = Lock()
        self._store_offload_requested = False
        self._closing = False
        self._closed = False
        self._load_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ucm-v2-load"
        )
        self._dump_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ucm-v2-dump"
        )
        self._dump_batch_ids = count(1)
        logger.info(
            "SGLang UCM V2 linker initialized: store_id=%s dp_rank=%s attn_dp_rank=%s "
            "tp_rank=%s pp_rank=%s attn_cp_rank=%s page_size=%s layers=%s "
            "section_bytes=%s coordinated_puts=%s",
            unique_id,
            getattr(parallel, "dp_rank", None) or 0,
            getattr(parallel, "attn_dp_rank", None) or 0,
            getattr(parallel, "tp_rank", None),
            params.pp_rank,
            params.attn_cp_rank,
            self.page_size,
            self.layout.num_layers,
            self.layout.section_sizes,
            self._coordinated_puts,
        )

    def lookup(self, rid, transfers):
        """Intersect restorable boundaries across the requested sections."""
        self._check_open()
        measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
        started = perf_counter() if measure else None
        expanded = self.layout.expand(transfers)
        if not self._owns_scheduler:
            # Peers contribute every boundary to SGLang's rank intersection.
            return list(range(1, len(expanded[0][1][0].keys) + 1)) if expanded else []
        expanded_at = perf_counter() if measure else None
        boundaries = self.adapter.lookup(rid, expanded)
        if measure:
            finished = perf_counter()
            logger.info(
                "[LookupTiming] rid=%s sections=%d hit_pages=%d "
                "layout_expand_ms=%.3f adapter_lookup_ms=%.3f total_ms=%.3f",
                rid, len(expanded), max(boundaries, default=0),
                (expanded_at - started) * 1000, (finished - expanded_at) * 1000,
                (finished - started) * 1000,
            )
        return boundaries

    def load(self, rid, transfers):
        self._check_open()
        self.adapter.forget_lookup(rid)
        expanded = self.layout.expand(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self._pending_loads:
            raise RuntimeError(f"UCM load for {rid} is already queued")
        prepared = []
        try:
            with ExitStack() as rollback:
                for section, transfers in expanded:
                    keys = b"".join(section.block_ids(transfers[0].keys))
                    if self._cache_group is None:
                        measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
                        started = perf_counter() if measure else None
                        self.adapter.prepare_load(keys)
                        rollback.callback(self.adapter.finish_load, keys, False)
                        if measure:
                            logger.info(
                                "[LoadTiming] rid=%s blocks=%d prepare_load_ms=%.3f",
                                rid, len(keys) // 16, (perf_counter() - started) * 1000,
                            )
                    prepared.append((section, transfers, keys))
                self._pending_loads[rid] = prepared
                rollback.pop_all()
        except Exception:
            logger.exception("UCM V2 load preparation failed for %s", rid)
            return False
        return True

    def cancel_queued_load(self, rid):
        prepared = self._pending_loads.pop(rid, None)
        if prepared is None:
            return False
        if self._cache_group is None:
            with ExitStack() as windows:
                for _, _, keys in prepared:
                    windows.callback(self.adapter.finish_load, keys, False)
        return True

    def start_layer_wise_loading(self):
        if self._cache_group is not None:
            return self._start_group_load()
        if not self._pending_loads:
            return -1
        events = self._record_transfer_events()
        index = self.layer_done_counter.update_producer()
        pending = self._pending_loads
        try:
            self._load_batches[index] = self._load_executor.submit(
                self._run_load_batch, index, pending, events
            )
        except Exception as error:
            self.layer_done_counter.fail(index, error)
            with ExitStack() as rollback:
                for rid in tuple(pending):
                    rollback.callback(self.cancel_queued_load, rid)
            raise
        self._pending_loads = {}
        return index

    def _start_group_load(self):
        measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
        started = perf_counter() if measure else None
        pending = self._pending_loads
        keys = b"".join(keys for sections in pending.values() for _, _, keys in sections)
        keys = self._group_load_keys(bool(pending), keys)
        if keys is None:
            return -1

        plan_done = perf_counter() if measure else None
        windows = b""
        error_message = None
        if self._owns_scheduler:
            try:
                if keys:
                    self.adapter.prepare_load(keys)
                    windows = keys
            except Exception as error:
                error_message = str(error)
        open_done = perf_counter() if measure else None
        error_message = self._broadcast_group_result(error_message)
        broadcast_done = perf_counter() if measure else None

        index = self.layer_done_counter.update_producer()
        if measure:
            logger.info(
                "[LoadTiming] batch=%s requests=%d blocks=%d open_ok=%s "
                "plan_ms=%.3f prepare_load_ms=%.3f open_broadcast_ms=%.3f",
                index, len(pending), len(keys) // 16, error_message is None,
                (plan_done - started) * 1000, (open_done - plan_done) * 1000,
                (broadcast_done - open_done) * 1000,
            )
        self._group_load_windows[index] = windows
        self._pending_loads = {}
        try:
            if error_message is not None:
                raise RuntimeError(error_message)
            if pending:
                events = self._record_transfer_events()
                batch = self._load_executor.submit(
                    self._run_load_batch, index, pending, events
                )
            else:
                for layer in range(self.layout.num_layers):
                    self.layer_done_counter.complete(index, layer)
                batch = Future()
                batch.set_result(True)
            self._load_batches[index] = batch
        except Exception as error:
            logger.exception("UCM V2 could not start group load")
            self.layer_done_counter.fail(index, error)
            future = Future()
            future.set_result(False)
            self._load_batches[index] = future
        return index

    def _group_load_keys(self, active, keys):
        if self._tp_only:
            # Packed replicated pools and TP shards share logical Block IDs.
            # Compare the set, since the order of local reads is immaterial.
            blocks = {keys[i : i + 16] for i in range(0, len(keys), 16)}
            unique = b"".join(sorted(blocks))
            votes = torch.tensor(
                [int(not active), *_plan_digest_vote(bytes([active]) + unique)],
                dtype=torch.int64,
                device="cpu",
            )
            dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=self._cache_group)
            idle, *digest = votes.tolist()
            if idle:
                return None
            if _plan_votes_match(digest):
                return unique

        # The wrapper can still admit or allocate a request on only some ranks.
        plans = [None] * dist.get_world_size(self._cache_group)
        dist.all_gather_object(plans, (active, keys), group=self._cache_group)
        if not any(active for active, _ in plans):
            return None
        return b"".join(
            dict.fromkeys(
                keys[i : i + 16]
                for _, keys in plans
                for i in range(0, len(keys), 16)
            )
        )

    def _record_transfer_events(self):
        record_ready = getattr(self, "record_transfer_ready", None)
        if record_ready is not None:
            ready = record_ready()
            if hasattr(ready, "events"):
                return ready.events
            events = [ready.indices_ready]
            if ready.forward_done is not None:
                events.append(ready.forward_done)
            return events

        device_module = get_device_module()
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            forward_done = device_module.Event()
            forward_done.record(self.forward_stream)
            events.append(forward_done)
        return events

    def _run_load_batch(self, index, pending, events):
        success = False
        timings = [] if self._owns_scheduler and logger.isEnabledFor(logging.INFO) else None
        started = perf_counter() if timings is not None else None
        indices_done = addresses_done = dependencies_done = None
        try:
            with ExitStack() as windows:
                if self._cache_group is None:
                    for sections in pending.values():
                        for _, _, keys in sections:
                            windows.callback(
                                lambda keys=keys: self.adapter.finish_load(keys, success)
                            )
                indices_ready, *forward_events = events
                indices_ready.synchronize()
                if timings is not None:
                    indices_done = perf_counter()
                prepared = self._prepare_load_batch(pending)
                if timings is not None:
                    addresses_done = perf_counter()
                prerequisite_handle = self._resolve_prerequisite_handle(forward_events)
                if timings is not None:
                    dependencies_done = perf_counter()
                self._load_layers(index, prepared, prerequisite_handle, timings)
                success = True
        except Exception as error:
            logger.exception("UCM V2 load batch %s failed", index)
            self.layer_done_counter.fail(index, error)
            return False
        finally:
            if timings is not None:
                logger.info(
                    "[LoadTiming] batch=%s requests=%d local_io_ok=%s "
                    "indices_wait_ms=%s section_address_ms=%s forward_wait_ms=%s "
                    "total_ms=%.3f layers=%s",
                    index, len(pending), success,
                    round((indices_done - started) * 1000, 3) if indices_done else None,
                    round((addresses_done - indices_done) * 1000, 3) if addresses_done else None,
                    round((dependencies_done - addresses_done) * 1000, 3) if dependencies_done else None,
                    (perf_counter() - started) * 1000, timings,
                )
        return True

    @staticmethod
    def _prepare_load_batch(pending):
        # A Worker job can contain each block only once. Keep conflicting
        # requests separate so every private destination receives its copy.
        by_section = {}
        for sections in pending.values():
            for section, transfers, keys in sections:
                pages = section.prepare(transfers)
                by_section.setdefault(section, []).append((pages, keys))

        prepared = []
        for requests in by_section.values():
            if len(requests) == 1:
                prepared.extend(requests)
                continue
            groups = []
            for pages, keys in requests:
                blocks = {keys[i : i + 16] for i in range(0, len(keys), 16)}
                for seen, members in groups:
                    if seen.isdisjoint(blocks):
                        seen.update(blocks)
                        members.append((pages, keys))
                        break
                else:
                    groups.append((blocks, [(pages, keys)]))
            for _, members in groups:
                if len(members) == 1:
                    prepared.extend(members)
                    continue
                pages, keys = zip(*members)
                prepared.append((PreparedPages.merge(pages), b"".join(keys)))
        return prepared

    def _resolve_prerequisite_handle(self, forward_events):
        if not forward_events:
            return 0
        forward_done = forward_events[0]
        handle = int(getattr(forward_done, "cuda_event", 0) or 0)
        if not handle:
            forward_done.synchronize()
        return handle

    def _load_layers(self, index, prepared, prerequisite_handle, timings=None):
        layer_jobs = []
        next_complete = 0
        try:
            for layer in range(self.layout.num_layers):
                layer_started = perf_counter() if timings is not None else None
                submissions = []
                for pages, token in prepared:
                    arrays = pages.payload_arrays(layer)
                    if arrays is not None:
                        submissions.append((arrays, token))
                jobs = []
                layer_jobs.append(jobs)
                # Wait only for submission. Store I/O continues on the backend.
                layer_timing = None
                if timings is not None:
                    layer_timing = {
                        "layer": layer,
                        "address_ms": round((perf_counter() - layer_started) * 1000, 3),
                    }
                    timings.append(layer_timing)
                self.adapter.submit_load_layer(
                    submissions, prerequisite_handle, jobs, layer_timing
                )
                while next_complete <= layer and all(
                    job.done() for job in layer_jobs[next_complete]
                ):
                    self._publish_load_layer(index, next_complete, layer_jobs, timings)
                    next_complete += 1

            for layer in range(next_complete, len(layer_jobs)):
                self._publish_load_layer(index, layer, layer_jobs, timings)
        finally:
            # Keep the load window and the destination pages alive until all
            # accepted jobs finish, including after partial submission failure.
            for jobs in layer_jobs:
                for job in jobs:
                    job.result()

    def _publish_load_layer(self, index, layer, layer_jobs, timings):
        results = [job.result() for job in layer_jobs[layer]]
        if not all(results):
            raise RuntimeError(f"Store load failed for layer {layer}")
        self.layer_done_counter.complete(index, layer)
        if timings is not None and layer_jobs[layer]:
            observed = max(job.observed_at for job in layer_jobs[layer])
            timings[layer]["worker_observed_to_ready_ms"] = round(
                (perf_counter() - observed) * 1000, 3
            )

    def finish_layer_wise_loading(self, counter_index):
        if counter_index < 0:
            return True
        landed = self._load_batches.pop(counter_index).result()
        landed = self.layer_done_counter.finish(counter_index) and landed
        if self._cache_group is None:
            return landed

        verdict = torch.tensor([landed], dtype=torch.int, device="cpu")
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=self._cache_group)
        success = bool(verdict.item())
        closed = self._finish_group_load_window(counter_index, success)
        if not success:
            return False
        # The I/O verdict is already agreed. Only rank 0 can report a failure
        # while closing a successful read window.
        verdict = torch.tensor([closed], dtype=torch.int, device="cpu")
        dist.broadcast(
            verdict,
            src=dist.get_global_rank(self._cache_group, 0),
            group=self._cache_group,
        )
        return bool(verdict.item())

    def _finish_group_load_window(self, counter_index, success):
        keys = self._group_load_windows.pop(counter_index)
        if keys:
            try:
                self.adapter.finish_load(keys, success)
            except Exception:
                logger.exception("UCM V2 group load completion failed")
                return False
        return True

    def prefetch(self, transfers):
        """Optional linker device-prefetch path: Get all layers into private GPU
        slots and resolve a Future after writes stop. This is distinct from
        Store Prefetch, which promotes objects within the storage hierarchy.
        """
        raise NotImplementedError

    def offload(self, transfers, session_id=None):
        self._check_open()
        # Keep batch numbering in wrapper offload order, including ranks without writes.
        batch_id = next(self._dump_batch_ids) if self._coordinated_puts else None
        result = _DumpResult(batch_id)
        if self._replicated_group_dump and not self._owns_scheduler:
            # The wrapper reduces this placeholder with the owner's final verdict.
            result.set_result(True)
            self._offload_results.append(result)
            return True
        prepared = []
        full_keys = b""
        eligible = False
        plan_failed = False
        try:
            expanded = self.layout.expand(transfers, allow_partial=True)
            eligible = bool(expanded)
            if self._uses_group_dump and self._tp_only:
                full_keys = b"".join(
                    dict.fromkeys(
                        key
                        for section, section_transfers in expanded
                        for key in section.block_ids(section_transfers[0].keys)
                    )
                )
            # The owner writes replicated sections in full. Shared shards still
            # need each rank to write its own bytes into the shared block.
            sections = [
                (section, section_transfers)
                for section, section_transfers in expanded
                if self._owns_scheduler or section.shared_shards
            ]
            prepared = self._plan_dump_sections(sections)
        except Exception:
            logger.exception("UCM V2 dump planning failed")
            plan_failed = True

        if not eligible and not plan_failed and self._cache_group is None:
            return False
        # A rank that cannot resolve the logical transfer still reports its
        # failure through the wrapper so all ranks advance the same batch.
        plan_failed |= (
            not eligible
            or (self._replicated_group_dump and not prepared)
            or (self._uses_group_dump and self._tp_only and not full_keys)
        )
        events = ()
        if prepared:
            try:
                events = self._record_transfer_events()
            except Exception:
                logger.exception("UCM V2 could not record dump dependencies")
                plan_failed = True
        keys = b"".join(section_keys for _, _, _, section_keys in prepared)
        signature = b""
        if self._uses_group_dump:
            logical_pages = [
                (str(getattr(transfer, "name", "")), transfer.keys or ())
                for transfer in transfers
            ]
            signature = hashlib.sha256(json.dumps(logical_pages).encode()).digest()
            if self._tp_only:
                keys = full_keys
        plan = _DumpPlan(prepared, events, result, keys, plan_failed, signature)
        if self._uses_group_dump:
            self._pending_group_dumps.append(plan)
        elif plan_failed:
            result.set_result(False)
        else:
            self._queue_prepared_dump(plan, self._prepare_dump_window(plan, keys))
        self._offload_results.append(result)
        return True

    @property
    def _uses_group_dump(self):
        return self._coordinated_puts and self._cache_group is not None

    def _broadcast_group_result(self, value):
        message = [value]
        dist.broadcast_object_list(
            message,
            src=dist.get_global_rank(self._cache_group, 0),
            group=self._cache_group,
        )
        return message[0]

    def _prepare_tp_group_dumps(self):
        # SGLang queues the same logical batches on each TP rank in the same step.
        pending = list(islice(self._pending_group_dumps, _DUMP_PLAN_LIMIT))
        if not pending:
            return

        identities = [
            ((plan.result.batch_id, plan.signature), hashlib.sha256(plan.keys).digest())
            for plan in pending
        ]
        opened = None
        if self._owns_scheduler:
            opened = [
                (
                    *identity,
                    self._prepare_dump_window(plan, None if plan.failed else plan.keys),
                )
                for plan, identity in zip(pending, identities)
            ]
        opened = self._broadcast_group_result(opened)
        if len(opened) != len(pending):
            raise RuntimeError("Cache group ranks queued different numbers of dump batches")

        for identity, (batch, digest, outcome) in zip(identities, opened):
            plan = self._pending_group_dumps.popleft()
            if identity != (batch, digest) or plan.failed:
                # Keep the FIFO result slot. The wrapper will reduce this
                # failure with the owner's result and abort its open window.
                outcome = ("Local dump plan does not match the owner or could not be prepared", None)
            self._queue_prepared_dump(plan, outcome)

    def _prepare_group_dumps(self):
        pending = list(islice(self._pending_group_dumps, _DUMP_PLAN_LIMIT))
        count = len(pending)
        votes = [count, -count]
        for plan in pending:
            logical_batch = plan.result.batch_id.to_bytes(8, "big") + plan.signature
            votes.extend((
                int(not plan.failed),
                *_plan_digest_vote(logical_batch),
            ))
        votes.extend([0] * ((_DUMP_PLAN_LIMIT - count) * _DUMP_PLAN_WIDTH))
        reduced = torch.tensor(votes, dtype=torch.int64, device="cpu")
        dist.all_reduce(reduced, op=dist.ReduceOp.MIN, group=self._cache_group)
        minimum, negative_maximum, *agreements = reduced.tolist()
        if minimum != -negative_maximum:
            raise RuntimeError("Cache group ranks queued different numbers of dump batches")
        if not minimum:
            return

        agreed_keys = []
        for index, plan in enumerate(pending):
            start = index * _DUMP_PLAN_WIDTH
            valid, *digests = agreements[start : start + _DUMP_PLAN_WIDTH]
            if not _plan_votes_match(digests):
                raise RuntimeError("Cache group ranks queued different logical dump batches")
            agreed_keys.append(plan.keys if valid else None)

        prepare_any = any(keys is not None for keys in agreed_keys)
        if prepare_any:
            local_keys = [keys or b"" for keys in agreed_keys]
            peer_keys = [None] * dist.get_world_size(self._cache_group)
            dist.all_gather_object(peer_keys, local_keys, group=self._cache_group)
            # Shared shards may appear on several ranks. Interpret the mask
            # against the same ordered union on every rank.
            for i, peers in enumerate(zip(*peer_keys)):
                if agreed_keys[i] is not None:
                    keys = b"".join(dict.fromkeys(
                        peer[j : j + 16] for peer in peers for j in range(0, len(peer), 16)
                    ))
                    agreed_keys[i] = pending[i].keys = keys

        outcomes = None
        if self._owns_scheduler or not prepare_any:
            outcomes = [
                self._prepare_dump_window(plan, keys)
                for plan, keys in zip(pending, agreed_keys)
            ]
        if prepare_any:
            outcomes = self._broadcast_group_result(outcomes)
        for outcome in outcomes:
            self._queue_prepared_dump(self._pending_group_dumps.popleft(), outcome)

    def _prepare_dump_window(self, plan, keys) -> tuple[str | None, bytes | None]:
        """Return the error and optional mask. Omit the mask when all blocks were accepted."""
        if keys is None:
            return "Cache group could not plan the same dump batch", None
        if keys:
            measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
            started = perf_counter() if measure else None
            opened = False
            try:
                mask = self.adapter.prepare_dump(keys)
                if len(mask) != len(keys) // 16 or any(bit > 1 for bit in mask):
                    raise ValueError("Invalid Store prepare_dump acceptance mask")
                opened = True
            except Exception as error:
                return str(error), None
            finally:
                if measure:
                    logger.info(
                        "[DumpTiming] batch=%s blocks=%d open_ok=%s prepare_dump_ms=%.3f",
                        plan.result.batch_id, len(keys) // 16, opened,
                        (perf_counter() - started) * 1000,
                    )
            if 0 not in mask:
                mask = None
            accepted = plan.apply_mask(mask)
            if self._uses_group_dump or self._replicated_group_dump:
                plan.result.reserved_keys = accepted
            return None, mask
        return None, None

    def _queue_prepared_dump(self, plan, outcome):
        error, mask = outcome
        if error is not None:
            logger.error(
                "UCM V2 dump preparation failed for batch %s: %s",
                plan.result.batch_id,
                error,
            )
            plan.result.set_result(False)
            return
        if not self._owns_scheduler and mask is not None:
            plan.apply_mask(mask)
        if not plan.prepared:
            plan.result.set_result(True)
            return
        try:
            self._dump_executor.submit(
                self._run_dump_batch, plan.prepared, plan.events, plan.result
            )
        except Exception:
            logger.exception("UCM V2 could not queue the prepared dump")
            self._abort_dump_batch(plan.prepared, plan.result)

    def _plan_dump_sections(self, sections):
        prepared = []
        seen = set()
        for section, transfers in sections:
            block_ids = []
            rows = []
            for row, key in enumerate(section.block_ids(transfers[0].keys)):
                if key not in seen:
                    seen.add(key)
                    block_ids.append(key)
                    rows.append(row)
            if block_ids:
                prepared.append((section, transfers, rows, b"".join(block_ids)))
        return prepared

    def _abort_dump_batch(self, prepared, result):
        result.write_results.extend((keys, False) for _, _, _, keys in prepared)
        result.set_result(False)

    def _run_dump_batch(self, prepared, events, result):
        measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
        started = perf_counter() if measure else None
        try:
            indices_ready, *forward_events = events
            indices_ready.synchronize()
            indices_done = perf_counter() if measure else None
            jobs = []
            for section, transfers, rows, keys in prepared:
                pages = section.prepare(transfers)
                payloads = pages.payloads()
                if len(payloads) != len(pages.keys):
                    raise ValueError("Dump payload count does not match object keys")
                jobs.append((pages, keys, [payloads[row] for row in rows]))
            addresses_done = perf_counter() if measure else None
            prerequisite_handle = self._resolve_prerequisite_handle(forward_events)
        except Exception:
            logger.exception("UCM V2 dump payload preparation failed")
            self._abort_dump_batch(prepared, result)
            return

        if measure:
            logger.info(
                "[DumpTiming] batch=%s sections=%d indices_wait_ms=%.3f "
                "address_payload_ms=%.3f forward_wait_ms=%.3f",
                result.batch_id, len(jobs), (indices_done - started) * 1000,
                (addresses_done - indices_done) * 1000,
                (perf_counter() - addresses_done) * 1000,
            )
        remaining = len(jobs)
        if not remaining:
            result.set_result(False)
            return
        success = True
        completion_lock = Lock()

        def record_write(keys, write):
            nonlocal remaining, success
            written = write.result()
            with completion_lock:
                result.write_results.append((keys, written))
                success &= written
                remaining -= 1
                if remaining == 0:
                    result.set_result(success)

        for pages, keys, payloads in jobs:
            write = Future()
            write.add_done_callback(partial(record_write, keys))
            timings = {} if measure else None
            try:
                self.adapter.submit_dump(
                    write, keys, payloads, prerequisite_handle, (pages, events), timings
                )
            except Exception:
                logger.exception("UCM V2 dump submission failed")
                write.set_result(False)
            finally:
                if measure:
                    logger.info(
                        "[DumpTiming] batch=%s blocks=%d io_queue_ms=%s io_submit_ms=%s",
                        result.batch_id, len(keys) // 16,
                        timings.get("io_queue_ms"), timings.get("io_submit_ms"),
                    )

    def _finish_dump_window(self, keys, success, batch_id):
        measure = self._owns_scheduler and logger.isEnabledFor(logging.INFO)
        started = perf_counter() if measure else None
        closed = False
        try:
            self.adapter.finish_dump(keys, success)
            closed = True
        except Exception:
            logger.exception("UCM V2 dump completion failed")
            return False
        finally:
            if measure:
                logger.info(
                    "[DumpTiming] batch=%s write_ok=%s close_ok=%s finish_dump_ms=%.3f",
                    batch_id, success, closed, (perf_counter() - started) * 1000,
                )
        # Commit may wake the topology's drain loop, but its plans do not
        # belong to this node and cannot change the node's dump result.
        self._request_store_offload()
        return success

    def _request_store_offload(self):
        if not self._owns_scheduler:
            return
        with self._store_offload_lock:
            if not self._closing and self._store_offload_error is None:
                self._start_store_offload_drain()

    def _start_store_offload_drain(self):
        # Both callers hold _store_offload_lock. At most one drain can queue
        # Scheduler work, leaving the other I/O executor lane for the Worker.
        self._store_offload_requested = True
        if self._store_offload_drain is None:
            self._store_offload_drain = Future()
            self.adapter.schedule_offload_step(self._drive_store_offloads)
        return self._store_offload_drain

    def _drive_store_offloads(self):
        with self._store_offload_lock:
            self._store_offload_requested = False
        try:
            plan = self.adapter.prepare_offload()
        except Exception as error:
            # Prepare failures can be retried on the next request.
            logger.exception("UCM V2 Store offload drain failed")
            with self._store_offload_lock:
                self._end_store_offload_drain(error)
            return
        if not plan:
            with self._store_offload_lock:
                if self._store_offload_requested:
                    self.adapter.schedule_offload_step(self._drive_store_offloads)
                else:
                    self._end_store_offload_drain()
            return
        completion = Future()
        completion.add_done_callback(
            lambda done: self.adapter.schedule_offload_step(
                self._finish_store_offload, plan, done.result()
            )
        )
        self.adapter.submit_offload(plan, completion)

    def _finish_store_offload(self, plan, success):
        if not success:
            logger.error("UCM V2 Store offload failed")
        try:
            self.adapter.finish_offload(plan, success)
        except Exception as error:
            # Do not destroy the Store as if its outstanding pins were released.
            logger.exception("UCM V2 Store offload receipt failed")
            with self._store_offload_lock:
                self._store_offload_error = error
                self._end_store_offload_drain()
            return
        if success:
            self.adapter.schedule_offload_step(self._drive_store_offloads)
        else:
            with self._store_offload_lock:
                if self._store_offload_requested and not self._closing:
                    self.adapter.schedule_offload_step(self._drive_store_offloads)
                else:
                    self._end_store_offload_drain()

    def _end_store_offload_drain(self, error=None):
        drain = self._store_offload_drain
        self._store_offload_drain = None
        if error is None:
            drain.set_result(None)
        else:
            drain.set_exception(error)

    def _flush_store_offloads(self):
        if not self._owns_scheduler:
            return
        # Wait from the caller, leaving the I/O executor alive for polling
        # and receipts. A close can join a drain already in progress.
        with self._store_offload_lock:
            drain = self._store_offload_drain
            if drain is None and self._store_offload_error is None:
                drain = self._start_store_offload_drain()
        if drain is not None:
            drain.result()
        with self._store_offload_lock:
            if self._store_offload_error is not None:
                raise RuntimeError("UCM V2 Store offload receipt failed") from self._store_offload_error

    def num_completed_offloads(self):
        if self._uses_group_dump:
            if self._tp_only:
                self._prepare_tp_group_dumps()
            else:
                self._prepare_group_dumps()
        self._request_store_offload()
        completed = 0
        for result in self._offload_results:
            if not result.done():
                break
            completed += 1
        return completed

    def pop_completed_offload(self):
        result = self._offload_results.popleft()
        success = result.result()
        if self._coordinated_puts:
            if self._uses_group_dump or self._dump_cp_group is not None:
                # The non-PP wrapper agrees on the completed prefix before pop.
                # It reduces these return values again to publish the nodes.
                verdict = torch.tensor([success], dtype=torch.int, device="cpu")
                if self._dump_cp_group is not None:
                    dist.all_reduce(
                        verdict, op=dist.ReduceOp.MIN, group=self._dump_cp_group
                    )
                if self._uses_group_dump:
                    dist.reduce(
                        verdict,
                        dst=dist.get_global_rank(self._cache_group, 0),
                        op=dist.ReduceOp.MIN,
                        group=self._cache_group,
                    )
                    if not self._owns_scheduler:
                        return success
                success = bool(verdict.item())
            return self._finish_coordinated_dump(result, success)
        if self._replicated_group_dump:
            return self._finish_coordinated_dump(result, success)
        for keys, written in result.write_results:
            success &= self._finish_dump_window(keys, written, result.batch_id)
        return success

    def _finish_coordinated_dump(self, result, success):
        if self._uses_group_dump or self._replicated_group_dump:
            if result.reserved_keys:
                return self._finish_dump_window(result.reserved_keys, success, result.batch_id)
            return success
        committed = success
        for keys, _ in result.write_results:
            committed &= self._finish_dump_window(keys, success, result.batch_id)
        return committed

    def reset(self):
        self.adapter.clear_lookups()
        for index in tuple(self._load_batches):
            self.finish_layer_wise_loading(index)
        if self._group_load_windows:
            # A wrapper can be interrupted between local completion and commit.
            dist.barrier(group=self._cache_group)
            for index in tuple(self._group_load_windows):
                self._finish_group_load_window(index, False)
        while self._pending_group_dumps:
            self._pending_group_dumps.popleft().result.set_result(False)
        if self._coordinated_puts:
            for result in self._offload_results:
                result.result()
            # Reset is not driven by the wrapper's common completed prefix.
            if self._uses_group_dump:
                dist.barrier(group=self._cache_group)
            while self._offload_results:
                self._finish_coordinated_dump(self._offload_results.popleft(), False)
            if self._uses_group_dump:
                dist.barrier(group=self._cache_group)
        else:
            while self._offload_results:
                self.pop_completed_offload()
        for rid in tuple(self._pending_loads):
            self.cancel_queued_load(rid)
        self.layer_done_counter.reset()
        self._flush_store_offloads()

    def _check_open(self):
        if self._closing:
            raise RuntimeError("UCM V2 linker is closing")

    def close(self):
        if self._closed:
            return
        with self._store_offload_lock:
            self._closing = True
        self.reset()
        self._load_executor.shutdown()
        self._dump_executor.shutdown()
        self.adapter.close()
        self._closed = True
