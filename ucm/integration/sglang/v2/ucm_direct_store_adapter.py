"""Store V2 adapter for the SGLang direct linker."""

import logging
from array import array
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from itertools import count
from pathlib import Path
from threading import Lock, RLock
from time import perf_counter, sleep

import yaml

from ucm.logger import init_logger

logger = init_logger(__name__)
_LOOKUP_PROGRESS_MAX_REQUESTS = 128


class SchedulerOwner:
    """Serialize native Scheduler metadata calls."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        # Reentrant so call() can be nested inside locked() on the same thread.
        self.lock = RLock()

    @contextmanager
    def locked(self):
        """Hold the scheduler lock across a multi-call sequence."""
        with self.lock:
            yield

    def call(self, method, *args):
        with self.lock:
            return getattr(self.scheduler, method)(*args)


def create_store(
    extra_config,
    *,
    unique_id,
    block_size,
    device_id,
    worker_index=0,
    worker_number=1,
):
    config_file = extra_config.get("UCM_CONFIG_FILE")
    if not config_file:
        raise ValueError(
            "SGLang UCM linker requires linker_extra_config.UCM_CONFIG_FILE."
        )
    with Path(config_file).open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    config = dict(document["ucm_connectors"][0]["ucm_connector_config"])
    storage_backends = config.get("storage_backends")
    if isinstance(storage_backends, str):
        config["storage_backends"] = [path for path in storage_backends.split(":") if path]
    # Accept YAML written for the SGLang branch before the upstream renames.
    for previous, current in (
        ("posix_shard_bytes", "data_dir_shard_bytes"),
        ("posix_data_trans_concurrency", "posix_io_depth"),
        ("posix_io_direct", "io_direct"),
        ("posix_io_timeout_ms", "timeout_ms"),
        ("posix_open_threads", "posix_open_concurrency"),
        ("posix_hotness_refresh", "posix_hotness_enable"),
        ("posix_lookup_threads", "posix_lookup_concurrency"),
        ("posix_hotness_refresh_threads", "posix_refresh_concurrency"),
        ("posix_finalize_threads", "posix_commit_concurrency"),
    ):
        if previous in config:
            config.setdefault(current, config.pop(previous))
    facts = {
        "unique_id": unique_id,
        "block_size": block_size,
        "device_id": device_id,
        "worker_index": worker_index,
        "worker_number": worker_number,
    }
    try:
        assembler = import_module("ucm._libs.ucm_proxy").Assembler
    except ModuleNotFoundError as error:
        if error.name not in {"ucm._libs", "ucm._libs.ucm_proxy"}:
            raise
        # In-tree builds can put the extension directly on PYTHONPATH.
        assembler = import_module("ucm_proxy").Assembler
    # The local Worker makes the Cache region available to rank 0's scheduler.
    # Let native initialization errors reach SGLang's process supervisor.
    worker = assembler(config, dict(facts, llm_role="worker")).get_worker()
    scheduler = None
    if worker_index == 0:
        native_scheduler = assembler(config, dict(facts, llm_role="scheduler")).get_scheduler()
        scheduler = SchedulerOwner(native_scheduler)
    logger.info(
        "SGLang UCM V2 Store initialized: store_id=%s device_id=%s "
        "block_size_bytes=%s",
        unique_id,
        device_id,
        block_size,
    )
    return scheduler, worker


def pack_load_arrays(arrays):
    pointers, sizes, offsets = arrays
    rows = len(pointers)
    return (
        pointers.tobytes(),
        sizes * rows,
        offsets * rows,
    )


def pack_dump_payloads(payloads):
    return tuple(
        array("Q", (word for payload in payloads for word in getattr(payload, field))).tobytes()
        for field in ("pointers", "sizes", "offsets")
    )


@dataclass(frozen=True)
class _LookupProgress:
    page_keys: tuple[str, ...]
    section_policies: tuple[tuple[str, str, str, int], ...]
    hit_pages: int


class _TimedLoadCompletion(Future):
    def set_result(self, result):
        self.observed_at = perf_counter()
        super().set_result(result)


class UcmStoreAdapter:
    def __init__(self, scheduler, worker, *, device_id, set_device):
        self._scheduler = scheduler
        self._worker = worker
        self._lookup_progress = OrderedDict()
        self._jobs = {}
        self._job_ids = count(1)
        self._poll_queued = False
        self._worker_lock = Lock()
        self._io_executor = ThreadPoolExecutor(
            # The owner may have one Scheduler call in flight alongside
            # serialized Worker submissions and completion polling.
            max_workers=2 if scheduler is not None else 1,
            thread_name_prefix="ucm-v2-io",
            initializer=set_device,
            initargs=(device_id,),
        )

    @classmethod
    def from_config(cls, extra_config, *, device_id, set_device, **topology):
        scheduler, worker = create_store(extra_config, device_id=device_id, **topology)
        return cls(scheduler, worker, device_id=device_id, set_device=set_device)

    def lookup(self, rid, expanded):
        """Intersect all restorable section boundaries under the scheduler lock."""
        page_keys = tuple(expanded[0][1][0].keys) if expanded else ()
        if not page_keys:
            self.forget_lookup(rid)
            return []
        candidates = list(range(1, len(page_keys) + 1))
        policies = tuple(
            (
                section.name,
                section.identity,
                transfers[0].hit_policy,
                len(transfers[0].keys)
                if transfers[0].hit_policy == "trailing_pages"
                else 0,
            )
            for section, transfers in expanded
        )
        probes = [] if logger.isEnabledFor(logging.INFO) else None
        with self._scheduler.locked():
            previous = self._lookup_progress.pop(rid, None)
            resume_from = 0
            if (
                previous is not None
                and previous.section_policies == policies
                and previous.page_keys == page_keys[: len(previous.page_keys)]
            ):
                resume_from = previous.hit_pages
            restarted_sections = 0
            for (section, _), (_, _, policy, tail_pages) in zip(expanded, policies):
                end = candidates[-1]
                if policy == "trailing_pages":
                    candidates = self._lookup_trailing(
                        probes,
                        section.name,
                        section.block_ids(page_keys[:end]),
                        candidates,
                        tail_pages,
                    )
                else:
                    boundary, restarted = self._lookup_prefix(
                        probes, section, page_keys[:end], resume_from
                    )
                    restarted_sections += int(restarted)
                    candidates = [end for end in candidates if end <= boundary]
                if not candidates:
                    break
            hit_pages = candidates[-1] if candidates else 0
            if candidates:
                self._lookup_progress[rid] = _LookupProgress(page_keys, policies, hit_pages)
                if len(self._lookup_progress) > _LOOKUP_PROGRESS_MAX_REQUESTS:
                    self._lookup_progress.popitem(last=False)
        if probes:
            for section, method, hit_from_lower, hits in probes:
                logger.info(
                    "[CacheLookup] request_id=%s section=%s probe=%s "
                    "hit_from_lower=%s hit_block_ids=%s",
                    rid,
                    section,
                    method,
                    hit_from_lower,
                    ",".join(block_id.hex() for block_id in hits),
                )
        logger.info(
            "[CacheLookup] request_id=%s query_pages=%d hit_pages=%d "
            "resume_from_pages=%d restarted_sections=%d",
            rid,
            len(page_keys),
            hit_pages,
            resume_from,
            restarted_sections,
        )
        return candidates

    def _probe_lookup(self, probes, section, method, block_ids):
        result, hit_from_lower = self._scheduler.call(method, b"".join(block_ids))
        if probes is not None:
            if method == "lookup":
                hits = [block_id for block_id, hit in zip(block_ids, result) if hit]
            elif method == "lookup_on_prefix":
                hits = block_ids[: result + 1]
            else:
                hits = block_ids[result : result + 1] if result >= 0 else ()
            if hits:
                probes.append((section, method, hit_from_lower, hits))
        return result

    def _lookup_prefix(self, probes, section, page_keys, resume_from):
        # As in the direct linker, resuming assumes pages before the checked
        # boundary are still present. An earlier eviction can surface at load.
        start = resume_from - 1 if 0 < resume_from <= len(page_keys) else 0
        index = self._probe_lookup(
            probes, section.name, "lookup_on_prefix", section.block_ids(page_keys[start:])
        )
        restarted = start > 0 and index < 0
        if restarted:
            index = self._probe_lookup(
                probes, section.name, "lookup_on_prefix", section.block_ids(page_keys)
            )
            start = 0
        return start + index + 1, restarted

    def _lookup_trailing(self, probes, section, block_ids, candidates, tail_pages):
        if tail_pages == 1:
            # Other sections or ranks may need an earlier snapshot boundary.
            boundaries = set()
            remaining = len(block_ids)
            while remaining:
                index = self._probe_lookup(
                    probes, section, "lookup_on_reverse", block_ids[:remaining]
                )
                if index < 0:
                    break
                boundaries.add(index + 1)
                remaining = index
            return [end for end in candidates if end in boundaries]

        hits = self._probe_lookup(probes, section, "lookup", block_ids)
        missing = [0]
        for hit in hits:
            missing.append(missing[-1] + int(not hit))
        return [
            end
            for end in candidates
            if end < len(missing) and missing[end] == missing[max(0, end - tail_pages)]
        ]

    def forget_lookup(self, rid):
        if self._scheduler is not None:
            with self._scheduler.locked():
                self._lookup_progress.pop(rid, None)

    def clear_lookups(self):
        if self._scheduler is not None:
            with self._scheduler.locked():
                self._lookup_progress.clear()

    def prepare_load(self, keys):
        self._scheduler.call("prepare_load", keys)

    def finish_load(self, keys, success):
        self._scheduler.call("finish_load", keys, success)

    def prepare_dump(self, keys):
        return self._scheduler.call("prepare_dump", keys)

    def finish_dump(self, keys, success):
        self._scheduler.call("finish_dump", keys, success)

    def prepare_offload(self):
        return self._scheduler.call("prepare_offload")

    def finish_offload(self, plan, success):
        self._scheduler.call("finish_offload", plan, success)

    def schedule_offload_step(self, step, *args):
        self._io_executor.submit(step, *args)

    def submit_load_layer(self, submissions, prerequisite_handle, jobs, timings=None):
        # Mutate jobs as submissions succeed so the caller can drain partial
        # batches if a later submission in the same layer fails.
        queued_at = perf_counter() if timings is not None else None
        self._io_executor.submit(
            self._submit_load_layer, submissions, prerequisite_handle, jobs, timings, queued_at
        ).result()

    def _submit_load_layer(self, submissions, prerequisite_handle, jobs, timings, queued_at):
        if timings is not None:
            started = perf_counter()
            timings["io_queue_ms"] = (started - queued_at) * 1000
        for arrays, keys in submissions:
            completion = _TimedLoadCompletion() if timings is not None else Future()
            self._submit_job(
                self._worker.load,
                completion,
                keys,
                *pack_load_arrays(arrays),
                prerequisite_handle=prerequisite_handle,
            )
            jobs.append(completion)
        if timings is not None:
            timings["io_submit_ms"] = (perf_counter() - started) * 1000

    def submit_dump(
        self, completion, keys, payloads, prerequisite_handle, resources, timings=None
    ):
        arrays = pack_dump_payloads(payloads)
        queued_at = perf_counter() if timings is not None else None
        self._io_executor.submit(
            self._submit_job,
            self._worker.dump,
            completion,
            keys,
            *arrays,
            resources=resources,
            prerequisite_handle=prerequisite_handle,
            timings=timings,
            queued_at=queued_at,
        ).result()

    def submit_offload(self, plan, completion):
        self._io_executor.submit(self._submit_offload, plan, completion)

    def _submit_offload(self, plan, completion):
        try:
            self._submit_job(self._worker.offload, completion, plan)
        except Exception:
            logger.exception("UCM V2 Store offload submission failed")
            completion.set_result(False)

    def _submit_job(
        self, submit, completion, *args, resources=None, timings=None, queued_at=None, **kwargs
    ):
        if timings is not None:
            started = perf_counter()
            timings["io_queue_ms"] = (started - queued_at) * 1000
        with self._worker_lock:
            job_id = next(self._job_ids)
            submit(job_id, *args, **kwargs)
            self._jobs[job_id] = (completion, resources)
            self._schedule_poll()
        if timings is not None:
            timings["io_submit_ms"] = (perf_counter() - started) * 1000

    def _schedule_poll(self):
        if not self._poll_queued:
            self._poll_queued = True
            self._io_executor.submit(self._poll_jobs)

    def _poll_jobs(self):
        completed = []
        with self._worker_lock:
            try:
                for job_id, success in self._worker.get_finished():
                    completion, resources = self._jobs.pop(job_id)
                    completed.append((completion, resources, success))
            except Exception:
                logger.exception("UCM V2 completion polling failed; draining accepted jobs")
                for job_id in tuple(self._jobs):
                    try:
                        self._worker.wait(job_id)
                        success = True
                    except Exception:
                        success = False
                    completion, resources = self._jobs.pop(job_id)
                    completed.append((completion, resources, success))
        # Keep payload resources alive through completion and release the
        # Worker lock before running callbacks.
        for completion, _resources, success in completed:
            completion.set_result(success)
        if not completed:
            sleep(0.001)
        with self._worker_lock:
            self._poll_queued = False
            if self._jobs:
                self._schedule_poll()

    def close(self):
        self._io_executor.shutdown()
        self._scheduler = None
        self._worker = None
