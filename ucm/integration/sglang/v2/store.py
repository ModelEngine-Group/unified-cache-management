"""Bind the SGLang linker to the Store V2 metadata and data planes."""

from array import array
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Lock

import torch.distributed as dist
import yaml

from ucm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class IoContext:
    prerequisite_handle: int = 0


@dataclass
class BlockPayload:
    pointers: list
    sizes: list
    offsets: list


def _block_ids(keys):
    return dict.fromkeys(keys[i : i + 16] for i in range(0, len(keys), 16))


class SchedulerOwner:
    """Serialize metadata calls and hold one native dump window per block."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.lock = Lock()
        self.dumps = {}

    def call(self, method, *args):
        with self.lock:
            if method == "prepare_dump":
                return self._prepare_dump(*args)
            if method == "finish_dump":
                return self._finish_dump(*args)
            return getattr(self.scheduler, method)(*args)

    def _prepare_dump(self, keys, batch_id):
        keys = _block_ids(keys)
        if any(
            key in self.dumps and (batch_id is None or self.dumps[key][0] != batch_id)
            for key in keys
        ):
            raise RuntimeError("A block is already reserved by another dump batch")
        fresh = b"".join(key for key in keys if key not in self.dumps)
        if fresh:
            self.scheduler.prepare_dump(fresh)
        for key in keys:
            _, count, success = self.dumps.get(key, (batch_id, 0, True))
            self.dumps[key] = (batch_id, count + 1, success)

    def _finish_dump(self, keys, success, batch_id):
        keys = _block_ids(keys)
        if any(key not in self.dumps or self.dumps[key][0] != batch_id for key in keys):
            raise RuntimeError("No active dump window for one or more block IDs")
        finished, failed = [], []
        for key in keys:
            _, count, previous = self.dumps[key]
            verdict = previous and success
            if count > 1:
                self.dumps[key] = (batch_id, count - 1, verdict)
            else:
                del self.dumps[key]
                (finished if verdict else failed).append(key)
        if finished:
            self.scheduler.finish_dump(b"".join(finished), True)
        if failed:
            self.scheduler.finish_dump(b"".join(failed), False)


def _pipeline(config):
    """Translate the former single-branch YAML into a flat Store pipeline."""
    config = dict(config)
    branches = config.pop("branches", None)
    if branches is not None and "store_pipeline" not in config:
        if not isinstance(branches, list) or len(branches) != 1:
            raise ValueError("Store V2 requires one store_pipeline")
        branch = branches[0]
        pipe = branch.get("pipe") if isinstance(branch, dict) else None
        if not isinstance(pipe, list) or not pipe:
            raise ValueError("Store V2 requires a non-empty store pipeline")
        stores = []
        for tier in pipe:
            name = tier["store"]
            stores.append({"cache": "Cache", "posix": "Posix"}.get(name, name))
            options = tier.get("config", {})
            for key, value in options.items():
                if key in {
                    "unique_id", "block_size", "device_id", "llm_role",
                    "worker_index", "worker_number",
                }:
                    continue
                if key in config and config[key] != value:
                    raise ValueError(f"Conflicting Store pipeline option {key!r}")
                config[key] = value
        config["store_pipeline"] = "|".join(stores)
    if not isinstance(config.get("store_pipeline"), str) or not config["store_pipeline"].strip():
        raise ValueError("Store V2 requires a non-empty store_pipeline")
    return config


def create_store(
    extra_config,
    *,
    unique_id,
    block_size,
    device_id,
    worker_index=0,
    worker_number=1,
    group=None,
):
    if not 0 <= worker_index < worker_number or (worker_number > 1 and group is None):
        raise ValueError("Invalid Cache domain worker topology")
    config_file = extra_config.get("UCM_CONFIG_FILE")
    if not config_file:
        raise ValueError(
            "SGLang UCM linker requires linker_extra_config.UCM_CONFIG_FILE."
        )
    with Path(config_file).open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("UCM configuration YAML root must be a mapping.")
    connectors = document.get("ucm_connectors")
    if not isinstance(connectors, list) or len(connectors) != 1:
        raise ValueError("SGLang UCM linker requires exactly one ucm_connectors entry.")
    connector = connectors[0]
    config = connector.get("ucm_connector_config") if isinstance(connector, dict) else None
    if not isinstance(config, dict):
        raise ValueError("UCM connector entry is missing ucm_connector_config.")
    config = _pipeline(config)
    layers = [layer.strip() for layer in config["store_pipeline"].split("|")]
    if layers[0].lower() == "posix":
        raise ValueError("SGLang device transfers require a GPU-capable Store pipeline head")
    if worker_number > 1 and layers[0].lower() != "cache":
        raise ValueError("Shared SGLang Store V2 domains require a Cache pipeline head")
    if layers[0].lower() == "cache":
        if "cache_buffer_capacity_gb" in config:
            config.setdefault("cache_capacity_gb", config.pop("cache_buffer_capacity_gb"))
        if "posix" in {layer.lower() for layer in layers[1:]} and config.get(
            "posix_io_direct", True
        ):
            block_size = (block_size + 4095) // 4096 * 4096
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
    # Workers create or attach the region before the scheduler joins it.
    worker, worker_error = None, None
    try:
        worker = assembler(config, dict(facts, llm_role="worker")).get_worker()
    except Exception as error:
        if worker_number == 1:
            raise
        worker_error = str(error)
    if worker_number > 1:
        errors = [None] * worker_number
        dist.all_gather_object(errors, worker_error, group=group)
        if any(error is not None for error in errors):
            raise RuntimeError(f"Could not initialize Cache group workers: {errors}")

    scheduler = None
    scheduler_error = [None]
    if worker_index == 0:
        try:
            native_scheduler = assembler(config, dict(facts, llm_role="scheduler")).get_scheduler()
            scheduler = SchedulerOwner(native_scheduler)
        except Exception as error:
            if worker_number == 1:
                raise
            scheduler_error[0] = str(error)
    if worker_number > 1:
        dist.broadcast_object_list(
            scheduler_error, src=dist.get_global_rank(group, 0), group=group
        )
        if scheduler_error[0] is not None:
            raise RuntimeError(f"Could not initialize Cache group scheduler: {scheduler_error[0]}")
    logger.info(
        "SGLang UCM V2 Store initialized: store_id=%s device_id=%s "
        "block_size_bytes=%s pipeline=%s",
        unique_id,
        device_id,
        block_size,
        config["store_pipeline"],
    )
    return scheduler, worker


def pack_load_arrays(arrays):
    pointers, sizes, offsets = arrays
    rows = len(pointers)
    return (
        pointers.tobytes(),
        (array("Q", sizes) * rows).tobytes(),
        (array("Q", offsets) * rows).tobytes(),
    )


def pack_dump_payloads(payloads):
    return tuple(
        array("Q", (word for payload in payloads for word in getattr(payload, field))).tobytes()
        for field in ("pointers", "sizes", "offsets")
    )
