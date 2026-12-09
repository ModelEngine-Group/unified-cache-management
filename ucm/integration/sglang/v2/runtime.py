"""Bind the SGLang linker to the Store V2 metadata and data planes."""

from array import array
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from time import perf_counter

import torch.distributed as dist
import yaml

from ucm.logger import init_logger

from .scheduler_rpc import SchedulerClient, SchedulerOwner, SchedulerServer

logger = init_logger(__name__)


@dataclass
class IoContext:
    prerequisite_handle: int = 0


@dataclass
class BlockPayload:
    pointers: list
    sizes: list
    offsets: list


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


class Runtime:
    def __init__(
        self,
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
        # The Cache worker creates the region before the scheduler attaches.
        self.worker = assembler(config, dict(facts, llm_role="worker")).get_worker()
        self._group = group if worker_number > 1 else None
        self.owns_scheduler = worker_index == 0
        self._server = None
        if self.owns_scheduler:
            scheduler = assembler(config, dict(facts, llm_role="scheduler")).get_scheduler()
            self._metadata = SchedulerOwner(scheduler)
        if self._group is not None:
            if self.owns_scheduler:
                self._server = SchedulerServer(self._metadata)
            endpoints = [None] * worker_number
            try:
                dist.all_gather_object(
                    endpoints, self._server.endpoint if self._server else None, group=group
                )
            except BaseException:
                if self._server is not None:
                    self._server.close()
                raise
            if not self.owns_scheduler:
                self._metadata = SchedulerClient(endpoints[0])
        logger.info(
            "SGLang UCM V2 Store initialized: store_id=%s device_id=%s "
            "block_size_bytes=%s pipeline=%s",
            unique_id,
            device_id,
            block_size,
            config["store_pipeline"],
        )

    def lookup(self, keys):
        return self._metadata.call("lookup", keys)

    def lookup_on_prefix(self, keys):
        return self._metadata.call("lookup_on_prefix", keys)

    def lookup_on_reverse(self, keys):
        return self._metadata.call("lookup_on_reverse", keys)

    def prepare_get(self, keys):
        self._metadata.call("prepare_load", keys)
        return keys

    def complete_get(self, keys, success):
        self._metadata.call("finish_load", keys, success)

    def prepare_put(self, keys, batch_id=None):
        self._metadata.call("prepare_dump", keys, batch_id)
        return keys, batch_id

    def complete_put(self, token, success):
        keys, batch_id = token
        self._metadata.call("finish_dump", keys, success, batch_id)

    def prepare_offload(self):
        if not self.owns_scheduler:
            return ()
        keys = self._metadata.call("prepare_offload")
        return (keys,) if keys else ()

    def complete_offload(self, keys, success):
        self._metadata.call("finish_offload", keys, success)

    def prepare_prefetch(self, keys):
        return self._metadata.call("prepare_prefetch", keys)

    def complete_prefetch(self, keys, success):
        self._metadata.call("finish_prefetch", keys, success)

    def submit_get_arrays(self, job_id, arrays, keys, context):
        start = perf_counter()
        pointers, sizes, offsets = arrays
        rows = len(pointers)
        blobs = (
            pointers.tobytes(),
            (array("Q", sizes) * rows).tobytes(),
            (array("Q", offsets) * rows).tobytes(),
        )
        packed = perf_counter()
        self.worker.load(
            job_id, keys, *blobs, prerequisite_handle=context.prerequisite_handle
        )
        return (packed - start) * 1e3, (perf_counter() - packed) * 1e3

    def submit_put(self, job_id, payloads, token, context):
        keys, _ = token
        blobs = [
            array("Q", (word for payload in payloads for word in getattr(payload, field))).tobytes()
            for field in ("pointers", "sizes", "offsets")
        ]
        self.worker.dump(
            job_id, keys, *blobs, prerequisite_handle=context.prerequisite_handle
        )

    def submit_offload(self, job_id, keys):
        return self.worker.offload(job_id, keys)

    def submit_prefetch(self, job_id, keys):
        return self.worker.prefetch(job_id, keys)

    def get_finished(self):
        return self.worker.get_finished()

    def wait(self, job_id):
        return self.worker.wait(job_id)

    def close(self):
        # Keep rank 0's metadata service alive until peers drain their workers.
        try:
            if self._group is not None:
                dist.barrier(group=self._group)
        finally:
            if self._server is not None:
                self._server.close()
                self._server = None
            self._metadata = None
            self.worker = None
