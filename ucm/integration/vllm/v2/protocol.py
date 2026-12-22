# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Wire data structures exchanged between ConnectorScheduler and ConnectorWorker."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

from .kv_cache_spec import RestorePolicy
from .runtime import ParallelRank
from .store_client import PreparedJob


@dataclass(frozen=True)
class UCMShardPlan:
    """Keys for one shard, optionally restricted to rows of the parent plan."""

    group_id: int
    head_shard: int
    dcp_shard: int
    ucm_keys: tuple[bytes, ...]
    chunk_indices: np.ndarray | None = None


@dataclass(frozen=True)
class UCMDispatchPlan:
    """Consecutive UCM chunks of one request for one restore policy.

    Scheduler resolves the UCM keys shared by all PP stages.
    Workers resolve their local byte ranges without hashing.
    Each plan owns its Prepare result and Connector job identity.
    """

    restore_policy: RestorePolicy
    # First token of each UCM chunk (uint64), shared by all shards.
    token_starts: np.ndarray
    # Block-major IDs for the explicitly named native groups below.
    vllm_block_ids_by_group: tuple[np.ndarray, ...]
    group_ids: tuple[int, ...]
    shard_plans: tuple[UCMShardPlan, ...]
    prepared_job: PreparedJob | None = None
    # State loads share the running target's keys, Prepare and job with this
    # checkpoint target. Empty for other loads and all dumps.
    state_checkpoint_block_ids_by_group: tuple[np.ndarray, ...] = ()

    @property
    def all_ucm_keys(self) -> tuple[bytes, ...]:
        return tuple(key for shard in self.shard_plans for key in shard.ucm_keys)


@dataclass(frozen=True)
class RequestMetadata:
    request_id: str
    load_plans: tuple[UCMDispatchPlan, ...] = ()
    dump_plans: tuple[UCMDispatchPlan, ...] = ()
    prefetch_job: PreparedJob | None = None
    prepare_load_failed: bool = False


@dataclass
class UCMConnectorMetadata(KVConnectorMetadata):
    requests: dict[str, RequestMetadata] = field(default_factory=dict)
    offload_jobs: tuple[PreparedJob, ...] = ()


@dataclass(frozen=True)
class JobResult:
    """This rank's terminal result for a Scheduler-assigned parent job."""

    job_id: int
    rank: ParallelRank
    success: bool


@dataclass
class UCMWorkerMetadata(KVConnectorWorkerMetadata):
    failed_load_request_ids: set[str] = field(default_factory=set)
    job_results: set[JobResult] = field(default_factory=set)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "UCMWorkerMetadata":
        self.failed_load_request_ids.update(other.failed_load_request_ids)
        self.job_results.update(other.job_results)
        return self
