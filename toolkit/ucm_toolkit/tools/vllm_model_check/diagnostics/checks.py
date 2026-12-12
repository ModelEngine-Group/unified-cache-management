# SPDX-License-Identifier: MIT
"""Check unfinished transfers, partial prefix misses and write ownership."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..run import _make_request, _step


def check_overlap(core, request, prompt, *, load):
    from vllm.v1.request import RequestStatus

    scheduler = core.scheduler
    if load and request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        raise AssertionError("Expected an outstanding hot Load")
    tables = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    pending = core.collective_rpc("pending_blocks", args=(tables, load))
    protected = set().union(*pending)
    if not protected:
        raise AssertionError("No pending transfer before overlap")
    if not load:
        core.abort_requests([request.request_id])
    pool = scheduler.kv_cache_manager.block_pool
    if any(pool.blocks[block].ref_cnt <= 0 for block in protected):
        raise AssertionError(f"Released blocks with outstanding IO: {protected}")

    probe_prompt = list(prompt)
    probe_prompt[0] = (
        probe_prompt[0] + 2 + int(load)
    ) % core.vllm_config.model_config.get_vocab_size()
    probe = _make_request(core, "overlap", probe_prompt)
    core.add_request(probe)
    _step(core)
    if probe.num_computed_tokens == 0:
        raise AssertionError("The overlap request received no prefill tokens")
    if load and request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        raise AssertionError("Hot request stopped waiting during the overlap step")
    probe_tables = scheduler.kv_cache_manager.get_block_ids(probe.request_id)
    reused = protected.intersection(block for table in probe_tables for block in table)
    if reused:
        raise AssertionError(f"Overlap reused blocks with outstanding IO: {reused}")
    core.abort_requests([probe.request_id])


def check_partial_miss(
    args,
    backing,
    core,
    prompt,
    hit_alignment,
    connector_block,
):
    """Remove the commit marker of exactly one key from an otherwise warm prefix."""
    shards = args.dcp
    missing_idx = (hit_alignment // connector_block + 1) * shards - 1
    candidates = []
    for namespace, keys in backing.prefix_lookups:
        if args.partial_miss == "pp-stage" and not namespace.name.startswith("pp_1_"):
            continue
        if len(keys) > missing_idx and all(
            backing.is_v1_committed(namespace, key) for key in keys[: missing_idx + 1]
        ):
            candidates.append((namespace, keys[missing_idx]))
    if not candidates:
        raise AssertionError(
            f"No committed {args.partial_miss} key at index {missing_idx}"
        )
    namespace, missing_key = candidates[0]
    if not namespace.resolve().is_relative_to(backing.root.resolve()):
        raise AssertionError(
            f"Partial-miss key is outside the scratch Store: {namespace}"
        )
    marker = namespace / f"{missing_key.hex()}.committed"
    hidden = marker.with_suffix(".hidden")
    backing.prefix_lookups = None
    marker.rename(hidden)
    try:
        req = _make_request(core, "partial", prompt)
        matched, _ = core.scheduler.connector.get_num_new_matched_tokens(req, 0)
        if matched != hit_alignment:
            raise AssertionError(
                f"Partial {args.partial_miss} miss: expected {hit_alignment} tokens, "
                f"got {matched} with {missing_key.hex()} missing in {namespace.name}"
            )
    finally:
        hidden.rename(marker)


def audit_writes(
    audit_dir: Path,
    *,
    allow_duplicate_writes: bool = False,
    dcp_dump_ranks: dict[str, int] | None = None,
    dcp_rank_by_worker: list[int] | None = None,
    pp_size: int = 1,
) -> dict[str, int]:
    """Verify cross-rank write ownership and detect conflicting/duplicate writes."""
    records = []
    for audit_file in sorted(audit_dir.glob("rank_*.jsonl")):
        for line in audit_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise AssertionError("Cold write produced zero store writes across all ranks")

    seen: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    shards_by_key = defaultdict(set)
    geometry_by_key = defaultdict(set)
    for rec in records:
        namespace_key = (rec["namespace"], rec["key"])
        if rec["version"] == "v1":
            # A v1 write replaces the whole shard path regardless of its size.
            slot = (*namespace_key, rec["shard"])
            shards_by_key[namespace_key].add(rec["shard"])
            geometry_by_key[namespace_key].add((rec["num_shards"], rec["size"]))
        else:
            slot = (*namespace_key, rec["shard"], rec["offset"], rec["size"])
        seen[slot].append(rec)

    duplicates = []
    conflicts = []
    for slot, writers in seen.items():
        ranks = [w["rank"] for w in writers]
        hashes = {(w["size"], w["sha256"]) for w in writers}
        if len(hashes) > 1:
            conflicts.append((slot, ranks))
        elif len(set(ranks)) > 1:
            duplicates.append((slot, sorted(set(ranks))))

    if conflicts:
        slot, ranks = conflicts[0]
        raise AssertionError(
            f"Conflicting cross-rank writes to the same store slot {slot} "
            f"from ranks {ranks} (total conflicts={len(conflicts)})"
        )
    if duplicates and not allow_duplicate_writes:
        slot, ranks = duplicates[0]
        raise AssertionError(
            f"Duplicate cross-rank writes to the same store slot {slot} "
            f"from ranks {ranks} (total duplicates={len(duplicates)})"
        )

    for key, shards in shards_by_key.items():
        geometry = geometry_by_key[key]
        if len(geometry) != 1:
            raise AssertionError(
                f"Inconsistent v1 shard geometry for {key}: {geometry}"
            )
        ((num_shards, _),) = geometry
        if shards != set(range(num_shards)):
            raise AssertionError(
                f"Incomplete v1 shard coverage for {key}: "
                f"missing={sorted(set(range(num_shards)) - shards)}"
            )

    if dcp_dump_ranks is not None:
        namespaces_by_key = defaultdict(set)
        for rec in records:
            key = rec["key"]
            if key not in dcp_dump_ranks:
                raise AssertionError(
                    f"DCP Store wrote key {key} outside the scheduler plan"
                )
            expected = dcp_dump_ranks[key]
            rank = rec["rank"]
            if dcp_rank_by_worker[rank] != expected:
                raise AssertionError(
                    f"DCP Store wrote key {key} from world rank {rank} "
                    f"(DCP rank {dcp_rank_by_worker[rank]}, expected {expected})"
                )
            namespaces_by_key[key].add(rec["namespace"])
        for key in dcp_dump_ranks:
            if len(namespaces_by_key[key]) != pp_size:
                raise AssertionError(
                    f"DCP key {key} written in {len(namespaces_by_key[key])} "
                    f"stage namespaces, expected {pp_size}"
                )

    namespaces = {rec["namespace"] for rec in records}
    unique_keys = {(rec["namespace"], rec["key"]) for rec in records}
    return {
        "write_events": len(records),
        "unique_keys": len(unique_keys),
        "namespaces": len(namespaces),
        "duplicate_slots": len(duplicates),
    }
