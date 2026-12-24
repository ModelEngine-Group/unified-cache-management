# SPDX-License-Identifier: MIT
"""Engine-native KV truth oracle: deterministic fill, poison, and slice checks.

All verification targets are derived strictly from vLLM's native KVCacheConfig,
KVCacheManager block tables, and allocated PyTorch KV views -- never from UCM
layout or topology helpers.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


def _unwrap_layer_spec(spec, layer_name: str | None = None):
    """Unwrap UniformTypeKVCacheSpecs to the concrete per-layer KVCacheSpec."""
    nested = getattr(spec, "kv_cache_specs", None)
    if isinstance(nested, dict) and nested:
        if layer_name is not None and layer_name in nested:
            return nested[layer_name]
        return next(iter(nested.values()))
    return spec


def _extract_layer_index(layer_name: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", layer_name)
    return int(match.group(1)) if match else None


def _effective_sliding_window(
    name: str,
    sliding_window: int,
    compress_ratios: list[int] | tuple[int, ...] | None,
) -> int:
    """DeepSeek-V4 only persists the overlap left by this layer's compressor."""
    if not compress_ratios or not name.endswith(".compressor.state_cache"):
        return sliding_window
    idx = _extract_layer_index(name)
    if idx is None or not 0 <= idx < len(compress_ratios):
        return sliding_window
    return max(0, sliding_window - max(1, int(compress_ratios[idx])))


def _safe_tokens_per_state(spec) -> int:
    """Read concrete tokens_per_state/compress_ratio without hitting abstract stubs."""
    concrete = _unwrap_layer_spec(spec)
    for attr in ("tokens_per_state", "compress_ratio"):
        try:
            value = getattr(concrete, attr, None)
        except NotImplementedError:
            continue
        if value is not None and int(value) > 0:
            return int(value)
    return 1


def view_components(view) -> tuple:
    return tuple(view) if isinstance(view, (tuple, list)) else (view,)


def _prefix_cacheable_group_ids(worker_config):
    cacheable_ids = getattr(worker_config, "prefix_cacheable_group_ids", None)
    if cacheable_ids is not None:
        return cacheable_ids
    return tuple(
        gid
        for gid, group in enumerate(worker_config.kv_cache_groups)
        if group.kv_cache_spec.prefix_cacheable
    )


def _native_layer_content_key(
    worker_config,
    layer_name: str,
    coords,
    *,
    num_blocks: int,
    leading_dim: int,
    head_partitions: dict[str, int] | None = None,
) -> tuple[int, int, int, str]:
    """Return a seed key shared ONLY by workers whose native KV bytes must match.

    Two workers share the same key if and only if they belong to the same PP
    stage, hold the same KV head partition, and hold the same sequence shard
    for this layer. Replicas therefore start with identical bytes (so whichever
    replica UCM picks as dump writer, every replica loads back exact bytes),
    while distinct shards start with distinct bytes (catching cross-rank mixups).
    """
    from vllm.v1.kv_cache_interface import (
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
    )

    spec = None
    for group in worker_config.kv_cache_groups:
        if layer_name in group.layer_names:
            spec = _unwrap_layer_spec(group.kv_cache_spec, layer_name)
            break

    is_state = isinstance(spec, MambaSpec)
    is_mla = (
        isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
        or type(spec).__name__.endswith("MLASpec")
        or bool(getattr(spec, "tp_replicated", False))
    )

    if is_mla:
        tp_shard = 0
    else:
        max_tp_shards = (head_partitions or {}).get(layer_name)
        if max_tp_shards is None:
            max_tp_shards = getattr(spec, "max_tp_shards", None) or coords.tp_size
        tp_shards = min(coords.tp_size, int(max_tp_shards))
        tp_shard = coords.tp_rank * tp_shards // coords.tp_size

    # DCP-replicated tensors allocate num_blocks * dcp_size rows per rank,
    # holding the same full logical block across all DCP peers.
    rows_per_block = leading_dim // max(1, num_blocks)
    dcp_replicated = (
        getattr(spec, "sfa_dcp_replicated_indexer_size", 1) > 1
        if head_partitions is not None
        else rows_per_block > 1 and rows_per_block == coords.dcp_size
    )
    if is_state:
        # At TP=1 with PCP>1, HLA scopes state per PCP rank.
        seq_shard = coords.pcp_rank if coords.tp_size == 1 else 0
    elif dcp_replicated:
        seq_shard = 0
    else:
        group_dcp = _group_dcp_size(spec, coords.dcp_size) if spec is not None else 1
        seq_shard = coords.dcp_rank if group_dcp > 1 else 0

    return (coords.pp_rank, tp_shard, seq_shard, layer_name)


class NativePrefill:
    """Generate KV at the native block-table locations written by each cold step."""

    def __init__(self, views, config, coords, engine, head_partitions):
        from vllm.v1.kv_cache_interface import MambaSpec

        self.num_blocks = int(config.num_blocks)
        self.coords = coords
        self.interleave = int(engine.parallel_config.cp_kv_cache_interleave_size)
        self.layers = {}
        for gid in _prefix_cacheable_group_ids(config):
            group = config.kv_cache_groups[gid]
            for name in group.layer_names:
                if name not in views:
                    if group.kv_cache_spec.has_layer_views:
                        raise AssertionError(f"Missing native view for g{gid}:{name}")
                    continue
                spec = _unwrap_layer_spec(group.kv_cache_spec, name)
                is_state = isinstance(spec, MambaSpec)
                parts = _unwrap_parts(
                    views[name],
                    is_state=is_state,
                    device_type=engine.device_config.device_type,
                )
                self.layers[name] = (
                    gid,
                    spec,
                    is_state,
                    tuple(
                        (
                            part,
                            _native_layer_content_key(
                                config,
                                name,
                                coords,
                                num_blocks=self.num_blocks,
                                leading_dim=int(part.size(0)),
                                head_partitions=head_partitions,
                            ),
                        )
                        for part in parts
                        if part.numel()
                    ),
                )

    def pending_source_blocks(self, sources, tables, *, label: str = "Dump sources"):
        """Resolve delayed Store pointers against this request's native pages."""
        from bisect import bisect_left

        addresses = sorted(set().union(*sources))
        blocks, matched = set(), set()
        if not addresses:
            return blocks
        for gid, _, _, parts in self.layers.values():
            for block in set(tables[gid]) - {0}:
                for part, _ in parts:
                    page = _slice_block_tensor(part, self.num_blocks, block)
                    start, end = _page_byte_range(page)
                    local = addresses[
                        bisect_left(addresses, start) : bisect_left(addresses, end)
                    ]
                    if local:
                        blocks.add(block)
                        matched.update(local)
        if len(matched) != len(addresses):
            raise AssertionError(
                f"Could not resolve all pending {label} to native request blocks"
            )
        return blocks

    def write_layer(self, name, requests):
        if name not in self.layers:
            return
        gid, spec, is_state, parts = self.layers[name]
        for request_id, start, end, tables, boundaries in requests:
            table = tables[gid]
            if is_state:
                # Native align-mode State has one running slot per step and
                # explicit boundary slots, which can have different block IDs.
                running = (end - 1) // spec.block_size
                if running >= len(table) or table[running] <= 0:
                    raise AssertionError(
                        f"Missing cold running State for g{gid} at {end}"
                    )
                state_blocks = {table[running]: (end, "running")}
                state_blocks.update(
                    (block, (boundary, "checkpoint"))
                    for group_id, block, boundary in boundaries
                    if group_id == gid
                )
                # Give distinct running/checkpoint pages independent canaries
                # even if they encode the same logical token boundary.
                for block, (boundary, slot) in state_blocks.items():
                    for index, (part, key) in enumerate(parts):
                        page = _slice_block_tensor(part, self.num_blocks, block)
                        page.copy_(
                            _pattern(page, (request_id, key, index, boundary, slot))
                        )
                continue

            group_dcp = _group_dcp_size(spec, self.coords.dcp_size)
            logical_span = spec.block_size * group_dcp
            entries = []
            for logical_block in range(
                start // logical_span, (end - 1) // logical_span + 1
            ):
                if logical_block >= len(table) or table[logical_block] == 0:
                    # Native sliding-window tables may omit positions which
                    # won't be used even within this prefill step.
                    continue
                lo = max(start - logical_block * logical_span, 0)
                hi = min(end - logical_block * logical_span, logical_span)
                entries.append((logical_block, int(table[logical_block]), lo, hi))
            whole = [e for e in entries if e[2] == 0 and e[3] == logical_span]
            partial = [e for e in entries if not (e[2] == 0 and e[3] == logical_span)]
            for index, (part, key) in enumerate(parts):
                # A part that cannot be viewed block-major falls back on its
                # own; one part's fallback must not widen another part's work.
                todo = partial
                if whole and not self._write_whole_blocks(
                    part, (request_id, key, index), whole
                ):
                    todo = partial + whole
                for logical_block, block, lo, hi in todo:
                    page = _slice_block_tensor(part, self.num_blocks, block)
                    pattern = _pattern(page, (request_id, key, index, logical_block))
                    self._write_attention(page, pattern, spec, group_dcp, lo, hi)

    def _write_whole_blocks(self, part, key, blocks):
        """Fill many whole blocks with one RNG chunk and one scatter."""
        import torch

        rows = int(part.size(0)) // int(self.num_blocks)
        if rows < 1:
            # Degenerate tensors keep the per-block path's explicit error.
            return False
        try:
            view = part.view(int(self.num_blocks), rows, *part.shape[1:])
        except RuntimeError:
            return False
        ordered = sorted(blocks)
        for start in range(0, len(ordered), _BLOCK_CHUNK):
            chunk = ordered[start : start + _BLOCK_CHUNK]
            content = _pattern_blocks(part, rows, chunk, key)
            index = torch.tensor(
                [block for _, block, _, _ in chunk], device=part.device
            )
            view.index_copy_(0, index, content)
        return True

    def _write_attention(self, page, pattern, spec, group_dcp, lo, hi):
        logical_span = spec.block_size * group_dcp
        if lo == 0 and hi == logical_span:
            page.copy_(pattern)
            return

        replicated = int(getattr(spec, "sfa_dcp_replicated_indexer_size", 1)) > 1
        ratio = spec.tokens_per_state
        if ratio <= 0:
            raise AssertionError(f"Cannot map partial token range for {spec}")
        if group_dcp > 1 and not replicated:
            positions = np.arange(lo, hi)
            positions = positions[
                positions // self.interleave % group_dcp == self.coords.dcp_rank
            ]
            if not positions.size:
                return
            positions = (
                positions // (self.interleave * group_dcp) * self.interleave
                + positions % self.interleave
            )
            lo, hi = int(positions[0]), int(positions[-1]) + 1
        storage_tokens = logical_span if replicated else spec.block_size
        rows = int(page.size(0))
        states_per_row = int(storage_tokens // ratio) // rows
        axes = [
            axis for axis in range(1, page.ndim) if page.size(axis) == states_per_row
        ]
        if not axes or states_per_row <= 0:
            raise AssertionError(
                f"Cannot map partial token range to {tuple(page.shape)} for {spec}"
            )
        token_axis = axes[0] - 1
        state_start, state_end = int(lo // ratio), int(hi // ratio)
        for row in range(rows):
            offset = row * states_per_row
            start = max(state_start - offset, 0)
            end = min(state_end - offset, states_per_row)
            if start < end:
                page[row].narrow(token_axis, start, end - start).copy_(
                    pattern[row].narrow(token_axis, start, end - start)
                )


_BLOCK_CHUNK = 256
_SNAPSHOT_CHUNK = 512


def _pattern_blocks(part, rows, chunk, key):
    """One device RNG chunk for many blocks, keyed by the first logical block."""
    import torch

    count = len(chunk)
    page_bytes = (
        int(rows) * (int(part.numel()) // int(part.size(0))) * int(part.element_size())
    )
    seed = int.from_bytes(
        hashlib.sha256(repr((key, chunk[0][0], count)).encode()).digest()[:8],
        "little",
    )
    gen = _pattern_generator(part.device)
    gen.manual_seed(seed & 0x7FFFFFFFFFFFFFFF)
    data = torch.randint(
        1,
        255,
        (count * page_bytes,),
        generator=gen,
        device=part.device,
        dtype=torch.uint8,
    )
    return data.view(part.dtype).reshape(count, rows, *part.shape[1:])


def _pattern_generator(device):
    """One cached generator per device; manual_seed makes each call exact."""
    import torch

    gen = _PATTERN_GENERATORS.get(device)
    if gen is None:
        gen = torch.Generator(device=device)
        _PATTERN_GENERATORS[device] = gen
    return gen


_PATTERN_GENERATORS = {}


def _pattern(view, key):
    """Deterministic bytes generated on the view device (no host round-trip)."""
    import torch

    seed = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little")
    nbytes = int(view.numel()) * int(view.element_size())
    gen = _pattern_generator(view.device)
    gen.manual_seed(seed & 0x7FFFFFFFFFFFFFFF)
    data = torch.randint(
        1, 255, (nbytes,), generator=gen, device=view.device, dtype=torch.uint8
    )
    # 1..254 keeps 0 out; the poison byte may appear (~0.4%), which only
    # shifts the untouched-poison diagnostic, never the all-poison check.
    return data.view(view.dtype).reshape(view.shape)


def fill_native_kv(views: dict[str, Any], worker_config, coords) -> None:
    """Fill every native KV layer with deterministic content-scoped bytes.

    Fill non-prefix-cacheable (transient) layers before prefix-cacheable layers
    so shared physical KV pools (e.g. DeepSeek-V4.1 long_kv_cache aliased with
    transient compressor.state_cache) always end up with the prefix-cacheable
    layer's replica-consistent bytes.
    """
    import torch

    num_blocks = int(worker_config.num_blocks)
    cacheable_layers = {
        name
        for gid in _prefix_cacheable_group_ids(worker_config)
        for name in worker_config.kv_cache_groups[gid].layer_names
    }
    ordered_passes = (
        sorted(name for name in views if name not in cacheable_layers),
        sorted(name for name in views if name in cacheable_layers),
    )

    for layer_pass in ordered_passes:
        filled_ptrs: set[tuple[int, int, int, tuple[int, ...]]] = set()
        for layer_name in layer_pass:
            for part_idx, tensor in enumerate(view_components(views[layer_name])):
                if not tensor.numel():
                    continue
                key_tuple = _native_layer_content_key(
                    worker_config,
                    layer_name,
                    coords,
                    num_blocks=num_blocks,
                    leading_dim=int(tensor.size(0)),
                )
                storage = tensor.untyped_storage()
                elem_bytes = int(tensor.element_size())
                byte_offset = int(tensor.storage_offset()) * elem_bytes
                # Include element_size and stride so distinct aliased views
                # (e.g. FP32 vs BF16 with the same numel) never collide.
                span_key = (
                    int(storage.data_ptr()) + byte_offset,
                    int(tensor.numel()),
                    elem_bytes,
                    tuple(int(s) for s in tensor.stride()),
                )
                if span_key in filled_ptrs:
                    continue
                filled_ptrs.add(span_key)

                seed_material = f"{key_tuple}:{part_idx}".encode("utf-8")
                seed = int.from_bytes(
                    hashlib.sha256(seed_material).digest()[:8], "little"
                )
                rng = np.random.default_rng(seed)

                # Fill in slices along axis 0 so temporary memory stays tiny
                # even for multi-gigabyte KV pools.
                step = max(1, min(64, int(tensor.size(0))))
                row_elems = int(tensor[0].numel()) if tensor.ndim > 1 else 1
                for start in range(0, int(tensor.size(0)), step):
                    stop = min(int(tensor.size(0)), start + step)
                    chunk_view = tensor.narrow(0, start, stop - start)
                    chunk_bytes = (stop - start) * row_elems * elem_bytes
                    data = rng.integers(1, 255, size=chunk_bytes, dtype=np.uint8)
                    data[data == 0xA5] = 0x5A
                    src = (
                        torch.from_numpy(data)
                        .view(tensor.dtype)
                        .reshape(chunk_view.shape)
                    )
                    chunk_view.copy_(src.to(tensor.device))


def apply_mamba_align_precopy(
    worker_config,
    views: dict[str, Any],
    scheduled_requests,
    *,
    device_type: str,
) -> None:
    """Simulate MRV2 MambaHybridModelState.preprocess_state align pre-copy.

    Runs before connector pre_forward / sync start_load_kv, matching MRV2
    execute_model. For request-async HLA loads, the async load step restores
    only the checkpoint slot (new_tokens=0); this copy migrates that loaded
    checkpoint into the newly allocated running slot on the promotion step.
    """
    if not scheduled_requests:
        return
    from vllm.v1.kv_cache_interface import MambaSpec

    num_blocks = int(worker_config.num_blocks)
    for gid in _prefix_cacheable_group_ids(worker_config):
        group = worker_config.kv_cache_groups[gid]
        if not group.layer_names:
            continue
        spec = _unwrap_layer_spec(group.kv_cache_spec, group.layer_names[0])
        if (
            not isinstance(spec, MambaSpec)
            or getattr(spec, "mamba_cache_mode", None) != "align"
        ):
            continue
        block_size = int(spec.block_size)
        copy_pairs: list[tuple[int, int]] = []
        for _req_id, start, end, tables, _boundaries in scheduled_requests:
            if start <= 0 or end <= start:
                continue
            prev_idx = (start - 1) // block_size
            new_idx = (end - 1) // block_size
            if prev_idx == new_idx:
                continue
            table = tables[gid]
            if prev_idx >= len(table) or new_idx >= len(table):
                continue
            src_block = int(table[prev_idx])
            dst_block = int(table[new_idx])
            if src_block > 0 and dst_block > 0 and src_block != dst_block:
                copy_pairs.append((src_block, dst_block))
        if not copy_pairs:
            continue
        for layer_name in group.layer_names:
            if layer_name not in views:
                continue
            parts = _unwrap_parts(
                views[layer_name], is_state=True, device_type=device_type
            )
            for tensor in parts:
                if not tensor.numel():
                    continue
                for src_block, dst_block in copy_pairs:
                    src_page = _slice_block_tensor(tensor, num_blocks, src_block)
                    dst_page = _slice_block_tensor(tensor, num_blocks, dst_block)
                    dst_page.copy_(src_page)


def poison_native_kv(views: dict[str, Any], poison_byte: int = 0xA5) -> None:
    """Overwrite every allocated KV buffer with a poison byte before hot load."""
    import torch

    seen = set()
    for view in views.values():
        for tensor in view_components(view):
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr in seen:
                continue
            seen.add(ptr)
            raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
            raw.fill_(poison_byte)


def _unwrap_parts(view, *, is_state: bool, device_type: str) -> tuple:
    parts = view_components(view)
    if (
        len(parts) == 1
        and not is_state
        and parts[0].ndim == 5
        and parts[0].shape[0] == 2
        and (device_type == "npu" or parts[0].shape[1] != 2)
    ):
        return tuple(parts[0].unbind(0))
    return parts


def _group_dcp_size(spec, global_dcp_size: int) -> int:
    if global_dcp_size <= 1:
        return 1
    try:
        from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size

        if hasattr(spec, "dcp_sharded"):
            return max(
                1, resolve_dcp_kv_block_size(spec, global_dcp_size) // spec.block_size
            )
    except ImportError:
        pass
    try:
        from vllm.v1.core.kv_cache_utils import dcp_world_size_for_kv_cache_spec

        return max(1, int(dcp_world_size_for_kv_cache_spec(spec, global_dcp_size)))
    except ImportError:
        return global_dcp_size


def _slice_block_tensor(tensor, num_blocks: int, block_id: int):
    """Index one logical block in a native tensor view."""
    rows_per_block, remainder = divmod(int(tensor.size(0)), int(num_blocks))
    if remainder != 0 or rows_per_block < 1:
        raise AssertionError(
            f"Native tensor leading dim {tensor.size(0)} is not a multiple of "
            f"num_blocks={num_blocks}"
        )
    if not 0 < block_id < num_blocks:
        raise AssertionError(f"Invalid block_id={block_id} for num_blocks={num_blocks}")
    return tensor.narrow(0, block_id * rows_per_block, rows_per_block)


def snapshot_cold_blocks(
    worker_config,
    views: dict[str, Any],
    block_tables: tuple[list[int], ...],
    *,
    device_type: str,
    state_blocks: dict[int, int] | None = None,
) -> dict[tuple[str, int, int], Any]:
    """Snapshot allocated pages of prefix-cacheable groups and State hand-offs."""
    import torch
    from vllm.v1.kv_cache_interface import MambaSpec

    num_blocks = int(worker_config.num_blocks)
    snapshots: dict[tuple[str, int, int], Any] = {}
    for gid in _prefix_cacheable_group_ids(worker_config):
        group = worker_config.kv_cache_groups[gid]
        if not group.layer_names:
            continue
        if gid >= len(block_tables):
            raise AssertionError(f"Missing cold block table for g{gid}")
        unique_blocks = {blk for blk in block_tables[gid] if blk > 0}
        if state_blocks and gid in state_blocks:
            unique_blocks.add(state_blocks[gid])
        for name in group.layer_names:
            spec = _unwrap_layer_spec(group.kv_cache_spec, name)
            if not spec.has_layer_views and name not in views:
                continue
            if name not in views:
                raise AssertionError(f"Missing cold view for g{gid}:{name}")
            parts = _unwrap_parts(
                views[name],
                is_state=isinstance(spec, MambaSpec),
                device_type=device_type,
            )
            for part_idx, tensor in enumerate(parts):
                if not tensor.numel():
                    continue
                rows = int(tensor.size(0)) // num_blocks
                try:
                    view = tensor.view(num_blocks, rows, *tensor.shape[1:])
                except RuntimeError:
                    view = None
                blocks = sorted(unique_blocks)
                if view is None:
                    for blk in blocks:
                        page = _slice_block_tensor(tensor, num_blocks, blk)
                        snapshots[name, part_idx, blk] = page.detach().cpu().clone()
                    continue
                # One gather plus one D2H per chunk instead of one D2H per page.
                for start in range(0, len(blocks), _SNAPSHOT_CHUNK):
                    chunk = blocks[start : start + _SNAPSHOT_CHUNK]
                    index = torch.tensor(chunk, device=tensor.device)
                    host = view.index_select(0, index).detach().cpu()
                    for offset, blk in enumerate(chunk):
                        snapshots[name, part_idx, blk] = host[offset]
    return snapshots


def _page_slices(cold, hot, start, end, span):
    """Keep live views even when a partial tail crosses multiple kernel rows."""
    if start is None or (start == 0 and end == span):
        yield cold, hot
        return
    rows = int(hot.size(0))
    per_row, remainder = divmod(span, rows)
    axis = next((i for i in range(1, hot.ndim) if hot.size(i) == per_row), None)
    if remainder or axis is None:
        # Packed layouts without a token axis require a whole-page comparison.
        yield cold, hot
        return
    for row in range(start // per_row, (end - 1) // per_row + 1):
        lo = max(0, start - row * per_row)
        hi = min(per_row, end - row * per_row)
        yield (
            cold[row].narrow(axis - 1, lo, hi - lo),
            hot[row].narrow(axis - 1, lo, hi - lo),
        )


def _tensor_raw_bytes(tensor) -> bytes:
    """Extract bit-exact raw bytes for any dtype (including BF16 and FP8)."""
    import torch

    flat = tensor.detach().cpu().contiguous().reshape(-1)
    if flat.numel() == 0:
        return b""
    return flat.view(torch.uint8).numpy().tobytes()


def _page_byte_range(page):
    start = int(page.data_ptr())
    elements = 1 + sum(
        (size - 1) * stride for size, stride in zip(page.shape, page.stride())
    )
    return start, start + elements * page.element_size()


def verify_unallocated_kv_is_poisoned(
    worker_config,
    views,
    tables,
    *,
    device_type,
    poison_byte=0xA5,
):
    """Check guard pages outside the hot request's native allocations."""
    from bisect import bisect_left

    from vllm.v1.kv_cache_interface import MambaSpec

    candidates = []
    writable = defaultdict(list)
    num_blocks = worker_config.num_blocks
    for gid, group in enumerate(worker_config.kv_cache_groups):
        allocated = set(tables[gid]) - {0}
        for name in group.layer_names:
            if name not in views:
                continue
            spec = _unwrap_layer_spec(group.kv_cache_spec, name)
            for part in _unwrap_parts(
                views[name],
                is_state=isinstance(spec, MambaSpec),
                device_type=device_type,
            ):
                if not part.numel():
                    continue
                storage = int(part.untyped_storage().data_ptr())
                rows, remainder = divmod(part.size(0), num_blocks)
                if rows < 1 or remainder:
                    raise AssertionError(f"Invalid native KV block axis for {name}")
                for block in range(num_blocks):
                    page = part.narrow(0, block * rows, rows)
                    start, end = _page_byte_range(page)
                    if block in allocated:
                        writable[storage].append((start, end))
                    else:
                        candidates.append((storage, start, end, page, name, block))

    intervals = {}
    for storage, spans in writable.items():
        starts, ends = [], []
        for start, end in sorted(spans):
            if ends and start <= ends[-1]:
                ends[-1] = max(ends[-1], end)
            else:
                starts.append(start)
                ends.append(end)
        intervals[storage] = starts, ends

    checked = 0
    marker = bytes([poison_byte])
    for storage, start, end, page, name, block in candidates:
        starts, ends = intervals.get(storage, ((), ()))
        last = bisect_left(starts, end) - 1
        if last >= 0 and ends[last] > start:
            continue  # This guard aliases a legitimately allocated native page.
        data = _tensor_raw_bytes(page)
        if data.count(marker) != len(data):
            raise AssertionError(
                f"Load wrote outside the hot allocation: {name} block {block}"
            )
        checked += 1
    if not checked:
        raise AssertionError("No unallocated KV guard pages were available")
    return checked


@dataclass(frozen=True)
class _RestoreSlice:
    label: str
    cold: Any
    hot: Any


class HotLoadCheck:
    """Match the planned native slices against individual layer waits."""

    def __init__(self, world_rank, poison_byte, require_cold_write):
        self.rank = world_rank
        self.marker = bytes([poison_byte])
        self.require_cold_write = require_cold_write
        self.layers: dict[str, list[_RestoreSlice]] = defaultdict(list)
        self.checked: set[str] = set()
        self.expected_slices = self.expected_bytes = 0
        self.verified_slices = self.verified_bytes = 0

    def add(self, name, label, cold, hot):
        self.layers[name].append(_RestoreSlice(label, cold, hot))
        self.expected_slices += 1
        self.expected_bytes += cold.numel() * cold.element_size()

    def verify_layer(self, name):
        # Transient layers and aliases without their own transfer have no plan.
        if name not in self.layers or name in self.checked:
            return
        for item in self.layers[name]:
            self.verified_bytes += self._compare(item)
            self.verified_slices += 1
        self.checked.add(name)

    def _compare(self, item):
        expected = _tensor_raw_bytes(item.cold)
        actual = _tensor_raw_bytes(item.hot)
        if self.require_cold_write and expected.count(self.marker) == len(expected):
            raise AssertionError(
                f"[rank {self.rank}] Cold prefill never wrote {item.label}"
            )
        if actual != expected:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                min(len(actual), len(expected)),
            )
            raise AssertionError(
                f"[rank {self.rank}] Restored KV mismatch at {item.label}: "
                f"len={len(actual)}/{len(expected)}, first_diff_byte={first_diff}, "
                f"untouched_poison_bytes={actual.count(self.marker)}/{len(actual)}"
            )
        return len(actual)

    def finish(self) -> tuple[int, int]:
        if (
            self.checked != self.layers.keys()
            or self.verified_slices != self.expected_slices
            or self.verified_bytes != self.expected_bytes
        ):
            raise AssertionError(
                f"[rank {self.rank}] Incomplete hot reload: "
                f"missing_layers={sorted(self.layers.keys() - self.checked)}, "
                f"slices={self.verified_slices}/{self.expected_slices}, "
                f"bytes={self.verified_bytes}/{self.expected_bytes}"
            )
        # A later transfer can overwrite an earlier layer after a successful wait.
        # Keep the end-of-forward check without double-counting the same slices.
        return self.verify_restored()

    def verify_restored(self):
        for items in self.layers.values():
            for item in items:
                self._compare(item)
        return self.expected_slices, self.expected_bytes


def _state_pairs(
    label, spec, cold_table, hot_table, checkpoint, hit_tokens, step_end, required
):
    """Restore both hot State slots from the cold boundary checkpoint."""
    checkpoint_idx = (hit_tokens - 1) // spec.block_size
    running_idx = (step_end - 1) // spec.block_size
    if checkpoint is None:
        if required and spec.mamba_cache_mode == "align":
            raise AssertionError(f"{label}: No native State hand-off at {hit_tokens}")
        if checkpoint_idx >= len(cold_table):
            raise AssertionError(
                f"{label}: Missing cold State at index {checkpoint_idx}"
            )
        checkpoint = cold_table[checkpoint_idx]
    if checkpoint <= 0:
        if required:
            raise AssertionError(f"{label}: Missing cold State checkpoint")
        return

    seen = set()
    for role, idx in (("state_ckpt", checkpoint_idx), ("state_run", running_idx)):
        if idx >= len(hot_table) or hot_table[idx] <= 0:
            if required:
                raise AssertionError(f"{label}: Missing hot {role} at index {idx}")
            continue
        block = hot_table[idx]
        if block not in seen:
            seen.add(block)
            yield checkpoint, block, None, None, role


def _attention_pairs(
    label, spec, cold_table, hot_table, hit_tokens, window, span, group_dcp, num_blocks
):
    """Enumerate logical positions first so a missing table entry cannot hide a hit."""
    start = 0
    if window is not None:
        # Native SWA may free an entire leading page at the window boundary.
        # A speculative re-prefill may also require additional retained tokens.
        retained = window
        if window == getattr(spec, "sliding_window", None):
            retained = getattr(spec, "num_retained_tokens", window)
        start = max(0, hit_tokens - max(window, retained))
        first = start // span
        if (first + 1) * span <= hit_tokens - retained and (
            (first < len(cold_table) and cold_table[first] == 0)
            or (first < len(hot_table) and hot_table[first] == 0)
        ):
            start = (first + 1) * span
    kind = "fa" if window is None else "wa"
    partial = group_dcp == 1 and _safe_tokens_per_state(spec) == 1
    seen_cold, seen_hot = set(), set()
    for idx in range(start // span, (hit_tokens + span - 1) // span):
        for side, table, seen in (
            ("cold", cold_table, seen_cold),
            ("hot", hot_table, seen_hot),
        ):
            block = table[idx] if idx < len(table) else None
            if block is None or not 0 < block < num_blocks:
                raise AssertionError(
                    f"{label}:{kind}_{idx}: Missing or invalid {side} block "
                    f"at index {idx} (block_id={block}, num_blocks={num_blocks})"
                )
            if block in seen:
                raise AssertionError(
                    f"{label}:{kind}_{idx}: Duplicate {side} block {block}"
                )
            seen.add(block)
        lo = max(0, start - idx * span) if partial else None
        hi = min(span, hit_tokens - idx * span) if partial else None
        yield cold_table[idx], hot_table[idx], lo, hi, f"{kind}_{idx}"


def plan_hot_load(
    worker_config,
    cold_block_snapshots: dict[tuple[str, int, int], Any],
    cold_tables: tuple[list[int], ...],
    hot_views: dict[str, Any],
    hot_tables: tuple[list[int], ...],
    hit_tokens: int,
    *,
    hot_load_step_end: int,
    dcp_size: int,
    device_type: str,
    world_rank: int,
    poison_byte: int = 0xA5,
    compress_ratios: list[int] | tuple[int, ...] | None = None,
    require_state_targets: bool = False,
    cold_state_blocks: dict[int, int] | None = None,
    draft_layer_names: frozenset[str] = frozenset(),
    draft: bool = False,
    layer_windows: dict[str, int | None] | None = None,
) -> HotLoadCheck:
    """Build live tensor views without reading hot bytes before the layer wait."""
    from vllm.v1.kv_cache_interface import MambaSpec

    plan = HotLoadCheck(world_rank, poison_byte, require_state_targets)
    cold_parts = defaultdict(set)
    for name, part_idx, _ in cold_block_snapshots:
        cold_parts[name].add(part_idx)
    num_blocks = int(worker_config.num_blocks)
    for gid in _prefix_cacheable_group_ids(worker_config):
        group = worker_config.kv_cache_groups[gid]
        for name in group.layer_names:
            if (name in draft_layer_names) != draft:
                continue
            spec = _unwrap_layer_spec(group.kv_cache_spec, name)
            if not spec.has_layer_views and name not in hot_views:
                continue
            label = f"g{gid}:{name}"
            context = f"[rank {world_rank}] {label}"
            is_state = isinstance(spec, MambaSpec)
            group_dcp = 1 if is_state else _group_dcp_size(spec, dcp_size)
            span = int(spec.block_size) * group_dcp
            if gid >= len(cold_tables) or gid >= len(hot_tables):
                raise AssertionError(f"{context}: Missing native block table")
            if is_state:
                pairs = _state_pairs(
                    context,
                    spec,
                    cold_tables[gid],
                    hot_tables[gid],
                    (cold_state_blocks or {}).get(gid),
                    hit_tokens,
                    hot_load_step_end,
                    require_state_targets,
                )
            else:
                # Merging can copy a window onto full-attention peers. Only the
                # window comes from before grouping. Use the allocated geometry.
                window = (layer_windows or {}).get(
                    name, getattr(spec, "sliding_window", None)
                )
                if window is not None:
                    window = _effective_sliding_window(name, window, compress_ratios)
                    if window <= 0:
                        continue
                pairs = _attention_pairs(
                    context,
                    spec,
                    cold_tables[gid],
                    hot_tables[gid],
                    hit_tokens,
                    window,
                    span,
                    group_dcp,
                    num_blocks,
                )
            if name not in hot_views:
                raise AssertionError(f"{context}: Missing native KV view")
            parts = _unwrap_parts(
                hot_views[name], is_state=is_state, device_type=device_type
            )
            live_parts = {i: part for i, part in enumerate(parts) if part.numel()}
            if not live_parts:
                raise AssertionError(f"{context}: Empty native KV view")
            if cold_parts[name] - live_parts.keys():
                raise AssertionError(f"{context}: Missing hot KV component")
            for c_blk, h_blk, lo, hi, slot in pairs:
                for part_idx, tensor in live_parts.items():
                    location = f"{label}:p{part_idx}:{slot} (cold_blk={c_blk}, hot_blk={h_blk})"
                    cold = cold_block_snapshots.get((name, part_idx, c_blk))
                    if cold is None:
                        raise AssertionError(
                            f"[rank {world_rank}] Missing cold snapshot for {location}"
                        )
                    hot = _slice_block_tensor(tensor, num_blocks, h_blk)
                    if hot.shape != cold.shape or hot.dtype != cold.dtype:
                        raise AssertionError(
                            f"[rank {world_rank}] KV shape or dtype changed at {location}"
                        )
                    for expected, actual in _page_slices(cold, hot, lo, hi, span):
                        plan.add(name, location, expected, actual)

    # Draft stages may have only transient or shared KV.
    if not draft and not plan.expected_bytes:
        raise AssertionError(f"[rank {world_rank}] No native KV slices to verify")
    return plan


def verify_cold_vs_hot(*args, **kwargs) -> tuple[int, int]:
    """Check an already loaded set of views outside the worker's forward loop."""
    return plan_hot_load(*args, **kwargs).verify_restored()
