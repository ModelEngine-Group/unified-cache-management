# SPDX-License-Identifier: MIT
"""MultiprocExecutor worker for metadata-only models and real KV tensors."""

from __future__ import annotations

import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import set_current_vllm_config
from vllm.v1.outputs import make_empty_encoder_model_runner_output
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from . import native_cache, verifier
from .parallel import init_groups, inspect_local_coords, worker_handshake
from .run import _find_ucm_connector, worker_options


@dataclass
class _WorkerKVRuntime:
    """Engine-native worker KV connector wrapper and Mamba pre-copy state."""

    worker: Any
    runner_kv: Any
    copy_mamba_after_load: bool
    pending_mamba_copy: list[Any]


def _register_connector_staging_buffers(buffers, worker) -> None:
    """Register live connector-owned staging buffers (e.g. HLA PLE pack buffer)."""
    candidates = (
        list(worker.sub_connectors) if hasattr(worker, "sub_connectors") else [worker]
    )
    for candidate in candidates:
        inner = getattr(candidate, "connector", candidate)
        layout = getattr(inner, "kv_cache_layout", None)
        if layout is None or not hasattr(layout, "_ple_stage"):
            continue

        def _ple_stage_ranges(bound_layout=layout) -> list[tuple[int, int]]:
            stage = getattr(bound_layout, "_ple_stage", None)
            if stage is None or not stage.numel():
                return []
            return [(int(stage.data_ptr()), int(stage.numel() * stage.element_size()))]

        buffers.register_dynamic_provider(_ple_stage_ranges)


def _build_worker_kv_runtime(
    engine,
    worker_config,
    views: dict,
    *,
    connector_version: str,
    kv_device,
    buffers,
) -> _WorkerKVRuntime:
    """Create the worker connector and wrap it with MRV2's real KVConnector."""
    from .verifier import apply_mamba_align_precopy
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.worker.gpu.kv_connector import get_kv_connector

    worker = get_kv_transfer_group()
    if connector_version == "v2" and kv_device.type == "cpu":
        _find_ucm_connector(worker).connector_worker._device = None

    runner_kv = get_kv_connector(engine, views)
    if buffers is not None:
        _register_connector_staging_buffers(buffers, worker)

    pending_mamba_copy: list[Any] = []
    copy_mamba_after_load = False
    if engine.device_config.device_type == "npu":
        from vllm_ascend.worker.v2.kv_connector import (
            MambaCopyKVConnector,
            needs_mamba_state_copy_after_load,
        )

        if needs_mamba_state_copy_after_load(worker):
            copy_mamba_after_load = True

            def _copy_mamba_state() -> None:
                if not pending_mamba_copy:
                    return
                requests = pending_mamba_copy.pop()
                apply_mamba_align_precopy(
                    worker_config,
                    views,
                    requests,
                    device_type=engine.device_config.device_type,
                )

            runner_kv = MambaCopyKVConnector(runner_kv, _copy_mamba_state)

    return _WorkerKVRuntime(
        worker=worker,
        runner_kv=runner_kv,
        copy_mamba_after_load=copy_mamba_after_load,
        pending_mamba_copy=pending_mamba_copy,
    )


def _forward_layers(names, native_v1):
    if not native_v1:
        return [(name,) for name in names]
    # A model layer may publish paired cache views (e.g. attention + indexer).
    # Both receive their new data before any save hook for that layer runs.
    layers = {}
    for name in names:
        match = re.search(r"(?:^|\.)layers\.(\d+)(?=\.|$)", name)
        layer_idx = int(match[1]) if match else -1
        prefix = name[: match.end()] if match else name
        layers.setdefault((layer_idx, prefix), []).append(name)
    return [layers[key] for key in sorted(layers)]


class ModelCheckWorker(WorkerBase):
    """Keep EngineCore's worker protocol, replacing only model compute."""

    def __init__(self, vllm_config, local_rank, rank, **kwargs):
        self.args = worker_options()
        self.cleanup = ExitStack()
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(local_rank))
        if vllm_config.device_config.device_type == "npu":
            native_cache.install_ascend_worker(vllm_config)
        super().__init__(vllm_config, local_rank, rank, **kwargs)
        self.native_v1 = self.args.connector == "v1"
        self.backing = None
        self.pending_step = None

    def init_device(self):
        self.device = torch.device("cpu")
        if self.args.platform in ("ascend", "cuda"):
            accelerator = torch.device(self.device_config.device_type, self.local_rank)
            self.current_platform.set_device(accelerator)
            if self.args.kv_device == "npu":
                self.device = accelerator
        init_groups(
            self.vllm_config,
            self.rank,
            self.local_rank,
            self.distributed_init_method,
            self.cleanup,
        )
        self.coords = inspect_local_coords(self.args)

    def load_model(self, **kwargs):
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

        self.cleanup.enter_context(set_current_vllm_config(self.vllm_config))
        register_all_kvcache_specs(self.vllm_config)
        self.model = native_cache.make_model(
            self.vllm_config, allow_kpool_host_stub=self.device.type == "cpu"
        )

    def get_model(self):
        return self.model

    def get_kv_cache_spec(self):
        # WorkerProc has already run the platform's block-size alignment hook.
        if self.rank == 0:
            print(
                f"[rank 0] KV alignment: {self.current_platform.update_block_size_for_backend.__module__}, "
                f"block_size={self.cache_config.block_size}, mamba_block_size={self.cache_config.mamba_block_size}",
                flush=True,
            )
        specs, self.head_partitions, self.draft_names = native_cache.collect_specs(
            self.vllm_config, self.model, self.args.connector
        )
        return specs

    def set_workload(self, tokens, batch):
        native_cache.set_workload(self.vllm_config, tokens, batch)

    def initialize_from_config(self, config):
        from vllm.distributed.kv_transfer.kv_transfer_state import (
            ensure_kv_transfer_initialized,
            ensure_kv_transfer_shutdown,
        )
        from vllm.v1.worker.gpu import attn_utils

        self.config = config
        self.cache_config.num_gpu_blocks = config.num_blocks
        self.cache_config.hash_block_size = config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = config.cache_hit_alignment_tokens
        buffers = None
        if self.device.type == "cpu":
            from .mock_store import BufferRegistry, open_mock_store

            buffers = BufferRegistry()
            self.backing = open_mock_store(self.args, self.cleanup, self.rank, buffers)
        ensure_kv_transfer_initialized(self.vllm_config, config)
        self.cleanup.callback(ensure_kv_transfer_shutdown)
        self.views = native_cache.allocate_views(self.vllm_config, config, self.device)
        if buffers is not None:
            verifier.register_kv_buffers(self.views, buffers)
        for name, target in attn_utils.get_shared_kv_cache_layers(
            self.vllm_config
        ).items():
            if target in self.head_partitions:
                self.head_partitions[name] = self.head_partitions[target]

        self.runtime = _build_worker_kv_runtime(
            self.vllm_config,
            config,
            self.views,
            connector_version=self.args.connector,
            kv_device=self.device,
            buffers=buffers,
        )
        if self.device.type == "npu":
            from ucm.store.pipeline.connector import UcmPipelineStore

            inner = _find_ucm_connector(self.runtime.worker).connector
            if not isinstance(inner.store, UcmPipelineStore):
                raise RuntimeError("NPU mode requires a real UcmPipelineStore")
            pipeline = inner.connector_configs[0]["ucm_connector_config"][
                "store_pipeline"
            ]
            if pipeline not in ("Cache", "Cache|Posix") or not inner.enable_event_sync:
                raise RuntimeError(
                    "NPU mode requires Cache or Cache|Posix with device events"
                )
            if self.args.pp > 1 and pipeline != "Cache|Posix":
                raise RuntimeError("NPU PP requires Cache|Posix")
            if inner.device_id != self.local_rank:
                raise RuntimeError(
                    f"Unexpected Store device {inner.device_id} for {self.device}"
                )
            print(
                f"[rank {self.rank}] KV={self.device}, groups=gloo, Store=UcmPipelineStore({pipeline})",
                flush=True,
            )
        self.prefill = None
        if self.native_v1:
            self.prefill = verifier.NativePrefill(
                self.views, config, self.coords, self.vllm_config, self.head_partitions
            )
        self.cold_snapshots = None
        self.state_blocks = {}
        self.checked = set()
        self.verified_bytes = self.verified_slices = self.guards = 0

    def compile_or_warm_up_model(self):
        return CompilationTimes(0.0, 0.0)

    def get_kv_connector_handshake_metadata(self):
        return worker_handshake(self.runtime.worker, self.coords, self.args)

    def connector_chunk_size(self):
        connector = _find_ucm_connector(self.runtime.worker)
        return int(connector.connector_worker.layout.spec.chunk_size)

    def begin_phase(self, phase, expected_hit):
        self.phase = phase
        self.expected_hit = expected_hit
        if phase == "cold" and not self.native_v1:
            verifier.fill_native_kv(self.views, self.config, self.coords)
        elif phase in ("cold", "hot"):
            verifier.poison_native_kv(self.views)
            # A Store copy stream must never race the initial poison fill.
            if self.device.type == "npu":
                torch.npu.synchronize(self.device)

    def pending_blocks(self, tables, load):
        if load:
            sources = self.backing.pending_load_targets
            label = "async Load targets"
        else:
            sources = self.backing.pending_dump_sources
            label = "Dump sources"
        return self.prefill.pending_source_blocks(sources.values(), tables, label=label)

    def _snapshot(self, requests):
        if self.cold_snapshots is not None:
            return
        for _, _, end, tables, boundaries in requests:
            for gid, block, boundary in boundaries:
                if boundary == self.expected_hit:
                    self.state_blocks[gid] = block
            if end >= self.expected_hit:
                self.cold_tables = tables
                self.cold_snapshots = verifier.snapshot_cold_blocks(
                    self.config,
                    self.views,
                    tables,
                    device_type=self.device_config.device_type,
                    state_blocks=self.state_blocks,
                )
                return

    def _verify(self, tables, end, draft):
        if draft in self.checked:
            return
        slices, size = verifier.verify_cold_vs_hot(
            self.config,
            self.cold_snapshots,
            self.cold_tables,
            self.views,
            tables,
            self.expected_hit,
            hot_load_step_end=end,
            dcp_size=self.args.dcp,
            device_type=self.device_config.device_type,
            world_rank=self.rank,
            poison_byte=0xA5,
            compress_ratios=getattr(
                self.model_config.hf_text_config, "compress_ratios", None
            ),
            require_state_targets=self.native_v1,
            cold_state_blocks=self.state_blocks,
            draft_layer_names=self.draft_names,
            draft=draft,
        )
        self.verified_slices += slices
        self.verified_bytes += size
        if self.args.verify_load_guards:
            self.guards = verifier.verify_unallocated_kv_is_poisoned(
                self.config,
                self.views,
                tables,
                device_type=self.device_config.device_type,
            )
        self.checked.add(draft)

    def _run_layers(self, output, *, draft):
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        connector = get_kv_transfer_group()
        requests = output.model_check_requests
        names = [name for name in self.views if (name in self.draft_names) == draft]
        for group in _forward_layers(names, self.native_v1):
            for name in group:
                connector.wait_for_layer_load(name)
                if self.prefill is not None and self.phase != "hot":
                    self.prefill.write_layer(name, requests)
            for name in group:
                connector.save_kv_layer(name, self.views[name], None)
        if self.phase == "hot":
            for req_id, start, end, tables, _ in requests:
                if req_id.startswith("hot-") and start == self.expected_hit:
                    self._verify(tables, end, draft)

    def execute_model(self, scheduler_output):
        from vllm.forward_context import set_forward_context

        if self.pending_step is not None:
            raise RuntimeError("Missing sample_tokens for the previous prefill step")
        runner = self.runtime.runner_kv
        tokens = scheduler_output.total_num_scheduled_tokens
        # Ascend MRV2 also drains preempted saves before State preprocessing.
        # The common pre_forward hook handles preemptions on both platforms.
        if self.device_config.device_type == "npu":
            self.runtime.worker.handle_preemptions(
                scheduler_output.kv_connector_metadata
            )
        if not tokens:
            return runner.no_forward(scheduler_output)

        requests = scheduler_output.model_check_requests
        if self.runtime.copy_mamba_after_load:
            self.runtime.pending_mamba_copy[:] = [requests]
        else:
            verifier.apply_mamba_align_precopy(
                self.config,
                self.views,
                requests,
                device_type=self.device_config.device_type,
            )
        with set_forward_context(None, self.vllm_config, num_tokens=tokens):
            runner.pre_forward(scheduler_output)
            self._run_layers(scheduler_output, draft=False)
        runner.finish_forward()
        self.pending_step = scheduler_output
        return None

    def sample_tokens(self, grammar_output):
        from vllm.forward_context import set_forward_context

        output = self.pending_step
        if output is None:
            # Let the executor propagate the original execute_model exception.
            return None
        self.pending_step = None
        runner = self.runtime.runner_kv
        result = make_empty_encoder_model_runner_output(output)
        result.kv_connector_output = runner.post_forward(
            set(output.finished_req_ids), defer_finalize=bool(self.draft_names)
        )
        if self.draft_names:
            with set_forward_context(
                None, self.vllm_config, num_tokens=output.total_num_scheduled_tokens
            ):
                self._run_layers(output, draft=True)
            runner.finalize_step()
        if self.phase == "cold":
            self._snapshot(output.model_check_requests)
        return result

    def take_draft_token_ids(self):
        # Prefill only. No sampled tokens or accepted drafts.
        return None

    def phase_result(self):
        if self.backing is not None:
            if self.backing.io_errors:
                raise self.backing.io_errors[0]
            if self.backing.pending_dumps or self.backing.pending_loads:
                raise AssertionError(f"Outstanding mock IO on worker {self.rank}")
        if self.cold_snapshots is None:
            raise AssertionError(f"No cold snapshot on worker {self.rank}")
        if self.phase == "hot":
            expected = {False, True} if self.draft_names else {False}
            if self.checked != expected:
                raise AssertionError(
                    f"Incomplete hot reload checks on worker {self.rank}"
                )
        return dict(
            rank=self.rank,
            dcp_rank=self.coords.dcp_rank,
            state_checkpoint=bool(self.state_blocks),
            verified_slices=self.verified_slices,
            verified_bytes=self.verified_bytes,
            guard_pages=self.guards,
        )

    def shutdown(self):
        self.cleanup.close()
