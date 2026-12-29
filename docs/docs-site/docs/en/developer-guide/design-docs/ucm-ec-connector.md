# UCM EC Connector Design

**Overview**: UCM EC Connector (`UCMECConnector`) persists variable-length 2-D `[N, D]` encoder output tensors from vLLM's multimodal Encoder Cache (EC) into UCM tiered storage (shared-memory hot tier + local/shared filesystem cold tier) using **fixed-byte chunks**. Across requests within an instance or across disaggregated EPD engines, identical media items hit external EC cache and skip vision/audio encoder recomputation.

For deployment and usage instructions, see [Multimodal Encoder Cache Reuse](../../user-guide/features/ec-connector.md).

---

## 1. Goals and Design Principles

1. **Clean Role Separation**: `UCMECConnector` is a thin role-routed facade over `ECConnectorBase`. Control plane (`ECScheduler` / `EPDPolicy`), data plane (`ECWorker`), storage adaptation (`UCMStoreV1Adapter`), and observability (`ECMetricsRecorder`) evolve independently.
2. **Decouple Store Geometry from Tensor Width `D` (Fixed-Byte Chunking)**: The underlying Store only manages a fixed chunk byte size `chunk_bytes` (default `512 KiB`) with no fixed hidden dimension `D`. One Store instance natively supports:
   - **Heterogeneous modality widths** (`image`, `video`, and `audio` with different widths in the same request);
   - **Multimodal video pruning** (e.g., EVS and VidCom2, including wider outputs with appended M-RoPE position channels);
   - **Zero permanent HBM padding on Load**: destination tensors are allocated at exact shape `[N, D]`; full chunks DMA directly into the destination tensor, and only a partial tail chunk stages through a temporary `uint8` buffer.
3. **Manifest-Free Deterministic Addressing**: Chunk keys are derived deterministically from the model/pruning hash namespace plus `(width, dtype, ("bytes", chunk_bytes), identifier, num_embeds, chunk_index)`, so Scheduler and Worker independently compute identical keys without an external manifest service.
4. **Request-Level Fault Isolation First**: Scheduler-side row/width conflicts, feature truncation, missing widths under pruning, and EPD visibility timeouts/lookup errors fail gracefully at the **request level** via `take_unavailable_requests()` without taking down healthy requests or the engine.
5. **Clean Evolution Path to StoreV2**: All Store I/O is isolated inside `store_adapter.py` without premature V1/V2 runtime polymorphism. When StoreV1 sunsets, `UCMStoreV1Adapter` can be replaced in place with a StoreV2 implementation enabling sub-block exact DMA and symmetric window lifecycle hooks (Section 8).

---

## 2. Modular Architecture and Role Boundaries

### 2.1 Package Layout and Responsibilities

```mermaid
flowchart LR
    VLLM_S["vLLM Scheduler"] --> Facade_S["UCMECConnector (SCHEDULER)"]
    Facade_S --> Sched["ECScheduler + EPDPolicy"]
    Sched --> Store_S["UCMStoreV1Adapter (Scheduler)"]
    Sched --> Met_S["ECMetricsRecorder"]

    VLLM_W["vLLM Worker / ModelRunner"] --> Facade_W["UCMECConnector (WORKER)"]
    Facade_W --> Work["ECWorker"]
    Work --> Store_W["UCMStoreV1Adapter (Worker)"]
    Work --> Met_W["ECMetricsRecorder"]

    Facade_S -. "UCMECConnectorMetadata (loads / save_identifiers)" .-> Facade_W
    Facade_W -. "UCMECWorkerMetadata (failed_load_ids / failed_save_ids)" .-> Facade_S
    Store_S --> UCM["UCM StoreV1 (Cache | Posix)"]
    Store_W --> UCM
```

| File | Responsibility |
| --- | --- |
| `ucm/integration/vllm/ucm_ec_connector.py` | Thin `ECConnectorBase` facade: loads config, initializes metrics, builds `UCMStoreV1Adapter`, and delegates by `role` to `ECScheduler` or `ECWorker` |
| `ucm/integration/vllm/ec/common.py` | Immutable config `UCMECConfig`, Store layout `EncoderCacheLayout`, data types (`ECTensorInfo`, `ECLoadSpec`, `UCMECConnectorMetadata`, `UCMECWorkerMetadata`, `PendingSaveHandle`), pruning & hash namespace builders, and exceptions |
| `ucm/integration/vllm/ec/store_adapter.py` | `create_ucm_ec_store` factory and `UCMStoreV1Adapter`: fixed-byte chunk geometry, chunk key generation, single/batched lookups, prefetch, Load/Save DMA, and event fencing |
| `ucm/integration/vllm/ec/scheduler.py` | `ECScheduler` and `EPDPolicy`: 4-level width resolution, streaming incremental registration & ref-counting, KV/HBM/UCM hit accounting, EPD visibility polling & local fallback, `request_finished()` width propagation, and four-way request summary logs |
| `ucm/integration/vllm/ec/worker.py` | `ECWorker`: batched load execution, cross-mode single-step save deduplication, end-of-step async save draining, and failure receipt reporting |
| `ucm/integration/vllm/ec/metrics.py` | `ECMetricsRecorder`, `UCMECConnectorStats`, `UCMECPromMetrics`, and Store-metrics ownership arbitration when coexisting with UCM KV Connector |
| `ucm/integration/vllm/ec/__init__.py` | Internal package re-exports |

### 2.2 Roles and Gating Matrix

| Dimension | Values & Source | Purpose |
| --- | --- | --- |
| `role` | `SCHEDULER` / `WORKER` (from vLLM) | Scheduler skips device/transfer initialization (`device_id=-1`); Worker resolves its torch device and transfer device (CUDA / NPU) |
| `is_producer` / `is_consumer` | Derived from `ec_transfer_config.ec_role` (`ec_producer` / `ec_consumer` / `ec_both`) | Producer runs save paths and EPD `request_finished()` metadata/width publishing; Consumer runs lookup, EPD admission, and load paths |
| `is_save_rank` | Worker-only: `pp_first && tp_rank==0 && pcp_rank==0` | Single writer rank per DP domain executing `dump_data` to prevent redundant writes across TP/PCP ranks; all participating ranks execute `load_data` |
| `gc_owner` | `role == SCHEDULER && dp_rank == 0` | Sole owner of `posix_gc_enable=True` to avoid multi-process Posix GC races |

---

## 3. Configuration and Core Data Structures

### 3.1 Configuration Model (`UCMECConfig` and `EncoderCacheLayout`)

Configuration is loaded from `ec_connector_extra_config.UCM_CONFIG_FILE` via `Config.load_ec_config()` (reading the top-level `ucm_ec_connector` section) and validated into an immutable `UCMECConfig` by `UCMECConfig.from_vllm_config()`.

```yaml
ucm_ec_connector:
  ucm_connector_name: "UcmPipelineStore"
  ucm_connector_config:
    store_pipeline: "Cache|Posix"
    storage_backends: "/mnt/test"
    posix_capacity_gb: 10240
    posix_io_engine: "psync"
    posix_data_trans_concurrency: 128
    cache_rank_capacity_gb: 3
  encoder_cache_config:
    chunk_bytes_kb: 512
    enable_epd_disaggregate: false
    epd_timeout_ms: 30000
    enable_event_sync: true
    # Optional:
    # cache_namespace: "qwen3-vl-prod"
    # encoder_cache_hidden_dim: 3588            # or per-modality map: {image: 3584, video: 3589}
  # Optional (also accepted under encoder_cache_config):
  # enable_metrics: true
  # metrics_config_path: "/path/to/metrics_configs.yaml"
```

| Field | Required | Default | Description & Validation |
| --- | --- | --- | --- |
| `ucm_connector_name` | Yes | — | Store connector name passed to `UcmConnectorFactoryV1`, typically `UcmPipelineStore` |
| `ucm_connector_config.store_pipeline` | No | `""` | Typically `Cache\|Posix`; controls GC block-size derivation (`YuanRong\|Posix` uses persisted raw size) |
| `ucm_connector_config.storage_backends` | No | — | Colon-separated directory string, split into a list before Store creation |
| `ucm_connector_config.use_gdr` | No | Forced `False` | EC does not pre-register GPU buffers; user setting logs a warning and is ignored |
| `encoder_cache_config.chunk_bytes_kb` | No | `512` | Store-level fixed chunk size in KiB (positive int, bool rejected). `chunk_bytes = chunk_bytes_kb × 1024`; non-4 KiB multiples log a warning (Posix `O_DIRECT` still aligns physical block size to 4096 B) |
| `encoder_cache_config.encoder_cache_hidden_dim` | No | `None` | Scheduler Level 3 fallback width: positive int or non-empty `{modality: int}` dict, stored on `UCMECConfig.configured_hidden_dim` / `configured_hidden_dims` (decoupled from Store layout) |
| `encoder_cache_config.cache_namespace` | No | Auto-derived | Explicitly overrides the model-identity hash source (for cross-path sharing or shared-backend isolation); still salted with `deepstack_visual_indexes` and pruning spec |
| `encoder_cache_config.enable_epd_disaggregate` | No | `False` | Bool; enables EPD disaggregation (E=`ec_producer`, PD=`ec_consumer`) |
| `encoder_cache_config.epd_timeout_ms` | No | `30000` | Positive int; EPD Consumer visibility wait deadline measured from first Store miss |
| `encoder_cache_config.enable_event_sync` | No | `True` | Bool; whether loads synchronize via device event handles (falls back to `synchronize()` when `False` or event recording returns `0`) |
| `enable_metrics` / `metrics_config_path` / `metrics_config` | No | `enable_metrics: true` | Metrics toggle and custom config, accepted under `ucm_ec_connector` or `encoder_cache_config` |

> `unique_id` is not user-configurable; it is always generated via cross-process handshake (`_worker_generate_unique_id` / `_scheduler_read_unique_id` with prefix `ucm_ec`) as `{uid}.ec.dp{dp_rank}`, isolating EC from KV Connector (prefix `ucm_`), other DP ranks, and other EPD engines.

### 3.2 Core Data Objects and State Containers

| Type | Definition | Scope | Purpose |
| --- | --- | --- | --- |
| `EncoderCacheLayout` | `frozen dataclass: dtype: torch.dtype, chunk_bytes: int` | Both | Pure Store-level fixed-byte chunk geometry; carries no width/hidden_dim |
| `ECTensorInfo` | `frozen dataclass: num_embeds, width, payload_bytes, num_chunks, num_full_chunks, tail_bytes` | Both | Byte and chunk slicing plan for one `[N, D]` tensor, computed once by `UCMStoreV1Adapter._build_tensor_info()` |
| `ECLoadSpec` | `frozen dataclass: tensor_info: ECTensorInfo, chunk_ids: tuple[bytes, ...]` | Scheduler → Worker | Unified per-item descriptor: Scheduler reuses one object for consistency checks, lookups, metrics, and `pending_loads`; Worker `load_items()` reads `spec.tensor_info` directly without recomputation |
| `UCMECConnectorMetadata` | `loads: dict[str, ECLoadSpec], save_identifiers: tuple[str, ...]` | Scheduler → Worker | Dispatched per step with `SchedulerOutput`; `save_identifiers` is populated for EPD producers |
| `UCMECWorkerMetadata` | `failed_load_ids: set[str], failed_save_ids: set[str]` | Worker → Scheduler | Implements `aggregate()` via set union across TP/PCP ranks; returns `None` on error-free steps to avoid unnecessary IPC overhead |
| `PendingSaveHandle` | `identifier, task, pinned_tensors, event_handle, num_chunks, payload_bytes, submitted_at` | Worker | Pins source tensor and optional tail buffer alive until async DMA `wait()` finishes, preventing UAF/IMA |

**In-process state containers**:

- **Scheduler (`ECScheduler` / `EPDPolicy`)**:
  - `_req_records: dict[str, _RequestRecord]`: tracks `processed_feature_count`, `feature_identifiers`, `item_specs`, and four-way hit accounting (`kv_prefix_covered_ids`, `hbm_hit_ids`, `hit_identifiers`, `computed_identifiers`);
  - `_active_items: dict[str, _SharedItemEntry]`: cross-request shared `ECLoadSpec` with `ref_count`, evicted immediately when `ref_count` hits zero;
  - `_step_verified_hits` / `_pending_loads`: single-step state cleared at the end of `build_connector_meta()`;
  - `_pending_unavailable` / `_failed_reqs`: request IDs failed by layout conflict or EPD timeout/error, drained by vLLM via `take_unavailable_requests()`;
  - `_encoder_cache_query`: bound via `bind_encoder_cache_query()` to `EncoderCacheManager.get_cached_num_encoder_embeds` for live HBM residency queries (no shadow `_local_encoder_ids` set);
  - `EPDPolicy._req_states`: per-request `local_fallback_inputs`, `wait_started_at`, and `next_lookup_at`.
- **Worker (`ECWorker`)**:
  - `_pending_saves: list[PendingSaveHandle]`: in-flight async saves drained on `get_finished()`, `reset()`, and `shutdown()`;
  - `_step_saved_ids: set[str]`: identifiers successfully submitted in the current step, providing single-step dedup across **all producer modes**;
  - `_worker_meta: UCMECWorkerMetadata`: step failure accumulator drained and reset by `build_connector_worker_meta()`.

---

## 4. Core Algorithms

### 4.1 Four-Level Scheduler Width Resolution (`_resolve_item_width`)

With heterogeneous modalities and video pruning, one engine instance no longer implies a single global width `D`. During incremental request registration (`_register_request()`), `ECScheduler` resolves each new feature's width via pure in-memory lookups (no device forward, executed at most once per new feature):

| Level | Condition | Source | Typical Scenario |
| --- | --- | --- | --- |
| **Level 1** | Only when `self._epd is not None and self._is_consumer` | `request.ec_transfer_params[identifier]["encoder_output_width"]` | EPD Consumer receiving per-item widths propagated by E in `request_finished()`; zero-config for pruning & heterogeneous modalities |
| **Level 2** | `ec_transfer_config.mm_encoder_output_widths[modality]` present | Startup measured per-modality widths on Producer | Single-instance `ec_both` and EPD Producer; zero-config |
| **Level 3** | `encoder_cache_hidden_dim` configured | `config.configured_hidden_dims.get(modality, config.configured_hidden_dim)` | Explicit fallback for standalone `ec_consumer` with pruning or custom models |
| **Level 4** | Only when `config.pruning_spec is None` | Static model rule: `out_hidden_size × (1 + len(deepstack_visual_indexes))` (only when `deepstack_visual_indexes` is non-empty), else `model_config.get_inputs_embeds_size()`, cached in `_fallback_model_width` | Zero-config fallback for non-pruning deployments |

**When pruning is enabled and Levels 1–3 yield no width**:
- For an **EPD Consumer whose feature carries raw encoder inputs** (e.g., raw fallback request bypassing E): return `None`, skip inserting into `item_specs`, and trigger local fallback inside `EPDPolicy.ensure_available()`;
- Otherwise raise `EncoderCacheLayoutError`, caught by `on_new_request()` / `ensure_cache_available()` to fail only that single request via `take_unavailable_requests()`.

### 4.2 Hash Namespace and Fixed-Byte Chunk Key Encoding

```text
# 1. Connector-level hash meta (seeds RequestHasher)
namespace_source = str(cache_namespace)                               # when explicitly set
                 | (model, revision, code_revision, tokenizer_revision,
                    hf_config._commit_hash, tuple(architectures),
                    _hash_multimodal_config(multimodal_config))       # auto-derived

parts = ("ucm:ec:v2", namespace_source, deepstack_indexes)
if pruning_spec is not None:                                          # (method, rate)
    parts = (*parts, pruning_spec)
meta  = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

# 2. Per-item Fixed-Byte Chunk IDs
payload_bytes = num_embeds * width * dtype.itemsize
num_chunks    = ceil(payload_bytes / chunk_bytes)
chunk_id[i]   = hasher((width, str(dtype), ("bytes", chunk_bytes),
                        identifier, num_embeds, i))                   # i in [0, num_chunks)
```

Key isolation guarantees:
- **E / PD `MultiModalConfig` parity**: `_hash_multimodal_config()` prefers vLLM's `hash_config(mm_config)` (based on `compile_factors()`, ignoring role-only fields such as `mm_encoder_only`, `allow_missing_mm_embeddings`, and `mm_shm_cache_buffer_name`) so E and PD derive identical seeds;
- **Pruning semantic salt**: because `MultiModalConfig.compile_factors()` omits `video_pruning_method` / `video_pruning_rate`, `get_video_pruning_spec()` appends `(method, rate)` when pruning is enabled while preserving the exact 3-element `ucm:ec:v2` seed when pruning is disabled;
- **Layout & shape isolation**: `width`, `dtype`, `("bytes", chunk_bytes)`, and `num_embeds` all enter every chunk key, isolating incompatible widths, dtypes, chunk sizes, and legacy fixed-row caches while remaining independent of KV topology (TP/DP/PCP rank, speculative decoding, KV sparsity).

### 4.3 Fixed-Byte Chunking, Address Arithmetic, and Zero Permanent HBM Padding

For any contiguous 2-D tensor `[N, D]` (`itemsize = dtype.itemsize`), `_build_tensor_info()` computes `ECTensorInfo` once:

```text
payload_bytes               = N * D * itemsize
num_full_chunks, tail_bytes = divmod(payload_bytes, chunk_bytes)
num_chunks                  = num_full_chunks + (1 if tail_bytes else 0)
```

- **Device address matrix `_chunk_addresses(base_ptr, num_chunks, tail_ptr)`**:
  Builds a C-contiguous `(num_chunks, 1)` `np.uint64` array (unsigned 64-bit prevents overflow for pointers above `2^63`):
  - The first `num_full_chunks` entries point to `base_ptr + i * chunk_bytes` (**zero-copy** directly into the tensor);
  - If `tail_ptr is not None`, the last entry `addrs[-1, 0]` is replaced with `tail_ptr` (for sub-chunk tensors where `num_chunks == 1`, the sole entry points to `tail_ptr`, never reading/writing past the tensor's allocation).
- **Save path (`submit_save`)**:
  1. Validates non-empty contiguous 2-D tensor matching `layout.dtype`;
  2. When `tail_bytes > 0`, allocates a zero-initialized `chunk_bytes` `uint8` buffer `tail` on `tensor.device` and copies `tensor.reshape(-1).view(torch.uint8)[num_full_chunks * chunk_bytes :]` into `tail[:tail_bytes]`, keeping `[tail_bytes:]` zero-padded;
  3. Calls `get_event_handle()` after the tail copy so the Store DMA waits for compute and tail staging, then submits `store.dump_data(..., prerequisite_handle=event_handle)`;
  4. Stores `(tensor,)` or `(tensor, tail)` in `PendingSaveHandle.pinned_tensors` until `wait()` completes.
- **Load path (`load_items`)**:
  1. Skips items already present in `encoder_cache`; reads `spec.tensor_info` directly and validates `num_embeds > 0`, `width > 0`, and `len(spec.chunk_ids) == num_chunks`;
  2. Allocates the **exact-sized** destination `out = torch.empty((N, D), dtype=layout.dtype, device=device)`; if `tail_bytes > 0`, allocates a temporary `tail = torch.empty(chunk_bytes, dtype=torch.uint8, device=device)`;
  3. Acquires a load event handle (or synchronizes when `enable_event_sync=False` or event recording fails) and submits all `store.load_data()` tasks as a batch;
  4. In `finally`, drains every task via `store.wait(task)`, copies `tail[:tail_bytes]` into the end of `out` when `tail is not None`, publishes `encoder_cache[identifier] = out`, and releases `tail` and the event handle.
  - **Memory benefit**: `out.untyped_storage().nbytes()` equals exact `N * D * itemsize`, eliminating permanent HBM padding overhead.

### 4.4 Full-Hit Predicates, Deduplication, and StoreV1 Assembly

- **Two lookup methods**:
  - `has_item(spec)`: used for non-EPD per-item lookup and EPD same-step eviction re-probing; calls `store.lookup_on_prefix(list(spec.chunk_ids))` and treats `last == len(chunk_ids) - 1` as an all-or-nothing hit.
  - `batched_has_items(specs)`: used exclusively by `EPDPolicy.ensure_available()` for multi-item admission probing; flattens and **order-preservingly deduplicates** `chunk_ids` via `dict.fromkeys(...)`, issues one `store.lookup(unique_ids)`, and maps chunk results back per spec. `prefetch_items()` applies the same chunk deduplication.
- **Worker single-step save deduplication**: `ECWorker.save_caches()` and `start_save_caches()` share `_step_saved_ids` across **all producer modes** (both non-EPD and EPD), skipping duplicate `mm_hash` submissions within a step (`ec_save_dedup_skipped_total`), retrying on submission failure, and clearing on `get_finished()`.
- **StoreV1 assembly (`create_ucm_ec_store`)**:
  - Sets `tensor_size_list = [layout.chunk_bytes]` and derives 4096-byte aligned `shard_size` / `block_size` via `_get_store_io_sizes()`;
  - Computes `gc_block_size` via `_get_store_gc_block_size()` (exact `chunk_bytes` for `YuanRong|Posix`, aligned `block_size` otherwise) and grants `posix_gc_enable=True` exclusively to `gc_owner` (DP0 Scheduler);
  - Injects `share_buffer_enable=True`, `use_gdr=False`, `local_rank_size = cache_rank_count(parallel_config)`, NUMA affinity, and the per-rank budget multiplied by the local EC worker count on a shallow copy without mutating user YAML.

---

## 5. End-to-End Control and Data Flow

### 5.1 Single-Instance EC (`ec_both`) Sequence

```mermaid
sequenceDiagram
    autonumber
    participant S as ECScheduler
    participant ST as UCMStoreV1Adapter
    participant W as ECWorker

    Note over S: on_new_request / ensure_cache_available: 4-level width resolution + register ECLoadSpec
    S->>ST: has_item(spec) -> lookup_on_prefix(chunk_ids)
    ST-->>S: last_idx == len - 1 (full hit)
    Note over S: has_cache_item: record in _step_verified_hits
    Note over S: update_state_after_alloc: _pending_loads[id] = entry.spec
    Note over S: build_connector_meta: filter by num_scheduled_tokens > 0 and not freed
    S->>W: UCMECConnectorMetadata(loads, save_identifiers)
    W->>ST: load_items: exact [N,D] (+ temp tail) -> batch load_data(event) -> wait + tail copy
    ST-->>W: publish encoder_cache[id] (zero permanent HBM padding)
    Note over W: encoder forward (external hits skip compute)
    W->>ST: save_caches (step dedup): zero-pad tail -> record event -> dump_data(event)
    Note over W: append PendingSaveHandle to _pending_saves
    Note over W: get_finished: wait_saves drains & destroys events, clears _step_saved_ids
    W-->>S: build_connector_worker_meta (non-None only on failures) -> update_connector_output
    Note over S: request_finished: log four-way EC request summary + decrement ref_count
```

### 5.2 EPD Disaggregated Handoff

1. **E Engine (`ec_producer`)**:
   - `build_connector_meta()` gathers non-freed items from requests with `num_scheduled_tokens > 0` into sorted deduplicated `save_identifiers`;
   - On Worker, `start_save_caches()` republishes HBM-resident outputs and `save_caches()` saves newly computed outputs, sharing `_step_saved_ids` dedup;
   - `request_finished()` collects placeholder metadata via vLLM's `collect_ec_item_metadata()` and injects `"encoder_output_width": width` into each `transfer_params[identifier]` entry (preferring `record.item_specs`, falling back to `_resolve_item_width()`). Native `disagg_epd_proxy.py` forwards all extra keys verbatim to PD.
2. **PD Engine (`ec_consumer`)**:
   - **Registration**: resolves per-item width directly from `request.ec_transfer_params[identifier]["encoder_output_width"]` (Level 1) with zero manual config;
   - **Visibility Admission (`EPDPolicy.ensure_available`)**:
     1. Skips occurrences fully covered by KV prefix (`offset + length <= num_computed_tokens`);
     2. Queries live local HBM residency via the bound `EncoderCacheManager.get_cached_num_encoder_embeds` (`EC local cache reuse`);
     3. Preserves active raw-input local fallbacks; if an item lacked a width under pruning (`identifier not in item_specs`), falls back locally when raw inputs are present or marks the request `unavailable` otherwise;
     4. Probes all remaining uncovered items in one `batched_has_items()` call (**no stale cross-poll positive cache**, preventing admission if an earlier item is evicted while waiting for another); admits when all hit, otherwise backs off by 10 ms until `epd_timeout_ms`;
     5. On timeout or lookup error, items with raw media/embeddings fall back locally (`local_fallback_inputs`), while metadata-only items fail cleanly at the request level via `take_unavailable_requests()`.
   - **Same-Step Eviction Re-probe**: if an item admitted via local HBM (`_active_local_ids`) is evicted during the same step by earlier allocations, `requires_encoder_cache_readmission()` / `has_cache_item()` re-probes Store via `_probe_evicted_local()`, seamlessly loading from Store on hit or deferring to readmission on miss.

---

## 6. Error Handling and Fault Isolation

| Stage | Failure Mode | Handling Strategy | Blast Radius |
| --- | --- | --- | --- |
| Startup | Invalid YAML or invalid types for `chunk_bytes_kb` / `encoder_cache_hidden_dim` / `enable_epd_disaggregate` / `epd_timeout_ms` / `enable_event_sync` | Raises `ValueError` or `EncoderCacheLayoutError` before opening Store | Startup failure (fail-fast) |
| Scheduler | Feature truncation, within/across-request `(num_embeds, width)` mismatch, missing width under pruning (metadata-only) | Catches `EncoderCacheLayoutError`, increments `ec_layout_error_requests_total`, commits no partial batch, reports via `take_unavailable_requests()` | **Single request** |
| Scheduler (EPD) | Visibility timeout or `batched_has_items` exception | Raw encoder inputs → local fallback; metadata-only → reported via `take_unavailable_requests()` | **Single request** |
| Worker Load | Invalid metadata (`num_embeds <= 0`, `width <= 0`, chunk count mismatch), `load_data` submit failure, `wait` failure | Drains all submitted tasks and destroys events in `finally`, publishes only successful items, records `failed_load_ids` in `UCMECWorkerMetadata`, raises `UCMEncoderCacheError` (fail-closed) | Engine-level (recomputation protocol in Section 8.2) |
| Worker Save | Invalid tensor (non-2D, empty dim, wrong dtype, non-contiguous) | `_validate_encoder_tensor()` raises `EncoderCacheLayoutError` | Propagates via runner |
| Worker Save | Event recording failure, `dump_data` submit failure, `wait` failure | Destroys event, rate-limited error log, records `failed_save_ids`, continues draining remaining tasks (best-effort) | Single item not persisted |
| Lifecycle | `reset()` / `shutdown()` | Drains `_pending_saves`, clears state containers, closes Store (`_store = None`) | Graceful cleanup |

> **Cache2 Warm-Deletion Note**: Cache2 skips cold-tier writes on DRAM READY hits. If shared cold-tier files are deleted externally while E's DRAM remains READY, a warm PD continues reusing local HBM whereas a cold PD may time out waiting for visibility and fail at the request level.

---

## 7. Observability and Testing

### 7.1 Prometheus Metrics (29 `ec_*` Metrics)

| Owner & Type | Metric Names |
| --- | --- |
| **Scheduler Counters (11)** | `ec_lookup_items_total`, `ec_kv_prefix_hit_items_total`, `ec_hbm_hit_items_total`, `ec_ucm_hit_items_total`, `ec_miss_items_total`, `ec_lookup_errors_total`, `ec_local_evict_relookups_total`, `ec_epd_poll_rounds_total`, `ec_epd_fallback_items_total`, `ec_epd_timeout_requests_total`, `ec_layout_error_requests_total` |
| **Worker Counters (11)** | `ec_load_items_total`, `ec_load_chunks_total`, `ec_load_bytes_total`, `ec_load_submit_errors_total`, `ec_load_wait_errors_total`, `ec_save_items_total`, `ec_save_chunks_total`, `ec_save_bytes_total`, `ec_save_submit_errors_total`, `ec_save_wait_errors_total`, `ec_save_dedup_skipped_total` |
| **Worker Gauge (1)** | `ec_inflight_saves` (step peak in-flight saves; resets to `0` on idle steps) |
| **Histograms (6)** | `ec_lookup_duration_ms`, `ec_epd_wait_duration_ms`, `ec_item_bytes`, `ec_item_chunks`, `ec_load_duration_ms`, `ec_save_duration_ms` |

- **Dual Consumers**: Supports `vllm_connector` (exported as `ucm:ec_*` on vLLM's `/metrics` via `ECConnectorStats` / `UCMECPromMetrics`, visualized under the default-collapsed `Encoder Cache Connector (EC)` row at the bottom of `examples/metrics/grafana_connector.json`) and `multiproc` (mirrored to `ucmmetrics` + `PrometheusStatsLogger`).
- **Coexistence with UCM KV Connector**: `has_ucm_kv_connector(vllm_config)` detects `UCMConnector` (including nested inside `MultiConnector`). When coexisting, KV Connector owns Store-level metrics and `PrometheusStatsLogger` lifecycle while EC registers only `ec_*`; when standalone, EC also exposes Store-level metrics.

### 7.2 Layered Logging

- **Startup `INFO`**: `Initialized UCMECConnector` (`role`, `producer`/`consumer`, `epd`, `dtype`, `chunk_bytes`, `pruning`, `configured_hidden_dim(s)`, `save_rank`, `metrics`, `store_metrics_owner`) and `Initialized UCM StoreV1 for encoder cache` (`hash_seed`, `chunk_bytes`).
- **Per-Request `INFO`**: One four-way summary per finished multimodal Consumer request:
  `EC request summary: req=..., total_items=..., kv_prefix_hits=..., hbm_hits=..., ucm_hits=..., computed=...`
  Rate-limited via `logger.info_limit` when `kv_prefix_hits == total_items` with `ucm_hits == 0` and `computed == 0`.
- **Errors `WARNING` / `ERROR`**: Rate-limited via `warning_limit` / `error_limit` with full tracebacks at `DEBUG`.
- **Data-Plane `DEBUG`**: `EC load item`, `EC loads`, `EC dump item` (with `tail_bytes`), `EC cached saves`, `EC local cache reuse`.

### 7.3 Testing Strategy

- **Unit Tests (`test/test_ucm_ec_config.py` and `test/test_cache2_integration.py`)**: CPU tensors, byte-level `cpu_chunk` pointer inspection, and mocked Store I/O covering config validation & 4 KiB warnings, pruning hash isolation & non-pruning `ucm:ec:v2` parity, Fixed-Byte odd-width / exact-multiple / sub-chunk round-trips with zero HBM padding assertions, 4-level width resolution & non-EPD gating, EPD zero-config width propagation, same-step eviction re-probing, raw-input fallback, request-level fault isolation, cross-mode single-step save dedup, batched lookup dedup, and 29-metric / KV-coexistence behavior.
- **End-to-End Validation**: Real EPD handoff and warm-reuse tests enabled via `UCM_EPD_PROXY_URL`, `UCM_EPD_MODEL`, and `UCM_EPD_LOG_DIR`.

---

## 8. Evolution Roadmap

### 8.1 In-Place Migration to StoreV2 (Primary Evolution)

UCM storage is migrating to StoreV2 and will sunset StoreV1 rather than maintaining concurrent V1/V2 runtime polymorphism. Because all Store interactions are encapsulated inside `store_adapter.py`, migration replaces `UCMStoreV1Adapter` in place with a StoreV2 adapter:

```mermaid
flowchart LR
    subgraph V1["Current StoreV1 (UCMStoreV1Adapter)"]
        V1_DMA["Full chunks direct + uint8 temp tail buffer & copy"]
        V1_WIN["No control-plane windows (lookup -> load / dump)"]
    end
    subgraph V2["Target StoreV2 (in-place replacement in store_adapter.py)"]
        V2_DMA["BlockPayload(pointers, sizes, offsets)\nExact sub-block tail DMA, zero tail buffer/copy"]
        V2_WIN["Symmetric PrepareLoad/FinishLoad &\nPrepareDump/FinishDump + Worker completion receipts"]
    end
    V1 -->|"Sunset V1, upgrade in place"| V2
```

1. **Data Plane — Exact Sub-Block DMA via `BlockPayload(pointers, sizes, offsets)`**
   - StoreV2 still uses fixed `block_size` slot pools with Posix `ioDirect=true`, so user-facing `chunk_bytes_kb` and its 4 KiB alignment guidance carry over seamlessly with zero config migration;
   - StoreV2 accepts exact valid byte lengths per block in `BlockPayload.sizes` (`tail_bytes` for the last chunk, `chunk_bytes` for full chunks), allowing `load_items()` and `submit_save()` to **eliminate temporary `uint8` tail buffers and tail copies completely** for full zero-copy DMA.
2. **Control Plane — Symmetric Window Lifecycle (Eliminating Lookup-to-Load Races)**
   - StoreV2 exposes symmetric `PrepareLoad` / `FinishLoad` and `PrepareDump` / `FinishDump` hooks without extra token plumbing;
   - Upon migration, extend `UCMECWorkerMetadata` with `completed_load_ids` / `completed_save_ids` receipts so `ECScheduler` opens windows in `build_connector_meta()` and closes them in `update_connector_output()` and `reset()`, eliminating GC eviction races between lookup and load as well as concurrent partial-write visibility.
3. **Contract Alignment**
   - **Per-job `BlockId` uniqueness (`CacheWorker::ValidateKeys`)**: already satisfied on lookups/prefetches (`batched_has_items`, `prefetch_items`) and Worker single-step save dedup; during V2 migration, deduplicate the union of `scheduled_encoder_inputs` and EPD `save_identifiers` before calling `PrepareDump`;
   - **`unique_id` constraints**: StoreV2 requires `unique_id` ≤ 96 bytes matching `[A-Za-z0-9._-]`, which the auto-generated `{uid}.ec.dp{dp_rank}` already satisfies.

### 8.2 Scheduling and Transfer Enhancements

1. **Request-Level Load-Failure Recovery and Automatic Recomputation**: Build on `UCMECWorkerMetadata.failed_load_ids` so vLLM's Scheduler releases failed encoder cache slots and re-schedules local encoder computation on the next step (or fails metadata-only requests cleanly) instead of engine-level fail-closed.
2. **Asynchronous Load (Phase 2B)**: Introduce a monotonic `transfer_id` in `ECLoadSpec`, device event dependencies from the Store load stream to the compute stream, and multi-rank completion/failure aggregation across TP/PCP ranks.
3. **Cross-Step Producer Write Deduplication**: Leverage StoreV2's persistence guarantees to avoid redundant re-dumps for hot items across steps without risking stale skips after cold-tier deletion.
