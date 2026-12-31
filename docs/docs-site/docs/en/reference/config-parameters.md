# Configuration parameters

This page documents field ownership, types, defaults and value constraints, grouped by the component that reads them. For backend selection and configuration methods, see [Cache Configuration](../developer-guide/cache-configuration/index.md) in the developer guide.

This structure is for vLLM UCM YAML. The SGLang entry format is in its [quickstart](../user-guide/quick_start/index.md#sglang).

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32
```

Root fields configure engine integration; fields inside `ucm_connector_config` configure the selected Store. Configure only stages in use; backend guides describe other settings.

## Engine Connector

These fields belong at the YAML root. Descriptions identify model- or engine-specific restrictions.

Whole-block UCM connectors and HLA Direct load external KV asynchronously at the request level by default (CP requires `use_layerwise: false`); HMA (FAWA) connectors enable it with `use_prefetch: true`. Workers poll the Store and block to drain a task that's still pending after `ucm_connector_config.timeout_ms`. The polling threshold defaults to 30 seconds, and `0` disables the timeout-triggered wait.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `use_layerwise` | Optional | bool | Default: `true` | Enable layer-wise (per-layer) load/save mode. Recommended `true`; DeepSeek V4 series recommends `false`. Ignored with a warning on fixed-mode connectors (FAWA, hit-ratio Mock) and Lite/monitor paths. |
| `use_prefetch` | Optional | bool | Default: `false`; `true` for Direct, Mock and HLA Direct, and for CP with `use_layerwise: false` | Request-level prefetch (request-async loading): KV loads are submitted right after HBM block allocation and requests resume once loads finish. Effective for direct-mode connectors (Direct, HLA Direct, FAWA, Mock); layerwise mode and Lite/monitor paths ignore it with a warning. `kv_load_failure_policy='recompute'` requires async loading. |
| `use_decode_offload` | Optional | bool | Default: `false` | Enable incremental KV cache offloading for full blocks generated during the decode stage. Supports all models supported by UCM in P/D co-located deployments, and currently supports DeepSeek-V4.1-Flash deployed with DP8/EP8 only in P/D disaggregation. See [Decode KV Offload](../user-guide/features/decode-offload.md). |
| `enable_event_sync` | Optional | bool | Default: `true` | Performance optimization switch. Recommended to enable. |
| `persist_token_threshold` | Optional | int | `0` | When request length < `persist_token_threshold`, UCM does not process the request. |
| `wa_dump_block_wise` | Optional | bool | `true` | Only used in FAWA connector. `true`: every block's WA cache is dumped (high frequency); `false`: only dump last block's WA cache of each chunk prefill (low frequency). |
| `load_tokens_threshold` | Optional | int | `2048` | Minimum token threshold for triggering KV cache loading. Only effective for DeepSeek V4 series. When external hit tokens > `load_tokens_threshold`, triggers KV Cache loading. |
| `enable_kv_cache_metadata` | Optional | bool | Default: `true` | vLLM FAWA, UCMDirect and HLA export KV layout JSON after initializing a `Cache\|Posix` or `Posix` Store. Set to `false` to skip export. Existing files and KV reads and writes are unaffected. |
| `enable_record_traces` | Optional | bool | `false` | Record request information (timestamps, input length, output length, etc.). |
| `enable_metrics` | Optional | bool | Default: `true` | Whether to enable metrics collection. |
| `use_lite` | Optional | bool | `false` | Enable UCM Lite. Does not save/load KV Cache data, only saves and queries metadata. Used to evaluate KV Cache hit rate — no acceleration effect. |
| `metrics_config_path` | Optional | string | User-configured | Custom metrics config file path. Enables UCM online monitoring via toolkit. Reference config: `examples/metrics/metrics_configs.yaml`. |
| `runtime_mode` | Optional | string | Default: `enabled`; values: `enabled`, `disabled` | Initial state of the in-memory online UCM runtime switch (the only configuration option for the feature). Runtime changes are made through the HTTP API and are not persisted; no control or status files are used. See [Runtime mode control](../user-guide/observability/runtime-mode.md). |

## Store selection and tasks

Select `ucm_connector_name` in `ucm_connectors[]`; the following fields belong inside its `ucm_connector_config`. `store_pipeline` applies only to `UcmPipelineStore`.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `store_pipeline` | **Required for Pipeline Store** | string | See valid values below | Registered pipeline name; set it explicitly in vLLM YAML. SGLang selects `Posix` in its adapter. |
| `timeout_ms` | Optional | int | Default: `30000` | Cache transfer and Posix I/O task timeout in milliseconds. Place it inside `ucm_connector_config`, not at YAML root. |

## ASU client and namespaces

Use one Connector and one client configuration per process. All live ASU Stores across threads share the first successfully initialized `KvClient`. Each Store registers its own buffers and selects its namespace independently. The client shuts down when the last reference is released.

Set `kv_ns_ids` under `ucm_connector_config` for `store_pipeline: ASU`.

- Omit it to use `kv_ns_id` from the transport configuration file, or `0` if unset.
- A nonempty string such as `"100"` selects one namespace for all Stores.
- For FAWA, use a dictionary of strings with distinct namespace names. A single name or repeated names leave FA and WA in the same namespace.

```yaml
kv_ns_ids:
  fa: "100"
  wa: "101"
```

Full Attention uses the suffix `fa`, and Sliding Window Attention (SWA) uses the suffix `wa`.

Integer lists are no longer accepted. Quote numeric names in YAML. ASU hashes each name to a physical ID, so migrating from `[100]` to `"100"` changes the ID from `100` to `3487791290`. Expect a cold cache and check for hash collisions before deployment.

## Posix filesystem stage

These options configure Posix in a Pipeline. Provide `storage_backends` when Posix is used.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `storage_backends` | **Required** | string | User-configured, multiple mount points separated by `:` | Local directory or mount point. Multiple mount points are separated by colons. **Required when pipeline parallelism is enabled**: every stage needs the same shared Posix backend, and the connector stores each stage under `<path>/pp_<pp_rank>_l<first_layer>-<layer_count>`, so a re-partitioned restart cannot read another stage's layers. |
| `io_direct` | Optional | bool | Default: `true` | Enable Direct I/O (bypass OS page cache). `false`: uses PageCache; `true`: skips PageCache. |
| `posix_io_engine` | Optional | string | Default: `psync` | File I/O mode. `psync`: synchronous; `aio`: asynchronous, requires `io_direct=true`. |
| `posix_data_trans_concurrency` | Optional | int | Default: `128` | Read/write threads per card in `psync` mode. NFS over RDMA: 128/card. Not used in `aio` mode. |
| `posix_open_concurrency` | Optional | int | Default: `32` | File open threads in `aio` mode. Not applicable in `psync`. |
| `posix_commit_concurrency` | Optional | int | Default: `4` | File rename threads in `aio` mode. Not applicable in `psync`. |
| `posix_hotness_concurrency` | Optional | int | Default: `16`, >0. Raised to the backend count if smaller | Worker threads that update file mtime (hotness) in the background. Raise it when `posix_hotness_pending_blocks` stays high or `posix_hotness_dropped_blocks_total` grows. |
| `posix_lookup_concurrency` | Optional | int | Default: `16` | Threads for checking file existence at mount point. |

## Cache host-buffer stage

These fields apply to pipelines containing Cache. Cache2 capacity is planned per cache domain and partitioned across its local workers.

Cache2 prefers the device affinity node when the worker can use it. When device affinity is missing or unavailable, Cache2 spreads workers round-robin across the worker's allowed NUMA nodes by device ID.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `cache_rank_capacity_gb` | Optional | int | Positive integer (at least `2` for vLLM HMA); omit or `null` for device defaults (A2 `20`, CUDA `30`, A3 `10`, A5 `40`, vLLM EC `3`) | Total host-memory budget in GiB per worker (rank) across all Cache stores. Each shared domain's total capacity is this per-rank budget multiplied by the domain's local worker count, split across stores when multiple stores exist; see details below. |
| `cache_sdma_direct` | Optional | bool | Depends on build env: `true` when `PLATFORM=ascend-a3`, `false` otherwise | Enable SDMA H2D/D2H transfer. Only effective on A3 devices. Recommended to disable. |
| `cache_io_aggregation` | Optional | bool | Default: `false`, auto-enabled when `PLATFORM=ascend` and model is V4 | Enable IO aggregation H2D transfer. Only effective on A2 devices. |
| `cache_numa_binding_enable` | Optional | bool | Default: `true` | Use Cache2's NUMA placement for host buffers. Set to `false` to use the operating system's existing memory policy for ordinary and HugeTLB pages. |
| `share_buffer_enable` | Optional | bool | Legacy compatibility | Cache2 always uses a shared control plane and per-worker memfd data segments within each cache domain. |

### vLLM and SGLang Direct Linker Cache2 host capacity

Set `cache_rank_capacity_gb` in `ucm_connector_config` to specify the total GiB budget per worker across all Cache stores.
Omit the key or use `null` for the device defaults below (used by vLLM KV and SGLang Direct Linker with stock `UcmPipelineStore` pipelines containing `Cache`). vLLM EC defaults to 3 GiB per worker on all devices, and KV and EC budgets add up when both connectors are enabled. An explicit value must be a positive integer (at least 2 for vLLM HMA FA/WA).
When the legacy YAML key `cache_buffer_capacity_gb` is present, both vLLM and SGLang Direct Linker log a deprecation warning, ignore the legacy value, and continue with `cache_rank_capacity_gb` or the device default. When upgrading, convert the old domain budget to a per-rank value and set `cache_rank_capacity_gb`.

| Device | Default per rank | Example host total |
| --- | ---: | ---: |
| Ascend A2 | 20 GiB | 8 cards × 20 GiB = 160 GiB |
| Ascend A3 | 10 GiB | 16 cards (e.g. DP8 × TP2) × 10 GiB = 160 GiB |
| Ascend A5 | 40 GiB | 8 cards × 40 GiB = 320 GiB |
| CUDA | 30 GiB | 8 cards × 30 GiB = 240 GiB |
| Other or unrecognized | 20 GiB | Depends on the local worker count |

- **vLLM**: A store's local budget is its per-rank budget multiplied by its local worker count across built-in and external DP, Dense and MoE. Workers in a DP replica share their local Cache domain; with PP, each stage gets the capacity of its own local workers. FA and WA share each worker's budget, with FA receiving the extra GiB for odd values (for example, 15 GiB per rank gives FA 8 GiB and WA 7 GiB).
- **SGLang Direct Linker**: The shared domain budget is `B = per_rank × N` (`N` is the local rank count when `rank_replicated=true`, otherwise `1`). Across a worker's `store_group`s, each group first receives its minimum GiB derived from single-layer shard bytes and Cache2's slot requirements (sum `M`). If `B < M`, startup raises `ValueError` before creating any store and reports the minimum required `ceil(M / N)` GiB/rank. The remaining `B - M` GiB is distributed proportionally by `capacity_pages × page_block_bytes` with largest-remainder tie-breaking by group name. SGLang HiCache, pure `Posix`, and custom backends are unaffected.

## Posix capacity reclamation

With vLLM `UCMConnector`, set `posix_capacity_gb` explicitly for `Cache|Posix` and `Posix`. For remote storage, we recommend dedicating the filesystem to UCM KV cache and using its full usable capacity.

Capacity settings do not reserve filesystem space. Coordinate GC ownership for shared namespaces instead of letting independent instances reclaim against separate budgets.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `posix_capacity_gb` | Required for the vLLM pipelines above | int | `0` disables capacity-based GC. | Maximum filesystem capacity available to UCM in GiB. GC starts when estimated KV cache usage reaches `posix_capacity_gb * posix_gc_trigger_threshold_ratio` (70% of the configured capacity by default). In multi-instance deployments sharing the same filesystem, only one instance should enable GC. With pipeline parallelism, the value is divided by `pipeline_parallel_size` because each stage owns a separate directory, and a positive value that would round down to 0 is rejected at startup. |
| `posix_gc_trigger_threshold_ratio` | Conditional | float | Default: `0.7`, 0~1. Not set when `posix_capacity_gb` is not configured | GC trigger threshold ratio. Used with `posix_capacity_gb`. |
| `posix_gc_recycle_percent` | Optional | float | Default: `0.1`, 0~1. Not set when `posix_capacity_gb` is not configured | Ratio of current capacity deleted per GC round. |
| `posix_gc_max_recycle_count_per_shard` | Optional | int | Default: `50000`, >0. Not recommended to modify. Not set when `posix_capacity_gb` is not configured | Max file deletion count per directory per GC round. |
| `posix_gc_shard_sample_ratio` | Optional | float | Default: `0.1`, 0~1. Not set when `posix_capacity_gb` is not configured | Sample 10% directories to estimate total capacity. |
| `posix_gc_check_interval_sec` | Optional | int | Default: `30`, >0. Not set when `posix_capacity_gb` is not configured | GC sampling and trigger interval. |
| `posix_gc_concurrency` | Optional | int | Default: `16`, >0. Not set when `posix_capacity_gb` is not configured | GC thread pool worker count. |
| `posix_gc_task_timeout_ms` | Optional | int | Default: `300000`, >0. Not set when `posix_capacity_gb` is not configured | Single directory task timeout watchdog. `0` = disabled. |
| `posix_gc_precise_mode` | Optional | bool | Default: `true`. Not set when `posix_capacity_gb` is not configured | `true`: precise mode (global coldest); `false`: performance mode (per-directory coldest). |

## Pipeline health checks

Place these fields in `ucm_connector_config.store_health`. See [storage health](../user-guide/observability/health-metrics.md) for probing and recovery.

| Parameter | Required | Type | Value Range | Description |
| --- | --- | --- | --- | --- |
| `enabled` | Optional | bool | Default: `true` | Master switch for storage isolation. Adds circuit breaker for disk KV cache. |
| `health_check_interval_s` | Optional | number | Default: `10` | Disk health check interval (sec). Must be >0 and > `health_check_timeout_s`. |
| `health_check_timeout_s` | Optional | number | Default: `3` | Single probe timeout (sec). Must be >0 and < `health_check_interval_s`. |
| `health_window_size` | Optional | int | Default: `8` | Fault statistics window. Must be positive and >= `failure_threshold`. |
| `failure_threshold` | Optional | int | Default: `2` | Fault trigger threshold. Must be positive and <= `health_window_size`. |

## Registered pipelines

Check that the build contains the selected stages. Empty/Fake and their combinations are test configurations, not persistence backends.

| Pipeline | Purpose |
| --- | --- |
| `Cache|Posix` | Normal use case |
| `Cache|Empty` | MLA pure Cache test |
| `Cache|Fake` | MLA/GQA pure Cache test (precision risk) |
| `Empty` | All Store interfaces empty; engine never hits |
| `Fake` | No actual load/dump, stores metadata only; tests peak performance |
| `Mooncake` | Mooncake memory pool; vllm-ascend only |
| `Mooncake|Posix` | Mooncake memory pool with disk persistence |
| `YuanRong` | YuanRong memory pool |
| `YuanRong|Posix` | YuanRong memory pool with disk persistence |
| `Cache|Ds3fs` | I/O through the 3FS client |
| `Cache|Compress|Posix` | Compress payloads before filesystem storage |

Other backend options are in the [3FS](../developer-guide/cache-configuration/ds3fs.md), [Mooncake](../developer-guide/cache-configuration/mooncake.md), [compression](../developer-guide/cache-configuration/compress.md) guides.

Defaults come from engine integration, stage `global_config.h` files and `store_health_config.h`. See [how caching works](../developer-guide/capability-principles.md) for ownership and [filesystem configuration](../developer-guide/cache-configuration/pipeline.md) for operation.
