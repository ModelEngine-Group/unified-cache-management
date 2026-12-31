# Decode KV Offload

By default (`use_decode_offload: false`), UCM only offloads full KV cache blocks computed during prefill to external storage; tokens generated during decode live only in HBM and cannot be reused after eviction or request completion. When `use_decode_offload: true` is enabled, UCM incrementally hashes newly generated output tokens during decode and asynchronously offloads completed KV blocks to UCM external storage (such as `Cache|Posix` or `Posix`), flushing any remaining committed full blocks safely when the request finishes.

Typical benefit scenarios:

- **Multi-turn conversations and continuations**: Follow-up prompts contain prior assistant outputs and can directly hit KV blocks written during the previous decode phase.
- **Agent and tool-calling loops**: Model outputs, tool responses, and new turns accumulate sequentially, reusing historical decode KV continuously.
- **Long reasoning / CoT follow-ups and replay workloads**: When outputs are much longer than prompts, offloading decode KV avoids repeating large prefill computations on subsequent requests.

### Expected Gains (AgentX Trace)

On the AgentX multi-turn agent trace (Ascend DeepSeek-V4.1 P/D disaggregation), enabling `use_decode_offload` delivers:

| Metric | Without Decode Offload | With Decode Offload | Delta |
| --- | --- | --- | --- |
| Overall cache hit rate | 98.29% | 98.49% | **+0.20 pp** |
| Prefill compute (Linear / MoE / FFN computed tokens) | 368.96M | 326.18M | **-11.60%** (42.78M tokens saved) |
| Prefill attention scan cost (M × L weighted, Indexer / Attention) | — | — | **-15.25%** (**-17.22%** in the 512K–1M context bucket) |
| End-to-end throughput (estimated) | — | — | **~+5%–8%** in prefill-bound or balanced P/D deployments |

> Note: Because the baseline prefix hit rate is already 98.29%, the uncached prefill base is only 1.71% (368.96M tokens). Raising the hit rate by 0.20 percentage points therefore eliminates 11.60% of total prefill compute (and 15.25% of M × L-weighted attention scan cost). Actual end-to-end throughput gains depend on the prefill-to-decode time share in your deployment.

This page covers how to configure and launch Decode KV Offload in both P/D co-located and P/D disaggregated deployments.

## Prerequisites and Support Scope

- UCM and a matching vLLM / vLLM-Ascend version with `use_decode_offload` support;
- `ENABLE_UCM_PATCH=1` enabled;
- For hybrid linear attention (HLA, e.g., Mamba/PLE) and sliding-window attention (FAWA) models, vLLM `>= 0.35` / vLLM-Ascend `0.35.0rc1` is recommended for complete state and block-table support.

| Deployment mode | Supported scope | Connectors | Notes |
| --- | --- | --- | --- |
| **P/D co-located (single `UCMConnector`, `kv_role: "kv_both"`)** | All models supported by UCM | `UCMDirectConnector`, `UCMLayerWiseConnector`, `UCMCPConnector`, `UCMFAWAConnector`, `UCMHybridLinearAttentionConnector`, `UCMHybridLinearAttentionLayerWiseConnector` | Unsupported connectors (Lite / monitor / mock) log `Decode offload is not supported by <cls>; disabling it.` and keep it disabled |
| **P/D disaggregation (D-side `MultiConnector` wrapping `MooncakeConnectorV2` + `UCMConnector`)** | Currently **DeepSeek-V4.1-Flash deployed with DP8/EP8** only | `UCMFAWAConnector` | Keep P's existing P/D + UCM setup (no need to enable `use_decode_offload` on P); only enable `use_decode_offload: true` on D |

## Co-located Deployment

### 1. Configure the UCM YAML

Create `/workspace/ucm_decode_offload.yaml` with `use_decode_offload: true` at the YAML root (omit fields that use defaults):

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"   # Adjust to a writable directory
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32

use_decode_offload: true
```

### 2. Start the Service

For P/D co-located deployments, attach a single `UCMConnector` (`kv_role: "kv_both"`) via `--kv-transfer-config`. `--enable-prefix-caching` is not required. Keep model-specific flags consistent with the corresponding [Model Tour](../model-tour/index.md) guide:

```bash
export ENABLE_UCM_PATCH=1

vllm serve /models/<MODEL_PATH> \
  --host 0.0.0.0 --port 8000 \
  --kv-transfer-config '{
    "kv_connector": "UCMConnector",
    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "UCM_CONFIG_FILE": "/workspace/ucm_decode_offload.yaml"
    }
  }'
```

Startup markers:

- For HLA connectors, the Scheduler logs `<ConnectorName> initialized (engine_keeps_decode_state=True/False)`.
- If you see `Decode offload is not supported by ...; disabling it.`, the selected connector does not support decode offload (for example, `use_lite: true`).

## Advanced: P/D Disaggregation Mode (DP8/EP8 DeepSeek-V4.1-Flash)

P/D disaggregation currently supports **DeepSeek-V4.1-Flash deployed with DP8/EP8 only**. P and D must share the same `storage_backends` directory:

- **Prefill (P) node**: Keep your existing P/D + UCM configuration; **do not enable `use_decode_offload` on P** (defaults to `false`). P performs external lookup/load (hitting both prompt blocks written by P and decode blocks written by D) and dumps prompt blocks.
- **Decode (D) node**: **Only enable `use_decode_offload: true` in D's UCM YAML**, and wrap `MooncakeConnectorV2` and `UCMConnector` (`kv_role: "kv_consumer"`) inside `MultiConnector` in D's `--kv-transfer-config`. D skips external lookup/load and only offloads blocks generated during decode to the shared `storage_backends`.

### 1. D-Side UCM YAML

Keep P's existing UCM YAML. On D, create `/workspace/d_ucm_config.yaml` pointing to the same `storage_backends` path with `use_decode_offload: true` (as a `kv_consumer`, D does not run Posix GC):

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/share/ucm/dsv41_cache"
      posix_capacity_gb: 10240
      posix_io_engine: "aio"
      posix_data_trans_concurrency: 32

use_decode_offload: true
```

### 2. D-Side `--kv-transfer-config`

On D, wrap both `MooncakeConnectorV2` and `UCMConnector` inside `MultiConnector`. **Note that `UCMConnector` uses a different `kv_role` on D than on P**: P uses `"kv_both"`, whereas D must set **`"kv_role": "kv_consumer"`** (skipping external lookup/load and only offloading decode blocks):

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 27010
      },
      {
        "kv_connector": "UCMConnector",
        "kv_role": "kv_consumer",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/d_ucm_config.yaml"
        }
      }
    ]
  }
}
```

See [PD Disaggregation](../capabilities/pd-disaggregation/index.md) for P-side configuration, complete P/D launch scripts, and proxy setup.

### 3. Startup and Runtime Log Checks

- **D-side startup log**:
  ```text
  UCMFAWAConnector running in kv_consumer decode-offload mode: skipping external lookup/load and offloading post-prompt decode blocks.
  ```
- **Where to observe hits**: D intentionally skips external lookup/load; **external hit logs are emitted on P only**.

## Notes and Troubleshooting

- **Hash key consistency**: P/D peers and restarted instances must keep the same checkpoint, KV dtype, block size, and compatible parallelism to reuse offloaded decode blocks.
- **More parameters and troubleshooting**: See [Configuration Parameters](../../reference/config-parameters.md) for the full option list; if external hits are missing or Store I/O errors appear, consult [Troubleshooting](../../reference/troubleshooting.md).
