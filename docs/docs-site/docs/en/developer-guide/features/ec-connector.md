# Multimodal Encoder Cache Reuse

In multimodal request processing, the vision encoder (ViT) recomputes every image and video for every request. With UCM's EC Connector enabled, encoder outputs are stored in UCM's tiered storage: a shared-memory hot tier plus a Posix cold tier on local or mounted disks. Within the same model instance, subsequent requests carrying identical media content hit the cache directly and skip encoder recomputation, substantially reducing TTFT for repeated-media workloads.

Typical benefit scenarios: the same set of images/videos referenced repeatedly across requests, such as multi-turn image Q&A, repeated asset review, or batch image tagging. The larger the images and the more repeats, the bigger the gain.

This page covers how to start the service, configure the YAML, and verify the effect. For internals (chunking, key encoding, failure semantics), see the [UCM EC Connector design](../design-docs/ucm-ec-connector.md).

## Prerequisites

- A vLLM version with the EC Connector scheduling interfaces and UCM installed (providing the `ucm.integration.vllm.ucm_ec_connector` module);
- A multimodal model (example: `Qwen3.8-27B-w8a8`);
- A device environment that supports EC. The commands below use Ascend NPU with a vllm-ascend container as the reference; the structure is identical on CUDA — just replace the device-specific environment variables.

## Start the service (Qwen3.8-27B-w8a8 example)

```bash
# Enable cache-reset endpoints for verification and EC load/save logs.
export VLLM_SERVER_DEV_MODE=1
export UCM_LOG_LEVEL=debug

vllm serve /models/Qwen3.8-27B-w8a8/ \
  --host 0.0.0.0 --port 8000 \
  --data-parallel-size 1 --tensor-parallel-size 2 \
  --quantization ascend \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 --max-model-len 131072 --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.85 \
  --speculative-config '{"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --no-disable-hybrid-kv-cache-manager \
  --ec-transfer-config '{"ec_connector":"UCMECConnector","ec_connector_module_path":"ucm.integration.vllm.ucm_ec_connector","ec_role":"ec_both","ec_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/unified-cache-management/examples/ucm_ec_config.yaml"}}'
```

Key parameters:

| Parameter | Description |
| --- | --- |
| `--ec-transfer-config` | The EC feature entry point. `ec_role: ec_both` makes the same instance both write and read the cache; `UCM_CONFIG_FILE` points to the UCM YAML — the example uses the repository's `examples/ucm_ec_config.yaml` directly |
| `--speculative-config` / `--compilation-config` / `--additional-config` | qwen3_5_mtp speculative decoding, full decode CUDA Graph, and CPU binding — engine-side performance settings, unrelated to EC |
| `--no-disable-hybrid-kv-cache-manager` / `--enable-prefix-caching` | KV cache manager and prefix caching settings required by hybrid models (linear attention + full attention) |
| `--quantization ascend` | w8a8 quantized models on vllm-ascend must use `ascend`, not `w8a8_dynamic` |

Successful startup logs (`Initialized UCMECConnector` appears once for SCHEDULER and once for WORKER):

```text
Initialized UCMECConnector: role=SCHEDULER, producer=True, consumer=True, epd=False, dtype=..., chunk_bytes=524288, ...
Initialized UCMECConnector: role=WORKER, producer=True, consumer=True, ...
Creating UCM EC store UcmPipelineStore: unique_id=..., device_id=..., chunk_bytes=524288, ...
```

## Configure the UCM YAML

The example command points `UCM_CONFIG_FILE` directly at the repository's `examples/ucm_ec_config.yaml`. The YAML has a single top-level section `ucm_ec_connector`:

```yaml
ucm_ec_connector:
  ucm_connector_name: "UcmPipelineStore"
  ucm_connector_config:
    store_pipeline: "Cache|Posix"
    storage_backends: "/mnt/test"         # Cold-tier directory; adjust to a writable path, colon-separate for several
    posix_capacity_gb: 10240
    posix_io_engine: "psync"
    posix_data_trans_concurrency: 128
    cache_buffer_capacity_gb: 32
  encoder_cache_config:
    chunk_bytes_kb: 512                                # Fixed chunk size in KiB (default 512, 4 KiB multiple recommended)
```

| Field | Required | Description |
| --- | --- | --- |
| `ucm_connector_name` | Yes | UCM store connector name, typically `UcmPipelineStore` |
| `store_pipeline` | No | Commonly `Cache\|Posix`: shared-memory hot tier + disk cold tier |
| `storage_backends` | No | Cold-tier directories; configure several by colon-separating them |
| `cache_buffer_capacity_gb` | No | Hot-tier capacity; the default varies with the Cache implementation. Set it explicitly; shared-memory capacity is checked at startup |
| `chunk_bytes_kb` | No | Fixed byte size per chunk in KiB (positive integer, default `512`). A multiple of 4 KiB (4096 bytes) is recommended for Posix `O_DIRECT` alignment; too small inflates block counts and lookups, too large increases tail padding on disk |

#### Optional settings: `cache_namespace` and `encoder_cache_hidden_dim`

Neither field is required in standard deployments; configure them only when needed:

- **`cache_namespace` (string, optional)**: Overrides the default model-identity hash source (normally derived from model name/path, `revision`, `code_revision`, `tokenizer_revision`, `_commit_hash`, `architectures`, and `multimodal_config`). Typical uses:
  1. **Share cache across different model paths**: e.g. when the E engine loads `/mnt/a/qwen3-vl` and the PD engine loads `/mnt/b/qwen3-vl` with identical weights, setting the same `cache_namespace: "qwen3-vl-prod"` lets both engines hit the same cache entries;
  2. **Isolate environments on a shared backend**: set distinct `cache_namespace` values when staging/canary instances share the same `storage_backends`.
  > Note: Even with an explicit `cache_namespace`, `deepstack_visual_indexes`, video pruning parameters (`method`/`rate`), and `width`/`dtype`/`chunk_bytes` still participate in chunk key hashing to prevent cross-format reads.

- **`encoder_cache_hidden_dim` (positive integer or per-modality mapping, optional)**: Fallback encoder output width `D` for the scheduler, supporting two YAML formats:
  ```yaml
  encoder_cache_config:
    chunk_bytes_kb: 512
    # Option 1: uniform width across all modalities
    encoder_cache_hidden_dim: 3588
    # Option 2: per-modality widths when modalities differ
    # encoder_cache_hidden_dim:
    #   image: 3584
    #   video: 3589
  ```
  - **Zero-config for standard setups**: Single-instance `ec_both` automatically measures `mm_encoder_output_widths` at startup; EPD automatically propagates per-item `encoder_output_width` from E to PD via `ec_transfer_params`; non-pruning standalone `ec_consumer` automatically infers width from `model_config`.
  - **When manual configuration is needed**: Only for a **standalone `ec_consumer`** (no EPD width propagation from E and no startup producer measurement) running with multimodal video pruning (e.g. EVS / VidCom2) or a custom encoder output width.
  - **Where to find the exact value**: **Do not rely solely on `config.json`** — pruning models append extra position channels at runtime (e.g. `+4` for Qwen2.5-VL, `+5` for Qwen3-VL) that do not appear in `config.json`. The reliable method is to run a producer once with `UCM_LOG_LEVEL=debug` and copy `D` from `EC dump item ...: shape=[N, D]` (or from vLLM's measured `mm_encoder_output_widths`).

For internal design details, see the [design document](../design-docs/ucm-ec-connector.md).

## Verify the effect

### 1. Quick check: confirm hits from logs

Send the same image request twice (any OpenAI-compatible client works; `/v1/chat/completions` with an `image_url`). After the first request finishes, run the cache-reset commands below before sending the second request to exclude KV prefix caching and local encoder caching. Watch the logs:

- 1st request (miss then save): request finalization logs `EC request summary: req=..., total_items=1, kv_prefix_hits=0, hbm_hits=0, ucm_hits=0, computed=1`, together with `EC dump item ...` under `UCM_LOG_LEVEL=debug`;
- 2nd request (EC hit): logs `EC request summary: req=..., total_items=1, kv_prefix_hits=0, hbm_hits=0, ucm_hits=1, computed=0`, plus per-item `EC load item ...` entries under `UCM_LOG_LEVEL=debug`.
- When every media item in a request is covered by KV prefix caching (`kv_prefix_hits=total_items` with `ucm_hits=0, computed=0`), the summary log is automatically rate-limited via `info_limit` to avoid flooding multi-turn conversations.

A stable cold-tier file count is supporting evidence; use actual `EC load item ...` logs to confirm UCM reuse.

### 2. Benchmark: run the same seed twice

Run the same command twice, clearing vLLM's local caches between rounds: round 1 populates UCM, and round 2 verifies external EC reuse and compares TTFT. An all-miss baseline requires that the test media is not already stored in UCM.

```bash
vllm bench serve \
  --backend openai-chat --host 127.0.0.1 --port 8000 \
  --endpoint /v1/chat/completions \
  --model qwen3.8 --tokenizer /models/Qwen3.8-27B-w8a8 \
  --dataset-name random-mm \
  --num-prompts 20 --seed 1000 \
  --random-input-len 8 --random-output-len 1 --random-range-ratio 0 \
  --random-mm-base-items-per-request 2 --random-mm-num-mm-items-range-ratio 0.5 \
  --random-mm-limit-mm-per-prompt '{"image":4,"video":0}' \
  --random-mm-bucket-config "{(5120,5120,1):1.0}" \
  --request-rate inf --max-concurrency 10 --num-warmups 0 \
  --ignore-eos
```

After round 1 finishes and no other requests are in flight, run these commands. Start round 2 with the same benchmark command only after every reset succeeds:

```bash
set -euo pipefail

# Clear local KV prefix caching; HTTP 200 can still return success=false.
curl -fsS -X POST http://127.0.0.1:8000/reset_prefix_cache \
  | python -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("success") is True else 1)'

# Clear multimodal preprocessing caches.
curl -fsS -X POST http://127.0.0.1:8000/reset_mm_cache

# Clear the Scheduler and Worker's local encoder caches.
curl -fsS -X POST http://127.0.0.1:8000/reset_encoder_cache
```

Set `VLLM_SERVER_DEV_MODE=1` before starting the service to expose these endpoints. `reset_mm_cache` does not clear encoder outputs, so `reset_encoder_cache` is also required. If a reset fails, ensure no requests are in flight and retry before starting round 2.

With a fixed `--seed`, both rounds contain identical images. Outputs successfully saved in round 1 remain in UCM, while resetting vLLM's local caches makes round 2 load those outputs through UCM. Do not restart the service or clear UCM's hot tier or cold-tier directory between rounds.

| Argument | Purpose |
| --- | --- |
| `--dataset-name random-mm` | Synthetic multimodal dataset; generates random images per bucket size |
| `--num-prompts 20 --max-concurrency 10 --request-rate inf` | 20 requests, 10 concurrent, no pacing |
| `--random-input-len 8 --random-output-len 1` | Minimal text and one output token, so TTFT is dominated by image encoding |
| `--random-mm-base-items-per-request 2 --random-mm-num-mm-items-range-ratio 0.5` | Images per request vary around 2, sampled in the 1–3 range |
| `--random-mm-limit-mm-per-prompt '{"image":4,"video":0}'` | Images only, up to 4 per request |
| `--random-mm-bucket-config "{(5120,5120,1):1.0}"` | A single image size 5120×5120 (the trailing 1 means one frame, i.e., an image) |
| `--seed 1000` | Fixed seed so both rounds produce identical datasets |

### 3. Reading the results

| Round | Expected TTFT | Meaning |
| --- | --- | --- |
| Round 1 (seed=1000) | High | All EC misses: encoder recomputation + cache dump |
| Round 2 (same seed, local caches reset) | Expected to decrease | Load outputs successfully saved in round 1 from UCM and skip encoder recomputation; confirm with actual load logs |

Hit evidence:

- Round 1 request finalization logs `EC request summary: req=..., total_items=N, kv_prefix_hits=0, hbm_hits=0, ucm_hits=0, computed=N`, with `EC dump item ...` entries under `UCM_LOG_LEVEL=debug`;
- Round 2 should log `EC load item ...`, proving actual UCM loading. Without repeated identifiers or local sharing within this round, expect `ucm_hits=N`, where N counts distinct media identifiers in the request;
- A stable cold-tier file count is supporting evidence and cannot establish UCM hits by itself.

## EPD disaggregated deployment

EPD runs media encoding on E and prefill/decode on PD. E saves encoder outputs through UCM and attaches each item's measured `encoder_output_width` to `ec_transfer_params` in `request_finished()`, which the native EPD Proxy forwards alongside metadata-only inputs to PD.

This example uses `Qwen3.8-27B-w8a8`, E=TP2, and PD=TP2 (requires a vLLM / vllm-ascend build with EC Connector and EPD scheduling hooks). Start each service in its own terminal or container. The URLs below assume one machine; replace the Proxy's E/PD addresses for a deployment across machines.

### 1. Prepare the environment and shared storage

- Install matching vLLM, vllm-ascend, and UCM versions on E and PD, using the same model and preprocessing configuration.
- Both engines access `/mnt/ucm-ec-shared` and use the same YAML. Each engine uses an automatically generated, independent Cache UUID.
- The example UCM source path is `/workspace/unified-cache-management`, and the vLLM source path is `/vllm-workspace/vllm`. Replace these paths for your installation.

After mounting shared storage, create the data and validation log directories. The example uses `run-001`; choose a new directory name for each validation run and use it for all three services and the test process. Across containers, mount the log directory where the test process can read the live files. Validation commands enable DEBUG logs and capture each service separately:

```bash
mkdir -p /mnt/ucm-ec-shared
mkdir -p /workspace/ucm-epd-logs/run-001
```

### 2. Configure UCM

Save `/workspace/ucm_ec_epd.yaml` on both E and PD:

```yaml
ucm_ec_connector:
  ucm_connector_name: UcmPipelineStore
  ucm_connector_config:
    store_pipeline: Cache|Posix
    storage_backends: /mnt/ucm-ec-shared
    cache_buffer_capacity_gb: 32
    posix_io_engine: psync
  encoder_cache_config:
    chunk_bytes_kb: 512
    enable_epd_disaggregate: true
    epd_timeout_ms: 30000
```

| Setting | Purpose |
| --- | --- |
| `enable_epd_disaggregate: true` | Enable EPD on both engines; the value must be a boolean |
| `epd_timeout_ms` | Positive integer; PD visibility deadline, starting at the first Store miss |
| `storage_backends` | Shared directory for EC handoff |
| `chunk_bytes_kb` | Fixed chunk size in KiB, identical on both engines (default `512`) |

The example uses `max_model_len=1024`, one image per request, and `max_pixels=262144` for basic validation. Adjust these budgets for the input sizes and concurrency of your workload.

### 3. Start E

E uses `ec_producer` and enables ViT graphs through `cudagraph_mm_encoder`. Existing HBM outputs and newly encoded outputs both enter the UCM save path. E runs encoder-only with KV prefix caching disabled. For this hybrid model, explicitly set `--no-enable-prefix-caching` so Mamba configuration agrees during initialization. The encoder HBM cache remains available.

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_LEVEL=debug

ASCEND_RT_VISIBLE_DEVICES=0,1 vllm serve /data/model/Qwen3.8-27B-w8a8 \
  --host 0.0.0.0 --port 19634 \
  --served-model-name qwen3.8 \
  --tensor-parallel-size 2 \
  --quantization ascend \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mm_encoder":true}' \
  --max-model-len 1024 --max-num-seqs 2 \
  --gpu-memory-utilization 0.3 \
  --mm-processor-kwargs '{"max_pixels":262144}' \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --additional-config '{"enable_cpu_binding":false}' \
  --ec-transfer-config '{
    "ec_connector":"UCMECConnector",
    "ec_connector_module_path":"ucm.integration.vllm.ucm_ec_connector",
    "ec_role":"ec_producer",
    "ec_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_ec_epd.yaml"}
  }' 2>&1 | tee /workspace/ucm-epd-logs/run-001/encoder.log
```

### 4. Start PD

PD uses `ec_consumer`, decode graphs, and KV prefix caching in HBM. It reuses local EC hits and waits for Store visibility before loading the remaining media. On a visibility timeout or lookup error, items with actual media or embeddings fall back to local computation; metadata-only items fail gracefully at the **request level** via `take_unavailable_requests()` without disrupting other healthy requests on the engine.

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_LEVEL=debug

ASCEND_RT_VISIBLE_DEVICES=6,7 vllm serve /data/model/Qwen3.8-27B-w8a8 \
  --host 0.0.0.0 --port 19635 \
  --served-model-name qwen3.8 \
  --tensor-parallel-size 2 \
  --quantization ascend \
  --enable-prefix-caching \
  --no-disable-hybrid-kv-cache-manager \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --max-model-len 1024 --max-num-seqs 2 \
  --gpu-memory-utilization 0.7 \
  --mm-processor-kwargs '{"max_pixels":262144}' \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --additional-config '{"enable_cpu_binding":false}' \
  --ec-transfer-config '{
    "ec_connector":"UCMECConnector",
    "ec_connector_module_path":"ucm.integration.vllm.ucm_ec_connector",
    "ec_role":"ec_consumer",
    "ec_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_ec_epd.yaml"}
  }' 2>&1 | tee /workspace/ucm-epd-logs/run-001/prefill-decode.log
```

### 5. Start the Proxy

Start the native Proxy after both E and PD return HTTP 200 from `/health`. `--prefill-servers-urls disable` assigns prefill and decode to the same PD service.

```bash
python /vllm-workspace/vllm/examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py \
  --host 0.0.0.0 --port 11001 \
  --encode-servers-urls http://127.0.0.1:19634 \
  --prefill-servers-urls disable \
  --decode-servers-urls http://127.0.0.1:19635 \
  --decode-retries 0 2>&1 | tee /workspace/ucm-epd-logs/run-001/proxy.log
```

Send image requests to `http://127.0.0.1:11001/v1/chat/completions` with model name `qwen3.8`. Use Ctrl+C in a service's terminal to stop that process.

### 6. Verify handoff and warm caches

Enable the model test in the existing EC test file from the deployment container. `UCM_EPD_LOG_DIR` is required and must contain the live `encoder.log`, `prefill-decode.log`, and `proxy.log` files. The test uses a unique image and text for the run and sends three requests, checking log deltas for each request. The first requires an E dump and PD load of the same identifier. The second changes text before the image to verify E warm saves and PD local EC reuse. The third repeats the second request and allows KV prefix cache reuse:

```bash
cd /workspace/unified-cache-management
export UCM_EPD_PROXY_URL=http://127.0.0.1:11001
export UCM_EPD_MODEL=qwen3.8
export UCM_EPD_LOG_DIR=/workspace/ucm-epd-logs/run-001
python -m unittest discover -s test -p test_ucm_ec_config.py -v
```

| Log | Observation |
| --- | --- |
| Proxy: `as metadata references` | Image rewritten as metadata-only input |
| E: `EC dump item` | Output submitted for UCM saving |
| E: `EC cached saves: candidates=1, submitted=1` | An HBM-resident output submitted for saving again |
| PD: `EC load item` | First request loaded the identifier from UCM |
| PD: `EC local cache reuse` | Repeated request reused local EC |

Assertions inspect only logs appended during each request, excluding historical matches. The second and third requests require zero new PD loads for the transferred identifier. See the [design document](../design-docs/ucm-ec-connector.md) for the implementation.

Cache2 skips backend writes for DRAM READY hits. After a shared file is deleted, a cold PD can time out waiting for visibility, while a warm PD can continue using local EC.


## Advanced: multimodal video pruning (EVS / VidCom2) and heterogeneous modalities

Because the EC Connector stores data in fixed-byte chunks (`chunk_bytes_kb`) instead of coupling the Store to a single fixed width `D`, a single Store instance natively supports:

- **Multimodal video pruning** (such as EVS and VidCom2, including wider outputs with appended M-RoPE position channels);
- **Heterogeneous modality widths within one instance** (e.g., `image`, `video`, and `audio` items with different hidden dimensions in the same request).

Key notes:

- **Zero-config for single-instance `ec_both` and EPD**: Producers automatically measure `mm_encoder_output_widths` at startup; in EPD mode, E automatically forwards `encoder_output_width` to PD via `ec_transfer_params`, requiring no manual `encoder_cache_hidden_dim`.
- **Automatic cache isolation**: When pruning is enabled, `(video_pruning_method, video_pruning_rate)` is salted into the EC hash namespace so different pruning methods, pruning rates, and unpruned deployments never collide.
- **Standalone `ec_consumer` with pruning**: Configure `encoder_cache_hidden_dim` (int or per-modality mapping) as described in the optional configuration section above.

## Advanced: metrics and observability

EC Connector enables metrics collection by default and exports 29 `ec_*` Prometheus metrics (covering Scheduler KV/HBM/UCM hits and EPD poll/wait/fallback/timeout counters, plus Worker load/save item/chunk/byte counts, latency histograms, in-flight saves, dedup skips, and error counters) under the `ucm:ec_*` prefix on vLLM's `/metrics` endpoint.

Optional settings under `ucm_ec_connector` or `encoder_cache_config`:

```yaml
ucm_ec_connector:
  enable_metrics: true                     # Default true; set false to disable EC metrics
  # metrics_config_path: "/path/to/metrics_configs.yaml"  # Optional: custom metrics/buckets config
```

- **Coexisting with UCM KV Connector**: When both connectors run in the same process, the KV Connector owns Store-level metrics registration while EC registers only `ec_*` metrics to prevent duplicate registration. When EC runs standalone, it also exposes Store-level metrics.
- **Grafana visualization**: Import `examples/metrics/grafana_connector.json` and expand the bottom **Encoder Cache Connector (EC)** row (collapsed by default) to inspect all 29 EC metrics (tiered hit ratios, item evaluation breakdown, bandwidth, item/chunk size & dedup, in-flight saves, latencies, EPD waits/fallbacks, and errors). When running EC standalone, also import `examples/metrics/grafana_store.json` for Store-level metrics. See the [Observability Guide](../../user-guide/observability/metrics.md) for Prometheus setup.
- **Layered logging**: `INFO` logs one four-way `EC request summary` line per finished request; set `UCM_LOG_LEVEL=debug` for per-item `EC load item` / `EC dump item` / `EC cached saves` / `EC local cache reuse` details.

## Advanced: running alongside the KV Connector

UCM supports enabling a KV connector (e.g., HLA) and the EC connector on the same instance. They use **two independent YAML files**, specified separately via `--kv-transfer-config` and `--ec-transfer-config`. Note the format difference: KV's top level is a `ucm_connectors:` list, while EC's top level is the `ucm_ec_connector:` section.

```bash
vllm serve /models/Qwen3.8-27B-w8a8 \
  --served-model-name Qwen3.8-27B \
  --tensor-parallel-size 2 \
  --quantization ascend \
  --max-model-len 16384 --max-num-seqs 32 \
  --host 0.0.0.0 --port 8002 \
  --trust-remote-code --gpu-memory-utilization 0.9 \
  --no-disable-hybrid-kv-cache-manager \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_kv_config.yaml"}}' \
  --ec-transfer-config '{"ec_connector":"UCMECConnector","ec_connector_module_path":"ucm.integration.vllm.ucm_ec_connector","ec_role":"ec_both","ec_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_ec_config.yaml"}}'
```

Notes:

- The KV side's `cache_buffer_capacity_gb` is validated against the model's KV pool; the hybrid 27B model measured requires ≥160 (a smaller value fails directly with `too small buffer`);
- Keep the EC cold-tier directory separate from the KV one (e.g., `store/kv` and `store/ec`);
- Success markers: `UCMHybridLinearAttentionConnector initialized` ×3 plus `Initialized UCMECConnector` (one for SCHEDULER, one for WORKER).

## Notes

- `/dev/shm` capacity must be ≥ `cache_buffer_capacity_gb`; it is validated automatically at startup, and startup fails when insufficient;
- Stop foreground services with Ctrl+C; use the normal stop procedure for container services to release device resources;
- In this version a load failure is fail-closed (an engine-level error) with no automatic recomputation; in production, watch the availability of the Store backend. The design trade-offs are in [Section 7 of the design document](../design-docs/ucm-ec-connector.md).
