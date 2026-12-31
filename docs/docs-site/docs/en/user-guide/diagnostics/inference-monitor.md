# Inference monitor

Use the monitor to estimate the host-to-device (H2D) bandwidth needed to load a layer's KV cache while the preceding layer computes. It times model execution and uses the V2 cache layout to estimate bytes. It never opens a Store or transfers KV data.

!!! warning "Use a test workload"
    Simulated hits skip computation without restoring the corresponding KV data. Discard generated text. The reported rates are bandwidth requirements, not measured device throughput.

## Launch with vLLM

Set `MODEL` to a model path. Disable prefix caching and speculative decoding (including MTP). Use `PIECEWISE` so Python layer callbacks run during graph replay. Leave `use_lite` off and keep the default `kv_load_failure_policy` of `fail`. Keep all workers of each DP replica on one host.

```bash
vllm serve "$MODEL" \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --kv-transfer-config '{
    "kv_connector": "UCMConnector",
    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "use_inference_duration_monitor": true,
      "inference_duration_monitor_enable_io": true,
      "inference_duration_monitor_fake_hit_ratio": 0.5
    }
  }'
```

Set the switches directly in `kv_connector_extra_config`. No `ucm_connectors` list is required. Send a request with a long prompt to exercise the load estimate.

- `inference_duration_monitor_fake_hit_ratio` defaults to `0` and accepts values from `0` to `1`. The example targets 50% of prompt tokens. Only complete chunks count, at least one token remains for computation, and the hit must exceed `load_tokens_threshold` (default `0`).
- `inference_duration_monitor_enable_io` defaults to `false`. Enabling it samples every nonempty step, including decode. With it off, only steps containing new requests are timed.
- For Mamba groups without prefix checkpoints, use timing only. Set the I/O switch to `false` and the hit ratio to `0`.

## Read the logs

Match records using `dp_rank`, `scheduler_iteration_id` and `forward_id`. Check `Inference IO forward` for `forward_load_bytes` per rank. In `Inference IO layer`, `required_GBps` divides `layer_load_bytes` by the preceding layer's `window_ms` and by 1,000,000. For example, 100,000,000 bytes in 2 ms require 50 GB/s.

A rate of `0` means no load. A rate of `null` means the estimate is unavailable. Check `reason` for a missing preceding layer, an invalid window or bytes shared across layers. If no layer events appear, check that the model calls the connector's attention hooks.

On vLLM-Ascend, composite KV layers such as DeepSeek-V4.1's `v41_attn` can miss layer callbacks. Ascend checks the outer `UCMConnector`, which does not forward the monitor's composite load and save flags. `PIECEWISE` alone cannot restore those callbacks. Exclude affected layers from bandwidth analysis.

For timing only, read `Inference duration aggregate`. It also appears with one worker when timing samples are available.

`Inference IO forward aggregate` and `Inference IO layer aggregate` appear when multiple workers report I/O data for the same DP replica. `Inference IO forward node` and `Inference IO layer node` group reports by hostname within that replica. `total_required_GBps` sums per-rank rates assuming concurrent loads. Replicas sharing a host are reported separately.
