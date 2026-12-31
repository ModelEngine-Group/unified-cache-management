# 推理耗时与带宽监控

如果要在上一层计算期间完成当前层的 KV Cache 加载，需要多大的主机到设备（H2D）带宽？监控器测量模型执行时间，并按 V2 缓存布局估算加载字节数。它不会启动 Store，也不会实际传输 KV 数据。

!!! warning "仅用于测试负载"
    模拟命中会跳过部分计算，但不会恢复相应的 KV 数据。请丢弃生成的文本。日志中的带宽表示估算需求，不能当作设备实测吞吐量。

## 启动 vLLM

将 `MODEL` 设为模型路径。关闭前缀缓存和投机解码（包括 MTP），使用 `PIECEWISE` 让图回放期间能够执行逐层 Python 回调。不要开启 `use_lite`，保持 `kv_load_failure_policy` 的默认值 `fail`。同一 DP 实例的所有 worker 需要位于同一台主机上。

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

将监控选项直接放在 `kv_connector_extra_config` 下，无需配置 `ucm_connectors` 列表。启动后发送包含较长提示词的请求，观察加载量估算结果。

- `inference_duration_monitor_fake_hit_ratio` 默认为 `0`，取值范围为 `0` 到 `1`。示例将目标命中比例设为输入 token 数的 50%。实际命中量按完整 chunk 向下对齐，至少保留一个 token 用于计算，且命中量必须大于 `load_tokens_threshold`（默认 `0`）。
- `inference_duration_monitor_enable_io` 默认为 `false`。开启后采样每个非空调度步，包括纯 Decode 步。关闭时只对包含新请求的调度步计时。
- 对于缺少前缀检查点的 Mamba 缓存组，只能使用纯计时模式。将 IO 开关设为 `false`，同时将模拟命中比例设为 `0`。

## 解读日志

使用 `dp_rank`、`scheduler_iteration_id` 和 `forward_id` 关联同一步的记录。在 `Inference IO forward` 中查看每个 rank 的 `forward_load_bytes`。在 `Inference IO layer` 中，`required_GBps` 等于当前层的 `layer_load_bytes` 除以上一层的 `window_ms`，再除以 1,000,000。例如，在 2 毫秒内加载 100,000,000 字节需要 50 GB/s。

带宽为 `0` 表示没有加载需求。带宽为 `null` 表示无法估算，可查看 `reason`，检查是否缺少前一层、时间窗口无效或存在跨层共享的字节。完全没有逐层事件时，检查模型是否调用了连接器的注意力层回调。

在 vLLM-Ascend 上，DeepSeek-V4.1 的 `v41_attn` 等复合 KV 层可能缺少逐层回调。Ascend 检查的是外层 `UCMConnector`，它没有转发监控器的复合层加载和保存标记。仅开启 `PIECEWISE` 无法恢复这些回调。分析带宽时应排除受影响的层。

纯计时模式下查看 `Inference duration aggregate`。只要有计时样本，单个 worker 也会输出这条汇总日志。

同一 DP 实例有多个 worker 上报 IO 数据时，才会输出 `Inference IO forward aggregate` 和 `Inference IO layer aggregate`。`Inference IO forward node` 和 `Inference IO layer node` 在该实例内按主机名汇总。`total_required_GBps` 假设各 rank 并发加载，将各自的需求带宽相加。同一台主机上的不同 DP 实例分别统计。
