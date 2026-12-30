# Decode 阶段 KV 落盘

默认情况下（`use_decode_offload: false`），UCM 仅在 prefill 阶段将已计算完成的完整 KV cache 块落盘到外部存储；decode 阶段新生成的 token 只保留在 HBM 中，请求结束或发生驱逐后无法被后续请求复用。启用 `use_decode_offload: true` 后，UCM 会在 decode 期间对新生成的 token 做增量 hash，并将已满的完整 KV 块异步落盘到 UCM 外部存储（如 `Cache|Posix`、`Posix` 等），同时在请求结束时安全收尾剩余的已提交完整块。

典型收益场景：

- **多轮对话与续写**：下一轮请求的 prompt 包含上一轮模型输出，可直接命中之前 decode 阶段落盘的块；
- **Agent / 工具调用循环**：模型输出、工具结果与后续上下文逐轮拼接，持续复用历史 decode KV；
- **长思考 / CoT 追问与回放测试**：输出长度远大于 prompt 长度时，显著减少后续请求的重复 prefill 计算。

### 收益参考（AgentX Trace）

在 AgentX 多轮 Agent trace（Ascend DeepSeek-V4.1 PD 分离）下，开启 `use_decode_offload` 的收益如下：

| 指标 | 关闭 Decode Offload | 开启 Decode Offload | 变化 |
| --- | --- | --- | --- |
| 总缓存命中率 | 98.29% | 98.49% | **+0.20 pp** |
| Prefill 计算量（Linear / MoE / FFN，computed tokens） | 368.96M | 326.18M | **-11.60%**（节省 42.78M tokens） |
| Prefill 注意力扫描开销（按 M × L 加权，Indexer / Attention） | — | — | **-15.25%**（512K–1M 区间达 **-17.22%**） |
| 端到端吞吐（预估） | — | — | Prefill 受限或 PD 均衡配比场景下预估 **+5%–8%** |

> 说明：由于基准前缀命中率已达 98.29%，原本需要重算的未命中基数仅占 1.71%（368.96M tokens）。因此命中率绝对值提升 0.20 个百分点，即等价于直接削减了约 11.60% 的 Prefill 计算量（长上下文按 M × L 加权降低 15.25%）；实际端到端吞吐收益取决于集群中 Prefill 与 Decode 的耗时占比。

本文介绍如何配置和启动 Decode 阶段 KV 落盘（包含 PD 混布与 PD 分离两种模式）。

## 前提条件与支持范围

- 已安装支持 `use_decode_offload` 的 UCM 与匹配的 vLLM / vLLM-Ascend 版本；
- 开启 `ENABLE_UCM_PATCH=1`；
- 对于混合线性注意力（HLA，如 Mamba/PLE）和滑窗注意力（FAWA）模型，推荐使用 vLLM `>= 0.35` / vLLM-Ascend `0.35.0rc1`，以获得完整的状态与块表支持。

| 部署模式 | 支持范围 | 对应 Connector | 说明 |
| --- | --- | --- | --- |
| **PD 混布（单 `UCMConnector`，`kv_role: "kv_both"`）** | UCM 支持的全部模型 | `UCMDirectConnector`、`UCMLayerWiseConnector`、`UCMCPConnector`、`UCMFAWAConnector`、`UCMHybridLinearAttentionConnector`、`UCMHybridLinearAttentionLayerWiseConnector` | 不支持该特性的 Connector（如 Lite / monitor / mock）会打印 `Decode offload is not supported by <cls>; disabling it.` 并保持关闭 |
| **PD 分离（D 侧 `MultiConnector` 包裹 `MooncakeConnectorV2` + `UCMConnector`）** | 当前仅支持 **DP8/EP8 拉起的 DeepSeek-V4.1-Flash** | `UCMFAWAConnector` | P 侧保持原有 PD + UCM 配置（无需开启 `use_decode_offload`）；仅需在 D 侧配置 `use_decode_offload: true` |

## PD 混布启用

### 1. 配置 UCM YAML

创建 `/workspace/ucm_decode_offload.yaml`，在 YAML 根节点增加 `use_decode_offload: true`（使用默认值的配置项无需显式填写）：

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"   # 按实际可写目录修改
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32

use_decode_offload: true
```

### 2. 启动服务

在 PD 混布场景下，通过 `--kv-transfer-config` 添加单个 `UCMConnector`（`kv_role: "kv_both"`）即可，无需强制开启 `--enable-prefix-caching`。模型其余启动参数与对应[模型教程](../model-tour/index.md)保持一致：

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

启动成功检查：

- 若使用 HLA Connector，Scheduler 日志会出现 `<ConnectorName> initialized (engine_keeps_decode_state=True/False)`；
- 若出现 `Decode offload is not supported by ...; disabling it.` 告警，说明当前选择的 Connector 不支持 decode offload，请检查 `use_lite` 等开关。

## 进阶：PD 分离模式（DP8/EP8 DeepSeek-V4.1-Flash）

PD 分离场景当前**仅支持 DP8/EP8 拉起的 DeepSeek-V4.1-Flash**。部署时 P 侧与 D 侧共享同一 `storage_backends` 目录：

- **Prefill（P）节点**：保持原有 PD + UCM 配置即可，**无需在 P 侧开启 `use_decode_offload`**（默认 `false`）。P 侧负责外部存储查/载（同时命中 P 侧历史的 prompt 块与 D 侧写入的 decode 块）以及落盘 prompt 块。
- **Decode（D）节点**：**只需在 D 侧 UCM YAML 中配置 `use_decode_offload: true`**，并在 D 侧启动参数中通过 `MultiConnector` 包裹 `MooncakeConnectorV2` 与 `UCMConnector`（`kv_role: "kv_consumer"`）。D 侧跳过外部查/载，仅负责将 decode 阶段生成的块落盘到共享存储。

### 1. D 侧 UCM YAML 配置

P 侧沿用原有的 UCM YAML；D 侧创建 `/workspace/d_ucm_config.yaml`，指向同一 `storage_backends` 目录并开启 `use_decode_offload: true`（D 侧作为 `kv_consumer` 不会启动 Posix GC）：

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

### 2. D 侧 `--kv-transfer-config`

D 侧需使用 `MultiConnector` 同时包裹 `MooncakeConnectorV2` 与 `UCMConnector`。**注意：`UCMConnector` 在 D 侧的 `kv_role` 与 P 侧不同**——P 侧为 `"kv_both"`，而 D 侧必须配置为 **`"kv_consumer"`**（跳过外部查询与加载，仅执行 decode 阶段落盘）：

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

P 侧配置及完整 PD 分离启动脚本、代理配置见[PD 分离部署](../capabilities/pd-disaggregation/index.md)。

### 3. 启动与运行日志检查

- **D 侧启动日志**：
  ```text
  UCMFAWAConnector running in kv_consumer decode-offload mode: skipping external lookup/load and offloading post-prompt decode blocks.
  ```
- **命中观察位置**：D 侧设计上不做外部查/载，**外部命中日志仅在 P 侧打印**。

## 注意事项与排障

- **缓存键一致性**：P/D 或重启前后的实例必须保持相同的模型权重、KV dtype、块大小和兼容并行策略，否则无法命中已有 decode 块。
- **更多配置与排障**：完整参数列表见[配置参数](../../reference/config-parameters.md)；遇到无外部命中或存储 I/O 错误时，可结合[故障排查](../../reference/troubleshooting.md)定位。
