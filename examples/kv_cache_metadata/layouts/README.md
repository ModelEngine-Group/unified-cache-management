# UCM KV Cache 存储布局图

这组图描述 UCM 三类 Connector 在 `Cache | Posix` 下的**文件 / shard 布局**，用于解释元数据 JSON 里的 `segments`、`regions`、`padding_bytes` 和 `opaque_bytes`。图不是 HBM 显存布局。

## 三类 Connector

| Connector | 模型示例 | key / shard 组织 |
| --- | --- | --- |
| `UCMDirectConnector` | GLM-5.3、MiniMax-M3 | 每层/每组一个 key；shard 内是 KV + Indexer/Scale；C8/共享层、dense 层用空槽补齐 |
| `UCMFAWAConnector` | DeepSeek-V4-Flash、V4.1-Flash | FA 与 WA 分开建文件；一个 key 一个 shard；含 Indexer/Scale、页内 padding |
| `UCMHybridLinearAttentionConnector` | GLM-5.3-Flash、Kimi-K3、Qwen3.8-27B、Qwen3.8-Flash-Next | Attention 与各 State group 分别一个 key；每列一个 shard；页面按 State 页对齐，带空槽 |

## Padding 的四种位置

| 类型 | 行为 | 说明 |
| --- | --- | --- |
| 页内 padding | 随整页写入文件 | HBM page 对齐留空，占文件但不是有效 KV |
| 空槽 padding | 不写 HBM、不传输，但占文件 | v1 固定 shard 模板中该层/组没有数据 |
| I/O 对齐 | 只占文件尾部 | shard 尾部对齐（如 4 KiB / 256 B） |
| 显式补零 | 实际写入 0 | Qwen PLE 专用列剩余空间，属于文件内容 |

整块模式不画 v1 模板空槽和每 shard 的 I/O 对齐；如果整页写入保留页内 padding（如 DSV4.1），会单独标成“页内 padding”，它不是模板空槽。

## Dtype

[8 模型 dtype 速查](dtype-table.png)

- GLM-5.3：KV int8；Indexer 按层 bf16/int8；Scale fp16。
- GLM-5.3-Flash：MLA KV/Indexer int8；Scale fp16；KDA State 为 conv bf16 + 矩阵 fp32。
- DeepSeek-V4-Flash / V4.1-Flash：KV bf16；Indexer bf16；Scale int8；V4 compressor 尾 fp32。
- Kimi-K3 / Qwen3.8-27B：KV bf16；State 为 conv bf16 + 矩阵 fp32。
- Qwen3.8-Flash-Next：QSA KV bf16；Indexer bf16；GDN State bf16+fp32；PLE bf16。

## 图

### UCMDirect

- [GLM-5.3 DCP1](ucm-direct-glm53-dcp1.png)：78 个 layerwise shard；BF16/C8/共享三类层；整块 6,979,584 B，无模板 padding。
- [GLM-5.3 DCP2](ucm-direct-glm53-dcp2.png)：并行变体；Indexer 两列翻倍，shard 118,784 → 151,552 B。
- [MiniMax-M3](ucm-direct-minimax-m3.png)：dense 0–2 无 Indexer；sparse 3–59 有 Indexer；整块 5,799,936 B。

### FAWA

- [DeepSeek-V4-Flash](fawa-dsv4-flash.png)：FA 798,720 B、WA 6,496,256 B；C4 21 层、C128 20 层、SWA g2/g3、g4 compressor。
- [DeepSeek-V4.1-Flash](fawa-dsv41-flash.png)：一个 key 544,768 B；3 个压缩页 + 1 个未压缩页；“×3”表示 3 个不同压缩页，不是副本。

### HLA

- [GLM-5.3-Flash](hla-glm53-flash.png)：Attention g0 12 shard；State g2 12、g3/g4 11；shard 11 空槽。
- [Kimi-K3](hla-kimi-k3.png)：Attention 24 shard；State 23 shard + shard 23 整段空槽。
- [Qwen3.8-27B](hla-qwen27b.png)：Attention K+V + 页内 padding；GDN State 填满 shard。
- [Qwen3.8-Flash-Next](hla-qwenfn.png)：Attention g1、GDN g2/g3/g4、PLE g5；PLE 专用列 + 11 个空槽。

## 说明

图中的条宽按字节比例绘制；同一行内统一比例，不同行分别标比例尺。字节数来自 2026-12-03 A2 model-check 的 CPU 模拟几何，具体会随 TP/PP/PCP/DCP、block 对齐、量化和模型配置变化。生产 Dump 的准确布局以服务导出的元数据 JSON 为准。
