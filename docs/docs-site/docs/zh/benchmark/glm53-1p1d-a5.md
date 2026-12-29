# AISBench性能测试——使用UCM的GLM5.3+A5四机1P1D

本文记录在 A5 四机（每节点八卡，共 4 节点）上，以 1P1D（单 Prefill 实例 + 单 Decode 实例）PD 分离架构部署 GLM5.3 并启用 UCM 后，使用 AISBench 进行性能测试的基线。部署方式参照[模型教程](../user-guide/model-tour/vllm/glm/glm-5.3.md)的 A5 小节，指标定义见 [AISBench](aisbench.md)。

## 基准测试结果

### 性能测试

测试基于 **vLLM-Ascend 0.34rc**，按 1P1D、四机 PD 分离部署，使用 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix) 压测。覆盖 64K/128K/256K 三档输出长度（输入长度均为 1K）与 90%/95%/97% 三档缓存命中率，共九组。

### 详细性能数据

| 输出长度 | 输入长度 | 缓存命中率 | 并发数 | TTFT Avg (ms) | TPOT Avg (ms) | QPS | E2E 吞吐 (tokens/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64K | 1K | 90% | 64 | 10595.6 | 12.4 | 2.5431 | 169302.274 |
| 64K | 1K | 95% | 76 | 10132.8 | 12.5 | 3.0228 | 201233.3673 |
| 64K | 1K | 97% | 60 | 10115.4 | 12.3 | 2.4197 | 161086.5869 |
| 128K | 1K | 90% | 32 | 11510 | 12.6 | 1.216 | 160638.126 |
| 128K | 1K | 95% | 34 | 10076 | 12.7 | 1.374 | 181491.9101 |
| 128K | 1K | 97% | 28 | 10663 | 12.2 | 1.133 | 149683.813 |
| 256K | 1K | 90% | 12 | 11202 | 12.8 | 0.467 | 122860.2318 |
| 256K | 1K | 95% | 12 | 10470 | 13 | 0.482 | 126918.8283 |
| 256K | 1K | 97% | 11 | 10197 | 12.8 | 0.452 | 118864.5454 |

## 测试环境概述

| 项目 | 配置/参数 |
| --- | --- |
| 模型 | GLM5.3-w8a8c8-mxfp8 |
| 硬件平台 | 4 × A5 节点（Prefill 与 Decode 各占两节点） |
| 部署架构 | PD 分离（1P1D） |
| 并行策略 | P：MLA：PP2+TP8，MoE：EP16+TP1；D：MLA：DP16+TP1，MoE：EP16+TP1 |
| 推理引擎 | vLLM-Ascend 0.34rc |
| 压测脚本 | [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix) |
| 测试基准 | AISBench |
