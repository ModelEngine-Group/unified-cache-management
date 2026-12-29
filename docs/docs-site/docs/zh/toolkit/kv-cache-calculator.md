---
template: calculator.html
---

# KV Cache 容量计算器

KV Cache 计算器根据模型结构、token 数、批大小和并行配置估算 KV 数据的内存占用。它直接在浏览器中计算，无需启动模型，适合在部署前评估上下文长度和并发请求带来的容量需求。

适合在以下情况下使用：

- 增加上下文长度或批大小前，估算需要为 KV Cache 预留多少内存。
- 调整 KV 数据类型或 TP/DP 配置时，比较页面公式下的单卡与集群 KV 容量。
- 已知可分配给 KV Cache 的内存预算时，反算可容纳的 token 总量。
- 对比 vLLM、Atlas A2/A3 上的 vLLM-Ascend 与 Ascend 950（A5）上的 vLLM-Ascend，包括不同机型对应的块大小与 KV Cache 布局差异。

模型目录覆盖用户指南中的主要系列——DeepSeek V3/V3.1/V3.2/V4/V4.1、Qwen2.5/Qwen3/Qwen3.5/Qwen3.6/Qwen3.8/Qwen4、GLM、Kimi、MiniMax 与 Llama。选择模型系列与具体模型，设置执行参数后，可查看容量结果和计算公式。反算 token 容量时，请填写扣除模型权重、运行时开销和预留空间后可用于 KV 的内存。结果按页面中的模型公式估算，实际部署仍需核对引擎的 KV 布局与 TP 分片或复制方式。

计算器对标准模型与混合模型使用统一的模型选择器，输入项会随模型自动调整。计算器会跟随文档网站语言；使用页面顶部语言选择器即可在中文与英文之间切换。对混合模型，计算器会按所选引擎/平台的能力计算（例如 DeepSeek V4 的页表以及 A2/A3 与 A5 的缓存格式差异），并分别展示 HBM 占用与 UCM dump 落盘量。公式参考下方可展开 **Ascend Atlas A2/A3 vs A5 (950): KV cache layout changes** 查看主要差异。
