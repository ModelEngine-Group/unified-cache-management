---
title: "UCM 设计理念及其架构"
date: 2026-12-30
authors: UCM 团队
summary: 本文介绍 UCM 的设计哲学与整体架构：为什么要把 KV Cache 外置、如何在推理系统中生效，以及 Connector、Store、Pipeline 等组件如何协作完成 KV Cache 的复用。
cover: assets/images/blog/UCM-logo.png
---

# UCM 设计理念及其架构

在大模型推理里，Prefill 阶段为输入上下文生成 KV Cache。多轮对话、长上下文推理、Coding 与多 Agent 协作有一个共同点：系统提示、工具定义、项目代码和对话历史会在连续请求中大量重复。如果每个请求都从头计算这些相同前缀，就会反复为同样的 Prefill 付费。

进程内的 KV Cache 又受限于显存容量和进程生命周期。服务重启、扩缩容或切换到另一个实例后，之前计算过的内容往往无法继续使用。UCM 的目标，就是把可复用的 KV Cache 持久化到外部存储，并在不同请求与兼容的推理实例之间共享，让“算过一次”的结果可以持续被使用。

## 设计哲学

### 1. 缓存是推理基础设施，不是附属品

UCM 不把缓存当作一个可有可无的优化技巧，而是把缓存视为推理基础设施的一部分：可持久化、可共享、可观测，也可以被容量规划。目标不只是“多缓存一点”，而是让缓存成为推理系统的一等公民。

### 2. 外置，而不是内扩

与其把所有 KV Cache 都塞进单机显存，UCM 选择把可复用的块外置到外部存储（文件系统、对象存储、共享内存等），把缓存容量从单进程资源扩展为更大的共享池。这样，缓存就能跨请求、跨进程、跨实例复用，而不再受限于单机显存与进程生命周期。

### 3. 复用优先于重算

在前缀重复的负载下，复用已有 KV Cache 的成本远低于重新 Prefill。UCM 优先查找并复用已有块；只有未命中的部分才需要计算。这样把推理延迟从“每次全量 Prefill”降为“增量 Prefill + 加载”。

### 4. 兼容而非侵入

UCM 通过引擎集成（Connector/Adapter）接入 vLLM、vLLM-Ascend、SGLang 等推理引擎，而不是要求引擎重写。Store 与 Pipeline 提供统一的存储接口，引擎侧只负责调度、缓冲区与 Attention，存储侧负责数据搬运与持久化。

### 5. 可观测与可规划

缓存是否生效、后端是否健康、容量是否充足，都应当可观测、可规划。UCM 提供指标、健康包装与 KV Cache 计算器，帮助在生产中判断缓存复用是否工作，并进行容量规划。

## 整体架构

UCM 由三类组件协作完成 KV Cache 的复用：

- **推理引擎**：拥有请求、批次、模型与设备 KV Cache，负责调度计算与缓冲区、执行 Attention、管理请求生命周期。
- **引擎集成 / Connector**：拥有钩子、布局、块标识与设备地址，负责查找可复用块、构建传输元数据、加载/保存并处理完成。
- **Store 接口与工厂**：拥有 Store 名称、配置与任务接口，负责构造后端，暴露查找、预取、传输与完成检查。
- **Pipeline**：拥有已注册的阶段组合与原生 Store 对象，负责连接存储阶段与可选的健康检查包装。
- **存储阶段**：拥有主机缓冲区或后端资源，负责在设备、主机内存、文件系统与远端存储之间搬运数据。

### 组件协作

在 KV Cache 复用路径上，引擎集成把调度信息翻译成存储操作；Store 接收块标识与传输描述，而不是推断模型结构。各组件职责分离：引擎管计算与缓冲区，集成层管块映射与传输元数据，Store 管后端构造与任务接口，Pipeline 管阶段组合，存储阶段管数据搬运。

### 复用发生在哪里

在 vLLM 中，Scheduler 侧的 Connector 查询外部块并报告额外可复用的 token 数。引擎分配目标 KV 块后，Connector 使用调度结果把 UCM 块映射到引擎块。Worker 接收该元数据并把 Store 数据加载到引擎提供的缓冲区，且加载必须在 Attention 使用数据之前完成。

引擎计算未命中的部分，Connector 提交完整块用于保存。查找、计算与存储各有独立的完成条件：找到一个块、完成其加载、完成其保存是三个不同事件。详见[请求生命周期](../developer-guide/request-lifecycle.md)。

### Store 与 Pipeline

`UcmKVStoreBaseV1` 是引擎集成使用的 Python 接口。V1 工厂当前注册 `UcmPipelineStore`。Pipeline 是一种 Store 实现，而不是每个后端都必须额外经过的一层。

在 `Cache|Posix` 组合中，Cache 拥有主机缓冲区与设备/主机传输，Posix 拥有主机/文件系统 I/O。Pipeline 加载已注册的阶段组合，名称不能随意拼装。其他组合支持 3FS、压缩或共享内存存储。选择与配置详见[缓存配置](../developer-guide/cache-configuration/index.md)。

健康包装可以阻止不健康的阶段接受新操作，但引擎集成仍负责处理未命中、传输失败与请求完成；包装本身不会重试推理请求。

### 引擎入口

| 引擎 | 入口 | 重要差异 |
| --- | --- | --- |
| vLLM / vLLM-Ascend | `ucm/integration/vllm/ucm_connector.py` | Scheduler/Worker 角色；按布局选择 direct、layerwise 或模型专用 Connector |
| SGLang | `ucm/integration/sglang/unifiedcache_store.py` | HiCache 拥有主机缓存；适配器默认 Posix，保留其他已配置的 Pipeline，并对可能的不兼容发出警告 |

统一的 Store 接口并不意味着这些引擎拥有相同的钩子或配置格式。后端扩展负责存储资源；引擎或缓存布局扩展属于集成层。继续阅读[缓存如何工作](../developer-guide/capability-principles.md)与[Store 扩展](../developer-guide/extending-store.md)。

## 为什么这样设计

UCM 的设计围绕一个核心问题：如何让算过一次的 KV Cache 在推理系统中持续复用。答案是把缓存外置、把复用前置、把存储解耦、把观测纳入。这样，缓存就能从单进程的附属品，升级为推理基础设施的一部分：持久化、可共享、可观测，也可以被容量规划。

## 从哪里开始

- 想先跑起来：从[快速开始](../user-guide/quick_start/index.md)选择安装制品、配置引擎，启动第一个接入 UCM 的服务；
- 想确认环境是否支持：查看[支持矩阵](../user-guide/support-matrix/index.md)；
- 想理解内部机制：沿[开发者指南](../developer-guide/index.md)跟踪一条请求；
- 想定位线上问题：阅读[运行与排障](../user-guide/observability/index.md)；
- 想做容量规划：使用 [KV Cache 计算器](../toolkit/kv-cache-calculator.md)。

UCM 提供 vLLM、vLLM-Ascend 和 SGLang 的集成路径。具体可安装的引擎与后端组合，以快速开始页面中的发布制品为准。
