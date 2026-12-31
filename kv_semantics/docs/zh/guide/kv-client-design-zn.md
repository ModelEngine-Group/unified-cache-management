<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient 架构

[English](../../en/guide/kv-client-design.md) · [使用指南](kv-client-user-guide-zn.md) · [编译与运行](../../../README-zn.md)

KVClient 在调用方进程内执行请求。应用提供键、命名空间和内存区域，存储节点保存对应的值。
客户端决定每项操作发往哪个节点，并按输入顺序返回逐项结果，即使各节点的完成顺序不同。

![KVClient 在应用和存储节点之间的数据通路](../../assets/kv-client-architecture.svg)

图中列出了可能的调用方。客户端可独立于推理框架和 ASUStore 运行。
[Mooncake 插件](mooncake-deployment-zn.md) 是可选的适配器。

## 从请求到结果

1. `kv::CreateKvClient()` 返回独立实例。实例持有 Provider、各管理模块、Transport 和 Scheduler。
   `Init` 根据配置创建 Provider，启动数据通路，等待初始快照可用后再接收请求。
2. Scheduler 解析键和命名空间，应用已配置的模型布局，按命名空间分组路由。每个 Task 持有本次使用的快照。
   每个目标节点对应一个 SubTask，记录所属条目在输入中的位置。
3. Transport 将每个节点映射给一个 Worker。Worker 通过 SendPipeline 选定连接，取得节点额度，再从已选候选集中
   确定 QP。可合批条目数受配置、对端上限、MTU 和 QP 额度共同限制。SendPipeline 编码后按实际条目数扣额。
   一条命令可以包含多个 Task 的切片。
4. BufferManager 管理发送环和配对的响应组。非空组封组后发布给 Provider。CPU-RoCE 发送线程和
   AIV-RoCE 算子均用 SEND 提交 SQE。AIV 算子只在尝试插入时发现 SQ 窗口已满才轮询发送 CQ。
   对端用 RDMA WRITE 将响应写入已注册的响应槽。本地发送完成时，存储操作的结果仍可能未知。
5. `WriteRspLooper` 逐条结算命令，归还额度，并将结果关联到原始输入切片。`CompletionLooper` 检查
   Scheduler 持有的任务记录，上报完成的 Task。Scheduler 汇总结果，并返回本次路由使用的 epoch。

## 视图与路由

ViewManager 根据静态成员表或定期刷新的数据源生成候选快照。Transport 先准备节点队列，再由
ConnectionManager 发布版本供 Scheduler 使用。每份快照持有自己的 Router。新视图调整成员时，
已有任务仍使用原快照。调用方可把查询返回的 `TaskResult::epoch` 传入后续读取的 `IoContext::epoch`，
前提是该版本仍可用。

Router 对每个命名空间的节点 ID 排序并去重。CRC32-IEEE 的输入依次为二进制键和小端序命名空间 ID。
实例通过[路由配置](kv-client-user-guide-zn.md#路由配置)选择算法。

| 策略 | 选路规则 |
| --- | --- |
| 一致性哈希环 | 从哈希值起查找第一个不小于该值的虚拟节点。超过末尾时回到第一个节点。 |
| Maglev | 按各成员的置换序列轮流填满质数长度的表，以哈希值对表长取模查找节点。 |
| 连续块亲和 | 每 K 个条目为一组，按首键通过哈希环或 Maglev 选路，整组发往同一节点。末组可不足 K 个。 |
| 批次 Top‑K 亲和 | 根据有序批次的指纹为成员打分，再将每个键哈希到排名前 K 的候选节点中。候选数不超过成员数。 |

两种亲和策略都依赖批次。改变条目顺序或批次边界可能改变同一个键的目标节点。
需要独立访问单个键时，使用一致性哈希环或 Maglev。

## 流控与恢复

节点额度限制同时在飞的目标节点数。实例级 WQE 额度按命令计，QP 额度按队列上的条目计。
发送组填满、完整轮询一轮后没有可继续组包的 IO，或实例 WQE 额度耗尽时，Worker 封存非空组。
申请节点额度即将阻塞时，共享的额度管理逻辑会判断其余 Worker 能否继续推进。响应槽与命令保持配对，直至结算。

新选路会排除 Draining 的 QP。此前已选路的批次仍按原路径记账，收到响应或确认失败后结算。
选路对象仍持有连接或已扣额度还未归还时，不能释放该连接。CPU-RoCE Provider 还会检查 CQ 排空情况。
只有对端明确因繁忙拒绝整条命令时，原 Worker 才能按配置的延迟重新提交。调用方等待超时会消费任务 ID，
仍在执行的设备 IO 可继续完成。

## 内存与退出

应用管理业务内存，并在任务完成前保持注册。一个注册区可以覆盖多个条目，每条的地址和长度必须在注册范围内。
CPU-RoCE 和内存模拟后端支持主机内存和锁页主机内存。AIV-RoCE 在所选设备上注册 HBM，
需保留 ACL 上下文直到客户端退出完成。实例退出时先停止接收请求，排空已有工作并停止 Transport，
再断开连接并释放 Provider 内存。参阅[异步调用与内存生命周期](kv-client-user-guide-zn.md#异步调用)。
