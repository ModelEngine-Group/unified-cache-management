<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient 使用指南

[English](../../en/guide/kv-client-user-guide.md) · [编译选项](../../../README-zn.md)

## 快速开始

在 `kv_semantics/` 目录执行以下命令。需要 C++17 工具链和 CMake 3.18 或更高版本。
`ctest --test-dir` 需要 CMake 3.20 或更高版本，也可以在构建目录中运行 `ctest --output-on-failure`。
CPU-RoCE 构建需要 libibverbs 头文件和匹配的库。只使用内存模拟后端时，可设置
`-DKVCLIENT_ENABLE_CPU_ROCE=OFF`，省去这项依赖。

```sh
cmake -S . -B build/kvclient -DBUILD_UNIT_TESTS=ON -DKVCLIENT_ENABLE_CPU_ROCE=ON
cmake --build build/kvclient --parallel
ctest --test-dir build/kvclient --output-on-failure
build/kvclient/kvclient_roundtrip examples/host.cfg
```

[示例程序](../../../examples/roundtrip.cc) 注册内存后依次写入、查询、读取和删除对象。
成功时输出 `round trip OK`、读取值和 epoch。示例使用[主机配置](../../../examples/host.cfg)，
无需外部存储服务。`FAKE` 后端只在同一客户端实例内保留数据。

应用包含 [kv_types.h](../../../include/kv_types.h)
和 [kv_client.h](../../../include/kv_client.h)，链接 `kv_client`。[kv-test](kv-test-zn.md) 是独立工具。

## 配置客户端

文件方式先调用 `kv::KvClientConfig::LoadFromFile(path, config)` 并检查返回状态，再调用 `Init`。
也可以在 C++ 中直接填写 `KvClientConfig`。`attrs` 保存实例配置，`transportConfigs` 保存节点、
端点和各节点提供的命名空间。建议显式设置 `provider.type`。`memory.type` 可设置为 `host`、
`cuda` 或 `ascend`。CPU-RoCE 支持这三种内存后端。选择 `cuda` 或 `ascend` 时，应用设备区由 CPU
RoCE verbs 设备注册，网卡和驱动必须支持 `MemoryRegion::addr` 对应的 peer-memory。
CUDA-RoCE 和 UB Provider 仍只保留接口并返回 `UNSUPPORTED`。
昇腾设备可通过 `memory.device.type` 预留选择 `auto`、`a2`、`a3` 或 `a5`，默认值为 `auto`。

当前启用的组合是 `provider.type=FAKE` + `memory.type=host`、
`provider.type=cpu_roce` + `memory.type=host`、`cuda` 或 `ascend`，以及 `provider.type=aiv_roce` +
`memory.type=ascend`。`cuda_roce` + `cuda`、`aiv_ub` + `ascend` 和 `aicpu_ub` +
`ascend` 只保留接口并返回 `UNSUPPORTED`，其他 Provider 与 memory 组合会被拒绝。
部署配置中请显式写出 `memory.type`。

CPU-RoCE 使用加速器内存时，CPU 发送端的通信环仍放在主机内存中，应用缓冲区通过
`memory.type=cuda` 或 `memory.type=ascend` 选择后端。对应运行时可用时，后端使用 CUDA 或 ACL 锁页主机内存分配
CPU 通信环。设备指针填写在 `MemoryRegion::addr`，同时用于线上的命令和
verbs 注册。没有 peer-memory 支持的机器会在注册时返回 `BUFFER_NOT_SUPPORTED`，不能把它当作加速器路径成功。
真实设备指针注册成功才表示直 DMA 能力可用。主机与设备地址别名需要
特定 Provider 的映射机制，CPU verbs 后端不接受这种别名。

示例文件按节组织，含 `[SrcConfig]` 和 `[DstConfig]`。每个源地址使用
`srcIpConfig = ip,port,master|slaver,gidIndex,rocePort`。每个目的端点使用
`dstIpConfig = ip,port,nodeId`，在 `kvns` 中列出该目标组服务的命名空间。
平铺格式也可以直接列出节点和端点。省略 `kvns` 或将其设为空时，节点会加入默认的
`HashNamespace("")` 路由。

```ini
provider.type = FAKE
wait_timeout_ms = 5000
kvns = demo
transport.asu_ids = 1,2
asu_info.1 = 127.0.0.1:8001
asu_info.2 = 127.0.0.1:8002
client.hash_table.type = RING_HASH
client.ring_hash.virtual_node_count = 20
max.inflight.wqe = 64
sge.group.capacity = 32
```

同一文件只用一种目标节点格式。平铺格式也可用 `view.config_path` 指定单独的成员文件，
其中填写 `asuIds` 和 `asu_info.<id>`。主配置也指定了节点列表时，两个列表必须一致。
所有参与 IO 的命名空间都必须有视图成员。缺少命名空间会使路由失败。
使用文件更新动态视图时，设置 `view.mode=1` 和 `view.file`。源文件必须可读，
并包含 epoch、节点和命名空间成员关系。只提供种子地址无法取得文件视图。

### 路由配置

下表的属性可直接写入 `config.attrs`，也可在文件中加上 `client.` 前缀。
访问同一批键的客户端应使用一致的配置。

| 属性 | 作用 |
| --- | --- |
| `hash_table.type` | 默认 `RING_HASH`。还可选 `MAGLEV`、`CONTIGUOUS_BLOCK_AFFINITY`、`BATCH_TOPK_AFFINITY`。 |
| `ring_hash.virtual_node_count` | 每个成员的虚拟节点数。优先使用显式指定的 `dht.virtual.node.num`，默认 20。 |
| `maglev.table_size` | 查找表长度。非质数回退为 65537。 |
| `contiguous_block_affinity.block_count` | 每块的键数，由块内首键决定归属。默认 1。 |
| `contiguous_block_affinity.full_spread_type` | 各块的底层选路策略，可选 `RING_HASH` 或 `MAGLEV`。 |
| `batch_topk_affinity.top_k` | 同一命名空间内一个有序批次的候选节点数。默认 1，最多为成员数。 |

块大小和 Top‑K 为零时按 1 处理。为兼容配置，解析器接受 `dynamic_adjust_enabled`，
当前没有自动调整流程。使用亲和策略时，写入、查询、读取和删除应保持相同的批次边界和条目顺序。
需要任意组合批次时，使用一致性哈希环或 Maglev。

### 键与模型布局

`CacheKey::FromBytes` 接收 8 字节 `BinaryKey`。`CacheKey::FromString` 根据引擎解析键的标识，
再用 XXH64 计算哈希。读写使用同一种键表示。引擎可能根据组件和流水线并行编号派生命名空间，
需要在视图中列出对应的存储命名空间。协议为键预留 16 字节槽，未用部分清零。
实际对端需要支持 SDK 的 8 字节键长。

固定逻辑大小可用 `client.namespace_value_sizes=demo:4096,other:8192` 或
`namespaceValueSizes` 配置。按模型布局映射偏移时，设置 `client.enable_offset_mapping=true`，
并提供 `inference.engine`、`model.name`、`model.base_kvns`、正数 `model.block_size` 和模型的几何参数。
`model.pp_size` 大于 1 时，在 `model.pp_layer_counts` 中逐个列出各流水线阶段的层数。
参阅[可用字段](../../../src/common/layout/model_config_parser.cc)和[模型规格](../../../src/common/layout/model_spec.cc)。
客户端在初始化时校验模型。应用传入逻辑偏移，客户端在下发前执行命名空间重映射和偏移对齐。
无效的偏移或长度会导致校验失败。

## 异步调用

下面的函数查询一个空的内存模拟客户端。查询执行成功时，键仍可能未命中。
存在查询结果时，通过 `result.queryResult->exists` 检查每个键是否命中。

```cpp
#include "kv_client.h"

kv::Status Query(kv::TaskResult& result)
{
    kv::KvClientConfig config;
    config.attrs["provider.type"] = "FAKE";
    config.attrs["kvns"] = "demo";
    config.defaultWaitTimeoutMs = 5000;
    auto client = kv::CreateKvClient();
    auto status = client->Init(config);
    if (!status.ok()) { return status; }
    kv::TaskId id{};
    status = client->QueryAsync("demo", {kv::CacheKey::FromString("block")}, id);
    if (status.ok()) { status = client->Wait(id, 0, result); }
    const auto shutdown = client->Shutdown();
    return status.ok() ? shutdown : status;
}
```

| 操作 | 调用方注意事项 |
| --- | --- |
| `RegisterRegions` | 保存返回的注册句柄，确保每个子区间都在注册范围内。CPU-RoCE 选择 `host` 时使用主机或锁页主机内存，选择 `cuda` 或 `ascend` 时使用能被 RoCE 网卡注册的设备内存。AIV-RoCE 使用设备内存。 |
| `StoreAsync` / `LoadAsync` | 每个键提供包含句柄、地址、长度和偏移的 `KVBuffer`。数据和前置回调捕获的资源需要在操作完成前保持有效。 |
| `QueryAsync` | `PREFIX` 统计连续前缀命中，`REVERSED` 统计连续后缀命中，`EXACT` 统计全部命中，包含重复条目。 |
| `DeleteAsync` | 等待完成并检查每个条目的状态，尤其是返回 `PARTIAL_FAILED` 时。 |
| `Check` / `GetFinished` | `Check` 不消费结果，遇到未知 ID 也返回 true。`GetFinished` 消费已完成结果，对未完成的条目返回 `IN_PROGRESS`。 |
| `Wait` | 每个 ID 仅允许一个结果消费者。超时值传 0 表示使用配置的默认值。等待超时会消费 ID，设备 IO 仍可能继续。 |
| `UnregisterRegions` / `Shutdown` | 待传输完成后再注销内存。若等待超时，保留缓冲区直至客户端完成排空。 |

提交成功表示已获得任务 ID，传输结果需等到任务完成后才能确定。
`LoadAsyncWithConsistence` 为预留接口，返回 `UNSUPPORTED`。
如需复用查询时的视图，在该版本仍可用时，把 `result.epoch` 传给后续读取的 `IoContext::epoch`。

## 指标

应用可通过 `kv::metrics::InstallBackend` 安装进程级指标后端。
[指标接口](../../../metrics/include/kv_metrics/metrics.h)和[指标定义](../../../metrics/config/kv_metrics.yaml)
说明了计数器及其单位。例如，通过 `kv_client_store_requests_total` 和
`kv_client_store_entries_total` 可估算每次提交的平均条目数。
排查请求失败时，同时检查提交错误和 `kv_client_wait_errors_total`。指标的导出或收集方式由应用选择。

## RoCE 与故障排查

构建时启用 verbs 后，才能使用 `provider.type=cpu_roce`。按部署环境核对源 IP、GID 索引、
HCA 端口和对端协商端口。启动应用前先检查设备访问权限和内存注册限额。
[软件 RoCE 指南](../../../tests/rxe/README-zn.md) 用于在本地验证协议流程。
物理网卡选择、对端协商、DMA 可见性和断链恢复还需在目标集群验证。

使用 [AIV-RoCE](../../../README-zn.md#aiv-roce) 时，在构建时启用 `KVCLIENT_ENABLE_AIV_ROCE`，
配置 `provider.type=aiv_roce`。先初始化 ACL，确保 `transport.device_id`、ACL 上下文和 HBM
分配使用同一逻辑设备。分别检查主机 TCP 和 NPU RoCE 的连通性。客户端退出失败时仍需保留 HBM。

- `NOT_FOUND` 时检查命名空间成员、epoch 和节点地址。
- `BUFFER_NOT_REGISTERED` 时检查句柄、注册生命周期和子区间。
- `TIMEOUT` 时区分上层等待上限、路由不可用时的 `io.send.timeout.ms` 和提交后的响应期限。
  记录任务 ID、epoch 和相关路径。
- `UNSUPPORTED` 时检查已启用的后端、内存类型和对端键长。两种 UB 后端均未启用。
  启动前可通过 `KV_LOG_LEVEL` 调整客户端日志级别。
