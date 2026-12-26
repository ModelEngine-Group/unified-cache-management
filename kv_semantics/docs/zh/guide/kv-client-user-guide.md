<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KV Client 用户指南

[English](../../en/guide/kv-client-user-guide.md)

KVClient 是运行在应用进程内的异步 KV 存储客户端，ASU 是它访问的外部存储节点。框架通过 KVClient 查询、保存、加载和删除缓存块，也可以使用命令行工具 `kv-test` 单独验证连接和读写。

本指南面向首次接入的使用者和框架适配器开发者。组件职责及请求模型见 [架构设计](kv-client-design.md)。

## 导读

本指南按“本地验证、连接存储、应用接入、运行观测”的顺序展开：

1. [快速开始](#快速开始)：构建客户端，配置 FAKE 模拟存储，用 kv-test 验证基本读写。
2. [连接 M 系列存储](#连接-m-系列存储)：准备真实设备依赖，配置通信端点，验证单节点连接与读写。
3. [C++ API 接入](#c-api-接入)：通过查询和读写示例，说明任务结果、缓冲区注册及并发约束。
4. [配置参考](#配置参考)：查阅客户端、路由、连接、namespace、模型布局及测试工具配置的含义和生效范围。
5. [UCM 集成](#ucm-集成)：通过 ASUStore 和 YAML 配置将客户端接入已有 UCM 部署。
6. [性能监控与 Grafana 面板](#性能监控与-grafana-面板)：启用指标导出，配置 Prometheus 抓取并导入 Grafana 面板。
7. [排障指南](#排障指南)：采集诊断信息，定位常见错误、框架集成问题和性能瓶颈。

首次接入建议先完成前两节，再按接入方式阅读 C++ API 或 UCM 集成；配置参考可随用随查，部署后继续阅读监控与排障部分。

## 快速开始

### 构建客户端

本地验证需要 Linux、C++17 编译器、CMake 3.18 或更高版本和 Ninja，无需 ASU 或加速设备。以下命令均在 UCM 源码仓库根目录执行，产物放在 `build/kv-client`。首次配置会下载第三方依赖。

```bash
cmake -S kv_semantics -B build/kv-client -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DRUNTIME_ENVIRONMENT=simu \
  -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON
cmake --build build/kv-client -j 4
```

构建成功后，`build/kv-client/kv_test/kv-test` 为命令行工具，`build/kv-client/src` 下为客户端运行库。

KVClient 通过 Provider 适配不同的通信后端。`FAKE` 使用本地文件模拟存储，适合验证配置和读写流程；访问真实 ASU 时选择与设备环境匹配的 `AICPU` 或 `AIV`等。

| Provider | 用途 | 默认构建状态 | 额外依赖 |
| --- | --- | --- | --- |
| `FAKE` | 本地模拟存储 | ON | 无设备依赖 |
| `AICPU` | HCOMM AICPU 通路 | OFF | 匹配的 CANN/HCOMM/HIXL 环境，`ASU_HCOMM_ROOT` |
| `AIV` | AIV/UMC 通路 | OFF | `KV_CLIENT_AIV_PROVIDER_ROOT` 下的 `libumc.a` 及其运行依赖 |

上面的构建命令使用 `simu` 运行环境和 FAKE 后端。访问真实 ASU 时，使用 `ascend` 并开启对应的 Provider。当前已实现 `cuda` 运行时，需要 CUDA Toolkit（可设置 `CUDAToolkit_ROOT` 或 `CUDA_ROOT`），但必须启用 FAKE 并关闭 AICPU/AIV；它提供本地模拟所需的 CUDA 内存操作，不提供真实 ASU 传输。

### 配置本地模拟存储

将以下内容保存为 `build/kv-local.conf`。本例配置一个模拟存储节点，不需要启动服务端或创建单独的视图文件。

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
client.client_id=local-demo
wait_timeout_ms=5000
client.namespace_value_sizes=kv_test:4096
client.hash_table.type=RING_HASH
client.asu_shared_provider=0
transport.asu_ids=1
transport.provider_type=FAKE
asu_info.1=protocol=TCP,local.comm_id=127.0.0.1,port=19001

fake_backend.path=./build/kv-local-data
fake_backend.latency_us=1000
fake_backend.worker_threads=4
fake_backend.complete_immediately=false
fake_backend.namespace_value_sizes=kv_test:4096
kv.key_prefix=demo-
kv.seed=20260530
kv.value_size=4096
kv.count=4
output.path=./build/kv-local-output
```

本例中的 TCP 地址仅用于描述模拟节点，FAKE 不会向该地址发送网络请求。`complete_immediately=false` 让工具实际保存和读取文件，以便检查数据一致性。

### 验证基本读写

```bash
export KV_TEST_ASU_CLIENT_LIB="$PWD/build/kv-client/src/libkv_client.so"
export KV_TEST_ASU_TRANSPORT_LIB="$PWD/build/kv-client/src/libkv_transport.so"
export PATH="$PWD/build/kv-client/kv_test:$PATH"
export KV_TEST_CONFIG="$PWD/build/kv-local.conf"

kv-test config check
kv-test connect
kv-test store --count 4 --check
kv-test exist --count 4
kv-test retrieve --count 4 --check
kv-test delete --count 4
kv-test exist --count 4
```

写入后，`exist` 应显示 4 个 key 命中；读取时，`--check` 应报告 4 项检查通过；删除后，再次查询应显示 4 个 key 均未命中。各次命令需使用同一份配置，以保持 key、数据内容和存储目录一致。

`config check` 检查配置，`connect` 检查客户端能否初始化，读写命令检查实际操作结果。完整命令、性能测试参数及输出格式见 [kv-test 工具指南](kv-test.md)。

## 连接 M 系列存储

下面以 Ascend 环境的 AICPU 后端为例。开始前，需要准备匹配的 CANN、HCOMM、HIXL 依赖，以及已启动的 ASU KV 服务。存储管理员需提供远端地址、端口、通信协议和 namespace；本地设备的地址由设备环境提供。

使用独立目录构建真实设备版本，将 `ASU_HCOMM_ROOT` 替换为 HCOMM 安装目录：

```bash
cmake -S kv_semantics -B build/kv-client-ascend -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRUNTIME_ENVIRONMENT=ascend \
  -DBUILD_KV_CLIENT_PROVIDER_AICPU=ON \
  -DASU_HCOMM_ROOT=/path/to/hcomm
cmake --build build/kv-client-ascend -j 4
```

配置示例为 [kv_test_aicpu.conf](../../../kv_test/kv_test_aicpu.conf) 和 [kv_view_aicpu.conf](../../../kv_test/kv_view_aicpu.conf)。根据实际部署修改以下字段：

- `transport.aicpu_hcomm_protocol`：当前示例为 `ubg`，服务端必须使用匹配通路。
- `transport.aicpu_local_eid.<logical_device_id>`：对应 ACL 逻辑设备的本地 EID。
- 两份文件中的 `asu_info.<id>`：远端 EID 和连接协商服务的监听端口。
- `transport.asu_ids` 和视图 `asuIds`：保持成员一致；二进制 key 使用的 `transport.kv_ns_id` 与服务端一致。

注：未来版本 `transport.kv_ns_id` 不再作为配置项，改由视图获取。

EID 是设备通信使用的端点标识。示例选择 UBG，要求显式填写本地和远端 EID，不会自动根据 IP 查找 EID。若服务端使用 UBC_CTP，应按配置文件注释同时修改协议和两端地址；通信协议由 `transport.aicpu_hcomm_protocol` 选择。

```bash
export KV_TEST_ASU_CLIENT_LIB="$PWD/build/kv-client-ascend/src/libkv_client.so"
export KV_TEST_ASU_TRANSPORT_LIB="$PWD/build/kv-client-ascend/src/libkv_transport.so"
export PATH="$PWD/build/kv-client-ascend/kv_test:$PATH"
export KV_TEST_CONFIG="$PWD/kv_semantics/kv_test/kv_test_aicpu.conf"
kv-test config check
kv-test connect
kv-test store --count 1 --check
kv-test retrieve --count 1 --check
```

先用单节点和单条数据确认连接、namespace 和读取结果，再增加节点和批量大小。FAKE 仅验证本地模拟流程，真实设备需要单独完成上述检查。

## C++ API 接入

框架适配器通过 [kv_client.h](../../../include/kv_client.h) 和 [kv_types.h](../../../include/kv_types.h) 使用客户端。在同一 CMake 工程中，应用可链接 `kv_client` 目标；使用预构建库时，需要提供公开头文件并确保运行时能够找到客户端库及其依赖。

### 接口概览

| 操作 | 接口 |
| --- | --- |
| 创建、初始化和关闭客户端 | `CreateKvClient()`、`Init()`、`Shutdown()` |
| 查询缓存块 | `QueryAsync()` |
| 保存或加载缓存块 | `StoreAsync()` / `LoadAsync()` |
| 删除缓存块 | `DeleteAsync()` |
| 检查完成状态、获取任务结果 | `Check()` / `Wait()` / `GetFinished()` |
| 注册或注销数据缓冲区 | `RegisterRegions()` / `UnregisterRegions()` |

### 查询示例

下面是可编译的最小查询程序，配置路径由命令行传入。namespace 必须与写入方采用相同规则。

```cpp
#include <iostream>
#include "kv_client.h"

int main(int argc, char** argv)
{
    if (argc != 2) { return 2; }
    kv::KvClientConfig config;
    auto status = kv::KvClientConfig::LoadFromFile(argv[1], config);
    if (!status.ok()) { std::cerr << status.message << '\n'; return 1; }
    auto client = kv::CreateKvClient();
    status = client->Init(config);
    if (!status.ok()) { std::cerr << status.message << '\n'; return 1; }

    kv::TaskId taskId = kv::kInvalidTaskId;
    status = client->QueryAsync("demo", {kv::CacheKey::FromString("block-1")}, taskId);
    if (status.ok()) {
        kv::TaskResult result;
        status = client->Wait(taskId, 5000, result);
        if (status.ok() && result.queryResult) {
            std::cout << "prefix hits: " << result.queryResult->matchedKeyCount << '\n';
        }
    }
    if (!status.ok()) { std::cerr << status.message << '\n'; }
    auto shutdownStatus = client->Shutdown();
    return status.ok() && shutdownStatus.ok() ? 0 : 1;
}
```

查询程序可以直接加载前面的本地配置，但 `block-1` 并不是快速开始中生成的 key，未写入时返回未命中是正常结果。这个示例的 namespace 为 `demo`，写入和读取同一数据时也需使用 `demo`。

字符串 key 由客户端转换为协议使用的标识。已有二进制标识可通过 `CacheKey::FromBytes()` 传入，长度固定为 8 字节且不能全零。使用 `vllm_ascend` 或 `sglang` 时，解析出的 group、pool 和流水线阶段字段会追加到基础 namespace；未解析出这些字段时保留基础 namespace。所有读写端必须使用相同规则。

### 数据读写示例

保存或加载数据前，适配器需要分配并注册数据缓冲区。以下片段用于已初始化的客户端，所在函数返回 `kv::Status`。`deviceAddress`、`bufferBytes` 和 `deviceId` 分别为实际分配的设备地址、缓冲区字节数和逻辑设备 ID。

```cpp
kv::MemoryRegion region{kv::MemoryType::DEVICE, deviceAddress, bufferBytes, deviceId, -1};
std::vector<kv::RegisteredMemory> registered;
auto status = client->RegisterRegions({region}, registered);
if (!status.ok()) { return status; }

kv::KVBuffer entry;
entry.key = kv::CacheKey::FromString("block-1");
entry.buffer.region = registered.front().region;
entry.buffer.handle = registered.front().handle;
entry.offset = 0;

kv::TaskId taskId = kv::kInvalidTaskId;
status = client->StoreAsync("demo", {entry}, taskId);
if (status.ok()) {
    kv::TaskResult result;
    status = client->Wait(taskId, 5000, result);
    // PARTIAL_FAILED 时按原输入下标检查 result.entryStatus。
}
auto cleanupStatus = client->UnregisterRegions(registered);
return status.ok() ? cleanupStatus : status;
```

读取时，使用相同的 key、namespace 和远端 offset，为 `LoadAsync()` 提供足够大的已注册目标缓冲区。调用完成后检查状态，再使用读取的数据。查询和删除只需要 key，分别调用 `QueryAsync()` 和 `DeleteAsync()`。

### 任务状态与结果处理

一次批量操作对应一个 TaskId。`Wait()` 返回总体状态，`TaskResult.entryStatus[i]` 对应原输入的第 `i` 项。Query 的 `queryResult.exists[i]` 对应第 `i` 个 key，`matchedKeyCount` 表示从第一项开始的连续命中数。先检查操作状态，再解释命中信息；查询命中后，还需等待 Load 完成才能使用数据。

`QueryResult.valueSizes[i]` 可选地按输入顺序提供配置的逻辑字节数。通过 `client.namespace_value_sizes`（或 `KvClientConfig::namespaceValueSizes`）配置解析后的完整 namespace，例如 `demo:4096,tenant_group0_pp0:8192`；namespace 名求哈希生成 GNSID，再匹配解析后的 key。未配置任何长度时，该向量为空；配置后，未匹配的 namespace 对应 0。只在成功命中时读取长度。这是本地配置元数据，不是服务端查询出的实际长度，也不约束 Store/Load 长度或 offset。

| 接口或资源 | 约定 |
| --- | --- |
| `*Async()` | 成功只代表提交成功；失败后不使用输出 TaskId |
| `Check()` | 任务存在且未完成时返回 false。任务已完成或 TaskId 不存在时返回 true。此调用不消费任务 |
| `GetFinished(taskIds, results)` | 按输入顺序非阻塞检查，`results[i].status` 对应 `taskIds[i]`。已完成的任务返回实际结果并移除，未完成的返回 `IN_PROGRESS` 并保留，未知或已消费的 ID 返回 `TASK_NOT_FOUND`。函数返回值仅表示批量检查是否成功 |
| `Wait()` | `timeoutMs=0` 使用默认超时；返回后移除任务记录，无论结果如何都不能再次等待同一 TaskId |

### 内存管理与并发约束

缓冲区由应用分配并持有，注册操作不分配数据内存。长期使用的缓存池可以一次注册、反复提交，按以下顺序管理：

1. 分配缓冲区并调用 `RegisterRegions()`。
2. 使用返回的注册句柄提交 Store 或 Load。
3. 调用 `Wait()` 或 `GetFinished()` 获取结果，读取加载的数据前确认加载成功。
4. 所有引用任务完成或已超时返回后，将注册时返回的 `std::vector<kv::RegisteredMemory>` 传给 `UnregisterRegions()`，注销成功后再释放内存。

| 接口或资源 | 约束 |
| --- | --- |
| `KVBuffer.offset` | ASU value 内的远端偏移，不是本地 region 内偏移 |
| `KVBuffer.mrKey` | 客户端根据注册句柄填充，调用方不应手动设置 |
| 内存范围 | 每项数据的地址范围必须完整位于对应注册区域内；注册句柄不能跨客户端使用 |
| 对齐 | 只有发送给 ASU 的远端偏移（`KVBuffer.offset`，启用模型偏移映射时以映射后的值为准）必须按 512 字节对齐。本地缓冲区地址（`buffer.region.addr`）和传输长度（`buffer.region.size`）无需按 512 字节对齐。传输长度必须非零且不能超过缓冲区的实际容量。 |
| 注销 | `UnregisterRegions()` 不等待其他在途任务，调用前需确认所有引用任务已结束 |

**超时返回后的缓冲区可以回收或复用。** Client/Server 协议保证底层不再对该任务内存进行远端读写，无需额外轮询，也无需保留到客户端关闭。如果同一内存区域还被其他任务引用，仍须等待那些任务结束后才能注销。

多个业务线程可以向同一客户端提交请求。**同一个 TaskId 只能由一个线程调用 `Wait()` 或 `GetFinished()`。** 不同线程传给 `GetFinished()` 的任务列表不能包含相同的 TaskId。`GetFinished()` 返回的某项状态为 `IN_PROGRESS` 时，同一线程可以继续轮询该任务，也可以改用 `Wait()` 等待结果。任务结果只能取一次。

由统一的生命周期管理者负责初始化、内存注册和关闭，避免在任务仍引用缓冲区时注销内存。

设备计算尚未完成时，通过 `IoContext.prerequisite` 设置发送前的同步回调，确保待保存的数据已经就绪。回调在客户端工作线程执行，长时间阻塞会使后续任务等待；回调引用的事件和其他资源必须保持有效。回调返回错误时不发送 IO，抛出异常时任务返回 `INTERNAL_ERROR`。

关闭时先停止提交新请求，等待并取得需要保留的任务结果，再调用 `Shutdown()`。不要将客户端关闭代替正常的结果获取流程。

## 配置参考

### 配置文件格式与生效规则

配置文件使用 `key=value` 格式，忽略空行及以 `#` 开头的行。相对路径按**进程工作目录**解析，而不是配置文件所在目录。以下统一使用点分隔的 snake_case 字段名。

同一个文件可以包含客户端配置和工具配置。`KvClientConfig::LoadFromFile()` 读取客户端、路由及连接字段；`kv-test` 还会读取数据生成、模拟存储、输出和指标字段。直接使用 C++ API 时，不能仅调用这个加载函数就期待所有工具选项生效。

初始化后，客户端和连接参数不会自动重新加载。视图文件只在触发刷新时重新读取，编辑文件本身不会触发刷新。部分未知字段不会报错，修改后应检查实际加载的配置并验证读写。

### 客户端与路由配置

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `client.client_id` | 空 | 客户端标识 |
| `client.namespace_value_sizes` | 空 | 逗号分隔的 `解析后namespace:正整数字节数`；重复名称或无效长度报错，提供可选 Query 长度元数据 |
| `client.max_inflight_tasks` | 1024 | Client 提交队列容量 |
| `wait_timeout_ms` | 100 ms | 默认任务等待和传输超时；关闭时等待剩余任务也使用此值 |
| `client.use_batch_io_for_single_key` | true | 单条 Load/Store 仍走 batch 协议 |
| `client.asu_shared_provider` | 0 | 0：每 ASU 独立 Provider；1：共享 Provider |
| `inference.engine` | generic | `generic`、`vllm_ascend`、`sglang`；影响字符串 key 和 namespace 解析 |
| `client.hash_table.type` | RING_HASH | 常规使用 `RING_HASH` 或 `MAGLEV` |
| `client.ring_hash.virtual_node_count` | 128 | 每 ASU 的 Ring Hash 虚拟节点数 |
| `client.maglev.table_size` | 65537 | Maglev 表大小 |
| `view.config_path` | 空 | 本地视图文件，优先于其他默认来源 |
| `view_service_addrs` | 空 | 兼容字段，当前只将首项作为视图文件路径，不支持 HTTP URL |

所有访问同一批数据的客户端应使用一致的 key、namespace、节点集合和路由参数。修改路由不会迁移已有数据。

节点列表可以单独放在视图文件中，通过 `view.config_path` 指定。以下示例包含两个节点：

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
viewEpoch=1
viewId=1
asuIds=1,2
asu_info.1=protocol=TCP,local.comm_id=10.0.0.11,port=19001
asu_info.2=protocol=TCP,local.comm_id=10.0.0.12,port=19001
```

视图中的每个 ASU ID 都需要包含在 `transport.asu_ids` 中，并配置连接所需的参数。`viewEpoch` 表示版本：新旧版本都非 0 时，只有新版本更大才更新；0 表示未知版本，允许按兼容规则更新。同一节点 ID 的地址变化不会自动重建连接，需要重新初始化客户端。

### 连接与批量请求配置

下表中的任务容量、批量上限和缓冲池配置作用于每个 ASU 节点。

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `transport.asu_ids` | 空 | 至少一个 ASU ID，与视图对应 |
| `transport.provider_type` | AICPU | `FAKE`、`AICPU`、`AIV`，需已编译启用 |
| `transport.device_id` | -1 | 本地逻辑设备 ID |
| `transport.max_inflight_tasks` | 1024 | 单节点的任务容量 |
| `transport.max_error_count` | 2 | 连接连续错误阈值，要求大于 0 |
| `transport.completion_poll_spin_limit` | 16 | 连续空轮询后让出 CPU 的阈值，要求大于 0 |
| `transport.batch_load_io_num` / `transport.batch_store_io_num` | 110 / 110 | Load / Store 子批次上限 |
| `transport.delete_io_num` / `transport.query_io_num` | 254 / 256 | Delete / Query 子批次上限 |
| `transport.send_buffer_slot_size` / `transport.send_buffer_slot_num` | 4160 B / 128 | send slot 可用容量与数量 |
| `transport.flag_buffer_slot_size` / `transport.flag_buffer_slot_num` | 71 B / 4096 | flag slot 可用容量与数量 |
| `transport.kv_ns_id` | 0 | 二进制 key 的 namespace ID 来源；字符串 key 由解析规则生成 ID |

缓冲池用于发送请求和接收完成结果，与应用注册的数据缓冲区不同。首次接入可保留默认值；调整批量大小时，应同时检查服务端限制及日志中的 `effective batch limits`。

节点地址使用 `asu_info.<id>=protocol=UB,local.comm_id=<address>,port=<port>` 格式，同一节点的多个地址用分号分隔。AICPU 使用的地址和协议参数见前面的真实 ASU 接入步骤及示例配置。

### Key 与命名空间

字符串 key 和二进制 key 的 namespace 来源不同：

| key 类型 | 处理方式 |
| --- | --- |
| `CacheKey::FromString()` | 根据 `inference.engine` 解析字符串，以 `kvns` 为基础确定 namespace，并生成 key 和 namespace ID |
| `CacheKey::FromBytes()` | 保留 8 字节 key，使用 `kvns` 的哈希值作为命名空间 ID。若 `kvns` 为空，则使用首个节点配置中的 `transport.kv_ns_id`，未设置时为 0 |

`generic` 使用完整字符串作为 key。`vllm_ascend` 提取 `@group:<rank>` 和 `@pp_rank:<rank>` 字段，`sglang` 解析 `_cp<rank>_pp<rank>_<pool>` 后缀；这些字段会影响最终 namespace。接入其他框架时，如果使用自己定义的字符串 key，可以选择 `generic` 并显式设置基础 namespace。

写入、查询和读取必须使用同一规则。直接构造服务端 namespace ID 或跨语言生成 key 时，还需与客户端算法保持一致：字符串身份使用 XXH64，namespace 使用 XXH32，seed 均为 5381；key 哈希按低字节在前编码为 8 字节。

### 模型布局配置

当前包含内部模型配置解析器，以及 `glm-5.2`、`glm-5.3`、`glm-5.3-flash`、`deepseek-v4.1-flash` 的内置规格。`KvClientConfig::LoadFromFile()` 仅将 `model.*` 原样保存在 `attrs`；`KvClient::Init()` 和 kv-test `config check` 均未调用 `BuildModelConfigFromAttrs()` 或 `ResolveModelSpec()`。单独设置这些字段不会验证模型、计算传输 offset/长度，也不会启用 Store/Load 模型布局映射或填充 `namespaceValueSizes`。

内部解析器接受以下字段：

| 字段 | 默认值及解析规则 |
| --- | --- |
| `model.name`、`model.base_kvns` | 空；解析任意模型字段时必须提供 name |
| `model.block_size` | 省略时为 0，显式填写时必须为正数 |
| `model.kv_cache_dtype`、`model.indexer_kv_dtype` | 空字符串 |
| `model.pp_size`、`model.tp_size` | 1，显式填写时必须为正数 |
| `model.pp_layer_counts` | 空；PP > 1 时必填，恰好 pp_size 个正整数 |
| `model.mtp_layers` | 0，非负的物理 MTP 层数 |
| `model.use_layerwise` | true |
| `model.vllm.device_type`、`model.vllm.mamba_cache_dtype` | a5、auto；仅 vllm_ascend |
| `model.vllm.num_speculative_tokens`、`model.vllm.layerwise_max_transfer_bytes` | 0，非负；仅 vllm_ascend |
| `model.sglang.attention_backend` | flashmla；仅 sglang |
| `model.sglang.kv_layout`、`model.sglang.draft_kv_dtype` | 空；仅 sglang |
| `model.sglang.enable_encoder_swa_bounded_replay` | false；仅 sglang |

显式调用解析器时，引擎必须为 vllm_ascend 或 sglang，跨引擎字段和未知模型字段报错；整数使用严格十进制，布尔接受 true/false（大小写不敏感）或 1/0。独立的规格解析器进一步检查模型能力：SGLang 不支持 GLM-5.3-Flash；vLLM 的 GLM-5.3-Flash、DeepSeek-V4.1-Flash 需要设置 `model.use_layerwise=false` 使用 bulk 模式。其他选项约束见[配置解析器](../../../src/common/layout/model_config_parser.cc)和[规格解析器](../../../src/common/layout/model_spec.cc)。这些能力描述元数据校验，不代表已接通对应模型的端到端 IO。

### 模拟存储与测试工具配置

| 字段 | 默认值或用途 |
| --- | --- |
| `fake_backend.path` | 默认 `./kv-test-fake-backend-store`，按 `asu-<nodeId>/ns-<gnsid>/` 分目录 |
| `fake_backend.latency_us` | 默认 1000，模拟延迟，单位微秒 |
| `fake_backend.worker_threads` | 默认 4，必须大于 0 |
| `fake_backend.namespace_value_sizes` | 文件模式必填。按命名空间指定每个 Key 的完整字节数，用于判断写入是否完成 |
| `fake_backend.complete_immediately` | 默认 false；true 跳过文件 IO，读取和查询按 miss 处理 |
| `kv.key_prefix` / `kv.count` | 自动生成 key 的前缀和数量 |
| `kv.seed` / `kv.value_size` | 确定性数据种子和单项字节数；写读一致性验证需保持相同 |
| `asu.client_library_path` / `asu.transport_library_path` | 显式指定运行库路径 |
| `output.path` | 结果输出目录 |
| `metrics.enabled` / `metrics.config_path` | 启用 kv-test Prometheus 服务并指定指标定义 |
| `metrics.listen_address` / `metrics.port` / `metrics.path` | 指标服务监听地址、端口和路径 |

bench 参数和详细指标选项见 [工具指南](kv-test.md) 及 [示例配置](../../../kv_test/kv_test.conf)。使用仓库示例前，请确认 Provider 与当前构建一致；本地一致性验证应关闭立即完成模式。

kv-test 将文本 key 补零编码为八字节二进制 key，前缀和下标合计最长 8 字节，不执行 C++ 引擎字符串解析。`store/retrieve` 逐条提交并等待，`batch-store/batch-retrieve` 则一次提交全部选中条目。

## UCM 集成

UCM 提供了 ASUStore 适配器，将框架的存储操作转换为 KVClient 请求，并处理设备缓存池注册、张量布局和设备事件同步。已有 UCM 部署可参考本节；直接为 Mooncake 等框架编写适配器时，使用前面的 C++ API 即可，无需采用 UCM 的 YAML 格式。

以下为 AICPU/UBG 配置示例。完整文件见 [AICPU 配置](../../../../examples/ucm_config_asu_aicpu.yaml)，AIV 部署见 [AIV 配置](../../../../examples/ucm_config_asu.yaml)。

```yaml
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: ASU
      asu_mode: client
      asu_ids: [1]
      asu_ips: ["eid:<REMOTE_ASU_EID>"]
      asu_ports: [19001]
      asu_trans_provider_backend: aicpu
      asu_aicpu_hcomm_protocol: ubg
      asu_aicpu_local_addrs: ["eid:<LOCAL_DEVICE_0_EID>"]
      kv_ns_ids: [1]
      asu_wait_timeout_ms: 5000
      asu_query_timeout_ms: 500
enable_event_sync: true
use_layerwise: false
persist_token_threshold: 0
```

使用前替换 EID 占位符，并确认 UCM 已启用 ASUStore 和 AICPU 后端。`asu_ids`、`asu_ips` 和 `asu_ports` 按下标对应，本地地址数组按 ACL 逻辑设备 ID 排列。上例使用一个 namespace；需要区分全注意力与窗口注意力缓存的模型，应按适配器要求配置两个 namespace。设备 ID、缓存池地址和张量布局由框架集成提供，请保留框架生成的值，不要在静态 YAML 中覆盖。

| YAML 字段 | 作用与默认值 |
| --- | --- |
| `asu_config_path` | 可选客户端 `.conf`；指定后从文件读取客户端配置，不与 YAML 中对应字段逐项合并；FAKE 不支持此入口 |
| `asu_trans_provider_backend` | 默认 aicpu，可选 aiv、fake |
| `asu_shared_provider` | 默认 0，独立 Provider |
| `asu_wait_timeout_ms` | 默认 100 ms，Dump/Load 及 Transport 基础超时 |
| `asu_query_timeout_ms` | 默认 500 ms，缓存查询等待超时；查询返回 `TIMEOUT` 时，普通 Lookup 返回全未命中，前缀及反向 Lookup 返回 -1 |
| `asu_client_max_inflight_tasks` / `asu_transport_max_inflight_tasks` | 默认各 1024，分别限制客户端队列和单节点任务容量 |
| `asu_router_type` | 路由策略，所有 worker 保持一致 |
| `asu_aicpu_send_timeout_ms` | Provider 发送等待，范围 `[1, UINT32_MAX]` |

使用 vLLM 的 UCM 集成时，将 connector 设置为 `UCMConnector`，并通过 `kv_connector_extra_config.UCM_CONFIG_FILE` 传入 YAML 路径。引擎安装、模型参数和补丁应遵循对应版本的集成说明。

先确认日志中 ASUStore 初始化成功，再用相同 prompt 请求两次，检查缓存保存、加载日志及命中指标。推理请求成功本身不能证明外部缓存已生效。

## 性能监控与 Grafana 面板

KVClient 采集请求量、处理耗时和错误计数，通过 Prometheus 指标端点导出，由 Prometheus 定期抓取，再由 Grafana 展示。仓库提供 [KVClient 性能面板](../../../../examples/metrics/grafana_kv_client.json)，包含吞吐量、请求阶段耗时、节点耗时、端到端耗时和错误统计。

### 启用指标导出

**使用 kv-test 时**，将以下配置追加到测试使用的 `.conf` 文件中：

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
metrics.enabled=true
metrics.config_path=./kv_semantics/metrics/config/kv_metrics.yaml
metrics.listen_address=0.0.0.0
metrics.port=9108
metrics.path=/metrics
metrics.aggregation_interval_ms=1000
metrics.shutdown_grace_ms=200
```

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `metrics.enabled` | false | 启动指标导出服务 |
| `metrics.config_path` | 空 | 指标定义文件；未指定时使用构建时内置定义 |
| `metrics.listen_address` | 127.0.0.1 | 监听地址；供其他主机或容器抓取时，设置为可访问的网卡地址或 0.0.0.0 |
| `metrics.port` | 9108 | 监听端口，范围 1 到 65535；同一主机的多个进程需使用不同端口 |
| `metrics.path` | /metrics | HTTP 路径，必须以 `/` 开头 |
| `metrics.aggregation_interval_ms` | 1000 ms | 指标聚合周期，必须大于 0 |
| `metrics.shutdown_grace_ms` | 200 ms | 工具退出前刷新指标后保留端点的时间，不替代 Prometheus 抓取周期 |

运行持续负载，供 Prometheus 多次抓取：

```bash
kv-test bench store --configpath build/kv-local.conf \
  --duration 300 --batch-size 16 --progress
```

该命令在 5 分钟内持续写入测试数据。指标端点随 kv-test 进程启动和停止；`connect` 等短命令结束后，端点随之关闭。负载运行期间，在另一终端检查：

```bash
curl -fsS http://127.0.0.1:9108/metrics
```

输出中应包含 `kv:kv_client_*` 和 `kv:kv_transport_*`。只执行了写入时，不应以缺少读取请求序列判断采集失败。

**直接使用 C++ API 时**，`.conf` 中的 `metrics.*` 不会由 `KvClientConfig::LoadFromFile()` 启用。应用需链接 `kv_metrics_standalone`，在初始化客户端前启动独立指标服务：

```cpp
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "kv_metrics/standalone_metrics_backend.h"

kv::metrics::StandaloneMetricsConfig metricsConfig;
metricsConfig.definitionPath = "kv_semantics/metrics/config/kv_metrics.yaml";
metricsConfig.listenAddress = "0.0.0.0";
metricsConfig.port = 9108;
metricsConfig.metricsPath = "/metrics";
metricsConfig.aggregationIntervalMs = 1000;
std::string error;
if (!kv::metrics::SetUpStandaloneMetrics(metricsConfig, &error)) {
    // 将 error 返回给应用的初始化流程。
    return kv::Status::Error(kv::StatusCode::INTERNAL_ERROR, error);
}
```

此片段用于返回 `kv::Status` 的初始化函数，并需同时包含 `kv_types.h`。指标后端为进程级资源，一个进程只安装一次；未安装后端时不采集指标。停止所有客户端后，由应用统一调用 `kv::metrics::Shutdown()` 关闭独立指标服务。

**通过 UCM ASUStore 接入时**，在 `ucm_connector_config` 中设置 `enable_metrics: true`（默认值即为 true），由 ASUStore 安装 UCM 指标后端，不再启动上述独立服务。使用 vLLM 集成时，Prometheus 抓取引擎的 `/metrics` 端点；完整的 UCM 导出配置见 [UCM 指标指南](../../../../docs/docs-site/docs/zh/user-guide/observability/metrics.md)。

### 启动 Prometheus 和 Grafana

以下示例使用 Docker。已有监控服务时，直接添加抓取目标并导入面板即可。

在仓库根目录创建 `build/monitoring/prometheus.yml`：

```yaml
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: kvclient
    metrics_path: /metrics
    static_configs:
      - targets: ["<CLIENT_HOST_IP>:9108"]
```

将 `<CLIENT_HOST_IP>` 替换为 Prometheus 容器能够访问的客户端主机 IP。容器中的 `127.0.0.1` 指向容器自身，不能用于访问宿主机上的 kv-test。使用 UCM/vLLM 导出时，将抓取目标替换为引擎服务的实际地址和端口。

```bash
docker network create kv-monitoring
docker volume create kv-prometheus-data
docker volume create kv-grafana-data

docker run -d --name kv-prometheus --restart unless-stopped \
  --network kv-monitoring -p 9090:9090 \
  -v "$PWD/build/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v kv-prometheus-data:/prometheus \
  prom/prometheus

docker run -d --name kv-grafana --restart unless-stopped \
  --network kv-monitoring -p 3000:3000 \
  -v kv-grafana-data:/var/lib/grafana \
  grafana/grafana
```

已有同名网络和持久卷时复用，不需要重复创建。访问 [Prometheus 抓取目标页](http://localhost:9090/targets)，确认 `kvclient` 目标为 **UP**，再查询 `kv:kv_client_store_requests_total`。远程部署时，将链接中的 localhost 替换为监控主机地址。

### 导入 KVClient 性能面板

1. 打开 [Grafana](http://localhost:3000) 并登录。使用上述新建数据卷、未覆盖管理员配置的首次部署，账号和密码均为 `admin`，登录后按提示修改密码。
2. 添加 Prometheus 数据源，将服务 URL 设置为 `http://kv-prometheus:9090`，保存并测试连接。两个容器通过 `kv-monitoring` 网络访问。
3. 导入 [grafana_kv_client.json](../../../../examples/metrics/grafana_kv_client.json)，在面板顶部的 **Prometheus** 选择器中选择刚添加的数据源。
4. 将时间范围设置为负载运行区间，并启用自动刷新。速率与分位数计算需要多个抓取样本，应在持续负载运行后查看。

默认指标定义使用 `kv:` 前缀，例如 `kv:kv_client_task_queue_duration_seconds`。面板中的 `metric_prefix` 变量也默认为 `kv:`，并在 JSON 中隐藏；自定义导出前缀时，需在面板变量配置中修改 **Metric prefix**，保留分隔符。直方图导出为 `_bucket`、`_sum`、`_count` 序列，面板据此计算平均值和 P50/P99。

面板显示零值不代表抓取正常。若图表为空或一直为零，依次检查：进程是否仍在运行、端点是否返回指标、Prometheus 目标是否 UP、数据源和指标前缀是否匹配，以及当前时间范围内是否执行了对应操作。

## 排障指南

### 诊断信息采集

记录代码版本、构建选项、配置、Provider、设备 ID、ASU ID、namespace、请求大小和超时设置。保留客户端及服务端日志，输出 `TaskResult.status` 和各项错误信息；通过 `client_task_id`、`transport_task_id` 和 `nodeId` 查找同一请求的相关记录。

```bash
export KV_LOGGER_LEVEL=debug
# 使用 UCM 集成时，还可开启：
export UC_LOGGER_LEVEL=debug
```

### 常见故障与处理措施

| 故障现象 | 检查项 | 处理措施 |
| --- | --- | --- |
| 找不到动态库、`dlopen` 失败 | 实际构建目录、库依赖、搜索路径 | 设置 `asu.*_library_path` 或 `KV_TEST_ASU_CLIENT_LIB` / `KV_TEST_ASU_TRANSPORT_LIB`，用 `ldd` 检查依赖 |
| Provider `UNSUPPORTED` | 运行选择与编译开关是否一致 | 启用对应 Provider 并重新构建，确认实际加载的新库 |
| Init `NOT_FOUND` | 配置文件路径及节点列表 | 检查相对路径的起点；确认视图中的每个节点都有连接配置 |
| 连接失败 | 协议、设备、EID、端口和服务端状态 | 用单 ASU 的 `kv-test connect` 缩小范围，核对两端通路 |
| `RESOURCE_BUSY` | 错误信息指向客户端队列还是单节点队列 | 降低提交速率，采用有次数或时长限制的退避；检查前置回调和下游处理速度，再调整容量 |
| `TIMEOUT` | 任务等待、传输处理或发送阶段的超时 | 检查服务端是否收到请求、客户端是否收到完成结果；TaskId 已移除，不要再次等待 |
| `PARTIAL_FAILED` | `entryStatus[i]` 与原始输入 | 区分实际失败、服务端结果和后续未派发的 `CANCELED` |
| `BUFFER_NOT_REGISTERED` | 注册句柄所属客户端、地址覆盖范围 | 确认内存由当前客户端注册，设备 ID 正确，且未提前注销 |
| `BUFFER_NOT_SUPPORTED` / `INVALID_ARGUMENT` | 内存类型、传输长度、远端偏移（`KVBuffer.offset`）是否按 512 字节对齐、非零 key | 按协议修正参数，声明的长度不能超过缓冲区的实际容量 |
| 写入后读取 miss | key、namespace、路由成员及参数 | 检查所有 worker 的一致性；注意字符串和二进制 key 的 namespace 来源不同 |
| FAKE 一致性失败 | `complete_immediately`、目录、seed、长度 | 关闭立即完成，读写使用同一数据目录和生成参数 |
| 视图未生效 | 刷新日志、版本号和新节点配置 | 编辑视图文件不会主动触发刷新；同一节点 ID 的地址变化需重新初始化客户端 |
| Shutdown 耗时长 | 前置回调、发送阻塞和积压请求 | 停止提交新请求，获取任务结果，再检查尚未返回的阶段 |

Query 的 `exists` 在任务创建时全部初始化为 0，子任务返回有效查询结果后才更新对应位置。子任务未返回有效查询结果时，其对应位置保留 0，因此不能将失败请求中的 0 直接解释为 key 不存在。应先检查总体状态和逐项状态，再使用命中结果。`matchedKeyCount` 是连续前缀长度，首项未命中时即为 0，与后续命中数量无关。

### 推理框架集成故障

使用 UCM 时，若出现 `ASU KV buffer is outside registered persistent regions`，先比较框架提供的缓存池地址、大小及请求中的张量地址。该错误发生在网络发送之前，应先检查内存范围，再核对张量布局、分片大小和块大小是否与实际分配一致。

UCM ASUStore 在查询返回 `TIMEOUT` 时记录查询超时指标：普通 Lookup 返回全未命中，前缀和反向 Lookup 返回 -1。其他错误返回对应的错误状态。排查命中率下降时，应同时检查查询超时指标，区分查询超时与实际未命中。

先用 kv-test 验证单节点读写，再检查查询超时配置和 namespace；单进程验证通过后，再增加张量并行、数据并行、存储节点数量或上下文长度。

### 性能指标分析

以下分析对应仓库提供的 KVClient Grafana 面板。指标由客户端采集，Grafana 展示 Prometheus 查询结果；下表省略默认的 `kv:` 前缀和直方图后缀。

| Grafana 图表 | 主要指标 | 分析内容 |
| --- | --- | --- |
| Total Request Rate / Entry / Key Throughput | `kv_client_*_requests_total` / `kv_client_*_entries_total` | 请求速率和条目吞吐量；一次批量请求包含多项，两者含义不同 |
| Request Latency Breakdown - Average / P50 / P99 | `kv_client_task_queue_duration_seconds`、`kv_transport_task_send_call_duration_seconds`、`kv_transport_task_completion_duration_seconds` 等 | 对比排队、处理、发送和等待完成各阶段耗时 |
| Transport Send - Average / P50 / P99 | `kv_transport_node_task_send_duration_seconds` | 按节点和 worker 比较发送耗时 |
| Transport Completion - Average / P50 / P99 | `kv_transport_node_task_completion_duration_seconds` | 按节点和 worker 比较完成耗时 |
| Client Task End-to-End Average / End-to-End - Average / P50 / P99 | `kv_client_task_e2e_duration_seconds`、`kv_transport_task_e2e_duration_seconds` | 客户端与传输任务的端到端耗时 |
| Transport Error Events | `kv_transport_task_completion_timeouts_total`、`kv_transport_task_io_timeouts_total`、`kv_transport_task_connection_errors_total` | 所选时间范围内的完成超时、服务端 CQE IO 超时和连接错误事件数 |

平均值用于观察整体趋势，P99 用于观察尾延迟；各阶段 P99 不能相加作为端到端 P99。节点图表按导出的标签区分节点和 worker，没有相应标签时显示聚合序列。

排队时间长、发送和完成耗时正常时，优先检查客户端任务积压或前置回调阻塞。发送快但完成慢时，检查服务端及网络。只有某个节点变慢时，按节点 ID 对照两端日志。

后台刷新和连接恢复不会自动重试已经失败的业务请求。是否重试、重试哪些项，应由适配器根据操作语义和逐项结果决定。
