<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# kv-test 命令行工具

[English](../../en/guide/kv-test.md) | [KV Client 用户指南](kv-client-user-guide.md)

`kv-test` 是验证 ASU KV 客户端通路的命令行工具，支持本地冒烟测试、基本请求验证、数据一致性检查和简单的性能指标采集。

工具读取一个键值配置文件，通过轻量代理加载 ASU 客户端运行库，调用库导出的客户端配置解析器，再从同一文件读取 kv-test 专用选项。

## 构建与环境

`kv-test` 的构建定义位于 `kv_semantics/kv_test/CMakeLists.txt`。`kv_client` 和 `kv_transport` 分别构建为动态库，由工具在运行时通过 `dlopen` 加载。

使用 FAKE Provider 进行本地独立构建：

```bash
cmake -S kv_semantics -B build-kv-test -DBUILD_UNIT_TESTS=OFF -DRUNTIME_ENVIRONMENT=simu -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON
cmake --build build-kv-test --target kv_transport kv_client
cmake --build build-kv-test --target kv-test
```

Provider 在构建时选择：

| CMake 选项 | 默认值 | 额外依赖 |
| --- | --- | --- |
| `BUILD_KV_CLIENT_PROVIDER_AICPU` | `OFF` | 匹配的 CANN/HCOMM/HIXL 环境及 `ASU_HCOMM_ROOT` |
| `BUILD_KV_CLIENT_PROVIDER_FAKE` | `ON` | 无 |
| `BUILD_KV_CLIENT_PROVIDER_AIV` | `OFF` | 通过 `KV_CLIENT_AIV_PROVIDER_ROOT` 查找的 `libumc.a` |

当前也已实现 `RUNTIME_ENVIRONMENT=cuda`，需要 CUDA Toolkit（可设置 `CUDAToolkit_ROOT` 或 `CUDA_ROOT`）。CUDA 模式必须启用 FAKE 并关闭 AICPU/AIV，尚不提供真实 ASU 传输 Provider。

`transport.provider_type` 指定的 Provider 必须已编译到 `kv_transport`。例如，真实 AIV 测试需要：

```bash
cmake -S kv_semantics -B build-kv-test -DBUILD_UNIT_TESTS=OFF -DRUNTIME_ENVIRONMENT=ascend -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON -DBUILD_KV_CLIENT_PROVIDER_AIV=ON -DKV_CLIENT_AIV_PROVIDER_ROOT=/path/to/aiv/provider
```

也可从仓库根目录调用辅助脚本构建 Ascend 版本：

```bash
bash kv_semantics/kv_test/build.sh
```

若动态链接器搜索路径中找不到运行库，设置配置中的 `asu.client_library_path` 和 `asu.transport_library_path`，或环境变量 `KV_TEST_ASU_CLIENT_LIB` 和 `KV_TEST_ASU_TRANSPORT_LIB`。

对于上述独立构建，在仓库根目录执行：

```bash
export KV_TEST_ASU_CLIENT_LIB="$PWD/build-kv-test/src/libkv_client.so"
export KV_TEST_ASU_TRANSPORT_LIB="$PWD/build-kv-test/src/libkv_transport.so"
export PATH="$PWD/build-kv-test/kv_test:$PATH"
```

示例环境脚本：

```bash
source kv_semantics/kv_test/set_kvtest_env.sh
```

需要让 `KV_TEST_CONFIG` 和 `PATH` 在当前 shell 生效时，使用 `source`。直接执行 `./set_kvtest_env.sh` 只修改脚本进程的环境，不影响调用方 shell。

仓库提供的示例配置：

```text
kv_semantics/kv_test/kv_test.conf
```

示例视图文件：

```text
kv_semantics/kv_test/kv_client_view.conf
```

`view.config_path`、`fake_backend.path`、`output.path` 等相对路径均按进程工作目录解析，而非配置文件所在目录。仓库示例假定从仓库根目录执行命令。

## 命令格式

```bash
kv-test <command> [options]
kv-test <command> --help
kv-test --help
kv-test --version
```

`--configpath <path>` 为本次执行指定配置文件；省略时使用 `KV_TEST_CONFIG`。除 `--help` 和 `--version` 外，未通过这两种方式指定配置会导致命令失败。

命名约定：

- CLI 命令和长选项使用 kebab-case，如 `batch-store`、`power-cycle`、`--batch-size`、`--read-ratio`。
- 配置键使用点分隔的 snake_case，如 `bench.read_ratio`、`limits.memory_max_bytes`、`transport.asu_ids`。
- 底层解析器可能保留兼容拼写，但工具帮助、文档、示例和生成的配置统一使用上述规范形式。

| 命令 | 当前行为 |
| --- | --- |
| `connect` | 初始化客户端后退出 |
| `config check` | 加载配置，验证工具的固定行为约束，打印选定配置后退出 |
| `version` | 打印 `kv-test version <value>`，版本值来自 `version.ini` |
| `store` | 每个条目调用一次 StoreAsync，等待结果后再提交下一条 |
| `retrieve` | 每个条目调用一次 LoadAsync，等待结果后再提交下一条 |
| `delete` | 通过一次客户端调用删除全部选中 key |
| `exist` | 执行逐 key 查询并打印存在性汇总 |
| `batch-store` | 通过一次客户端调用保存全部选中条目 |
| `batch-retrieve` | 通过一次客户端调用读取全部选中条目 |
| `power-cycle prepare` | 与 `batch-store` 等写入命令使用相同执行通路 |
| `power-cycle verify` | 使用读取通路，并始终执行数据一致性检查 |
| `bench` | 按固定间隔异步提交 `store`、`retrieve`、`batch-store`、`batch-retrieve` 或 `mix` 性能测试 |

## 通用选项

支持 `--option value` 和 `--option=value` 两种格式。

| 选项 | 说明 |
| --- | --- |
| `--configpath <path>` | 本次配置文件，覆盖 `KV_TEST_CONFIG` |
| `--help`、`-h` | 打印通用或命令专用帮助 |
| `--version` | 打印版本，不接受位置参数 |
| `--check` | 在支持的命令中启用一致性检查 |
| `--timeout <ms>` | 覆盖本次执行的 `wait_timeout_ms` |
| `--output <path>` | 覆盖 `output.path` |
| `--progress` | `bench` 每个测量秒输出一行进度 |

## Key 选择

每个命令最多使用一种 key 选择方式：

工具将文本 key 直接补零编码为八字节二进制 key，使用 `CacheKey::FromBytes()`。包含前缀和十进制下标在内的完整 key 最长为 8 字节，且不能编码为全零。与 C++ 字符串 key 接口不同，kv-test 不对任意长度字符串求哈希，也不执行引擎字符串解析。

| 选择方式 | 说明 |
| --- | --- |
| `--key <key>` | 选择一个 key |
| `--keys <k1,k2,...>` | 逗号分隔的 key，不允许空项 |
| `--keys-file <path>` | 从文件读取逗号或换行分隔的 key，不允许空项 |
| `--count <n>` | 从 0 开始生成 `n` 个 `<kv.key_prefix><index>` |
| `--prefix <p> --key-start <n> --key-end <n>` | 在闭区间 `[key-start, key-end]` 生成 `<prefix><index>` |

`--prefix`、`--key-start`、`--key-end` 必须一起提供，且起点不大于终点。按数量生成时必须配置 `kv.key_prefix`；需要 value 的命令还必须配置 `kv.value_size`。

## 数据生成

普通命令根据 key、seed 和 value 大小生成确定性数据。`delete` 和 `exist` 只使用 key，不分配 value 缓冲区。

生成器使用 FNV-1a 风格的种子混合及 SplitMix64 字节生成算法，一致性摘要为 CRC64-ECMA 十六进制字符串。

`bench` 使用独立的数据生成规则：

- `kv.key_prefix` 为空时，前缀默认为 `b`。
- value 字节使用 `(index + byteIndex + seed) & 0xFF` 填充。
- key 数量至少为 `concurrency * entries_per_operation * 16`。

## 配置文件

格式为 `key=value`，忽略空行和以 `#` 开头的行；当前实现不使用 YAML。

```ini
client.client_id=kv-test-client-0
wait_timeout_ms=5000
# 无法自动找到运行库时，可显式设置路径。
# asu.client_library_path=/path/to/libkv_client.so
# asu.transport_library_path=/path/to/libkv_transport.so

fake_backend.path=./kv-test-fake-backend-store
fake_backend.latency_us=1000
fake_backend.worker_threads=4
fake_backend.complete_immediately=false
fake_backend.namespace_value_sizes=tenant-a:4096,tenant-b:8192

view.config_path=./kv_semantics/kv_test/kv_client_view.conf
client.namespace_value_sizes=tenant-a:4096,tenant-b:8192
client.use_batch_io_for_single_key=true
client.hash_table.type=RING_HASH
client.ring_hash.virtual_node_count=128
client.asu_shared_provider=0

transport.asu_ids=1,2,3
transport.provider_type=FAKE
transport.device_id=0
asu_info.1=protocol=TCP,local.comm_id=127.0.0.1,port=19001
asu_info.2=protocol=TCP,local.comm_id=127.0.0.1,port=19002
asu_info.3=protocol=TCP,local.comm_id=127.0.0.1,port=19003

kv.key_prefix=k
kv.seed=20260530
kv.value_size=4096
kv.count=16

limits.memory_max_bytes=4294967296

bench.io_size=4096
bench.io_interval_us=1000
bench.concurrency=1
bench.duration_sec=10
bench.warmup_sec=1
bench.read_ratio=50
bench.write_ratio=50
bench.batch_size=16

output.path=./kv-test-output
output.realtime_file_max_bytes=104857600
```

### ASU 客户端字段

使用包含 `client.`、`transport.` 前缀的完整规范键名。Router 内部属性（如 `hash_table.type`）不能作为独立文件键。下表省略兼容别名。

| 字段 | 说明 |
| --- | --- |
| `client.client_id` | 客户端标识 |
| `client.namespace_value_sizes` | 逗号分隔的 `命名空间:字节数` 列表，提供 Query 长度元数据。文件模式 FAKE 必填，按 `kv.value_size`（压测用 `bench.io_size`）选择唯一匹配的命名空间。查询、删除时使用与写入相同的大小。 |
| `client.max_inflight_tasks` | 客户端提交队列容量，并非全部未完成任务总数 |
| `client.use_batch_io_for_single_key` | 单条 Load/Store 使用 batch 协议，默认 true |
| `client.asu_shared_provider` | 0：每个 Transport 独立 Provider；1：共享 Provider |
| `view_service_addrs` | 兼容列表；默认实现仅将第一项作为本地视图文件路径，不支持 HTTP 服务地址 |
| `view.config_path` | 默认 ConfigFileViewServer 读取的文件 |
| `wait_timeout_ms` | Client Wait/drain 默认超时及初始传输超时，单位毫秒 |
| `client.hash_table.type` | 常规支持的 Router 为 RING_HASH 和 MAGLEV |
| `client.ring_hash.virtual_node_count` | 每 ASU 的 Ring Hash 虚拟节点数 |
| `client.maglev.table_size` | Maglev 查找表槽位数 |
| `client.contiguous_block_affinity.block_count` | 连续块亲和数量；属于解析器选项，超出本文常规 Router 支持范围 |
| `client.contiguous_block_affinity.full_spread_type` | 连续块亲和使用的底层全分散 Router |
| `client.contiguous_block_affinity.dynamic_adjust_enabled` | 解析动态调整开关，不代表具有完整动态控制面 |
| `client.batch_topk_affinity.top_k` | batch top-k 亲和候选 ASU 数，超出本文常规 Router 支持范围 |
| `client.batch_topk_affinity.dynamic_adjust_enabled` | batch top-k 亲和的动态调整开关 |
| `transport.asu_ids` | 创建传输配置的 ASU ID，逗号分隔 |
| `transport.provider_type` | AICPU、FAKE 或 AIV，需在构建时启用 |
| `transport.device_id` | 本地逻辑设备 ID；AICPU 优先使用调用方当前 ACL 设备 |
| `transport.max_inflight_tasks` | 每个 Transport 的任务容量 |
| `transport.max_error_count` | 进入 drain 前的连续通道失败阈值 |
| `transport.completion_poll_spin_limit` | 让出 CPU 前的空完成轮询次数 |
| `transport.batch_load_io_num` | batch-load 子批次最大条目数，服务端能力可能进一步降低上限 |
| `transport.batch_store_io_num` | batch-store 子批次最大条目数，服务端能力可能进一步降低上限 |
| `transport.delete_io_num` | delete 子批次最大 key 数 |
| `transport.query_io_num` | query 子批次最大 key 数 |
| `transport.send_buffer_slot_size` | 发送缓冲槽字节数 |
| `transport.send_buffer_slot_num` | 发送缓冲槽数量 |
| `transport.flag_buffer_slot_size` | 响应/flag 缓冲槽字节数 |
| `transport.flag_buffer_slot_num` | 响应/flag 缓冲槽数量 |
| `asu_info.<id>` | 单个 ASU 的端点配置，多个端点用分号分隔 |
| `inference.engine` | key 和 namespace 解析规则，默认 `generic`；支持区分大小写的 `generic`、`vllm_ascend`、`sglang`，其他值打印警告并采用 generic |
| `model.*` | 原样保存在 KvClientConfig::attrs 中，供内部模型布局解析器使用；Client 初始化和 config check 尚未应用，见[模型布局配置](kv-client-user-guide.md#模型布局配置) |

`inference.engine` 控制 `CacheKey::FromString` 在路由前如何规范化，`kvns` 参数指定基础命名空间。`CacheKey::FromBytes` 保留原始八字节，不执行引擎解析。对于二进制 key，客户端使用非空 `kvns` 的哈希值作为命名空间 ID。如果 `kvns` 为空，则使用首个节点配置中的 `transport.kv_ns_id`（未配置时为 0）。

- `generic` 对完整字符串求哈希，并使用传入的 namespace。
- `vllm_ascend` 提取 `@group:<id>` 和 `@pp_rank:<id>`。例如基础 namespace `tenant` 和 `model@group:2@pp_rank:1@hash` 生成 namespace `tenant_group2_pp1` 和 key 身份 `model@hash`。其他字段（包括 layer 后缀）保留在身份中，不增加 layer offset。
- `sglang` 识别 direct-linker 后缀 `_cp<id>_pp<id>_<pool>`。例如 `model_hash_cp0_pp1_indexer_scale` 生成 namespace `tenant_indexer_scale_pp1` 和身份 `model_hash_cp0`。完整 pool 名进入 namespace，CP 保留在 key 身份中；没有该后缀时，使用原字符串和传入的 namespace。

只追加实际存在的字段，包括显式给出的 PP 0。字符串身份使用 XXH64，以小端八字节编码；namespace 使用 XXH32 生成 GNSID，两者 seed 均为 5381。Load/Store offset 原样传递，不再使用 layer-slot 配置。

规范化 key 的内部元数据包含逐项全局 namespace ID（GNSID），公开的 `CacheKey`、`KVBuffer` 不依赖该内部表示。协议本地 namespace ID 通过 `transport.kv_ns_id` 配置。

设置 `view.config_path` 时，加载的视图决定 `KvClient` 的 ASU 成员。视图中每个 ASU ID 都必须有对应的 `transport.asu_ids` 条目，以便创建 Transport；真实传输还需 `asu_info.<id>` 等端点信息。未指定视图文件且 `view_service_addrs` 为空时，默认视图从 `transport.asu_ids` 生成。

### SQE 与 Provider 发送字段

未知 `transport.` 键会保留为 Provider 属性，但保留不代表存在使用方。以下字段有明确消费者：

| 字段 | 实际含义 |
| --- | --- |
| `transport.kv_ns_id` | SQE 中的 KV namespace，不选择独立的 Client Router |
| `transport.dtype` | Store SQE 数据类型字段（3 位），需匹配服务端协议 |
| `transport.dspec` | Store SQE 数据规格字段（5 位），需匹配服务端协议 |
| `transport.lr` | Load/Store 的 SQE LR 标志，Client 不附加策略 |
| `transport.sc` | Query seek-control 标志，true 请求逐 key 结果 |
| `transport.kernel_count` | 传入 Provider 的发送 kernel-count；工具仅对 FAKE 在缺省时补 1，其他情况发送路径缺省为 0；AICPU 当前忽略 |
| `transport.quiet_count` | 传入 Provider 的发送 quiet-count；工具仅对 FAKE 在缺省时补 1，其他情况发送路径缺省为 0；AICPU 当前忽略 |
| `transport.timeout` | 旧版 AICPU 发送超时回退值，单位毫秒；不是 TransportConfig.timeoutMs，任务超时使用 wait_timeout_ms |

### 示例未完整列出的 AICPU 字段

| 字段 | 实际含义 |
| --- | --- |
| `transport.aicpu_hcomm_protocol` | 必填数据协议：ubg 或 ubc_ctp（ub / ub_ctp 是 CTP 别名）；端点 protocol 不选择此通路 |
| `transport.aicpu_local_eid.<logical_device_id>` | 指定 ACL 逻辑设备的本地 UBG EID |
| `transport.aicpu_local_eid` | 缺少设备专用键时使用的公共 UBG EID |
| `transport.aicpu_local_ip.<logical_device_id>` | 指定 ACL 逻辑设备的本地 UBC_CTP 地址 |
| `transport.aicpu_local_ip` | 公共 UBC_CTP 地址回退值 |
| `transport.local_ip` | 协议专用配置和 CreateConnection 本地地址参数之后的最终本地地址回退值 |
| `transport.logical_device_id` | AICPU 的兼容设备选择键，推荐 transport.device_id |
| `transport.aicpu_notify_num` | HCOMM 通道通知资源数量，不是 IO 并发数 |
| `transport.aicpu_ub_sq_depth` | 请求的 UB 发送队列深度；默认哨兵值交由 HCOMM 决定 |
| `transport.aicpu_qos` | HCOMM 通道 QoS，不是带宽速率 |
| `transport.aicpu_send_timeout_ms` | HIXL 发送超时，独立于 Client Wait 和传输任务超时 |
| `transport.aicpu_channel_name` | 创建 HCOMM 通道资源时的名称 |
| `transport.aicpu_hixl_kernel_json` | HIXL kernel JSON 路径；否则依次使用 HIXL_KERNEL_JSON 和基于 ASCEND_HOME_PATH 的路径 |
| `transport.aicpu_staged_oob_host` | staged 控制面地址覆盖值，默认远端地址 |
| `transport.aicpu_staged_oob_port` | staged 控制面端口覆盖值，默认远端端口 |
| `transport.aicpu_staged_client_id` | 请求的 staged client ID，默认 ASU 节点 ID；协商可能返回不同的实际 ID |
| `transport.aicpu_staged_kato` | 传给 HCOMM 的通道 keep-alive 字段，默认 0，不是 Client Wait 超时 |
| `transport.aicpu_staged_rm_uasid` | staged 通道 RM UASID，默认 0 |
| `transport.aicpu_staged_mami_tag` | staged 通道 MAMI tag，默认 0 |
| `transport.endpoint_loc` | HCOMM 端点位置：host 选择 HOST，其他值选择 DEVICE |

当前必须显式将本地和远端 EID 写入配置/视图文件。未来需要自动发现 EID，避免手工配置；该能力尚未实现。

AICPU 兼容以下去掉 `aicpu_` 的别名（仍保留 `transport.` 前缀）：notify_num、ub_sq_depth、qos、send_timeout_ms、channel_name、staged_oob_host、staged_oob_port、staged_client_id、staged_kato、staged_rm_uasid、staged_mami_tag。另有 `transport.hixl_kernel_json`、`transport.localIp`，分别对应 `transport.aicpu_hixl_kernel_json`、`transport.local_ip`。`transport.oob_host`、`transport.oob_port`、`transport.client_id` 也是 staged 设置的兼容别名。

### asu_info.<id> 内部字段

这些是逗号分隔的子字段，不是顶层配置键；端点记录之间使用分号。文件解析器只保留已识别子字段，C++ NodeEndpoint attrs API 接受的字段不一定能写入 asu_info 文件记录。

| 字段 | 实际含义 |
| --- | --- |
| `local.comm_id` | 远端通信地址，按 Provider 和协议使用 EID/IP |
| `port` | 远端端口 |
| `protocol` | 端点协议元数据，不能替代 transport.aicpu_hcomm_protocol |
| `placement` | 端点位置元数据 |
| `tc` | 端点 traffic-class 属性 |
| `sl` | 端点 service-level 属性 |
| `send_size` | 端点 send-size 属性 |
| `flag_size` | 端点 flag-size 属性 |
| `remote_send_addr` | 远端 send address 属性 |
| `remote_flag_addr` | 远端 flag address 属性 |

端点属性被解析不代表所有 Provider 都使用它们。AICPU staged 覆盖值应使用前述顶层 transport 键。AIV 适配器没有额外的 Provider 专用 `.conf` 键，设备、端点和发送计数来自通用字段。

### kv-test 专用字段

以下字段由工具自身解析：

| 字段 | 说明 |
| --- | --- |
| `asu.client_library_path` | 运行代理使用的可选 `libkv_client.so` 路径，也支持 `KV_TEST_ASU_CLIENT_LIB` |
| `asu.transport_library_path` | 可选 `libkv_transport.so` 路径，也支持 `KV_TEST_ASU_TRANSPORT_LIB` |
| `fake_backend.path` | FAKE 存储根目录，默认 `./kv-test-fake-backend-store` |
| `fake_backend.latency_us` | 模拟完成延迟，默认 1000 微秒 |
| `fake_backend.worker_threads` | FAKE IO 工作线程数，默认 4 |
| `fake_backend.namespace_value_sizes` | 文件模式必填。FAKE 按各命名空间的字节数判断写入是否完整。 |
| `fake_backend.complete_immediately` | 不执行后端 IO 直接完成，默认 false |
| `kv.key_prefix` | 按数量生成 key 时的前缀 |
| `kv.seed` | 确定性数据生成种子 |
| `kv.value_size` | 普通命令的 value 大小 |
| `kv.count` | 按数量生成时的默认数量 |
| `limits.memory_max_bytes` | 工具持有的 value 总字节上限；普通命令限制生成数据，bench 限制复用缓冲池；默认 4 GiB |
| `bench.io_size` | 单 key 数据大小，不得超过协议 24 位长度上限 `0xFFFFFF` |
| `bench.io_interval_us` | 异步 IO 提交间隔（微秒），必须大于 0 |
| `bench.concurrency` | 完成等待线程数及初始可复用缓冲槽数 |
| `bench.duration_sec` | 测量时长；未设置正数 bench.io_count 时必须大于 0 |
| `bench.warmup_sec` | 预热时长 |
| `bench.read_ratio` | bench mix 读比例 |
| `bench.write_ratio` | bench mix 写比例 |
| `bench.batch_size` | 每次批量操作的条目数 |
| `output.path` | 输出根目录，空值使用 `.` |
| `output.realtime_file_max_bytes` | 实时 CSV 滚动阈值，默认 100 MiB |

示例未列出但工具支持的其他字段：

| 字段 | 实际含义 |
| --- | --- |
| `bench.io_count` | 测量条目数（不是批次数）；正值选择按数量测量而非按时长 |
| `metrics.enabled` | 启用独立 Prometheus 端点 |
| `metrics.config_path` | 指标定义 YAML 路径；metrics.definition_path 是兼容别名 |
| `metrics.listen_address` | 监听地址，启用时不能为空 |
| `metrics.port` | 监听 TCP 端口，1–65535 |
| `metrics.path` | HTTP 指标路径，启用时必须以 / 开头 |
| `metrics.aggregation_interval_ms` | 指标聚合间隔，启用时必须为正值 |
| `metrics.shutdown_grace_ms` | 独立指标 HTTP 服务关闭宽限期，单位毫秒 |

对于 FAKE，工具从顶层 `fake_backend.*` 填充 Provider 属性。`transport.fake_backend.path`、`transport.fake_backend.namespace_value_sizes`、`transport.fake_backend.latency_us`、`transport.fake_backend.worker_threads`、`transport.fake_backend.complete_immediately`、`transport.fake_backend.device_id` 是直接 Provider 属性，会被工具运行准备逻辑覆盖，因此应配置顶层字段。设备 ID 在运行时派生，不存在单独的工具配置键 `fake_backend.device_id`。

批次和子批次上限由 Client、Transport 负责。新配置不应继续包含旧字段 `limits.batch_store_max`、`limits.batch_retrieve_max`、`limits.delete_max`、`limits.exist_max`。

## FAKE Provider

`transport.provider_type=FAKE` 选择本地模拟 Provider，同时保留正常的 `KvClient`、`AsuTransportImpl` 通路，传输发送由 `FakeTransProvider` 完成。

可用于验证：

- 客户端路由及按 ASU 拆分子任务。
- 任务汇总、`Wait` 和结果合并。
- Transport 的异步 Store、Retrieve、Delete、Query 提交。
- 发送缓冲区内的 SQE 打包。
- flag 缓冲区/CQE 轮询。
- CQE 状态处理与结果缓冲区解析。
- 当前注册/绑定记录流程，包括 Provider 返回的占位内存句柄和 token ID。

以下能力被模拟或不在覆盖范围内：

- 真实设备或网络 Send。
- 真实 ASU 后端执行及设备 CQE 回写。
- 真实 RDMA 内存注册、rkey、lkey 语义。
- 真实连接故障、drain 和恢复行为。

工具为每个 FAKE Transport 补充必要的 SQE/发送属性，并通过 `TransportConfig.attrs` 传入 `fake_backend.path`、`fake_backend.namespace_value_sizes`、`fake_backend.latency_us`、`fake_backend.worker_threads`、`fake_backend.complete_immediately` 和 `fake_backend.device_id`，其他 Provider 配置保持不变。`FakeTransProvider::CreateConnection` 返回占位连接句柄，使 ConnectionManager 能在纯软件集成阶段建立通道。

每个 key 的文件路径：

```text
<fake_backend.path>/asu-<nodeId>/ns-<gnsid>/<fnv64-key-hash>.bin
```

`fake_backend.path` 为空时使用：

```text
./kv-test-fake-backend-store
```

FAKE 从 `SendIoBatch.nodeId` 读取路由选中的 ASU ID，从 SQE 的 `kv_ns_id` 字段读取请求的全局命名空间 ID（GNSID）。

模拟后端在 Send 返回前复制 SQE 并入队。专用 IO 线程并行处理队列，在文件操作完成后发布 CQE/flag。全部 key 存在时 Query 返回 CQE 状态 0；部分存在时返回 `0x732` 和结果缓冲区。Delete 将不存在的 key 视为成功；结果字节 0 表示成功，1 表示删除失败。

冒烟脚本位于：

```text
kv_semantics/kv_test/scripts/
```

构建后，将工具加入 PATH，或用 KV_TEST_BIN 指定路径：

```bash
export KV_TEST_BIN=./build-kv-test/kv_test/kv-test
bash kv_semantics/kv_test/scripts/test_fake_backend_single_asu.sh
bash kv_semantics/kv_test/scripts/test_fake_backend_multi_asu.sh
bash kv_semantics/kv_test/scripts/test_fake_backend_protocol_results.sh
```

生成的配置、命令日志、模拟存储、跟踪文件和报告保存在：

```text
./kv-test-output/fake-backend-scripts/run-<timestamp>-<pid>/
```

可通过 `KV_TEST_SCRIPT_LOG_DIR` 更换输出目录。

## 命令行为

### connect

```bash
kv-test connect --configpath ./kv_semantics/kv_test/kv_test.conf
```

加载配置、创建并初始化客户端、打开输出目录、写入汇总，随后关闭客户端并退出。

### config check

```bash
kv-test config check --configpath ./kv_semantics/kv_test/kv_test.conf
```

验证配置加载及工具固定行为约束，不初始化客户端，也不打开结果写入器。

### store 与 batch-store

```bash
kv-test store --key key1 --check
kv-test store --keys key1,key2,key3
kv-test store --count 16
kv-test store --prefix user- --key-start 100 --key-end 199
kv-test batch-store --count 16 --batch-size 16 --check
```

`store` 每个条目调用一次 `StoreAsync`，等待结果后再提交下一条；`batch-store` 一次提交全部选中条目，由 Client、Transport 切分协议子批次。这些非 bench 命令不会按 `--batch-size` 在工具层切分条目。`--check` 会读取同一批条目，将返回字节与确定性生成的预期数据比较。

### retrieve 与 batch-retrieve

```bash
kv-test retrieve --key key1 --check
kv-test retrieve --keys key1,key2,key3 --check
kv-test batch-retrieve --count 16 --batch-size 16 --check
```

`retrieve` 每个条目调用一次 `LoadAsync`，等待结果后再提交下一条；`batch-retrieve` 一次提交全部选中条目，由 Client、Transport 切分协议子批次。这些非 bench 命令不会按 `--batch-size` 在工具层切分条目。`--check` 将读取数据与生成的预期数据比较。

### delete

```bash
kv-test delete --key key1 --check
kv-test delete --keys key1,key2,key3
```

通过一次 `DeleteAsync` 提交全部 key，DHT 路由和逐 Transport 子批次拆分在 Client 内部执行。`--check` 追加 exist 查询，要求全部 key 未命中。除非后端报告实际 IO/删除错误，否则删除不存在的 key 也视为成功。

### exist

```bash
kv-test exist --key key1
kv-test exist --keys key1,key2,key3
```

对全部 key 执行 PER_KEY 模式 Query，内部负责路由和子批次拆分。单 key 打印 key 与 exists/missing；多 key 打印总数、存在数和缺失数。

### power-cycle prepare 与 verify

```bash
kv-test power-cycle prepare --count 16 --value-size 4096
kv-test power-cycle verify --count 16 --value-size 4096
```

prepare 使用写入通路，在 output.path（或 `.`）保存 `power-cycle-metadata.conf`，记录 key 前缀、seed、value 大小和数量。

verify 使用读取通路，读取同一元数据文件，确认当前生成参数一致，并始终执行一致性检查，即使未指定 `--check`。

### bench

```bash
kv-test bench store --duration 10 --concurrency 1 --io-size 4096
kv-test bench retrieve --duration 10 --concurrency 1 --io-size 4096
kv-test bench --op batch-store --batch-size 16 --duration 10 --concurrency 1
kv-test bench --op batch-retrieve --batch-size 16 --duration 10 --concurrency 1
kv-test bench mix --read-ratio 70 --write-ratio 30 --duration 10 --concurrency 1
kv-test bench batch-store --duration 10 --progress
kv-test bench batch-store --count 17 --batch-size 16 --progress
```

操作可通过位置参数 `kv-test bench <op>` 或 `--op` / `--bench-op` 提供。

约束：

- 操作必须通过位置参数、`--op` 或 `--bench-op` 提供，文件加载器不读取 bench.op。
- bench.concurrency、bench.io_interval_us、bench.io_size 必须大于 0；未设置正数 IO 数量时，bench.duration_sec 也必须大于 0。
- bench.io_size 不得超过 `0xFFFFFF`。
- 读写比例分别在 0–100 范围。
- mix 至少一种比例大于 0，且读写比例之和必须为 100。

bench 的 `--count` 表示测量条目数，不是生成 key 数或批次数；正值覆盖时长模式，最后一个批次可小于 batch-size。文件中的 bench.io_count 使用同一模式。CLI `--duration` 清除文件中的数量设置；CLI 同时指定两者时，正数 `--count` 优先。预热不计入测量数量。

当前 CLI 合并只应用非零数值，因此 `--warmup 0`、`--read-ratio 0` 等不会清除文件中的非零值；需要归零时应直接修改配置文件。

读取或混合性能测试前，应使用相同前缀和 IO 大小预先填充性能测试覆盖的 key 范围。普通命令与 bench 的 value 生成规则不同。

每隔 bench.io_interval_us 提交一个异步任务，不等待前一个完成。后台完成等待线程收集结果，最后一次提交后等待全部未完成任务结束。

缓冲池初始包含 concurrency 个可复用槽位。下一个间隔到达时，若所有槽位仍被占用，池会扩容而不延迟提交；任务完成后归还槽位。扩容受 limits.memory_max_bytes 限制。

`--progress` 每个测量秒打印一行进度，不反复刷新同一终端行。结束后仍输出最终汇总和报告。

## 输出

操作命令进入结果写入阶段后创建以下文件；帮助、version 和 config check 不创建：

```text
<output.path or .>/
  index.html
  run-YYYYMMDD-HHMMSS/
    summary.txt
    summary.json
    report.html
```

性能测试写入采样时还创建：

```text
bench-realtime-0.csv
latency.csv
```

一致性失败时创建：

```text
consistency_errors.jsonl
```

下一个采样会超过 output.realtime_file_max_bytes 时，实时 CSV 滚动到新文件。

report.html 是单次运行的自包含报告，包含请求信息、状态、性能卡片、内嵌 SVG 带宽曲线、延迟表、一致性汇总及产物链接。每次执行后重新生成 index.html，列出同一 output.path 中所有 run-* 报告。

Linux 虚拟机可启动简单 HTTP 服务查看报告：

```bash
cd ./kv-test-output
python3 -m http.server 8080 --bind 0.0.0.0
```

若使用 NAT 网络，为 TCP 8080 配置宿主机到虚拟机的端口转发，再通过宿主机转发地址访问。

成功终端输出：

```text
kv-test: succeeded
command=<command>
config=<config path>
```

失败输出：

```text
kv-test: failed: <message> (exit_code=<code>)
```

exist、启用一致性检查的命令及 bench 还会打印额外汇总。

## 退出码

| 代码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 参数无效、配置或结果写入错误 |
| 4 | 一致性检查失败 |

客户端错误转换为 `100 + static_cast<int>(kv::StatusCode)`，避免与工具层退出码重叠。

## 示例

```bash
export KV_TEST_CONFIG=./kv_semantics/kv_test/kv_test.conf

kv-test config check
kv-test connect
kv-test store --key hello --check
kv-test retrieve --key hello --check
kv-test exist --key hello
kv-test delete --key hello --check

kv-test store --prefix user- --key-start 100 --key-end 199 --check
kv-test retrieve --keys-file ./keys.txt --check

kv-test bench batch-store --batch-size 16 --duration 10 --concurrency 1
```
