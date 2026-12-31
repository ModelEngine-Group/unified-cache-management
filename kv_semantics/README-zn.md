<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient

[English](README.md) · [使用指南](docs/zh/guide/kv-client-user-guide-zn.md) · [测试](tests/README-zn.md)

KVClient 提供异步写入、查询、读取和删除接口，支持注册内存。进入 `kv_semantics/` 即可独立构建和运行。
内存后端无需外部存储服务。CPU 后端使用 libibverbs，可选的 AIV 后端使用昇腾设备内存。
两种 RoCE 后端均需要兼容的存储对端。

## 本地读写联调

准备 Linux、C++17 编译器、CMake 3.18 或更高版本、POSIX 线程、fmt、spdlog 和 zlib。
CMake 优先使用已安装的开发包。离线构建可指定 `-DDOWNLOAD_DEPENDENCE=OFF`，按需设置
`CMAKE_PREFIX_PATH`。链接到共享库的静态依赖需要使用位置无关代码（PIC）编译。

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_UNIT_TESTS=ON
cmake --build build/host --parallel 8
./build/host/kvclient_roundtrip examples/host.cfg
./build/host/kvclient_roundtrip examples/host-flat.conf
./build/host/kvclient_roundtrip
(cd build/host && ctest --output-on-failure)
```

[示例](examples/roundtrip.cc)注册内存、写入数据、查询 Key，使用查询返回的视图版本读取数据，校验后删除。
每次运行成功均输出 `round trip OK`。可以传入[分段配置](examples/host.cfg)或[扁平配置](examples/host-flat.conf)，
省略参数时在 C++ 中构造 `kv::KvClientConfig`。每个实例使用独立的内存存储。

测试覆盖模块契约、链接、故障注入和并发场景。安装 GoogleTest 的 CMake 包后可增加组件和指标测试。
单独构建某个模块的步骤见[模块测试](tests/README-zn.md)。

## 接入应用

```sh
cmake --install build/host --prefix "$PWD/build/sdk"
```

应用直接包含 [kv_client.h](include/kv_client.h) 和 [kv_types.h](include/kv_types.h)，链接 `kv_client`。
部署时将 `libkv_client.so` 与 `libkv_metrics.so` 放在一起。通过 `kv::CreateKvClient()` 创建实例。
同一 CMake 工程内可使用目标 `kvclient::kvclient`。

- 配置完成后调用 `Init`。使用文件时先检查 `kv::KvClientConfig::LoadFromFile` 的返回状态。
- 在操作完成前保持业务内存及其注册有效。提交异步请求后取得任务 ID，完成时检查任务结果和各条目的状态。
- 调用方的 `Wait` 超时会消费任务 ID，设备 IO 仍可能在执行。保留缓冲区直到在飞操作排空。
  对于设备仍可能访问的内存，应先调用 `Shutdown` 完成排空，再释放内存。

## 实例配置

分段配置文件按源地址和目的地址分组。扁平文件使用 `transport.asu_ids` 和 `asu_info.<id>`，
也可以通过 `view.config_path` 指定成员文件。使用具名命名空间时显式配置成员关系。省略 `kvns` 会选择空命名空间及其默认路由。使用模型布局派生命名空间时，
还要配置派生出的名称。两种文件格式、路由和偏移映射的示例见[使用指南](docs/zh/guide/kv-client-user-guide-zn.md)。
`view.config_path` 的相对路径以进程工作目录为基准。借用 `kv-test` 配置时，需调整该路径并选择当前构建已启用的后端。

| 配置项 | 默认值 | 含义 |
| --- | --- | --- |
| `provider.type` | `FAKE` | 内存后端选 `FAKE`，verbs 后端选 `cpu_roce`，昇腾后端选 `aiv_roce`。 |
| `memory.type` | `cpu_roce` 时为 `host` | 可选 `host`、`cuda` 或 `ascend`。CPU-RoCE 三种内存后端都可选，CUDA 和 Ascend 设备注册仍要求 RoCE 网卡支持相应的 peer-memory。 |
| `memory.device.type` | `auto` | `memory.type=ascend` 时可选择昇腾设备族，可选 `auto`、`a2`、`a3` 或 `a5`。 |
| `transport.device_id` | -1 | 加速器内存使用的逻辑设备号。默认沿用当前上下文。 |
| `io.send.core.num`、`io.prepare.cores.per.send.core`、`io.response.core.num` | 1、2、1 | 发送线程数、每个发送线程的 Worker 数和响应扫描线程数。 |
| `batch.io.num`、`sge.group.capacity` | 16、1024 | 每条命令的 IO 上限和每组槽位数。组容量可取 32 至 1024。 |
| `max.inflight.wqe`、`max.inflight.node` | 8192、32 | 实例共享的命令和节点额度。节点数设为 -1 表示不限。 |
| `qp.num`、`qp.max.inflight.io` | 8、256 | 数据 QP 数量和每个 QP 的 IO 额度。M900 可通过 `admin.qp=1` 启用独立的 AdminQP。 |
| `keepalive.timeout.s`、`keepalive.interval.ms` | 5、100 | 心跳超时和探测间隔。超时大于间隔时启用。 |
| `reconnection.interval.s` | 5,10,30,60 | 重连退避时间。后续尝试使用最后一档。 |
| `io.send.timeout.ms` | 1000 | 子任务进入错误队列后等待可用路径的时限。 |
| `busy.duration.s` | 1 | 对端明确返回忙后，等待该时长再重试一次。 |
| `wait_timeout_ms` | 100 | 调用方传入的等待超时为零时使用的时限。 |

Provider 与 memory 的启用组合是固定的。`FAKE` 使用 `host`，`cpu_roce` 支持 `host`、`cuda` 和 `ascend`，
`aiv_roce` 使用 `ascend`。`cuda_roce` + `cuda`、`aiv_ub` + `ascend` 和
`aicpu_ub` + `ascend` 目前只保留接口，会返回 `UNSUPPORTED`。其他 Provider 与 memory
组合会在配置解析阶段拒绝。即使默认值已经正确，也建议显式写出 `memory.type`，方便确认部署组合。

使用文件更新视图时，设置 `view.mode=1` 和 `view.file`。更新时递增版本号，原子替换完整快照文件。

```text
epoch 101
node 7 127.0.0.1 8001
node 8 127.0.0.1 8002
kvns demo 7 8
```

`snapshot.capacity` 默认保留四版快照。同机进程通过 `view.exchange.name` 共享视图。
跨主机可在支持原子替换的共享文件系统中设置 `view.master.file`。视图共享不包含内存后端的数据。

## Provider 目录

[Provider 目录](src/provider/)按执行设备和通信方式划分。

| 模块 | 当前支持情况 |
| --- | --- |
| [fake](src/provider/fake/) | 本地测试使用的内存后端。 |
| [cpu_roce](src/provider/cpu_roce/) | 使用 libibverbs 的 CPU RoCE 实现，支持 Host、CUDA 和 Ascend 应用内存注册后端。 |
| [aiv_roce](src/provider/aiv_roce/) | 可选的 Ascend C 发送算子，使用 HCCP 创建队列和注册内存。 |
| [aiv_ub](src/provider/aiv_ub/) 和 [aicpu_ub](src/provider/aicpu_ub/) | 保留 UB 源码，均使用 [ub_common](src/provider/ub_common/)，未纳入 Host 构建。 |

配置兼容 `CPU-RoCE` 和 `NPU-RoCE`，分别对应 `cpu_roce` 和 `aiv_roce`。
`AIV` 和 `AICPU` 仍指向 UB 后端。选择未启用的后端会返回 `UNSUPPORTED`。
C++ 调用方可在各节点的传输配置中指定 `kv::TransProviderType::CPU_ROCE` 或
`kv::TransProviderType::AIV_ROCE`。同一实例应使用统一的后端，AIV-RoCE 还需使用同一个逻辑设备号。

## CPU-RoCE

安装 libibverbs 开发包和所选 RDMA 设备的驱动。

```sh
cmake -S . -B build/roce -DCMAKE_BUILD_TYPE=Release \
  -DKVCLIENT_ENABLE_CPU_ROCE=ON -DBUILD_UNIT_TESTS=ON
cmake --build build/roce --parallel 8
(cd build/roce && ctest --output-on-failure)
```

本地协议联调见 [Soft-RoCE 指南](tests/rxe/README-zn.md)。连接物理设备时，复制
[cpu_roce.cfg](examples/cpu_roce.cfg)，配置源 IP、GID 索引、设备端口、目的端点和节点 ID。
示例会写入并删除 `demo/example-key`，仅在隔离的测试命名空间中运行。
将修改后的文件作为参数传给 `./build/roce/kvclient_roundtrip`。

[控制通道](src/provider/cpu_roce/connection.cc)要求对端通告的 Key 长度与 SDK 一致，均为 8 字节。
[编码器](src/buffer/kv_protocol.cc)将每个 16 字节协议槽的后 8 字节清零。CPU 路径拒绝全零 Key。
发送线程按 QP 合链提交 SEND 请求并设置 `rflag`。对端用 RDMA WRITE 回写响应。
本地 CQE 用于回收发送资源，响应线程结算命令并归还额度。收到明确的忙响应后可将原切片交回原 Worker。
仅凭超时不会自动重放写入请求。

真实部署需在目标环境核验网卡与 GID 选择、能力协商、内存注册、DMA 可见性、QP 排空和重连。
Soft-RoCE 使用软件设备和模拟盘框。可选存储插件见 [Mooncake 部署指南](docs/zh/guide/mooncake-deployment-zn.md)。

## AIV-RoCE

准备昇腾 A2 或 A3 设备及配套驱动、固件、CANN、Ascend C 工具链和 HCCP。运行时需要 ACL、RA 和 TSD。
设备须提供 IN_DIE 的 SQ、CQ 和门铃映射，支持 HBM 注册和映射至设备的主机内存注册。
安装 HCCP 依赖的 verbs 头文件，加载 CANN 环境，将 `CANN_ROOT` 指向工具包根目录，
将 `HCCP_INCLUDE_DIR` 指向包含 `hccp.h` 和 `hccp_common.h` 的目录。将示例中的 SoC 型号改为实际设备型号。

```sh
cmake -S . -B build/aiv -DCMAKE_BUILD_TYPE=Release \
  -DKVCLIENT_ENABLE_AIV_ROCE=ON -DSOC_VERSION=Ascend910B1 \
  -DCANN_ROOT="$CANN_ROOT" -DHCCP_INCLUDE_DIR="$HCCP_INCLUDE_DIR"
cmake --build build/aiv --target kvclient_aiv_roundtrip --parallel 8
cp examples/aiv_roce.cfg build/aiv/peer.cfg
```

运行前修改[示例配置](examples/aiv_roce.cfg)的副本。

1. 将 `transport.device_id` 设为 ACL 可见的逻辑设备号。在 `srcIpConfig` 中填写 NPU 的 RoCE IPv4 地址。
   HCCP 提供 QP 实际使用的 GID 索引。
2. 在 `dstIpConfig` 中填写盘端 IPv4 地址、控制端口和节点 ID。主机通过常规路由与盘端建立 TCP 连接完成协商，
   NPU 通过 RoCE 与盘端通信。两条路径均需可达。
3. 使用隔离的 `demo` 测试命名空间，支持 8 字节键和 4096 字节值。将 `aiv-test` 键留给本进程独占。
   若运行中途失败，盘端可能保留测试键。

```sh
./build/aiv/kvclient_aiv_roundtrip build/aiv/peer.cfg
```

[示例](examples/aiv_roundtrip.cc)初始化 ACL、选择设备并注册一段 HBM。确认键不存在后，示例写入一页数据，
查询该键，使用查询返回的视图版本读到另一页，再拷回主机比对。最后删除测试键，确认查询未命中。
成功时输出 `AIV round trip OK`。在客户端完成退出前，需保留 HBM 和 ACL 上下文，等待超时后也一样。

AIV 发送算子只在尝试插入时发现 128 个槽位的 SQ 窗口已满才轮询发送 CQ。一次短读写无法覆盖 CQ 回绕或故障恢复。
当前离线 HCCP 路径无法主动将 QP 置为 ERR，也不会用 RESET 替代。若盘端停止回包且未观测到错误或 Flush CQE，
未结算的命令可能使退出持续等待。故障处理需在目标设备上单独验证。
