<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient

[English](README.md) · [使用指南](docs/zh/guide/kv-client-user-guide-zn.md) · [架构](docs/zh/guide/kv-client-design-zn.md) · [测试](tests/README-zn.md)

KVClient 提供异步写入、查询、读取和删除接口，支持注册内存。进入 `kv_semantics/` 即可独立构建和运行。
内存后端无需外部存储服务。CPU 后端使用 libibverbs，需要兼容的 RoCE 对端。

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
也可以通过 `view.config_path` 指定成员文件。显式配置命名空间的成员。使用模型布局派生命名空间时，
还要配置派生出的名称。两种文件格式、路由和偏移映射的示例见[使用指南](docs/zh/guide/kv-client-user-guide-zn.md)。
`view.config_path` 的相对路径以进程工作目录为基准。借用 `kv-test` 配置时，需调整该路径并选择当前构建已启用的后端。

| 配置项 | 默认值 | 含义 |
| --- | --- | --- |
| `provider.type` | `FAKE` | 使用 `FAKE` 在内存中存储。启用 verbs 后可选择 `cpu_roce`。设备侧后端暂未启用。 |
| `io.send.core.num`、`io.prepare.cores.per.send.core`、`io.response.core.num` | 1、2、1 | 发送线程数、每个发送线程的 Worker 数和响应扫描线程数。 |
| `batch.io.num`、`sge.group.capacity` | 16、1024 | 每条命令的 IO 上限和每组槽位数。组容量可取 32 至 1024。 |
| `max.inflight.wqe`、`max.inflight.node` | 8192、32 | 实例共享的命令和节点额度。节点数设为 -1 表示不限。 |
| `qp.num`、`qp.max.inflight.io` | 8、256 | 数据 QP 数量和每个 QP 的 IO 额度。M900 可通过 `admin.qp=1` 启用独立的 AdminQP。 |
| `keepalive.timeout.s`、`keepalive.interval.ms` | 5、100 | 心跳超时和探测间隔。超时大于间隔时启用。 |
| `reconnection.interval.s` | 5,10,30,60 | 重连退避时间。后续尝试使用最后一档。 |
| `io.send.timeout.ms` | 1000 | 子任务进入错误队列后等待可用路径的时限。 |
| `busy.duration.s` | 1 | 对端明确返回忙后，等待该时长再重试一次。 |
| `wait_timeout_ms` | 100 | 调用方传入的等待超时为零时使用的时限。 |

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
| [cpu_roce](src/provider/cpu_roce/) | 使用 libibverbs 的 Host RoCE 实现。 |
| [aiv_roce](src/provider/aiv_roce/) | AIV RoCE 的接口契约和设备侧声明。 |
| [aiv_ub](src/provider/aiv_ub/) 和 [aicpu_ub](src/provider/aicpu_ub/) | 保留 UB 源码，均使用 [ub_common](src/provider/ub_common/)，未纳入 Host 构建。 |

配置兼容 `CPU-RoCE` 和 `NPU-RoCE`，分别对应 `cpu_roce` 和 `aiv_roce`。
`AIV` 和 `AICPU` 仍指向 UB 后端。选择未启用的后端会返回 `UNSUPPORTED`。
C++ 调用方可在各节点的传输配置中指定 `kv::TransProviderType::CPU_ROCE`。同一实例应使用统一的后端。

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
