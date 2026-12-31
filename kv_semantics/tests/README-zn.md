# KVClient 模块测试

[English](README.md) · [KVClient](../README-zn.md)

## 构建与运行

在 `kv_semantics/` 目录运行。需要 Linux、CMake 3.18 及以上版本、C++17 和 POSIX 线程。
准备 fmt、spdlog 和 zlib 的开发包，启用 CPU-RoCE 时还需要 libibverbs 开发包。
构建直接使用仓库的 `kv_client.h` 和 `kv_types.h`，SDK 的 8 字节 Key 存入 16 字节协议槽位，其余字节补零。
切换模块时请使用单独的构建目录。

```sh
cmake -S . -B build/worker -DKVCLIENT_MODULE=worker \
    -DBUILD_UNIT_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/worker -j8
(cd build/worker && ctest --output-on-failure)

build=build/kvclient-roce
cmake -S . -B "$build" -DKVCLIENT_MODULE=all \
    -DBUILD_UNIT_TESTS=ON -DKVCLIENT_ENABLE_CPU_ROCE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j8
(cd "$build" && ctest -L '^ut$' --output-on-failure)
(cd "$build" && ctest -L '^(link_test|contract_test)$' --output-on-failure)
(cd "$build" && ctest --output-on-failure)
```

- `kvclient_<module>_ut` 直接编入该模块的实现。单测检查真实行为、边界和失败路径。
- `kvclient_<module>_link_test` 通过真实入口检查调用约定及依赖交互。另有全桩 `kvclient_sdk_stub_link_test`，验证不链接生产库也可构造 SDK、转发请求和销毁。
- `contract_test` 通过虚基类逐一调用 Provider 的 11 个操作。硬件桩不会连接设备、分配通信内存或接受业务 IO。事件等待有界，避免空闲时卡住退出流程。
- 通过 `KVCLIENT_MODULE=cpu_roce` 单独构建 Host RoCE 测试。启用 `KVCLIENT_ENABLE_CPU_ROCE` 可增加 libibverbs 测试。
  `aiv_roce` 模块检查接口头文件，并通过桩验证 Provider 契约。
- `KVCLIENT_MODULE=transport` 同时构建 Worker、Pipeline、Completion。单跑一个模块可以用 `ctest -L '^worker$'` 这样的精确标签。
- `BUILD_UNIT_TESTS=OFF` 排除桩和可执行测试。默认的 `all` 还保留独立的静态契约和头文件检查。

## Mooncake 插件 ABI

将 `MOONCAKE_PLUGIN_INCLUDE_DIR` 设为 Mooncake 公共头文件 `external_store_plugin.h` 所在目录。
[ABI 测试](mooncake/plugin_abi.cc) 通过共享库导出的函数表调用插件，使用内存中的 Provider，
只依赖 Mooncake 的这个头文件。

```sh
cmake -S . -B build/kvclient-mooncake -DKVCLIENT_MODULE=all \
    -DBUILD_UNIT_TESTS=ON -DBUILD_MOONCAKE_PLUGIN=ON \
    -DMOONCAKE_PLUGIN_INCLUDE_DIR="$MOONCAKE_PLUGIN_INCLUDE_DIR"
cmake --build build/kvclient-mooncake --target kvclient_mooncake_abi -j8
(cd build/kvclient-mooncake && ctest -R '^kvclient_mooncake_abi$' --output-on-failure)
```

测试注册主机内存，读写完整对象和指定区间，检查混合查询结果与输入的对应关系，删除已存对象后再次查询并确认未命中。
测试还将 SDK 默认等待时间设为 1 毫秒并提交大批量查询。插件等待任务完成后才允许调用方释放已注册的缓冲区。
如果 Provider 对删除不存在的键也返回成功，插件无法区分该情况和实际删除成功，也就无法为该键返回 `MC_STORE_MISSING`。

## 验证清单

| 模块 | 主要行为 |
| --- | --- |
| [common](common_ut.cc) | 8 字节二进制 Key、固定哈希向量、三种引擎、分节配置、相对路径、源地址、非法参数和解析失败时保持原值 |
| [view](view_ut.cc) | 监听者顺序、视图差分、静态和动态源、异常与旧版本、交换副本、文件读写 |
| [router](router_ut.cc) | 四种路由策略、固定向量、环尾回绕、缺失成员表、未知命名空间、显式 KVNS ID 0、非法输入 |
| [connection](connection_ut.cc) | 建链协商、版本淘汰、Admin 隔离、扣还额度、Draining、回收、取消重连和事件线程退出 |
| [scheduler](scheduler_ut.cc) | 出队时选图、按 Node 切分、前置回调、并发提交、超时消费、BUSY 终态、模型切片偏移和结果顺序 |
| [buffer](buffer_ut.cc) | 布局、部分申请失败、MTU、编解码、信号位、发送环、响应位图、乱序回收及额度 |
| [pipeline](pipeline_ut.cc) | 选路与额度、发送前校验、绑定失败、保活、WQE 耗尽时封组及重复 Flush |
| [worker](worker_ut.cc) | 真实循环、队首遍历、跨任务合批、切片反查、错误超时、重扫及保活 |
| [transport](transport_ut.cc) | 生命周期、按 Worker 分发、部分非法任务拒收、视图撤销、Node 等待及提前封组 |
| [completion](completion_ut.cc) | 命令槽绑定、QP 超时置错、保活结算、回收一次、乱序切片和整子任务错误优先级 |
| [instance](instance_ut.cc) | 启动回滚、并发启停、注册转发及返回值、重启和重复停机 |
| [fake](fake_ut.cc) | 内存、环合法性、线程启动失败清理、MR 批量一致性、协商、QP 错误、事件去重 |
| [CPU-RoCE Provider](cpu_roce_ut.cc) | 真实 BufferManager 和 CPU 发送及轮询线程、握手边界、两端口的 MR 选择、Host/CUDA/Ascend 后端注册、失败清理与重启 |
| [Buffer 编解码](buffer_codec_ut.cc) / [协议比对](buffer_protocol_ut.cc) | 独立字节样例检查 SQE、CQE、位图和逐项失败，另用协议请求逐字节核对 SQE |
| [verbs 驱动](verbs_device_driver_ut.cc) / [真实库](verbs_device_ut.cc) | 启用硬件构建时运行。前者替换 verbs C 接口验证驱动行为，后者链接真实库验证无匹配设备的返回值 |
| [cpu_roce](cpu_roce_contract_test.cc) / [aiv_roce](aiv_roce_contract_test.cc) | 具体类的 Host 链接桩、虚接口、析构和 AIV 空输入入口。此项不证明真机行为 |

## 端到端回归

完成上面的 `kv_semantics` 独立构建后，在 `kv_semantics/` 目录运行以下命令。第一条测试命令运行默认回归用例。后两条分别加长并发验证，
以及等待两次真实的视图刷新。运行长用例时请预留至少三分钟。

```sh
build=build/kvclient-roce
(cd "$build" && ctest -L '^qualification$' --output-on-failure)
"$build/kvclient_qualification_sdk" 512
timeout -k 5s 220s "$build/kvclient_qualification_control" --live
```

- [配置](runtime_config.cc) 检查配置文件和直接传入 `KvClientConfig` 的调用路径。
- [模型布局](runtime_layout.cc) 通过 SDK 确认不同来源的逻辑分组共用一个对象时，偏移、读写、查询大小、越界处理与删除均符合布局。
- `kvclient_runtime_observability` 验证日志与指标接入。
- [SDK 并发](qualification_sdk.cc) 用四个线程共享一个实例，校验 namespace 隔离、混合读写删查、
  乱序取结果、结果未取时继续提交、超时消费和停机排空。参数指定轮数，默认 4。
- [控制面](qualification_control.cc) 校验多源视图、主备切换和跨进程共享。
  `--live` 额外覆盖源损坏、恢复、版本固定和淘汰。使用临时文件与独立共享区。
- [故障注入](qualification_faults.cc) 复用本地盘框桩，覆盖已发未回、BUSY 重发期间的等待超时和关停排空、SQ 信号、
  CID 回绕、健康数据 QP 继续服务，以及专用管理或数据通路丢失后的重建。
- [规模用例](qualification_scale.cc) 在 FakeProvider 上建立 800 和 200 个逻辑节点，
  每节点 8 个数据 QP。单任务读取 81920 项，核对全部数据和连接回收。
  该用例串行运行。硬件队列容量与性能需要在目标设备上单独测量。

## 替换依赖

[modules.cmake](modules.cmake) 中每个模块通过 `REAL` 声明真实源文件，通过 `STUBS` 选择
[桩](stubs/)的文件名，省略扩展名。每个符号只链接一份强定义。模块测试目标不链接
`libkv_client.so`，桩也不会进入该库。测试使用生产头文件。个别桩有精简的私有 Impl，测试只通过
对应模块的公开声明调用它，避免混用不同的 Impl 定义。

例如 Worker 单测使用真实 `worker.cc`。Scheduler 桩提供 Node 10 的任务，SendPipeline 桩可选中该节点，
但在绑定前返回 IO_ERROR。Pipeline 单测则改用真实 `send_pipeline.cc`，CM 桩提供
Node 10、Connection 7、QP 2 和 16 个 IO 额度，BufferManager 桩只提供一个槽，响应为 IO_ERROR。
按测试需要可派生 [test::Provider](stubs/provider.h) 并覆写特定操作。桩没有完整的运行时状态机。

整库测试使用真实 Scheduler、Transport 和 BufferManager。
[runtime_storage](runtime_storage.cc) 用 BufferManager 正常封组，再验证 FakeProvider 的异步读写、稀疏值、
跨页数据、BUSY、错误和回收。[runtime_sdk](runtime_sdk.cc) 和 [runtime_stress](runtime_stress.cc)
覆盖 SDK 读写删查、超时、恢复、并发和排空。完整回归清单见[上层说明](../README-zn.md)。

## 本地盘框桩

默认构建也能运行 `ctest -L '^cpu_roce$' --output-on-failure`。完整的 [runtime_cpu_roce](runtime_cpu_roce.cc)
从 SDK 入口执行，使用与生产库相同的核心目标文件，仅在链接时用
[cpu_roce_appliance.cc](stubs/cpu_roce_appliance.cc) 提供设备入口。桩在 IPv4 回环地址上监听 TCP，复用控制报文编解码。
它在同一进程内独立解析 SEND 的 SQE，按端口、地址、长度和 rkey 校验访问范围，用内存模拟盘端数据，
将响应写回注册区，最后发布 DWORD3。测试无需启动外部服务，桩不会链接进生产库。

第 128 条发送完成时故意扣住盘端回写。此时任务仍在途，注销返回 RESOURCE_BUSY。
释放回写后才能完成任务并注销。[故障测试](qualification_faults.cc)还会扣住第 128 条回包，
再让 24 条命令产生 Flush CQE。跨批轮询回收错误后，桩延迟报告排空，检查 MR、任务及连接均保留，
确认排空后再验证逐槽结算、重连和读写。[连接管理单测](connection_ut.cc)覆盖先归齐额度后排空 CQ。
[驱动单测](verbs_device_driver_ut.cc)在模拟的 verbs 接口上验证满深度 128、部分提交、
无信号尾部、共享发送槽的回收和注销失败重试。[CPU 运行测试](runtime_cpu_roce.cc)检查跨 QP 合链和 SQ 分段。
另测 BUSY、超时、管理 QP、不兼容的 Key 长度拒绝及多节点并发。
真实 libibverbs 构建和实机验收条件见[KVClient 说明](../README-zn.md)。

## Soft-RoCE 双进程联调

单机可按[双虚拟机搭建和复跑说明](rxe/README-zn.md)自动启动两端并校验抓包。
下文介绍已有两台隔离测试机时的手工运行方式。

仅在隔离的测试网络上运行。客户端会在 `rxe-test` 命名空间写入和删除固定测试键。
[模拟盘框](rxe_appliance.cc)和[客户端](rxe_client.cc)使用各自进程的 libibverbs 和 RC QP。
生产库和客户端不使用设备桩。盘框复用控制面报文定义，独立解析数据面 SQE，
由盘框接收 SEND、执行 Store 的 RDMA READ 和 Load 的 RDMA WRITE。盘框先回写响应正文，
再单独 WRITE 四字节 DWORD3，客户端按 CID 识别。该发布顺序需要和真实盘框单独核对。

在 `kv_semantics/` 目录构建，依赖 Linux、C++17、CMake 和 libibverbs 开发包。
这两个二进制需要显式启动，不加入默认 CTest，也不会自动操作网卡。

```sh
cmake -S . -B build/kvclient-roce -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_UNIT_TESTS=ON -DKVCLIENT_MODULE=all -DKVCLIENT_ENABLE_CPU_ROCE=ON
cmake --build build/kvclient-roce -j8 --target kvclient_rxe_appliance kvclient_rxe_client
```

准备两台已互通的 Linux 测试机或虚拟机。内核需支持 RXE，用户空间需有
iproute2、ibverbs-utils 和 RXE provider。普通虚拟以太网即可。
在两台机器上分别构建，或确保测试程序能加载同一构建的 `libkv_client.so` 和 `libkv_metrics.so`。
用 `ulimit -l` 检查锁页额度，建议两端各至少 16 MiB，以覆盖响应区、发送区和业务 MR。
以下示例使用隔离网卡 eth0，客户端为 192.0.2.10，盘框为 192.0.2.20。
在各自测试机上检查网卡、GID 和链路。仅在没有对应 RXE 设备时创建。

```sh
ip -br addr
sudo modprobe rdma_rxe
sudo modprobe ib_uverbs
rdma link show
# 仅在没有对应 RXE 设备时执行下一行
sudo rdma link add rxe0 type rxe netdev eth0
rdma link show
ibv_devinfo -d rxe0 -v
```

确认两端均为 ACTIVE，选择与本机 IPv4 对应的 GID 下标，示例为 1。
盘框只接受一次 TCP 建链，测试需允许两端 TCP 18001 和 RoCEv2 UDP 4791 通信。
盘框出现 `READY` 后 60 秒内启动客户端。两端均设置外部超时，避免驱动异常导致进程挂起。

```sh
# 盘框端，等待 READY
timeout -k 5s 180s build/kvclient-roce/kvclient_rxe_appliance 192.0.2.20 18001 rxe0 1
# 客户端，最后一个参数是单条 value 的字节数，缺省 64
timeout -k 5s 180s build/kvclient-roce/kvclient_rxe_client 192.0.2.10 192.0.2.20 18001 1 8195
```

每次运行重新启动盘框。测试用一条 M800 数据 QP，四个不同的 8 字节 Key，独立的
读写 MR 和 16 字节远端偏移。覆盖部分命中、未命中条目不改写、128 条发送后的 SQ 复用、
删除及注销。成功要求两个进程都以 0 退出，客户端打印 `RXE client PASS`，盘框统计 `commands=136 replies=136`、
`rdma_reads=4 rdma_writes=278`。若使用 8195 字节或 65536 字节，数据还会跨越多个 MTU。
这些计数是操作数，网络包数量会受分段和重传影响。单连接模拟盘框仅供功能验证，不持久化数据。

若本次手动创建了 `rxe0`，测试结束后可在对应测试机执行 `sudo rdma link delete rxe0`。
保留测试前已有的设备。
