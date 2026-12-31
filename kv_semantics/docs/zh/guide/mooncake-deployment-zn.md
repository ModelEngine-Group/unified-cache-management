<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# 在 Mooncake ExternalStore 中使用 KVClient

[English](../../en/guide/mooncake-deployment.md) · [客户端配置](kv-client-user-guide-zn.md) · [插件源码](../../../src/mooncake/kvclient_plugin.cc)

Mooncake 在持有 Store 客户端的进程中加载这个可选动态库。每个插件实例从配置文件创建一个 KVClient。
Mooncake 的租户标识用作 KVClient 命名空间。在存储视图中配置该命名空间以及键解析器派生出的名称。

## 编译和安装

使用与运行时 Mooncake 匹配的 `external_store_plugin.h`，将 `MOONCAKE_PLUGIN_INCLUDE_DIR` 指向
存放该头文件的目录。Mooncake 源码中通常位于 `mooncake-store/include/storage/external`，
已安装的 SDK 中可能位于 `include/mooncake_store`。请在 `kv_semantics/` 目录执行以下命令。

```sh
test -f "$MOONCAKE_PLUGIN_INCLUDE_DIR/external_store_plugin.h"
cmake -S . -B build/mooncake -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MOONCAKE_PLUGIN=ON \
  -DMOONCAKE_PLUGIN_INCLUDE_DIR="$MOONCAKE_PLUGIN_INCLUDE_DIR" \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/mooncake --target kvclient_mooncake_plugin --parallel
cmake --install build/mooncake --prefix "$PWD/build/mooncake/install" --component ucm
```

此示例使用主机内存和内存模拟后端。连接实际盘框时，在配置构建时加入 `-DKVCLIENT_ENABLE_CPU_ROCE=ON`，
在客户端配置中选择 `provider.type=cpu_roce`。此路径要求可用的 RDMA 环境和兼容的对端。
部署时将 `libkvclient_mooncake_plugin.so`、`libkv_client.so` 和 `libkv_metrics.so` 保留在同一目录。

在本地验证插件 ABI 时，额外配置 `-DBUILD_UNIT_TESTS=ON`，构建 `kvclient_mooncake_abi`，
运行 `ctest --test-dir build/mooncake -R kvclient_mooncake_abi --output-on-failure`。
该测试直接调用插件，动态加载还需在实际 Store 客户端中单独验证。

## 设置进程环境

[主机示例](../../../examples/host.cfg) 提供 `demo` 命名空间，使用同名测试租户。
实际部署时按需修改 `kvns` 和端点列表。如果所用的 Mooncake 运行时使用 ExternalStore 环境变量，
在 Store 初始化前设置它们。

```sh
export MC_EXTERNAL_STORE_PLUGIN="$PWD/build/mooncake/install/lib/libkvclient_mooncake_plugin.so"
export SDK_CONFIG="$PWD/examples/host.cfg"
export MC_EXTERNAL_STORE_OPTIONS="$(python3 -c 'import json, os; print(json.dumps({"config_path": os.environ["SDK_CONFIG"]}))')"
```

每个创建 Store 客户端的工作进程都需要这些设置。如果调用方通过 IPC 访问独立的 Store 客户端，
则在该服务的进程环境中设置。相关进程都需要能访问这两个文件。Mooncake 的 Master 地址和传输配置
仍由自身配置管理。KVClient 通过 `KvClientConfig::LoadFromFile` 单独读取客户端配置。
如需只使用 Mooncake 原生存储，在重启相关进程前取消 `MC_EXTERNAL_STORE_PLUGIN` 和
`MC_EXTERNAL_STORE_OPTIONS`。

## 注册内存并传输

- 在提交切片前，通过 Mooncake 注册完整内存区域。CPU-RoCE 和 FAKE 使用 `MC_STORE_HOST`。
  构建时启用 [AIV-RoCE](../../../README-zn.md#aiv-roce) 后，使用 `MC_STORE_DEVICE` 和
  HBM 所在的逻辑设备号。加载插件的进程需在创建客户端前初始化 ACL，并保持到客户端退出完成。
- 普通传输用之前各切片长度之和计算对象偏移。范围传输使用每个切片的 `object_offset`。
  每个非空切片都必须落在已注册区域内。
- 插件通过 `CacheKey::FromString` 解析键。不同进程应使用一致的引擎和布局配置。
  开启偏移映射后传入逻辑偏移，并确保视图覆盖映射后的命名空间。
- 每个异步操作只等待一次，传入原始对象数量。逐项检查状态和字节数，关注缺失键及部分失败。
  操作完成后、销毁实例前注销缓冲区。

## 验证部署

```sh
test -r "$SDK_CONFIG"
test -r "$MC_EXTERNAL_STORE_PLUGIN"
nm -D "$MC_EXTERNAL_STORE_PLUGIN" | grep mooncake_external_store_get_api
ldd "$MC_EXTERNAL_STORE_PLUGIN"
```

1. 确认插件已导出 API 符号，所有动态库依赖都能解析。启动 Store 客户端，检查插件初始化日志，
   排查加载或配置错误。
2. 在专用测试租户中注册主机内存，写入对象，查询后将其读取到另一缓冲区，逐字节比较。
   删除对象后验证查询未命中。
3. 通过 Store 跟踪记录确认请求已到达外部后端。仅命中 Mooncake 自身缓存无法验证外部路径。
   使用 `FAKE` 时在同一实例内完成整个检查，退出时数据会被释放。

注册失败时检查切片是否超出注册区间，或是否传入了设备缓冲区。对象缺失时核对租户、
命名空间、键编码及路由配置。连接故障参阅 [RoCE 要求](kv-client-user-guide-zn.md#roce-与故障排查)。
