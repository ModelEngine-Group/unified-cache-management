<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->
# Mooncake 使用 KVClient 作为 ExternalStore 部署指南

[English](../../en/guide/mooncake-deployment.md)

已有的推理服务通过 Mooncake Store 读写 KV Cache。启用外部存储后，推理引擎继续使用原有的 Mooncake connector，由每个 Mooncake Client 在进程内加载 KVClient 插件：

- **写入（Put）**：同时向 Mooncake 原生存储和 KVClient 提交写入，逐 key 合并结果；任一路完整写入成功即返回成功。
- **查询与读取（Exist / Get）**：优先查询 Mooncake Master，对象缺失或副本未就绪时自动转向 KVClient 查询与读取。

模型、缓存布局和逐层传输的支持范围以 [Mooncake 推理引擎集成文档](https://github.com/nrj868/Mooncake/tree/develop/docs/source/deployment/integrations)及对应引擎版本为准。KVClient 支持多种传输 Provider（如 `AICPU`、`AIV` 及用于无 ASU 环境验证的 `FAKE`），其硬件、运行时与 Provider 约束见 [KVClient 构建环境](../../en/guide/kv-test.md#build-and-environment)。下文以 Ascend 环境为例给出通用构建与部署步骤，并在第 4 节以 `FAKE` Provider 为例演示配置。

## 1. 准备构建环境并下载源码

在推理引擎的构建容器（或宿主机环境）中，以 `root` 身份按操作系统发行版安装编译依赖与 `patchelf`（已安装 `shca-tools` 的环境自带 verbs 开发库，下方脚本会自动跳过系统 RDMA 开发包以避免冲突）。

**Ubuntu**

```bash
rdma_deps=()
if ! dpkg-query -W -f='${Status}' shca-tools 2>/dev/null | grep -q 'install ok installed'; then
  rdma_deps=(libibverbs-dev librdmacm-dev)
fi
apt-get update && \
apt-get install -y --no-install-recommends \
  build-essential cmake ninja-build pkg-config git ca-certificates patchelf python3-dev \
  libyaml-cpp-dev libgflags-dev libgoogle-glog-dev libjsoncpp-dev libboost-dev \
  libcurl4-openssl-dev libssl-dev zlib1g-dev libzstd-dev libxxhash-dev \
  libunwind-dev libnuma-dev "${rdma_deps[@]}"
```

**openEuler 24.03 LTS SP4**（软件源需包含 [everything](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/) 和 [EPOL](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/EPOL/main/aarch64/Packages/)）

```bash
rdma_deps=()
if ! rpm -q shca-tools >/dev/null 2>&1; then
  rdma_deps=(rdma-core-devel)
fi
dnf install -y \
  gcc gcc-c++ make cmake ninja-build pkgconf git ca-certificates patchelf python3-devel \
  yaml-cpp-devel gflags-devel glog-devel jsoncpp-devel boost-devel \
  libcurl-devel openssl-devel zlib-devel zstd-devel xxhash-devel \
  libunwind-devel numactl-devel "${rdma_deps[@]}"
```

切换到启动推理引擎实际使用的 Python 环境，并加载 CANN 环境变量（`set_env.sh` 会导出 `ASCEND_HOME_PATH` 供 Mooncake CMake 使用，下方同时设置 `ASCEND_ROOT` 供 KVClient CMake 使用）。若镜像中的 CANN 安装在其他位置，请先将 `CANN_ENV` 指向对应版本的 `set_env.sh`。

```bash
export PYTHON="${PYTHON:-$(command -v python3)}"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
fi
export ASCEND_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/$(uname -m)-linux"

"$PYTHON" -c 'import sys; print(sys.executable, sys.version)'
ls "$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')/Python.h" \
   "$ASCEND_ROOT/include/acl/acl.h" \
   "$ASCEND_ROOT/lib64/libascendcl.so"
```

确认上述三个头文件与动态库均存在。随后拉取两个仓库的 `develop` 分支：

```bash
export CODE_ROOT="$HOME/kvclient-mooncake"
export SDK_SRC="$CODE_ROOT/unified-cache-management/kv_semantics"
export MC_SRC="$CODE_ROOT/Mooncake"
export SDK_BUILD="$CODE_ROOT/build/kvclient"
export MC_BUILD="$CODE_ROOT/build/mooncake"

mkdir -p "$CODE_ROOT"
git clone --branch develop https://github.com/ModelEngine-Group/unified-cache-management.git "$CODE_ROOT/unified-cache-management"
git clone --branch develop https://github.com/nrj868/Mooncake.git "$MC_SRC"
git -C "$MC_SRC" submodule update --init extern/pybind11
```

CMake 配置阶段默认会联网拉取第三方依赖（KVClient 的 `fmt`/`spdlog`/`zlib` 及 Mooncake 的 `yalantinglibs`），请确保构建节点具备网络访问或已配置镜像源（如 Mooncake 支持通过 `ASCEND_GITHUB_MIRROR_URLS` 指定 GitHub 镜像前缀）。

## 2. 编译 Mooncake 和 KVClient

### 2.1 编译 Mooncake

按部署所需的传输后端和元数据服务配置编译 Mooncake。以下示例使用 C++ Store、Ascend Direct 和动态库。[Mooncake 源码构建文档](https://github.com/nrj868/Mooncake/blob/develop/docs/source/getting_started/build.md)

```bash
cmake -S "$MC_SRC" -B "$MC_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DPython3_EXECUTABLE="$PYTHON" \
  -DUSE_ASCEND_DIRECT=ON -DWITH_STORE_RUST=OFF \
  -DUSE_TENT=OFF -DUSE_ETCD=OFF -DUSE_REDIS=OFF \
  -DYLT_ENABLE_IBV=OFF -DENABLE_DEBUG_SYMBOLS=OFF \
  -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF \
  -DCMAKE_POLICY_DEFAULT_CMP0169=OLD -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$MC_BUILD" --target mooncake_master store engine --parallel 8
```

### 2.2 编译 KVClient 和 Mooncake 插件

开启 `BUILD_MOONCAKE_PLUGIN`，将 `MOONCAKE_PLUGIN_INCLUDE_DIR` 设为 `external_store_plugin.h` 所在目录。

| Mooncake 来源 | 头文件目录 |
| --- | --- |
| 第 2.1 节使用的源码 | `$MC_SRC/mooncake-store/include/storage/external` |
| 原生安装 | `<Mooncake 安装前缀>/include/mooncake_store` |
| 带 Store 的 Python wheel | `<site-packages>/mooncake/include` |

下例使用源码中的头文件并启用 `FAKE` Provider。`AICPU` 和 `AIV` 的编译选项与依赖见 [KVClient 构建环境](../../en/guide/kv-test.md#build-and-environment)。

```bash
cmake -S "$SDK_SRC" -B "$SDK_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MOONCAKE_PLUGIN=ON \
  -DMOONCAKE_PLUGIN_INCLUDE_DIR="$MC_SRC/mooncake-store/include/storage/external" \
  -DRUNTIME_ENVIRONMENT=ascend \
  -DASCEND_ROOT="$ASCEND_ROOT" \
  -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON \
  -DBUILD_KV_CLIENT_PROVIDER_AICPU=OFF \
  -DBUILD_KV_CLIENT_PROVIDER_AIV=OFF \
  -DBUILD_UNIT_TESTS=OFF
cmake --build "$SDK_BUILD" --parallel 8
cmake --install "$SDK_BUILD" --component ucm --prefix "$CODE_ROOT/install"
```

## 3. 更新 Python 环境中的 Mooncake 包

以下步骤用于**原地更新已安装 `mooncake-transfer-engine` 的 Python 环境**，将本次编译的 Python 扩展、Mooncake 动态库、`mooncake_master` 安装到同一目录，并通过 `patchelf` 将 `RPATH` 设为 `$ORIGIN`。若第 2.1 节调整了 Mooncake 构建选项，请参考 Mooncake 文档并按实际编译产物调整下方 `artifacts` 中的 Mooncake 库列表：

```bash
MC_PY_DIR="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("platlib") + "/mooncake")')"
EXT_SUFFIX="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

artifacts=(
  "$MC_BUILD/mooncake-integration/_store$EXT_SUFFIX"
  "$MC_BUILD/mooncake-integration/engine$EXT_SUFFIX"
  "$MC_BUILD/mooncake-common/libasio.so"
  "$MC_BUILD/mooncake-common/src/libmooncake_common.so"
  "$MC_BUILD/mooncake-transfer-engine/src/libtransfer_engine.so"
  "$MC_BUILD/mooncake-transfer-engine/src/transport/ascend_transport/ascend_transport.so"
  "$MC_BUILD/mooncake-store/src/libmooncake_store.so"
  "$MC_BUILD/mooncake-store/src/mooncake_master"
)

(
  set -e
  for artifact in "${artifacts[@]}"; do test -r "$artifact"; done
  install -d "$MC_PY_DIR/store"
  install -m 755 "${artifacts[@]}" "$MC_PY_DIR/"
  install -m 644 "$MC_SRC/python/mooncake/"{__init__,buffer_pool}.py "$MC_PY_DIR/"
  install -m 644 "$MC_SRC/python/mooncake/store/__init__.py" "$MC_PY_DIR/store/"
  for artifact in "${artifacts[@]}"; do
    patchelf --set-rpath '$ORIGIN' "$MC_PY_DIR/${artifact##*/}"
  done
)
```

使用同一个 Python 解释器检查 Mooncake 的安装路径。

```bash
"$PYTHON" - <<'PY'
from pathlib import Path
from mooncake import _store, engine
from mooncake.store import MooncakeDistributedStore

print(_store.__file__, engine.__file__, sep="\n")
paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
for path in sorted(paths):
    if Path(path).name == "libmooncake_store.so":
        print(path)
PY
```

输出路径应位于 `$MC_PY_DIR` 目录下。客户端在第 5 节初始化 Store 时加载 KVClient 插件。

## 4. 配置 KVClient

建议在独立的运行目录（`$RUN_DIR`）下维护部署配置，避免直接修改源码树中的 `kv_test.conf`，并确保各推理 worker 可读取配置文件。

### 4.1 生成配置文件（以 FAKE 为例）

下面**以 FAKE 为例**（无需启动真实 ASU 服务，直接将对象落盘到指定目录，详见 [FAKE Provider 说明](../../en/guide/kv-test.md#fake-provider)），生成 **vLLM Ascend** 的客户端配置 `kvclient.conf` 与视图文件 `kv_client_view.conf`。`FAKE_STORE_DIR` 须可读写；多节点复用 KV Cache 时，须将 `FAKE_STORE_DIR` 指向各 worker 挂载的同一共享目录（各节点同名的本地目录只会保存各自写入的对象）。若部署真实 ASU 环境（如 `AICPU` 或 `AIV`），将 `transport.provider_type`、视图及 `asu_info.<id>` 替换为实际集群配置即可。

```bash
export RUN_DIR="$CODE_ROOT/run"
export SDK_CONFIG="$RUN_DIR/kvclient.conf"
export FAKE_STORE_DIR="$RUN_DIR/fake-store"   # 多节点复用时改为共享存储挂载目录

mkdir -p "$RUN_DIR" "$FAKE_STORE_DIR"

cat > "$RUN_DIR/kv_client_view.conf" <<'EOF'
view_epoch=1
view_id=1
asu_ids=1
asu_info.1=protocol=TCP,local.comm_id=127.0.0.1,port=19001
EOF

cat > "$SDK_CONFIG" <<EOF
client.client_id=mooncake-fake
client.namespace_value_sizes=tenant-a:4096,tenant-b:8192
wait_timeout_ms=5000
client.use_batch_io_for_single_key=true
view.config_path=$RUN_DIR/kv_client_view.conf
inference.engine=vllm_ascend

transport.asu_ids=1
asu_info.1=protocol=TCP,local.comm_id=127.0.0.1,port=19001
transport.provider_type=FAKE
transport.device_id=0
transport.sc=true
transport.fake_backend.path=$FAKE_STORE_DIR
transport.fake_backend.latency_us=1000
transport.fake_backend.worker_threads=8
transport.fake_backend.complete_immediately=false
EOF
```

### 4.2 关键配置项说明

| 配置项 | 设置依据 |
| --- | --- |
| `client.client_id` | 客户端标识。可按节点或 worker 实例区分；FAKE 模式下多个 worker 也可共用同一值。 |
| `wait_timeout_ms` | SDK 默认等待与传输任务超时时间（毫秒）。未配置时代码默认值为 `100` ms，大块 KV Cache 读写建议显式设为 `5000` 或更高。 |
| `inference.engine` | 按产生 key 的推理引擎选择 key 与 namespace 解析规则：vLLM Ascend 使用 `vllm_ascend`，SGLang 使用 `sglang`，不做引擎特定解析时使用 `generic`。 |
| `transport.provider_type` | 选择已编译启用的传输 Provider（`FAKE`、`AICPU` 或 `AIV`）。 |
| `view.config_path`、`transport.asu_ids`、`asu_info.<id>` | 配置 ASU 节点列表与通信端点，客户端与视图文件中的节点 ID 须一致。FAKE 示例中使用 ID `1` 和占位 TCP 端点构造视图；Mooncake 自身的传输协议仍由原 Mooncake 配置决定。 |
| `transport.device_id` | 本地 ACL 逻辑卡号（如 AICPU 和 FAKE 均优先沿用调用线程已绑定的设备，未绑定时回退到该配置值）。多卡部署时，worker 应在完成本地 NPU 绑定后再初始化 Mooncake Client。 |
| `transport.fake_backend.*` | 仅 `FAKE` Provider 使用（SDK 直接加载配置时须带 `transport.` 前缀）。`complete_immediately=false` 会在 `path` 下按 `asu-<nodeId>/ns-<gnsid>/<key-hash>.bin`（`<gnsid>` 为解析后 namespace 的 `XXH32` 十进制哈希值）实际读写文件，`latency_us` 为模拟延迟微秒数，`worker_threads` 为后台文件 I/O 线程数；设为 `true` 则跳过文件 I/O 且查询始终返回未命中。 |
| `client.namespace_value_sizes` | 格式为 `namespace:bytes`（多项用逗号分隔），为需要自动分配接收缓冲区的单对象读取提供固定字节数。推理引擎常规 KV Cache 读写均已指定目标长度，无需配置此项。文件模式 FAKE 使用该配置判断写入是否完整。 |

使用 **SGLang** 时，将 `$SDK_CONFIG` 中的 `inference.engine` 改为 `sglang`。部分 SGLang 版本在启动阶段会写入并读回一个 4096 字节的预热对象；若关闭了 Mooncake 内存池（如 `global_segment_size=0`），需同时补充租户默认 namespace 的对象长度（默认租户为 `default`，自定义租户请替换为 Mooncake 配置中的 `tenant_id`）：

```ini
inference.engine=sglang
client.namespace_value_sizes=default:4096
```

### 4.3 模型布局与偏移对齐

默认关闭模型偏移映射。关闭时，KVClient 忽略 `model.*` 参数，保留调用方传入的偏移，并使用手动配置的命名空间容量。若上游已完成对齐，请保持关闭。

如需启用偏移映射，请设置 `client.enable_offset_mapping=true`，参照 [kv_test_aicpu.conf](../../../kv_test/kv_test_aicpu.conf) 填写与推理引擎一致的模型参数，并将 `model.base_kvns` 设为 Mooncake 租户名。初始化时，KVClient 将每个 Slice 的起始偏移按 512 B 对齐，并据此计算各命名空间的容量。最后一个 Slice 的尾部不额外补齐。更换布局后，请勿复用旧缓存。

独立安装 SDK 后，可运行以下命令离线计算命名空间容量。工具读取推理引擎和模型参数，每行输出一条 `namespace:bytes`。计算前无需在客户端开启偏移映射。

```bash
"$CODE_ROOT/install/bin/kv_ns_size_tool" --config "$SDK_CONFIG"
```

在 vLLM-Ascend v0.30.0 中，DeepSeek-V4.1-Flash 同一 Block 的所有 SWA 组（包括已启用的 DSpark 层）在 `<base_kvns>_swa_pp0` 命名空间中共用一个 Key。请将 `model.mtp_layers` 设为实际存储的 DSpark 层数，未启用时设为 0，启用全部草稿层时设为 3。ASU 收齐该 Key 对应的所有预期 Slice 后才会返回命中。删除任一组都会使整个 Key 失效。

## 5. 启用 ExternalStore 并启动服务

### 5.1 配置环境变量并启动

Mooncake Master 可沿用原有的启动方式、监听地址和端口。
将以下环境变量加入**创建进程内 Mooncake Client（`RealClient`）的推理进程启动脚本**中；多节点部署时须传递给每个 worker（若采用独立 Store Client 守护进程配合 IPC `DummyClient` 的部署形态，则须配置在独立 Store Client 守护进程侧）：

第 2.2 节将插件和三个 SDK 依赖库一起安装到 `$CODE_ROOT/install/` 下的平台库目录。在各 worker 上将 `MC_EXTERNAL_STORE_BACKEND` 设为 `plugin`，并在 `MC_EXTERNAL_STORE_OPTIONS` 中传入 `plugin_path`（须包含 `/`）和 `config_path`；不设置 `MC_EXTERNAL_STORE_BACKEND` 时仅使用 Mooncake 原生存储。下例的 `CMAKE_INSTALL_LIBDIR` 为 `lib`，若配置为 `lib64` 等其他目录，请使用对应路径。

```bash
export SDK_CONFIG="${SDK_CONFIG:-$HOME/kvclient-mooncake/run/kvclient.conf}"  # 替换为该 worker 上的实际路径
export PLUGIN_PATH="${CODE_ROOT:-$HOME/kvclient-mooncake}/install/lib/libkvclient_mooncake_plugin.so"
export MC_EXTERNAL_STORE_BACKEND=plugin
export MC_EXTERNAL_STORE_OPTIONS="{\"plugin_path\":\"$PLUGIN_PATH\",\"config_path\":\"$SDK_CONFIG\"}"
```

引擎原有的 Mooncake 配置保持不变，继续提供 Master 地址、传输协议与本地缓冲区参数。若需隔离验证 KVClient 外部读回（避免读请求直接命中 Mooncake 内存池），可在启动服务前将各节点 Mooncake 配置中的 `global_segment_size` 设为 `0`，同时保持 `local_buffer_size` 非 `0`。

### 5.2 vLLM Ascend v0.30.0 显存缓冲区注册要求

KVClient 要求所有参与读写的 host / device 缓冲区先通过 Mooncake 注册。在 vLLM Ascend `v0.30.0` 的 `AscendStoreConnector` 中（见 [v0.30.0 连接器实现](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py)），仅在使用独立 Transfer Engine 分支时才会调用 `store.register_buffer()`，由 Mooncake 同步向 KVClient 注册同一块显存。

该分支要求环境变量 `ASCEND_GLOBAL_RESOURCE_CONFIG` 非空，且 `ASCEND_ENABLE_USE_FABRIC_MEM` 不为 `1`。未采用 Fabric Memory 的部署可在启动脚本中补充以下命令（已有资源配置会保留）：

```bash
if [[ -z "${ASCEND_GLOBAL_RESOURCE_CONFIG:-}" ]]; then
  export ASCEND_GLOBAL_RESOURCE_CONFIG='{}'
fi
```

## 6. 验证部署生效

1. **检查初始化日志**：启动推理服务并完成 Mooncake Store 初始化后，确认 worker 日志中出现外部后端初始化成功的记录，且无配置加载或内存注册报错：
   ```text
   Initialized external store: .../libkvclient_mooncake_plugin.so
   ```
2. **验证缓存卸载与读回**：
   - 发送推理请求触发 KV Cache 写入；若采用第 4 节的 `FAKE` 示例，可执行 `find "$FAKE_STORE_DIR" -type f -name '*.bin'`，确认在 `asu-<nodeId>/ns-<gnsid>/` 子目录下生成了以 `<16位十六进制哈希>.bin` 命名的缓存对象文件。
   - 在 `global_segment_size=0` 配置下使用相同前缀再次发起请求，确认引擎记录了外部缓存加载、推理结果正常，且日志中无 `KVClient load`、`KVClient store` 或 `KVClient entry failed` 告警。
