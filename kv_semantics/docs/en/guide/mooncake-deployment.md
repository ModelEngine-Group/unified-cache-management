<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->
# Deployment Guide for Mooncake using KVClient as ExternalStore

[中文版](../../zh/guide/mooncake-deployment.md)

An inference service that already reads and writes its KV cache through Mooncake Store can keep its existing connector. When the external store is enabled, each Mooncake client loads the KVClient plugin into its own process:

- **Writes.** Mooncake submits writes to both its native store and KVClient, merging results per key. A key succeeds once at least one backend writes the complete object.
- **Lookups and reads.** Mooncake queries Mooncake Master first, and automatically falls back to KVClient when an object is missing or its replica is not ready.

Support for models, cache layouts, and layer-wise transfers depends on the [Mooncake inference engine integrations](https://github.com/nrj868/Mooncake/tree/develop/docs/source/deployment/integrations) and the corresponding engine version. KVClient supports multiple transport providers (`AICPU`, `AIV`, and `FAKE` for testing without a live ASU service); see [KVClient build environment](./kv-test.md#build-and-environment) for hardware, runtime, and provider requirements. The steps below provide the general build and deployment workflow on Ascend, using Fake as an example in Chapter 4.

## 1. Preparing the Build Environment and Source Code

In the inference engine's build container (or on the host), run the commands for your distribution as `root` to install the build dependencies and `patchelf`. If `shca-tools` is installed, it already supplies the verbs development libraries, and the script skips the distribution's RDMA development packages to avoid package conflicts.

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

**openEuler 24.03 LTS SP4** (enable both the [everything](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/) and [EPOL](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/EPOL/main/aarch64/Packages/) repositories)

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

Activate the Python environment that runs the inference engine and source the CANN environment (`set_env.sh` exports `ASCEND_HOME_PATH` for Mooncake CMake, while KVClient CMake uses `ASCEND_ROOT`). If CANN is installed elsewhere in the image, point `CANN_ENV` to that installation's `set_env.sh` first.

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

Confirm that `Python.h`, `acl/acl.h`, and `libascendcl.so` are present. Then clone the `develop` branch of each repository and initialize Mooncake's `pybind11` submodule:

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

During configuration, CMake fetches third-party dependencies (`fmt`, `spdlog`, and `zlib` for KVClient, and `yalantinglibs` for Mooncake). Ensure the build host has network access or a configured mirror (for example, Mooncake accepts GitHub mirror prefixes via `ASCEND_GITHUB_MIRROR_URLS`).

## 2. Building Mooncake and KVClient

### 2.1 Building Mooncake

Build Mooncake with your usual transport and metadata settings. This example uses the C++ Store with Ascend Direct and shared libraries. [Mooncake source build guide](https://github.com/nrj868/Mooncake/blob/develop/docs/source/getting_started/build.md)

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

### 2.2 Building KVClient and the Mooncake Plugin

Enable `BUILD_MOONCAKE_PLUGIN` and set `MOONCAKE_PLUGIN_INCLUDE_DIR` to the directory containing `external_store_plugin.h`.

| Mooncake source | Header directory |
| --- | --- |
| Source checkout used in section 2.1 | `$MC_SRC/mooncake-store/include/storage/external` |
| Native installation | `<Mooncake install prefix>/include/mooncake_store` |
| Python wheel with Store support | `<site-packages>/mooncake/include` |

This example uses the header from the source checkout and enables the `FAKE` provider. For `AICPU` and `AIV` build options and dependencies, see the [KVClient build guide](./kv-test.md#build-and-environment).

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

## 3. Updating Mooncake in the Python Environment

These commands update a Python environment in place where `mooncake-transfer-engine` is already installed. They copy the compiled Python extensions, Mooncake shared libraries, and `mooncake_master` into the Mooncake package directory, setting `RPATH` to `$ORIGIN` so the dynamic loader resolves co-located libraries automatically. If you used different Mooncake build options in section 2.1, adjust the Mooncake library entries in `artifacts` according to your actual build outputs and the Mooncake documentation:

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

Verify the Mooncake installation with the same Python interpreter.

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

The printed paths should reside under `$MC_PY_DIR`. The client loads the KVClient plugin during Store initialization (section 5).

## 4. Configuring KVClient

Maintain deployment configuration files in a dedicated runtime directory (`$RUN_DIR`) accessible to all inference workers rather than modifying `kv_test.conf` in the source tree.

### 4.1 Generating Configuration Files (Using Fake as an Example)

Using Fake as an example (which writes objects to a directory so you can validate KV cache offload and retrieval without running a live ASU service; see [FAKE provider](./kv-test.md#fake-provider)), the commands below generate `kv_client_view.conf` and `kvclient.conf` for **vLLM Ascend**. Each worker requires read/write access to `FAKE_STORE_DIR`; for cross-node cache reuse, mount the same shared directory on all workers (identically named local directories on different nodes store only objects written locally). When deploying against a real ASU cluster (`AICPU` or `AIV`), replace `transport.provider_type`, the view, and `asu_info.<id>` with your cluster configuration.

```bash
export RUN_DIR="$CODE_ROOT/run"
export SDK_CONFIG="$RUN_DIR/kvclient.conf"
export FAKE_STORE_DIR="$RUN_DIR/fake-store"   # Use a shared mount for cross-node cache reuse.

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

### 4.2 Key Configuration Settings

| Setting | Purpose |
| --- | --- |
| `client.client_id` | Identifies the client. Workers can use separate IDs per node or instance, or share an ID in `FAKE` mode. |
| `wait_timeout_ms` | Default SDK wait and transfer task timeout in milliseconds. The code default is `100` ms; set this explicitly to `5000` ms or higher for large KV cache transfers. |
| `inference.engine` | Selects engine key and namespace resolution rules: `vllm_ascend` for vLLM Ascend, `sglang` for SGLang, or `generic` when no engine-specific parsing is needed. |
| `transport.provider_type` | Selects the transport provider enabled at build time (`FAKE`, `AICPU`, or `AIV`). |
| `view.config_path`, `transport.asu_ids`, `asu_info.<id>` | Configures ASU membership and endpoints; node IDs must match between the client and view files. The `FAKE` example uses ID `1` and a placeholder TCP endpoint to construct its view, while Mooncake's own configuration still governs Mooncake's transport protocol. |
| `transport.device_id` | Local ACL logical device ID (providers such as `AICPU` and `FAKE` prefer the device already bound to the calling thread and fall back to this value when unbound). On multi-NPU nodes, bind each worker to its local NPU before initializing its Mooncake client. |
| `transport.fake_backend.*` | Used only by the `FAKE` provider (fields must carry the `transport.` prefix when loaded directly by the SDK). With `complete_immediately=false`, `FAKE` reads and writes files under `path` as `asu-<nodeId>/ns-<gnsid>/<key-hash>.bin`, where `<gnsid>` is the decimal `XXH32` hash of the resolved namespace, `latency_us` is the simulated delay in microseconds, and `worker_threads` is the background file I/O thread count. Setting `true` skips file I/O and reports misses for all lookups. |
| `client.namespace_value_sizes` | Fixed object byte sizes (`namespace:bytes`, comma-separated) for single-object reads that automatically allocate destination buffers. Standard inference engine KV cache transfers supply target lengths and do not need this setting. File-backed FAKE uses these sizes to detect complete writes. |

For **SGLang**, change `inference.engine` to `sglang` in `$SDK_CONFIG`. Some SGLang versions write and read back a 4096-byte warmup object during startup; if the Mooncake memory pool is disabled (for example, `global_segment_size=0`), also configure the fixed size for the tenant's default namespace (`default` for the default tenant, or substitute `tenant_id` from the Mooncake configuration):

```ini
inference.engine=sglang
client.namespace_value_sizes=default:4096
```

### 4.3 Model Layout and Offset Alignment

Model offset mapping is disabled by default. When disabled, KVClient ignores `model.*`, preserves caller offsets and uses manually configured namespace sizes. Keep it disabled if the caller already aligns offsets. To compute namespace sizes and map offsets from the model layout, set `client.enable_offset_mapping=true` and supply the model settings.

When mapping is enabled, KVClient aligns the start of each slice to 512 bytes. It adds no padding after the last slice.

When enabling offset mapping, match the model settings in [kv_test_aicpu.conf](../../../kv_test/kv_test_aicpu.conf) to your engine configuration and set `model.base_kvns` to the Mooncake tenant name. KVClient computes namespace sizes at initialization. Do not reuse cached data after changing the layout.

To calculate namespace sizes offline, run the following command after installing the standalone SDK. The tool reads the engine and model settings and prints one `namespace:bytes` line per namespace. It can run before you enable offset mapping on the client.

```bash
"$CODE_ROOT/install/bin/kv_ns_size_tool" --config "$SDK_CONFIG"
```

For DeepSeek-V4.1-Flash on vLLM-Ascend v0.30.0, all SWA groups for a block, including enabled DSpark layers, share one key in `<base_kvns>_swa_pp0`. Set `model.mtp_layers` to the number of stored DSpark layers (0 when disabled, 3 for the full draft). ASU reports a hit only after receiving all expected slices for that key. Deleting any group invalidates the entire key.

## 5. Enabling ExternalStore and Starting the Service

### 5.1 Startup Environment

Start Mooncake Master with your existing command, listen address, and port.
Add the following environment variables to the startup script of the inference process that creates the in-process Mooncake client (`RealClient`). Pass them to every worker in multi-node deployments (if workers connect via an IPC `DummyClient`, set these variables on the standalone Store Client daemon instead):

Section 2.2 installs the plugin and its three SDK libraries together in the platform library directory under `$CODE_ROOT/install/`. Set `MC_EXTERNAL_STORE_BACKEND=plugin` and pass both `plugin_path` (must contain `/`) and `config_path` in `MC_EXTERNAL_STORE_OPTIONS` on each worker. Leave `MC_EXTERNAL_STORE_BACKEND` unset for native-only behavior. The example uses `lib` for `CMAKE_INSTALL_LIBDIR`; use your configured directory if it differs, for example `lib64`.

```bash
export SDK_CONFIG="${SDK_CONFIG:-$HOME/kvclient-mooncake/run/kvclient.conf}"  # Replace with the actual path on this worker.
export PLUGIN_PATH="${CODE_ROOT:-$HOME/kvclient-mooncake}/install/lib/libkvclient_mooncake_plugin.so"
export MC_EXTERNAL_STORE_BACKEND=plugin
export MC_EXTERNAL_STORE_OPTIONS="{\"plugin_path\":\"$PLUGIN_PATH\",\"config_path\":\"$SDK_CONFIG\"}"
```

Keep the engine's existing Mooncake configuration for the Master address, transport protocol, and local buffer parameters. To isolate KVClient external reads during verification (preventing reads from hitting the Mooncake memory pool), set `global_segment_size` to `0` in Mooncake's configuration on every node before startup while keeping `local_buffer_size` nonzero.

### 5.2 Device Buffer Registration in vLLM Ascend v0.30.0

KVClient requires every host or device buffer involved in I/O to be registered through Mooncake first. In vLLM Ascend `v0.30.0`, `AscendStoreConnector` (see the [v0.30.0 connector implementation](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py)) calls `store.register_buffer()` only on the independent Transfer Engine path, allowing Mooncake to register the same device memory with KVClient.

This path requires a nonempty `ASCEND_GLOBAL_RESOURCE_CONFIG` and `ASCEND_ENABLE_USE_FABRIC_MEM` not equal to `1`. Deployments that do not use Fabric Memory can add the following snippet to the startup script (preserving any existing configuration):

```bash
if [[ -z "${ASCEND_GLOBAL_RESOURCE_CONFIG:-}" ]]; then
  export ASCEND_GLOBAL_RESOURCE_CONFIG='{}'
fi
```

## 6. Verifying the Deployment

1. **Check initialization logs.** After starting the inference service and Mooncake Store initialization completes, confirm that the worker logs contain the external backend initialization message without configuration or memory-registration errors:
   ```text
   Initialized external store: .../libkvclient_mooncake_plugin.so
   ```
2. **Verify KV cache offload and retrieval.**
   - Send an inference request that triggers KV cache writes. When using the `FAKE` example from Chapter 4, run `find "$FAKE_STORE_DIR" -type f -name '*.bin'` to confirm that cached object files (`<16-digit-hex-hash>.bin`) are created under `asu-<nodeId>/ns-<gnsid>/`.
   - With `global_segment_size=0`, send another request sharing the same prefix and confirm that the engine records an external cache load, produces valid outputs, and logs no `KVClient load`, `KVClient store`, or `KVClient entry failed` warnings.
