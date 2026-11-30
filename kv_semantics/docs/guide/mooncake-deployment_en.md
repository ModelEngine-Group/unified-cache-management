<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->
# Deploying the KVClient FAKE backend with Mooncake

[中文版](./mooncake-deployment.md)

An inference service that already reads and writes its KV cache through Mooncake Store can keep its existing connector. When the `kvclient` external backend is enabled, each Mooncake client loads the KVClient SDK into its own process.

- **Writes.** Mooncake submits writes to both its native store and KVClient. It reports success for a key once the combined results show that at least one backend wrote the complete object.
- **Lookups and reads.** Read paths that support fallback prefer Mooncake replicas. If the object is missing or its replica is not ready, the client can look up and read the key through KVClient.
- **FAKE provider.** The provider stores objects in a directory so you can test KV cache offload and retrieval without running an ASU service.

The build and deployment commands below target Ascend. Support for models, cache layouts, and layer-wise transfers depends on the Mooncake connector and the inference engine version. Hardware, runtime, and provider requirements are documented separately. [Mooncake inference engine integrations](https://github.com/nrj868/Mooncake/tree/develop/docs/source/deployment/integrations) · [KVClient build environment](kv-test.md#build-and-environment) · [FAKE provider](kv-test.md#fake-provider)

## 1. Build environment and source repositories

In the inference engine's build container or on the host, run the commands for your distribution as `root` to install the build dependencies and `patchelf`. If `shca-tools` is installed, it already supplies the verbs development libraries. The commands skip the distribution's RDMA development packages in that case to avoid a conflict.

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

**openEuler 24.03 LTS SP4**

Enable both the everything and EPOL package repositories. [everything](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/) · [EPOL](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/EPOL/main/aarch64/Packages/)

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

Activate the Python environment that runs the inference engine. The CANN environment script exports `ASCEND_HOME_PATH` for the Mooncake build. KVClient uses `ASCEND_ROOT`. If the image installs CANN elsewhere, set `CANN_ENV` to that installation's `set_env.sh` before running these commands.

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

Confirm that `Python.h`, `acl/acl.h`, and `libascendcl.so` are present. Clone the `develop` branch of each repository and initialize Mooncake's pybind11 submodule.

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

During configuration, CMake fetches dependencies including `fmt`, `spdlog`, and `zlib` for KVClient and `yalantinglibs` for Mooncake. The build host needs network access or a configured mirror. Mooncake accepts GitHub mirror prefixes through `ASCEND_GITHUB_MIRROR_URLS`.

## 2. Building KVClient and Mooncake

Build the KVClient SDK first. Mooncake needs its headers at configure time and links against `libkv_client.so`.

```bash
cmake -S "$SDK_SRC" -B "$SDK_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRUNTIME_ENVIRONMENT=ascend \
  -DASCEND_ROOT="$ASCEND_ROOT" \
  -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON \
  -DBUILD_KV_CLIENT_PROVIDER_AICPU=OFF \
  -DBUILD_KV_CLIENT_PROVIDER_AIV=OFF \
  -DBUILD_UNIT_TESTS=OFF
cmake --build "$SDK_BUILD" --target kv_client --parallel 8
```

Enable `STORE_USE_KVCLIENT` and set `KVCLIENT_INCLUDE_DIR` and `KVCLIENT_LIBRARY`. The example builds the C++ Store with Ascend Direct. If your deployment uses other transports or metadata services, keep those build options and add the three KVClient settings and `-DBUILD_SHARED_LIBS=ON`. [Mooncake source build guide](https://github.com/nrj868/Mooncake/blob/develop/docs/source/getting_started/build.md)

```bash
cmake -S "$MC_SRC" -B "$MC_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DPython3_EXECUTABLE="$PYTHON" \
  -DUSE_ASCEND_DIRECT=ON -DWITH_STORE_RUST=OFF \
  -DUSE_TENT=OFF -DUSE_ETCD=OFF -DUSE_REDIS=OFF \
  -DYLT_ENABLE_IBV=OFF -DENABLE_DEBUG_SYMBOLS=OFF \
  -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF \
  -DCMAKE_POLICY_DEFAULT_CMP0169=OLD -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DSTORE_USE_KVCLIENT=ON \
  -DKVCLIENT_INCLUDE_DIR="$SDK_SRC/include" \
  -DKVCLIENT_LIBRARY="$SDK_BUILD/src/libkv_client.so"
cmake --build "$MC_BUILD" --target mooncake_master store engine --parallel 8
```

## 3. Updating Mooncake in the inference engine's Python environment

These commands update a Python environment that already has `mooncake-transfer-engine` installed. They place the Python extensions, Mooncake shared libraries, `mooncake_master`, and three KVClient shared libraries in the Mooncake package directory. Setting the runtime search path to `$ORIGIN` lets the loader find the libraries alongside the binaries.

Adjust the `artifacts` list if your build options differ from section 2.

- Omit `ascend_transport.so` if both `USE_ASCEND_DIRECT` and `USE_UBSHMEM` are disabled.
- For a non-legacy `USE_ETCD=ON` build, add `"$MC_BUILD/mooncake-common/etcd/libetcd_wrapper.so"`.
- For `USE_TENT=ON`, add `"$MC_BUILD/mooncake-transfer-engine/tent/src/metrics/libtent_metrics.so"`.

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
  "$SDK_BUILD/src/libkv_client.so"
  "$SDK_BUILD/src/libkv_transport.so"
  "$SDK_BUILD/metrics/libkv_metrics.so"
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

Import the Store with the same Python interpreter and inspect the shared libraries mapped into that process.

```bash
"$PYTHON" - <<'PY'
from pathlib import Path
from mooncake import _store, engine
from mooncake.store import MooncakeDistributedStore

print(_store.__file__, engine.__file__, sep="\n")
names = {"libmooncake_store.so", "libkv_client.so", "libkv_transport.so", "libkv_metrics.so"}
paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
for path in sorted(paths):
    if Path(path).name in names:
        print(path)
PY
```

The printed paths for `_store`, `engine`, `libmooncake_store.so`, and all three `libkv_*.so` libraries should be under `$MC_PY_DIR`.

## 4. KVClient FAKE configuration

Create the view file (`kv_client_view.conf`) and client configuration (`kvclient.conf`) under `$RUN_DIR`. This keeps the repository's `kv_test.conf` available for its original use. Each worker needs read access to both configuration files and read/write access to `FAKE_STORE_DIR`. For cross-node cache reuse, all workers must mount the same shared directory. Identically named local directories on different nodes contain only the objects written on their respective nodes.

The following commands generate a vLLM Ascend configuration. Running them again replaces both configuration files.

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

| Setting | Purpose |
| --- | --- |
| `client.client_id` | Identifies the client. FAKE workers can share an ID or use separate IDs per node or instance. |
| `wait_timeout_ms` | Sets the default SDK wait and transfer task timeout, in milliseconds. The default is `100` ms. For large KV cache files, set it explicitly to `5000` ms or higher. |
| `inference.engine` | Selects the rules for resolving engine keys and namespaces. Use `vllm_ascend` for vLLM Ascend, `sglang` for SGLang, or `generic` for keys that need no engine-specific parsing. [ASU client fields](kv-test.md#asu-client-fields) |
| `view.config_path`, `transport.asu_ids`, `asu_info.1` | The client and view files must agree on ASU ID `1` and its placeholder TCP endpoint. FAKE uses these to set up its view. Mooncake's own configuration selects its transport protocol. |
| `transport.fake_backend.*` | The SDK forwards fields with the `transport.` prefix to the provider. With `complete_immediately=false`, FAKE reads and writes files under `path` as `asu-<gnsid>/<key-hash>.bin`. For engine string keys, `<gnsid>` is the decimal `XXH32` hash of the resolved namespace. `latency_us` sets the simulated delay in microseconds, and `worker_threads` sets the number of background file I/O threads. With `complete_immediately=true`, FAKE skips file I/O and reports a miss for every lookup. |
| `transport.device_id` | FAKE uses the ACL logical device already bound to the initializing thread and falls back to this setting if the thread has no device binding. On multi-device systems, bind each worker to its local NPU before initializing its Mooncake client. |
| `client.namespace_value_sizes` | Optional fixed object sizes for single-object reads that allocate their own destination buffer. Use `namespace:bytes` and separate entries with commas. Inference engine I/O that supplies the target lengths does not need this setting. |

For **SGLang**, change `inference.engine` to `sglang` in `$SDK_CONFIG`. Some versions write and read back a 4096-byte warmup object during startup. If the Mooncake memory pool is disabled (`global_segment_size=0`), configure the size for the tenant's base namespace so that the read can allocate its destination. The default tenant is `default`. For a custom tenant, substitute the `tenant_id` from the Mooncake configuration.

```ini
inference.engine=sglang
client.namespace_value_sizes=default:4096
```

## 5. Service startup with the external backend

### 5.1 Startup environment

Start Mooncake Master with your existing command, listen address, and port. Add the following variables to the startup script for the inference process that creates the in-process Mooncake client (`RealClient`). In a multi-node deployment, pass them to every worker. If workers use an IPC `DummyClient`, set the variables on the separate Store Client daemon that creates the real client.

```bash
export SDK_CONFIG="${SDK_CONFIG:-$HOME/kvclient-mooncake/run/kvclient.conf}"  # Use the configuration path on this worker.
export MC_EXTERNAL_STORE_BACKEND=kvclient
export MC_EXTERNAL_STORE_OPTIONS="{\"config_path\":\"$SDK_CONFIG\"}"
```

Keep the engine's Mooncake configuration for the Master address, transport protocol, and local buffers. To isolate external reads during verification, set `global_segment_size` to `0` on every node before startup and keep `local_buffer_size` nonzero. This prevents the Mooncake memory pool from serving the read.

### 5.2 Device buffer registration in vLLM Ascend v0.30.0

KVClient requires Mooncake to register each host or device buffer used for I/O. In vLLM Ascend `v0.30.0`, `AscendStoreConnector` calls `store.register_buffer()` only on the independent Transfer Engine path. Mooncake then registers the same device memory with KVClient. [v0.30.0 connector implementation](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py)

This path requires a nonempty `ASCEND_GLOBAL_RESOURCE_CONFIG` and an `ASCEND_ENABLE_USE_FABRIC_MEM` value other than `1` (or an unset variable). For a deployment without Fabric Memory, add the following to the startup script to supply a default only when needed.

```bash
if [[ -z "${ASCEND_GLOBAL_RESOURCE_CONFIG:-}" ]]; then
  export ASCEND_GLOBAL_RESOURCE_CONFIG='{}'
fi
```

## 6. Deployment verification

1. **Check backend initialization.** After Mooncake Store starts, check the worker logs for the following message and for any configuration-loading or memory-registration errors.

   ```text
   External store backend initialized successfully: kvclient
   ```

2. **Check file creation and cache retrieval.**
   - Send an inference request that triggers KV cache offload. Run `find "$FAKE_STORE_DIR" -type f -name '*.bin'` and check for object files named with a 16-digit hexadecimal hash and the `.bin` extension under `asu-<gnsid>/`.
   - With `global_segment_size=0`, send another request with the same prefix. Confirm that the engine reports an external cache load, the request completes successfully, and the logs contain no `KVClient load`, `KVClient store`, or `KVClient entry failed` warnings.
