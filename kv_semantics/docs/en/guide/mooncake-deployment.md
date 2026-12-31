<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# Using KVClient with Mooncake ExternalStore

[中文](../../zh/guide/mooncake-deployment-zn.md) · [Client configuration](kv-client-user-guide.md) · [Plugin source](../../../src/mooncake/kvclient_plugin.cc)

Mooncake loads this optional shared library into the process that owns the Store client. Each
plugin instance creates a KVClient from a configuration file. The Mooncake tenant identifier
becomes the KVClient namespace. Configure that namespace and any names derived by the key
resolver in the storage view.

## Build and install

Use the `external_store_plugin.h` that matches your Mooncake runtime. Set
`MOONCAKE_PLUGIN_INCLUDE_DIR` to the directory containing this header. For a Mooncake
source checkout this is typically `mooncake-store/include/storage/external`. An installed
SDK may place it under `include/mooncake_store`. Start in the `kv_semantics/` directory.

```sh
test -f "$MOONCAKE_PLUGIN_INCLUDE_DIR/external_store_plugin.h"
cmake -S . -B build/mooncake -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MOONCAKE_PLUGIN=ON \
  -DMOONCAKE_PLUGIN_INCLUDE_DIR="$MOONCAKE_PLUGIN_INCLUDE_DIR" \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/mooncake --target kvclient_mooncake_plugin --parallel
cmake --install build/mooncake --prefix "$PWD/build/mooncake/install" --component ucm
```

This example builds the plugin for host memory and an in-memory backend. To connect to
an appliance, add `-DKVCLIENT_ENABLE_CPU_ROCE=ON` when configuring the build and select
`provider.type=cpu_roce` in the client file. A working RDMA stack and a compatible peer
are required for that path. Keep `libkvclient_mooncake_plugin.so`, `libkv_client.so` and
`libkv_metrics.so` together when deploying the installation.

To exercise the plugin ABI locally, also configure with `-DBUILD_UNIT_TESTS=ON`, build
`kvclient_mooncake_abi` and run `ctest --test-dir build/mooncake -R kvclient_mooncake_abi
--output-on-failure`. This test calls the plugin directly. Verify dynamic loading separately
with your Store client.

## Configure the process

The [host example](../../../examples/host.cfg) serves the `demo` namespace. Use a corresponding
test tenant. Adjust `kvns` and the endpoint list for your deployment. In a Mooncake runtime
that uses the ExternalStore environment variables, set them before initializing Store.

```sh
export MC_EXTERNAL_STORE_PLUGIN="$PWD/build/mooncake/install/lib/libkvclient_mooncake_plugin.so"
export SDK_CONFIG="$PWD/examples/host.cfg"
export MC_EXTERNAL_STORE_OPTIONS="$(python3 -c 'import json, os; print(json.dumps({"config_path": os.environ["SDK_CONFIG"]}))')"
```

Pass these settings to every worker that creates its own Store client. If callers access a
standalone Store client over IPC, set them in that service's environment. Each process needs
access to both files. Keep Mooncake's own master address and transport settings in its
configuration. The KVClient configuration is read independently using
`KvClientConfig::LoadFromFile`. Unset `MC_EXTERNAL_STORE_PLUGIN` and
`MC_EXTERNAL_STORE_OPTIONS` before restarting a process that should use only Mooncake's
native store.

## Register and transfer buffers

- Register the complete memory region with Mooncake before submitting slices. Use
  `MC_STORE_HOST` with CPU-RoCE or FAKE. With an [AIV-RoCE build](../../../README.md#aiv-roce),
  use `MC_STORE_DEVICE` and the logical device ID of the HBM allocation. The embedding
  process must initialize ACL before creating the client and keep it active until shutdown.
- Ordinary transfers use cumulative slice lengths for object offsets. Range transfers
  use each slice's `object_offset`. Each nonempty slice must fit a registered region.
- The plugin resolves keys through `CacheKey::FromString`. Keep engine and layout options
  consistent across processes. With offset mapping enabled, supply logical offsets and
  ensure the view covers the mapped namespaces.
- Match each asynchronous operation with one wait and the original number of objects.
  Inspect each object's status and byte count, including missing keys and partial failures.
  Unregister the buffers after completion and before destroying the instance.

## Verify a deployment

```sh
test -r "$SDK_CONFIG"
test -r "$MC_EXTERNAL_STORE_PLUGIN"
nm -D "$MC_EXTERNAL_STORE_PLUGIN" | grep mooncake_external_store_get_api
ldd "$MC_EXTERNAL_STORE_PLUGIN"
```

1. Confirm that the API symbol is exported and all shared dependencies resolve. Start the
   Store client and check its plugin initialization log for loader or configuration errors.
2. In a dedicated test tenant, register host memory, put an object, query it, get it into a
   separate buffer and compare the bytes. Delete the object and verify the miss.
3. Confirm the request reached the external backend using Store traces. A hit in Mooncake's
   own cache cannot verify the external path. Run the entire check in one instance for
   `FAKE` because shutdown discards its contents.

An invalid registration often indicates a slice outside the registered range or a device
buffer. A missing key can also result from a tenant, namespace, key encoding or routing
mismatch. For connection failures, check the [RoCE requirements](kv-client-user-guide.md#roce-and-troubleshooting).
