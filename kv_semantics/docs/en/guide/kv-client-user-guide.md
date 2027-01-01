<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient user guide

[中文](../../zh/guide/kv-client-user-guide-zn.md) · [Build options](../../../README.md)

## Quick start

Run these commands from `kv_semantics/` with a C++17 toolchain and CMake 3.18 or later.
Use CMake 3.20 or later for `ctest --test-dir`, or run `ctest --output-on-failure` inside the
build directory. The CPU-RoCE build needs libibverbs headers and the matching library. Use
`-DKVCLIENT_ENABLE_CPU_ROCE=OFF` for in-memory tests without those dependencies.

```sh
cmake -S . -B build/kvclient -DBUILD_UNIT_TESTS=ON -DKVCLIENT_ENABLE_CPU_ROCE=ON
cmake --build build/kvclient --parallel
ctest --test-dir build/kvclient --output-on-failure
build/kvclient/kvclient_roundtrip examples/host.cfg
```

The [example](../../../examples/roundtrip.cc) registers memory, stores an object, queries the key,
loads its value and deletes it. Expect `round trip OK` with a value and epoch. It uses the
[host configuration](../../../examples/host.cfg) and requires no storage service. The in-memory
`FAKE` provider holds values only within one instance.

Applications use
[kv_types.h](../../../include/kv_types.h) and [kv_client.h](../../../include/kv_client.h)
and link to `kv_client`. The [kv-test CLI](kv-test.md) is a separate tool.

## Configure a client

Call `kv::KvClientConfig::LoadFromFile(path, config)` before `Init` to load a file. Check its
return status. To configure a client in C++, fill `KvClientConfig` directly. The `attrs` map
holds instance options and `transportConfigs` contains the nodes, endpoints and per-node
namespace lists. Select `provider.type` explicitly. `memory.type` accepts `host`, `cuda` or
`ascend`. CPU-RoCE supports all three memory backends. For `cuda` or `ascend`, application
device regions are registered through the CPU RoCE verbs device. The selected NIC and driver
must support peer memory for the address supplied in `MemoryRegion::addr`.
The CUDA-RoCE and UB providers remain reserved interfaces and currently return `UNSUPPORTED`.
For Ascend hardware, `memory.device.type` reserves `auto`, `a2`, `a3` and `a5`; `auto` is the default.

The enabled combinations are `provider.type=FAKE` with `memory.type=host`,
`provider.type=cpu_roce` with `memory.type=host`, `cuda` or `ascend`, and `provider.type=aiv_roce` with
`memory.type=ascend`. `cuda_roce` + `cuda`, `aiv_ub` + `ascend`, and `aicpu_ub` +
`ascend` are reserved combinations and return `UNSUPPORTED`. Other provider and memory
pairings are rejected. Write `memory.type` explicitly in deployment files.

For CPU-RoCE with accelerator memory, keep the CPU sender's internal communication rings in host
memory and set `memory.type=cuda` or `memory.type=ascend` for application buffers. The backend uses
CUDA or ACL pinned host allocation for its CPU communication rings when the corresponding runtime
is available. A device pointer
is kept in `MemoryRegion::addr` for both the wire command and verbs registration. A machine without
peer-memory support will return `BUFFER_NOT_SUPPORTED` from registration and must not be treated as
a successful accelerator path. Successful registration of the actual device pointer is the
capability check. Host/device aliases require a provider-specific mapping mechanism and are not
accepted by the CPU verbs backend.

The example file uses sections, including `[SrcConfig]` and `[DstConfig]`. Each source line
uses `srcIpConfig = ip,port,master|slaver,gidIndex,rocePort`. In a destination group use one
`dstIpConfig = ip,port,nodeId` per endpoint and list the group's namespaces in `kvns`.
A flat file can instead specify the node list and endpoints together. If `kvns` is omitted or
empty, the node is added to the default `HashNamespace("")` route.

```ini
provider.type = FAKE
wait_timeout_ms = 5000
kvns = demo
transport.asu_ids = 1,2
asu_info.1 = 127.0.0.1:8001
asu_info.2 = 127.0.0.1:8002
client.hash_table.type = RING_HASH
client.ring_hash.virtual_node_count = 20
max.inflight.wqe = 64
sge.group.capacity = 32
```

Use one destination format per file. For a separate flat membership file, set `view.config_path`
and include `asuIds` and `asu_info.<id>` in that file. If the main file also supplies the node
list, both lists must match. Every namespace used for I/O must belong to the selected view.
A missing namespace produces a lookup failure. A file-backed dynamic view uses `view.mode=1`
and `view.file`. The source file must be readable and contain the epoch, nodes and namespace
membership. A seed address by itself does not supply a view.

### Routing

Use the following attributes directly in `config.attrs` or prepend `client.` in a configuration
file. Apply the same settings to clients that access the same keys.

| Attribute | Effect |
| --- | --- |
| `hash_table.type` | `RING_HASH` by default. Also accepts `MAGLEV`, `CONTIGUOUS_BLOCK_AFFINITY` and `BATCH_TOPK_AFFINITY`. |
| `ring_hash.virtual_node_count` | Virtual points per member. `dht.virtual.node.num` takes precedence when set. The default is 20. |
| `maglev.table_size` | Prime length for the lookup table. A non-prime value selects 65537. |
| `contiguous_block_affinity.block_count` | Keys per block. The first key determines the owner. Defaults to 1. |
| `contiguous_block_affinity.full_spread_type` | Underlying `RING_HASH` or `MAGLEV` strategy for each block. |
| `batch_topk_affinity.top_k` | Candidate nodes for one ordered namespace batch. Defaults to 1 and is capped at the member count. |

A zero block count or Top‑K uses one. The `dynamic_adjust_enabled` flags are accepted for
configuration compatibility and do not start an adjustment loop. With affinity routing, preserve
the same batch boundaries and order for store, query, load and delete. To access keys in arbitrary
batches, use ring hash or Maglev.

### Keys and model layout

`CacheKey::FromBytes` takes an eight-byte `BinaryKey`. `CacheKey::FromString` resolves the
engine-specific identity and hashes it with XXH64. Choose the same representation for reads
and writes. An engine may derive a namespace from the component and pipeline rank. Include
the resulting storage names in the view. The protocol reserves a 16-byte key slot and clears
the unused bytes. A production peer must accept the SDK's eight-byte key length.

For fixed logical sizes, set `client.namespace_value_sizes=demo:4096,other:8192` or populate
`namespaceValueSizes`. For layout-based offsets, enable `client.enable_offset_mapping=true`
and specify `inference.engine`, `model.name`, `model.base_kvns`, a positive `model.block_size`
and the model geometry. When `model.pp_size` exceeds one, list the layer count of each stage in
`model.pp_layer_counts`. See the [supported fields](../../../src/common/layout/model_config_parser.cc) and
[model specifications](../../../src/common/layout/model_spec.cc). Initialization checks the
model before accepting work. Pass logical offsets. The client applies namespace remapping
and alignment before dispatch. Invalid offsets and lengths fail validation.

## Asynchronous I/O

This function queries an empty in-memory client. A successful lookup can still report a miss.
Check `result.queryResult->exists` for per-key hits when query results are present.

```cpp
#include "kv_client.h"

kv::Status Query(kv::TaskResult& result)
{
    kv::KvClientConfig config;
    config.attrs["provider.type"] = "FAKE";
    config.attrs["kvns"] = "demo";
    config.defaultWaitTimeoutMs = 5000;
    auto client = kv::CreateKvClient();
    auto status = client->Init(config);
    if (!status.ok()) { return status; }
    kv::TaskId id{};
    status = client->QueryAsync("demo", {kv::CacheKey::FromString("block")}, id);
    if (status.ok()) { status = client->Wait(id, 0, result); }
    const auto shutdown = client->Shutdown();
    return status.ok() ? shutdown : status;
}
```

| Operation | Caller responsibility |
| --- | --- |
| `RegisterRegions` | Keep the returned registration handle. Every submitted subrange must lie within the registration. CPU-RoCE with `memory.type=host` uses host or pinned host memory. With `cuda` or `ascend`, use device memory whose address can be registered by the RoCE device. AIV-RoCE uses device memory. |
| `StoreAsync` / `LoadAsync` | Supply a `KVBuffer` per key with the handle, address, length and offset. Keep data and any captured prerequisite state valid through completion. |
| `QueryAsync` | `PREFIX` counts leading hits, `REVERSED` counts trailing hits, and `EXACT` counts all hits in input order, including duplicates. |
| `DeleteAsync` | Wait for completion and inspect per-entry status, especially after `PARTIAL_FAILED`. |
| `Check` / `GetFinished` | `Check` is non-consuming and also returns true for unknown IDs. `GetFinished` consumes completed results and returns `IN_PROGRESS` for pending entries. |
| `Wait` | Use one result consumer per ID. A zero timeout selects the configured default. A timeout consumes the ID and leaves outstanding device operations running. |
| `UnregisterRegions` / `Shutdown` | Complete pending transfers before unregistering. If a wait times out, keep buffers alive until the client has drained them. |

A successful submission gives a task ID. It does not confirm a successful transfer.
`LoadAsyncWithConsistence` is reserved and returns `UNSUPPORTED`. To reuse the view of a query,
pass `result.epoch` in the subsequent load's `IoContext::epoch` while the version remains available.

## Metrics

Applications can install a process-wide backend with `kv::metrics::InstallBackend`. The
[metrics interface](../../../metrics/include/kv_metrics/metrics.h) and
[definitions](../../../metrics/config/kv_metrics.yaml) describe the counters and their units.
For example, compare `kv_client_store_requests_total` and `kv_client_store_entries_total` to
estimate the submitted batch size. Check both submission errors and `kv_client_wait_errors_total`
when investigating failed requests. Applications choose how to expose or collect the updates.

## RoCE and troubleshooting

Select `provider.type=cpu_roce` only with the verbs build. Match the source IP, GID index, HCA
port and destination capability port to your deployment. Check device access and memory registration
limits before running an application. Use the [software RoCE guide](../../../tests/rxe/README.md)
for a local protocol exercise. Physical adapter selection, peer negotiation, DMA visibility and
link recovery require independent testing on the target cluster.

For [AIV-RoCE](../../../README.md#aiv-roce), enable `KVCLIENT_ENABLE_AIV_ROCE` and choose
`provider.type=aiv_roce`. Initialize ACL and use the same logical device for
`transport.device_id`, the ACL context and HBM allocations. Verify host TCP reachability
and NPU RoCE reachability separately. A failed shutdown is not permission to release HBM.

- For `NOT_FOUND`, check the namespace membership, epoch and node addresses.
- For `BUFFER_NOT_REGISTERED`, verify the handle, registration lifetime and subrange.
- For `TIMEOUT`, distinguish the caller's wait limit from `io.send.timeout.ms` for unavailable
  routes and the response deadline after submission. Collect the task ID, epoch and affected path.
- For `UNSUPPORTED`, verify the enabled providers, memory type and peer key length. Both UB backends are disabled.
  Set `KV_LOG_LEVEL` before startup to adjust client logging.
