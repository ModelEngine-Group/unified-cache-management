<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KV Client user guide

[中文](../../zh/guide/kv-client-user-guide.md)

KVClient is an asynchronous KV storage client running inside the application process. ASUs are the external storage nodes it accesses. Frameworks use KVClient to query, store, load, and delete cache blocks. The standalone `kv-test` command also validates connections and I/O.

This guide is for first-time users and framework adapter developers. See the [architecture](kv-client-design.md) for component responsibilities and the request model.

## Reading guide

The guide progresses from local validation through storage connections and application integration to operational monitoring:

1. [Quick start](#quick-start): build the client, configure FAKE storage, and validate basic I/O with kv-test.
2. [Connect to M-series storage](#connect-to-m-series-storage): prepare device dependencies, configure endpoints, and validate single-node connections and I/O.
3. [C++ API integration](#c-api-integration): use query and I/O examples to understand task results, buffer registration, and concurrency constraints.
4. [Configuration reference](#configuration-reference): look up client, routing, connection, namespace, model layout, and tool settings and their scope.
5. [UCM integration](#ucm-integration): connect the client to an existing UCM deployment through ASUStore and YAML configuration.
6. [Performance monitoring and Grafana](#performance-monitoring-and-grafana): enable metric export, configure Prometheus scraping, and import the Grafana dashboard.
7. [Troubleshooting](#troubleshooting): collect diagnostics and investigate common errors, framework integration issues, and performance bottlenecks.

For a first integration, complete the first two sections, then follow either the C++ API or UCM integration path. Consult configuration settings as needed, and continue with monitoring and troubleshooting after deployment.

## Quick start

### Build the client

Local validation requires Linux, a C++17 compiler, CMake 3.18 or later, and Ninja, without ASUs or accelerators. Run commands from the UCM repository root. Artifacts go into `build/kv-client`. The first configuration downloads third-party dependencies.

```bash
cmake -S kv_semantics -B build/kv-client -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DRUNTIME_ENVIRONMENT=simu \
  -DBUILD_KV_CLIENT_PROVIDER_FAKE=ON
cmake --build build/kv-client -j 4
```

The executable is `build/kv-client/kv_test/kv-test`; runtime libraries are under `build/kv-client/src`.

KVClient uses providers to adapt communication backends. `FAKE` simulates storage with local files for configuration and I/O validation. Use `AICPU` or `AIV` matching your device environment for real ASUs.

| Provider | Purpose | Default build setting | Extra dependencies |
| --- | --- | --- | --- |
| `FAKE` | Local simulated storage | ON | No device dependencies |
| `AICPU` | HCOMM AICPU path | OFF | Matching CANN/HCOMM/HIXL environment and `ASU_HCOMM_ROOT` |
| `AIV` | AIV/UMC path | OFF | `libumc.a` under `KV_CLIENT_AIV_PROVIDER_ROOT` and its runtime dependencies |

The build above uses `simu` and FAKE. For real ASUs, use `ascend` and enable the corresponding provider. The `cuda` runtime is implemented and requires the CUDA Toolkit (`CUDAToolkit_ROOT`, or `CUDA_ROOT`); it currently requires FAKE enabled and AICPU/AIV disabled. It provides CUDA memory operations for local simulation, not a real ASU transport.

### Configure local simulated storage

Save the following as `build/kv-local.conf`. It configures one simulated node without a server or separate view file.

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
client.client_id=local-demo
wait_timeout_ms=5000
client.namespace_value_sizes=kv_test:4096
client.hash_table.type=RING_HASH
client.asu_shared_provider=0
transport.asu_ids=1
transport.provider_type=FAKE
asu_info.1=protocol=TCP,local.comm_id=127.0.0.1,port=19001

fake_backend.path=./build/kv-local-data
fake_backend.latency_us=1000
fake_backend.worker_threads=4
fake_backend.complete_immediately=false
fake_backend.namespace_value_sizes=kv_test:4096
kv.key_prefix=demo-
kv.seed=20260530
kv.value_size=4096
kv.count=4
output.path=./build/kv-local-output
```

The TCP address only describes the simulated node; FAKE sends no network requests to it. `complete_immediately=false` enables file storage and retrieval for consistency checks.

### Validate basic I/O

```bash
export KV_TEST_ASU_CLIENT_LIB="$PWD/build/kv-client/src/libkv_client.so"
export KV_TEST_ASU_TRANSPORT_LIB="$PWD/build/kv-client/src/libkv_transport.so"
export PATH="$PWD/build/kv-client/kv_test:$PATH"
export KV_TEST_CONFIG="$PWD/build/kv-local.conf"

kv-test config check
kv-test connect
kv-test store --count 4 --check
kv-test exist --count 4
kv-test retrieve --count 4 --check
kv-test delete --count 4
kv-test exist --count 4
```

After Store, `exist` should report four hits. Retrieve with `--check` should report four successful checks. After Delete, all four keys should miss. Use the same configuration for every command to keep keys, payloads, and storage directories consistent.

`config check` validates configuration, `connect` validates initialization, and I/O commands validate operations. See the [kv-test guide](kv-test.md) for all commands, benchmark parameters, and output formats.

## Connect to M-series storage

This example uses AICPU on Ascend. Prepare matching CANN, HCOMM, and HIXL dependencies and a running ASU KV service. The storage administrator supplies remote addresses, ports, communication protocol, and namespace. Local device addresses come from the device environment.

Build in a separate directory, replacing `ASU_HCOMM_ROOT` with the HCOMM installation directory:

```bash
cmake -S kv_semantics -B build/kv-client-ascend -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRUNTIME_ENVIRONMENT=ascend \
  -DBUILD_KV_CLIENT_PROVIDER_AICPU=ON \
  -DASU_HCOMM_ROOT=/path/to/hcomm
cmake --build build/kv-client-ascend -j 4
```

See [kv_test_aicpu.conf](../../../kv_test/kv_test_aicpu.conf) and [kv_view_aicpu.conf](../../../kv_test/kv_view_aicpu.conf). Adjust:

- `transport.aicpu_hcomm_protocol`: the example uses `ubg`; the server must use the matching path.
- `transport.aicpu_local_eid.<logical_device_id>`: local EID for the ACL logical device.
- `asu_info.<id>` in both files: remote EID and connection negotiation listener port.
- `transport.asu_ids` and view `asuIds`: keep membership consistent. Match the server's `transport.kv_ns_id` for binary keys.

A future version will obtain `transport.kv_ns_id` from the view instead of configuration.

EIDs identify device communication endpoints. The UBG example requires explicit local and remote EIDs; it does not discover them from IP addresses. For UBC_CTP, change both protocol and addresses according to the configuration comments. `transport.aicpu_hcomm_protocol` selects the path.

```bash
export KV_TEST_ASU_CLIENT_LIB="$PWD/build/kv-client-ascend/src/libkv_client.so"
export KV_TEST_ASU_TRANSPORT_LIB="$PWD/build/kv-client-ascend/src/libkv_transport.so"
export PATH="$PWD/build/kv-client-ascend/kv_test:$PATH"
export KV_TEST_CONFIG="$PWD/kv_semantics/kv_test/kv_test_aicpu.conf"
kv-test config check
kv-test connect
kv-test store --count 1 --check
kv-test retrieve --count 1 --check
```

Validate one node and one entry first, then increase membership and batch size. FAKE validates the local simulated path; real devices require separate validation.

## C++ API integration

Framework adapters use [kv_client.h](../../../include/kv_client.h) and [kv_types.h](../../../include/kv_types.h). Applications in the same CMake project can link `kv_client`. For prebuilt libraries, provide public headers and ensure runtime discovery of the client library and dependencies.

### API overview

| Operation | API |
| --- | --- |
| Create, initialize, and shut down | `CreateKvClient()`, `Init()`, `Shutdown()` |
| Query cache blocks | `QueryAsync()` |
| Store or load cache blocks | `StoreAsync()` / `LoadAsync()` |
| Delete cache blocks | `DeleteAsync()` |
| Check completion and retrieve results | `Check()` / `Wait()` / `GetFinished()` |
| Register or unregister buffers | `RegisterRegions()` / `UnregisterRegions()` |

### Query example

This minimal compilable program takes the configuration path as an argument. Use the same namespace rules as the writer.

```cpp
#include <iostream>
#include "kv_client.h"

int main(int argc, char** argv)
{
    if (argc != 2) { return 2; }
    kv::KvClientConfig config;
    auto status = kv::KvClientConfig::LoadFromFile(argv[1], config);
    if (!status.ok()) { std::cerr << status.message << '\n'; return 1; }
    auto client = kv::CreateKvClient();
    status = client->Init(config);
    if (!status.ok()) { std::cerr << status.message << '\n'; return 1; }

    kv::TaskId taskId = kv::kInvalidTaskId;
    status = client->QueryAsync("demo", {kv::CacheKey::FromString("block-1")}, taskId);
    if (status.ok()) {
        kv::TaskResult result;
        status = client->Wait(taskId, 5000, result);
        if (status.ok() && result.queryResult) {
            std::cout << "prefix hits: " << result.queryResult->matchedKeyCount << '\n';
        }
    }
    if (!status.ok()) { std::cerr << status.message << '\n'; }
    auto shutdownStatus = client->Shutdown();
    return status.ok() && shutdownStatus.ok() ? 0 : 1;
}
```

It can load the local configuration above, but `block-1` differs from the quick-start keys, so a miss is expected unless it has been written. This example uses namespace `demo`; use `demo` when storing or loading the same data.

The client converts string keys into protocol identifiers. Existing binary identifiers can use `CacheKey::FromBytes()`; they must contain exactly eight bytes and cannot be all zero. With `vllm_ascend` or `sglang`, parsed group, pool, and pipeline stage fields extend the base namespace. Without those fields, the base namespace remains unchanged. All readers and writers must follow the same rules.

### Store and load example

Allocate and register buffers before Store or Load. This fragment assumes an initialized client and a function returning `kv::Status`. `deviceAddress`, `bufferBytes`, and `deviceId` are the allocated device address, buffer size in bytes, and logical device ID.

```cpp
kv::MemoryRegion region{kv::MemoryType::DEVICE, deviceAddress, bufferBytes, deviceId, -1};
std::vector<kv::RegisteredMemory> registered;
auto status = client->RegisterRegions({region}, registered);
if (!status.ok()) { return status; }

kv::KVBuffer entry;
entry.key = kv::CacheKey::FromString("block-1");
entry.buffer.region = registered.front().region;
entry.buffer.handle = registered.front().handle;
entry.offset = 0;

kv::TaskId taskId = kv::kInvalidTaskId;
status = client->StoreAsync("demo", {entry}, taskId);
if (status.ok()) {
    kv::TaskResult result;
    status = client->Wait(taskId, 5000, result);
    // On PARTIAL_FAILED, inspect result.entryStatus in original input order.
}
auto cleanupStatus = client->UnregisterRegions(registered);
return status.ok() ? cleanupStatus : status;
```

For Load, use the same key, namespace, and remote offset, and provide a sufficiently large registered destination to `LoadAsync()`. Check completion status before consuming data. Query and Delete only need keys and use `QueryAsync()` and `DeleteAsync()`.

### Task status and results

One batch has one TaskId. `Wait()` returns overall status; `TaskResult.entryStatus[i]` describes input entry `i`. For Query, `queryResult.exists[i]` describes key `i`; `matchedKeyCount` counts consecutive hits from the first entry. Check operation status before interpreting hits. A query hit still requires Load completion before using data.

`QueryResult.valueSizes[i]` optionally supplies configured logical bytes in input
order. Set `client.namespace_value_sizes` (or `KvClientConfig::namespaceValueSizes`)
using resolved namespace names, for example `demo:4096,tenant_group0_pp0:8192`.
Names are hashed to GNSIDs and matched to resolved keys. With no size configuration,
`valueSizes` is empty; with configuration, unmatched namespaces have size 0.
Read a size only for a successful hit. These are local configured sizes, not sizes
queried from storage, and they do not enforce Store/Load lengths or offsets.

| API | Contract |
| --- | --- |
| `*Async()` | Success means submission was accepted. Do not use the output TaskId after failed submission |
| `Check()` | Returns false for an unfinished task and true for a finished or unknown task. Leaves the task intact |
| `GetFinished(taskIds, results)` | Polls without waiting. Each `results[i].status` reports the outcome of `taskIds[i]`. Completed tasks are consumed. Pending tasks return `IN_PROGRESS` and remain available. Unknown or consumed IDs return `TASK_NOT_FOUND`. The return status covers only the batch call |
| `Wait()` | `timeoutMs=0` uses the default timeout. The task record is removed on return; never wait for the same TaskId again, regardless of result |

### Memory management and concurrency

Applications allocate and own buffers; registration does not allocate payload memory. Register long-lived pools once and reuse them:

1. Allocate buffers and call `RegisterRegions()`.
2. Submit Store or Load using returned handles.
3. Retrieve results with `Wait()` or `GetFinished()`. Confirm Load success before consuming data.
4. Once all referencing tasks finish or return a timeout, pass the `std::vector<kv::RegisteredMemory>` returned by registration to `UnregisterRegions()`. Free the memory after successful unregistration.

| Resource | Constraint |
| --- | --- |
| `KVBuffer.offset` | Remote offset within the ASU value, not a local region offset |
| `KVBuffer.mrKey` | Filled from the registration handle by the client; callers should not set it |
| Memory range | Each entry must lie entirely within its registered region; handles cannot cross clients |
| Alignment | Only the remote offset sent to ASU (`KVBuffer.offset` after any model offset mapping) must be 512-byte aligned. The local buffer address (`buffer.region.addr`) and transfer length (`buffer.region.size`) need no 512-byte alignment. The transfer length must be nonzero and must fit within the actual buffer capacity. |
| Unregistration | `UnregisterRegions()` does not wait for in-flight tasks; finish all referencing tasks first |

**Buffers can be reclaimed or reused after a timeout returns.** The Client/Server protocol guarantees no subsequent remote reads or writes to that task's memory. No extra polling or retention until shutdown is needed. If other tasks reference the same region, finish those tasks before unregistering it.

Multiple threads can submit requests to one client. **Only one thread may call `Wait()` or `GetFinished()` for a given TaskId.** Lists passed to `GetFinished()` by different threads must not share any task IDs. If an entry reports `IN_PROGRESS`, the same thread can poll again or call `Wait()` for that task. Each result can be retrieved only once.

A single lifecycle owner should coordinate initialization, registration, and shutdown to avoid unregistration while tasks reference buffers.

Use `IoContext.prerequisite` to synchronize unfinished device computation before sending Store data. The callback runs on a client worker; long blocking delays later tasks. Referenced events and resources must remain valid. An error prevents sending I/O; an exception produces `INTERNAL_ERROR`.

At shutdown, stop submitting, retrieve required results, then call `Shutdown()`. Shutdown does not replace result retrieval.

## Configuration reference

### Format and application rules

Configuration uses `key=value`; blank lines and lines starting with `#` are ignored. Relative paths resolve against the **process working directory**, not the configuration directory. Canonical fields use dot-separated snake_case.

One file can include client and tool settings. `KvClientConfig::LoadFromFile()` reads client, routing, and connection fields. `kv-test` additionally reads generation, simulated storage, output, and metrics fields. Calling only this loader from C++ does not apply all tool options.

Client and connection parameters do not reload after initialization. View files reload only on a refresh trigger; editing alone does not trigger refresh. Some unknown fields are accepted silently, so inspect loaded settings and validate I/O after changes.

### Client and routing configuration

| Field | Default | Description |
| --- | --- | --- |
| `client.client_id` | Empty | Client identifier |
| `client.namespace_value_sizes` | Empty | Comma-separated `resolved_namespace:positive_bytes`; duplicate names and invalid sizes are rejected; optional Query size metadata |
| `client.max_inflight_tasks` | 1024 | Client submission queue capacity |
| `wait_timeout_ms` | 100 ms | Default task wait and transport timeout; also used for remaining tasks at shutdown |
| `client.use_batch_io_for_single_key` | true | Batch protocol even for one Load/Store entry |
| `client.asu_shared_provider` | 0 | 0: independent provider per ASU; 1: shared provider |
| `inference.engine` | generic | `generic`, `vllm_ascend`, or `sglang`; string key and namespace parsing |
| `client.hash_table.type` | RING_HASH | Normally `RING_HASH` or `MAGLEV` |
| `client.ring_hash.virtual_node_count` | 128 | Ring Hash virtual nodes per ASU |
| `client.maglev.table_size` | 65537 | Maglev table size |
| `view.config_path` | Empty | Local view file, preferred over other default sources |
| `view_service_addrs` | Empty | Compatibility field; only its first item is used as a view file path, without HTTP URL support |

Clients accessing the same data must use consistent keys, namespaces, membership, and routing parameters. Routing changes do not migrate existing data.

Put membership in a separate file selected by `view.config_path`. This example has two nodes:

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
viewEpoch=1
viewId=1
asuIds=1,2
asu_info.1=protocol=TCP,local.comm_id=10.0.0.11,port=19001
asu_info.2=protocol=TCP,local.comm_id=10.0.0.12,port=19001
```

Each ASU ID in the view must appear in `transport.asu_ids` with required connection settings. `viewEpoch` is the version: when both versions are nonzero, only a higher one can replace the current one. Zero means unknown and permits compatibility update rules. Changing an existing node ID's address does not rebuild its connection; reinitialize the client.

### Connection and batch configuration

Task capacities, batch limits, and buffer pools below apply per ASU node.

| Field | Default | Description |
| --- | --- | --- |
| `transport.asu_ids` | Empty | At least one ASU ID, matching the view |
| `transport.provider_type` | AICPU | `FAKE`, `AICPU`, or `AIV`, enabled at build time |
| `transport.device_id` | -1 | Local logical device ID |
| `transport.max_inflight_tasks` | 1024 | Per-node task capacity |
| `transport.max_error_count` | 2 | Positive consecutive connection error threshold |
| `transport.completion_poll_spin_limit` | 16 | Positive empty polling rounds before CPU yield |
| `transport.batch_load_io_num` / `transport.batch_store_io_num` | 110 / 110 | Load / Store sub-batch limits |
| `transport.delete_io_num` / `transport.query_io_num` | 254 / 256 | Delete / Query sub-batch limits |
| `transport.send_buffer_slot_size` / `transport.send_buffer_slot_num` | 4160 B / 128 | Send slot capacity and count |
| `transport.flag_buffer_slot_size` / `transport.flag_buffer_slot_num` | 71 B / 4096 | Flag slot capacity and count |
| `transport.kv_ns_id` | 0 | Namespace ID source for binary keys; string keys derive IDs from parsing rules |

Protocol pools send requests and receive completion results; they differ from registered application buffers. Keep defaults initially. When adjusting batch sizes, check server limits and `effective batch limits` logs.

Addresses use `asu_info.<id>=protocol=UB,local.comm_id=<address>,port=<port>`. Separate endpoints for one node with semicolons. See real-ASU setup and sample configurations for AICPU addresses and protocols.

### Keys and namespaces

| Key type | Namespace handling |
| --- | --- |
| `CacheKey::FromString()` | Parse by `inference.engine`, derive the namespace from `kvns`, and generate key and namespace IDs |
| `CacheKey::FromBytes()` | Preserve the eight-byte key and hash `kvns` for the namespace ID. If `kvns` is empty, use the first node’s `transport.kv_ns_id` (0 if absent). |

`generic` uses the complete string. `vllm_ascend` extracts `@group:<rank>` and `@pp_rank:<rank>`; `sglang` parses `_cp<rank>_pp<rank>_<pool>`. These fields affect the final namespace. For custom keys in other frameworks, choose `generic` and set the base namespace explicitly.

Store, Query, and Load must use identical rules. To generate keys or server namespace IDs in another language, match XXH64 for string identities and XXH32 for namespaces, both seeded with 5381. Encode key hashes as eight little-endian bytes.

### Model layout configuration

The current implementation includes an internal model configuration parser and
built-in specifications for `glm-5.2`, `glm-5.3`, `glm-5.3-flash`, and
`deepseek-v4.1-flash`. `KvClientConfig::LoadFromFile()` only retains `model.*`
entries in `attrs`. Neither `KvClient::Init()` nor kv-test `config check` invokes
`BuildModelConfigFromAttrs()` or `ResolveModelSpec()`. Setting these fields alone
does not validate a model, calculate transfer offsets or sizes, or enable model
layout mapping in Store/Load. It also does not populate `namespaceValueSizes`.

The internal parser accepts:

| Fields | Defaults and parser rules |
| --- | --- |
| `model.name`, `model.base_kvns` | Empty; a name is required when parsing any model fields |
| `model.block_size` | 0 when omitted; an explicit value must be positive |
| `model.kv_cache_dtype`, `model.indexer_kv_dtype` | Empty strings |
| `model.pp_size`, `model.tp_size` | 1; explicit values must be positive |
| `model.pp_layer_counts` | Empty; required for PP > 1, with exactly pp_size positive counts |
| `model.mtp_layers` | 0; nonnegative physical MTP layer count |
| `model.use_layerwise` | true |
| `model.vllm.device_type`, `model.vllm.mamba_cache_dtype` | `a5`, `auto`; vllm_ascend only |
| `model.vllm.num_speculative_tokens`, `model.vllm.layerwise_max_transfer_bytes` | 0; nonnegative; vllm_ascend only |
| `model.sglang.attention_backend` | `flashmla`; sglang only |
| `model.sglang.kv_layout`, `model.sglang.draft_kv_dtype` | Empty; sglang only |
| `model.sglang.enable_encoder_swa_bounded_replay` | false; sglang only |

When explicitly called, the parser requires `vllm_ascend` or `sglang`, rejects
cross-engine and unknown model fields, and uses strict decimal integers and
boolean values (`true`/`false`, case-insensitive, or `1`/`0`). The separate spec
resolver validates model capabilities: GLM-5.3-Flash is unavailable for SGLang;
GLM-5.3-Flash and DeepSeek-V4.1-Flash require `model.use_layerwise=false` for
vLLM bulk mode. See [the parser](../../../src/common/layout/model_config_parser.cc)
and [spec resolver](../../../src/common/layout/model_spec.cc) for further option
constraints. These capabilities describe metadata validation, not end-to-end
model I/O support.

### Simulated storage and tool configuration

| Field | Default or purpose |
| --- | --- |
| `fake_backend.path` | Default `./kv-test-fake-backend-store`, with files under `asu-<nodeId>/ns-<gnsid>/` |
| `fake_backend.latency_us` | Default 1000 microseconds |
| `fake_backend.worker_threads` | Default 4; positive |
| `fake_backend.namespace_value_sizes` | Required for file-backed FAKE. Sets the expected bytes per key in each namespace so FAKE can detect complete writes. |
| `fake_backend.complete_immediately` | Default false; true skips file I/O and treats reads and queries as misses |
| `kv.key_prefix` / `kv.count` | Prefix and number of generated keys |
| `kv.seed` / `kv.value_size` | Deterministic seed and entry size; keep identical for consistency checks |
| `asu.client_library_path` / `asu.transport_library_path` | Explicit runtime library paths |
| `output.path` | Output directory |
| `metrics.enabled` / `metrics.config_path` | Enable kv-test Prometheus service and select definitions |
| `metrics.listen_address` / `metrics.port` / `metrics.path` | Listener address, port, and HTTP path |

See the [tool guide](kv-test.md) and [sample configuration](../../../kv_test/kv_test.conf) for benchmark and detailed metrics options. Match the provider to the build and disable immediate completion for consistency checks.

kv-test encodes textual keys as zero-padded eight-byte binary keys; prefixes and
indices together must fit in eight bytes. It does not exercise C++ engine string
parsing. `store`/`retrieve` submit and wait one entry at a time, while
`batch-store`/`batch-retrieve` submit all selected entries in one client call.

## UCM integration

UCM's ASUStore adapter converts framework operations into KVClient requests and handles device cache pool registration, tensor layout, and event synchronization. Existing UCM deployments can use this section. Direct adapters for Mooncake or other frameworks can use C++ without adopting UCM YAML.

Below is an AICPU/UBG example. See the complete [AICPU configuration](../../../../examples/ucm_config_asu_aicpu.yaml) or [AIV configuration](../../../../examples/ucm_config_asu.yaml).

```yaml
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: ASU
      asu_mode: client
      asu_ids: [1]
      asu_ips: ["eid:<REMOTE_ASU_EID>"]
      asu_ports: [19001]
      asu_trans_provider_backend: aicpu
      asu_aicpu_hcomm_protocol: ubg
      asu_aicpu_local_addrs: ["eid:<LOCAL_DEVICE_0_EID>"]
      kv_ns_ids: [1]
      asu_wait_timeout_ms: 5000
      asu_query_timeout_ms: 500
enable_event_sync: true
use_layerwise: false
persist_token_threshold: 0
```

Replace EID placeholders and enable ASUStore and AICPU support. `asu_ids`, `asu_ips`, and `asu_ports` correspond by index; local addresses are indexed by ACL logical device ID. This example uses one namespace. Models separating full-attention and sliding-window caches need two namespaces as required by the adapter. Keep framework-provided device IDs, cache pool addresses, and layouts rather than overriding them in static YAML.

| YAML field | Purpose and default |
| --- | --- |
| `asu_config_path` | Optional client `.conf`; loads client configuration without field-by-field YAML merging; unavailable for FAKE |
| `asu_trans_provider_backend` | Default aicpu; also aiv or fake |
| `asu_shared_provider` | Default 0, independent providers |
| `asu_wait_timeout_ms` | Default 100 ms; base Dump/Load and Transport timeout |
| `asu_query_timeout_ms` | Default 500 ms; on Query `TIMEOUT`, normal Lookup returns all misses, prefix and reverse Lookup return -1 |
| `asu_client_max_inflight_tasks` / `asu_transport_max_inflight_tasks` | Default 1024 each; client queue and per-node capacity |
| `asu_router_type` | Consistent routing strategy across workers |
| `asu_aicpu_send_timeout_ms` | Provider send wait in `[1, UINT32_MAX]` |

For vLLM UCM integration, select `UCMConnector` and pass the YAML path through `kv_connector_extra_config.UCM_CONFIG_FILE`. Follow the matching engine version's installation, model, and patch instructions.

Confirm ASUStore initialization, issue the same prompt twice, and inspect store/load logs and hit metrics. Successful inference alone does not prove external caching works.

## Performance monitoring and Grafana

KVClient collects request counts, durations, and errors and exports a Prometheus endpoint. Prometheus scrapes it and Grafana displays results. The [KVClient dashboard](../../../../examples/metrics/grafana_kv_client.json) covers throughput, request stages, node latency, end-to-end latency, and errors.

### Enable metric export

**With kv-test**, append to the test `.conf`:

```ini
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
metrics.enabled=true
metrics.config_path=./kv_semantics/metrics/config/kv_metrics.yaml
metrics.listen_address=0.0.0.0
metrics.port=9108
metrics.path=/metrics
metrics.aggregation_interval_ms=1000
metrics.shutdown_grace_ms=200
```

| Setting | Default | Description |
| --- | --- | --- |
| `metrics.enabled` | false | Start metric export |
| `metrics.config_path` | Empty | Definitions; use embedded build-time definitions if absent |
| `metrics.listen_address` | 127.0.0.1 | Use a reachable interface or 0.0.0.0 for remote hosts or containers |
| `metrics.port` | 9108 | 1–65535; separate processes on one host need distinct ports |
| `metrics.path` | /metrics | HTTP path starting with `/` |
| `metrics.aggregation_interval_ms` | 1000 ms | Positive aggregation interval |
| `metrics.shutdown_grace_ms` | 200 ms | Endpoint retention after final flush; does not replace scraping |

Run sustained load for repeated scrapes:

```bash
kv-test bench store --configpath build/kv-local.conf \
  --duration 300 --batch-size 16 --progress
```

This writes test data for five minutes. The endpoint starts and stops with kv-test; short commands such as `connect` close it on exit. During the workload, check in another terminal:

```bash
curl -fsS http://127.0.0.1:9108/metrics
```

Expect `kv:kv_client_*` and `kv:kv_transport_*`. A write-only workload need not produce read request series.

**With C++**, `KvClientConfig::LoadFromFile()` does not enable `.conf` `metrics.*` settings. Link `kv_metrics_standalone` and start the standalone service before initializing the client:

```cpp
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "kv_metrics/standalone_metrics_backend.h"

kv::metrics::StandaloneMetricsConfig metricsConfig;
metricsConfig.definitionPath = "kv_semantics/metrics/config/kv_metrics.yaml";
metricsConfig.listenAddress = "0.0.0.0";
metricsConfig.port = 9108;
metricsConfig.metricsPath = "/metrics";
metricsConfig.aggregationIntervalMs = 1000;
std::string error;
if (!kv::metrics::SetUpStandaloneMetrics(metricsConfig, &error)) {
    // Return error to the application initialization flow.
    return kv::Status::Error(kv::StatusCode::INTERNAL_ERROR, error);
}
```

Use this fragment in an initialization function returning `kv::Status`, also including `kv_types.h`. Install the process-wide backend once. No metrics are collected without a backend. Stop all clients, then call `kv::metrics::Shutdown()`.

**With UCM ASUStore**, set `enable_metrics: true` in `ucm_connector_config` (the default). ASUStore installs UCM's backend, so no separate service is needed. For vLLM, scrape the engine's `/metrics` endpoint. See the [UCM metrics guide](../../../../docs/docs-site/docs/en/user-guide/observability/metrics.md).

### Start Prometheus and Grafana

These examples use Docker. Existing monitoring services only need a scrape target and the dashboard.

Create `build/monitoring/prometheus.yml` from the repository root:

```yaml
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: kvclient
    metrics_path: /metrics
    static_configs:
      - targets: ["<CLIENT_HOST_IP>:9108"]
```

Replace `<CLIENT_HOST_IP>` with the host address reachable from the Prometheus container. Container `127.0.0.1` refers to itself and cannot reach host kv-test. For UCM/vLLM, use the actual engine address and port.

```bash
docker network create kv-monitoring
docker volume create kv-prometheus-data
docker volume create kv-grafana-data

docker run -d --name kv-prometheus --restart unless-stopped \
  --network kv-monitoring -p 9090:9090 \
  -v "$PWD/build/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v kv-prometheus-data:/prometheus \
  prom/prometheus

docker run -d --name kv-grafana --restart unless-stopped \
  --network kv-monitoring -p 3000:3000 \
  -v kv-grafana-data:/var/lib/grafana \
  grafana/grafana
```

Reuse existing networks and volumes with these names. Open [Prometheus targets](http://localhost:9090/targets), confirm `kvclient` is **UP**, then query `kv:kv_client_store_requests_total`. Replace localhost with the monitoring host for remote deployments.

### Import the KVClient dashboard

1. Open [Grafana](http://localhost:3000). With a new volume and unchanged administrator settings, initial credentials are `admin` / `admin`; change the password when prompted.
2. Add a Prometheus data source at `http://kv-prometheus:9090`, then save and test. Containers communicate over `kv-monitoring`.
3. Import [grafana_kv_client.json](../../../../examples/metrics/grafana_kv_client.json) and select the data source in **Prometheus**.
4. Select the workload's time range and enable refresh. Rates and quantiles need multiple scraped samples.

Default definitions use `kv:`, for example `kv:kv_client_task_queue_duration_seconds`. The hidden `metric_prefix` variable also defaults to `kv:`. For custom prefixes, edit **Metric prefix** and keep the separator. Histograms export `_bucket`, `_sum`, and `_count` for averages and P50/P99.

Zero values do not prove scraping works. For empty or consistently zero charts, check process lifetime, endpoint output, target UP status, data source, prefix, and whether the range includes relevant operations.

## Troubleshooting

### Collect diagnostics

Record code version, build options, configuration, provider, device and ASU IDs, namespace, request size, and timeouts. Retain both sides' logs, `TaskResult.status`, and per-entry errors. Correlate through `client_task_id`, `transport_task_id`, and `nodeId`.

```bash
export KV_LOGGER_LEVEL=debug
# For UCM integration, also enable:
export UC_LOGGER_LEVEL=debug
```

### Common failures and remedies

| Symptom | Check | Remedy |
| --- | --- | --- |
| Missing library or `dlopen` failure | Build directory, dependencies, search paths | Set `asu.*_library_path` or `KV_TEST_ASU_CLIENT_LIB` / `KV_TEST_ASU_TRANSPORT_LIB`; inspect with `ldd` |
| Provider `UNSUPPORTED` | Provider versus build options | Enable and rebuild it; confirm the new library loads |
| Init `NOT_FOUND` | Config path and membership | Check relative path base and settings for every view node |
| Connection failure | Protocol, device, EID, port, server | Reduce to single-ASU `kv-test connect`; compare endpoints |
| `RESOURCE_BUSY` | Client queue or per-node queue | Reduce submission rate; use bounded backoff; inspect prerequisites and downstream processing before increasing capacity |
| `TIMEOUT` | Task wait, transport, send timeout | Check request receipt and completion; TaskId is removed, so do not wait again |
| `PARTIAL_FAILED` | `entryStatus[i]` against original input | Distinguish actual failures, server results, and undispatched `CANCELED` entries |
| `BUFFER_NOT_REGISTERED` | Handle owner, address coverage | Register with this client, use the right device, avoid early unregistration |
| `BUFFER_NOT_SUPPORTED` / `INVALID_ARGUMENT` | Memory type, transfer length, 512-byte alignment of the remote offset (`KVBuffer.offset`), nonzero key | Follow protocol limits and keep the declared length within the actual buffer capacity |
| Read misses after Store | Keys, namespaces, membership, routing | Check worker consistency and string versus binary namespace sources |
| FAKE consistency failure | Immediate completion, directory, seed, size | Disable immediate completion; use matching storage and generation settings |
| View changes ineffective | Refresh logs, versions, new-node settings | File edits do not trigger refresh; reinitialize for existing-node address changes |
| Slow Shutdown | Prerequisites, blocked sends, outstanding tasks | Stop submissions, retrieve results, inspect unfinished stages |

Query initializes `exists` to 0 and updates entries only after valid subtask results. A 0 in a failed request does not prove absence. Check overall and per-entry status first. `matchedKeyCount` counts the contiguous prefix: a first-entry miss makes it 0 regardless of later hits.

### Inference framework integration failures

For UCM's `ASU KV buffer is outside registered persistent regions`, compare cache pool addresses and sizes with request tensor addresses. It occurs before sending. Check ranges, then tensor layout, shard size, and block size against allocation.

ASUStore records Query timeout metrics on `TIMEOUT`. Normal Lookup returns all misses; prefix and reverse Lookup return -1. Other errors return their status. Inspect timeout metrics when hit rate drops to distinguish timeouts from actual misses.

Validate single-node I/O with kv-test, then check Query timeout and namespace. Increase tensor parallelism, data parallelism, nodes, or context length after single-process validation.

### Analyze performance metrics

These charts belong to the supplied dashboard. Clients collect metrics; Grafana displays Prometheus queries. The default `kv:` prefix and histogram suffixes are omitted below.

| Grafana chart | Main metrics | Analysis |
| --- | --- | --- |
| Total Request Rate / Entry / Key Throughput | `kv_client_*_requests_total` / `kv_client_*_entries_total` | Request rate versus entry throughput; batches contain multiple entries |
| Request Latency Breakdown - Average / P50 / P99 | `kv_client_task_queue_duration_seconds`, `kv_transport_task_send_call_duration_seconds`, `kv_transport_task_completion_duration_seconds`, etc. | Queueing, processing, sending, completion wait |
| Transport Send - Average / P50 / P99 | `kv_transport_node_task_send_duration_seconds` | Send latency by node and worker |
| Transport Completion - Average / P50 / P99 | `kv_transport_node_task_completion_duration_seconds` | Completion latency by node and worker |
| Client Task End-to-End Average / End-to-End - Average / P50 / P99 | `kv_client_task_e2e_duration_seconds`, `kv_transport_task_e2e_duration_seconds` | Client and transport end-to-end latency |
| Transport Error Events | `kv_transport_task_completion_timeouts_total`, `kv_transport_task_io_timeouts_total`, `kv_transport_task_connection_errors_total` | Completion timeouts, server CQE I/O timeouts, and connection errors |

Averages show overall trends; P99 shows tail latency. Stage P99 values cannot be summed into end-to-end P99. Charts distinguish node and worker through exported labels, or show aggregated series if labels are absent.

For high queueing with normal send and completion latency, inspect client backlog and prerequisites. For fast sending but slow completion, inspect server and network. For one slow node, correlate both sides' logs by node ID.

Refresh and recovery do not retry failed business requests. Adapters decide whether and which entries to retry based on semantics and per-entry results.
