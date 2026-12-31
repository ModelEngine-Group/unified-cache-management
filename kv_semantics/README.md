<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient

[简体中文](README-zn.md) · [User guide](docs/en/guide/kv-client-user-guide.md) · [Tests](tests/README.md)

KVClient provides asynchronous store, query, load and delete operations for registered memory.
Start in `kv_semantics/`. This directory builds and runs on its own. The in-memory provider
requires no storage service. The CPU provider uses libibverbs. The optional AIV provider
uses Ascend device memory. Both RoCE providers require a compatible storage peer.

## Run a local round trip

Use Linux, a C++17 compiler, CMake 3.18 or newer, POSIX threads, fmt, spdlog and zlib.
CMake looks for installed development packages first. To use local packages without
fetching dependencies, set `-DDOWNLOAD_DEPENDENCE=OFF` and supply `CMAKE_PREFIX_PATH`
if needed. Static dependencies linked into shared libraries must support PIC.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_UNIT_TESTS=ON
cmake --build build/host --parallel 8
./build/host/kvclient_roundtrip examples/host.cfg
./build/host/kvclient_roundtrip examples/host-flat.conf
./build/host/kvclient_roundtrip
(cd build/host && ctest --output-on-failure)
```

The [sample](examples/roundtrip.cc) registers memory, writes a value, queries the key, reads
the value back under the query epoch, checks it and deletes the key. Each run prints
`round trip OK` on success. Choose a [sectioned file](examples/host.cfg), a [flat file](examples/host-flat.conf)
or omit the argument to build `kv::KvClientConfig` in C++. Each instance has its own in-memory data.

The tests include module contracts, links, failure injection and concurrent workloads.
An installed GoogleTest CMake package enables additional component and metrics tests.
See [module testing](tests/README.md) to select an individual target.

## Link an application

```sh
cmake --install build/host --prefix "$PWD/build/sdk"
```

Include [kv_client.h](include/kv_client.h) and [kv_types.h](include/kv_types.h). Link with
`kv_client` and deploy `libkv_client.so` and `libkv_metrics.so` together. The public API starts
at `kv::CreateKvClient()`. The CMake target for applications built in the same project is
`kvclient::kvclient`.

- Call `Init` with a populated configuration. For files, check the result of
  `kv::KvClientConfig::LoadFromFile` before calling `Init`.
- Keep registered buffers valid through completion. A submitted task ID identifies an
  asynchronous operation. Check both the task result and individual entry results.
- A caller-side `Wait` timeout consumes the ID and leaves device I/O in progress.
  Retain the buffers until the outstanding work has drained. Call `Shutdown` before
  releasing storage that could still be accessed by the device.

## Configure the instance

Sectioned files use source and destination groups. Flat files use `transport.asu_ids` and
`asu_info.<id>` or `view.config_path`. Set namespace membership explicitly for named namespaces.
Omitting `kvns` selects the empty namespace and its default route. If a model
maps keys to derived namespaces, include those names. The [user guide](docs/en/guide/kv-client-user-guide.md)
covers both file formats, routing and offset mapping.
Relative `view.config_path` values resolve from the working directory. When adapting a
`kv-test` file, update this path and select a backend enabled in the current build.

| Option | Default | Effect |
| --- | --- | --- |
| `provider.type` | `FAKE` | Select `FAKE` for in-memory storage, `cpu_roce` for verbs or `aiv_roce` for Ascend. |
| `memory.type` | `host` for `cpu_roce` | Select `host`, `cuda` or `ascend`. CPU-RoCE supports all three memory backends. CUDA and Ascend device registration still require a peer-memory capable RoCE device. |
| `memory.device.type` | `auto` | Ascend device family selector. Accepts `auto`, `a2`, `a3` or `a5` when `memory.type=ascend`. |
| `transport.device_id` | -1 | Logical device ID for accelerator memory. The default uses the current context. |
| `io.send.core.num`, `io.prepare.cores.per.send.core`, `io.response.core.num` | 1, 2, 1 | Send threads, workers per sender and response threads. |
| `batch.io.num`, `sge.group.capacity` | 16, 1024 | Entries per command and slots per group. Group capacity ranges from 32 to 1024. |
| `max.inflight.wqe`, `max.inflight.node` | 8192, 32 | Shared command and node credits. Use -1 for unlimited nodes. |
| `qp.num`, `qp.max.inflight.io` | 8, 256 | Data QPs and per-QP entry credits. M900 can use a separate AdminQP with `admin.qp=1`. |
| `keepalive.timeout.s`, `keepalive.interval.ms` | 5, 100 | Timeout and probe interval. The timeout must exceed the interval to enable probes. |
| `reconnection.interval.s` | 5,10,30,60 | Reconnect backoff. Subsequent attempts use the last delay. |
| `io.send.timeout.ms` | 1000 | Time a subtask can wait for a usable route after entering the error queue. |
| `busy.duration.s` | 1 | Delay before one retry after the peer explicitly rejects a command as busy. |
| `wait_timeout_ms` | 100 | Caller wait limit when the timeout argument is zero. |

The enabled provider and memory combinations are explicit. `FAKE` uses `host` memory,
`cpu_roce` supports `host`, `cuda` and `ascend` memory, and `aiv_roce` uses `ascend` memory. The following
combinations are reserved and currently return `UNSUPPORTED`: `cuda_roce` with `cuda`,
`aiv_ub` with `ascend`, and `aicpu_ub` with `ascend`. Any other provider and memory
pair is rejected by configuration parsing. Set `memory.type` even when the default would
select the same backend so the intended combination is visible in deployment files.

For a file-backed view, use `view.mode=1` and `view.file`. Publish a complete snapshot by
atomic replacement and increase the epoch on each update.

```text
epoch 101
node 7 127.0.0.1 8001
node 8 127.0.0.1 8002
kvns demo 7 8
```

The default `snapshot.capacity` is four versions. Local processes can share the view via
`view.exchange.name`, and processes on separate hosts can use `view.master.file` on a shared
file system with atomic replacement. Sharing a view does not share in-memory values.

## Providers

The [provider directory](src/provider/) separates implementations by device and transport.

| Module | Current support |
| --- | --- |
| [fake](src/provider/fake/) | In-memory backend for local tests. |
| [cpu_roce](src/provider/cpu_roce/) | CPU RoCE implementation using libibverbs, with host, CUDA and Ascend application-memory registration backends. |
| [aiv_roce](src/provider/aiv_roce/) | Optional Ascend C sender with HCCP queue and memory registration support. |
| [aiv_ub](src/provider/aiv_ub/) and [aicpu_ub](src/provider/aicpu_ub/) | UB sources kept outside the host build. Both use [ub_common](src/provider/ub_common/). |

Configuration accepts `CPU-RoCE`, `NPU-RoCE` and `CUDA-RoCE` as aliases for `cpu_roce`, `aiv_roce`
and `cuda_roce`. The `cuda_roce`, `aiv_ub` and `aicpu_ub` provider interfaces are reserved and
currently return `UNSUPPORTED`.
The names `AIV` and `AICPU` refer to the UB backends. Selecting a disabled backend returns
`UNSUPPORTED`. C++ callers can select `kv::TransProviderType::CPU_ROCE` or
`kv::TransProviderType::AIV_ROCE` in each transport entry. Use the same provider and, for
AIV-RoCE, the same logical device across the instance.

## CPU-RoCE

Install the libibverbs development package and a driver for the selected RDMA device.

```sh
cmake -S . -B build/roce -DCMAKE_BUILD_TYPE=Release \
  -DKVCLIENT_ENABLE_CPU_ROCE=ON -DBUILD_UNIT_TESTS=ON
cmake --build build/roce --parallel 8
(cd build/roce && ctest --output-on-failure)
```

For local protocol testing, follow the [Soft-RoCE guide](tests/rxe/README.md). For a physical
peer, copy [cpu_roce.cfg](examples/cpu_roce.cfg) and set the source IP, GID index, device port,
peer endpoint and node ID. Use only an isolated test namespace. The sample writes and deletes
`demo/example-key`. Run `./build/roce/kvclient_roundtrip` with that copy as its argument.

The [control channel](src/provider/cpu_roce/connection.cc) requires an 8-byte key capability matching
the SDK. The [encoder](src/buffer/kv_protocol.cc) clears the remaining eight bytes in each
16-byte protocol slot. The CPU path rejects all-zero keys. The sender chains SEND requests
per QP and sets `rflag`. The peer uses RDMA WRITE for responses. Local CQEs reclaim send
resources. The response loop settles commands and returns credits. An explicit busy rejection
can return the original slices to the same worker. A timeout alone never authorizes replaying a write.

For physical deployment, verify device and GID selection, negotiated limits, memory registration,
DMA visibility, QP drain and reconnection with the target peer. Software RoCE exercises a software
device and a test appliance. For the optional store plugin see [Mooncake deployment](docs/en/guide/mooncake-deployment.md).

## AIV-RoCE

Use an Ascend A2 or A3 system with matching drivers, firmware, CANN, the Ascend C toolchain
and HCCP. The runtime needs ACL, RA and TSD. The device must expose IN_DIE SQ, CQ and
doorbell mappings and support registration of HBM and device-mapped host memory. Install
the verbs headers required by HCCP. Load the CANN environment and set `CANN_ROOT` to the
toolkit root and `HCCP_INCLUDE_DIR` to the directory containing `hccp.h` and `hccp_common.h`.
Replace the example SoC with the exact target model.

```sh
cmake -S . -B build/aiv -DCMAKE_BUILD_TYPE=Release \
  -DKVCLIENT_ENABLE_AIV_ROCE=ON -DSOC_VERSION=Ascend910B1 \
  -DCANN_ROOT="$CANN_ROOT" -DHCCP_INCLUDE_DIR="$HCCP_INCLUDE_DIR"
cmake --build build/aiv --target kvclient_aiv_roundtrip --parallel 8
cp examples/aiv_roce.cfg build/aiv/peer.cfg
```

Edit the [sample configuration](examples/aiv_roce.cfg) copy before running the command below.

1. Set `transport.device_id` to the logical device visible to ACL. Use the NPU's RoCE IPv4
   address in `srcIpConfig`. HCCP supplies the QP's GID index.
2. Set `dstIpConfig` to the peer's IPv4 address, control port and node ID. The host needs a
   normal TCP route to the peer for negotiation. The NPU needs a RoCE path to that peer.
3. Use an isolated `demo` namespace with 8-byte keys and 4096-byte values. Reserve
   `aiv-test` for this process. A failed run may leave the test key behind.

```sh
./build/aiv/kvclient_aiv_roundtrip build/aiv/peer.cfg
```

The [example](examples/aiv_roundtrip.cc) initializes ACL, selects the device and registers
one HBM allocation. It checks that the key is absent, writes one page, queries it, reads it
into a second page under the query epoch and copies it back to the host for comparison.
It deletes the key and checks for a miss. Success prints `AIV round trip OK`. Keep HBM and
the ACL context alive through client shutdown, including after a wait timeout.

The AIV sender polls the send CQ only when an insertion encounters a full 128-entry SQ
window. A short round trip therefore does not exercise CQ wraparound or fault recovery.
The offline HCCP path cannot explicitly transition a QP to ERR. It never substitutes RESET
for ERR. If the peer stops replying and no error or flush CQE is observed, outstanding
commands can keep shutdown waiting. Validate fault handling separately on the target system.
