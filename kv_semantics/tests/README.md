# KVClient module tests

[简体中文](README-zn.md) · [KVClient](../README.md)

## Build and run

Start from `kv_semantics/` on Linux. Use CMake 3.18 or later, a C++17 compiler,
POSIX threads, and the development packages for fmt, spdlog and zlib. CPU-RoCE
also needs the libibverbs development package. The build includes the repository's
`kv_client.h` and `kv_types.h` directly. Each 8-byte SDK key occupies a 16-byte
protocol slot with zero padding. Give each module selection its own build directory.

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

- `kvclient_<module>_ut` compiles the implementation under test and exercises normal
  behavior, boundary cases and failures.
- `kvclient_<module>_link_test` exercises the module's entry points and dependency
  calls. The all-stub `kvclient_sdk_stub_link_test` verifies SDK construction,
  forwarding and destruction without linking the production library.
- `contract_test` calls the 11 public provider operations through the virtual
  interface. Hardware stubs neither open devices nor allocate communication memory
  or accept business IO. The event wait is bounded so an idle watcher can stop.
- Use `KVCLIENT_MODULE=cpu_roce` for the host RoCE tests. Enable
  `KVCLIENT_ENABLE_CPU_ROCE` to include the libibverbs tests. The `aiv_roce` module
  checks headers and the provider contract with stubs.
- `KVCLIENT_MODULE=transport` also builds Worker, Pipeline and Completion. Use an
  exact label such as `ctest -L '^worker$'` to run just one module.
- `BUILD_UNIT_TESTS=OFF` excludes stubs and executable tests. The default `all`
  selection retains compile-time contracts and standalone header checks.

## Mooncake plugin ABI

Set `MOONCAKE_PLUGIN_INCLUDE_DIR` to the directory containing Mooncake's
`external_store_plugin.h`. The [ABI test](mooncake/plugin_abi.cc) calls the
shared plugin through its exported function table. It uses the in-memory provider
and requires only the public header from Mooncake.

```sh
cmake -S . -B build/kvclient-mooncake -DKVCLIENT_MODULE=all \
    -DBUILD_UNIT_TESTS=ON -DBUILD_MOONCAKE_PLUGIN=ON \
    -DMOONCAKE_PLUGIN_INCLUDE_DIR="$MOONCAKE_PLUGIN_INCLUDE_DIR"
cmake --build build/kvclient-mooncake --target kvclient_mooncake_abi -j8
(cd build/kvclient-mooncake && ctest -R '^kvclient_mooncake_abi$' --output-on-failure)
```

The test registers host memory, writes and reads whole objects and ranges, checks
mixed query results in input order, removes a stored object and verifies the miss.
It also submits a large batch with a 1 ms SDK wait default. The plugin waits for
task completion before the caller can release buffers. If the provider returns success for an
already absent key, the plugin cannot distinguish that removal from a successful
deletion or report `MC_STORE_MISSING` for it.

## Coverage

| Module | What the tests check |
| --- | --- |
| [Common](common_ut.cc) | 8-byte binary keys, fixed hashes, three engines, config sections, relative paths, source addresses, invalid input and preserving the original values on failure |
| [View](view_ut.cc) | Listener order, view differences, static and dynamic sources, invalid or stale versions, shared copies and file IO |
| [Router](router_ut.cc) | Four routing strategies, fixed vectors, ring wraparound, missing membership, unknown namespaces, explicit namespace ID zero and invalid inputs |
| [Connection](connection_ut.cc) | Negotiation, version eviction, admin isolation, credit accounting, draining, recovery, retry cancellation and event-thread shutdown |
| [Scheduler](scheduler_ut.cc) | Snapshot selection at dequeue, splitting by node, prerequisites, concurrent submission, timeout consumption, final BUSY errors, slice offsets and result order |
| [Buffer](buffer_ut.cc) | Layout, partial allocation failure, MTU, encoding, signals, send rings, response bitmaps, out-of-order recycling and credits |
| [Pipeline](pipeline_ut.cc) | Path selection, credits, pre-send validation, binding failures, keepalive, WQE exhaustion and repeated flushes |
| [Worker](worker_ut.cc) | Worker loop, queue traversal, cross-task batches, slice lookup, timeouts, rescans and keepalive |
| [Transport](transport_ut.cc) | Lifecycle, worker dispatch, rejecting invalid tasks, view removal, node waits and early sealing |
| [Completion](completion_ut.cc) | Slot binding, QP timeouts, keepalive, single settlement, out-of-order slices and subtask failure precedence |
| [Instance](instance_ut.cc) | Startup rollback, concurrent startup/shutdown, registration forwarding, return values, restart and repeated shutdown |
| [Fake](fake_ut.cc) | Memory, ring validation, startup cleanup, MR batch consistency, negotiation, QP errors and duplicate events |
| [CPU-RoCE provider](cpu_roce_ut.cc) | BufferManager, send and polling threads, handshake limits, MR selection across two ports, host/CUDA/Ascend backend registration, cleanup and restart |
| [Codec](buffer_codec_ut.cc) and [protocol](buffer_protocol_ut.cc) | Independent SQE, CQE, bitmap and entry-error fixtures, plus byte-for-byte SQE comparisons |
| [Verbs driver](verbs_device_driver_ut.cc) and [libibverbs](verbs_device_ut.cc) | With CPU-RoCE enabled, one test substitutes the verbs C API and the other links libibverbs to verify the no-matching-device path |
| [CPU-RoCE](cpu_roce_contract_test.cc) and [AIV-RoCE](aiv_roce_contract_test.cc) | Host link stubs, virtual methods, destructors and the empty AIV entry point. These checks do not exercise physical devices. |

## End-to-end regression

After the standalone `kv_semantics` build, run the following from `kv_semantics/`.
The first test command runs the default qualification cases. The next two
extend the concurrency test and wait for two live view refreshes respectively.
Allow at least three minutes for the live test.

```sh
build=build/kvclient-roce
(cd "$build" && ctest -L '^qualification$' --output-on-failure)
"$build/kvclient_qualification_sdk" 512
timeout -k 5s 220s "$build/kvclient_qualification_control" --live
```

- [Configuration](runtime_config.cc) covers file input and direct `KvClientConfig` calls.
- [Model layout](runtime_layout.cc) exercises the SDK with source groups sharing
  a storage object. It checks offsets, reads and writes, query sizes, bounds and deletion.
- `kvclient_runtime_observability` checks logging and metrics integration.
- [SDK concurrency](qualification_sdk.cc) shares an instance between four threads.
  It checks namespace isolation, mixed reads, writes, deletes and queries, out-of-order
  collection, new work with pending results, timeouts and shutdown drain. The
  argument specifies the round count and defaults to four.
- [Control plane](qualification_control.cc) covers multiple sources, failover
  and cross-process sharing. `--live` also exercises a damaged source, recovery,
  version pinning and eviction using temporary files and a dedicated shared region.
- [Fault injection](qualification_faults.cc) uses the local appliance stub to test
  missing responses, Wait timeouts and shutdown during BUSY retries, SQ signaling,
  CID wraparound, surviving data QPs and recovery after losing the admin or data path.
- [Scale](qualification_scale.cc) creates 800 and 200 logical nodes with eight
  data QPs per node on FakeProvider. It verifies all 81,920 reads in one task and
  checks connection cleanup. This test runs serially. Measure queue capacity and
  throughput separately on the target hardware.

## Substitute dependencies

[modules.cmake](modules.cmake) lists real sources under `REAL` and names files from
[stubs](stubs/) under `STUBS` without extensions. The linker sees one strong
definition per symbol. Isolated module tests omit `libkv_client.so`, and the
production library excludes the stubs. Tests use the production headers. Some
stubs provide minimal private implementations, which tests access only through
the declared module API.

For example, the Worker test uses the real `worker.cc`. The Scheduler stub supplies
a task for node 10. The SendPipeline stub selects the node but returns IO_ERROR
before binding. The Pipeline test uses the real `send_pipeline.cc` with a CM stub
offering node 10, connection 7, QP 2 and 16 IO credits. The BufferManager stub
offers one slot and an IO_ERROR response. Derive from [test::Provider](stubs/provider.h)
to override selected operations. Stubs implement only the behavior needed by tests.

Whole-library tests run the production Scheduler, Transport and BufferManager.
[runtime_storage](runtime_storage.cc) seals groups with BufferManager and exercises
asynchronous IO, sparse values, page boundaries, BUSY, errors and recycling on
FakeProvider. [runtime_sdk](runtime_sdk.cc) and [runtime_stress](runtime_stress.cc)
cover SDK operations, timeouts, recovery, concurrency and draining. See the
[KVClient guide](../README.md) for the wider test plan.

## Local appliance stub

Run `ctest -L '^cpu_roce$' --output-on-failure` from a full build directory, including
builds without the verbs driver. [runtime_cpu_roce](runtime_cpu_roce.cc) calls the SDK and
uses the production core objects. At link time [cpu_roce_appliance.cc](stubs/cpu_roce_appliance.cc)
supplies the device entry point. The stub listens for TCP on IPv4 loopback and
shares the control codec. In the same process it independently decodes SQEs from
SEND, validates access against port, address, length and rkey, uses in-memory
storage, writes replies into registered memory and publishes DWORD3 last. The
test runs without external services. The stub stays out of the production library.

After the 128th send completes, the test withholds the appliance writeback. The
task remains in flight and deregistration returns RESOURCE_BUSY. Releasing the
reply lets the task complete and the MR deregister. [Fault tests](qualification_faults.cc)
also hold the 128th reply and generate 24 flush CQEs. After polling the errors in
batches, the stub delays the drained indication. The test checks that the MR,
task and connection survive through draining, then verifies settlement, reconnect
and further IO. The [CM test](connection_ut.cc) covers credits returning before
the CQ drains. [Driver tests](verbs_device_driver_ut.cc) exercise depth 128, partial
submission, unsignaled tails, shared send-slot reclamation and deregistration
retry. The [CPU runtime test](runtime_cpu_roce.cc) checks batching across QPs, SQ
segmentation, BUSY, timeouts, admin QPs, incompatible key lengths and multiple
nodes. See the [KVClient guide](../README.md) for the hardware validation scope.

## Soft-RoCE on two hosts

To run both ends and check the capture automatically on one machine, follow the
[two-guest guide](rxe/README.md). Use the manual steps below for two isolated hosts.

Run only on an isolated test network. The client writes and deletes fixed keys
in the `rxe-test` namespace. The [appliance](rxe_appliance.cc) and
[client](rxe_client.cc) each use libibverbs and an RC QP. The client uses the
production driver. The appliance shares control message definitions and decodes
SQEs independently. It receives SEND, uses RDMA READ for Store and RDMA WRITE
for Load, writes the response body, and then publishes the CID in a separate
four-byte WRITE to DWORD3. Confirm this publication order on the target appliance.

Build both executables from `kv_semantics/`. They run only when explicitly
invoked. Default CTest runs leave network devices untouched.

```sh
cmake -S . -B build/kvclient-roce -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_UNIT_TESTS=ON -DKVCLIENT_MODULE=all -DKVCLIENT_ENABLE_CPU_ROCE=ON
cmake --build build/kvclient-roce -j8 --target kvclient_rxe_appliance kvclient_rxe_client
```

Prepare two connected Linux systems or VMs with kernel RXE support, iproute2,
ibverbs-utils and the RXE provider. Virtual Ethernet is sufficient. Build on each
system or ensure they can load the matching `libkv_client.so` and `libkv_metrics.so`.
Check `ulimit -l`. Allow at least 16 MiB of locked memory per host for the send,
response and application regions in this example. The commands assume isolated
interface `eth0`, client `192.0.2.10` and appliance `192.0.2.20`. Check interfaces,
GIDs and link state on both hosts. Create a device only if one does not exist.

```sh
ip -br addr
sudo modprobe rdma_rxe
sudo modprobe ib_uverbs
rdma link show
# Run the next command only when the interface has no RXE device.
sudo rdma link add rxe0 type rxe netdev eth0
rdma link show
ibv_devinfo -d rxe0 -v
```

Wait for both ports to become ACTIVE. Pick the local IPv4 GID index on each side
(the example uses 1). Allow TCP 18001 and RoCEv2 UDP 4791. The appliance accepts
one handshake for this test. Start the client within 60 seconds of `READY`.
Apply an external timeout to each process in case the driver stops responding.

```sh
# Appliance host. Wait for READY.
timeout -k 5s 180s build/kvclient-roce/kvclient_rxe_appliance 192.0.2.20 18001 rxe0 1
# Client host. The last argument is bytes per value and defaults to 64.
timeout -k 5s 180s build/kvclient-roce/kvclient_rxe_client 192.0.2.10 192.0.2.20 18001 1 8195
```

Restart the appliance for each run. This case uses one M800 data QP, four
distinct 8-byte keys, independent read and write MRs, and a 16-byte remote offset.
It checks partial hits, untouched miss buffers, SQ reuse after 128 sends, deletion
and deregistration. Both processes must exit with status zero. The client prints
`RXE client PASS` and the appliance reports `commands=136 replies=136` and
`rdma_reads=4 rdma_writes=278`. Values of 8,195 or 65,536 bytes also span multiple
MTUs. Segmentation and retries can change packet counts. The appliance keeps its
data in memory for the duration of this run.

If you created `rxe0` for this test, remove it with `sudo rdma link delete rxe0`
on the corresponding host. Leave any pre-existing devices in place.
