# KV Cluster Simulator

The Linux C++17 test library runs one Agent per process. Each node gets
a unique loopback IP and a stable integer ID. The client observer runs
in a separate process. Tests use the public Agent ABI to change resources
and read the resulting views from the Client Agent. Groups describe the requested topology. Tests read live membership from MON
and the Client Agent. The simulator does not implement KV I/O.

## Use in a live test

```cpp
#include "KVCluster.h"

using namespace ucm::kv::simulator;

void example(const std::filesystem::path& library)
{
    KVCluster cluster({library});
    auto& first = cluster.AddGroup();
    first.CreatePool("data", 2, {"images", "videos"});
    cluster.Start();

    auto& second = cluster.AddGroup();
    second.CreatePool("data", 2, {"images", "videos"});
    cluster.Start();

    second.DeletePool("data");
}
```

CreatePool allocates distinct members. Pool names and namespace names are
unique within a group. Across groups, pools with the same name must declare
the same namespace set in any order. The simulator prefixes the pool name
with a group ID for MON. The Client Agent sees the original namespace and
combines members from matching pools.

Start launches pending nodes, waits for UP and IN, then applies pending pools.
DeletePool removes the namespaces and pool, marks its members OUT and releases
their processes. Node references expire on removal. IDs are never reused.
Use AddNode for standalone nodes without a pool.

Resource calls wait for the ABI callback. Client views converge separately.
See [agent_control_plane_test.cc](../agent/agent_control_plane_test.cc) for bounded waits and assertions.
A timeout can leave a mutation in flight. Discard the isolated MON after a
failed case. Use one controller thread per cluster.

## Offline checks

From the repository root, with CMake, GoogleTest and nlohmann-json installed,
run the following commands. These tests use a small ABI fixture.

```sh
cmake -S kv_semantics/tests/simulator -B /tmp/kv-unit
cmake --build /tmp/kv-unit --parallel 4
ctest --test-dir /tmp/kv-unit --output-on-failure
```

## Control-plane checks

In the Ceph development container, run the following from the repository root.

```sh
kv_semantics/scripts/build-kv-agent.sh /tmp/agent-build
kv_semantics/scripts/build-kv-simulator.sh /tmp/agent-build /tmp/kv-live
ctest --test-dir /tmp/kv-live --no-tests=error --output-on-failure -R '^kv_cluster_simulator_test$'
kv_semantics/scripts/run-kv-agent-smoke.sh /tmp/agent-build
kv_semantics/scripts/run-kv-agent-integration.sh /tmp/agent-build /tmp/kv-live
```

## Selecting live cases

Build once. The integration script defaults to `functional`. Use CTest 3.21+
for JUnit reports. The optional last argument is a CTest name regex.

```sh
runner=kv_semantics/scripts/run-kv-agent-integration.sh
ctest --test-dir /tmp/kv-live -N -L agent
"$runner" /tmp/agent-build /tmp/kv-live functional
"$runner" /tmp/agent-build /tmp/kv-live recovery
"$runner" /tmp/agent-build /tmp/kv-live recovery AutoOutAndRejoin
KV_CEPH_PROFILE=standard "$runner" /tmp/agent-build /tmp/kv-live recovery HeartbeatLossAndRecovery
```

Every live case has a fresh MON. A CTest resource lock protects the shared ports
within one CTest invocation. Use separate network namespaces and writable build
directories for concurrent invocations. CTest writes `agent-<suite>.xml` in the
build directory. Select `-L unit` for offline tests. Both recovery and network
carry the additional `slow` label.

| Profile | Report timeout | DOWN to automatic OUT | Case budget after MON startup |
|---|---:|---:|---:|
| fast (default) | 10 s | 120 s | 180 s |
| fast, AutoOutAndRejoin | 10 s | 15 s | 180 s |
| standard | 30 s | 900 s | 180 s, or 1100 s for AutoOutAndRejoin |

The isolated MON checks its live settings before each case. The subtree limit
is set to `osd` (type 0) and adaptive OUT timing is disabled. Both minimum
ratios are zero. Only `ManualOutAndAutomaticRejoin` enables
`mon_osd_auto_mark_in` so a boot after manual OUT can restore membership.
`AutoOutAndRejoin` keeps that setting off and enables `mon_osd_auto_mark_auto_out_in`.
Both tests resume heartbeats without calling KVNode::Start() or MarkIn()
during recovery. Smoke keeps its own
startup policy. The profiles change MON timing, not Agent internal timers.

The ABI v1 client can wait 900 seconds before falling back to MON when no
UP/IN source remains. Empty-cluster, last-pool and total outage checks use a
fresh observer after the transition and require a nonzero OSDMap epoch.
Partial group failures use the same live observer across changes.

## Network isolation

Use `network` only in a disposable Linux container with `--network none`,
`--cap-add NET_ADMIN` and `nft`. The `all` selector includes network cases.
The legacy `KV_NETWORK_FAULTS=1` selector still works when no suite is supplied.

```sh
kv_semantics/scripts/run-kv-agent-integration.sh /tmp/agent-build /tmp/kv-live network
```

Rules target one node and the private MON. Tests check packet counters,
remove their own nft table and wait for automatic recovery. Discard the
container after the run, including on timeout. Never use the host network.

## Concurrent membership on an isolated test MON

Use a fresh disposable MON. These operations can delete pools. Configure groups
on one controller thread, then use the per-node path instead of Start/DeletePool:

```cpp
for (int count : groupSizes) cluster.AddGroup().CreatePool("data", count, {"images"});
cluster.PrepareNodes();
auto ids = cluster.NodeIds();
cluster.sync.SetJitter(42, std::chrono::milliseconds(20));
ParallelFor(ids, cluster.sync, [&](int id) { cluster.GetNode(id).AddToCluster(); });
ParallelFor(ids, cluster.sync, [&](int id) { cluster.GetNode(id).RemoveFromCluster(); });
```

PrepareNodes starts pending workers and marks them OUT. Membership calls use
each node's own worker. Removing a member keeps its process, identity and
configuration available for rejoining. Keep topology and sync configuration
fixed while a batch runs. Use one task per node. Do not mix these calls with
group activation/deletion on the same topology. Discard the MON after errors.

Each ParallelFor round resets completed points and per-node jitter streams.
LoadDependency pairs are ordered (predecessor, successor). A point completes
after its callback. Use each named point once per node per round. Callbacks run
on participant threads and must return promptly. Dependency waits time out
after 30 seconds by default. Cancellation cannot undo an in-flight MON command.

`agent_concurrency_test.cc` holds every case that drives several workers at
once. They all belong to the `AgentConcurrencyTest` suite and carry the CTest
label `concurrency`; the ordinary suites cover single-worker behaviour. Each case gets a fresh MON. Run them from the repository
root with:

```sh
KV_JITTER_SEED=42 \
  kv_semantics/scripts/run-kv-agent-integration.sh /tmp/agent-build /tmp/kv-live concurrency
```

Omit KV_JITTER_SEED to randomize group creation. The seed reproduces delay
choices, not MON scheduling. Sync points control ABI boundaries only.

Every selected case runs at least once. CTest does not stop on the first
failure, so all cases report their own result and the run ends with the full
failure list.

Set KV_CASE_REPEATS to rerun a case on a fresh MON per iteration. Only the
cases with a random jitter schedule repeat; the cases that force their
interleaving always run once. A case stops at its first failing iteration and
reports that iteration and its seed. Replay one iteration with a single seed:

```sh
KV_JITTER_SEED=42 KV_CASE_REPEATS=1 \
  kv_semantics/scripts/run-kv-agent-integration.sh /tmp/agent-build /tmp/kv-live concurrency \
  'FullMemberRotation'
```

With KV_JITTER_SEED set, iteration N uses seed `KV_JITTER_SEED + N - 1`.

Include `[concurrency]` in the pushed commit message to run these probes
on the validation branch. A failing probe fails validation after the other
suites have had a chance to run.
