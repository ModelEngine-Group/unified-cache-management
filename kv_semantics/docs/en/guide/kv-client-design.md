<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KVClient architecture

[中文](../../zh/guide/kv-client-design-zn.md) · [User guide](kv-client-user-guide.md) · [Build and run](../../../README.md)

KVClient executes requests in the caller's process. An application supplies keys, namespaces and
memory regions. A storage node owns the corresponding values. The client decides where to send each
operation and returns per-entry results in input order, even when nodes finish out of order.

![KVClient in the data path between an application and storage](../../assets/kv-client-architecture-en.svg)

The diagram shows potential callers. The client can run independently of a framework or ASUStore.
The [Mooncake plugin](mooncake-deployment.md) is an optional adapter.

## From a request to a result

1. `kv::CreateKvClient()` returns an instance that owns its provider, managers, transport and scheduler.
   `Init` creates the provider from configuration, starts the data path and waits for the initial
   snapshot before allowing submissions.
2. The scheduler resolves each key and namespace, applies the configured model layout and groups
   entries by namespace for routing. It keeps the task's snapshot alive. Each node receives a subtask
   with the original positions of its entries.
3. Transport maps each node to a worker. The worker selects a connection through the send pipeline,
   obtains node admission, then chooses a QP from the captured candidates. It batches compatible
   entries up to the configured, peer, MTU and QP limits. The pipeline charges the actual entry count
   after encoding. A command may cover slices from several tasks.
4. The buffer manager owns the send rings and paired response groups. Sealing publishes a nonempty
   group to the provider. The CPU-RoCE sender and AIV-RoCE kernel post SQEs with SEND.
   The AIV kernel polls the send CQ only when an insertion finds the SQ window full.
   The peer returns the response via
   RDMA WRITE into the registered response slot. A local send completion alone cannot determine a
   storage result.
5. `WriteRspLooper` settles individual commands, returns credits and associates the results with
   their input slices. `CompletionLooper` checks the scheduler's task records and reports completed
   tasks. The scheduler assembles the result, including the epoch used for routing.

## Views and routes

The view manager builds each candidate snapshot from static membership or refreshed sources.
Transport prepares the node queues before the connection manager makes the version available to
the scheduler. Each snapshot has a router. New views can change membership without changing the
route of an existing task. A caller can pass a query's `TaskResult::epoch` in `IoContext::epoch`
for a subsequent load while that version is still available.

For each namespace, the router sorts and deduplicates the node IDs. CRC32-IEEE covers the binary
key followed by the little-endian namespace ID. The [routing configuration](kv-client-user-guide.md#routing)
selects the algorithm for the instance.

| Strategy | Decision |
| --- | --- |
| Ring hash | Locate the first virtual point at or above the hash and wrap to the first point when needed. |
| Maglev | Fill a prime-length table by iterating each member's permutation, then look up the hash modulo the table size. |
| Contiguous block affinity | Route the first key in each group of K entries using ring hash or Maglev. Its owner handles the entire group, including a short final group. |
| Batch Top‑K affinity | Score members using the ordered batch fingerprint. Hash each key into the first K candidates, capped at the number of members. |

The two affinity strategies depend on the batch. Changing a batch's order or boundaries can change
the owner of a key. For independent key lookups use ring hash or Maglev.

## Flow control and recovery

Node admission limits concurrent target nodes. WQE credits count commands across the instance.
QP credits count entries on one queue. A worker seals a full send group, a nonempty group after a
complete round with no more work to pack, or a nonempty group when instance WQE credit runs out.
Before blocking on node admission, the shared admission logic checks whether the remaining workers
can still make progress. Response slots remain paired with their commands until settlement.

A draining QP is excluded from new selections. A batch selected earlier stays on its original path
and completes through a response or a confirmed failure. A connection cannot be released while a
selection holds it or charged entries remain outstanding. The CPU-RoCE provider also tracks CQ drain.
When a peer explicitly rejects an entire command as busy, the originating worker can retry it
after the configured delay. A caller-side wait timeout consumes the task ID but does not cancel
pending device I/O.

## Memory and shutdown

The caller owns application memory and must keep it registered until work has finished. A registered
region can cover multiple entries. Each entry's address and length must lie within the registration.
The CPU-RoCE and in-memory providers accept host and pinned host memory. AIV-RoCE registers HBM
on the selected device. Keep the ACL context alive until shutdown completes. During shutdown the instance
stops submissions, drains outstanding work and stops the transport before tearing down connections
and releasing provider memory. See the [API and lifetime rules](kv-client-user-guide.md#asynchronous-io).
