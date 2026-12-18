<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# KV Client architecture

[中文](../../zh/guide/kv-client-design.md)

Inference frameworks typically keep KV Cache for active requests in accelerator memory. Saving reusable cache blocks to external storage lets a framework query and load them for later requests, reducing repeated prefill computation.

**KVClient is an asynchronous client library running inside the caller's process. M-series storage nodes provide the external KV storage it accesses.** The framework identifies cache blocks by key and supplies buffers for saving or loading data. KVClient routes requests to the target storage, transfers data, and returns operation results.

This document describes component responsibilities and core design for framework backend developers and maintainers. Framework names indicate integration points; actual support depends on the corresponding adapter. For APIs, builds, configuration, and troubleshooting, see the [user guide](kv-client-user-guide.md).

## Architecture overview

![Framework access to external storage through KVClient: views and routing, asynchronous tasks and results, and memory management and data transfer](../../assets/kv-client-architecture-en.svg)

The framework calls KVClient's public API through a storage adapter. KVClient handles routing, task scheduling, and network transfers inside the process; external storage holds data outside the process. The adapter does not need to call internal transport modules directly.

| Participant | Responsibility |
| --- | --- |
| Framework and storage adapter | Define cache keys, namespaces, and data layout; allocate buffers; coordinate device computation and storage operations; decide cache reuse, eviction, and failure fallback policies |
| KVClient | Select storage nodes, manage connections and memory registration, execute asynchronous I/O, and aggregate results |
| M-series storage nodes | Store, query, load, and delete data by key, and return operation results |

The three parts of KVClient in the diagram correspond to the core designs below:

| Core design | Responsibility |
| --- | --- |
| Views and routing | Maintain accessible nodes, select request targets, and isolate view updates through snapshots |
| Asynchronous tasks and results | Split batches across target nodes, track completion, and return results in input order |
| Memory management and data transfer | Register framework buffers with communication backends and coordinate data readiness, storage I/O, and resource release |

Connection establishment, data sending, and response handling are internal to KVClient and exposed through its public API.

### Data model

A key identifies a cache block; a namespace separates logical key spaces. KVClient converts framework keys into protocol identifiers and extracts namespace information such as cache group, pool, or pipeline stage according to engine parsing rules.

Store, Query, and Load share the same key and namespace rules, preserving block identity across operations. The framework defines model versions, tensor layouts, and cache compatibility. KVClient does not interpret payloads or decide whether two cache blocks are compatible with the same computation.

The internal layout module now includes built-in model specifications and a
`model.*` parser. Client initialization does not yet invoke this module, so these
settings do not change runtime routing or transfer offsets. See the
[configuration boundary](kv-client-user-guide.md#model-layout-configuration).

## Core design

### Views and routing

KVClient first uses a node view to determine accessible storage, then distributes cache blocks through consistent hash routing. A view answers which nodes exist; routing determines which node a key accesses.

#### DHT data distribution

Here, DHT means the hash mapping from keys to storage nodes. KVClient builds a routing table from node IDs in the view, hashes each parsed protocol key to select a target node ID, and sends the request through that node's connection.

With the same key, node set, and routing parameters, the target node is deterministic. Store, Load, Query, and Delete use the same mapping. Batch keys are routed individually and then grouped by target node. For example, four blocks can be split into two entries for Storage Node 1, one for Storage Node 2, and one for Storage Node N; results still follow the original four-entry order.

Normal deployments currently provide two routing strategies:

| Strategy | Mapping | Distribution behavior |
| --- | --- | --- |
| Ring Hash | Each storage node has multiple virtual nodes arranged on a hash ring. A key selects the first virtual node whose hash is at least its own, wrapping to the start if needed | Virtual nodes distribute keys; adding or removing nodes remaps the affected ranges |
| Maglev | Build a lookup table from the node set; select a table entry using the key hash modulo the table size | Table entries are assigned to nodes, and routing uses a table lookup |

Distribution spreads blocks across storage nodes. It does not guarantee that each batch accesses the same number of nodes or select targets based on current load. Key normalization and DHT routing are separate steps: normalization defines identity, while routing determines data location.

Routing consistency across clients requires identical key rules, node sets, and routing parameters. Changing membership or routing affects future requests but does not migrate existing data. Data migration and replication are the responsibility of the storage system or framework.

#### View acquisition and management

A view contains node IDs, communication addresses, and version information. Node IDs associate DHT ownership with actual connections. The default implementation builds the initial view from client configuration or reads membership from a separate view file. View acquisition has its own interface, allowing other storage backends to supply views without changing business APIs.

The client does not fetch a view for every I/O. Instead, it keeps membership, the derived DHT, and node connections together in an immutable routing snapshot. Initialization reads the initial view, prepares connections, and publishes the snapshot only after preparation succeeds.

During operation, specified connection errors, I/O errors, timeouts, and node or resource lookup failures trigger a background refresh. Only one refresh runs at a time; the current implementation does not periodically poll the view file. A refresh proceeds as follows:

1. Fetch a candidate view and check whether its version permits an update, preventing a known older version from replacing a newer one.
2. Build a DHT for the candidate membership, reuse connections with the same node ID, and connect new nodes and bind registered application memory.
3. Replace the active snapshot atomically after the complete snapshot is ready. Keep the old snapshot if acquisition or preparation fails.

Each submitted request retains the snapshot available at submission. Later requests use the new membership and DHT after publication; previously submitted requests continue using the old snapshot so their targets do not change mid-request. Removing a connection from the view does not immediately close it, preserving resources needed by older requests.

Refreshing a view neither replays failed requests nor moves data from old nodes to new ones. All namespaces currently share one membership view; independent namespace views are a future extension.

### Asynchronous tasks and results

KVClient separates request acceptance from I/O completion. Each accepted request receives a TaskId. Storage operations run in the background and record their completion status; the framework retrieves results by task ID. Successful submission means the request was accepted, while completion determines the storage operation's result.

The following example shows a successful Store request. KVClient executes the storage operation while the framework waits for its result.

```mermaid
sequenceDiagram
    participant App as Framework / storage adapter
    participant Client as KVClient
    participant Storage as External M-series storage
    App->>Client: Submit Store request
    Client-->>App: Submission accepted, return TaskId
    par Framework waits for result
        App->>Client: Wait for task result
        Note over App,Client: Wait for completion
    and KVClient executes storage operation
        Client->>Storage: Send write request to target nodes
        Storage-->>Client: Return operation results
        Client->>Client: Aggregate per-entry results
    end
    Client-->>App: Return overall and per-entry status
```

A TaskId can cover multiple cache blocks. KVClient splits requests by target node and sends sub-batches according to protocol limits. Nodes can finish independently, while results always follow input order.

The result model retains both overall and per-entry status to represent partial success. Query results also include per-key existence and the length of the contiguous hit prefix. A block existing in storage and its data being loaded into a device buffer are distinct states: query completion does not imply data transfer completion.

Query can also return per-entry `valueSizes` derived from locally configured
namespace sizes. They are optional metadata for successful hits, not lengths
reported by storage or inferred from model layout.

### Memory management and data transfer

#### Buffer ownership and registration reuse

The framework owns device KV Cache buffers. KVClient manages registration resources required for communication backends to access that memory; it neither takes ownership nor copies cache payloads into its request queue. Requests retain addresses, lengths, and registration metadata, while communication backends perform transfers.

Memory registration is separate from individual requests, allowing long-lived cache pools to serve many requests without repeated registration and unregistration. The client maintains unified registration records linking application memory to the backends for different storage nodes. Independent mode binds registration to each node's backend; shared mode reuses one backend across nodes. Newly added nodes enter the usable snapshot only after existing application memory is bound.

#### Data readiness and transfer completion

Device computation and storage I/O run asynchronously. Store must depend on data readiness before sending. KVClient executes prerequisite synchronization before background dispatch. If it fails, the task ends without sending a request. Load uses the storage I/O completion result as its readiness boundary; sending a network request does not mean the transfer has completed.

Application data buffers and protocol buffers are managed separately. Application buffers hold framework cache blocks; internal buffer pools construct requests and receive completion information. The client splits batches into protocol sub-batches, sends them through communication backends, and parses storage responses on background completion threads before aggregating business task results.

#### Completion and resource release

Task terminal states determine resource release. Completed sub-batches return internal protocol buffers, while the framework retains application buffers. Normal shutdown stops acceptance, waits for background processing and remaining tasks, and then releases connections and registration resources.

Timeout is also a terminal state. The Client/Server protocol guarantees that lower layers perform no further remote reads or writes to a task's memory after Client returns a timeout. Buffers for timed-out tasks therefore need not remain allocated until shutdown. This guarantee ties reclamation to task termination without continued polling or prolonged buffer retention.

## Failure handling and current limitations

Storage nodes execute subtasks independently; batch requests do not provide cross-node transactions. Any failed subtask makes the aggregated status `PARTIAL_FAILED`. Per-entry results retain each node's outcome, and successful operations are not rolled back because another node failed.

After consecutive connection failures reach the threshold, KVClient stops sending new requests through the failed connection and attempts reconnection. Connection errors, I/O errors, and timeouts can also trigger background view refresh. Neither reconnection nor view refresh retries failed business requests; the framework decides retries and computation fallback.

Consider these limitations when integrating:

- All namespaces share one membership view and cannot configure separate storage topologies. Per-namespace views are planned.
- Storage nodes come from configuration. Automatic discovery and a public manual refresh API are not supported yet; periodic and manual refresh are planned.
- Changing a node's address does not automatically rebuild its existing connection. Support through view refresh is planned.
- Changing routes or membership does not migrate existing data. Replication, migration, and eviction belong to the framework or storage system.
