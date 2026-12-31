// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Each Worker consumes its own Node queues. It reads the shared Task head, visits error Nodes
// first and batches compatible IOs through its own SendPipeline.

#include <condition_variable>
#include <list>
#include <mutex>
#include <unordered_map>
#include "kvclient/dispatch.h"

namespace kvclient {

class Scheduler;
class SendPipeline;

// Business SubTasks and directed KeepAlive probes share one FIFO per Node.
struct NodeQueue {
    explicit NodeQueue(NodeId id = {}, std::size_t member = 1)
        : node(id), active(member != 0), membership(member)
    {
    }
    NodeId node;
    std::atomic<bool> active;
    // Zero means absent. A Down Node retains its membership across recovery.
    std::atomic<std::size_t> membership;
    std::mutex lock;
    std::list<SubTaskRef> subTaskQueue;
    // Only the Worker pops entries. Removal invalidates the current FIFO prefix,
    // even if the same NodeId rejoins before the next visit. Protected by lock.
    std::size_t retired{};

    // Called under the partition and queue locks. Leave all pops to the Worker.
    void Retire()
    {
        active = false;
        membership = 0;
        retired = subTaskQueue.size();
    }
};
struct TransportImpl;
struct WorkerQueues {
    std::mutex lock;
    std::condition_variable wake;
    bool changed{};
    bool stopping{};
    std::size_t lastMembership{};
    std::unordered_map<NodeId, std::shared_ptr<NodeQueue>> nodes;

    // Report local failures, account for this partition and notify peers after a head change.
    void NotifyCompletion();
    bool Traversed(WorkerId, const TaskRef&, std::size_t covered);
    void WakeWorkers();

private:
    friend struct TransportImpl;
    // Bound before Workers start. Transport joins them before releasing the queues.
    TransportImpl* transport{};
};

struct InflightNodes;
struct WorkerImpl;

class Worker final {
public:
    // Take ownership of one pipeline and borrow the queues, Node budget and Scheduler callbacks.
    Worker(WorkerId, WorkerQueues&, InflightNodes&, Scheduler&, std::unique_ptr<SendPipeline>,
           std::chrono::milliseconds ioSendTimeout);
    // Release the pipeline after the scheduling loop exits.
    ~Worker();
    // Queue a disk-rejected command without blocking a scanner on Worker resources.
    bool RetryBusy(NodeId, const BatchRef&, TimePoint due);
    // Advance curTask after packing, independently of response completion.
    void WorkerLooper();

private:
    std::unique_ptr<WorkerImpl> impl_;
};

}  // namespace kvclient
