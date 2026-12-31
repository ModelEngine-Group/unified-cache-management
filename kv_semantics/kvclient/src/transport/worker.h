// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Each Worker consumes its own Node queues. It reads the shared Task head, visits error Nodes
// first and batches compatible IOs through its own SendPipeline.

#include "kvclient/dispatch.h"
#include <deque>
#include <mutex>

namespace kvclient {

class Scheduler;
class SendPipeline;

// Business SubTasks and directed KeepAlive probes share one FIFO per Node.
struct NodeQueue {
    NodeId node;
    std::mutex lock;
    std::deque<SubTaskRef> subTaskQueue;
};
using WorkerQueues = std::vector<std::shared_ptr<NodeQueue>>;

struct InflightNodes;
struct WorkerImpl;

class Worker final {
public:
    // Take ownership of one pipeline and borrow the queues, Node budget and Scheduler callbacks.
    Worker(WorkerId, WorkerQueues&, InflightNodes&, Scheduler&,
           std::unique_ptr<SendPipeline>, std::chrono::milliseconds ioSendTimeout);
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
