// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Transport owns the Worker queues and both completion loops. NodeId modulo the Worker count
// assigns each queue to one consumer.

#include <thread>
#include "completion_looper.h"
#include "inflight_nodes.h"
#include "kvclient/transport.h"
#include "worker.h"
#include "write_rsp_looper.h"

namespace kvclient {

struct TransportImpl {
    std::mutex dispatchLock;
    bool accepting{};
    // Each child belongs to one partition. Count that partition once per FIFO head,
    // without waiting for Workers that own no children of this Task.
    std::mutex traversalLock;
    std::vector<TaskRef> traversed;
    std::size_t coveredSubTasks{};
    void InitWorkerQueues(std::size_t count);
    bool Traversed(WorkerId, const TaskRef&, std::size_t covered);
    void WakeWorkers();

    // Queues are shared with the owning Worker. Only that Worker takes batches from a Node.
    std::vector<WorkerQueues> subTaskQueueList;
    InflightNodes inflightNodes;
    // Command completion owns the slot bindings and its scanner threads.
    std::unique_ptr<WriteRspLooper> responses;
    // Task completion consumes saved results without rereading response slots.
    std::unique_ptr<CompletionLooper> completion;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> workerThreads;
    std::thread completionThread;
};

}  // namespace kvclient
