// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Transport owns the Worker queues and both completion loops. NodeId modulo the Worker count
// assigns each queue to one consumer.

#include "kvclient/transport.h"
#include "completion_looper.h"
#include "inflight_nodes.h"
#include "worker.h"
#include "write_rsp_looper.h"
#include <thread>

namespace kvclient {

struct TransportImpl {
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
