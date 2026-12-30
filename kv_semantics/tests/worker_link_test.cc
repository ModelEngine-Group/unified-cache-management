// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "transport/worker_impl.h"
#include "transport/write_rsp_looper.h"

using namespace kvclient;

int main()
{
    test::Provider provider;
    BufferManager buffers;
    Transport transport;
    ConnectionManager connections(transport);
    Scheduler scheduler(connections, transport);
    IoLimits limits{};
    InflightNodes nodes;
    WriteRspLooper responses(connections, buffers, nodes, provider);
    nodes.partitions.resize(1);
    nodes.limit = 1;
    WorkerQueues queues;
    auto sender =
        std::make_unique<SendPipeline>(0, limits, connections, buffers, responses, provider, nodes);
    WorkerImpl worker(0, queues, nodes, scheduler, std::move(sender), limits.ioSendTimeout);

    if (!scheduler.Start({}).ok()) { return 1; }
    auto task = scheduler.FrontSendTask();
    if (!task || task->subTasks.size() != 1 || task->io.size() != 1) { return 2; }
    const auto& child = task->subTasks.front();
    auto queue = std::make_shared<NodeQueue>(child.nodeId);
    queue->subTaskQueue.push_back({task, 0});
    queues.nodes.emplace(child.nodeId, queue);

    worker.BeginRound();
    if (worker.curTask != task || worker.curNodeList != std::vector<NodeId>{10}) { return 3; }
    worker.Visit(*queue);
    // The pipeline refuses submission before Bind. Worker must finish the slice locally.
    if (!queue->subTaskQueue.empty() || nodes.count || child.cursor != 1 ||
        child.sliceRefs.size() != 1) {
        return 4;
    }
    const auto& ref = child.sliceRefs.front();
    const auto& batch = ref.batch;
    if (!batch || ref.sliceIndex != 0 || batch->slices.size() != 1 ||
        batch->slices.front().task != task.get() || batch->slices.front().subTaskIndex != 0 ||
        batch->response || !batch->completed || batch->results.size() != 1 ||
        batch->results.front().code != StatusCode::IO_ERROR) {
        return 5;
    }
    worker.FinishRound();
    if (scheduler.FrontSendTask()) { return 6; }
    std::vector<TaskRef> pending;
    scheduler.GetTasksForCompletion(pending);
    if (pending.size() != 1 || pending.front() != task) { return 7; }
    return scheduler.Stop().ok() ? 0 : 8;
}
