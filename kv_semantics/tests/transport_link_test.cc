// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"

using namespace kvclient;

int main()
{
    test::Provider provider;
    BufferManager buffers;
    Transport transport;
    ConnectionManager connections(transport);
    Scheduler scheduler(connections, transport);
    IoLimits limits{};
    if (!buffers.Init(limits, provider).ok()) { return 1; }
    if (!transport.Start(limits, scheduler, connections, buffers, provider).ok()) { return 2; }
    auto snapshot = std::make_shared<Snapshot>();
    for (NodeId id : {10, 11}) {
        auto& node = snapshot->view.nodeViews[id];
        node.nodeId = id;
        node.state = NodeState::Up;
    }
    if (!transport.NotifyViewUpdate(snapshot).ok()) { return 3; }

    auto task = std::make_shared<Task>();
    task->command = Command::Load;
    task->io.resize(2);
    task->subTasks = std::vector<SubTask>(2);
    task->subTasks[0].nodeId = 10;
    task->subTasks[0].originalIndices = {0};
    task->subTasks[1].nodeId = 11;
    task->subTasks[1].originalIndices = {2};
    // An invalid second child must not leave the first one in a Worker queue.
    if (transport.AddSubTasks(task).code != StatusCode::INVALID_ARGUMENT || task.use_count() != 1) {
        return 4;
    }
    task->subTasks[1].originalIndices[0] = 1;
    if (!transport.AddSubTasks(task).ok()) { return 5; }

    // The Worker stub leaves both references queued until Transport releases them.
    std::weak_ptr<Task> queued = task;
    task.reset();
    if (queued.expired() || !transport.Stop().ok() || !queued.expired()) { return 6; }
    if (transport.NotifyViewUpdate(snapshot).code != StatusCode::NOT_INITIALIZED) { return 7; }
    return buffers.Shutdown().ok() ? 0 : 8;
}
