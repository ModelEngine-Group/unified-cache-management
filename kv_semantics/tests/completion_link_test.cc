// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <thread>
#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "transport/completion_looper.h"
#include "transport/inflight_nodes.h"
#include "transport/write_rsp_looper.h"

using namespace kvclient;

int main()
{
    test::Provider provider;
    BufferManager buffers;
    Transport transport;
    ConnectionManager connections(transport);
    Scheduler scheduler(connections, transport);
    InflightNodes nodes{};
    nodes.partitions.resize(1);
    bool seal{};
    if (!nodes.Allocate(10, 0, false, seal).ok()) { return 1; }
    WriteRspLooper responses(connections, buffers, nodes, provider);
    CompletionLooper completion(scheduler);
    if (!buffers.Init({}, provider).ok() || !scheduler.Start({}).ok()) { return 1; }
    auto parent = scheduler.FrontSendTask();
    if (!parent || parent->io.size() != 1 || !scheduler.TryRetireHead(parent)) { return 2; }

    GroupId group{};
    SlotKey slot{};
    if (!buffers.AllocateSGEGroup(0, group).ok() ||
        buffers.AllocateSGEBuffer(group, {&slot, 1}).allocated != 1) {
        return 3;
    }
    const PathId path{7, 2};
    const auto* io = parent->io.data();
    SubBatch batch{};
    batch.request = {10, Command::Load, {}};
    batch.io = {&io, 1};
    batch.realIoNum = 1;
    auto context = std::make_shared<SubBatchContext>();
    context->slices.push_back({parent.get(), 0, 0, 0, 1});
    context->results.resize(1);
    if (!buffers.Encode(group, slot, batch, path).ok() || !responses.Start(1).ok() ||
        !responses.Bind(slot, context).ok()) {
        return 4;
    }
    bool signaled{};
    if (!connections.ConsumeQPInflight(path, 1, signaled).ok() ||
        !nodes.AddNodeWQE(10, group, 1).ok()) {
        return 5;
    }
    SealedGroup sealed;
    if (!buffers.SealSGEGroup(group, sealed).ok()) { return 6; }
    nodes.GroupSealed(0, group);
    responses.NotifySend(slot.wrGroupId);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!context->completed && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    if (!responses.Stop().ok() || !context->completed ||
        context->results[0].code != StatusCode::IO_ERROR) {
        return 7;
    }
    // A second debit must fail for each of the three resources.
    if (connections.ReleaseQPInflight(path, 1).ok() || buffers.ReleaseInflightWQE(1).ok() ||
        nodes.ReduceNodeWQE(10, 1).ok()) {
        return 8;
    }

    // Command settlement must leave the Task registered for completion.
    std::vector<TaskRef> pending;
    scheduler.GetTasksForCompletion(pending);
    if (pending.size() != 1 || pending.front() != parent) { return 9; }
    const SubTaskRef child{parent, 0};
    completion.Backfill(child, {context, 0});
    completion.Complete(child);
    scheduler.GetTasksForCompletion(pending);
    if (parent->result.entryStatus[0].code != StatusCode::IO_ERROR || !pending.empty()) {
        return 10;
    }
    return scheduler.Stop().ok() && buffers.Shutdown().ok() ? 0 : 11;
}
