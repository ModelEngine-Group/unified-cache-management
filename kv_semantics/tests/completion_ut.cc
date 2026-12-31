// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "test_check.h"
#include "transport/completion_looper.h"
#include "transport/inflight_nodes.h"
#include "transport/write_rsp_looper_impl.h"

using namespace kvclient;

namespace {

struct TimeoutProvider final : test::Provider {
    std::size_t requests{};
    Status RequestQPError(PathId path) override
    {
        REQUIRE(path.connId == 7 && path.qpId == 2);
        ++requests;
        return Status::OK();
    }
};

void CheckScannerBindings()
{
    test::Provider provider;
    Transport transport;
    ConnectionManager cm(transport);
    BufferManager buffers;
    InflightNodes nodes{};
    WriteRspLooper responses(cm, buffers, nodes, provider);
    REQUIRE(responses.Start(1).code == StatusCode::INVALID_ARGUMENT);
    IoLimits limits{};
    limits.sgesPerGroup = 33;
    REQUIRE(buffers.Init(limits, provider).ok());
    REQUIRE(responses.Start(0).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(responses.Start(2).ok());
    REQUIRE(responses.Start(1).code == StatusCode::RESOURCE_BUSY);
    auto first = std::make_shared<SubBatchContext>();
    REQUIRE(responses.Bind({0, 0}, nullptr).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(responses.Bind({kResponseRatio, 0}, first).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(responses.Bind({0, 33}, first).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(!first->response);
    REQUIRE(responses.Bind({0, 32}, std::make_shared<SubBatchContext>()).ok());
    REQUIRE(responses.Bind({1, 0}, std::make_shared<SubBatchContext>()).ok());
    REQUIRE(responses.Bind({kResponseRatio - 1, 32}, std::make_shared<SubBatchContext>()).ok());
    REQUIRE(responses.Bind({1, 2}, first).ok());
    REQUIRE(first->response && first->response->wrGroupId == 1 && first->response->slotId == 2);
    REQUIRE(responses.Bind({1, 3}, first).code == StatusCode::INVALID_ARGUMENT);
    auto other = std::make_shared<SubBatchContext>();
    REQUIRE(responses.Bind({1, 2}, other).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(!other->response);
    std::weak_ptr<SubBatchContext> bound = first;
    first.reset();
    responses.NotifySend(1);
    REQUIRE(!bound.expired());
    REQUIRE(responses.Stop().ok() && bound.expired());
    REQUIRE(responses.Start(1).ok() && responses.Bind({1, 2}, other).ok());
    REQUIRE(responses.Stop().ok() && !other->completed);
    REQUIRE(buffers.Shutdown().ok());
}

void CheckTimeoutAndProbeSettlement()
{
    TimeoutProvider provider;
    Transport transport;
    ConnectionManager cm(transport);
    BufferManager buffers;
    REQUIRE(buffers.Init({}, provider).ok());
    InflightNodes nodes{};
    nodes.partitions.resize(1);
    bool seal{};
    REQUIRE(nodes.Allocate(10, 0, false, seal).ok());
    WriteRspLooperImpl scanner{cm, buffers, nodes, provider, {}, {}, {}, {}};
    const auto& layout = buffers.Layout();
    scanner.bindings.resize(layout.wrGroupCount * layout.sgesPerGroup);
    const PathId path{7, 2};
    GroupId group{};
    SlotKey key{};
    REQUIRE(buffers.AllocateSGEGroup(0, group).ok());
    REQUIRE(buffers.AllocateSGEBuffer(group, {&key, 1}).allocated == 1);
    SubBatch batch{};
    batch.request = {10, Command::KeepAlive, path};
    batch.realIoNum = 1;
    REQUIRE(buffers.Encode(group, key, batch, path).ok());
    bool signaled{};
    REQUIRE(cm.ConsumeQPInflight(path, 1, signaled).ok());
    REQUIRE(nodes.AddNodeWQE(10, group, 1).ok());
    SealedGroup sealed;
    REQUIRE(buffers.SealSGEGroup(group, sealed).ok());
    nodes.GroupSealed(0, group);

    // Requesting an error drains the QP once, without settling the probe.
    REQUIRE(scanner.RequestTimeout({6, 2}).code == StatusCode::NOT_FOUND);
    REQUIRE(scanner.RequestTimeout(path).ok() && scanner.RequestTimeout(path).ok());
    ChannelState state{};
    REQUIRE(provider.requests == 1);
    REQUIRE(cm.GetQPState(path, state).ok() && state == ChannelState::Draining);
    REQUIRE(buffers.ReleaseWRGroup(key.wrGroupId).code == StatusCode::RESOURCE_BUSY);

    ResponseView view;
    std::int64_t cursor = -1;
    REQUIRE(buffers.NextWRGroup(0, 1, cursor, view));
    REQUIRE(!scanner.bindings[key.wrGroupId * layout.sgesPerGroup + key.slotId]);
    REQUIRE(!view.IsProcessed(key.slotId));
    REQUIRE(scanner.Settle(view, key.slotId).ok());
    REQUIRE(!nodes.Get(10));
    REQUIRE(view.IsProcessed(key.slotId) && view.ResponseCount() == 1);
    REQUIRE(buffers.ReleaseWRGroup(key.wrGroupId).ok());
    REQUIRE(buffers.Shutdown().ok());
}

template <class Done>
void ScanUntil(CompletionLooper& loop, Done done)
{
    loop.stopping = false;
    std::thread thread(&CompletionLooper::Run, &loop);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!done()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    loop.stopping = true;
    loop.signal.Notify();
    thread.join();
}

void CheckOutOfOrderCompletion()
{
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    CompletionLooper loop(scheduler);
    REQUIRE(scheduler.Start({}).ok());
    auto task = scheduler.FrontSendTask();
    REQUIRE(task && scheduler.TryRetireHead(task));
    task->command = Command::Exist;
    task->io.resize(3);
    auto& result = task->result;
    result.entryStatus.assign(3, {StatusCode::IN_PROGRESS, {}});
    auto& query = result.queryResult.emplace();
    query.exists.resize(3);
    query.valueSizes.resize(3);
    auto late = std::make_shared<SubBatchContext>();
    auto early = std::make_shared<SubBatchContext>();
    late->results = {
        {StatusCode::OK, true, 100}
    };
    early->results = {
        {StatusCode::OK,       true, 999},
        {StatusCode::OK,       true, 200},
        {StatusCode::IO_ERROR, {},   {} }
    };
    auto& child = task->subTasks[0];
    child.originalIndices = {2, 0, 1};
    child.cursor = 3;
    // The first contributor may be gone by the time this Task is backfilled.
    // Keep no strong reference from the batch to that Task.
    auto other = std::make_shared<Task>();
    std::weak_ptr<Task> owner = other;
    late->slices = {
        {task.get(), 0, 0, 0, 1}
    };
    early->slices = {
        {other.get(), 0, 0, 0, 1},
        {task.get(),  0, 1, 1, 2}
    };
    child.sliceRefs = {
        {late,  0},
        {early, 1}
    };
    early->completed = true;
    other.reset();
    REQUIRE(owner.expired());

    // Observe reference removal under the progress lock. Read backfilled data only after joining.
    ScanUntil(loop, [&] {
        std::lock_guard guard(child.progressLock);
        return child.sliceRefs.size() == 1;
    });
    REQUIRE(child.sliceRefs[0].batch == late && !child.completionReported);
    REQUIRE(result.entryStatus[2].code == StatusCode::IN_PROGRESS);
    REQUIRE(result.entryStatus[0].ok() && query.exists[0] && query.valueSizes[0] == 200);
    REQUIRE(result.entryStatus[1].code == StatusCode::IO_ERROR && !query.exists[1]);

    late->completed = true;
    std::vector<TaskRef> pending;
    ScanUntil(loop, [&] {
        scheduler.GetTasksForCompletion(pending);
        return pending.empty();
    });
    REQUIRE(child.sliceRefs.empty() && child.completionReported);
    REQUIRE(result.entryStatus[2].ok() && query.exists[2] && query.valueSizes[2] == 100);
    REQUIRE(scheduler.Stop().ok());
}

void CheckFailedTailOverridesEarlierReply()
{
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    CompletionLooper loop(scheduler);
    auto task = std::make_shared<Task>();
    task->command = Command::Exist;
    task->io.resize(3);
    task->subTasks = std::vector<SubTask>(2);
    task->subTasks[0].nodeId = 10;
    task->subTasks[0].originalIndices = {2, 0};
    task->subTasks[1].nodeId = 11;
    task->subTasks[1].originalIndices = {1};
    task->result.entryStatus.assign(3, Status::OK());
    auto& query = task->result.queryResult.emplace();
    query.exists = {0, 1, 0};
    query.valueSizes = {0, 64, 0};
    auto& child = task->subTasks[0];
    child.cursor = 2;
    child.sendFailure = StatusCode::TIMEOUT;
    auto prefix = std::make_shared<SubBatchContext>();
    prefix->results = {
        {StatusCode::OK, true, 32}
    };
    prefix->slices.push_back({task.get(), 0, 0, 0, 1});
    prefix->completed = true;
    loop.Backfill({task, 0}, {prefix, 0});
    REQUIRE(query.exists[2] && query.valueSizes[2] == 32);
    loop.Complete({task, 0});
    for (auto index : child.originalIndices) {
        REQUIRE(task->result.entryStatus[index].code == StatusCode::TIMEOUT);
        REQUIRE(!query.exists[index] && !query.valueSizes[index]);
    }
    REQUIRE(task->result.entryStatus[1].ok() && query.exists[1] && query.valueSizes[1] == 64);
}

}  // namespace

int main()
{
    CheckScannerBindings();
    CheckTimeoutAndProbeSettlement();
    CheckOutOfOrderCompletion();
    CheckFailedTailOverridesEarlierReply();
}
