// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <thread>
#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "test_check.h"
#include "transport/worker_impl.h"
#include "transport/write_rsp_looper.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

struct Fixture {
    test::Provider provider;
    Transport transport;
    ConnectionManager cm{transport};
    BufferManager buffers;
    Scheduler scheduler{cm, transport};
    IoLimits limits{};
    InflightNodes nodes;
    WriteRspLooper responses{cm, buffers, nodes, provider};
    WorkerQueues queues;
    WorkerImpl worker{0, queues, nodes, scheduler, Sender(), 1s};

    Fixture()
    {
        nodes.partitions.resize(1);
        nodes.limit = 1;
    }

    std::unique_ptr<SendPipeline> Sender()
    {
        return std::make_unique<SendPipeline>(0, limits, cm, buffers, responses, provider, nodes);
    }

    NodeQueue& Enqueue(const TaskRef& task)
    {
        const auto id = task->subTasks.front().nodeId;
        auto& queue = queues.nodes[id];
        if (!queue) { queue = std::make_shared<NodeQueue>(id); }
        queue->subTaskQueue.push_back({task, 0});
        return *queue;
    }
};

TaskRef MakeTask(TaskId id, NodeId node, Command command, std::initializer_list<KvnsId> namespaces)
{
    auto task = std::make_shared<Task>();
    task->taskId = id;
    task->command = command;
    task->subTasks = std::vector<SubTask>(1);
    task->subTasks[0].nodeId = node;
    for (auto kvns : namespaces) {
        task->subTasks[0].originalIndices.push_back(task->io.size());
        task->io.emplace_back().kvns = kvns;
    }
    return task;
}

void CheckBatchBoundaries()
{
    Fixture f;
    auto first = MakeTask(1, 10, Command::Exist, {8, 9, 9});
    auto second = MakeTask(2, 10, Command::Exist, {9});
    second->queryMode = QueryMode::REVERSED;
    auto exact = MakeTask(3, 10, Command::Exist, {9});
    exact->queryMode = QueryMode::EXACT;
    auto load = MakeTask(4, 10, Command::Load, {9});
    auto& queue = f.Enqueue(first);
    // A later head alone cannot authorize sending an unrelated queue front.
    f.worker.curTask = second;
    f.worker.Visit(queue);
    REQUIRE(!first->subTasks[0].cursor && !f.nodes.count);
    f.worker.curTask = first;
    f.Enqueue(second);
    f.Enqueue(exact);
    f.Enqueue(load);
    BatchRef context;
    auto batch = f.worker.TakeBatch(queue, 8, context);
    REQUIRE(batch.kvns == 8 && batch.realIoNum == 1 && first->subTasks[0].cursor == 1);
    batch = f.worker.TakeBatch(queue, 8, context);
    REQUIRE(batch.kvns == 9 && batch.realIoNum == 4 && context->results.size() == 4);
    auto& left = first->subTasks[0].sliceRefs;
    const auto& right = second->subTasks[0].sliceRefs;
    REQUIRE(left.size() == 2 && right.size() == 1 && context->slices.size() == 3);
    REQUIRE(left[1].batch == context && left[1].sliceIndex == 0);
    REQUIRE(right[0].batch == context && right[0].sliceIndex == 1);
    const auto& suffix = context->slices[left[1].sliceIndex];
    const auto& prefix = context->slices[right[0].sliceIndex];
    REQUIRE(suffix.task == first.get() && suffix.subTaskIndex == 0 && suffix.batchStart == 0);
    REQUIRE(suffix.subTaskStart == 1 && suffix.count == 2);
    REQUIRE(prefix.task == second.get() && prefix.subTaskIndex == 0 && prefix.batchStart == 2);
    REQUIRE(prefix.subTaskStart == 0 && prefix.count == 1);
    REQUIRE(batch.io.data[0] == &first->io[1] && batch.io.data[1] == &first->io[2]);
    REQUIRE(batch.io.data[2] == &second->io[0] && batch.io.data[3] == &exact->io[0]);
    REQUIRE(context->slices[2].task == exact.get() && context->slices[2].batchStart == 3);
    // Completion can compact the first child's references before a BUSY retry.
    // The command still owns all three slices in their original packing order.
    std::weak_ptr<SubBatchContext> previous = left[0].batch;
    left[0].batch->completed = true;
    left.erase(left.begin());
    REQUIRE(previous.expired() && left[0].batch == context);
    WorkerImpl::BusyRetry retry{10, context, {}};
    REQUIRE(retry.Resolve());
    REQUIRE(retry.command == Command::Exist);
    REQUIRE(retry.io.size() == 4 && retry.io[0] == &first->io[1] && retry.io[3] == &exact->io[0]);
    REQUIRE(retry.io[1] == &first->io[2] && retry.io[2] == &second->io[0]);
    // The next Task has already left this queue through cross-Task packing.
    f.worker.curTask = second;
    std::size_t covered{};
    REQUIRE(f.worker.FinishedRound(covered) && covered == 1);
    REQUIRE(queue.subTaskQueue.front().owner == load && !load->subTasks[0].cursor);
}

void CheckErrorPriorityAndProbes()
{
    Fixture f;
    auto old = MakeTask(1, 11, Command::Load, {1, 1});
    auto probe = MakeTask(2, 12, Command::KeepAlive, {});
    probe->subTasks[0].keepAliveTarget = PathId{7, 2};
    auto& queue = f.Enqueue(old);
    auto& probeQueue = f.Enqueue(probe);
    auto& worker = f.worker;
    const auto firstError = std::chrono::steady_clock::now() - 2s;
    worker.MarkError(1, 11, firstError);
    worker.MarkError(1, 11);
    REQUIRE(worker.errorTasks.at(1).timestamp == firstError);
    REQUIRE(!worker.errorTasks.at(1).IsTimeout(firstError + 1s, 1s));
    worker.BeginRound();
    REQUIRE(worker.curNodeList == std::vector<NodeId>({11, 12}));
    worker.Visit(queue);
    REQUIRE(old->subTasks[0].sendFailure == StatusCode::TIMEOUT);
    REQUIRE(old->subTasks[0].cursor == 2 && queue.subTaskQueue.empty());
    // A probe with no path is discarded without entering the business error queue.
    worker.Visit(probeQueue);
    REQUIRE(probeQueue.subTaskQueue.empty() && worker.errorTasks.empty());
    REQUIRE(probe->subTasks[0].sendFailure == StatusCode::OK);
    f.Enqueue(probe);
    BatchRef context;
    auto batch = worker.TakeBatch(probeQueue, 1, context);
    REQUIRE(!context && batch.realIoNum == 1 && !batch.io.size);
    REQUIRE(batch.request.keepAliveTarget && batch.request.keepAliveTarget->connId == 7 &&
            batch.request.keepAliveTarget->qpId == 2);
}

void CheckRescanAfterPathLoss()
{
    Fixture f;
    auto task = MakeTask(1, 10, Command::Load, {1});
    auto& queue = f.Enqueue(task);
    queue.active = false;
    auto& worker = f.worker;
    worker.curTask = task;
    bool seal{};
    REQUIRE(f.nodes.Allocate(10, 0, false, seal).ok());
    REQUIRE(f.nodes.AddNodeWQE(10, 0, 1).ok());
    worker.Visit(queue);
    std::size_t covered{};
    REQUIRE(worker.HasAdmittedRescan() && !worker.FinishedRound(covered));
    worker.Rescan();
    REQUIRE(worker.NeedsRescan(1, 10) && !worker.IsError(1, 10));
    REQUIRE(f.nodes.ReduceNodeWQE(10, 1).ok());
    worker.Rescan();
    REQUIRE(!worker.NeedsRescan(1, 10) && worker.IsError(1, 10));
    REQUIRE(worker.FinishedRound(covered) && covered == 1);
    // The Node recovers before expiry. Submission can now reach the rejecting pipeline.
    queue.active = true;
    worker.Visit(queue);
    REQUIRE(worker.errorTasks.empty() && queue.subTaskQueue.empty());
    REQUIRE(task->subTasks[0].sliceRefs.size() == 1 && !f.nodes.count);
}

void CheckBusyRecovery()
{
    Fixture f;
    auto task = MakeTask(1, 10, Command::Store, {9, 9});
    auto& queue = f.Enqueue(task);
    BatchRef batch;
    f.worker.TakeBatch(queue, 2, batch);
    WorkerImpl::BusyRetry retry{10, batch, {}};
    REQUIRE(retry.Resolve());
    // An inactive destination behaves like the initial send. Backpressure
    // from a pending command alone does not start the no-path timer.
    queue.active = false;
    bool seal{};
    REQUIRE(f.nodes.Allocate(10, 0, true, seal).ok());
    REQUIRE(f.nodes.AddNodeWQE(10, 0, 1).ok());
    REQUIRE(f.worker.Retry(retry).code == StatusCode::IN_PROGRESS && !retry.unavailableSince);
    REQUIRE(f.nodes.ReduceNodeWQE(10, 1).ok());
    REQUIRE(f.worker.Retry(retry).code == StatusCode::IN_PROGRESS && retry.unavailableSince);
    retry.unavailableSince = std::chrono::steady_clock::now() - 2s;
    REQUIRE(f.worker.Retry(retry).code == StatusCode::TIMEOUT);
    // A pre-bind submission failure releases admission without touching the cursor.
    queue.active = true;
    f.worker.retries.push_back({10, batch, {}});
    f.worker.ProcessRetries();
    REQUIRE(batch->completed && f.worker.retries.empty() && !f.nodes.count);
    REQUIRE(task->subTasks[0].cursor == 2 && task->subTasks[0].sliceRefs.size() == 1);
    for (auto& result : batch->results) { REQUIRE(result.code == StatusCode::IO_ERROR); }
}

void CheckWorkerLoop()
{
    Fixture f;
    f.limits.batchIo = 1;
    Worker worker(0, f.queues, f.nodes, f.scheduler, f.Sender(), 1s);
    REQUIRE(f.scheduler.Start({}).ok());
    auto head = f.scheduler.FrontSendTask();
    REQUIRE(head);
    head->io.resize(2);
    head->subTasks[0].originalIndices.push_back(1);
    auto& queue = f.Enqueue(head);
    std::thread thread(&Worker::WorkerLooper, &worker);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (f.scheduler.FrontSendTask()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    {
        std::lock_guard guard(f.queues.lock);
        f.queues.stopping = true;
        f.queues.wake.notify_one();
    }
    thread.join();
    REQUIRE(queue.subTaskQueue.empty() && !f.nodes.count);
    const auto& child = head->subTasks[0];
    REQUIRE(child.cursor == 2 && child.sliceRefs.size() == 2);
    for (const auto& ref : child.sliceRefs) {
        REQUIRE(ref.batch && ref.batch->completed && ref.batch->slices.size() == 1);
        REQUIRE(ref.sliceIndex == 0);
        const auto& slice = ref.batch->slices[ref.sliceIndex];
        REQUIRE(slice.task == head.get() && slice.subTaskIndex == 0 && slice.count == 1);
        REQUIRE(ref.batch->results[0].code == StatusCode::IO_ERROR);
    }
    REQUIRE(f.scheduler.Stop().ok());
}

}  // namespace

int main()
{
    REQUIRE(WorkerImpl::ShouldBlockForNode(true, 8, 32, 2));
    REQUIRE(!WorkerImpl::ShouldBlockForNode(true, 9, 32, 2));
    REQUIRE(WorkerImpl::ShouldBlockForNode(false, 9, 32, 2));
    REQUIRE(WorkerImpl::ShouldBlockForNode(true, 9, -1, 2));
    CheckBatchBoundaries();
    CheckErrorPriorityAndProbes();
    CheckRescanAfterPathLoss();
    CheckBusyRecovery();
    CheckWorkerLoop();
}
