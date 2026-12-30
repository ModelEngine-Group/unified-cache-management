// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <future>
#include <limits>
#include "kvclient/buffer_manager.h"
#include "kvclient/scheduler.h"
#include "stubs/provider.h"
#include "test_check.h"
#include "transport/transport_impl.h"

using namespace kvclient;

namespace {

void CheckLifecycleAndAdmission()
{
    test::Provider provider;
    BufferManager buffers;
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    const auto start = [&](const IoLimits& config) {
        return transport.Start(config, scheduler, cm, buffers, provider).code;
    };
    IoLimits limits{};
    REQUIRE(start(limits) == StatusCode::INVALID_ARGUMENT);  // No Worker rings yet.
    REQUIRE(buffers.Init(limits, provider).ok());
    for (auto field : {&IoLimits::sendCores, &IoLimits::workersPerCore, &IoLimits::responseCores,
                       &IoLimits::batchIo, &IoLimits::maxInflightWqe}) {
        auto invalid = limits;
        invalid.*field = 0;
        REQUIRE(start(invalid) == StatusCode::INVALID_ARGUMENT);
    }
    for (auto count : {0, -2}) {
        auto invalid = limits;
        invalid.maxInflightNode = count;
        REQUIRE(start(invalid) == StatusCode::INVALID_ARGUMENT);
    }
    auto overflow = limits;
    overflow.sendCores = std::numeric_limits<std::size_t>::max();
    overflow.workersPerCore = 2;
    REQUIRE(start(overflow) == StatusCode::INVALID_ARGUMENT);

    auto task = std::make_shared<Task>();
    task->command = Command::Load;
    task->io.resize(1);
    task->subTasks = std::vector<SubTask>(1);
    task->subTasks[0].nodeId = 10;
    task->subTasks[0].originalIndices = {0};
    REQUIRE(transport.AddSubTasks(task).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(start(limits) == StatusCode::OK);
    REQUIRE(start(limits) == StatusCode::RESOURCE_BUSY);
    REQUIRE(transport.NotifyViewUpdate(nullptr).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(transport.AddSubTasks(nullptr).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(transport.AddSubTasks(std::make_shared<Task>()).code == StatusCode::INVALID_ARGUMENT);

    auto& child = task->subTasks.front();
    child.cursor = 1;
    REQUIRE(transport.AddSubTasks(task).code == StatusCode::INVALID_ARGUMENT);
    child.cursor = 0;
    child.keepAliveTarget = PathId{7, 2};
    REQUIRE(transport.AddSubTasks(task).code == StatusCode::INVALID_ARGUMENT);
    child.keepAliveTarget.reset();
    child.originalIndices.clear();
    REQUIRE(transport.AddSubTasks(task).code == StatusCode::INVALID_ARGUMENT);
    task->command = Command::KeepAlive;
    task->io.clear();
    REQUIRE(transport.AddSubTasks(task).code == StatusCode::INVALID_ARGUMENT);
    child.keepAliveTarget = PathId{7, 2};
    REQUIRE(transport.AddSubTasks(task).ok());

    // An idle queue may be removed, while an older queued probe still pins its own Node.
    auto next = std::make_shared<Snapshot>();
    next->view.nodeViews[11].nodeId = 11;
    next->view.nodeViews[11].state = NodeState::Up;
    REQUIRE(transport.NotifyViewUpdate(next).ok());
    std::weak_ptr<Snapshot> previous = next;
    next.reset();
    REQUIRE(previous.expired());  // Transport keeps only the queue state.

    // Retiring the Node must leave a queued probe alive until its queue is released.
    std::weak_ptr<Task> pending = task;
    task.reset();
    REQUIRE(transport.NotifyViewUpdate(std::make_shared<Snapshot>()).ok());
    REQUIRE(!pending.expired());
    REQUIRE(transport.Stop().ok() && pending.expired());
    REQUIRE(transport.Stop().ok());
    limits.maxInflightNode = -1;
    REQUIRE(start(limits) == StatusCode::OK);
    REQUIRE(transport.Stop().ok());
    REQUIRE(buffers.Shutdown().ok());
}

void CheckGroupAndNodeCredits()
{
    InflightNodes nodes{};
    nodes.partitions.resize(2);
    nodes.available.resize(2);
    nodes.limit = 2;
    std::vector<NodeId> notified;
    nodes.onWqeReturned = [&](NodeId id) {
        // The callback must observe the updated count or the retired Node.
        auto remaining = nodes.Get(id);
        if (remaining) { REQUIRE(remaining->WqeNum() < 2); }
        notified.push_back(id);
    };
    REQUIRE(nodes.AddNodeWQE(10, 0, 1).code == StatusCode::NOT_FOUND);
    REQUIRE(nodes.ReduceNodeWQE(10, 1).code == StatusCode::NOT_FOUND);
    bool seal{};
    for (NodeId id : {0, 1}) {
        REQUIRE(nodes.Allocate(id, id, false, seal).ok() && !seal);
        REQUIRE(nodes.AddNodeWQE(id, 7, 2).ok());
    }
    REQUIRE(nodes.count == 2);
    REQUIRE(nodes.Allocate(2, 0, false, seal).code == StatusCode::RESOURCE_BUSY && !seal);
    REQUIRE(nodes.Allocate(2, 0, true, seal).code == StatusCode::RESOURCE_BUSY && seal);
    nodes.GroupSealed(0, 8);
    REQUIRE(nodes.Get(0)->sgeGroupId == 7);
    nodes.GroupSealed(0, 7);
    REQUIRE(!nodes.Get(0)->sgeGroupId && nodes.Get(1)->sgeGroupId == 7);
    REQUIRE(nodes.AddNodeWQE(0, 7, 0).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(nodes.AddNodeWQE(0, 7, std::numeric_limits<std::size_t>::max()).code ==
            StatusCode::INVALID_ARGUMENT);
    REQUIRE(nodes.ReduceNodeWQE(0, 0).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(notified.empty());
    REQUIRE(nodes.ReduceNodeWQE(0, 1).ok() && nodes.Get(0)->WqeNum() == 1);
    REQUIRE(notified.size() == 1 && notified[0] == 0);
    REQUIRE(nodes.Release(0).code == StatusCode::RESOURCE_BUSY);
    // Reacquiring an existing entry pins it until the Worker commits or abandons its next IO.
    REQUIRE(nodes.Allocate(0, 0, false, seal).ok() && nodes.count == 2);
    REQUIRE(nodes.ReduceNodeWQE(0, 1).ok() && nodes.Get(0));
    REQUIRE(nodes.Release(0).ok() && !nodes.Get(0));
    REQUIRE(nodes.Release(0).ok() && nodes.count == 1);
    REQUIRE(nodes.Allocate(2, 0, false, seal).ok() && !seal);
    REQUIRE(nodes.Release(2).ok());
    nodes.GroupSealed(1, 7);
    REQUIRE(nodes.ReduceNodeWQE(1, 2).ok());
    REQUIRE((notified == std::vector<NodeId>{0, 0, 1}));
    nodes.WaitDrained();
    REQUIRE(!nodes.count);
}

void CheckNodeFastPath()
{
    InflightNodes nodes{};
    nodes.partitions.resize(2);
    nodes.available.resize(2);
    nodes.limit = 2;
    // Neither partition may need the FIFO lock to publish, reuse or settle a Node
    // if no Worker is queued. Keep the lock held until both producers finish.
    std::unique_lock guard(nodes.waitLock);
    auto run = [&](WorkerId worker) {
        for (NodeId id = worker; id < 2048; id += 2) {
            bool seal{};
            REQUIRE(nodes.Allocate(id, worker, false, seal).ok() && !seal);
            REQUIRE(nodes.AddNodeWQE(id, 0, 2).ok());
            nodes.GroupSealed(worker, 0);
            REQUIRE(nodes.ReduceNodeWQE(id, 1).ok());
            REQUIRE(nodes.Allocate(id, worker, false, seal).ok());
            REQUIRE(nodes.ReduceNodeWQE(id, 1).ok() && nodes.Get(id));
            REQUIRE(nodes.Release(id).ok() && !nodes.Get(id));
        }
        REQUIRE(nodes.Occupied(worker) == 0 && nodes.partitions[worker].storage.size() == 1);
    };
    auto first = std::async(std::launch::async, run, 0);
    auto second = std::async(std::launch::async, run, 1);
    for (auto* work : {&first, &second}) {
        REQUIRE(work->wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        work->get();
    }
    REQUIRE(!nodes.count);
}

void CheckLastResponseRace()
{
    InflightNodes nodes{};
    nodes.partitions.resize(1);
    nodes.available.resize(1);
    nodes.limit = 1;
    constexpr unsigned rounds = 2000;
    std::atomic<unsigned> issued{}, settled{};
    auto scan = [&] {
        for (unsigned i = 1; i <= rounds; ++i) {
            while (issued < i) { std::this_thread::yield(); }
            REQUIRE(nodes.ReduceNodeWQE(i, 1).ok());
            ++settled;
        }
    };
    std::thread first(scan), second(scan);
    for (unsigned i = 1; i <= rounds; ++i) {
        bool seal{};
        REQUIRE(nodes.Allocate(i, 0, true, seal).ok());
        REQUIRE(nodes.AddNodeWQE(i, 0, 2).ok());
        nodes.GroupSealed(0, 0);
        issued = i;
        // Either pin before the last return or claim the returned credit again.
        REQUIRE(nodes.Allocate(i, 0, true, seal).ok());
        REQUIRE(nodes.AddNodeWQE(i, 1, 1).ok());
        while (settled < i * 2) { std::this_thread::yield(); }
        auto node = nodes.Get(i);
        REQUIRE(node && node->WqeNum() == 1 && node->sgeGroupId == 1);
        REQUIRE(nodes.count == 1 && nodes.Occupied(0) == 1);
        nodes.GroupSealed(0, 1);
        REQUIRE(nodes.ReduceNodeWQE(i, 1).ok() && !nodes.count);
    }
    first.join();
    second.join();
}

void CheckTraversal()
{
    TransportImpl owner;
    owner.InitWorkerQueues(3);
    auto& queues = owner.subTaskQueueList;
    auto task = std::make_shared<Task>();
    task->taskId = 7;
    task->subTasks = std::vector<SubTask>(3);
    task->subTasks[0].nodeId = 3;
    task->subTasks[0].originalIndices = {0};
    task->subTasks[1].nodeId = 6;
    task->subTasks[1].originalIndices = {1};
    task->subTasks[2].nodeId = 1;
    task->subTasks[2].originalIndices = {2};
    // Two children on Worker 0, one on Worker 1. No acknowledgement from Worker 2.
    REQUIRE(!queues[0].Traversed(0, task, 2));
    REQUIRE(!queues[0].Traversed(0, task, 2));
    REQUIRE(queues[1].Traversed(1, task, 1));
    REQUIRE(!owner.coveredSubTasks && task.use_count() == 1);

    auto next = std::make_shared<Task>();
    next->taskId = 8;
    next->subTasks = std::vector<SubTask>(2);
    next->subTasks[0].nodeId = 2;
    next->subTasks[0].originalIndices = {0};
    next->subTasks[1].nodeId = 3;
    next->subTasks[1].originalIndices = {1};
    REQUIRE(!queues[0].Traversed(0, next, 1));
    REQUIRE(!queues[2].Traversed(2, task, 0));  // Late idle Worker from the previous head.
    REQUIRE(!owner.traversed[2] && owner.coveredSubTasks == 1);
    REQUIRE(queues[2].Traversed(2, next, 1));
    REQUIRE(next.use_count() == 1);

    // A subsequent Task can finish traversal using a single partition.
    auto single = std::make_shared<Task>();
    single->taskId = 9;
    single->subTasks = std::vector<SubTask>(2);
    for (std::size_t i = 0; i < single->subTasks.size(); ++i) {
        single->subTasks[i].nodeId = task->subTasks[i].nodeId;
        single->subTasks[i].originalIndices = task->subTasks[i].originalIndices;
    }
    REQUIRE(queues[0].Traversed(0, single, 2));
    REQUIRE(single.use_count() == 1 && task.use_count() == 1);
    queues[0].WakeWorkers();
    for (const auto& queue : queues) { REQUIRE(queue.changed); }
}

}  // namespace

int main()
{
    CheckLifecycleAndAdmission();
    CheckGroupAndNodeCredits();
    CheckNodeFastPath();
    CheckLastResponseRace();
    CheckTraversal();
}
