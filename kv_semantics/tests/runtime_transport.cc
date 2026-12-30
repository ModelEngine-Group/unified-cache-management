// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <future>
#include "key_resolver.h"
#include "kvclient/router.h"
#include "runtime_test.h"
#include "transport/send_pipeline_impl.h"
#include "transport/transport_impl.h"
#include "transport/worker_impl.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

void Prepare(InflightNodes& nodes, std::size_t workers, std::int32_t limit)
{
    nodes.limit = limit;
    nodes.partitions.resize(workers);
    nodes.available.resize(workers);
}

void WaitForQueue(InflightNodes& nodes, std::size_t expected)
{
    auto until = std::chrono::steady_clock::now() + 5s;
    for (;;) {
        {
            std::lock_guard<std::mutex> lock(nodes.waitLock);
            if (nodes.waiters.size() == expected) { return; }
        }
        REQUIRE(std::chrono::steady_clock::now() < until);
        std::this_thread::yield();
    }
}

void CheckNodeAdmission()
{
    InflightNodes nodes;
    Prepare(nodes, 2, 32);
    bool seal{};
    for (NodeId id = 0; id < 32; ++id) {
        REQUIRE(nodes.Allocate(id, id % 2, true, seal).ok());
        REQUIRE(nodes.AddNodeWQE(id, id % 2, 1).ok());
    }
    REQUIRE(nodes.Occupied(0) == 16 && nodes.Occupied(1) == 16);
    REQUIRE(nodes.Allocate(32, 1, true, seal).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(nodes.Allocate(32, 0, false, seal).code == StatusCode::RESOURCE_BUSY && !seal);
    // All 32 credits belong to unsealed prefixes. Parking both workers would
    // leave no response to unlock the queue.
    REQUIRE(nodes.Allocate(32, 0, true, seal).code == StatusCode::RESOURCE_BUSY && seal);
    nodes.GroupSealed(0, 0);
    REQUIRE(!nodes.Get(0)->sgeGroupId && nodes.Get(1)->sgeGroupId == 1);
    std::thread waiter([&] {
        REQUIRE(nodes.Allocate(32, 0, true, seal).ok() && !seal);
        REQUIRE(nodes.Release(32).ok());
    });
    WaitForQueue(nodes, 1);
    REQUIRE(nodes.ReduceNodeWQE(0, 1).ok());
    waiter.join();
    nodes.GroupSealed(1, 1);
    for (NodeId id = 1; id < 32; ++id) { REQUIRE(nodes.ReduceNodeWQE(id, 1).ok()); }
    REQUIRE(nodes.count == 0);
}

void CheckFifo()
{
    InflightNodes nodes;
    Prepare(nodes, 3, 1);
    bool seal{};
    REQUIRE(nodes.Allocate(0, 0, true, seal).ok());
    REQUIRE(nodes.AddNodeWQE(0, 0, 1).ok());
    nodes.GroupSealed(0, 0);
    std::atomic<NodeId> next{1};
    auto visit = [&](NodeId id) {
        bool needSeal{};
        REQUIRE(nodes.Allocate(id, id, true, needSeal).ok() && !needSeal);
        REQUIRE(next++ == id);
        REQUIRE(nodes.Release(id).ok());
    };
    std::thread first(visit, 1);
    WaitForQueue(nodes, 1);
    std::thread second(visit, 2);
    WaitForQueue(nodes, 2);
    REQUIRE(nodes.ReduceNodeWQE(0, 1).ok());
    first.join();
    second.join();
    REQUIRE(nodes.count == 0 && next == 3);
}

void CheckInProgressCharge()
{
    InflightNodes nodes;
    Prepare(nodes, 1, -1);
    bool seal{};
    REQUIRE(!nodes.PinExisting(7));
    REQUIRE(nodes.Allocate(7, 0, true, seal).ok());
    const auto original = nodes.Get(7);
    REQUIRE(nodes.AddNodeWQE(7, 1, 2).ok());
    nodes.GroupSealed(0, 1);
    REQUIRE(nodes.ReduceNodeWQE(7, 3).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(nodes.Release(7).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(nodes.PinExisting(7));
    // The preceding command settles between admission and actual charging.
    REQUIRE(nodes.ReduceNodeWQE(7, 2).ok());
    REQUIRE(nodes.Get(7) == original && nodes.count == 1);
    REQUIRE(nodes.AddNodeWQE(7, 2, 1).ok());
    nodes.GroupSealed(0, 2);
    REQUIRE(nodes.ReduceNodeWQE(7, 1).ok());
    REQUIRE(nodes.ReduceNodeWQE(7, 1).code == StatusCode::NOT_FOUND);
    REQUIRE(nodes.Release(7).ok() && nodes.count == 0);
}

void CheckRound()
{
    WorkerImpl::ErrorTask error{TimePoint{}, {}};
    REQUIRE(!error.IsTimeout(TimePoint{} + 100ms, 100ms));
    REQUIRE(error.IsTimeout(TimePoint{} + 100ms + 1ns, 100ms));
    REQUIRE(WorkerImpl::ShouldBlockForNode(false, 16, 32, 2));
    REQUIRE(WorkerImpl::ShouldBlockForNode(true, 8, 32, 2));
    REQUIRE(!WorkerImpl::ShouldBlockForNode(true, 9, 32, 2));
    REQUIRE(WorkerImpl::ShouldBlockForNode(true, 16, -1, 2));
    IoLimits limits{};
    limits.sgesPerGroup = 32;
    REQUIRE(!SendPipelineImpl::IsLastSlot(30, limits));
    REQUIRE(SendPipelineImpl::IsLastSlot(31, limits));
}

void CheckPartitionTraversal()
{
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    TransportImpl impl;
    Prepare(impl.inflightNodes, 3, -1);
    impl.InitWorkerQueues(3);
    auto makeWorker = [&](WorkerId id) {
        auto& queues = impl.subTaskQueueList[id];
        return WorkerImpl(id, queues, impl.inflightNodes, scheduler, nullptr, 1s);
    };
    auto first = makeWorker(0);
    auto second = makeWorker(1);
    auto idle = makeWorker(2);
    auto task = std::make_shared<Task>();
    task->taskId = 1;
    task->command = Command::Exist;
    task->io.resize(3);
    task->subTasks = std::vector<SubTask>(3);
    task->subTasks[0].nodeId = 3;
    task->subTasks[0].originalIndices = {0};
    task->subTasks[1].nodeId = 6;
    task->subTasks[1].originalIndices = {1};
    task->subTasks[2].nodeId = 1;
    task->subTasks[2].originalIndices = {2};
    task->subTasks[0].cursor = 1;
    first.curTask = second.curTask = idle.curTask = task;
    std::size_t covered{};
    REQUIRE(!first.FinishedRound(covered));  // Node 6 still has IO.
    // While completion holds Node 1's lock, Worker 0 can pack Node 6 and report
    // its own traversal without waiting for the sibling on Worker 1.
    NodeQueue queue{6};
    queue.subTaskQueue.push_back({task, 1});
    {
        std::lock_guard guard(task->subTasks[2].progressLock);
        auto packing = std::async(std::launch::async, [&] {
            BatchRef context;
            REQUIRE(first.TakeBatch(queue, 1, context).realIoNum == 1);
            first.advanced = true;
            first.FinishRound();
        });
        REQUIRE(packing.wait_for(5s) == std::future_status::ready);
        packing.get();
    }
    REQUIRE(task->subTasks[1].cursor == 1 && task->subTasks[1].sliceRefs.size() == 1);
    const auto& ref = task->subTasks[1].sliceRefs.front();
    REQUIRE(ref.batch && ref.sliceIndex == 0 && ref.batch->slices.size() == 1);
    const auto& slice = ref.batch->slices[ref.sliceIndex];
    REQUIRE(slice.task == task.get() && slice.subTaskIndex == 1);
    WorkerImpl::BusyRetry retry{6, ref.batch, {}};
    REQUIRE(retry.Resolve() && retry.io.size() == 1 && retry.io[0] == &task->io[1]);
    REQUIRE(first.acknowledged == task && impl.coveredSubTasks == 2);
    REQUIRE(!first.FinishedRound(covered));
    REQUIRE(!second.FinishedRound(covered));
    second.MarkError(task->taskId, 1);
    REQUIRE(second.FinishedRound(covered) && covered == 1);
    REQUIRE(second.queues.Traversed(1, task, covered));
    REQUIRE(!impl.traversed[0] && !impl.traversed[1] && !impl.coveredSubTasks);

    // The idle Worker has just handled unrelated work and finishes this round late.
    idle.advanced = true;
    idle.FinishRound();
    REQUIRE(idle.acknowledged == task && !impl.traversed[2] && !impl.coveredSubTasks);
}

void CheckNamespaceBoundary()
{
    test::Client client;
    auto config = test::Config(1, "cache_group1,cache_group2");
    config.keyResolution.engine = kv::InferenceEngine::VLLM_ASCEND;
    REQUIRE(client.sdk.Init(config).ok());
    std::array<char, 4> data{
        {'a', 'b', 'c', 'd'}
    };
    const auto mr = test::Register(client.sdk, data.data(), data.size());
    const auto first = CacheKey::FromString("shared@group:1");
    const auto second = CacheKey::FromString("shared@group:2");
    const auto third = CacheKey::FromString("extra@group:2");
    const auto fourth = CacheKey::FromString("tail@group:1");
    TaskId id{};
    // One Node, one child, three contiguous namespace runs. The first two
    // keys have identical resolved bytes but must address distinct values.
    auto entries =
        std::vector<KVBuffer>{test::Slice(mr, first, 0, 1), test::Slice(mr, second, 1, 1),
                              test::Slice(mr, third, 2, 1), test::Slice(mr, fourth, 3, 1)};
    REQUIRE(client.sdk.StoreAsync("cache", entries, id).ok());
    test::Wait(client.sdk, id);
    REQUIRE(client.fake->Stats().commands == 3);
    const auto expected = data;
    data.fill(0);
    REQUIRE(client.sdk.LoadAsync("cache", entries, id).ok());
    test::Wait(client.sdk, id);
    REQUIRE(client.fake->Stats().commands == 6 && data == expected);
    REQUIRE(client.sdk.UnregisterRegions({mr}).ok());
    REQUIRE(client.sdk.Shutdown().ok());
}

void CheckRemovedNodeAdmission()
{
    FakeProvider provider;
    BufferManager buffers;
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    IoLimits limits{};
    limits.maxInflightWqe = 4;
    limits.sgesPerGroup = 32;
    limits.ioSendTimeout = 10s;
    limits.busyDuration = 10s;
    ConnectionOptions options{};
    options.keepAliveTimeout = 0ms;
    REQUIRE(buffers.Init(limits, provider).ok());
    REQUIRE(provider.Init(limits, options, buffers.Layout()).ok());
    REQUIRE(cm.Start(options, provider).ok());
    REQUIRE(transport.Start(limits, scheduler, cm, buffers, provider).ok());
    const auto snapshot = [](GlobalEpoch epoch, NodeId id) {
        auto view = std::make_shared<Snapshot>();
        view->globalEpoch = epoch;
        auto& node = view->view.nodeViews[id];
        node.nodeId = id;
        node.state = NodeState::Up;
        node.endpoints.emplace_back().ip = "127.0.0.1";
        view->view.kvnsViews[kv::HashNamespace("demo")] = {id};
        REQUIRE(Router::Build(view->view, 32, view->router).ok());
        return view;
    };
    auto first = snapshot(1, 10);
    auto next = snapshot(2, 11);
    REQUIRE(transport.NotifyViewUpdate(first).ok());
    REQUIRE(cm.NotifyViewUpdate(first).ok());
    SnapshotRef published;
    test::Until(
        [&] { return cm.GetSnapshot(kv::kInvalidEpoch, published).ok() && published == first; });
    REQUIRE(scheduler.Start(test::Config()).ok());

    // Keep CM on the old snapshot so a stale route still has a selectable path.
    auto down = snapshot(3, 10);
    down->view.nodeViews.at(10).state = NodeState::Down;
    TaskId id{};
    TaskResult result;
    auto submitDown = [&] {
        REQUIRE(transport.NotifyViewUpdate(down).ok());
        REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id, {{}, 1}).ok());
        // A following canceled Task confirms dispatch before checking retirement.
        TaskId barrier{};
        IoContext cancel;
        cancel.prerequisite = [] { return Status{StatusCode::CANCELED, {}}; };
        REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, barrier, cancel).ok());
        REQUIRE(scheduler.Wait(barrier, 5000, result).code == StatusCode::CANCELED);
        test::Until([&] { return !scheduler.FrontSendTask(); });
        REQUIRE(!scheduler.Check(id));
    };
    auto removed = [&] {
        REQUIRE(scheduler.Wait(id, 5000, result).code == StatusCode::PARTIAL_FAILED);
        REQUIRE(result.epoch == 1 && result.entryStatus.size() == 1);
        REQUIRE(result.entryStatus[0].code == StatusCode::NOT_FOUND);
    };

    // A queued error must not be revived by a delete and re-add of the same ID.
    submitDown();
    REQUIRE(transport.NotifyViewUpdate(next).ok());
    REQUIRE(transport.NotifyViewUpdate(first).ok());
    removed();
    REQUIRE(!provider.Stats().commands);

    // Down alone is recoverable. It must not act like a removal.
    submitDown();
    REQUIRE(transport.NotifyViewUpdate(first).ok());
    REQUIRE(scheduler.Wait(id, 5000, result).ok() && provider.Stats().commands == 1);

    // Removal while a BUSY is pending cancels its delayed resend.
    provider.BusyNextCommands(1);
    REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id, {{}, 1}).ok());
    test::Until([&] { return provider.Stats().commands == 2; });
    REQUIRE(transport.NotifyViewUpdate(next).ok());
    removed();

    // Dispatch after removal, before CM learns of the new membership.
    REQUIRE(cm.HasAvailableConnection({10, Command::Exist, {}}));
    REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id, {{}, 1}).ok());
    removed();
    REQUIRE(provider.Stats().commands == 2);

    REQUIRE(cm.NotifyViewUpdate(next).ok());
    test::Until([&] { return cm.GetSnapshot(2, published).ok() && published == next; });
    REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id, {{}, 1}).ok());
    removed();
    REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id, {{}, 2}).ok());
    REQUIRE(scheduler.Wait(id, 5000, result).ok());
    REQUIRE(result.epoch == 2 && provider.Stats().commands == 3);
    REQUIRE(scheduler.Stop().ok());
    cm.Quiesce();
    REQUIRE(transport.Stop().ok());
    REQUIRE(cm.Stop().ok());
    REQUIRE(provider.Shutdown().ok());
    REQUIRE(buffers.Shutdown().ok());
}

void CheckBusySplit(FakeProvider& provider, BufferManager& buffers, ConnectionManager& cm,
                    Scheduler& scheduler, IoLimits limits)
{
    InflightNodes nodes;
    Prepare(nodes, 1, 1);
    TransportImpl state;
    state.InitWorkerQueues(1);
    state.completion.reset(new CompletionLooper{scheduler});
    auto& queues = state.subTaskQueueList.front();
    auto queue = std::make_shared<NodeQueue>(0);
    queues.nodes.emplace(0, queue);
    BatchRef original;
    std::atomic<unsigned> rejected{};
    WriteRspLooper scanner(cm, buffers, nodes, provider, [&](NodeId node, const BatchRef& batch) {
        REQUIRE(!node && batch == original && !batch->completed && !nodes.Get(node));
        ++rejected;
    });
    REQUIRE(scanner.Start(1).ok());
    auto sender = [&] {
        return std::make_unique<SendPipeline>(0, limits, cm, buffers, scanner, provider, nodes);
    };
    WorkerImpl worker(0, queues, nodes, scheduler, sender(), 1s);
    auto left = std::make_shared<Task>();
    auto right = std::make_shared<Task>();
    for (const auto& task : {left, right}) {
        task->command = Command::Exist;
        task->io.resize(2);
        task->subTasks = std::vector<SubTask>(1);
        task->subTasks.front().nodeId = 0;
        task->subTasks.front().originalIndices = {1, 0};
        task->result.entryStatus.resize(2);
        queue->subTaskQueue.push_back({task, 0});
    }
    left->queryMode = QueryMode::EXACT;
    right->queryMode = QueryMode::REVERSED;
    auto batch = worker.TakeBatch(*queue, 4, original);
    REQUIRE(batch.realIoNum == 4 && queue->subTaskQueue.empty());
    REQUIRE(original->slices.size() == 2);
    REQUIRE(original->slices[0].task == left.get() && original->slices[0].batchStart == 0);
    REQUIRE(original->slices[1].task == right.get() && original->slices[1].batchStart == 2);
    provider.BusyNextCommands(2);  // The original and the first part of its retry.
    {
        SendPipeline::Selection path;
        REQUIRE(worker.pipeline->SelectConnection(batch.request, path));
        REQUIRE(worker.Admit(0).ok());
        REQUIRE(worker.pipeline->GetBatchLimit(batch.request, path) >= 4);
        REQUIRE(worker.pipeline->SubmitBatch(batch, original, path).ok());
        REQUIRE(worker.pipeline->Flush().ok());
    }
    test::Until([&] { return rejected == 1; });
    // Neither Task was registered with Scheduler. Overwrite the input scratch
    // so the Worker must rebuild the command from its slices and original indices.
    std::vector<TaskRef> pending;
    scheduler.GetTasksForCompletion(pending);
    REQUIRE(pending.empty());
    worker.inputs.assign(4, nullptr);
    limits.batchIo = 3;
    worker.pipeline = sender();
    worker.retries.push_back({0, original, {}});
    // The smaller limit cuts through the second Task. A repeated BUSY is terminal.
    for (std::size_t count : {3, 1}) {
        worker.ProcessRetries();
        REQUIRE(worker.retries.size() == 1);
        const auto& retry = worker.retries.front();
        if (count == 3) {
            REQUIRE(retry.command == Command::Exist);
            REQUIRE(retry.io.size() == 4);
            REQUIRE(retry.io[0] == &left->io[1] && retry.io[1] == &left->io[0]);
            REQUIRE(retry.io[2] == &right->io[1] && retry.io[3] == &right->io[0]);
        }
        REQUIRE(!original->completed && retry.attempt && retry.attempt->results.size() == count);
        REQUIRE(retry.attempt->slices.empty());  // Only the logical command owns the mapping.
        REQUIRE(worker.pipeline->Flush().ok());
        test::Until([&] { return retry.attempt->completed && !nodes.Get(0); });
    }
    worker.ProcessRetries();
    REQUIRE(original->completed && worker.retries.empty() && rejected == 1);
    REQUIRE(provider.Stats().commands == 3);
    for (const auto& task : {left, right}) {
        auto& child = task->subTasks.front();
        REQUIRE(child.cursor == 2 && child.sliceRefs.size() == 1);
        const auto& ref = child.sliceRefs.front();
        REQUIRE(ref.batch == original && ref.sliceIndex == (task == left ? 0u : 1u));
        state.completion->Backfill({task, 0}, ref);
    }
    REQUIRE(left->result.entryStatus[0].code == StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(left->result.entryStatus[1].code == StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(right->result.entryStatus[1].code == StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(right->result.entryStatus[0].ok());
    REQUIRE(scanner.Stop().ok());
}

void CheckStalledRescan(FakeProvider& provider, BufferManager& buffers, ConnectionManager& cm,
                        Scheduler& scheduler, IoLimits limits, bool otherSent)
{
    InflightNodes nodes;
    Prepare(nodes, 2, otherSent ? 2 : 1);
    if (otherSent) {
        // Worker 1 has a published command. Control its return independently of Worker 0.
        bool seal{};
        REQUIRE(nodes.Allocate(1, 1, true, seal).ok());
        REQUIRE(nodes.AddNodeWQE(1, 1, 1).ok());
        nodes.GroupSealed(1, 1);
    }
    WriteRspLooper scanner(cm, buffers, nodes, provider);
    REQUIRE(scanner.Start(1).ok());
    WorkerQueues queues;
    limits.batchIo = 2;
    auto sender = std::make_unique<SendPipeline>(0, limits, cm, buffers, scanner, provider, nodes);
    WorkerImpl worker(0, queues, nodes, scheduler, std::move(sender), 1s);
    const auto initialIos = provider.Stats().ios;
    auto task = std::make_shared<Task>();
    task->taskId = 1;
    task->command = Command::Exist;
    task->io.resize(5);
    task->subTasks = std::vector<SubTask>(1);
    task->subTasks[0].nodeId = 0;
    task->subTasks[0].originalIndices = {0, 1, 2, 3, 4};
    auto queue = std::make_shared<NodeQueue>(0);
    queues.nodes.emplace(0, queue);
    queue->subTaskQueue.push_back({task, 0});
    worker.curTask = task;
    worker.Visit(*queue);
    REQUIRE(task->subTasks[0].cursor == 2 && worker.HasAdmittedRescan());

    // Rescan can still pack two IOs before the only QP runs out of credit.
    auto admission = std::async(std::launch::async, [&] { return worker.Admit(2); });
    if (otherSent) {
        WaitForQueue(nodes, 1);
        // R == W. Keep the prefix open until the other Worker's response arrives.
        const auto held = nodes.Get(0);
        REQUIRE(held && held->sgeGroupId && held->WqeNum() == 2);
        REQUIRE(nodes.ReduceNodeWQE(1, 1).ok());
    }
    REQUIRE(admission.wait_for(5s) == std::future_status::ready && admission.get().ok());
    REQUIRE(nodes.Release(2).ok());
    if (otherSent) {
        const auto held = nodes.Get(0);
        REQUIRE(held && held->sgeGroupId && task->subTasks[0].cursor == 4);
        REQUIRE(worker.pipeline->Flush().ok());
    } else {
        // R < W. The only possible release came from an early seal by Worker 0.
        // A partial response may already have let the Worker pack the last IO.
        REQUIRE(!nodes.Get(0) && task->subTasks[0].cursor >= 4);
    }
    nodes.WaitDrained();
    if (!queue->subTaskQueue.empty()) {
        worker.Visit(*queue);
        REQUIRE(worker.pipeline->Flush().ok());
        nodes.WaitDrained();
    }
    REQUIRE(queue->subTaskQueue.empty() && task->subTasks[0].cursor == 5);
    REQUIRE(provider.Stats().ios == initialIos + 5);
    REQUIRE(scanner.Stop().ok());
}

void CheckRemovalDuringAdmission(FakeProvider& provider, BufferManager& buffers,
                                 ConnectionManager& cm, Scheduler& scheduler, IoLimits limits)
{
    InflightNodes nodes;
    Prepare(nodes, 1, 1);
    bool seal{};
    REQUIRE(nodes.Allocate(1, 0, true, seal).ok());
    REQUIRE(nodes.AddNodeWQE(1, 0, 1).ok());
    nodes.GroupSealed(0, 0);
    TransportImpl state;
    state.InitWorkerQueues(1);
    state.completion.reset(new CompletionLooper{scheduler});
    auto& queues = state.subTaskQueueList.front();
    auto queue = std::make_shared<NodeQueue>(0);
    queues.nodes.emplace(0, queue);
    WriteRspLooper scanner(cm, buffers, nodes, provider);
    auto sender = std::make_unique<SendPipeline>(0, limits, cm, buffers, scanner, provider, nodes);
    WorkerImpl worker(0, queues, nodes, scheduler, std::move(sender), 1s);
    auto append = [&](TaskId id) {
        auto task = std::make_shared<Task>();
        task->command = Command::Exist;
        task->taskId = id;
        task->io.resize(1);
        task->subTasks = std::vector<SubTask>(1);
        task->subTasks[0].nodeId = 0;
        task->subTasks[0].originalIndices = {0};
        queue->subTaskQueue.push_back({task, 0});
        return task;
    };
    auto first = append(1);
    auto second = append(2);
    worker.curTask = first;
    auto busy = std::make_shared<SubBatchContext>();
    busy->results.resize(1);
    worker.retries.push_back({0, busy, std::chrono::steady_clock::now() + 10s});
    const auto commands = provider.Stats().commands;
    auto visit = std::async(std::launch::async, [&] { worker.Visit(*queue); });
    WaitForQueue(nodes, 1);
    // Selection succeeded, but another Node holds the only credit. Remove and
    // re-add the target before waking the blocked Worker.
    TaskRef fresh;
    {
        std::scoped_lock lock(queues.lock, queue->lock);
        queue->Retire();
        queue->membership = 2;
        queue->active = true;
        fresh = append(3);
    }
    REQUIRE(nodes.ReduceNodeWQE(1, 1).ok());
    REQUIRE(visit.wait_for(5s) == std::future_status::ready);
    visit.get();
    REQUIRE(!nodes.count && first->subTasks[0].sliceRefs.empty());
    REQUIRE(first->subTasks[0].sendFailure == StatusCode::NOT_FOUND);
    worker.TrackRescan(second->taskId, *queue);
    REQUIRE(!worker.Rescan() && worker.rescanTasks.empty());
    REQUIRE(second->subTasks[0].sendFailure == StatusCode::NOT_FOUND);
    worker.ProcessRetries();
    REQUIRE(busy->completed && busy->results[0].code == StatusCode::NOT_FOUND);
    REQUIRE(queue->subTaskQueue.size() == 1 && queue->subTaskQueue.front().owner == fresh);
    REQUIRE(!queue->retired && !fresh->subTasks[0].cursor && provider.Stats().commands == commands);
}

void CheckRecoveredRescan()
{
    FakeProvider provider;
    BufferManager buffers;
    IoLimits limits{};
    limits.maxInflightWqe = 4;
    limits.sgesPerGroup = 32;
    ConnectionOptions options{};
    options.keepAliveTimeout = 0ms;
    options.dataQps = 1;
    options.maxInflightIo = 4;
    REQUIRE(buffers.Init(limits, provider).ok());
    REQUIRE(provider.Init(limits, options, buffers.Layout()).ok());
    Transport transport;
    ConnectionManager cm(transport);
    Scheduler scheduler(cm, transport);
    REQUIRE(cm.Start(options, provider).ok());
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->globalEpoch = 1;
    auto& node = snapshot->view.nodeViews[0];
    node.nodeId = 0;
    node.state = NodeState::Up;
    node.endpoints.emplace_back().ip = "127.0.0.1";
    snapshot->view.kvnsViews[0] = {0};
    REQUIRE(Router::Build(snapshot->view, 32, snapshot->router).ok());
    REQUIRE(cm.NotifyViewUpdate(snapshot).ok());
    SnapshotRef published;
    test::Until(
        [&] { return cm.GetSnapshot(kv::kInvalidEpoch, published).ok() && published == snapshot; });
    REQUIRE(cm.HasAvailableConnection({0, Command::Exist, {}}));
    CheckBusySplit(provider, buffers, cm, scheduler, limits);
    CheckStalledRescan(provider, buffers, cm, scheduler, limits, true);
    CheckStalledRescan(provider, buffers, cm, scheduler, limits, false);
    CheckRemovalDuringAdmission(provider, buffers, cm, scheduler, limits);

    InflightNodes nodes;
    Prepare(nodes, 1, 1);
    WriteRspLooper scanner(cm, buffers, nodes, provider);
    WorkerQueues queues;
    auto queue = std::make_shared<NodeQueue>(0);
    queues.nodes.emplace(0, queue);
    auto sender = std::make_unique<SendPipeline>(0, limits, cm, buffers, scanner, provider, nodes);
    WorkerImpl worker(0, queues, nodes, scheduler, std::move(sender), 20ms);
    auto recovered = std::make_shared<Task>();
    recovered->taskId = 5;
    recovered->command = Command::Exist;
    recovered->io.resize(2);
    recovered->subTasks = std::vector<SubTask>(1);
    recovered->subTasks[0].nodeId = 0;
    recovered->subTasks[0].originalIndices = {0, 1};
    recovered->subTasks[0].cursor = 1;
    queue->subTaskQueue.push_back({recovered, 0});
    worker.curTask = std::make_shared<Task>();
    worker.curTask->taskId = 6;
    worker.TrackRescan(5, *queue);
    bool seal{};
    REQUIRE(nodes.Allocate(0, 0, true, seal).ok());
    REQUIRE(nodes.AddNodeWQE(0, 0, 1).ok());
    nodes.GroupSealed(0, 0);
    REQUIRE(worker.HasAdmittedRescan());
    // The first WQE of the recovered child settles immediately before the
    // rescan. The connected Node can resume on a later ordinary visit.
    REQUIRE(nodes.ReduceNodeWQE(0, 1).ok());
    worker.Rescan();
    REQUIRE(worker.NeedsRescan(5, 0) && !worker.HasAdmittedRescan());
    REQUIRE(worker.errorTasks.empty());
    worker.BeginRound();
    REQUIRE(worker.curNodeList == std::vector<NodeId>{0});
    REQUIRE(cm.Stop().ok());
    REQUIRE(provider.Shutdown().ok());
    REQUIRE(buffers.Shutdown().ok());
}

void CheckSharedResult()
{
    Transport transport;
    ConnectionManager connections(transport);
    Scheduler scheduler(connections, transport);
    CompletionLooper loop{scheduler};
    InflightNodes nodes;
    WorkerQueues queues;
    NodeQueue queue{0};
    WorkerImpl worker(0, queues, nodes, scheduler, nullptr, 1s);
    auto left = std::make_shared<Task>();
    auto right = std::make_shared<Task>();
    auto exact = std::make_shared<Task>();
    for (auto& task : {left, right, exact}) {
        task->io.resize(2);
        queue.subTaskQueue.push_back({task, 0});
        task->command = Command::Exist;
        task->subTasks = std::vector<SubTask>(1);
        task->subTasks[0].nodeId = 0;
        task->subTasks[0].originalIndices = {1, 0};
        task->result.entryStatus.resize(2);
        task->result.queryResult.emplace();
        task->result.queryResult->exists.resize(2);
    }
    left->result.queryResult->valueSizes.resize(2);
    right->queryMode = QueryMode::REVERSED;
    exact->queryMode = QueryMode::EXACT;
    BatchRef first;
    BatchRef second;
    REQUIRE(worker.TakeBatch(queue, 3, first).realIoNum == 3);
    REQUIRE(right->subTasks[0].cursor == 1 && queue.subTaskQueue.front().owner == right);
    REQUIRE(worker.TakeBatch(queue, 3, second).realIoNum == 3);
    REQUIRE(queue.subTaskQueue.empty() && exact->subTasks[0].cursor == 2);
    const auto& leftSlices = left->subTasks[0].sliceRefs;
    const auto& rightSlices = right->subTasks[0].sliceRefs;
    REQUIRE(leftSlices.size() == 1 && rightSlices.size() == 2);
    REQUIRE(leftSlices[0].batch == first && rightSlices[0].batch == first);
    REQUIRE(rightSlices[1].batch == second && first != second);
    REQUIRE(leftSlices[0].sliceIndex == 0 && rightSlices[0].sliceIndex == 1);
    REQUIRE(rightSlices[1].sliceIndex == 0);
    REQUIRE(first->slices.size() == 2 && second->slices.size() == 2);
    REQUIRE(first->slices[1].task == right.get() && first->slices[1].subTaskStart == 0);
    REQUIRE(second->slices[0].task == right.get() && second->slices[0].subTaskStart == 1);
    first->results = {
        {StatusCode::OK,               true,  100},
        {StatusCode::OK,               false, 0  },
        {StatusCode::CONNECTION_ERROR, {},    {} }
    };
    second->results = {
        {StatusCode::OK, true,  300},
        {StatusCode::OK, false, 0  },
        {StatusCode::OK, true,  400}
    };
    // Receive the split tail first, then complete both owners of the first command.
    second->completed = true;
    loop.Backfill({right, 0}, rightSlices[1]);
    loop.Backfill({exact, 0}, exact->subTasks[0].sliceRefs.front());
    REQUIRE(exact->result.queryResult->exists == std::vector<std::uint8_t>({1, 0}));
    first->completed = true;
    loop.Backfill({left, 0}, leftSlices[0]);
    REQUIRE(left->result.entryStatus[0].ok() && left->result.entryStatus[1].ok());
    REQUIRE(!left->result.queryResult->exists[0] && left->result.queryResult->exists[1]);
    REQUIRE(left->result.queryResult->valueSizes[1] == 100);

    // The right child retains the shared results, but not the completed left
    // Task. Backfill must use only the right child's slice after that release.
    std::weak_ptr<Task> owner = left;
    std::weak_ptr<SubBatchContext> shared = first;
    first.reset();
    left.reset();
    REQUIRE(owner.expired() && !shared.expired());
    {
        WorkerImpl::BusyRetry stale{0, rightSlices[0].batch, {}};
        REQUIRE(!stale.Resolve());  // A completed batch can no longer lend Task pointers.
    }
    loop.Backfill({right, 0}, rightSlices[0]);
    REQUIRE(right->result.entryStatus[1].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(right->result.queryResult->exists[0] && !right->result.queryResult->exists[1]);
    REQUIRE(right->result.queryResult->valueSizes.empty());
    right.reset();
    REQUIRE(shared.expired());
}

}  // namespace

int main()
{
    CheckNodeAdmission();
    CheckFifo();
    CheckInProgressCharge();
    CheckRound();
    CheckPartitionTraversal();
    CheckRemovedNodeAdmission();
    CheckRecoveredRescan();
    CheckSharedResult();
    CheckNamespaceBoundary();
}
