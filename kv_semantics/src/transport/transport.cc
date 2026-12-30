// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <limits>
#include "kvclient/buffer_manager.h"
#include "kvclient/send_pipeline.h"
#include "transport_impl.h"

namespace kvclient {

void TransportImpl::InitWorkerQueues(std::size_t count)
{
    traversed.resize(count);
    subTaskQueueList = std::vector<WorkerQueues>(count);
    for (auto& queues : subTaskQueueList) { queues.transport = this; }
}

void WorkerQueues::NotifyCompletion() { transport->completion->signal.Notify(); }

bool WorkerQueues::Traversed(WorkerId worker, const TaskRef& task, std::size_t covered)
{
    return transport->Traversed(worker, task, covered);
}

void WorkerQueues::WakeWorkers() { transport->WakeWorkers(); }

bool TransportImpl::Traversed(WorkerId worker, const TaskRef& task, std::size_t covered)
{
    // An idle partition may finish an earlier round after the next head is visible.
    if (!covered) { return false; }
    std::lock_guard<std::mutex> guard(traversalLock);
    if (traversed[worker] == task) { return false; }
    traversed[worker] = task;
    coveredSubTasks += covered;
    if (coveredSubTasks != task->subTasks.size()) { return false; }
    coveredSubTasks = 0;
    std::fill(traversed.begin(), traversed.end(), nullptr);
    return true;
}

void TransportImpl::WakeWorkers()
{
    for (auto& queues : subTaskQueueList) {
        std::lock_guard<std::mutex> guard(queues.lock);
        queues.changed = true;
        queues.wake.notify_one();
    }
}

Transport::Transport() : impl_(std::make_unique<TransportImpl>()) {}
Transport::~Transport() { Stop(); }

Status Transport::Start(const IoLimits& limits, Scheduler& scheduler, ConnectionManager& cm,
                        BufferManager& buffers, TransportProvider& provider)
{
    if (!limits.sendCores || !limits.workersPerCore || !limits.responseCores || !limits.batchIo ||
        !limits.maxInflightWqe || limits.maxInflightNode == 0 || limits.maxInflightNode < -1 ||
        limits.sendCores > std::numeric_limits<std::size_t>::max() / limits.workersPerCore) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    const auto size = limits.sendCores * limits.workersPerCore;
    if (buffers.Layout().rings.size() != size) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::unique_lock<std::mutex> guard(impl_->dispatchLock);
    if (impl_->accepting) { return {StatusCode::RESOURCE_BUSY, {}}; }
    Status status;
    try {
        auto& nodes = impl_->inflightNodes;
        nodes.limit = limits.maxInflightNode;
        nodes.partitions.resize(size);
        nodes.available.resize(size);
        impl_->InitWorkerQueues(size);
        auto retry = [state = impl_.get(), delay = limits.busyDuration](NodeId node,
                                                                        const BatchRef& batch) {
            auto& workers = state->workers;
            auto& worker = workers[node % workers.size()];
            if (!worker->RetryBusy(node, batch, std::chrono::steady_clock::now() + delay)) {
                // Credit return may already have woken Completion before enqueue failed.
                batch->completed.store(true, std::memory_order_release);
                state->completion->signal.Notify();
            }
        };
        impl_->responses = std::make_unique<WriteRspLooper>(cm, buffers, nodes, provider, retry);
        impl_->completion.reset(new CompletionLooper{scheduler});
        // The response scanner has published the batch and returned QP capacity.
        // Wake the owning Worker even when the Node still has outstanding commands.
        nodes.onWqeReturned = [state = impl_.get()](NodeId node) noexcept {
            state->completion->signal.Notify();
            auto& partitions = state->subTaskQueueList;
            auto& queues = partitions[node % partitions.size()];
            std::lock_guard<std::mutex> lock(queues.lock);
            queues.changed = true;
            queues.wake.notify_one();
        };
        impl_->workers.reserve(size);
        impl_->workerThreads.reserve(size);
        for (WorkerId id = 0; id < size; ++id) {
            auto pipeline = std::make_unique<SendPipeline>(id, limits, cm, buffers,
                                                           *impl_->responses, provider, nodes);
            auto& queues = impl_->subTaskQueueList[id];
            impl_->workers.push_back(std::make_unique<Worker>(
                id, queues, nodes, scheduler, std::move(pipeline), limits.ioSendTimeout));
        }
        status = impl_->responses->Start(limits.responseCores);
        if (status.ok()) {
            impl_->completionThread = std::thread(&CompletionLooper::Run, impl_->completion.get());
            for (auto& worker : impl_->workers) {
                impl_->workerThreads.emplace_back(&Worker::WorkerLooper, worker.get());
            }
            impl_->accepting = true;
            return Status::OK();
        }
    } catch (...) {
        status.code = StatusCode::INTERNAL_ERROR;
    }
    guard.unlock();
    Stop();
    return status;
}

Status Transport::Stop()
{
    // KvClientInstance drains the Scheduler first. Stop accepting probes before joining
    // producers. Response processing must remain available during their last flush.
    std::lock_guard<std::mutex> guard(impl_->dispatchLock);
    impl_->accepting = false;
    for (auto& queues : impl_->subTaskQueueList) {
        std::lock_guard<std::mutex> lock(queues.lock);
        queues.stopping = true;
        queues.wake.notify_one();
    }
    for (auto& thread : impl_->workerThreads) {
        if (thread.joinable()) { thread.join(); }
    }
    impl_->workerThreads.clear();
    impl_->inflightNodes.WaitDrained();
    if (impl_->responses) { impl_->responses->Stop(); }
    impl_->inflightNodes.onWqeReturned = {};
    if (impl_->completion) {
        impl_->completion->stopping = true;
        impl_->completion->signal.Notify();
    }
    if (impl_->completionThread.joinable()) { impl_->completionThread.join(); }
    impl_->workers.clear();
    impl_->traversed.clear();
    impl_->coveredSubTasks = 0;
    impl_->responses.reset();
    impl_->completion.reset();
    impl_->subTaskQueueList.clear();
    return Status::OK();
}

Status Transport::NotifyViewUpdate(SnapshotRef snapshot)
{
    if (!snapshot) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard<std::mutex> guard(impl_->dispatchLock);
    if (!impl_->accepting) { return {StatusCode::NOT_INITIALIZED, {}}; }
    auto& partitions = impl_->subTaskQueueList;
    const auto& nodes = snapshot->view.nodeViews;
    try {
        for (const auto& entry : nodes) {
            auto& queues = partitions[entry.first % partitions.size()];
            std::lock_guard<std::mutex> lock(queues.lock);
            if (!queues.nodes.count(entry.first)) {
                queues.nodes.emplace(entry.first, std::make_shared<NodeQueue>(entry.first, 0));
            }
        }
    } catch (const std::bad_alloc&) {
        return {StatusCode::INTERNAL_ERROR, {}};
    }
    for (auto& queues : partitions) {
        std::lock_guard<std::mutex> lock(queues.lock);
        for (auto it = queues.nodes.begin(); it != queues.nodes.end();) {
            const auto found = nodes.find(it->first);
            auto queue = it->second;
            std::lock_guard<std::mutex> qlock(queue->lock);
            if (found == nodes.end()) {
                queue->Retire();
                if (!queue->retired) {
                    it = queues.nodes.erase(it);
                    continue;
                }
            } else {
                if (!queue->membership) { queue->membership = ++queues.lastMembership; }
                queue->active = found->second.state == NodeState::Up;
            }
            ++it;
        }
    }
    impl_->WakeWorkers();
    return Status::OK();
}

Status Transport::AddSubTasks(const TaskRef& task)
{
    if (!task || task->subTasks.empty()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard<std::mutex> guard(impl_->dispatchLock);
    if (!impl_->accepting) { return {StatusCode::NOT_INITIALIZED, {}}; }
    auto& partitions = impl_->subTaskQueueList;
    // Allocate every list entry before exposing any child. Splice is allocation
    // free, and each producer or consumer holds at most one Node lock regardless
    // of Task width or the order in which Scheduler encountered the Nodes.
    try {
        std::vector<NodeQueue*> queues;
        queues.reserve(task->subTasks.size());
        for (const auto& child : task->subTasks) {
            if (task->command == Command::KeepAlive ? !child.keepAliveTarget
                                                    : child.originalIndices.empty()) {
                return {StatusCode::INVALID_ARGUMENT, {}};
            }
            if (task->command != Command::KeepAlive &&
                (child.cursor != 0 || child.keepAliveTarget ||
                 std::any_of(child.originalIndices.begin(), child.originalIndices.end(),
                             [&](std::size_t i) { return i >= task->io.size(); }))) {
                return {StatusCode::INVALID_ARGUMENT, {}};
            }
            auto& part = partitions[child.nodeId % partitions.size()];
            std::lock_guard<std::mutex> lock(part.lock);
            auto it = part.nodes.find(child.nodeId);
            if (it == part.nodes.end()) {
                // An older epoch can still select a removed Node. Only a view update
                // may activate a missing queue, even if CM still has a usable path.
                auto queue = std::make_shared<NodeQueue>(child.nodeId, 0);
                it = part.nodes.emplace(child.nodeId, std::move(queue)).first;
            }
            queues.push_back(it->second.get());
        }
        std::list<SubTaskRef> pending;
        for (std::size_t i = 0; i < queues.size(); ++i) { pending.push_back({task, i}); }
        for (auto* queue : queues) {
            std::lock_guard<std::mutex> lock(queue->lock);
            auto& fifo = queue->subTaskQueue;
            fifo.splice(fifo.end(), pending, pending.begin());
            if (!queue->membership) { queue->retired = fifo.size(); }
        }
    } catch (const std::bad_alloc&) {
        return {StatusCode::INTERNAL_ERROR, {}};
    }
    impl_->WakeWorkers();
    return Status::OK();
}

}  // namespace kvclient
