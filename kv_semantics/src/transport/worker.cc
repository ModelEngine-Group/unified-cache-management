// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <thread>
#include "kvclient/scheduler.h"
#include "worker_impl.h"

namespace kvclient {
namespace {

SubTaskRef Front(NodeQueue& queue, bool* removed = nullptr)
{
    std::lock_guard<std::mutex> guard(queue.lock);
    if (removed) { *removed = queue.retired != 0; }
    if (queue.subTaskQueue.empty()) { return {}; }
    return queue.subTaskQueue.front();
}

PathRequest Request(const SubTaskRef& ref)
{
    const auto& child = ref.owner->subTasks[ref.index];
    return {child.nodeId, ref.owner->command, child.keepAliveTarget};
}

}  // namespace

WorkerImpl::WorkerImpl(WorkerId id, WorkerQueues& q, InflightNodes& nodes, Scheduler& s,
                       std::unique_ptr<SendPipeline> sender, std::chrono::milliseconds timeout)
    : workerId(id),
      queues(q),
      inflightNodes(nodes),
      scheduler(s),
      pipeline(std::move(sender)),
      ioSendTimeout(timeout),
      random(static_cast<std::mt19937::result_type>(id + 1))
{
}

Worker::Worker(WorkerId id, WorkerQueues& queues, InflightNodes& nodes, Scheduler& scheduler,
               std::unique_ptr<SendPipeline> pipeline, std::chrono::milliseconds timeout)
    : impl_(
          std::make_unique<WorkerImpl>(id, queues, nodes, scheduler, std::move(pipeline), timeout))
{
}

Worker::~Worker() = default;

bool Worker::RetryBusy(NodeId node, const BatchRef& batch, TimePoint due)
{
    auto& worker = *impl_;
    std::lock_guard<std::mutex> guard(worker.queues.lock);
    if (worker.queues.stopping || !batch || worker.inflightNodes.partitions.empty() ||
        node % worker.inflightNodes.partitions.size() != worker.workerId) {
        return false;
    }
    auto it = worker.queues.nodes.find(node);
    if (it == worker.queues.nodes.end() || !it->second->membership) {
        for (auto& io : batch->results) { io.code = StatusCode::NOT_FOUND; }
        return false;
    }
    try {
        worker.incoming.push_back({node, batch, due});
        worker.incoming.back().membership = it->second->membership.load();
    } catch (const std::bad_alloc&) {
        return false;
    }
    worker.queues.changed = true;
    worker.queues.wake.notify_one();
    return true;
}

bool WorkerImpl::ErrorTask::IsTimeout(TimePoint now, std::chrono::milliseconds timeout) const
{
    return now - timestamp > timeout;
}

bool WorkerImpl::ShouldBlockForNode(bool rescans, std::size_t occupied, std::int32_t limit,
                                    std::size_t workerCount) noexcept
{
    return !rescans || limit < 0 || !workerCount ||
           occupied <= static_cast<std::size_t>(limit) / workerCount / 2;
}

std::shared_ptr<NodeQueue> WorkerImpl::FindQueue(NodeId id)
{
    std::lock_guard<std::mutex> lock(queues.lock);
    auto it = queues.nodes.find(id);
    return it != queues.nodes.end() ? it->second : nullptr;
}

bool WorkerImpl::IsError(TaskId task, NodeId node) const
{
    const auto it = errorTasks.find(task);
    return it != errorTasks.end() && it->second.errorNodes.count(node);
}

void WorkerImpl::MarkError(TaskId task, NodeId node, TimePoint now)
{
    auto it = errorTasks.try_emplace(task, ErrorTask{now, {}}).first;
    try {
        it->second.errorNodes.insert(node);
    } catch (const std::bad_alloc&) {
        if (it->second.errorNodes.empty()) { errorTasks.erase(it); }
        throw;
    }
}

void WorkerImpl::RemoveError(TaskId task, NodeId node)
{
    const auto it = errorTasks.find(task);
    if (it == errorTasks.end()) { return; }
    it->second.errorNodes.erase(node);
    if (it->second.errorNodes.empty()) { errorTasks.erase(it); }
}

bool WorkerImpl::NeedsRescan(TaskId task, NodeId node) const
{
    auto it = rescanTasks.find(task);
    return it != rescanTasks.end() && it->second.count(node);
}

bool WorkerImpl::HasAdmittedRescan() const
{
    for (const auto& task : rescanTasks) {
        for (auto node : task.second) {
            if (inflightNodes.Get(node)) { return true; }
        }
    }
    return false;
}

void WorkerImpl::TrackRescan(TaskId task, NodeQueue& queue)
{
    try {
        rescanTasks[task].insert(queue.node);
    } catch (const std::bad_alloc&) {
        ClearRescan(task, queue.node);
        FailFront(queue, StatusCode::RESOURCE_BUSY);
    }
}

void WorkerImpl::ClearRescan(TaskId task, NodeId node)
{
    const auto it = rescanTasks.find(task);
    if (it == rescanTasks.end()) { return; }
    it->second.erase(node);
    if (it->second.empty()) { rescanTasks.erase(it); }
}

void WorkerImpl::FailFront(NodeQueue& queue, StatusCode code)
{
    std::lock_guard<std::mutex> guard(queue.lock);
    if (queue.retired) {
        --queue.retired;
        code = StatusCode::NOT_FOUND;
    }
    auto ref = queue.subTaskQueue.front();
    auto& task = *ref.owner;
    if (task.command != Command::KeepAlive) {
        auto& child = task.subTasks[ref.index];
        {
            std::lock_guard<std::mutex> progress(child.progressLock);
            child.sendFailure = code;
            child.cursor = child.originalIndices.size();
        }
        RemoveError(task.taskId, queue.node);
        ClearRescan(task.taskId, queue.node);
        queues.NotifyCompletion();
    }
    queue.subTaskQueue.pop_front();
    advanced = true;
}

void WorkerImpl::BeginRound()
{
    advanced = false;
    curTask = scheduler.FrontSendTask();
    if (acknowledged != curTask) { acknowledged.reset(); }
    curNodeList.clear();
    headNodeId.reset();
    tailNodeId.reset();
    // Visit each Node once. Error queues always precede the shuffled portion.
    for (const auto& task : errorTasks) {
        for (auto node : task.second.errorNodes) { curNodeList.push_back(node); }
    }
    const auto errors = curNodeList.size();
    {
        std::lock_guard<std::mutex> lock(queues.lock);
        for (const auto& pair : queues.nodes) {
            auto ref = Front(*pair.second);
            if (ref.owner && !IsError(ref.owner->taskId, pair.first) &&
                (ref.owner == curTask || ref.owner->command == Command::KeepAlive ||
                 NeedsRescan(ref.owner->taskId, pair.first))) {
                curNodeList.push_back(pair.first);
            }
        }
    }
    std::shuffle(curNodeList.begin() + errors, curNodeList.end(), random);
    if (!curNodeList.empty()) { headNodeId = curNodeList.front(); }
}

void WorkerImpl::Visit(NodeQueue& queue)
{
    bool removed{};
    auto ref = Front(queue, &removed);
    if (!ref.owner) { return; }
    if (removed) {
        FailFront(queue, StatusCode::NOT_FOUND);
        return;
    }
    const auto id = ref.owner->taskId;
    const bool probe = ref.owner->command == Command::KeepAlive;
    if (IsError(id, queue.node)) {
        if (errorTasks.at(id).IsTimeout(std::chrono::steady_clock::now(), ioSendTimeout)) {
            FailFront(queue, StatusCode::TIMEOUT);
            return;
        }
    } else if (!probe && ref.owner != curTask && !NeedsRescan(id, queue.node)) {
        return;
    }

    const auto request = Request(ref);
    SendPipeline::Selection selection;
    if (!queue.active || !pipeline->SelectConnection(request, selection)) {
        if (probe) {
            // The directed target was retired or is busy. A later idle check
            // by CM will enqueue a fresh probe on the then-current path.
            FailFront(queue, StatusCode::CONNECTION_ERROR);
        } else if (inflightNodes.Get(queue.node)) {
            TrackRescan(id, queue);
        } else {
            MarkError(id, queue.node);
            ClearRescan(id, queue.node);
        }
        return;
    }
    // Keep this selection alive through retries, including rescans of other
    // Nodes. They use independent, stack-local selections.
    ClearRescan(id, queue.node);
    const auto admission = Admit(queue.node);
    if (!admission.ok()) {
        FailFront(queue, admission.code);
        return;
    }
    RemoveError(id, queue.node);
    Pack(queue, ref, request, selection);
}

Status WorkerImpl::Admit(NodeId node)
{
    bool mayRescan = !rescanTasks.empty();
    for (;;) {
        bool seal = false;
        bool blocking = ShouldBlockForNode(mayRescan, inflightNodes.Occupied(workerId),
                                           inflightNodes.limit, inflightNodes.partitions.size());
        try {
            auto status = inflightNodes.Allocate(node, workerId, blocking, seal);
            if (status.code != StatusCode::RESOURCE_BUSY) { return status; }
            if (seal) {
                pipeline->Flush();
                mayRescan = !rescanTasks.empty();
            } else {
                // A stalled rescan makes the next allocation blocking. Only Allocate
                // can request an early seal before parking this Worker.
                mayRescan = Rescan() && HasAdmittedRescan();
            }
        } catch (const std::bad_alloc&) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
    }
}

void WorkerImpl::Pack(NodeQueue& queue, const SubTaskRef& ref, const PathRequest& request,
                      SendPipeline::Selection& selection)
{
    const auto limit = pipeline->GetBatchLimit(request, selection);
    if (!limit) {
        inflightNodes.Release(queue.node);
        FailFront(queue, StatusCode::INVALID_ARGUMENT);
        return;
    }
    Status status;
    try {
        status = BuildSubBatch(queue, limit, selection);
    } catch (const std::bad_alloc&) {
        inflightNodes.Release(queue.node);
        FailFront(queue, StatusCode::RESOURCE_BUSY);
        return;
    }
    if (!status.ok()) { inflightNodes.Release(queue.node); }
    advanced = true;
    if (request.command == Command::KeepAlive) { return; }
    // Cross-task packing can consume subsequent queue entries as well. Only
    // tasks through the current head are eligible for a separate rescan.
    const auto next = Front(queue);
    ClearRescan(ref.owner->taskId, queue.node);
    if (next.owner && (next.owner == ref.owner || next.owner == curTask)) {
        TrackRescan(next.owner->taskId, queue);
    }
}

SubBatch WorkerImpl::TakeBatch(NodeQueue& queue, std::size_t limit, BatchRef& context)
{
    SubBatch batch{};
    std::lock_guard<std::mutex> guard(queue.lock);
    // A view update can race with path selection or a blocking Node allocation.
    // Once detached under this lock, a batch settles on its selected path.
    if (queue.retired) { return batch; }
    auto& fifo = queue.subTaskQueue;
    const auto first = fifo.front();
    batch.request = Request(first);
    if (batch.request.command == Command::KeepAlive) {
        batch.realIoNum = 1;
        fifo.pop_front();
    } else {
        inputs.clear();
        inputs.reserve(limit);
        context = std::make_shared<SubBatchContext>();
        context->results.resize(limit);
        while (!fifo.empty() && inputs.size() < limit) {
            const auto ref = fifo.front();
            auto& task = *ref.owner;
            if (task.command != batch.request.command) { break; }
            auto& child = task.subTasks[ref.index];
            std::lock_guard<std::mutex> lock(child.progressLock);
            const auto kvns = task.io[child.originalIndices[child.cursor]].kvns;
            if (inputs.empty()) { batch.kvns = kvns; }
            if (kvns != batch.kvns) { break; }
            // A resolver can map adjacent inputs in the same Node child to
            // different namespaces. Each command carries just one namespace.
            const auto begin = inputs.size();
            const auto end = std::min(limit - begin, child.originalIndices.size() - child.cursor);
            for (std::size_t j = 0; j < end; ++j) {
                const auto& io = task.io[child.originalIndices[child.cursor + j]];
                if (io.kvns != batch.kvns) { break; }
                inputs.push_back(&io);
            }
            const auto count = inputs.size() - begin;
            const auto sliceIndex = context->slices.size();
            try {
                context->slices.push_back({&task, ref.index, begin, child.cursor, count});
                child.sliceRefs.push_back({context, sliceIndex});
            } catch (const std::bad_alloc&) {
                // If the child could not store its reference, discard just this mapping.
                context->slices.resize(sliceIndex);
                // The earlier children have already published their slices.
                // Submit their prefix and leave this child untouched.
                if (!begin) { throw; }
                inputs.resize(begin);
                break;
            }
            child.cursor += count;
            if (child.cursor < child.originalIndices.size()) { break; }
            fifo.pop_front();
        }
        batch.io = {inputs.data(), inputs.size()};
        batch.realIoNum = inputs.size();
        context->results.resize(inputs.size());
    }
    return batch;
}

Status WorkerImpl::BuildSubBatch(NodeQueue& queue, std::size_t limit,
                                 const SendPipeline::Selection& path)
{
    BatchRef context;
    auto batch = TakeBatch(queue, limit, context);
    if (!batch.realIoNum) {
        FailFront(queue, StatusCode::NOT_FOUND);
        return {StatusCode::NOT_FOUND, {}};
    }
    auto status = pipeline->SubmitBatch(batch, context, path);
    if (!status.ok() && context && !context->response) {
        // Failure before admission has no response slot. After binding, even a
        // failed AsyncSend must settle through WriteRspLooper.
        for (auto& io : context->results) { io.code = status.code; }
        context->completed.store(true, std::memory_order_release);
        queues.NotifyCompletion();
    }
    return status;
}

bool WorkerImpl::BusyRetry::Resolve()
{
    // The Worker built these slices before submission. Until the final release
    // of completed, each contributor still has a pending reference to this batch.
    if (original->slices.empty() || original->completed.load(std::memory_order_acquire)) {
        return false;
    }
    command = original->slices.front().task->command;
    io.resize(original->results.size());
    for (const auto& slice : original->slices) {
        const auto& task = *slice.task;
        const auto& indices = task.subTasks[slice.subTaskIndex].originalIndices;
        for (std::size_t i = 0; i < slice.count; ++i) {
            io[slice.batchStart + i] = &task.io[indices[slice.subTaskStart + i]];
        }
    }
    return true;
}

Status WorkerImpl::Retry(BusyRetry& retry)
{
    auto& results = retry.original->results;
    if (retry.attempt) {
        if (!retry.attempt->completed.load(std::memory_order_acquire)) {
            return {StatusCode::IN_PROGRESS, {}};
        }
        const auto& part = retry.attempt->results;
        std::copy(part.begin(), part.end(), results.begin() + retry.offset);
        retry.offset += part.size();
        retry.attempt.reset();
        if (retry.offset == results.size()) { return Status::OK(); }
    }
    const auto queue = FindQueue(retry.node);
    if (!queue || queue->membership != retry.membership) { return {StatusCode::NOT_FOUND, {}}; }
    if (retry.due > std::chrono::steady_clock::now()) {
        nextRetry = std::min(nextRetry, retry.due);
        return {StatusCode::IN_PROGRESS, {}};
    }
    if (retry.io.empty() && !retry.Resolve()) { return {StatusCode::INTERNAL_ERROR, {}}; }

    SubBatch batch{};
    batch.request = {retry.node, retry.command, {}};
    SendPipeline::Selection path;
    if (!queue->active || !pipeline->SelectConnection(batch.request, path)) {
        const auto now = std::chrono::steady_clock::now();
        if (!inflightNodes.Get(retry.node) && !retry.unavailableSince) {
            retry.unavailableSince = now;
        }
        if (retry.unavailableSince && now - *retry.unavailableSince > ioSendTimeout) {
            return {StatusCode::TIMEOUT, {}};
        }
        nextRetry = std::min(nextRetry, now + std::chrono::microseconds(100));
        return {StatusCode::IN_PROGRESS, {}};
    }
    retry.unavailableSince.reset();
    auto status = Admit(retry.node);
    if (!status.ok()) { return status; }
    if (queue->membership != retry.membership) {
        inflightNodes.Release(retry.node);
        return {StatusCode::NOT_FOUND, {}};
    }
    const auto limit = pipeline->GetBatchLimit(batch.request, path);
    if (!limit) {
        inflightNodes.Release(retry.node);
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    batch.kvns = retry.io.front()->kvns;
    batch.retriesLeft = 0;
    batch.realIoNum = std::min(limit, results.size() - retry.offset);
    batch.io = {retry.io.data() + retry.offset, batch.realIoNum};
    try {
        retry.attempt = std::make_shared<SubBatchContext>();
        retry.attempt->results.resize(batch.realIoNum);
        status = pipeline->SubmitBatch(batch, retry.attempt, path);
    } catch (const std::bad_alloc&) {
        status = {StatusCode::RESOURCE_BUSY, {}};
    }
    if (!status.ok()) {
        inflightNodes.Release(retry.node);
        if (!retry.attempt || !retry.attempt->response) { return status; }
    }
    // A bound command (including an AsyncSend error) must settle on its own slot.
    advanced = true;
    return {StatusCode::IN_PROGRESS, {}};
}

void WorkerImpl::ProcessRetries()
{
    nextRetry = TimePoint::max();
    for (auto it = retries.begin(); it != retries.end();) {
        Status status;
        try {
            status = Retry(*it);
        } catch (const std::bad_alloc&) {
            status = {StatusCode::RESOURCE_BUSY, {}};
        }
        if (status.code == StatusCode::IN_PROGRESS) {
            ++it;
            continue;
        }
        auto& results = it->original->results;
        for (auto i = it->offset; i < results.size(); ++i) { results[i].code = status.code; }
        it->original->completed.store(true, std::memory_order_release);
        it = retries.erase(it);
        queues.NotifyCompletion();
    }
}

bool WorkerImpl::Rescan()
{
    replay.clear();
    for (const auto& task : rescanTasks) {
        for (auto node : task.second) { replay.push_back(node); }
    }
    bool packed = false;
    for (auto node : replay) {
        auto queue = FindQueue(node);
        if (!queue) { continue; }
        for (;;) {
            bool removed{};
            auto ref = Front(*queue, &removed);
            if (!ref.owner) { break; }
            const auto id = ref.owner->taskId;
            if (!NeedsRescan(id, node)) { break; }
            if (removed) {
                FailFront(*queue, StatusCode::NOT_FOUND);
                break;
            }
            const auto request = Request(ref);
            if (!queue->active || !pipeline->HasAvailableConnection(request)) {
                const auto inflight = inflightNodes.Get(node);
                if (!inflight || !inflight->WqeNum()) {
                    inflightNodes.Release(node);
                    MarkError(id, node);
                    ClearRescan(id, node);
                }
                break;
            }
            // A scanner may have released this Node between the availability
            // check and the rescan. New admission belongs to the normal round.
            if (!inflightNodes.PinExisting(node)) {
                // The tail of a recovered, retired Task still needs normal
                // admission. Keep it eligible without starting an error timer
                // on a healthy path. It no longer prevents a blocking acquire.
                if (ref.owner == curTask) { ClearRescan(id, node); }
                break;
            }
            SendPipeline::Selection selection;
            try {
                if (!pipeline->SelectConnection(request, selection)) {
                    inflightNodes.Release(node);
                    break;
                }
            } catch (const std::bad_alloc&) {
                inflightNodes.Release(node);
                FailFront(*queue, StatusCode::RESOURCE_BUSY);
                break;
            }
            Pack(*queue, ref, request, selection);
            packed = true;
        }
    }
    return packed;
}

bool WorkerImpl::FinishedRound(std::size_t& covered) const
{
    covered = 0;
    if (!curTask || acknowledged || !rescanTasks.empty()) { return false; }
    for (const auto& child : curTask->subTasks) {
        if (child.nodeId % inflightNodes.partitions.size() != workerId) { continue; }
        // Only this Worker writes the cursors in its partition. Completion only reads them.
        ++covered;
        if (child.cursor < child.originalIndices.size() &&
            !IsError(curTask->taskId, child.nodeId)) {
            return false;
        }
    }
    return true;
}

void WorkerImpl::FinishRound()
{
    std::size_t covered{};
    if (FinishedRound(covered)) {
        // A Worker with no children can sleep until the head changes.
        acknowledged = curTask;
        if (queues.Traversed(workerId, curTask, covered) && scheduler.TryRetireHead(curTask)) {
            queues.WakeWorkers();
            advanced = true;
        }
    }
    if (!advanced) {
        pipeline->Flush();
        std::unique_lock<std::mutex> lock(queues.lock);
        auto wake = [&] { return queues.changed || queues.stopping; };
        if (errorTasks.empty() && rescanTasks.empty() && (!curTask || acknowledged)) {
            if (nextRetry == TimePoint::max()) {
                queues.wake.wait(lock, wake);
            } else {
                queues.wake.wait_until(lock, nextRetry, wake);
            }
        } else {
            queues.wake.wait_for(lock, std::chrono::microseconds(100), wake);
        }
    }
}

void Worker::WorkerLooper()
{
    auto& worker = *impl_;
    for (;;) {
        {
            std::lock_guard<std::mutex> guard(worker.queues.lock);
            if (worker.queues.stopping) { break; }
            worker.queues.changed = false;
            worker.retries.splice(worker.retries.end(), worker.incoming);
        }
        try {
            worker.BeginRound();
            worker.ProcessRetries();
            for (auto id : worker.curNodeList) {
                worker.tailNodeId = id;
                if (auto queue = worker.FindQueue(id)) { worker.Visit(*queue); }
            }
            worker.FinishRound();
        } catch (const std::bad_alloc&) {
            // Retry the interrupted traversal with the current group still open.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    // A final keepalive can outlive the Scheduler drain. Publish it before WaitDrained.
    worker.pipeline->Flush();
}

}  // namespace kvclient
