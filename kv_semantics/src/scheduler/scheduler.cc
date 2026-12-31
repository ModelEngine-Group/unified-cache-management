// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include "key_resolver.h"
#include "kv_metrics/metrics.h"
#include "kvclient/transport.h"
#include "scheduler_impl.h"

namespace kvclient {
namespace {

namespace metrics = kv::metrics;

struct SubmitMetrics {
    metrics::CachedMetric* requests;
    metrics::CachedMetric* entries;
    metrics::CachedMetric* errors;
};

bool GetSubmitMetrics(Command command, SubmitMetrics& ids)
{
    switch (command) {
        case Command::Exist:
            ids = {&KV_METRIC("kv_client_query_requests_total"),
                   &KV_METRIC("kv_client_query_entries_total"),
                   &KV_METRIC("kv_client_query_errors_total")};
            return true;
        case Command::Load:
            ids = {&KV_METRIC("kv_client_load_requests_total"),
                   &KV_METRIC("kv_client_load_entries_total"),
                   &KV_METRIC("kv_client_load_errors_total")};
            return true;
        case Command::Store:
            ids = {&KV_METRIC("kv_client_store_requests_total"),
                   &KV_METRIC("kv_client_store_entries_total"),
                   &KV_METRIC("kv_client_store_errors_total")};
            return true;
        case Command::Delete:
            ids = {&KV_METRIC("kv_client_delete_requests_total"),
                   &KV_METRIC("kv_client_delete_entries_total"),
                   &KV_METRIC("kv_client_delete_errors_total")};
            return true;
        default: return false;
    }
}

void RecordSubmit(Command command, std::size_t entryCount, const Status& status)
{
    SubmitMetrics ids{};
    if (!GetSubmitMetrics(command, ids)) { return; }
    metrics::MetricUpdate updates[] = {
        {ids.requests, 1.0                            },
        {ids.entries,  static_cast<double>(entryCount)},
        {ids.errors,   1.0                            },
    };
    metrics::UpdateStats(updates, status.ok() ? std::size(updates) - 1 : std::size(updates));
}

template <class Inputs>
Status Submit(SchedulerImpl& scheduler, Command command, std::string kvns, const Inputs& inputs,
              TaskId& id, const IoContext& context, QueryMode mode = QueryMode::PREFIX)
{
    id = kv::kInvalidTaskId;
    const auto start = metrics::StartMetricTimer();
    Status result;
    if (kvns.empty() || inputs.empty()) {
        result.code = StatusCode::INVALID_ARGUMENT;
    } else {
        try {
            result = scheduler.Accept(command, mode, {std::move(kvns), context, inputs}, id);
        } catch (const std::bad_alloc&) {
            result.code = StatusCode::RESOURCE_BUSY;
        } catch (...) {
            result.code = StatusCode::INTERNAL_ERROR;
        }
    }
    if (const auto elapsed = metrics::ElapsedSeconds(start)) {
        RecordSubmit(command, inputs.size(), result);
        if (result.ok()) {
            metrics::UpdateStats(KV_METRIC("kv_client_task_enqueue_duration_seconds"), *elapsed);
        }
    }
    return result;
}

// A child owns a mutex. Assign stable indices in first-seen order and construct
// the final vector in place before exposing any child to Transport.
void GroupByNode(Task& task, const std::vector<NodeId>& owners)
{
    std::unordered_map<NodeId, std::size_t> positions;
    for (auto node : owners) { positions.try_emplace(node, positions.size()); }
    task.subTasks = std::vector<SubTask>(positions.size());
    for (std::size_t i = 0; i < owners.size(); ++i) {
        auto& child = task.subTasks[positions.at(owners[i])];
        child.nodeId = owners[i];
        child.originalIndices.push_back(i);
    }
}

}  // namespace

Scheduler::Scheduler(const ConnectionManager& connections, Transport& transport)
    : impl_(std::make_unique<SchedulerImpl>(connections, transport))
{
}

Scheduler::~Scheduler() { Stop(); }

Status Scheduler::Start(const kv::KvClientConfig& config)
{
    auto& s = *impl_;
    std::scoped_lock lock(s.queueLock, s.registryLock);
    if (s.taskThread.joinable()) { return {StatusCode::RESOURCE_BUSY, {}}; }
    try {
        s.defaultWaitMs = config.defaultWaitTimeoutMs;
        s.resolver = kv::CreateDefaultKeyResolver(config.keyResolution);
        auto status = kv::InitModelLayout(config, s.sizes, s.offsetMaps, s.remapper);
        if (!status.ok()) { return status; }
        if (!config.enableOffsetMapping && s.sizes.size() != config.namespaceValueSizes.size()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "conflicting namespace IDs");
        }
        s.taskThread = std::thread(&SchedulerImpl::TaskLooper, &s);
        s.stopping = false;
        s.accepting = true;
    } catch (...) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    return Status::OK();
}

Status Scheduler::Stop()
{
    auto& s = *impl_;
    {
        std::scoped_lock lock(s.queueLock, s.registryLock);
        if (!s.taskThread.joinable()) { return Status::OK(); }
        if (!s.accepting || s.taskThread.get_id() == std::this_thread::get_id()) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        s.accepting = false;
    }
    // Finish all admitted Tasks before stopping the queue consumer.
    {
        std::unique_lock lock(s.registryLock);
        s.drained.wait(lock, [&] { return !s.active; });
        s.records.clear();
    }
    {
        std::lock_guard lock(s.queueLock);
        s.stopping = true;
        s.sendTasks.clear();
    }
    s.queued.notify_all();
    s.taskThread.join();
    return Status::OK();
}

Status Scheduler::QueryAsync(std::string name, const std::vector<CacheKey>& keys, TaskId& id,
                             const IoContext& context, QueryMode mode)
{
    if (mode != QueryMode::PREFIX && mode != QueryMode::EXACT && mode != QueryMode::REVERSED) {
        id = kv::kInvalidTaskId;
        return {StatusCode::UNSUPPORTED, {}};
    }
    return Submit(*impl_, Command::Exist, std::move(name), keys, id, context, mode);
}

Status Scheduler::LoadAsync(std::string name, const std::vector<KVBuffer>& entries, TaskId& id,
                            const IoContext& context)
{
    return Submit(*impl_, Command::Load, std::move(name), entries, id, context);
}

Status Scheduler::LoadAsyncWithConsistence(std::string, const std::vector<KVBuffer>&, TaskId& id,
                                           const IoContext&)
{
    id = kv::kInvalidTaskId;
    return {StatusCode::UNSUPPORTED, {}};
}

Status Scheduler::StoreAsync(std::string name, const std::vector<KVBuffer>& entries, TaskId& id,
                             const IoContext& context)
{
    return Submit(*impl_, Command::Store, std::move(name), entries, id, context);
}

Status Scheduler::DeleteAsync(std::string name, const std::vector<CacheKey>& keys, TaskId& id,
                              const IoContext& context)
{
    return Submit(*impl_, Command::Delete, std::move(name), keys, id, context);
}

Status SchedulerImpl::Accept(Command command, QueryMode mode, InputRequest&& request, TaskId& id)
{
    auto record = std::make_shared<Record>();
    record->task = std::make_shared<Task>();
    record->task->command = command;
    record->task->queryMode = mode;
    record->request = std::move(request);
    {
        std::scoped_lock lock(queueLock, registryLock);
        if (!accepting) { return {StatusCode::NOT_INITIALIZED, {}}; }
        do {
            ++nextId;
        } while (nextId == kv::kInvalidTaskId || records.count(nextId));
        record->task->taskId = nextId;
        records.emplace(nextId, record);
        try {
            taskQueue.push_back(record);
        } catch (...) {
            records.erase(nextId);
            throw;
        }
        id = nextId;
        ++active;
    }
    queued.notify_one();
    return Status::OK();
}

Status SchedulerImpl::SelectSnapshot(Record& record) const
{
    auto status = connections.GetSnapshot(record.request.context.epoch, record.snapshot);
    if (status.ok()) { record.task->result.epoch = record.snapshot->globalEpoch; }
    return status;
}

Status SchedulerImpl::Resolve(Record& record)
{
    const auto& request = record.request;
    const auto* keys = std::get_if<std::vector<CacheKey>>(&request.input);
    const auto* entries = std::get_if<std::vector<KVBuffer>>(&request.input);
    auto& io = record.task->io;
    auto& query = record.task->result.queryResult;
    kv::OffsetMapAligner aligner{offsetMaps};
    io.resize(keys ? keys->size() : entries->size());
    for (std::size_t i = 0; i < io.size(); ++i) {
        kv::ResolvedKVBuffer resolved;
        auto status =
            resolver->Resolve(keys ? (*keys)[i] : (*entries)[i].key, request.kvns, resolved.key);
        if (!status.ok()) { return status; }
        if (entries) {
            const auto& entry = (*entries)[i];
            if (entry.buffer.handle == kv::kInvalidMRHandle) {
                return {StatusCode::BUFFER_NOT_REGISTERED, {}};
            }
            if (!entry.buffer.region.addr || !entry.buffer.region.size) {
                return {StatusCode::INVALID_ARGUMENT, {}};
            }
            resolved.buffer = entry.buffer;
            resolved.offset = entry.offset;
        } else if (query && !query->valueSizes.empty()) {
            // Distinct source groups can share one storage object. Report each group's
            // logical size before remapping its namespace for routing.
            const auto size = sizes.find(resolved.key.gnsid);
            if (size != sizes.end()) { query->valueSizes[i] = size->second; }
        }
        if (!remapper.remapBySourceGnsid.empty()) {
            status = remapper.RemapGnsidAndOffset(resolved);
            if (!status.ok()) { return status; }
        }
        if (entries && !offsetMaps.empty()) {
            status = aligner.AlignEntry(resolved.key.gnsid, resolved.offset,
                                        resolved.buffer.region.size);
            if (!status.ok()) { return status; }
        }
        io[i] = {resolved.key.gnsid, resolved.key.keyBytes, resolved.buffer, resolved.offset};
    }
    return Status::OK();
}

Status SchedulerImpl::Split(Record& record)
{
    auto& task = *record.task;
    // Resolve each namespace against its own ring. Group in original input order even
    // when an engine maps the keys of a single request to several namespaces.
    std::unordered_map<KvnsId, std::vector<std::size_t>> byNamespace;
    for (std::size_t i = 0; i < task.io.size(); ++i) { byNamespace[task.io[i].kvns].push_back(i); }
    std::vector<NodeId> owners(task.io.size());
    std::vector<ResolvedKey> keys;
    std::vector<NodeId> nodes;
    for (const auto& [ns, indices] : byNamespace) {
        keys.clear();
        nodes.clear();
        keys.reserve(indices.size());
        for (const auto i : indices) { keys.push_back(task.io[i].key); }
        auto status = record.snapshot->RouteKeys(ns, {keys.data(), keys.size()}, nodes);
        if (!status.ok()) { return status; }
        if (nodes.size() != indices.size()) { return {StatusCode::INTERNAL_ERROR, {}}; }
        for (std::size_t i = 0; i < nodes.size(); ++i) { owners[indices[i]] = nodes[i]; }
    }
    GroupByNode(task, owners);
    return Status::OK();
}

Status SchedulerImpl::Dispatch(const TaskRef& task)
{
    std::lock_guard lock(queueLock);
    sendTasks.push_back(task);
    try {
        auto status = transport.AddSubTasks(task);
        if (!status.ok()) { sendTasks.pop_back(); }
        return status;
    } catch (...) {
        sendTasks.pop_back();
        throw;
    }
}

void SchedulerImpl::TaskLooper()
{
    for (;;) {
        std::shared_ptr<Record> record;
        {
            std::unique_lock lock(queueLock);
            queued.wait(lock, [this] { return stopping || !taskQueue.empty(); });
            if (stopping) { return; }
            record = std::move(taskQueue.front());
            taskQueue.pop_front();
        }
        const auto task = record->task;
        Status status;
        try {
            const auto n =
                std::visit([](const auto& v) { return v.size(); }, record->request.input);
            task->result.entryStatus.assign(n, {StatusCode::IN_PROGRESS, {}});
            if (task->command == Command::Exist) {
                auto& query = task->result.queryResult.emplace();
                query.exists.resize(n);
                if (!sizes.empty()) { query.valueSizes.resize(n); }
            }
            status = SelectSnapshot(*record);
            if (status.ok()) { status = Resolve(*record); }
            if (status.ok()) { status = Split(*record); }
            if (status.ok() && record->request.context.prerequisite) {
                try {
                    status = record->request.context.prerequisite();
                } catch (...) {
                    status = {StatusCode::INTERNAL_ERROR, {}};
                }
            }
            record->request = {};
            if (status.ok()) {
                // Publish before waking Workers. A rejected dispatch exposes no
                // child to a Worker and therefore cannot complete any slices.
                record->remaining.store(task->subTasks.size(), std::memory_order_release);
                status = Dispatch(task);
            }
        } catch (const std::bad_alloc&) {
            status = {StatusCode::RESOURCE_BUSY, {}};
        } catch (...) {
            status = {StatusCode::INTERNAL_ERROR, {}};
        }
        if (!status.ok()) {
            record->remaining.store(0, std::memory_order_release);
            record->request = {};
            for (auto& entry : task->result.entryStatus) { entry.code = status.code; }
            if (task->result.queryResult) {
                auto& bytes = task->result.queryResult->valueSizes;
                std::fill(bytes.begin(), bytes.end(), 0);
            }
            task->result.status = std::move(status);
            FinalizeTask(*record);
        }
    }
}

TaskRef Scheduler::FrontSendTask() const
{
    std::lock_guard lock(impl_->queueLock);
    return impl_->sendTasks.empty() ? nullptr : impl_->sendTasks.front();
}

bool SchedulerImpl::Retire(const TaskRef& expected)
{
    std::lock_guard lock(queueLock);
    if (sendTasks.empty() || sendTasks.front() != expected) { return false; }
    sendTasks.pop_front();
    return true;
}

bool Scheduler::TryRetireHead(const TaskRef& task) { return impl_->Retire(task); }

void Scheduler::GetTasksForCompletion(std::vector<TaskRef>& tasks) const
{
    tasks.clear();
    std::lock_guard lock(impl_->registryLock);
    tasks.reserve(impl_->active);
    for (const auto& [id, record] : impl_->records) {
        if (record->remaining.load(std::memory_order_acquire)) { tasks.push_back(record->task); }
    }
}

void Scheduler::CompleteSubTask(SubTaskRef child) { impl_->Complete(std::move(child)); }

void SchedulerImpl::Complete(SubTaskRef child)
{
    if (!child.owner || child.index >= child.owner->subTasks.size() ||
        child.owner->command == Command::KeepAlive) {
        return;
    }
    // CompletionLooper calls once per business child, outside the child progress lock.
    std::shared_ptr<Record> record;
    {
        std::lock_guard lock(registryLock);
        const auto it = records.find(child.owner->taskId);
        if (it == records.end() || !it->second->remaining.load(std::memory_order_acquire)) {
            return;
        }
        record = it->second;
        if (child.owner != record->task) { return; }
        if (record->remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) { return; }
    }
    FinalizeTask(*record);
}

void SchedulerImpl::FinalizeTask(Record& record)
{
    auto& task = *record.task;
    auto& result = task.result;
    if (result.status.ok()) {
        if (std::any_of(result.entryStatus.begin(), result.entryStatus.end(),
                        [](const Status& entry) { return !entry.ok(); })) {
            result.status.code = StatusCode::PARTIAL_FAILED;
        }
        if (result.queryResult) {
            auto& query = *result.queryResult;
            // All slices are back in input order. Count from the requested end without
            // changing the order or completeness of the per-key results.
            const auto count = query.exists.size();
            for (std::size_t pos = 0; pos < count; ++pos) {
                const auto i = task.queryMode == QueryMode::REVERSED ? count - 1 - pos : pos;
                if (!result.entryStatus[i].ok() || !query.exists[i]) {
                    if (!query.valueSizes.empty()) { query.valueSizes[i] = 0; }
                    continue;
                }
                if (task.queryMode == QueryMode::EXACT || query.matchedKeyCount == pos) {
                    ++query.matchedKeyCount;
                }
            }
        }
    }
    const auto id = task.taskId;
    record.snapshot.reset();
    record.result = std::move(result);
    {
        std::lock_guard lock(record.mutex);
        record.finalized = true;
        std::lock_guard registry(registryLock);
        // Serialize with scans that acquired the Task before dispatch failed.
        // Outstanding TaskRefs keep the IO and children valid through traversal.
        record.task.reset();
        if (record.consumed) { records.erase(id); }
        --active;
    }
    record.ready.notify_all();
    drained.notify_all();
}

bool Scheduler::Check(TaskId id)
{
    std::shared_ptr<SchedulerImpl::Record> record;
    {
        std::lock_guard lock(impl_->registryLock);
        auto it = impl_->records.find(id);
        if (it == impl_->records.end()) { return true; }
        record = it->second;
    }
    std::lock_guard lock(record->mutex);
    return record->consumed || record->finalized;
}

Status SchedulerImpl::ReadResult(TaskId id, std::uint64_t timeoutMs, bool wait, TaskResult& out)
{
    out = {};
    std::shared_ptr<Record> record;
    {
        std::lock_guard lock(registryLock);
        const auto it = records.find(id);
        if (it == records.end()) { return out.status = {StatusCode::TASK_NOT_FOUND, {}}; }
        record = it->second;
        if (!timeoutMs) { timeoutMs = defaultWaitMs; }
    }
    std::unique_lock lock(record->mutex);
    if (record->consumed) { return out.status = {StatusCode::TASK_NOT_FOUND, {}}; }
    if (wait && !record->finalized) {
        using namespace std::chrono;
        const auto now = steady_clock::now();
        const auto maxMs = duration_cast<milliseconds>(TimePoint::max() - now).count();
        const auto deadline = timeoutMs >= static_cast<std::uint64_t>(maxMs)
                                  ? TimePoint::max()
                                  : now + milliseconds(timeoutMs);
        record->ready.wait_until(lock, deadline,
                                 [&] { return record->finalized || record->consumed; });
        if (record->consumed) { return out.status = {StatusCode::TASK_NOT_FOUND, {}}; }
    }
    if (!record->finalized) {
        // Never read entryStatus here. Workers may still be writing individual entries.
        if (wait) { record->consumed = true; }
        return out.status = {wait ? StatusCode::TIMEOUT : StatusCode::IN_PROGRESS, {}};
    }
    record->consumed = true;
    out = std::move(record->result);
    lock.unlock();
    {
        std::lock_guard registry(registryLock);
        records.erase(id);
    }
    return out.status;
}

Status Scheduler::Wait(TaskId id, std::uint64_t timeoutMs, TaskResult& result)
{
    auto status = impl_->ReadResult(id, timeoutMs, true, result);
    if (metrics::IsEnabled()) {
        metrics::MetricUpdate updates[] = {
            {KV_METRIC("kv_client_wait_requests_total"), 1.0},
            {KV_METRIC("kv_client_wait_errors_total"),   1.0},
        };
        const bool success = status.ok() && result.status.ok();
        metrics::UpdateStats(updates, success ? std::size(updates) - 1 : std::size(updates));
    }
    return status;
}

Status Scheduler::GetFinished(const std::vector<TaskId>& ids, std::vector<TaskResult>& results)
{
    try {
        results.clear();
        results.resize(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            impl_->ReadResult(ids[i], 0, false, results[i]);
        }
        return Status::OK();
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
}

}  // namespace kvclient
