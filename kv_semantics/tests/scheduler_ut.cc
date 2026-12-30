// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <future>
#include "key_resolver.h"
#include "kvclient/router.h"
#include "kvclient/transport.h"
#include "scheduler/scheduler_impl.h"
#include "test_check.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

struct Fixture {
    Transport transport;
    ConnectionManager connections{transport};
    Scheduler scheduler{connections, transport};

    void Publish(GlobalEpoch epoch)
    {
        auto snapshot = std::make_shared<Snapshot>();
        snapshot->globalEpoch = epoch;
        snapshot->view.nodeViews[10].nodeId = 10;
        snapshot->view.kvnsViews[kv::HashNamespace("ns")] = {10};
        REQUIRE(Router::Build(snapshot->view, 1, snapshot->router).ok());
        REQUIRE(connections.NotifyViewUpdate(snapshot).ok());
    }
};

void TestAdmission()
{
    Fixture f;
    auto& s = f.scheduler;
    TaskId id{42};
    REQUIRE(s.DeleteAsync("ns", {CacheKey{}}, id).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(id == kv::kInvalidTaskId);
    kv::KvClientConfig config;
    config.maxInflightTasks = 0;
    REQUIRE(s.Start(config).ok());
    REQUIRE(s.Start(config).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(s.QueryAsync("", {CacheKey{}}, id).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(s.DeleteAsync("ns", {}, id).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(s.QueryAsync("ns", {CacheKey{}}, id, {}, static_cast<QueryMode>(255)).code ==
            StatusCode::UNSUPPORTED);
    REQUIRE(s.LoadAsyncWithConsistence("ns", {}, id).code == StatusCode::UNSUPPORTED);
    f.Publish(1);
    TaskResult result;
    KVBuffer entry{};
    REQUIRE(s.LoadAsync("ns", {entry}, id).ok());
    REQUIRE(s.Wait(id, 5000, result).code == StatusCode::BUFFER_NOT_REGISTERED);
    entry.buffer.handle = 1;
    REQUIRE(s.StoreAsync("ns", {entry}, id).ok());
    REQUIRE(s.Wait(id, 5000, result).code == StatusCode::INVALID_ARGUMENT);
    std::byte value{};
    entry.buffer.region.addr = reinterpret_cast<std::uintptr_t>(&value);
    entry.buffer.region.size = sizeof(value);
    IoContext fail;
    fail.prerequisite = [] { return Status{StatusCode::CANCELED, {}}; };
    REQUIRE(s.StoreAsync("ns", {entry}, id, fail).ok());
    REQUIRE(s.Wait(id, 5000, result).code == StatusCode::CANCELED);
    fail.prerequisite = []() -> Status { throw std::bad_alloc(); };
    REQUIRE(s.StoreAsync("ns", {entry}, id, fail).ok());
    REQUIRE(s.Wait(id, 5000, result).code == StatusCode::INTERNAL_ERROR);
    REQUIRE(s.LoadAsync("ns", {entry}, id).ok());
    REQUIRE(s.Wait(id, 5000, result).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(s.Stop().ok() && s.Stop().ok());
}

void TestSnapshotAtDequeue()
{
    Fixture f;
    f.Publish(5);
    auto& s = f.scheduler;
    kv::KvClientConfig config;
    config.maxInflightTasks = 3;
    REQUIRE(s.Start(config).ok());

    // Hold TaskLooper after the first snapshot is selected. Both following requests
    // are accepted before the new epoch is published, yet resolved against it.
    std::promise<void> entered;
    std::promise<void> resume;
    auto ready = resume.get_future();
    IoContext block;
    block.prerequisite = [&] {
        entered.set_value();
        ready.wait();
        return Status::OK();
    };
    TaskId first{}, latest{}, stale{}, extra{};
    REQUIRE(s.QueryAsync("ns", {CacheKey{}}, first, block, QueryMode::EXACT).ok());
    REQUIRE(entered.get_future().wait_for(5s) == std::future_status::ready);
    REQUIRE(s.DeleteAsync("ns", {CacheKey{}}, latest).ok());
    REQUIRE(s.QueryAsync("ns", {CacheKey{}}, stale, {{}, 5}).ok());
    REQUIRE(!s.Check(first));
    std::vector<TaskResult> results;
    REQUIRE(s.GetFinished({first, 0}, results).ok());
    REQUIRE(results.size() == 2 && results[0].status.code == StatusCode::IN_PROGRESS);
    REQUIRE(results[1].status.code == StatusCode::TASK_NOT_FOUND);
    f.Publish(6);
    resume.set_value();

    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!s.Check(stale)) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    // Results can stay in the registry while another task is accepted.
    REQUIRE(s.QueryAsync("ns", {CacheKey{}}, extra).ok());
    TaskResult extraResult;
    // The Transport stub rejects dispatch after admission.
    REQUIRE(s.Wait(extra, 5000, extraResult).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(extraResult.epoch == 6);
    REQUIRE(s.GetFinished({stale, latest, first, latest}, results).ok());
    REQUIRE(results.size() == 4);
    REQUIRE(results[0].status.code == StatusCode::NOT_FOUND &&
            results[0].epoch == kv::kInvalidEpoch);
    REQUIRE(results[1].status.code == StatusCode::RESOURCE_BUSY && results[1].epoch == 6);
    REQUIRE(results[2].status.code == StatusCode::RESOURCE_BUSY && results[2].epoch == 5);
    REQUIRE(results[3].status.code == StatusCode::TASK_NOT_FOUND);
    std::vector<TaskRef> pending{std::make_shared<Task>()};
    s.GetTasksForCompletion(pending);
    REQUIRE(pending.empty() && !s.TryRetireHead({}));
    REQUIRE(s.Stop().ok());
}

void TestTimeoutWhileBlocked()
{
    Fixture f;
    f.Publish(3);
    auto& s = f.scheduler;
    kv::KvClientConfig config;
    config.maxInflightTasks = 1;
    config.defaultWaitTimeoutMs = 1;
    REQUIRE(s.Start(config).ok());
    std::promise<void> resume;
    auto ready = resume.get_future();
    IoContext block;
    block.prerequisite = [&] {
        ready.wait();
        return Status::OK();
    };
    TaskId id{}, other{};
    TaskResult result;
    REQUIRE(s.QueryAsync("ns", {CacheKey{}}, id, block).ok());
    REQUIRE(s.Wait(id, 0, result).code == StatusCode::TIMEOUT);
    REQUIRE(s.Check(id) && s.Wait(id, 0, result).code == StatusCode::TASK_NOT_FOUND);
    REQUIRE(s.DeleteAsync("ns", {CacheKey{}}, other).ok());
    REQUIRE(other != id && !s.Check(other));
    resume.set_value();
    REQUIRE(s.Wait(other, 5000, result).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(s.Stop().ok());
}

void TestModelOffsets()
{
    Fixture f;
    SchedulerImpl scheduler(f.connections, f.transport);
    kv::KvClientConfig config;
    config.keyResolution.engine = kv::InferenceEngine::SGLANG;
    config.attrs = {
        {"model.name",             "glm-5.2" },
        {"model.base_kvns",        "cache"   },
        {"model.block_size",       "64"      },
        {"model.kv_cache_dtype",   "fp8_e4m3"},
        {"model.indexer_kv_dtype", "fp8_e4m3"}
    };
    scheduler.resolver = kv::CreateDefaultKeyResolver(config.keyResolution);
    std::array<std::byte, 8448> data{};
    KVBuffer entry;
    entry.key = CacheKey::FromString("model_block_cp0_pp0_indexer");
    entry.buffer.handle = 1;
    entry.buffer.region.addr = reinterpret_cast<std::uintptr_t>(data.data());
    entry.buffer.region.size = data.size();
    entry.offset = 16896;
    SchedulerImpl::Record record;
    record.task = std::make_shared<Task>();
    record.request.kvns = "cache";
    record.request.input = std::vector<KVBuffer>{entry};
    for (const bool mapping : {true, false}) {
        config.enableOffsetMapping = mapping;
        REQUIRE(
            kv::InitModelLayout(config, scheduler.sizes, scheduler.offsetMaps, scheduler.remapper)
                .ok());
        REQUIRE(scheduler.Resolve(record).ok());
        const auto& io = record.task->io.at(0);
        REQUIRE(io.kvns == kv::HashNamespace("cache_indexer_pp0"));
        REQUIRE(io.offset == (mapping ? 17408U : entry.offset));
        REQUIRE(io.buffer.region.addr == entry.buffer.region.addr);
        REQUIRE(std::get<std::vector<KVBuffer>>(record.request.input)[0].offset == entry.offset);
    }
}

void TestQueryCounts()
{
    Fixture f;
    SchedulerImpl scheduler(f.connections, f.transport);
    auto check = [&](QueryMode mode, std::uint32_t expected) {
        SchedulerImpl::Record record;
        record.task = std::make_shared<Task>();
        auto& task = *record.task;
        task.command = Command::Exist;
        task.queryMode = mode;
        auto& query = task.result.queryResult.emplace();
        query.exists = {1, 1, 1, 0, 1, 1};
        task.result.entryStatus.resize(query.exists.size(), Status::OK());
        // An error takes precedence over a hit bit and interrupts a contiguous run.
        task.result.entryStatus[1].code = StatusCode::IO_ERROR;
        scheduler.active = 1;
        scheduler.FinalizeTask(record);
        REQUIRE(!record.task && record.result.status.code == StatusCode::PARTIAL_FAILED);
        REQUIRE(record.result.queryResult->matchedKeyCount == expected);
    };
    check(QueryMode::PREFIX, 1);
    check(QueryMode::EXACT, 4);
    check(QueryMode::REVERSED, 2);
}

void TestOrderedCompletion()
{
    Fixture f;
    SchedulerImpl s(f.connections, f.transport);
    auto record = std::make_shared<SchedulerImpl::Record>();
    auto task = std::make_shared<Task>();
    record->task = task;
    std::weak_ptr<Task> execution = task;
    task->taskId = 19;
    task->command = Command::Exist;
    record->snapshot = std::make_shared<Snapshot>();
    auto& view = record->snapshot->view;
    view.nodeViews[10].nodeId = 10;
    view.nodeViews[11].nodeId = 11;
    view.kvnsViews = {
        {7, {10}},
        {9, {11}}
    };
    REQUIRE(Router::Build(view, 1, record->snapshot->router).ok());
    task->io.resize(4);
    for (std::size_t i = 0; i < task->io.size(); ++i) {
        task->io[i].kvns = i % 2 ? 9 : 7;
        task->io[i].key.front() = static_cast<std::byte>(i);
    }
    std::weak_ptr<const Snapshot> snapshot = record->snapshot;
    REQUIRE(s.Split(*record).ok());
    REQUIRE(task->subTasks.size() == 2);
    REQUIRE(task->subTasks[0].originalIndices == std::vector<std::size_t>({0, 2}));
    REQUIRE(task->subTasks[1].originalIndices == std::vector<std::size_t>({1, 3}));
    s.sendTasks.push_back(task);
    REQUIRE(!s.Retire(std::make_shared<Task>()));
    REQUIRE(s.Retire(task) && !s.Retire(task));
    s.active = 1;
    s.records.emplace(task->taskId, record);
    auto& query = task->result.queryResult.emplace();
    query.exists = {1, 1, 0, 0};
    query.valueSizes = {64, 128, 64, 128};
    // Transport reports only terminal results, including any BUSY left after a resend.
    task->result.entryStatus = {
        Status::OK(),
        Status::OK(),
        {StatusCode::CQE_RESOURCE_BUSY, {}},
        {StatusCode::IO_ERROR,          {}}
    };
    record->remaining = 2;
    auto stale = std::make_shared<Task>();
    stale->taskId = task->taskId;
    stale->command = task->command;
    stale->subTasks = std::vector<SubTask>(1);
    s.Complete({stale, 0});
    REQUIRE(record->remaining == 2);
    s.Complete({task, 1});
    REQUIRE(record->remaining == 1 && !record->finalized && s.active == 1);
    s.Complete({task, 0});
    REQUIRE(record->remaining == 0 && record->finalized && s.active == 0);
    // A traversal already in progress can finish, but waiting on the SDK result
    // must not extend the lifetime of either the snapshot or the execution.
    REQUIRE(snapshot.expired() && !record->task && task->subTasks.size() == 2);
    task.reset();
    REQUIRE(execution.expired() && s.records.size() == 1);
    TaskResult result;
    REQUIRE(s.ReadResult(19, 0, false, result).code == StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus[0].ok() && result.entryStatus[1].ok() &&
            result.entryStatus[2].code == StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(result.entryStatus[3].code == StatusCode::IO_ERROR);
    REQUIRE(result.queryResult && result.queryResult->matchedKeyCount == 2);
    REQUIRE(result.queryResult->valueSizes == std::vector<std::size_t>({64, 128, 0, 0}));
    REQUIRE(s.ReadResult(19, 0, false, result).code == StatusCode::TASK_NOT_FOUND);
}

}  // namespace

int main()
{
    TestAdmission();
    TestSnapshotAtDequeue();
    TestTimeoutWhileBlocked();
    TestModelOffsets();
    TestQueryCounts();
    TestOrderedCompletion();
}
