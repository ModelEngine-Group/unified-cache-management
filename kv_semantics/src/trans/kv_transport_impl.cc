/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include "kv_transport_impl.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include "conn/connection_manager.h"
#include "kv_transport.h"
#include "logger.h"
#include "runtime/device.h"
#include "trans_provider.h"
#include "utils/trans_config_utils.h"

namespace kv {

namespace {

std::chrono::steady_clock::time_point TaskDeadline(std::uint64_t timeoutMs)
{
    if (timeoutMs == 0) { return std::chrono::steady_clock::time_point::max(); }
    return std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
}

}  // namespace

AsuTransportImpl::AsuTransportImpl() = default;

AsuTransportImpl::~AsuTransportImpl() { Shutdown(); }

Status AsuTransportImpl::Init(const std::string& configPath,
                              std::shared_ptr<TransProvider> transProvider)
{
    TransportConfig config;
    auto status = LoadTransportConfig(configPath, config);
    if (!status.ok()) { return status; }
    return Init(config, std::move(transProvider));
}

Status AsuTransportImpl::Init(const TransportConfig& config,
                              std::shared_ptr<TransProvider> transProvider)
{
    KV_DEBUG("AsuTransportImpl::Init start");
    if (worker_.joinable()) {
        KV_DEBUG("AsuTransportImpl::Init already initialized");
        return Status::OK();
    }
    config_ = config;
    transProvider_ = std::move(transProvider);
    // Legacy→structured sync, mirroring the two config-file loaders
    // (LoadTransportConfig / KvClientConfig::LoadFromFile): a programmatically
    // set TransportConfig.maxErrorCount stays effective for the config-driven
    // ConnectionManager, which reads connection.maxErrorCount. When the legacy
    // field was not explicitly set (still at its own default), the structured
    // field mirrors back so the checks below stay coherent.
    if (config_.maxErrorCount != TransportConfig{}.maxErrorCount) {
        config_.connection.maxErrorCount = config_.maxErrorCount;
    } else {
        config_.maxErrorCount = config_.connection.maxErrorCount;
    }
    if (config_.maxErrorCount == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "maxErrorCount must be greater than 0");
    }
    if (config_.completionPollSpinLimit == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "completionPollSpinLimit must be greater than 0");
    }
    // Structured connection-reliability sections: illegal values are rejected
    // with INVALID_ARGUMENT instead of silent fallback.
    if (auto status = config_.retry.Validate(); !status.ok()) { return status; }
    if (auto status = config_.recovery.Validate(); !status.ok()) { return status; }
    if (auto status = config_.connection.Validate(); !status.ok()) { return status; }

    if (!transProvider_) {
        KV_ERROR("AsuTransportImpl::Init: TransProvider is null");
        return Status::Error(StatusCode::NOT_INITIALIZED, "TransProvider is null");
    }

    std::string localIp;
    auto it = config_.attrs.find("localIp");
    if (it != config_.attrs.end()) { localIp = it->second; }

    connManager_.reset();
    connManager_ = std::make_unique<ConnectionManager>(*transProvider_, localIp, config_);

    const std::uint32_t qp_num = config_.qpNum;
    KV_DEBUG("AsuTransportImpl::Init endpoints={} qp_num={}", config_.endpoints.size(), qp_num);
    for (const auto& ep : config_.endpoints) {
        auto s = connManager_->AddGroup(ep, qp_num);
        if (!s.ok()) {
            KV_DEBUG("AsuTransportImpl::Init AddGroup FAILED: {}", s.message);
            const auto shutdownStatus = Shutdown();
            if (!shutdownStatus.ok()) {
                KV_WARN(
                    "AsuTransportImpl::Init cleanup failed after AddGroup failure: code={} "
                    "message={}",
                    static_cast<int>(shutdownStatus.code), shutdownStatus.message);
            }
            return s;
        }
    }

    const auto serverCapabilities = connManager_->GetServerCapabilities();
    for (std::size_t index = 0; index < serverCapabilities.size(); ++index) {
        const auto& capabilities = serverCapabilities[index];
        KV_INFO(
            "AsuTransportImpl::Init ServerKvCapabilities group={} queueNum={} ioQueueDepth={} "
            "ioQueueKeyConcurrency={} connectionKeyConcurrency={} singleValueMaxBytes={} "
            "batchValueMaxBytes={} batchStoreKeys={} batchLoadKeys={} deleteKeys={} "
            "queryKeys={} keyLength={} kvCapabilities={}",
            index, capabilities.queueNum, capabilities.ioQueueDepth,
            capabilities.ioQueueKeyConcurrency, capabilities.connectionKeyConcurrency,
            capabilities.singleValueMaxBytes, capabilities.batchValueMaxBytes,
            capabilities.batchStoreKeys, capabilities.batchLoadKeys, capabilities.deleteKeys,
            capabilities.queryKeys, capabilities.keyLength, capabilities.kvCapabilities);
        auto applyCapLimit = [](const char* name, auto& cfgField, auto capValue) {
            if (capValue == 0) { return; }
            const auto limit = static_cast<std::size_t>(capValue);
            if (limit >= cfgField) { return; }
            KV_WARN_UNLIMITED(
                "AsuTransportImpl::Init {} lowered to {} from the configured {} by the store "
                "capability",
                name, limit, cfgField);
            cfgField = limit;
        };
        applyCapLimit("batchStoreIoNum", config_.batchStoreIoNum, capabilities.batchStoreKeys);
        applyCapLimit("batchLoadIoNum", config_.batchLoadIoNum, capabilities.batchLoadKeys);
        applyCapLimit("deleteIoNum", config_.deleteIoNum, capabilities.deleteKeys);
        applyCapLimit("queryIoNum", config_.queryIoNum, capabilities.queryKeys);
    }
    KV_INFO("AsuTransportImpl::Init effective batch limits: store={} load={} delete={} query={}",
            config_.batchStoreIoNum, config_.batchLoadIoNum, config_.deleteIoNum,
            config_.queryIoNum);

    for (const auto& cap : serverCapabilities) {
        if (cap.batchValueMaxBytes != 0 &&
            (batchValueMaxBytes_ == 0 || cap.batchValueMaxBytes < batchValueMaxBytes_)) {
            batchValueMaxBytes_ = cap.batchValueMaxBytes;
        }
        if (cap.singleValueMaxBytes != 0 &&
            (singleValueMaxBytes_ == 0 || cap.singleValueMaxBytes < singleValueMaxBytes_)) {
            singleValueMaxBytes_ = cap.singleValueMaxBytes;
        }
    }

    connManager_->StartRecoverLoop();

    taskExecutor_ = std::make_unique<TransportTaskExecutor>(config_, transProvider_, connManager_);
    auto status = taskExecutor_->Init();
    if (!status.ok()) {
        const auto shutdownStatus = Shutdown();
        if (!shutdownStatus.ok()) {
            KV_WARN(
                "AsuTransportImpl::Init cleanup failed after task executor initialization "
                "failure: code={} message={}",
                static_cast<int>(shutdownStatus.code), shutdownStatus.message);
        }
        return status;
    }
    auto queueDepth = std::max<std::size_t>(2, static_cast<std::size_t>(config_.maxInflightTasks));
    executeQueue_.Setup(queueDepth + 1);
    retryQueue_.Setup(queueDepth + 1);
    stopWorker_.store(false, std::memory_order_release);
    stopCompletionWorker_.store(false, std::memory_order_release);
    stopRetryWorker_.store(false, std::memory_order_release);
    worker_ = std::thread(&AsuTransportImpl::WorkerLoop, this);
    completionWorker_ = std::thread(&AsuTransportImpl::CompletionLoop, this);
    retryWorker_ = std::thread(&AsuTransportImpl::RetryWorkerLoop, this);
    KV_DEBUG("AsuTransportImpl::Init OK: queueDepth={}", queueDepth);
    return Status::OK();
}

Status AsuTransportImpl::Shutdown()
{
    Status finalStatus = Status::OK();
    {
        std::lock_guard<std::mutex> lock(producerMu_);
        stopWorker_.store(true, std::memory_order_release);
    }
    workerCv_.notify_one();

    if (worker_.joinable()) { worker_.join(); }

    if (completionWorker_.joinable() && config_.timeoutMs != 0) {
        bool hasInflightTask = false;
        for (const auto& ctx : taskManager_.GetAll()) {
            if (ctx != nullptr &&
                ctx->state.load(std::memory_order_acquire) == TransportTaskState::INFLIGHT) {
                hasInflightTask = true;
                break;
            }
        }
        if (hasInflightTask) {
            std::this_thread::sleep_for(std::chrono::milliseconds(config_.timeoutMs));
        }
    }

    stopCompletionWorker_.store(true, std::memory_order_release);
    if (completionWorker_.joinable()) { completionWorker_.join(); }

    // The completion loop is the only retry producer; stop it before draining
    // the retry worker. Tasks still queued for retry are canceled below like
    // every other unfinished task.
    stopRetryWorker_.store(true, std::memory_order_release);
    if (retryWorker_.joinable()) { retryWorker_.join(); }

    for (const auto& ctx : taskManager_.GetAll()) {
        if (ctx == nullptr) { continue; }
        if (!taskExecutor_->Cancel(ctx)) { continue; }
        taskManager_.NotifyCompletion(ctx);
    }
    for (const auto& ctx : taskManager_.GetAll()) {
        if (ctx != nullptr) { (void)taskManager_.Remove(ctx->taskId); }
    }
    if (taskExecutor_) {
        const auto status = taskExecutor_->Shutdown();
        if (!status.ok()) {
            if (finalStatus.ok()) { finalStatus = status; }
        } else {
            taskExecutor_.reset();
        }
    }

    if (connManager_) {
        auto status = connManager_->Shutdown();
        if (!status.ok() && finalStatus.ok()) { finalStatus = status; }
        connManager_.reset();
    }

    KV_DEBUG("AsuTransportImpl::Shutdown OK");
    return finalStatus;
}

Status AsuTransportImpl::CheckHealth()
{
    if (!worker_.joinable() || !completionWorker_.joinable()) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "transport worker is not running");
    }
    return Status::OK();
}

Status AsuTransportImpl::GetConnectionHealth(NodeHealthSnapshot& snapshot)
{
    if (!connManager_) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "transport is not initialized");
    }
    connManager_->GetHealthSnapshot(snapshot);
    return Status::OK();
}

Status AsuTransportImpl::UpdateEndpoints(const std::vector<NodeEndpoint>& toAdd,
                                         const std::vector<NodeEndpoint>& toRemove,
                                         UpdateResult& result)
{
    if (!connManager_) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "transport is not initialized");
    }
    return connManager_->UpdateGroups(toAdd, toRemove, result);
}

std::future<UpdateResult> AsuTransportImpl::UpdateEndpointsAsync(
    const std::vector<NodeEndpoint>& toAdd, const std::vector<NodeEndpoint>& toRemove)
{
    if (!connManager_) {
        std::promise<UpdateResult> completion;
        UpdateResult result;
        result.status = Status::Error(StatusCode::NOT_INITIALIZED, "transport is not initialized");
        completion.set_value(std::move(result));
        return completion.get_future();
    }
    return connManager_->UpdateGroupsAsync(toAdd, toRemove);
}

Status AsuTransportImpl::Submit(const TransportTaskPtr& task)
{
    if (!task) { return Status::Error(StatusCode::INVALID_ARGUMENT, "transport task is null"); }
    const auto entryCount = IsEntryBatchOp(task->opType) ? task->entries.size() : task->keys.size();
    task->entryStatus.assign(entryCount, Status::OK());
    // The task total deadline comes from the structured RetryConfig section;
    // the client Wait timeout is a separate concept.

    if (IsEntryBatchOp(task->opType) && !task->entries.empty()) {
        const std::uint64_t mdtsBytes =
            (task->opType == AsuOpType::BATCH_STORE || task->opType == AsuOpType::BATCH_LOAD)
                ? batchValueMaxBytes_
                : singleValueMaxBytes_;
        if (mdtsBytes != 0) {
            for (std::size_t i = 0; i < task->entries.size(); ++i) {
                const auto& entry = task->entries[i];
                const std::uint64_t valueBytes = entry.buffer.region.size;
                if (valueBytes > mdtsBytes) {
                    KV_WARN(
                        "AsuTransportImpl::Submit: entry[{}] value size {} exceeds "
                        "server mdts limit {} (bsr_mdts), rejecting early",
                        i, valueBytes, mdtsBytes);
                    task->entryStatus[i] =
                        Status::Error(StatusCode::INVALID_ARGUMENT,
                                      "value size exceeds server mdts limit (bsr_mdts)");
                }
            }
            bool allExceed = true;
            for (const auto& s : task->entryStatus) {
                if (s.ok()) {
                    allExceed = false;
                    break;
                }
            }
            if (allExceed) {
                task->finalStatus =
                    Status::Error(StatusCode::INVALID_ARGUMENT,
                                  "all entries exceed server mdts limit (bsr_mdts)");
                return task->finalStatus;
            }
        }
    }

    task->deadline = TaskDeadline(config_.retry.taskTimeoutMs);
    return SubmitTask(task);
}

Status AsuTransportImpl::Cancel(TaskId taskId)
{
    auto ctx = taskManager_.Get(taskId);
    if (!ctx) { return Status::Error(StatusCode::TASK_NOT_FOUND, "transport task not found"); }

    if (!taskExecutor_->Cancel(ctx)) { return Status::OK(); }
    taskManager_.NotifyCompletion(ctx);
    return Status::OK();
}

Status AsuTransportImpl::SubmitTask(const TransportTaskPtr& task)
{
    std::lock_guard<std::mutex> lock(producerMu_);
    if (stopWorker_.load(std::memory_order_acquire) || !worker_.joinable()) {
        task->taskId = kInvalidTaskId;
        return Status::Error(StatusCode::NOT_INITIALIZED, "transport is not accepting tasks");
    }

    TaskId taskId = kInvalidTaskId;
    task->submittedAt = std::chrono::steady_clock::now();
    auto status = taskManager_.Submit(task, taskId);
    if (!status.ok()) { return status; }

    auto submittedTask = taskManager_.Get(taskId);
    if (!submittedTask) {
        task->taskId = kInvalidTaskId;
        return Status::Error(StatusCode::INTERNAL_ERROR, "transport task disappeared after submit");
    }

    if (!executeQueue_.TryPush(std::move(submittedTask))) {
        taskManager_.Remove(taskId);
        task->taskId = kInvalidTaskId;
        return Status::Error(StatusCode::RESOURCE_BUSY, "transport task queue is full");
    }
    workerCv_.notify_one();
    return Status::OK();
}

void AsuTransportImpl::WorkerLoop()
{
    // Task execution calls into the provider on this thread, so bind the
    // configured device here instead of relying on whatever device the thread
    // inherited from its creator.
    if (config_.deviceId >= 0) {
        runtime::Device device;
        const auto setupStatus = device.Setup(config_.deviceId);
        if (!setupStatus.ok()) {
            KV_WARN(
                "AsuTransportImpl::WorkerLoop device binding failed: device_id={} code={} "
                "message={}",
                config_.deviceId, static_cast<int>(setupStatus.code), setupStatus.message);
        }
    }

    executeQueue_.ConsumerLoop(stopWorker_, producerMu_, workerCv_, [this](TransportTaskPtr task) {
        if (!task) { return; }
        if (taskExecutor_->Execute(task)) { taskManager_.NotifyCompletion(task); }
    });
}

void AsuTransportImpl::CompletionLoop()
{
    std::size_t noCompletionRounds = 0;

    while (!stopCompletionWorker_.load(std::memory_order_acquire)) {
        // A provider that owns a completion queue publishes its finished IO into
        // the flag buffers here, before the tasks are polled; doing it even while
        // no task is in flight keeps the receive ring drained.
        transProvider_->PollCompletion();

        const auto tasks = taskManager_.GetAll();
        if (tasks.empty()) {
            noCompletionRounds = 0;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }

        bool completedTask = false;
        for (const auto& ctx : tasks) {
            // RETRY_BACKOFF 驱动：只做到期检测与派发，重试的 provider Send 在
            // 专用 retry worker 上执行（非阻塞，禁止在共享线程内 sleep 退避或
            // 直接跑 Send——Send 慢路径会队头阻塞所有任务的 CQE 轮询）。
            if (taskExecutor_->HasRetryWork(ctx)) {
                (void)retryQueue_.TryPush(TransportTaskPtr{ctx});
            }
            if (taskExecutor_->Poll(ctx)) {
                taskManager_.NotifyCompletion(ctx);
                completedTask = true;
            }
        }

        if (completedTask) {
            noCompletionRounds = 0;
        } else if (++noCompletionRounds >= config_.completionPollSpinLimit) {
            noCompletionRounds = 0;
            std::this_thread::yield();
        }
    }
}

void AsuTransportImpl::RetryWorkerLoop()
{
    // Retry execution calls into the provider (Send) on this thread, so bind
    // the configured device here like WorkerLoop does; otherwise a provider
    // whose API needs the caller's device/context fails on this thread.
    if (config_.deviceId >= 0) {
        runtime::Device device;
        const auto setupStatus = device.Setup(config_.deviceId);
        if (!setupStatus.ok()) {
            KV_WARN(
                "AsuTransportImpl::RetryWorkerLoop device binding failed: device_id={} code={} "
                "message={}",
                config_.deviceId, static_cast<int>(setupStatus.code), setupStatus.message);
        }
    }

    // TryPush failure (queue full) is benign: the completion loop re-detects
    // the due retry on its next round and enqueues it again.
    retryQueue_.ConsumerLoop(stopRetryWorker_, [this](TransportTaskPtr task) {
        if (!task) { return; }
        taskExecutor_->ExecuteRetry(task);
    });
}

void AsuTransportImpl::SetTransProvider(std::shared_ptr<TransProvider> provider)
{
    transProvider_ = std::move(provider);
}

std::unique_ptr<AsuTransport> CreateAsuTransport() { return std::make_unique<AsuTransportImpl>(); }

extern "C" std::unique_ptr<AsuTransport> UcmAsuCreateAsuTransport() { return CreateAsuTransport(); }

}  // namespace kv
