#include "demo/transport/Transport.h"

#include <algorithm>

#include "demo/common/Logger.h"
#include "demo/connection/ConnectionManager.h"
#include "demo/transport/CompletionLooper.h"
#include "demo/transport/InflightNodes.h"
#include "demo/transport/WorkerLooper.h"
#include "demo/transport/WriteRspLooper.h"

namespace kvclient {

Transport::Transport() = default;

Transport::~Transport() {
    stop();
}

Status Transport::init(const TransportConfig& config, ConnectionManager* connectionManager,
                       TransportProvider* provider) {
    if (connectionManager == nullptr || provider == nullptr) {
        LOG_ERROR("Transport init invalid args");
        return kFailed;
    }
    config_ = config;
    connectionManager_ = connectionManager;
    provider_ = provider;
    workerNum_ = config.io.workerNum();
    if (workerNum_ <= 0) {
        LOG_ERROR("Transport init invalid workerNum=%d", workerNum_);
        return kFailed;
    }

    // 1. 初始化 Provider（CPU-RoCE：初始化 SenderLooper、CQELooper）
    Status status = provider_->init(config_);
    if (status != kOk) {
        LOG_ERROR("Transport init provider failed");
        return kFailed;
    }

    // 2. 初始化 BufferManager（SendBuffer / WriteRspBuffer / RingBuffer）
    status = bufferManager_.init(provider_, config_.io, workerNum_);
    if (status != kOk) {
        LOG_ERROR("Transport init BufferManager failed");
        return kFailed;
    }

    // 3. 初始化 InflightNodes
    inflightNodes_ = std::make_unique<InflightNodes>(workerNum_, config_.io.maxInflightNode);

    // 4. 初始化 WorkerLooper 线程池（workerLooper 线程数 = send.core.num * prepare.cores.per.send.core）
    workers_.clear();
    workers_.reserve(workerNum_);
    for (int workerId = 0; workerId < workerNum_; ++workerId) {
        workers_.push_back(std::make_unique<WorkerLooper>(workerId, this, &bufferManager_, connectionManager_,
                                                          provider_, config_.io, inflightNodes_.get()));
    }

    // 5. 初始化 WriteRspLooper、CompletionLooper
    writeRspLooper_ = std::make_unique<WriteRspLooper>(this, &bufferManager_, connectionManager_, provider_,
                                                       config_.io);
    completionLooper_ = std::make_unique<CompletionLooper>(this);

    LOG_INFO("Transport init done: workerNum=%d batchIoNum=%d maxInflightNode=%d", workerNum_,
             config_.io.batchIoNum, config_.io.maxInflightNode);
    return kOk;
}

void Transport::start() {
    if (started_.exchange(true)) {
        return;
    }
    completionLooper_->start();
    writeRspLooper_->start();
    for (auto& worker : workers_) {
        worker->start();
    }
}

void Transport::stop() {
    if (!started_.exchange(false)) {
        return;
    }
    // 先唤醒可能阻塞在 InflightNodes 等待队列上的 worker，再停止各 Looper
    if (inflightNodes_) {
        inflightNodes_->shutdown();
    }
    for (auto& worker : workers_) {
        worker->stop();
    }
    if (writeRspLooper_) {
        writeRspLooper_->stop();
    }
    if (completionLooper_) {
        completionLooper_->stop();
    }
}

Status Transport::addSubTasks(const TaskPtr& task, const std::vector<SubTaskPtr>& subTasks) {
    if (!task) {
        return kFailed;
    }
    task->subTasks = subTasks;
    task->pendingSubTasks.store(static_cast<int>(subTasks.size()), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(taskMutex_);
        activeTasks_.push_back(task);
    }
    if (subTasks.empty()) {
        finalizeTask(task);
        return kOk;
    }
    // 将 Task 的所有 subTasks 加入 subTaskQueueList：
    // NodeId 按 workerLooper 数量取模，决定插入到 List 的哪个槽位
    for (const auto& subTask : subTasks) {
        if (!subTask) {
            continue;
        }
        int workerId = static_cast<int>(subTask->nodeId() % static_cast<NodeId>(workerNum_));
        workers_[workerId]->addSubTask(subTask->nodeId(), task, subTask);
    }
    return kOk;
}

void Transport::registerSubBatch(const SubBatchPtr& batch) {
    if (!batch) {
        return;
    }
    std::lock_guard<std::mutex> lock(batchMutex_);
    subBatches_[batch->id] = batch;
}

void Transport::onSubBatchResponse(uint64_t subBatchId, uint32_t status) {
    SubBatchPtr batch;
    {
        std::lock_guard<std::mutex> lock(batchMutex_);
        auto it = subBatches_.find(subBatchId);
        if (it != subBatches_.end()) {
            batch = it->second;
            subBatches_.erase(it);
        }
    }
    if (batch) {
        batch->complete(status);
    }
}

void Transport::reduceInflightNodeWQE(ConnectionId connectionId) {
    if (connectionManager_ == nullptr || inflightNodes_ == nullptr) {
        return;
    }
    NodeId nodeId = connectionManager_->getNodeId(connectionId);
    if (nodeId == kInvalidNodeId) {
        return;
    }
    inflightNodes_->reduceNodeWQE(nodeId, 1);
}

void Transport::completeSubTask(const TaskPtr& task, const SubTaskPtr& subTask) {
    if (!task || !subTask) {
        return;
    }
    if (!subTask->markCompleted()) {
        return;
    }
    // 释放 subTask 所有资源
    subTask->releaseResources();
    // task 的在处理 subTask 计数 -1
    int remaining = task->pendingSubTasks.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (remaining == 0) {
        // 当前是最后一个 subTask，finalizeTask 返回 Task 结果
        finalizeTask(task);
    }
}

void Transport::finalizeTask(const TaskPtr& task) {
    if (!task) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(taskMutex_);
        activeTasks_.erase(std::remove(activeTasks_.begin(), activeTasks_.end(), task), activeTasks_.end());
    }
    TaskResult result;
    result.taskId = task->id();
    result.entryStatuses = task->entryStatus();
    bool allSuccess = true;
    for (EntryStatus status : result.entryStatuses) {
        if (status != EntryStatus::Success) {
            allSuccess = false;
            break;
        }
    }
    result.status = allSuccess ? kOk : kFailed;
    task->invokeCallback(result);
}

std::vector<TaskPtr> Transport::getActiveTasks() {
    std::lock_guard<std::mutex> lock(taskMutex_);
    return activeTasks_;
}

void Transport::abortTask(TaskId taskId) {
    TaskPtr task;
    {
        std::lock_guard<std::mutex> lock(taskMutex_);
        for (const auto& candidate : activeTasks_) {
            if (candidate->id() == taskId) {
                task = candidate;
                break;
            }
        }
    }
    if (!task) {
        return;
    }
    if (task->aborted.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    // 未完成的 key 标记为超时
    for (EntryStatus& status : task->entryStatus()) {
        if (status == EntryStatus::Init) {
            status = EntryStatus::Timeout;
        }
    }
    // 清理各 worker 上的待发送数据
    for (auto& worker : workers_) {
        worker->purgeTask(taskId);
    }
    // 中止剩余 key；没有在飞 batch 的 subTask 直接完成
    for (const auto& subTask : task->subTasks) {
        if (!subTask || subTask->completed()) {
            continue;
        }
        subTask->abortRemainingKeys();
        if (subTask->pendingBatchCount() == 0) {
            completeSubTask(task, subTask);
        }
    }
}

} // namespace kvclient
