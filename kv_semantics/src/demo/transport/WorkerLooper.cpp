#include "demo/transport/WorkerLooper.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

#include "demo/common/AtomicUtil.h"
#include "demo/common/Logger.h"
#include "demo/transport/Transport.h"

namespace kvclient {

WorkerLooper::WorkerLooper(int workerId, Transport* transport, BufferManager* bufferManager,
                           ConnectionManager* connectionManager, TransportProvider* provider,
                           const IOConfig& ioConfig, InflightNodes* inflightNodes)
    : workerId_(workerId),
      transport_(transport),
      bufferManager_(bufferManager),
      connectionManager_(connectionManager),
      provider_(provider),
      ioConfig_(ioConfig),
      inflightNodes_(inflightNodes),
      workerNum_(ioConfig.workerNum()),
      seed_(static_cast<uint32_t>(workerId) * 0x9E3779B9u + 0x1234567u),
      rng_(seed_) {}

WorkerLooper::~WorkerLooper() {
    stop();
}

void WorkerLooper::start() {
    if (running_.exchange(true)) {
        return;
    }
    thread_ = std::thread(&WorkerLooper::run, this);
}

void WorkerLooper::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void WorkerLooper::addSubTask(NodeId nodeId, const TaskPtr& task, const SubTaskPtr& subTask) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        subTaskQueues_[nodeId].addSubTask(subTask);
        bool exists = false;
        for (const auto& queued : sendTasks_) {
            if (queued->id() == task->id()) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            sendTasks_.push_back(task);
        }
    }
    cv_.notify_one();
}

void WorkerLooper::purgeTask(TaskId taskId) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [nodeId, queue] : subTaskQueues_) {
            queue.purgeTask(taskId);
        }
        sendTasks_.erase(std::remove_if(sendTasks_.begin(), sendTasks_.end(),
                                        [taskId](const TaskPtr& task) { return task->id() == taskId; }),
                         sendTasks_.end());
        if (curTask_ && curTask_->id() == taskId) {
            curTask_.reset();
        }
    }
    errorTasks_.removeTask(taskId);
    rescanTasks_.removeTask(taskId);
}

bool WorkerLooper::idle() const {
    return !hasAnyPendingWork();
}

bool WorkerLooper::hasAnyPendingWork() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !sendTasks_.empty() || !rescanTasks_.empty() || !errorTasks_.empty();
}

void WorkerLooper::run() {
    LOG_DEBUG("WorkerLooper %d started", workerId_);
    while (running_.load(std::memory_order_acquire)) {
        if (!hasAnyPendingWork()) {
            // 没有待处理工作时，尝试释放在飞 node，并封存下发当前未写满的 SGEGroup
            releaseIdleNodes();
            flushGroupIfNeeded();
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::milliseconds(1), [this] {
                return !running_.load(std::memory_order_acquire) || !sendTasks_.empty() ||
                       !rescanTasks_.empty() || !errorTasks_.empty();
            });
            continue;
        }

        checkErrorTaskTimeout();

        bool groupFull = false;
        bool didWork = processRound(groupFull);
        LOG_DEBUG("WorkerLooper %d round done didWork=%d groupFull=%d", workerId_, didWork, groupFull);
        // 释放在飞 WQE 已清零且无待发送 key 的 node，避免占满 max.inflight.node
        releaseIdleNodes();
        if (groupFull) {
            flushGroup();
            continue;
        }

        bool noMoreWork;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            noMoreWork = sendTasks_.empty() && rescanTasks_.empty() && errorTasks_.empty();
        }
        if (noMoreWork) {
            flushGroup();
        } else if (!didWork) {
            // 本轮无进展（QP inflight / 在飞 node 暂时耗尽等）：若当前 SGEGroup 已有内容，
            // 需要先 seal 下发，否则已占用 inflight 的 SGE 无法发出、回包无法回收 inflight
            if (hasSGEGroup_ && curSGEGroup_.curAllocSlot > 0) {
                flushGroup();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }
    flushGroupIfNeeded();
}

bool WorkerLooper::processRound(bool& groupFull) {
    bool didWork = false;

    // 1. rescanTasks：在 inflightNodes 中但当前无可用 inflight 的 nodes，优先重扫描
    if (!rescanTasks_.empty()) {
        if (processRescanNodes(groupFull)) {
            didWork = true;
        }
        if (groupFull) {
            return didWork;
        }
    }

    // 2. errorTasks：优先按 errorTasks 的顺序遍历 subTaskQueue
    if (!errorTasks_.empty()) {
        auto entries = errorTasks_.snapshot();
        for (const auto& entry : entries) {
            TaskId taskId = entry.first;
            for (NodeId nodeId : entry.second) {
                if (!running_.load(std::memory_order_acquire)) {
                    return didWork;
                }
                if (processErrorNode(taskId, nodeId, groupFull)) {
                    didWork = true;
                }
                if (groupFull) {
                    return didWork;
                }
            }
        }
    }

    // 3. 按固定随机种子打散后的 nodeList 遍历 subTaskQueue
    TaskPtr task = pickCurTask();
    if (!task) {
        return didWork;
    }
    std::vector<NodeId> nodeList;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        nodeList = curNodeList_;
    }
    for (NodeId nodeId : nodeList) {
        if (!running_.load(std::memory_order_acquire)) {
            return didWork;
        }
        bool frontMatches = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = subTaskQueues_.find(nodeId);
            if (it != subTaskQueues_.end() && !it->second.empty() &&
                it->second.frontTaskId() == task->id()) {
                frontMatches = true;
            }
        }
        // 判断当前 Node 的 subTask 的 taskId 是否 == curTask 的 Id；不相同则遍历下一个 Node
        if (!frontMatches) {
            continue;
        }
        // 对上一个 Task 的 ErrorTasks / RescanTasks 还没处理完的 node 跳过
        if (isNodeBlockedByOtherTask(nodeId, task->id())) {
            continue;
        }
        // rescanTasks 中的 node 本轮已在步骤 1 处理过，避免重复处理
        if (rescanTasks_.hasNode(nodeId)) {
            continue;
        }
        // 记录当前 Task 遍历的首 node 与当前 node
        if (headNodeId_ == kInvalidNodeId) {
            headNodeId_ = nodeId;
        }
        tailNodeId_ = nodeId;
        if (processTaskNode(nodeId, task->id(), groupFull)) {
            didWork = true;
        }
        if (groupFull) {
            return didWork;
        }
    }

    // 4. 当前 Task 在本 worker 的所有 subTask 是否已全部组包
    bool taskDone = true;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [nodeId, queue] : subTaskQueues_) {
            if (queue.hasRemainingKeysForTask(task->id())) {
                taskDone = false;
                break;
            }
        }
        if (taskDone && !sendTasks_.empty() && sendTasks_.front() == task) {
            sendTasks_.pop_front();
            curTask_.reset();
        }
    }
    if (taskDone) {
        didWork = true;
    }
    return didWork;
}

bool WorkerLooper::processRescanNodes(bool& groupFull) {
    bool didWork = false;
    auto entries = rescanTasks_.getAllNodes();
    for (const auto& entry : entries) {
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        if (processRescanNode(entry.first, entry.second, groupFull)) {
            didWork = true;
        }
        if (groupFull) {
            break;
        }
    }
    return didWork;
}

bool WorkerLooper::processRescanNode(TaskId taskId, NodeId nodeId, bool& groupFull) {
    if (!hasRemainingKeysForTask(nodeId, taskId)) {
        rescanTasks_.removeNode(taskId, nodeId);
        return false;
    }
    InflightNode* node = inflightNodes_->get(nodeId);
    if (node == nullptr) {
        rescanTasks_.removeNode(taskId, nodeId);
        errorTasks_.addNode(taskId, nodeId);
        return false;
    }
    if (!connectionManager_->hasAvailableConnection(nodeId)) {
        // 无可用 Connection：当前 node 的在飞 WQE 为 0 时，说明在飞 IO 均处理完但连接不正常
        if (node->wqeNum.load(std::memory_order_acquire) == 0) {
            inflightNodes_->release(nodeId);
            rescanTasks_.removeNode(taskId, nodeId);
            errorTasks_.addNode(taskId, nodeId);
        }
        return false;
    }
    bool built = buildSubBatches(nodeId, groupFull);
    if (groupFull) {
        return built;
    }
    if (!hasRemainingKeysForTask(nodeId, taskId)) {
        rescanTasks_.removeNode(taskId, nodeId);
    }
    return built;
}

bool WorkerLooper::processErrorNode(TaskId taskId, NodeId nodeId, bool& groupFull) {
    if (!hasRemainingKeysForTask(nodeId, taskId)) {
        errorTasks_.removeNode(taskId, nodeId);
        return false;
    }
    if (inflightNodes_->allocate(nodeId, true, workerId_) != kOk) {
        return false;
    }
    if (!connectionManager_->hasAvailableConnection(nodeId)) {
        InflightNode* node = inflightNodes_->get(nodeId);
        if (node != nullptr && node->wqeNum.load(std::memory_order_acquire) > 0) {
            // 仍有在飞 IO 未完成，转为 rescanTasks 等待 QP inflight 回收
            errorTasks_.removeNode(taskId, nodeId);
            rescanTasks_.addNode(taskId, nodeId);
            return false;
        }
        if (node != nullptr) {
            inflightNodes_->release(nodeId);
        }
        return false;
    }
    errorTasks_.removeNode(taskId, nodeId);
    bool built = buildSubBatches(nodeId, groupFull);
    if (groupFull) {
        return built;
    }
    if (hasRemainingKeysForTask(nodeId, taskId)) {
        rescanTasks_.addNode(taskId, nodeId);
    }
    return built;
}

bool WorkerLooper::processTaskNode(NodeId nodeId, TaskId taskId, bool& groupFull) {
    // 调 InflightNodes 的 allocate 占用在飞 node 数；rescanTasks 不为空时 tryOnce=true
    bool tryOnce = !rescanTasks_.empty();
    if (inflightNodes_->allocate(nodeId, tryOnce, workerId_) != kOk) {
        // tryOnce 占用失败：优先遍历 rescanTasks 中的 Node，扫描完后再阻塞占用
        processRescanNodes(groupFull);
        if (groupFull) {
            return false;
        }
        if (inflightNodes_->allocate(nodeId, false, workerId_) != kOk) {
            return false;
        }
    }

    // 判断当前 ConnectionGroup 中是否有可用 Connection
    if (!connectionManager_->hasAvailableConnection(nodeId)) {
        InflightNode* node = inflightNodes_->get(nodeId);
        if (node != nullptr && node->wqeNum.load(std::memory_order_acquire) > 0) {
            // 仍有在飞 IO 未完成（QP inflight 暂时耗尽），放入 rescanTasks 等待回收
            rescanTasks_.addNode(taskId, nodeId);
            return false;
        }
        if (node != nullptr) {
            inflightNodes_->release(nodeId);
        }
        errorTasks_.addNode(taskId, nodeId);
        return false;
    }

    bool built = buildSubBatches(nodeId, groupFull);
    if (groupFull) {
        return built;
    }
    if (hasRemainingKeysForTask(nodeId, taskId)) {
        // 当前 Node 的 curTask 的 subTask 没有处理完，把 node 放入 rescanTasks
        rescanTasks_.addNode(taskId, nodeId);
    } else {
        rescanTasks_.removeNode(taskId, nodeId);
        errorTasks_.removeNode(taskId, nodeId);
    }
    return built;
}

bool WorkerLooper::buildSubBatches(NodeId nodeId, bool& groupFull) {
    bool builtAny = false;
    while (running_.load(std::memory_order_acquire) && !groupFull) {
        if (!connectionManager_->hasAvailableConnection(nodeId)) {
            break;
        }
        // 调 CM 的 selectConnection 选出 inflight 数最多的 Connection
        Connection* connection = connectionManager_->selectConnection(nodeId);
        if (connection == nullptr) {
            break;
        }
        int batchIoNum = ioConfig_.batchIoNum;
        // 调 Connection 的 selectQP(batch.io.num)，记录 ioNum = min(batch.io.num, QPHandler.getAvailableInflight)
        QPHandler* qp = connection->selectQP(batchIoNum);
        if (qp == nullptr) {
            break;
        }
        int ioNum = std::min(batchIoNum, qp->getAvailableInflight());
        if (ioNum <= 0) {
            break;
        }

        // 从 Node 的 subTask 队列里取 ioNum 个 keys（不足合批 / 过多拆批）
        std::vector<SubTaskPart> parts;
        int realIONum = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = subTaskQueues_.find(nodeId);
            if (it == subTaskQueues_.end()) {
                break;
            }
            realIONum = it->second.take(ioNum, parts);
        }
        if (realIONum <= 0) {
            break;
        }

        // 调 QPHandler 的 consumeInflightIO(realIONum) 扣减 inflight 数
        int consumeStatus = qp->consumeInflightIO(realIONum);
        if (consumeStatus < 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = subTaskQueues_.find(nodeId);
            if (it != subTaskQueues_.end()) {
                it->second.putBack(parts);
            }
            break;
        }
        bool signaled = (consumeStatus == kSignaled);

        auto rollback = [&]() {
            qp->releaseInflightIO(realIONum);
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = subTaskQueues_.find(nodeId);
            if (it != subTaskQueues_.end()) {
                it->second.putBack(parts);
            }
        };

        // 申请 SGEGroup（如果 curSGEGroup 为空，调 BufferManager 的 allocateSGEGroup）
        if (!ensureSGEGroup()) {
            rollback();
            break;
        }
        if (curSGEGroup_.curAllocSlot >= kMaxSGEsPerGroup) {
            groupFull = true;
            rollback();
            break;
        }

        // 调 BufferManager 的 allocateSGEBuffer 给 subBatch 申请一个 SGEBuffer
        std::vector<SGEBuffer> buffers;
        Status allocStatus = bufferManager_->allocateSGEBuffer(curSGEGroup_.id, 1, buffers);
        if (allocStatus == kFailed || buffers.empty()) {
            rollback();
            // 可用 inflightWQE 不足：当前 SGEGroup 已有内容时先 seal 下发以回收 WQE
            if (curSGEGroup_.curAllocSlot > 0) {
                groupFull = true;
            }
            break;
        }
        SGEBuffer sge = buffers[0];
        curSGEGroup_.curAllocSlot = sge.id + 1;

        // 构造 subBatch
        auto batch = std::make_shared<SubBatch>();
        batch->id = transport_->nextSubBatchId();
        batch->sgeGroupId = curSGEGroup_.id;
        batch->sgeId = sge.id;
        batch->wrGroupId = curSGEGroup_.wrGroupId;
        batch->wrSlotId = sge.id;
        batch->connectionId = connection->id();
        batch->qpId = qp->id();
        batch->ioNum = realIONum;
        batch->signaled = signaled;
        batch->parts = parts;

        // 填充 SGEBuffer 的值
        SGEHeader* meta = sge.meta;
        meta->subBatchId = batch->id;
        meta->id = static_cast<uint32_t>(sge.id);
        meta->wrGroupId = static_cast<uint32_t>(curSGEGroup_.wrGroupId);
        meta->wrSlotId = static_cast<uint32_t>(sge.id);
        meta->qpId = qp->id();
        meta->connectionId = connection->id();
        meta->ioNum = static_cast<uint32_t>(realIONum);
        meta->signaled = signaled ? 1u : 0u;
        meta->valid = 1u;

        // 将本批 keys 写入 SGE payload（模拟 KV 请求数据）
        uint32_t payloadSize = 0;
        for (const auto& part : parts) {
            const TaskPtr& task = part.subTask ? part.subTask->task() : nullptr;
            if (!task) {
                continue;
            }
            const std::vector<CacheKey>& keys = task->keys();
            for (int i = part.keyBegin; i < part.keyBegin + part.keyCount; ++i) {
                int keyIndex = part.subTask->originalIndexAt(i);
                if (keyIndex >= 0 && keyIndex < static_cast<int>(keys.size()) &&
                    payloadSize + sizeof(CacheKey) <= static_cast<uint32_t>(kSGEPayloadSize)) {
                    std::memcpy(sge.payload + payloadSize, keys[keyIndex].data(), sizeof(CacheKey));
                    payloadSize += sizeof(CacheKey);
                }
            }
        }
        meta->payloadSize = payloadSize;

        // 填充对应 WriteRsp 的 meta
        WriteRspHeader* rspMeta = sge.writeRsp->meta;
        rspMeta->subBatchId = batch->id;
        rspMeta->id = static_cast<uint32_t>(sge.id);
        rspMeta->wrGroupId = static_cast<uint32_t>(curSGEGroup_.wrGroupId);
        rspMeta->connectionId = connection->id();
        rspMeta->qpId = qp->id();
        rspMeta->ioNum = static_cast<uint32_t>(realIONum);
        rspMeta->status = 0;
        atomicStoreRelease(&rspMeta->doneFlag, 0u);

        LOG_DEBUG("WorkerLooper %d build batch id=%llu node=%llu conn=%u qp=%u ioNum=%d sge=%d",
                  workerId_, static_cast<unsigned long long>(batch->id),
                  static_cast<unsigned long long>(nodeId), static_cast<unsigned>(connection->id()),
                  static_cast<unsigned>(qp->id()), realIONum, sge.id);

        // 注册 subBatch，并挂到 subTask 的 subBatchContextList 中
        transport_->registerSubBatch(batch);
        for (const auto& part : parts) {
            if (part.subTask) {
                part.subTask->addSubBatch(batch);
            }
        }
        // 记录 node 在飞 WQE 数
        inflightNodes_->addNodeWQE(nodeId, 1);
        builtAny = true;

        // SGEGroup 写满：SGEBuffer 的 id = 1023
        if (sge.id == kMaxSGEsPerGroup - 1) {
            groupFull = true;
            break;
        }
    }
    return builtAny;
}

bool WorkerLooper::ensureSGEGroup() {
    if (hasSGEGroup_) {
        return true;
    }
    if (bufferManager_->allocateSGEGroup(workerId_, curSGEGroup_) != kOk) {
        return false;
    }
    hasSGEGroup_ = true;
    return true;
}

void WorkerLooper::releaseIdleNodes() {
    std::vector<NodeId> candidates;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& entry : subTaskQueues_) {
            if (entry.second.empty()) {
                candidates.push_back(entry.first);
            }
        }
    }
    for (NodeId nodeId : candidates) {
        InflightNode* node = inflightNodes_->get(nodeId);
        if (node != nullptr && node->wqeNum.load(std::memory_order_acquire) == 0) {
            // 该 node 已无待发送 key 且在飞 IO 全部完成，释放在飞 node（唤醒等待的 worker）
            inflightNodes_->release(nodeId);
        }
    }
}

void WorkerLooper::flushGroup() {
    if (!hasSGEGroup_) {
        return;
    }
    if (curSGEGroup_.curAllocSlot > 0) {
        // 封存 SGEGroup 并下发给 Provider
        LOG_DEBUG("WorkerLooper %d seal+send SGEGroup id=%d slots=%d", workerId_, curSGEGroup_.id,
                  curSGEGroup_.curAllocSlot);
        bufferManager_->sealSGEGroup(curSGEGroup_.id);
        provider_->asyncSend(curSGEGroup_, bufferManager_->mirrorAddr(), bufferManager_->shareAddr());
    } else {
        // 空 SGEGroup 未使用：释放资源，等待下次复用
        bufferManager_->releaseSGEGroup(curSGEGroup_.id);
        bufferManager_->releaseWRGroup(curSGEGroup_.wrGroupId);
    }
    hasSGEGroup_ = false;
    curSGEGroup_ = SGEGroup();
}

void WorkerLooper::flushGroupIfNeeded() {
    if (hasSGEGroup_) {
        flushGroup();
    }
}

void WorkerLooper::checkErrorTaskTimeout() {
    std::vector<TaskId> timeoutTasks = errorTasks_.getTimeoutTasks(nowMs(), ioConfig_.sendTimeoutMs);
    for (TaskId taskId : timeoutTasks) {
        LOG_WARN("WorkerLooper %d: task %llu exceeded io.send.timeout.ms, abort task", workerId_,
                 static_cast<unsigned long long>(taskId));
        transport_->abortTask(taskId);
    }
}

TaskPtr WorkerLooper::pickCurTask() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sendTasks_.empty()) {
        return nullptr;
    }
    if (!curTask_) {
        curTask_ = sendTasks_.front();
        refreshNodeListLocked();
        headNodeId_ = kInvalidNodeId;
        tailNodeId_ = kInvalidNodeId;
    }
    return curTask_;
}

void WorkerLooper::refreshNodeListLocked() {
    curNodeList_.clear();
    for (const auto& entry : subTaskQueues_) {
        if (!entry.second.empty()) {
            curNodeList_.push_back(entry.first);
        }
    }
    std::shuffle(curNodeList_.begin(), curNodeList_.end(), rng_);
}

bool WorkerLooper::hasRemainingKeysForTask(NodeId nodeId, TaskId taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = subTaskQueues_.find(nodeId);
    if (it == subTaskQueues_.end()) {
        return false;
    }
    return it->second.hasRemainingKeysForTask(taskId);
}

bool WorkerLooper::isNodeBlockedByOtherTask(NodeId nodeId, TaskId taskId) const {
    return rescanTasks_.hasNodeForOtherTask(nodeId, taskId) ||
           errorTasks_.hasNodeForOtherTask(nodeId, taskId);
}

} // namespace kvclient
