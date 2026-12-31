#include "demo/task/Task.h"

#include <algorithm>

namespace kvclient {

Task::Task(TaskId id, TaskType type, KVNSId kvnsId, std::vector<CacheKey> keys)
    : id_(id),
      type_(type),
      kvnsId_(kvnsId),
      keys_(std::move(keys)),
      entryStatus_(keys_.size(), EntryStatus::Init) {}

SubTask::SubTask(const TaskPtr& task, NodeId nodeId, std::vector<int> originalIndices)
    : task_(task), nodeId_(nodeId), originalIndices_(std::move(originalIndices)) {}

TaskId SubTask::taskId() const {
    return task_ ? task_->id() : kInvalidTaskId;
}

int SubTask::takeKeys(int maxNum, int& keyBegin) {
    if (maxNum <= 0) {
        return 0;
    }
    int offset = nextKeyOffset_.load(std::memory_order_acquire);
    int total = totalKeys();
    if (offset >= total) {
        return 0;
    }
    int count = std::min(maxNum, total - offset);
    // 先预占 subBatch 计数，再推进 offset，保证 completionLooper 不会看到
    // “offset 已到末尾但 subBatch 还没挂上” 的中间态。
    pendingBatches_.fetch_add(1, std::memory_order_acq_rel);
    keyBegin = offset;
    nextKeyOffset_.store(offset + count, std::memory_order_release);
    return count;
}

void SubTask::restoreKeys(int keyBegin) {
    nextKeyOffset_.store(keyBegin, std::memory_order_release);
    pendingBatches_.fetch_sub(1, std::memory_order_acq_rel);
}

void SubTask::abortRemainingKeys() {
    nextKeyOffset_.store(totalKeys(), std::memory_order_release);
}

void SubTask::addSubBatch(const SubBatchPtr& batch) {
    std::lock_guard<std::mutex> lock(batchMutex_);
    subBatchContextList_.push_back(batch);
}

void SubTask::onBatchCompleted() {
    pendingBatches_.fetch_sub(1, std::memory_order_acq_rel);
}

bool SubTask::allBatchesCompleted() const {
    return nextKeyOffset_.load(std::memory_order_acquire) >= totalKeys() &&
           pendingBatches_.load(std::memory_order_acquire) == 0;
}

bool SubTask::markCompleted() {
    return !completed_.exchange(true, std::memory_order_acq_rel);
}

void SubTask::releaseResources() {
    std::lock_guard<std::mutex> lock(batchMutex_);
    subBatchContextList_.clear();
}

} // namespace kvclient
