#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>
#include "demo/common/Types.h"

namespace kvclient {

class SubBatch;
class SubTask;
class Task;

using SubBatchPtr = std::shared_ptr<SubBatch>;
using SubTaskPtr = std::shared_ptr<SubTask>;
using TaskPtr = std::shared_ptr<Task>;

// 推理引擎用 xxhash3 生成 128bit 的 key（KV 协议中的 key 用完整的 16B 带下去）
using CacheKey = std::array<uint8_t, 16>;

struct KVBuffer {
    void* addr = nullptr;
    size_t size = 0;
};

enum class TaskType : uint8_t {
    Load = 0,
    Store = 1,
    Query = 2,
    Delete = 3,
    KeepAlive = 4,
};

// 每个 key 对应一个 entryStatus，顺序与 Task::keys 一致
enum class EntryStatus : uint8_t {
    Init = 0,
    Success = 1,
    Failed = 2,
    Timeout = 3,
};

struct IOContext {
    uint32_t globalEpoch = 0;
};

struct TaskResult {
    TaskId taskId = 0;
    Status status = kOk;
    std::vector<EntryStatus> entryStatuses;
};

// Task：代表对 KVClient 的一次 IO 接口调用，单个 Task 不限制批量 IO 总数
class Task {
public:
    Task(TaskId id, TaskType type, KVNSId kvnsId, std::vector<CacheKey> keys);

    TaskId id() const { return id_; }
    TaskType type() const { return type_; }
    KVNSId kvnsId() const { return kvnsId_; }

    const std::vector<CacheKey>& keys() const { return keys_; }
    std::vector<KVBuffer>& buffers() { return buffers_; }
    const std::vector<KVBuffer>& buffers() const { return buffers_; }

    // 每个 key 对应的结果状态
    std::vector<EntryStatus>& entryStatus() { return entryStatus_; }
    const std::vector<EntryStatus>& entryStatus() const { return entryStatus_; }

    void setCallback(std::function<void(const TaskResult&)> callback)
    {
        callback_ = std::move(callback);
    }
    void invokeCallback(const TaskResult& result)
    {
        if (callback_) { callback_(result); }
    }

    // 已拆分的子任务列表（TransportTaskList）
    std::vector<SubTaskPtr> subTasks;
    std::atomic<int> pendingSubTasks{0};
    std::atomic<bool> aborted{false};

private:
    TaskId id_;
    TaskType type_;
    KVNSId kvnsId_;
    std::vector<CacheKey> keys_;
    std::vector<KVBuffer> buffers_;
    std::vector<EntryStatus> entryStatus_;
    std::function<void(const TaskResult&)> callback_;
};

// SubTask：将 Task 做 DHT 拆分后的子任务。相较于 Task 多了 NodeId 属性。
// 记录 originalIndices：每个 key 在 Task::keys 中的坐标（升序）。
class SubTask {
public:
    SubTask(const TaskPtr& task, NodeId nodeId, std::vector<int> originalIndices);

    TaskId taskId() const;
    const TaskPtr& task() const { return task_; }
    NodeId nodeId() const { return nodeId_; }

    int totalKeys() const { return static_cast<int>(originalIndices_.size()); }
    int remainingKeys() const
    {
        return totalKeys() - nextKeyOffset_.load(std::memory_order_acquire);
    }
    bool hasRemainingKeys() const { return remainingKeys() > 0; }

    const std::vector<int>& originalIndices() const { return originalIndices_; }
    int originalIndexAt(int subKeyIndex) const { return originalIndices_[subKeyIndex]; }

    // 从当前子任务取最多 maxNum 个 key：推进 nextKeyOffset，并为即将构造的 subBatch 预占计数
    // 返回实际取到的 key 数；keyBegin 为本次取到的起始坐标（在子任务内）
    int takeKeys(int maxNum, int& keyBegin);

    // 取 key 后构造 subBatch 失败时回滚
    void restoreKeys(int keyBegin);

    // 任务超时/中止时丢弃剩余未组包的 key
    void abortRemainingKeys();

    // 挂载 subBatch 到 subBatchContextList（pendingBatches 已在 takeKeys 中预占）
    void addSubBatch(const SubBatchPtr& batch);

    // 每个 subBatch 完成时调用，将 pendingBatches 计数 -1
    void onBatchCompleted();

    // 所有 key 均已组包且所有 subBatch 均已完成
    bool allBatchesCompleted() const;

    int pendingBatchCount() const { return pendingBatches_.load(std::memory_order_acquire); }

    bool completed() const { return completed_.load(std::memory_order_acquire); }
    // 返回 true 表示本次成功由未完成切换为已完成
    bool markCompleted();

    // 释放 subTask 持有的资源（subBatch 引用等）
    void releaseResources();

private:
    TaskPtr task_;
    NodeId nodeId_;
    std::vector<int> originalIndices_;

    std::atomic<int> nextKeyOffset_{0};
    std::atomic<int> pendingBatches_{0};
    std::atomic<bool> completed_{false};

    mutable std::mutex batchMutex_;
    std::vector<SubBatchPtr> subBatchContextList_;
};

}  // namespace kvclient
