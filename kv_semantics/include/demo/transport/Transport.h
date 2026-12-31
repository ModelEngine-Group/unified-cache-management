#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "demo/buffer/BufferManager.h"
#include "demo/common/Config.h"
#include "demo/common/Types.h"
#include "demo/task/Task.h"
#include "demo/transport/SubBatch.h"
#include "demo/transport/TransportProvider.h"

namespace kvclient {

class ConnectionManager;
class InflightNodes;
class WorkerLooper;
class WriteRspLooper;
class CompletionLooper;

// Transport：每个 KVClient 一个实例，负责 IO 下发。
//   - List<Map<NodeId, SubTaskQueue>> subTaskQueueList（按 workerLooper 数量分组）
//   - ThreadPool<WorkerLooper>、WriteRspLooper、CompletionLooper、InflightNodes
class Transport {
public:
    Transport();
    ~Transport();

    Status init(const TransportConfig& config, ConnectionManager* connectionManager,
                TransportProvider* provider);
    void start();
    void stop();

    // 将 Task 的所有 subTasks 加入 subTaskQueueList
    Status addSubTasks(const TaskPtr& task, const std::vector<SubTaskPtr>& subTasks);

    // ---------------- 供各 Looper 回调 ----------------
    uint64_t nextSubBatchId() { return nextSubBatchId_.fetch_add(1); }
    void registerSubBatch(const SubBatchPtr& batch);
    // 回包完成后：回填 entryStatus、更新 subTask pending 计数
    void onSubBatchResponse(uint64_t subBatchId, uint32_t status);
    // WriteRspLooper 释放 QP inflight 后，扣减对应在飞 node 的 WQE 计数
    void reduceInflightNodeWQE(ConnectionId connectionId);

    // CompletionLooper 轮询到 subTask 下所有 subBatch 完成时调用
    void completeSubTask(const TaskPtr& task, const SubTaskPtr& subTask);
    void finalizeTask(const TaskPtr& task);
    std::vector<TaskPtr> getActiveTasks();

    // 任务超时/中止：标记结果、清理各 worker 队列、完成剩余 subTask
    void abortTask(TaskId taskId);

    // ---------------- 访问器 ----------------
    BufferManager* bufferManager() { return &bufferManager_; }
    ConnectionManager* connectionManager() { return connectionManager_; }
    TransportProvider* provider() { return provider_; }
    InflightNodes* inflightNodes() { return inflightNodes_.get(); }
    const TransportConfig& config() const { return config_; }
    int workerNum() const { return workerNum_; }

private:
    TransportConfig config_;
    ConnectionManager* connectionManager_ = nullptr;
    TransportProvider* provider_ = nullptr;
    BufferManager bufferManager_;
    int workerNum_ = 0;

    std::unique_ptr<InflightNodes> inflightNodes_;
    std::vector<std::unique_ptr<WorkerLooper>> workers_;
    std::unique_ptr<WriteRspLooper> writeRspLooper_;
    std::unique_ptr<CompletionLooper> completionLooper_;

    std::mutex batchMutex_;
    std::unordered_map<uint64_t, SubBatchPtr> subBatches_;
    std::atomic<uint64_t> nextSubBatchId_{1};

    std::mutex taskMutex_;
    std::vector<TaskPtr> activeTasks_;

    std::atomic<bool> started_{false};
};

}  // namespace kvclient
