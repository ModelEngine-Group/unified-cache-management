#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>
#include "demo/buffer/BufferManager.h"
#include "demo/common/Config.h"
#include "demo/common/Types.h"
#include "demo/connection/ConnectionManager.h"
#include "demo/task/SubTaskQueue.h"
#include "demo/task/Task.h"
#include "demo/transport/ErrorTasks.h"
#include "demo/transport/InflightNodes.h"
#include "demo/transport/RescanTasks.h"
#include "demo/transport/TransportProvider.h"

namespace kvclient {

class Transport;

// WorkerLooper：IO 组包核。负责遍历 sendTasks / subTaskQueue，申请 SGE 填充并封存 SGEGroup。
class WorkerLooper {
public:
    WorkerLooper(int workerId, Transport* transport, BufferManager* bufferManager,
                 ConnectionManager* connectionManager, TransportProvider* provider,
                 const IOConfig& ioConfig, InflightNodes* inflightNodes);

    ~WorkerLooper();

    int workerId() const { return workerId_; }

    void start();
    void stop();

    // Transport::addSubTasks 调用：把 subTask 加入本 worker 槽位的 node 队列，并登记 task
    void addSubTask(NodeId nodeId, const TaskPtr& task, const SubTaskPtr& subTask);

    // 任务超时/中止时清除本 worker 上该任务的待发送数据
    void purgeTask(TaskId taskId);

    // 供 Transport 统计/测试使用
    bool idle() const;

private:
    void run();

    bool processRound(bool& groupFull);
    bool processRescanNodes(bool& groupFull);
    bool processRescanNode(TaskId taskId, NodeId nodeId, bool& groupFull);
    bool processErrorNode(TaskId taskId, NodeId nodeId, bool& groupFull);
    bool processTaskNode(NodeId nodeId, TaskId taskId, bool& groupFull);
    bool buildSubBatches(NodeId nodeId, bool& groupFull);

    bool ensureSGEGroup();
    void releaseIdleNodes();
    void flushGroup();
    void flushGroupIfNeeded();
    void checkErrorTaskTimeout();

    TaskPtr pickCurTask();
    void refreshNodeListLocked();
    bool hasRemainingKeysForTask(NodeId nodeId, TaskId taskId);
    bool isNodeBlockedByOtherTask(NodeId nodeId, TaskId taskId) const;
    bool hasAnyPendingWork() const;

    int workerId_;
    Transport* transport_;
    BufferManager* bufferManager_;
    ConnectionManager* connectionManager_;
    TransportProvider* provider_;
    IOConfig ioConfig_;
    InflightNodes* inflightNodes_;
    int workerNum_;

    uint32_t seed_;
    std::mt19937 rng_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<TaskPtr> sendTasks_;
    std::unordered_map<NodeId, SubTaskQueue> subTaskQueues_;
    std::vector<NodeId> curNodeList_;
    TaskPtr curTask_;
    NodeId headNodeId_ = kInvalidNodeId;
    NodeId tailNodeId_ = kInvalidNodeId;

    SGEGroup curSGEGroup_;
    bool hasSGEGroup_ = false;

    ErrorTasks errorTasks_;
    RescanTasks rescanTasks_;

    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace kvclient
