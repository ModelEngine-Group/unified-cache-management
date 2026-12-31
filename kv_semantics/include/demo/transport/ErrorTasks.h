#pragma once

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "demo/common/Types.h"

namespace kvclient {

// ErrorTasks：记录无可用 inflight 的 Tasks 的 nodes
// （不在 inflightNodes 中，或无可用 Connection 的 nodes）
class ErrorTasks {
public:
    void addNode(TaskId taskId, NodeId nodeId);
    void removeNode(TaskId taskId, NodeId nodeId);
    void removeTask(TaskId taskId);

    // 判断 task 是否已超过重试阈值时间（当前时间 - ErrorTask 的 timestamp > timeoutMs）
    bool isTimeout(TaskId taskId, int64_t nowMs, int timeoutMs) const;

    std::vector<NodeId> getNodes() const;
    std::vector<std::pair<TaskId, std::vector<NodeId>>> snapshot() const;
    std::vector<TaskId> getTimeoutTasks(int64_t nowMs, int timeoutMs) const;

    bool hasNode(NodeId nodeId) const;
    bool hasNodeForOtherTask(NodeId nodeId, TaskId taskId) const;
    bool empty() const;

private:
    struct ErrorTask {
        TaskId taskId = kInvalidTaskId;
        int64_t timestampMs = 0;
        std::vector<NodeId> nodes;
    };

    mutable std::mutex mutex_;
    std::vector<ErrorTask> tasks_;
};

} // namespace kvclient
