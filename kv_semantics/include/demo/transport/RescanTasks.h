#pragma once

#include <mutex>
#include <utility>
#include <vector>

#include "demo/common/Types.h"

namespace kvclient {

// RescanTasks：记录要重扫描的 Tasks 的 nodes
// （在 inflightNodes 中，但当前无可用 inflight 的 nodes）
class RescanTasks {
public:
    void addNode(TaskId taskId, NodeId nodeId);
    void removeNode(TaskId taskId, NodeId nodeId);
    void removeTask(TaskId taskId);

    // 返回所有要再扫描的 (taskId, nodeId)
    std::vector<std::pair<TaskId, NodeId>> getAllNodes() const;
    std::vector<NodeId> getNodes() const;

    bool hasNode(NodeId nodeId) const;
    bool hasNodeForOtherTask(NodeId nodeId, TaskId taskId) const;
    bool empty() const;

private:
    struct RescanTask {
        TaskId taskId = kInvalidTaskId;
        std::vector<NodeId> nodes;
    };

    mutable std::mutex mutex_;
    std::vector<RescanTask> tasks_;
};

} // namespace kvclient
