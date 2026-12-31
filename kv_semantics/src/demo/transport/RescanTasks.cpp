#include "demo/transport/RescanTasks.h"

#include <algorithm>

namespace kvclient {

void RescanTasks::addNode(TaskId taskId, NodeId nodeId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& task : tasks_) {
        if (task.taskId == taskId) {
            if (std::find(task.nodes.begin(), task.nodes.end(), nodeId) == task.nodes.end()) {
                task.nodes.push_back(nodeId);
            }
            return;
        }
    }
    RescanTask task;
    task.taskId = taskId;
    task.nodes.push_back(nodeId);
    tasks_.push_back(std::move(task));
}

void RescanTasks::removeNode(TaskId taskId, NodeId nodeId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = tasks_.begin(); it != tasks_.end(); ++it) {
        if (it->taskId != taskId) {
            continue;
        }
        it->nodes.erase(std::remove(it->nodes.begin(), it->nodes.end(), nodeId), it->nodes.end());
        if (it->nodes.empty()) {
            tasks_.erase(it);
        }
        return;
    }
}

void RescanTasks::removeTask(TaskId taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(),
                                [taskId](const RescanTask& task) { return task.taskId == taskId; }),
                 tasks_.end());
}

std::vector<std::pair<TaskId, NodeId>> RescanTasks::getAllNodes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<TaskId, NodeId>> result;
    for (const auto& task : tasks_) {
        for (NodeId nodeId : task.nodes) {
            result.emplace_back(task.taskId, nodeId);
        }
    }
    return result;
}

std::vector<NodeId> RescanTasks::getNodes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<NodeId> result;
    for (const auto& task : tasks_) {
        for (NodeId nodeId : task.nodes) {
            if (std::find(result.begin(), result.end(), nodeId) == result.end()) {
                result.push_back(nodeId);
            }
        }
    }
    return result;
}

bool RescanTasks::hasNode(NodeId nodeId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& task : tasks_) {
        if (std::find(task.nodes.begin(), task.nodes.end(), nodeId) != task.nodes.end()) {
            return true;
        }
    }
    return false;
}

bool RescanTasks::hasNodeForOtherTask(NodeId nodeId, TaskId taskId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& task : tasks_) {
        if (task.taskId == taskId) {
            continue;
        }
        if (std::find(task.nodes.begin(), task.nodes.end(), nodeId) != task.nodes.end()) {
            return true;
        }
    }
    return false;
}

bool RescanTasks::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tasks_.empty();
}

} // namespace kvclient
