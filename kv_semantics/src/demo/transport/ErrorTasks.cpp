#include "demo/transport/ErrorTasks.h"

#include <algorithm>

namespace kvclient {

void ErrorTasks::addNode(TaskId taskId, NodeId nodeId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& task : tasks_) {
        if (task.taskId == taskId) {
            if (std::find(task.nodes.begin(), task.nodes.end(), nodeId) == task.nodes.end()) {
                task.nodes.push_back(nodeId);
            }
            return;
        }
    }
    ErrorTask task;
    task.taskId = taskId;
    task.timestampMs = nowMs();
    task.nodes.push_back(nodeId);
    tasks_.push_back(std::move(task));
}

void ErrorTasks::removeNode(TaskId taskId, NodeId nodeId) {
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

void ErrorTasks::removeTask(TaskId taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(),
                                [taskId](const ErrorTask& task) { return task.taskId == taskId; }),
                 tasks_.end());
}

bool ErrorTasks::isTimeout(TaskId taskId, int64_t currentMs, int timeoutMs) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& task : tasks_) {
        if (task.taskId == taskId) {
            return (currentMs - task.timestampMs) > timeoutMs;
        }
    }
    return false;
}

std::vector<NodeId> ErrorTasks::getNodes() const {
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

std::vector<std::pair<TaskId, std::vector<NodeId>>> ErrorTasks::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<TaskId, std::vector<NodeId>>> result;
    result.reserve(tasks_.size());
    for (const auto& task : tasks_) {
        result.emplace_back(task.taskId, task.nodes);
    }
    return result;
}

std::vector<TaskId> ErrorTasks::getTimeoutTasks(int64_t currentMs, int timeoutMs) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<TaskId> result;
    for (const auto& task : tasks_) {
        if ((currentMs - task.timestampMs) > timeoutMs) {
            result.push_back(task.taskId);
        }
    }
    return result;
}

bool ErrorTasks::hasNode(NodeId nodeId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& task : tasks_) {
        if (std::find(task.nodes.begin(), task.nodes.end(), nodeId) != task.nodes.end()) {
            return true;
        }
    }
    return false;
}

bool ErrorTasks::hasNodeForOtherTask(NodeId nodeId, TaskId taskId) const {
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

bool ErrorTasks::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tasks_.empty();
}

} // namespace kvclient
