#include "demo/task/SubTaskQueue.h"

#include <algorithm>

namespace kvclient {

void SubTaskQueue::addSubTask(const SubTaskPtr& subTask) {
    if (!subTask) {
        return;
    }
    subTasks_.push_back(subTask);
}

TaskId SubTaskQueue::frontTaskId() const {
    if (subTasks_.empty()) {
        return kInvalidTaskId;
    }
    return subTasks_.front()->taskId();
}

bool SubTaskQueue::hasRemainingKeysForTask(TaskId taskId) const {
    for (const auto& subTask : subTasks_) {
        if (subTask->taskId() == taskId && subTask->hasRemainingKeys()) {
            return true;
        }
    }
    return false;
}

int SubTaskQueue::remainingKeysForTask(TaskId taskId) const {
    int total = 0;
    for (const auto& subTask : subTasks_) {
        if (subTask->taskId() == taskId) {
            total += subTask->remainingKeys();
        }
    }
    return total;
}

int SubTaskQueue::take(int maxKeys, std::vector<SubTaskPart>& parts) {
    parts.clear();
    int total = 0;
    while (total < maxKeys && !subTasks_.empty()) {
        SubTaskPtr subTask = subTasks_.front();
        int remaining = subTask->remainingKeys();
        if (remaining <= 0) {
            subTasks_.pop_front();
            continue;
        }
        int count = std::min(remaining, maxKeys - total);
        int keyBegin = 0;
        int taken = subTask->takeKeys(count, keyBegin);
        if (taken <= 0) {
            subTasks_.pop_front();
            continue;
        }
        parts.push_back(SubTaskPart{subTask, keyBegin, taken});
        total += taken;
        if (!subTask->hasRemainingKeys()) {
            subTasks_.pop_front();
        }
    }
    return total;
}

void SubTaskQueue::putBack(const std::vector<SubTaskPart>& parts) {
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        const SubTaskPtr& subTask = it->subTask;
        if (!subTask) {
            continue;
        }
        bool wasFullyConsumed = (it->keyBegin + it->keyCount >= subTask->totalKeys());
        subTask->restoreKeys(it->keyBegin);
        if (wasFullyConsumed) {
            subTasks_.push_front(subTask);
        }
    }
}

void SubTaskQueue::purgeTask(TaskId taskId) {
    subTasks_.erase(std::remove_if(subTasks_.begin(), subTasks_.end(),
                                   [taskId](const SubTaskPtr& subTask) { return subTask->taskId() == taskId; }),
                    subTasks_.end());
}

} // namespace kvclient
