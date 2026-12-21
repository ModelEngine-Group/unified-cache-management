// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef UCM_SPARSE_KVSTAR_RETRIEVE_RETRIEVE_TASK_MANAGER_H
#define UCM_SPARSE_KVSTAR_RETRIEVE_RETRIEVE_TASK_MANAGER_H

#include <memory>
#include <unordered_map>
#include <vector>
#include "retrieve_task_queue.h"
#include "task_result.h"

namespace KVStar {
class RetrieveTaskManager {
public:
    Status Setup(const size_t threadNum, const std::vector<std::pair<int, int>>& bindInfo);
    Status SubmitSingleTask(RetrieveTask&&task, size_t &taskId);

    Status GetResult(size_t taskId, std::shared_ptr<TaskResult>& result);

    Status Wait(const size_t taskId);
private:
    void Dispatch();

private:
    std::mutex _mutex;
    RetrieveTaskSet _failureSet;
    std::unordered_map<size_t, std::shared_ptr<RetrieveTaskWaiter>> _waiters;

    std::unordered_map<size_t, std::shared_ptr<TaskResult>> _resultMap;

    std::vector<std::unique_ptr<RetrieveTaskQueue>> _queues;
    size_t _lastTimeScheduledQueueIdx{0};
    size_t _taskIdSeed{0};

};

}



#endif //UCM_SPARSE_KVSTAR_RETRIEVE_RETRIEVE_TASK_MANAGER_H
