#pragma once

#include <deque>
#include <vector>

#include "demo/task/Task.h"

namespace kvclient {

// 一个 subBatch 覆盖的某个 subTask 的 key 片段
struct SubTaskPart {
    SubTaskPtr subTask;
    int keyBegin = 0;
    int keyCount = 0;
};

// SubTaskQueue：某个 Node 对应的有序子任务队列。
// 同一个 worker 槽位内的所有 node 各持有一个队列；由 WorkerLooper 加锁访问。
class SubTaskQueue {
public:
    void addSubTask(const SubTaskPtr& subTask);

    bool empty() const { return subTasks_.empty(); }

    // 队首 subTask 所属的 TaskId
    TaskId frontTaskId() const;

    bool hasRemainingKeysForTask(TaskId taskId) const;
    int remainingKeysForTask(TaskId taskId) const;

    // 从队列头依次取最多 maxKeys 个 key；当前 subTask 不足时继续取下一个 subTask（合批），
    // 当前 subTask 过多时只取部分（拆批）。返回实际取到的 key 总数。
    int take(int maxKeys, std::vector<SubTaskPart>& parts);

    // take 后消费 QP inflight 失败时，将 key 归还到队列头部
    void putBack(const std::vector<SubTaskPart>& parts);

    // 任务超时/中止时清除该任务的子任务
    void purgeTask(TaskId taskId);

private:
    std::deque<SubTaskPtr> subTasks_;
};

} // namespace kvclient
