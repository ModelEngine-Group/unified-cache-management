#include "demo/transport/SubBatch.h"

namespace kvclient {

void SubBatch::complete(uint32_t responseStatus) {
    bool expected = false;
    if (!completed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    status.store(responseStatus, std::memory_order_release);

    EntryStatus entryResult = (responseStatus == 0) ? EntryStatus::Success : EntryStatus::Failed;
    for (const auto& part : parts) {
        if (!part.subTask) {
            continue;
        }
        const TaskPtr& task = part.subTask->task();
        if (task) {
            std::vector<EntryStatus>& statuses = task->entryStatus();
            for (int i = part.keyBegin; i < part.keyBegin + part.keyCount; ++i) {
                int taskKeyIndex = part.subTask->originalIndexAt(i);
                if (taskKeyIndex >= 0 && taskKeyIndex < static_cast<int>(statuses.size())) {
                    statuses[taskKeyIndex] = entryResult;
                }
            }
        }
        part.subTask->onBatchCompleted();
    }
}

} // namespace kvclient
