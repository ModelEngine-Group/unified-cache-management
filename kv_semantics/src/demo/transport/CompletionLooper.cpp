#include "demo/transport/CompletionLooper.h"

#include <chrono>
#include <thread>
#include <vector>

#include "demo/common/Logger.h"
#include "demo/task/Task.h"
#include "demo/transport/Transport.h"

namespace kvclient {

CompletionLooper::CompletionLooper(Transport* transport) : transport_(transport) {}

CompletionLooper::~CompletionLooper() {
    stop();
}

void CompletionLooper::start() {
    if (running_.exchange(true)) {
        return;
    }
    thread_ = std::thread(&CompletionLooper::run, this);
}

void CompletionLooper::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    if (thread_.joinable()) {
        thread_.join();
    }
}

void CompletionLooper::run() {
    while (running_.load(std::memory_order_acquire)) {
        bool didWork = false;
        std::vector<TaskPtr> tasks = transport_->getActiveTasks();
        for (const TaskPtr& task : tasks) {
            if (!task) {
                continue;
            }
            for (const SubTaskPtr& subTask : task->subTasks) {
                if (!subTask || subTask->completed()) {
                    continue;
                }
                if (subTask->allBatchesCompleted()) {
                    LOG_DEBUG("CompletionLooper: complete subTask task=%llu node=%llu",
                              static_cast<unsigned long long>(task->id()),
                              static_cast<unsigned long long>(subTask->nodeId()));
                    transport_->completeSubTask(task, subTask);
                    didWork = true;
                }
            }
        }
        if (!didWork) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
}

} // namespace kvclient
