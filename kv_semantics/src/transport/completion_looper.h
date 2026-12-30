// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// CompletionLooper uses each completed batch slice to restore results to Task input order.

#include "kvclient/tasks.h"
#include "loop_signal.h"

namespace kvclient {

class Scheduler;

struct CompletionLooper {
    explicit CompletionLooper(Scheduler& owner) : scheduler(owner) {}
    Scheduler& scheduler;
    LoopSignal signal;
    std::atomic<bool> stopping{false};

    // Call scheduler.GetTasksForCompletion(tasks) each pass. Scheduler copies TaskRefs from
    // records under registryLock, so Tasks remain visible after leaving sendTasks.
    // Scan outside registryLock. Under each SubTask::progressLock, skip reported children
    // and take ready slices in any order. Unlock before backfill. Clear tasks after the pass.
    void Run();
    // After acquiring completed, look up only this child's slice by index.
    // Other Tasks in the batch may already have been released.
    void Backfill(const SubTaskRef&, const BatchSliceRef&);
    // Set completionReported under the child lock when taking the last slices.
    // Notify Scheduler once after backfill, with the child lock released.
    void Complete(const SubTaskRef&);
};

}  // namespace kvclient
