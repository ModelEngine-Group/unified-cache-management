// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "completion_looper.h"
#include <new>
#include "kvclient/scheduler.h"

namespace kvclient {

void CompletionLooper::Run()
{
    std::vector<TaskRef> tasks;
    std::vector<BatchSliceRef> ready;
    while (!stopping.load(std::memory_order_acquire)) {
        bool progress = false;
        try {
            scheduler.GetTasksForCompletion(tasks);
        } catch (const std::bad_alloc&) {
            tasks.clear();
            signal.Wait();
            continue;
        }
        for (const auto& task : tasks) {
            for (std::size_t index = 0; index < task->subTasks.size(); ++index) {
                SubTaskRef ref{task, index};
                bool done;
                {
                    auto& child = task->subTasks[index];
                    std::lock_guard<std::mutex> lock(child.progressLock);
                    if (child.completionReported) { continue; }
                    auto& refs = child.sliceRefs;
                    try {
                        // Do not move a single reference until the entire ready list
                        // is guaranteed to fit. A later scan can retry unchanged.
                        ready.reserve(refs.size());
                    } catch (const std::bad_alloc&) {
                        continue;
                    }
                    // No cross-command ordering requirement. Keep pending references
                    // packed without shifting the whole vector for each response.
                    std::size_t pending = 0;
                    for (std::size_t i = 0; i < refs.size(); ++i) {
                        if (refs[i].batch->completed.load(std::memory_order_acquire)) {
                            ready.emplace_back(std::move(refs[i]));
                        } else {
                            if (i != pending) { refs[pending] = std::move(refs[i]); }
                            ++pending;
                        }
                    }
                    refs.resize(pending);
                    done = child.cursor == child.originalIndices.size() && !pending;
                    if (done) { child.completionReported = true; }
                }
                for (const auto& entry : ready) { Backfill(ref, entry); }
                progress |= !ready.empty() || done;
                ready.clear();
                if (done) { Complete(ref); }
            }
        }
        tasks.clear();
        if (!progress) { signal.Wait(); }
    }
}

void CompletionLooper::Backfill(const SubTaskRef& ref, const BatchSliceRef& entry)
{
    const auto& slice = entry.batch->slices[entry.sliceIndex];
    auto& result = ref.owner->result;
    const auto& indices = ref.owner->subTasks[ref.index].originalIndices;
    for (std::size_t i = 0; i < slice.count; ++i) {
        const auto dst = indices[slice.subTaskStart + i];
        const auto& io = entry.batch->results[slice.batchStart + i];
        result.entryStatus[dst].code = io.code;
        if (result.queryResult) {
            auto& query = *result.queryResult;
            query.exists[dst] = io.exists.value_or(false);
            // A model's logical slice size takes precedence over the storage object's size.
            if (io.valueSize && !query.valueSizes.empty() && !query.valueSizes[dst]) {
                query.valueSizes[dst] = *io.valueSize;
            }
        }
    }
}

void CompletionLooper::Complete(const SubTaskRef& ref)
{
    // An error-queue expiry fails the entire child, including its earlier
    // slices. Only apply that result after all device accesses have settled.
    const auto& child = ref.owner->subTasks[ref.index];
    if (child.sendFailure != StatusCode::OK) {
        auto& result = ref.owner->result;
        for (auto dst : child.originalIndices) {
            result.entryStatus[dst].code = child.sendFailure;
            if (result.queryResult) {
                auto& query = *result.queryResult;
                query.exists[dst] = 0;
                if (!query.valueSizes.empty()) { query.valueSizes[dst] = 0; }
            }
        }
    }
    scheduler.CompleteSubTask(ref);
}

}  // namespace kvclient
