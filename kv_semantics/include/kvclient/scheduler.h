// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Scheduler accepts asynchronous requests and selects a snapshot after dequeue. It routes keys,
// dispatches the resulting SubTasks and returns ordered results when all children finish.

#include <string>
#include "kvclient/tasks.h"

namespace kvclient {

class Transport;
struct SchedulerImpl;

// One Scheduler owns the task registry and both task queues for a client instance.
class Scheduler final {
public:
    // Borrow the snapshot source and the transport for this instance.
    Scheduler(const ConnectionManager&, Transport&);
    // Release scheduler state after the task loop and completion callbacks have stopped.
    ~Scheduler();
    // Start TaskLooper once the instance has wired the transport and snapshot source.
    Status Start(const kv::KvClientConfig&);
    // Stop accepting requests and drain pending tasks while Transport can still complete IO.
    Status Stop();

    // All modes return per-key hits in input order. Scheduler counts consecutive leading
    // hits for PREFIX, all hits including duplicates for EXACT, or trailing hits for REVERSED.
    // TaskResult::epoch reports the snapshot selected for this query.
    Status QueryAsync(std::string, const std::vector<CacheKey>&, TaskId&,
                      const IoContext& context = {}, QueryMode = QueryMode::PREFIX);
    // Queue reads into registered destination buffers and return a TaskId.
    // Set IoContext::epoch to the query's TaskResult::epoch to reuse its snapshot.
    Status LoadAsync(std::string, const std::vector<KVBuffer>&, TaskId&,
                     const IoContext& context = {});
    // Reserved SDK entry point. Return UNSUPPORTED without submitting a task.
    Status LoadAsyncWithConsistence(std::string, const std::vector<KVBuffer>&, TaskId&,
                                    const IoContext& context = {});
    // Queue writes from registered buffers and return a TaskId. Run the optional prerequisite
    // once before dispatch. Failure ends the task without IO. Exceptions map to INTERNAL_ERROR.
    Status StoreAsync(std::string, const std::vector<KVBuffer>&, TaskId&,
                      const IoContext& context = {});
    // Queue deletion of the supplied keys in the specified namespace and return a TaskId.
    Status DeleteAsync(std::string, const std::vector<CacheKey>&, TaskId&,
                       const IoContext& context = {});
    // Check completion without consuming the result. Unknown task IDs also return true.
    bool Check(TaskId);
    // Consume this ID even if the wait expires. Zero selects the configured default timeout.
    // Expiry alone does not establish that the device has stopped accessing memory.
    Status Wait(TaskId, std::uint64_t timeoutMs, TaskResult&);
    // Return results in input order without waiting. Consume only completed tasks.
    // For a given ID, only one thread may call Wait or GetFinished.
    Status GetFinished(const std::vector<TaskId>&, std::vector<TaskResult>&);

    // Share the current sendTasks head with the calling Worker.
    TaskRef FrontSendTask() const;
    // Retire the matching sendTasks head after traversal and rescans, without waiting for replies.
    bool TryRetireHead(const TaskRef&);
    // Replace the caller's list with references to fully split, unfinished business Tasks
    // in records. A Wait timeout consumes the ID but leaves the Task visible to completion.
    void GetTasksForCompletion(std::vector<TaskRef>& tasks) const;
    // CompletionLooper reports each child once after backfill and resource safety checks.
    // Finalize the parent when no children remain.
    void CompleteSubTask(SubTaskRef);

private:
    std::unique_ptr<SchedulerImpl> impl_;
};

}  // namespace kvclient
