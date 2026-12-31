// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Scheduler tracks requests by TaskId. TaskLooper routes queued work, and completion of the
// last SubTask makes the ordered result available to waiters.

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <variant>
#include "common/layout/kv_offset_map.h"
#include "kvclient/scheduler.h"

namespace kvclient {

// The task owns input descriptors. The caller retains the referenced buffer memory.
struct InputRequest {
    std::string kvns;
    IoContext context;  // Owned task copy. Never an asynchronous output reference.
    std::variant<std::vector<CacheKey>, std::vector<KVBuffer>> input;
};

// KvClientInstance owns these dependencies until the task loop and its callbacks have stopped.
struct SchedulerImpl {
    SchedulerImpl(const ConnectionManager& cm, Transport& tx) : connections(cm), transport(tx) {}
    const ConnectionManager& connections;
    Transport& transport;
    std::shared_ptr<const kv::KeyResolver> resolver;
    std::unordered_map<KvnsId, std::size_t> sizes;
    std::unordered_map<KvnsId, kv::NamespaceOffsetMap> offsetMaps;
    kv::NamespaceRemapper remapper;
    std::thread taskThread;
    std::condition_variable queued;
    std::condition_variable drained;
    bool stopping{true};  // queueLock
    // registryLock protects admission, task IDs, the map and the drain predicate.
    bool accepting{};
    std::size_t active{};
    std::uint64_t defaultWaitMs{};
    TaskId nextId{};
    // Only business Tasks enter records. CM probes need no result delivery.
    struct Record final {
        // Drop the execution reference at finalization. A Worker finishing traversal
        // may still own the Task, while a late Wait needs only the ordered result.
        TaskRef task;
        TaskResult result;
        InputRequest request;
        SnapshotRef snapshot;
        // Zero until splitting finishes. Only child completions decrement this count.
        std::atomic<std::size_t> remaining{0};
        std::mutex mutex;
        std::condition_variable ready;
        bool finalized{};
        bool consumed{};  // The SDK can no longer use this ID, even if IO is still in flight.
    };
    // Erase a record only after both finalization and ID consumption. GetTasksForCompletion
    // copies TaskRefs with nonzero remaining under registryLock, then releases the lock.
    std::mutex registryLock;
    std::unordered_map<TaskId, std::shared_ptr<Record>> records;
    std::mutex queueLock;
    std::deque<std::shared_ptr<Record>> taskQueue;
    std::deque<TaskRef> sendTasks;
    // A timeout consumes the ID, but the record still participates in completion.
    Status ReadResult(TaskId, std::uint64_t timeoutMs, bool wait, TaskResult&);
    // Register the request and enqueue it for asynchronous processing. Return its task ID.
    Status Accept(Command, QueryMode, InputRequest&&, TaskId&);
    // Consume queued tasks one at a time. A failed snapshot lookup ends the task before IO.
    void TaskLooper();
    // After dequeue, use the requested epoch to select the snapshot.
    // kInvalidEpoch selects the latest published version. A missing version fails the task.
    Status SelectSnapshot(Record& record) const;
    // Convert the request into per-entry keys and buffer descriptors in input order.
    Status Resolve(Record& record);
    // Route through the selected snapshot and retain original input indices for each Node.
    // Publish the final child count in remaining only once subTask indices are stable.
    Status Split(Record& record);
    // Append the parent to sendTasks before passing the whole task to AddSubTasks.
    Status Dispatch(const TaskRef&);
    // Conditionally remove the traversed FIFO head. Error retries and responses may remain.
    bool Retire(const TaskRef&);
    // Release completed child resources and decrement remaining once. Finalize at zero.
    void Complete(SubTaskRef);
    // Aggregate entry statuses in input order and publish the selected snapshot's epoch
    // in TaskResult::epoch before notifying waiters.
    void FinalizeTask(Record& record);
};

}  // namespace kvclient
