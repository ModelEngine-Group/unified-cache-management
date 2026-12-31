// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Scheduler splits a Task by Node. Workers combine compatible IOs across Tasks. Batch slices
// map the shared command results back to each input position.

#include <atomic>
#include <mutex>
#include <optional>
#include "kvclient/connection_manager.h"

namespace kvclient {

// One input entry after resolving its namespace and binary key.
struct ResolvedIo {
    KvnsId kvns;
    ResolvedKey key;
    Buffer buffer;  // Load / Store only. Never adjust local address by remote offset.
    std::uint32_t offset;
};
// Identify the response slot associated with a command while the slot is in use.
struct SlotKey {
    WRGroupId wrGroupId;
    SlotId slotId;
};
// One result in command order before mapping it back to the original request.
struct IoResult {
    StatusCode code{StatusCode::IN_PROGRESS};
    std::optional<bool> exists;
    std::optional<std::size_t> valueSize;
};
struct Task;
// Map results[batchStart + i] to entryStatus[originalIndices[subTaskStart + i]].
// Only the retrying Worker dereferences task, while the pending batch keeps
// every contributing Task in Scheduler records. Backfill uses its own TaskRef.
struct BatchSlice {
    const Task* task;
    std::size_t subTaskIndex;
    std::size_t batchStart;
    std::size_t subTaskStart;
    std::size_t count;
};
// One mapping per logical batch. Physical retries never duplicate its slices.
struct SubBatchContext {
    std::optional<SlotKey> response;
    std::vector<BatchSlice> slices;      // In command order, immutable after packing.
    std::vector<IoResult> results;       // Owns results independently of WR storage.
    std::atomic<bool> completed{false};  // Release only after the final attempt settles.
};
using BatchRef = std::shared_ptr<SubBatchContext>;
// An index remains valid if the batch grows while later children join it.
struct BatchSliceRef {
    BatchRef batch;
    std::size_t sliceIndex;
};
// Scheduler supplies the routing result. CM supplies the target for directed KeepAlive.
struct SubTask {
    NodeId nodeId;
    std::vector<std::size_t> originalIndices;
    std::optional<PathId> keepAliveTarget;
    // Serialize this child's Worker updates with completion scans. Never lock two children.
    std::mutex progressLock;
    std::size_t cursor{};
    std::vector<BatchSliceRef> sliceRefs{};
    bool completionReported{};  // Siblings can keep this Task in later completion scans.
    StatusCode sendFailure{StatusCode::OK};  // Apply after previously submitted slices settle.
};
// Workers read the resolved inputs and write each result at its original position.
struct Task {
    TaskId taskId{kv::kInvalidTaskId};
    Command command;
    QueryMode queryMode{QueryMode::PREFIX};  // Applies only to queries.
    // Immutable through completion, including any delayed retry.
    std::vector<ResolvedIo> io;
    // Construct all children in place before dispatch. Their locks and indices stay fixed.
    std::vector<SubTask> subTasks;
    TaskResult result;  // Per-entry status and Query data in input order.
};
using TaskRef = std::shared_ptr<Task>;
// A queued reference pins the parent. A SubTask has no owning link back to the Task.
struct SubTaskRef {
    TaskRef owner;
    std::size_t index;
};

}  // namespace kvclient
