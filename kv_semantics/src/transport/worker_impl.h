// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// WorkerImpl tracks local scheduling progress, errors and rescans. Each normal round takes
// at most one batch per Node. Connection selection precedes Node admission.

#include <list>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include "inflight_nodes.h"
#include "kvclient/send_pipeline.h"
#include "worker.h"

namespace kvclient {

struct WorkerImpl {
    // Failed Nodes share the first error timestamp. Backpressure alone starts no timer.
    struct ErrorTask {
        TimePoint timestamp;
        std::unordered_set<NodeId> errorNodes;

        // Expire only when the elapsed time strictly exceeds ioSendTimeout.
        bool IsTimeout(TimePoint now, std::chrono::milliseconds timeout) const;
    };

    WorkerImpl(WorkerId, WorkerQueues&, InflightNodes&, Scheduler&, std::unique_ptr<SendPipeline>,
               std::chrono::milliseconds);
    WorkerId workerId;
    WorkerQueues& queues;
    InflightNodes& inflightNodes;
    Scheduler& scheduler;
    std::unique_ptr<SendPipeline> pipeline;
    std::chrono::milliseconds ioSendTimeout;
    // Each Worker holds its own reference to the head of the shared send queue.
    TaskRef curTask;
    std::optional<NodeId> headNodeId;
    std::optional<NodeId> tailNodeId;
    std::vector<NodeId> curNodeList;
    std::mt19937 random;  // Seed once per Worker. Shuffle non-error Nodes for each Task.
    std::unordered_map<TaskId, ErrorTask> errorTasks;
    // Admitted Nodes with work left through curTask can still make progress during contention.
    std::unordered_map<TaskId, std::unordered_set<NodeId>> rescanTasks;

    // Worker is the sole consumer, producers only append under the NodeQueue lock.
    bool advanced{};
    TaskRef acknowledged;
    std::vector<const ResolvedIo*> inputs;
    std::vector<NodeId> replay;
    std::shared_ptr<NodeQueue> FindQueue(NodeId);
    bool IsError(TaskId, NodeId) const;
    bool NeedsRescan(TaskId, NodeId) const;
    bool HasAdmittedRescan() const;
    void TrackRescan(TaskId, NodeQueue&);
    void ClearRescan(TaskId, NodeId);
    void FailFront(NodeQueue&, StatusCode);
    void Pack(NodeQueue&, const SubTaskRef&, const PathRequest&, SendPipeline::Selection&);
    // On success, count every child owned by this Worker, including prepacked children.
    bool FinishedRound(std::size_t& covered) const;

    // Created only for a disk BUSY. The original slices stay pending until every
    // part has settled, even when a new path admits fewer IOs per command.
    struct BusyRetry {
        NodeId node;
        BatchRef original;
        TimePoint due;
        Command command{};
        std::vector<const ResolvedIo*> io{};
        std::size_t offset{};
        BatchRef attempt{};
        std::optional<TimePoint> unavailableSince{};
        std::size_t membership{1};

        bool Resolve();
    };
    std::list<BusyRetry> incoming;  // Splice into retries under the Worker wake lock.
    std::list<BusyRetry> retries;   // Only this Worker visits or changes retries.
    TimePoint nextRetry{TimePoint::max()};
    void ProcessRetries();
    Status Retry(BusyRetry&);
    Status Admit(NodeId);

    // A stalled rescan disables nonblocking acquisition for the next attempt only.
    // Compare this Worker's occupied Nodes with half the average Node budget. Equality
    // permits blocking. Also allow blocking if there are no rescans, the budget
    // is unlimited or workerCount is zero.
    static bool ShouldBlockForNode(bool hasRescans, std::size_t occupiedNodes,
                                   std::int32_t nodeLimit, std::size_t workerCount) noexcept;

    // Read the FIFO head and place error Nodes ahead of the shuffled Node list.
    void BeginRound();
    // Forward SubTask::keepAliveTarget unchanged in PathRequest. CM selects the connection and QP.
    // Check the head against curTask or ErrorTasks. Create a local SendPipeline::Selection
    // before the Allocate loop. Reuse it across Node retries, rescans and early flushes
    // until submission or the end of this visit.
    // On needSeal, flush a nonempty group and retry without consuming IO.
    void Visit(NodeQueue&);
    // Check admitted Nodes with HasAvailableConnection. Each rescan visit uses its own
    // local selection. If unavailable, skip Nodes with outstanding WQEs and move idle
    // Nodes to ErrorTasks after releasing their credit.
    // Return whether any batch was packed. This is not a full Worker round.
    bool Rescan();
    // Retire a fully traversed Task when no rescans remain. Continue filling from the next Task
    // or flush if the full round found no packable IO.
    void FinishRound();
    // Take up to batchLimit compatible IOs and pass the selection from GetBatchLimit
    // unchanged to SubmitBatch. KeepAlive travels separately.
    // Append the mapping to the batch and publish its index with the cursor
    // under SubTask::progressLock.
    // Release it before visiting another child or submitting.
    SubBatch TakeBatch(NodeQueue&, std::size_t batchLimit, BatchRef&);
    Status BuildSubBatch(NodeQueue&, std::size_t batchLimit, const SendPipeline::Selection&);
    // Add the Node and set the timestamp only on the first error for this Task.
    void MarkError(TaskId, NodeId, TimePoint = std::chrono::steady_clock::now());
    // Remove a recovered or expired Node and drop the Task entry when empty.
    void RemoveError(TaskId, NodeId);
};

}  // namespace kvclient
