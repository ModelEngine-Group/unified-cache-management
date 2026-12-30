// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "kvclient/transport.h"
#include "transport/worker.h"

namespace kvclient {

struct TransportImpl {};

Transport::Transport() : impl_(std::make_unique<TransportImpl>()) {}
Transport::~Transport() = default;

Status Transport::Start(const IoLimits&, Scheduler&, ConnectionManager&, BufferManager&,
                        TransportProvider&)
{
    return Status::OK();
}

Status Transport::Stop() { return Status::OK(); }

Status Transport::NotifyViewUpdate(SnapshotRef view)
{
    if (!view) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    return Status::OK();
}

// Refuse the entire submission. No worker thread consumes this queue.
Status Transport::AddSubTasks(const TaskRef& task)
{
    if (!task || task->subTasks.empty()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    return {StatusCode::RESOURCE_BUSY, {}};
}

// The isolated Worker test has just one participant.
bool WorkerQueues::Traversed(WorkerId worker, const TaskRef& task, std::size_t covered)
{
    return worker == 0 && task && covered && covered == task->subTasks.size();
}

void WorkerQueues::NotifyCompletion() {}
void WorkerQueues::WakeWorkers() {}

}  // namespace kvclient
