// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Transport assigns Node queues to Workers and shares a single Node budget across them. Its
// response and completion loops settle commands and report finished SubTasks to Scheduler.

#include "kvclient/dispatch.h"
#include "kvclient/view.h"

namespace kvclient {

class Scheduler;
class BufferManager;
struct TransportImpl;

class Transport final : public ViewListener {
public:
    // Construct the instance transport before binding its Scheduler and CM dependencies.
    Transport();
    // Release the owned queues and loops after their users stop.
    ~Transport() override;
    // Build one pipeline per Worker and start the dispatch and completion loops.
    Status Start(const IoLimits&, Scheduler&, ConnectionManager&, BufferManager&,
                 TransportProvider&);
    // Stop dispatch and completion processing before their queues and borrowed services go away.
    Status Stop();
    // Adjust Node queues for this snapshot. Stop taking new batches for deleted Nodes while
    // previously submitted commands finish on their original paths.
    Status NotifyViewUpdate(SnapshotRef) override;
    // Queue all children of one Task by NodeId % workerCount. Child references keep the
    // parent alive. Directed CM probes share the queues and bypass DHT.
    Status AddSubTasks(const TaskRef&);

private:
    std::unique_ptr<TransportImpl> impl_;
};

}  // namespace kvclient
