// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "transport/worker.h"
#include "kvclient/send_pipeline.h"

namespace kvclient {

struct WorkerImpl {};

// The stub consumes the pipeline on construction. No one dequeues or submits IO.
Worker::Worker(WorkerId, WorkerQueues&, InflightNodes&, Scheduler&, std::unique_ptr<SendPipeline>,
               std::chrono::milliseconds)
{
}

Worker::~Worker() = default;

bool Worker::RetryBusy(NodeId, const BatchRef&, TimePoint) { return false; }

void Worker::WorkerLooper() {}

}  // namespace kvclient
