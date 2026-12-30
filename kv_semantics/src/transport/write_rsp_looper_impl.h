// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Response scanners use the group and slot bitmaps to find outstanding commands. Each settled
// command returns the original QP IO count and one WQE each to the Node and instance.

#include <deque>
#include <thread>
#include <vector>
#include "kvclient/wire.h"
#include "loop_signal.h"
#include "write_rsp_looper.h"

namespace kvclient {

struct WriteRspLooperImpl {
    ConnectionManager& connections;
    BufferManager& buffers;
    InflightNodes& inflightNodes;
    TransportProvider& provider;

    // One row per WRGroup, with layout.sgesPerGroup bindings per row. Unbind before slot
    // reuse. Each child retains its BatchRef until backfill.
    std::vector<BatchRef> bindings;
    std::vector<std::int64_t> curWRGroupId;  // One cursor per scanner, initially -1.
    std::vector<std::thread> scanners;
    std::deque<LoopSignal> signals;
    std::atomic<bool> stopping{false};
    WriteRspLooper::RetryBusy retryBusy{};
    // Scan valid slots in this partition. Release a WRGroup only when all slots have settled and
    // are safe to reuse.
    void Run(std::size_t scanner);
    // Read an unprocessed slot through the view. IN_PROGRESS permits a timeout check
    // against SendTime but no settlement. For a received response, publish business
    // results, return credits and call MarkProcessed on this view.
    Status Settle(ResponseView&, SlotId);
    // For an unanswered command over one second after group send, mark the QP Draining and
    // request a provider QP error. Settlement still requires a response.
    Status RequestTimeout(PathId);
};

}  // namespace kvclient
