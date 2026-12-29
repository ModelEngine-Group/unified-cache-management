// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Each Worker runs its own SendPipeline. The pipeline selects a path, limits the batch, encodes
// commands and hands sealed groups to the provider.

#include "kvclient/dispatch.h"

namespace kvclient {

class BufferManager;
struct InflightNodes;
class WriteRspLooper;
struct SendPipelineImpl;

class SendPipeline final {
public:
    // Worker keeps one opaque local per visit, including visits made during a rescan.
    using Selection = ConnectionSelection;

    // Borrow the same Node budget as this Worker and the response scanners.
    SendPipeline(WorkerId, const IoLimits&, ConnectionManager&, BufferManager&, WriteRspLooper&,
                 TransportProvider&, InflightNodes&);
    // Release the per-Worker dispatch state after its WorkerLooper stops.
    ~SendPipeline();
    // Check availability for a rescan without selecting a path.
    bool HasAvailableConnection(const PathRequest&) const;
    // Capture the connection and eligible QPs before Worker requests Node credit.
    bool SelectConnection(const PathRequest&, Selection&);
    // After Node admission, select a QP. Save and return the minimum of the configured,
    // disk, MTU and QP limits. Zero invalidates the previous limit for this selection.
    std::size_t GetBatchLimit(const PathRequest&, Selection&);
    // Submit the same request within its saved limit. Charge realIoNum IOs and one WQE
    // regardless of the number of contributing Tasks. Bind the shared business context
    // before sending. A directed KeepAlive needs no business slice.
    Status SubmitBatch(const SubBatch&, const BatchRef&, const Selection&);
    // Worker calls Flush after a round without packable IO or when Node admission returns
    // needSeal. The pipeline also flushes on group full or WQE exhaustion. For a nonempty
    // group, call SealSGEGroup once and pass the returned descriptor to AsyncSend.
    Status Flush();

private:
    std::unique_ptr<SendPipelineImpl> impl_;
};

}  // namespace kvclient
