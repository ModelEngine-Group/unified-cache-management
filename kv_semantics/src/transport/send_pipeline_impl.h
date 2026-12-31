// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// The pipeline fills one send group at a time. Each visit supplies its own selection.

#include "kvclient/send_pipeline.h"

namespace kvclient {

struct SendPipelineImpl {
    WorkerId worker;
    IoLimits limits;
    ConnectionManager& connections;
    BufferManager& buffers;
    WriteRspLooper& responses;
    TransportProvider& provider;
    InflightNodes& inflightNodes;

    // Keep only the send group ID while filling it. BufferManager resolves the paired slots.
    std::optional<GroupId> curSGEGroup;
    bool nonempty{};
    Status Flush();

    // Test the last allocated pair against the configured capacity, not the wire array size.
    static bool IsLastSlot(SlotId slot, const IoLimits& limits) noexcept;

    // Fill a paired slot, charge realIoNum, apply the signaled flag and record one Node WQE.
    // Bind the business context before sending.
    Status PrepareCommand(PathId, const SubBatch&, const BatchRef&);
};

}  // namespace kvclient
