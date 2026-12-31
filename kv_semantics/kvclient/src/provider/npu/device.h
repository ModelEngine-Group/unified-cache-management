// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// AIV consumes published HBM groups, posts SQ entries and rings each affected QP. It copies the
// head back to the host once a group is reusable.

#include "kvclient/wire.h"

namespace kvclient {

// Device-facing declarations only. No host STL containers or runtime includes.
struct AivRing {
    RingProgress* hbm;
    RingPosition* mappedHostHead;
    const std::byte* sendBuffer;
    std::byte* mappedResponses;
    std::size_t sgesPerGroup;  // Use SGEGroup::Bytes and WRGroup::Bytes for byte strides.
    std::uint64_t first;
    std::uint64_t last;
    std::uint64_t stride;
    std::uint64_t consecutiveEmptyPolls;  // Per Worker, independent of the other rings.
};
// Device addresses for the doorbells and lookup tables populated by the host provider.
struct DeviceResources {
    std::uint64_t doorbells;
    std::uint64_t qpTable;
    std::uint64_t mrTable;
};
class AivSender {
public:
    // Poll the assigned rings for new groups. Exit after 1 ms of inactivity or the
    // equivalent number of idle polls across the assigned rings.
    void Run(AivRing*, std::size_t count, const DeviceResources&);

private:
    // Invalidate the tail cache line and reread it every ten consecutive empty polls.
    void RefreshTail(AivRing&);

    // Turn valid SGEs into SQ entries in order and ring each affected QP after the barrier.
    // Poll the CQ on SQ insertion failure.
    void PostGroup(const std::byte* group, const DeviceResources&);

    // Write confirmed CQE failures to the original slots in mapped host memory.
    void PollCQE(const DeviceResources&);

    // After the group becomes reusable, copy the updated HBM head to the mapped host head.
    void CopyHeadToHost(AivRing&);
};

}  // namespace kvclient
