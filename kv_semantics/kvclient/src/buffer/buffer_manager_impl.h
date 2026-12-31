// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Each Worker draws send groups from its ring. Workers share the response group pool and the
// instance WQE budget.

#include "kvclient/buffer_manager.h"
#include "kvclient/wire.h"
#include <atomic>

namespace kvclient {

struct BufferManagerImpl {
    TransportProvider* provider{};
    BufferLayout layout;
    // Last allocated slot per send group, indexed by GroupId. Reset to -1 before reuse.
    std::vector<std::int32_t> curAllocSlot;
    std::atomic<std::size_t> availableInflightWQE;
    std::unique_ptr<std::atomic<std::uint64_t>[]> wrGroupBitmap;

    // Wait for enough WQEs and use compare-and-exchange to claim the full count at once.
    bool ConsumeInflightWQE(std::size_t count);

    // Clear a reusable send group in the specified Worker ring before refilling it.
    Status ReleaseSGEGroup(WorkerId, GroupId);

    // Scan the shared bitmap until an atomic claim succeeds and return that group ID.
    Status AllocateWRGroup(WRGroupId&);

    // Check sgesPerGroup, shared offsets and ID ranges before narrowing fields into metadata.
    // Extra physical send groups do not increase the instance WQE limit.
    Status ValidateLayout(const IoLimits&) const;
};

}  // namespace kvclient
