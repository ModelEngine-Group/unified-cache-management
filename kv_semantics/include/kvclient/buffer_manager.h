// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// BufferManager pairs send and response slots, encodes commands and publishes send groups. Send
// groups follow ring progress. Response groups remain allocated until settlement.

#include "kvclient/dispatch.h"

namespace kvclient {

struct BufferManagerImpl;

class BufferManager final {
public:
    BufferManager();

    // Destroy manager state after users have finished with the buffers.
    ~BufferManager();

    // Borrow the selected provider until Shutdown releases both allocations.
    // Reject sgesPerGroup outside [32, 1024] with INVALID_ARGUMENT before allocation.
    // Use provider.Malloc to allocate storage, set up Worker rings and initialize WQE
    // credits. On success, the instance passes Layout() to the provider's Init.
    Status Init(const IoLimits&, TransportProvider&);

    // Release storage through provider.Free after senders and response scanners have stopped.
    Status Shutdown();

    // Borrow the layout and its address pairs while manager storage remains allocated.
    const BufferLayout& Layout() const;

    // Open the next group in the Worker ring and wait for a free WRGroup if needed.
    // Keep the paired WRGroup ID in the send group metadata.
    Status AllocateSGEGroup(WorkerId, GroupId&);

    // Take a contiguous prefix within sgesPerGroup. Wait for and charge one instance WQE
    // per returned pair. Only the first Allocation::allocated keys are valid. Each
    // SlotKey identifies the response and the same slot index in the send group.
    // On exhaustion with an unsealed prefix, return RESOURCE_BUSY so its Worker
    // can publish the prefix before waiting for additional WQEs.
    Allocation AllocateSGEBuffer(GroupId, Range<SlotKey>);

    // Return the maximum IO count that fits the command format and negotiated MTU.
    Status PayloadLimit(Command, std::size_t mtuBytes, std::size_t& ioCount) const;

    // Pack the KV SQE using the selected path's rkeys and token as CID. Store its byte
    // length in send metadata and the IO count in the response slot. Errors settle via WriteRsp.
    Status Encode(GroupId, SlotKey, const SubBatch&, PathId);

    // Set the SGE signal bit when the selected QP requests a CQE for this command.
    void MarkSignaled(GroupId, SlotId);

    // Wait until publishing the nonempty group cannot make the ring appear empty, then
    // advance the host tail and return the descriptor for AsyncSend. No more writes
    // to the group are allowed until it is allocated again.
    Status SealSGEGroup(GroupId, SealedGroup&);

    // Advance the scanner cursor within its partition. Only use the view on success.
    bool NextWRGroup(std::size_t, std::size_t, std::int64_t&, ResponseView&);

    // Return one instance WQE per settled command, independent of IO or slice count.
    Status ReleaseInflightWQE(std::size_t count) noexcept;

    // Clear the group and release its allocation bit after WriteRspLooper establishes
    // that every command has settled and the slots are safe to reuse.
    Status ReleaseWRGroup(WRGroupId);

private:
    std::unique_ptr<BufferManagerImpl> impl_;
};

}  // namespace kvclient
