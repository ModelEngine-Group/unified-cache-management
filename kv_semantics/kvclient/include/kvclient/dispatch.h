// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Worker submits logical batches to SendPipeline. SendPipeline pairs slots and records each
// command. WriteRspLooper uses the response bindings to settle it.

#include "kvclient/tasks.h"
#include "kvclient/transport_provider.h"

namespace kvclient {

// Tasks on the same Node with the same operation and KVNS can share a command.
// Exist always requests all hits (SC=1). Only Scheduler uses the Task query mode.
struct SubBatch {
    PathRequest request;
    KvnsId kvns;
    std::uint8_t retriesLeft{1};  // Host WriteRsp metadata. A resubmission has no retries left.
    // Task owns the immutable IOs. Worker lends the ordered pointer table through SubmitBatch.
    Range<const ResolvedIo* const> io;
    std::size_t realIoNum;
};

// A partial allocation charges only the returned pairs. Exhaustion can trigger a nonempty flush.
struct Allocation {
    Status status;
    std::size_t allocated;  // Actual contiguous slots and WQEs charged.
    bool exhaustedWqe;
};
struct WriteRsp;

// NextWRGroup lends one response group to its scanner until ReleaseWRGroup.
class ResponseView final {
public:
    WRGroupId Id() const noexcept { return id_; }
    std::size_t SlotCount() const noexcept;
    std::size_t ResponseCount() const noexcept;
    TimePoint SendTime() const noexcept;
    bool IsProcessed(SlotId) const noexcept;
    std::uint8_t RetriesLeft(SlotId) const noexcept;

    // Read the original path even when the response is IN_PROGRESS, for timeout handling.
    // RESOURCE_BUSY means the probe could not run. Retry this slot on the next scan.
    // Decode the KV CQE here after transport confirmation. KeepAlive needs no output entries.
    Status ReadResponse(SlotId, PathId& path, std::size_t& ioNum, Range<IoResult> results) const;
    // Mark the slot after settlement and increment the response count only once.
    void MarkProcessed(SlotId) noexcept;

private:
    friend class BufferManager;
    WRGroupId id_{};
    TransportProvider* provider_{};
    std::byte* meta_{};
    const WriteRsp* slots_{};
};

}  // namespace kvclient
