// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// The instance provider supplies communication memory and connections. It consumes sealed
// groups, advances the send head and writes confirmed errors to the original response slots.

#include <atomic>
#include "kvclient/connection_manager.h"

namespace kvclient {

struct RingProgress;
struct SubBatch;
struct SlotKey;
struct WriteRsp;

// The Worker supplies scratch space for one data rkey per Load or Store entry.
struct CommandResources {
    std::uint16_t token{};  // Nonzero per-QP identifier for the response owner.
    std::uint32_t replyRkey{};
    Range<std::uint32_t> dataRkeys{};
    bool allowZeroKeys{};  // The in-memory backend accepts all binary keys.
};

// Mirror holds outgoing commands. Share gives the host and device access to responses.
enum class MemType { Mirror, Share };
// The provider returns both addresses for a single allocation request. They may alias.
struct MemAddr {
    void* hostAddr;
    void* deviceAddr;
};
// One Worker owns each ring. Its group IDs advance by the Worker count and wrap at last.
struct RingBuffer {
    WorkerId worker;
    GroupId firstSGEGroupId;
    GroupId lastSGEGroupId;
    std::size_t stride;
    RingProgress* host;
    RingProgress* device;  // Separate HBM ring on NPU.
};
// BufferManager owns the storage. Users borrow these addresses for its lifetime.
struct BufferLayout {
    MemAddr mirrorAddr;
    MemAddr shareAddr;
    std::size_t groupCount;      // Total send groups partitioned across Worker rings.
    std::size_t wrGroupCount;    // 4 * groupCount.
    std::size_t responseOffset;  // Both backends reserve 4 KiB for Host rings.
    std::vector<RingBuffer> rings;
    std::size_t sgesPerGroup{IoLimits{}.sgesPerGroup};  // Slots in each SGEGroup and WRGroup.
    // BufferManager tests the writeback while the transport holds the slot stable.
    // Also used on SEND error and drain so an arrived reply wins over a local failure.
    bool (*replyReady)(const WriteRsp&, std::uint16_t token) noexcept {};
};
// SealSGEGroup publishes a nonempty group and fills this read-only descriptor.
// The provider locates the image by ID in its layout. Copying the descriptor for a
// sender queue does not copy the group or change when the ring can reuse it.
class SealedGroup final {
public:
    WorkerId Worker() const noexcept { return worker_; }
    GroupId Id() const noexcept { return id_; }
    WRGroupId ResponseGroupId() const noexcept { return wrGroupId_; }
    std::size_t SlotCount() const noexcept { return slotCount_; }

private:
    friend class BufferManager;
    WorkerId worker_{};
    GroupId id_{};
    WRGroupId wrGroupId_{};
    std::size_t slotCount_{};
};
// A provider event and the original path that ConnectionManager needs to identify the QP.
struct QpEvent {
    PathId path;
    std::uint32_t deviceEvent;
};
class TransportProvider {
public:
    // Allow the instance to destroy either backend through this interface.
    virtual ~TransportProvider() = default;

    // Initialize send processing after BufferManager::Init. The provider borrows the
    // buffers and rings in the supplied layout until Shutdown stops backend access.
    virtual Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) = 0;

    // Stop backend processing before its workers or devices lose access to shared storage.
    virtual Status Shutdown() = 0;

    // Return the number of established QPs, negotiated MTU and per-command batch limits.
    // CM initializes each QP's IO credit from ConnectionOptions::maxInflightIo.
    virtual Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) = 0;

    // Release backend resources for the connection retired by ConnectionManager.
    virtual Status DeleteConnection(ConnectionId) = 0;

    // Block on the shared event channel. On success, return the affected path and device
    // event code. When idle, return TIMEOUT periodically so the CM watcher can check its
    // stop flag and exit before provider shutdown. TIMEOUT does not indicate a QP failure.
    virtual Status WaitQPEvent(QpEvent&) = 0;

    // Request an asynchronous QP error transition. Acknowledging this request alone
    // does not settle commands or release their credits.
    virtual Status RequestQPError(PathId) = 0;

    // BufferManager calls this before Init to allocate Mirror or Share storage.
    // The selected backend must already support allocation on the calling thread.
    virtual Status Malloc(std::size_t bytes, MemType, MemAddr&) = 0;

    // Release storage and mappings after all users have stopped accessing them.
    // Free must remain available on setup failure and after Shutdown.
    virtual Status Free(MemType, MemAddr&) = 0;

    // Register application memory with this provider and return registration records.
    virtual Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) = 0;

    // Remove the registrations identified by the records supplied by KVClient.
    virtual Status UnregisterRegions(Range<const RegisteredMemory>) = 0;

    // Accept a sealed group for asynchronous submission using the send and shared regions.
    // Report confirmed failures in the original WriteRsp slots. WriteRspLooper settles
    // commands independently of this call returning.
    virtual Status AsyncSend(const SealedGroup&, const MemAddr& mirrorAddr,
                             const MemAddr& shareAddr) noexcept = 0;

private:
    friend class BufferManager;
    friend class ResponseView;
    // Allocate a nonzero token on the selected QP and resolve rkeys on its port.
    // Retain registrations until a reply or a confirmed local failure.
    virtual StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                               CommandResources&) = 0;
    // Release resources before publishing a confirmed reply or transport failure.
    // Return false if the probe must be retried. Only a completed probe can time out.
    virtual bool TryConfirm(WRGroupId, SlotId, PathId) noexcept { return true; }
    friend struct ConnectionManagerImpl;
    virtual std::shared_ptr<const std::atomic<bool>> DrainFlag(PathId) { return {}; }
};

}  // namespace kvclient
