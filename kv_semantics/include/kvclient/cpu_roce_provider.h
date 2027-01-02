// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// CpuRoceProvider manages host connections and registered memory. Senders post sealed groups to QPs
// and CQ processing reports confirmed failures in the original response slots.

#include "kvclient/memory_backend.h"
#include "kvclient/transport_provider.h"

namespace kvclient {

struct CpuRoceProviderImpl;

class CpuRoceProvider final : public TransportProvider {
public:
    // Construct the host backend before the instance supplies its configuration.
    CpuRoceProvider();

    // Select the memory backend before BufferManager allocates communication rings.
    explicit CpuRoceProvider(MemoryBackendConfig);

    // Destroy the private host state after communication has stopped.
    ~CpuRoceProvider() override;

    // Map Workers to host senders, apply NUMA placement and start the sender and CQ
    // loops using the rings and storage supplied by BufferManager.
    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override;

    // Stop the sender and CQ loops before releasing the storage they access.
    Status Shutdown() override;

    // Use the specified source and destination to connect, negotiate and return QP limits.
    Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) override;

    // Release the host QPs and connection resources for the specified connection ID.
    Status DeleteConnection(ConnectionId) override;

    // Block until a host QP event arrives and report the affected path to the CM watcher.
    Status WaitQPEvent(QpEvent&) override;

    // Queue the host request to put the specified QP into error for draining.
    Status RequestQPError(PathId) override;

    // Allocate host DRAM for either memory type. Both addresses refer to the same bytes.
    Status Malloc(std::size_t, MemType, MemAddr&) override;

    // Release the host allocation once, even though the two returned addresses alias.
    Status Free(MemType, MemAddr&) override;

    // Register the input regions on the applicable NICs and return their registrations.
    Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) override;

    // Deregister the supplied regions from the corresponding NICs.
    Status UnregisterRegions(Range<const RegisteredMemory>) override;

    // Queue the sealed group for its sender. A failed SQ insertion goes directly to
    // the original response slot. CQE errors are reported by the independent CQ poller.
    Status AsyncSend(const SealedGroup&, const MemAddr&, const MemAddr&) noexcept override;

private:
    StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                       CommandResources&) override;
    bool TryConfirm(WRGroupId, SlotId, PathId) noexcept override;
    std::shared_ptr<const std::atomic<bool>> DrainFlag(PathId) override;
    std::unique_ptr<CpuRoceProviderImpl> impl_;
};

}  // namespace kvclient
