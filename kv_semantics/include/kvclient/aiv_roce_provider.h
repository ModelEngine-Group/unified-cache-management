// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// AivRoceProvider manages host and device communication resources. It copies sealed groups to HBM
// before publishing the device tail for AIV senders.

#include "kvclient/transport_provider.h"

namespace kvclient {

struct AivRoceProviderImpl;

class AivRoceProvider final : public TransportProvider {
public:
    // Construct the host controller for device-side sends.
    AivRoceProvider();

    // Destroy the controller after outstanding device access has ended.
    ~AivRoceProvider() override;

    // Map Workers to AIV cores, prepare copy and operator streams and initialize
    // device rings from the host positions and addresses supplied by BufferManager.
    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override;

    // Stop copy and kernel activity before releasing the resources used by the device.
    Status Shutdown() override;

    // Negotiate the path on the host and expose its communication resources to AIV.
    Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) override;

    // Retire the specified path and release its host and device communication resources.
    Status DeleteConnection(ConnectionId) override;

    // Block until a device QP event arrives and report the affected path to the CM watcher.
    Status WaitQPEvent(QpEvent&) override;

    // Submit the asynchronous QP error request. Outstanding responses still need settlement.
    Status RequestQPError(PathId) override;

    // The runtime and the calling thread's device context must be ready before the
    // first allocation. Mirror pairs pinned DRAM with HBM. Share maps pinned DRAM.
    Status Malloc(std::size_t, MemType, MemAddr&) override;

    // Release the HBM copy or host mapping for the chosen memory type and free pinned DRAM.
    Status Free(MemType, MemAddr&) override;

    // Perform memory registration on the host and return the resulting registrations.
    Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) override;

    // Remove the supplied registrations on the host after their use has ended.
    Status UnregisterRegions(Range<const RegisteredMemory>) override;

    // Enqueue group and tail copies in order, then check the pending kernel event count.
    // Keep copy sources stable until consumed. A failed group copy must not publish its tail.
    Status AsyncSend(const SealedGroup&, const MemAddr&, const MemAddr&) noexcept override;

private:
    friend class KvClientInstance;
    explicit AivRoceProvider(int device);
    bool TryConfirm(WRGroupId, SlotId, PathId) noexcept override;
    std::shared_ptr<const std::atomic<bool>> DrainFlag(PathId) override;
    StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                       CommandResources&) override;
    std::unique_ptr<AivRoceProviderImpl> impl_;
};

}  // namespace kvclient
