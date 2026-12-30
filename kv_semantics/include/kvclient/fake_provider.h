// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/transport_provider.h"

namespace kvclient {

// Host-only asynchronous backend. Uses one in-memory store per instance. No device
// addresses, transport libraries or hardware packet layout are required.
struct FakeStats {
    std::size_t connectionsCreated{};
    std::size_t connectionsDeleted{};
    std::size_t groups{};
    std::size_t commands{};
    std::size_t ios{};
    std::size_t signaled{};
    std::size_t keepAlives{};
    std::size_t qpErrors{};
};

struct FakeProviderImpl;

class FakeProvider final : public TransportProvider {
public:
    FakeProvider();
    ~FakeProvider() override;
    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override;
    Status Shutdown() override;
    Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) override;
    Status DeleteConnection(ConnectionId) override;
    // Block for an event. A bounded wait lets the watcher observe its own stop request.
    Status WaitQPEvent(QpEvent&) override;
    Status RequestQPError(PathId) override;
    Status Malloc(std::size_t, MemType, MemAddr&) override;
    Status Free(MemType, MemAddr&) override;
    Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) override;
    Status UnregisterRegions(Range<const RegisteredMemory>) override;
    Status AsyncSend(const SealedGroup&, const MemAddr&, const MemAddr&) noexcept override;

    // Fault controls are local to this fake. Stalled commands await QP error or shutdown.
    void FailNextConnections(std::size_t count);
    void StallNextCommand();
    void FailNextCommand();
    // Reject the entire command before executing any IO. KeepAlive is exempt.
    void BusyNextCommands(std::size_t count);
    void SetLatency(std::chrono::milliseconds);
    Status InjectQPError(PathId);
    FakeStats Stats() const;

private:
    StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                       CommandResources&) override;
    std::unique_ptr<FakeProviderImpl> impl_;
};

}  // namespace kvclient
