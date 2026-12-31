// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include "kvclient/transport_provider.h"

namespace kvclient {

// Common interface shell for providers that are reserved by the configuration
// contract but are not enabled in this build. Keeping the full provider surface
// visible lets callers and module tests compile against the future backends
// without making an unsupported backend look operational.
class UnsupportedProvider : public TransportProvider {
public:
    explicit UnsupportedProvider(const char* name) : name_(name) {}
    ~UnsupportedProvider() override = default;

    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override
    {
        return Unsupported();
    }
    Status Shutdown() override { return Status::OK(); }
    Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) override
    {
        return Unsupported();
    }
    Status DeleteConnection(ConnectionId) override { return Unsupported(); }
    Status WaitQPEvent(QpEvent&) override { return Unsupported(); }
    Status RequestQPError(PathId) override { return Unsupported(); }
    Status Malloc(std::size_t, MemType, MemAddr&) override { return Unsupported(); }
    Status Free(MemType, MemAddr&) override { return Unsupported(); }
    Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) override
    {
        return Unsupported();
    }
    Status UnregisterRegions(Range<const RegisteredMemory>) override { return Unsupported(); }
    Status AsyncSend(const SealedGroup&, const MemAddr&, const MemAddr&) noexcept override
    {
        return Unsupported();
    }

private:
    StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                       CommandResources&) override
    {
        return StatusCode::UNSUPPORTED;
    }

    Status Unsupported() const
    {
        return Status::Error(StatusCode::UNSUPPORTED, name_ + " is not enabled");
    }

    std::string name_;
};

}  // namespace kvclient
