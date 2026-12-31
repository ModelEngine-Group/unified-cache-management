// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <thread>
#include "kvclient/transport_provider.h"

namespace kvclient::test {

// Override just the operations observed by a test. No default operation delivers an IO.
struct Provider : TransportProvider {
    std::uint16_t cid{};
    StatusCode AcquireCommandResources(PathId, const SlotKey&, const SubBatch&,
                                       CommandResources& keys) override
    {
        if (++cid == 0) { ++cid; }
        keys.token = cid;
        keys.replyRkey = 1;
        keys.allowZeroKeys = true;
        for (std::size_t i = 0; i < keys.dataRkeys.size; ++i) { keys.dataRkeys.data[i] = i + 2; }
        return StatusCode::OK;
    }
    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override
    {
        return {StatusCode::UNSUPPORTED, {}};
    }
    Status Shutdown() override { return {StatusCode::UNSUPPORTED, {}}; }
    Status CreateConnection(const ConnectionSpec&, NegotiatedPath&) override
    {
        return {StatusCode::UNSUPPORTED, {}};
    }
    Status DeleteConnection(ConnectionId) override { return {StatusCode::UNSUPPORTED, {}}; }
    Status WaitQPEvent(QpEvent&) override
    {
        // Let the real CM watcher observe its stop flag without busy-polling.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return {StatusCode::TIMEOUT, {}};
    }
    Status RequestQPError(PathId) override { return {StatusCode::UNSUPPORTED, {}}; }
    Status Malloc(std::size_t, MemType, MemAddr&) override { return {StatusCode::UNSUPPORTED, {}}; }
    Status Free(MemType, MemAddr&) override { return {StatusCode::UNSUPPORTED, {}}; }
    Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) override
    {
        return {StatusCode::UNSUPPORTED, {}};
    }
    Status UnregisterRegions(Range<const RegisteredMemory>) override
    {
        return {StatusCode::UNSUPPORTED, {}};
    }
    Status AsyncSend(const SealedGroup&, const MemAddr&, const MemAddr&) noexcept override
    {
        return {StatusCode::UNSUPPORTED, {}};
    }
};
}  // namespace kvclient::test
