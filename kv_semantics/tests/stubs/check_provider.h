// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/transport_provider.h"
#include "test_check.h"

namespace kvclient::test {

// The hardware shells must not report posted work, allocate storage or deliver a QP event.
inline void CheckProvider(TransportProvider& provider)
{
    constexpr auto unsupported = StatusCode::UNSUPPORTED;
    REQUIRE(provider.Init({}, {}, {}).code == unsupported);
    NegotiatedPath negotiated{};
    REQUIRE(provider.CreateConnection({}, negotiated).code == unsupported);
    REQUIRE(negotiated.qpCount == 0);
    REQUIRE(provider.DeleteConnection(1).code == unsupported);
    QpEvent event{};
    REQUIRE(provider.WaitQPEvent(event).code == StatusCode::TIMEOUT);
    REQUIRE(provider.RequestQPError({1, 0}).code == unsupported);
    MemAddr address{};
    REQUIRE(provider.Malloc(32, MemType::Share, address).code == unsupported);
    REQUIRE(!address.hostAddr && !address.deviceAddr);
    REQUIRE(provider.Free(MemType::Share, address).code == unsupported);
    std::vector<RegisteredMemory> registered;
    MemoryRegion region{};
    REQUIRE(provider.RegisterRegions({&region, 1}, registered).code == unsupported);
    REQUIRE(registered.empty());
    REQUIRE(provider.UnregisterRegions({}).code == unsupported);
    REQUIRE(provider.AsyncSend({}, {}, {}).code == unsupported);
    REQUIRE(provider.Shutdown().code == unsupported);
}
}  // namespace kvclient::test
