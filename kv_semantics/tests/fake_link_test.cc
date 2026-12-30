// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/fake_provider.h"
#include "test_check.h"

int main()
{
    using namespace kvclient;
    FakeProvider backend;
    TransportProvider& provider = backend;
    MemAddr address{};
    REQUIRE(provider.Malloc(128, MemType::Mirror, address).ok());
    REQUIRE(address.hostAddr && address.hostAddr == address.deviceAddr);
    REQUIRE(provider.Init({}, {}, {}).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(provider.Shutdown().ok());
    REQUIRE(provider.Free(MemType::Share, address).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(provider.Free(MemType::Mirror, address).ok());
    REQUIRE(!address.hostAddr && !address.deviceAddr);
    REQUIRE(provider.Free(MemType::Mirror, address).code == StatusCode::INVALID_ARGUMENT);
}
