// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "provider/cpu_roce/device.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    std::shared_ptr<cpu_roce::Device> device;
    SourceEndpoint source{};
    ConnectionOptions options{};
    auto invalid = [&] {
        auto result = cpu_roce::OpenDevice(source, options, device);
        REQUIRE(result.code == StatusCode::INVALID_ARGUMENT && !device);
    };
    invalid();
    source.endpoint.ip = "not-an-ip";
    invalid();
    source.endpoint.ip = "0.0.0.0";
    invalid();
    source.endpoint.ip = "::";
    invalid();
    source.endpoint.ip = "192.0.2.1";
    source.gidIndex = 256;
    invalid();
    source.gidIndex = 0;
    source.endpoint.hcaPort = 0;
    invalid();
    source.endpoint.hcaPort = 1;
    options.rdmaRetryTime = 8;
    invalid();
    options.rdmaRetryTime = 7;

    // Use the actual verbs library, without requiring any particular host topology.
    // A name containing a slash cannot match a device in /sys/class/infiniband.
    source.endpoint.hcaName = "kvclient/missing";
    for (auto ip : {"192.0.2.1", "2001:db8::1"}) {
        source.endpoint.ip = ip;
        const auto result = cpu_roce::OpenDevice(source, options, device);
        REQUIRE(result.code == StatusCode::NOT_FOUND || result.code == StatusCode::IO_ERROR);
        REQUIRE(!result.message.empty() && !device);
    }
}
