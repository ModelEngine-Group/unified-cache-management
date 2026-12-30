// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <limits>
#include <new>
#include "buffer/host_wire.h"
#include "kvclient/fake_provider.h"
#include "test_check.h"

using namespace kvclient;

namespace {

// The smallest legal ring. Valid submitted groups are produced by BufferManager in runtime_storage.
struct Fixture {
    FakeProvider fake;
    BufferLayout layout{};
    IoLimits limits;
    ConnectionOptions options;

    Fixture()
    {
        limits.workersPerCore = 1;
        limits.sgesPerGroup = 33;
        layout.sgesPerGroup = limits.sgesPerGroup;
        options.dataQps = 2;
        options.adminQp = true;
        options.maxInflightIo = 13;
        layout.groupCount = 2;
        layout.wrGroupCount = layout.groupCount * kResponseRatio;
        layout.responseOffset = hostwire::kSharePrefix;
        const auto mirrorBytes = layout.groupCount * SGEGroup::Bytes(layout.sgesPerGroup);
        const auto shareBytes =
            layout.responseOffset + layout.wrGroupCount * WRGroup::Bytes(layout.sgesPerGroup);
        REQUIRE(fake.Malloc(mirrorBytes, MemType::Mirror, layout.mirrorAddr).ok());
        REQUIRE(fake.Malloc(shareBytes, MemType::Share, layout.shareAddr).ok());
        auto* ring = new (layout.shareAddr.hostAddr) RingProgress{};
        layout.rings.push_back({0, 0, 1, 1, ring, ring});
    }

    void Start() { REQUIRE(fake.Init(limits, options, layout).ok()); }

    ~Fixture()
    {
        REQUIRE(fake.Shutdown().ok());
        REQUIRE(fake.Free(MemType::Share, layout.shareAddr).ok());
        REQUIRE(fake.Free(MemType::Mirror, layout.mirrorAddr).ok());
    }
};

void LayoutAndLifetime()
{
    Fixture f;
    auto& fake = f.fake;
    QpEvent event{};
    REQUIRE(fake.WaitQPEvent(event).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(fake.RequestQPError({}).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(fake.AsyncSend({}, {}, {}).code == StatusCode::NOT_INITIALIZED);
    MemAddr empty{};
    REQUIRE(fake.Malloc(0, MemType::Share, empty).code == StatusCode::INVALID_ARGUMENT);
    auto invalid = [&](const BufferLayout& layout) {
        REQUIRE(fake.Init(f.limits, f.options, layout).code == StatusCode::INVALID_ARGUMENT);
    };
    auto layout = f.layout;
    --layout.sgesPerGroup;
    invalid(layout);  // Storage is large enough, but the strides disagree.
    layout.sgesPerGroup = f.limits.sgesPerGroup = 31;
    invalid(layout);
    layout.sgesPerGroup = f.limits.sgesPerGroup = 34;
    invalid(layout);  // Both settings agree but exceed the actual allocation.
    f.limits.sgesPerGroup = f.layout.sgesPerGroup;
    layout = f.layout;
    const auto shareBytes =
        layout.responseOffset + layout.wrGroupCount * WRGroup::Bytes(layout.sgesPerGroup);
    REQUIRE(fake.Malloc(shareBytes - 1, MemType::Share, layout.shareAddr).ok());
    auto* ring = new (layout.shareAddr.hostAddr) RingProgress{};
    layout.rings.front().host = layout.rings.front().device = ring;
    invalid(layout);
    REQUIRE(fake.Free(MemType::Share, layout.shareAddr).ok());
    layout = f.layout;
    layout.groupCount = 1;
    layout.wrGroupCount = kResponseRatio;
    invalid(layout);
    layout = f.layout;
    layout.rings.front().device = nullptr;
    invalid(layout);
    layout = f.layout;
    ++layout.responseOffset;
    invalid(layout);
    layout = f.layout;
    ++layout.groupCount;
    layout.wrGroupCount += kResponseRatio;
    invalid(layout);
    f.options.dataQps = 256;
    invalid(f.layout);  // Includes the additional admin QP.
    f.options.adminQp = false;
    // Startup has launched a sender before it discovers the invalid NUMA affinity.
    // Its thread and borrowed layout must be released for the next attempt.
    f.limits.numaNode = std::numeric_limits<std::int32_t>::max();
    invalid(f.layout);
    f.limits.numaNode = -1;
    f.Start();
    REQUIRE(fake.Init(f.limits, f.options, f.layout).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(fake.Free(MemType::Mirror, f.layout.mirrorAddr).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(fake.AsyncSend({}, f.layout.mirrorAddr, f.layout.shareAddr).code ==
            StatusCode::INVALID_ARGUMENT);
    REQUIRE(fake.Shutdown().ok());
    REQUIRE(fake.Shutdown().ok());
    f.Start();
}

void PathsAndEvents()
{
    Fixture f;
    auto& fake = f.fake;
    ConnectionSpec spec{};
    spec.id = 42;
    spec.node = 7;
    spec.target = Target::M900;
    NegotiatedPath path{};
    REQUIRE(fake.CreateConnection(spec, path).code == StatusCode::NOT_INITIALIZED);
    f.Start();
    fake.FailNextConnections(1);
    REQUIRE(fake.CreateConnection(spec, path).code == StatusCode::CONNECTION_ERROR);
    REQUIRE(fake.CreateConnection(spec, path).ok());
    REQUIRE(path.qpCount == 3);  // M900 includes its configured admin QP.
    REQUIRE(path.mtuBytes == 4096 && path.maxIo.at(Command::KeepAlive) == 1);
    REQUIRE(path.maxIo.at(Command::Exist) > path.maxIo.at(Command::Load));
    REQUIRE(fake.CreateConnection(spec, path).code == StatusCode::INVALID_ARGUMENT);
    spec.target = Target::M800;
    spec.id = 43;
    REQUIRE(fake.CreateConnection(spec, path).ok());
    REQUIRE(path.qpCount == 2);
    REQUIRE(fake.InjectQPError({43, 2}).code == StatusCode::NOT_FOUND);
    REQUIRE(fake.InjectQPError({42, 2}).ok());
    REQUIRE(fake.InjectQPError({42, 2}).ok());
    REQUIRE(fake.RequestQPError({43, 0}).ok());
    REQUIRE(fake.Stats().qpErrors == 2);
    QpEvent event{};
    REQUIRE(fake.WaitQPEvent(event).ok());
    REQUIRE(event.path.connId == 42 && event.path.qpId == 2 && event.deviceEvent != 0);
    // Only injected faults generate events. Deleting a path must discard its queued events.
    REQUIRE(fake.InjectQPError({43, 1}).ok());
    REQUIRE(fake.DeleteConnection(43).ok());
    REQUIRE(fake.WaitQPEvent(event).code == StatusCode::TIMEOUT);
    REQUIRE(fake.DeleteConnection(43).code == StatusCode::NOT_FOUND);
    REQUIRE(fake.Stats().connectionsCreated == 2 && fake.Stats().connectionsDeleted == 1);
    REQUIRE(fake.Shutdown().ok());
    f.Start();
    REQUIRE(fake.Stats().connectionsCreated == 0 && fake.Stats().qpErrors == 0);
    REQUIRE(fake.RequestQPError({42, 1}).code == StatusCode::NOT_FOUND);
}

void RegistrationIsAtomic()
{
    Fixture f;
    auto& fake = f.fake;
    std::array<std::byte, 16> bytes{};
    const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
    MemoryRegion regions[2]{
        {kv::MemoryType::HOST,        address,     8},
        {kv::MemoryType::HOST_PINNED, address + 8, 8}
    };
    std::vector<RegisteredMemory> out;
    REQUIRE(fake.RegisterRegions({regions, 2}, out).code == StatusCode::NOT_INITIALIZED);
    f.Start();
    REQUIRE(fake.RegisterRegions({nullptr, 2}, out).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(fake.RegisterRegions({regions, 2}, out).ok());
    REQUIRE(out.size() == 2 && out[0].handle != out[1].handle);
    REQUIRE(out[0].region.addr == address && out[1].region.addr == address + 8);
    auto token = out[0].handle;
    regions[1].memoryType = kv::MemoryType::DEVICE;
    REQUIRE(fake.RegisterRegions({regions, 2}, out).code == StatusCode::BUFFER_NOT_SUPPORTED);
    regions[1].memoryType = kv::MemoryType::HOST;
    regions[1].addr = std::numeric_limits<std::uintptr_t>::max();
    REQUIRE(fake.RegisterRegions({regions, 2}, out).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(out.size() == 2 && out[0].handle == token);
    auto invalid = out;
    ++invalid[1].tokenId;
    REQUIRE(fake.UnregisterRegions({invalid.data(), 2}).code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(fake.UnregisterRegions({out.data(), 2}).ok());
    REQUIRE(fake.UnregisterRegions({out.data(), 2}).code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(fake.UnregisterRegions({nullptr, 1}).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(fake.Shutdown().ok());
    REQUIRE(fake.UnregisterRegions({out.data(), 2}).code == StatusCode::NOT_INITIALIZED);
}
}  // namespace

int main()
{
    LayoutAndLifetime();
    PathsAndEvents();
    RegistrationIsAtomic();
}
