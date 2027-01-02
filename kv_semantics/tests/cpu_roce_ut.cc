// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <atomic>
#include <cstring>
#include <limits>
#include <thread>
#include "buffer/host_wire.h"
#include "kvclient/buffer_manager.h"
#include "kvclient/cpu_roce_provider.h"
#include "provider/cpu_roce/roce_wire.h"
#include "stubs/cpu_roce_appliance.h"
#include "test_check.h"

namespace {
using namespace kvclient;
using namespace std::chrono_literals;

void Frames()
{
    using namespace roce;
    std::vector<std::uint8_t> frame;
    Message message;
    std::string error;
    auto decode = [&] { return DecodeMessage(frame.data(), frame.size(), message, error).ok(); };
    auto checksum = [&] {
        const auto crc = Crc32c(frame.data() + 4, frame.size() - 4);
        for (int i = 0; i < 4; ++i) { frame[i] = crc >> (24 - 8 * i); }
    };
    constexpr std::uint8_t input[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    REQUIRE(Crc32c(input, sizeof(input)) == 0x58e3fa20U);
    REQUIRE(EncodeCapabilityRequest({1, 0, 0x1234}, frame).ok());
    REQUIRE(frame.size() == 176 && frame[15] == 160 && frame[47] == 4);
    REQUIRE(frame[50] == 0x34 && frame[51] == 0x12 && decode() && !message.capabilityReply);
    REQUIRE(!DecodeMessage(nullptr, frame.size(), message, error).ok());
    for (std::size_t n = 0; n < frame.size(); ++n) {
        REQUIRE(!DecodeMessage(frame.data(), n, message, error).ok());
    }
    Capabilities caps;
    caps.keyLength = 16;
    caps.queueNum = 5;
    caps.deleteKeyBatch = 20;
    caps.controllerId = 1234;
    REQUIRE(EncodeCapabilityReply(caps, frame).ok() && decode());
    REQUIRE(message.capabilityReply && message.capabilities.controllerId == 1234);
    REQUIRE(message.capabilities.deleteKeyBatch == 20 && message.capabilities.keyLength == 16);
    // In the 36-byte capability table, the low byte of
    // exist_key_batch is not key_length, even when it happens to equal 16.
    frame[47] = 36;
    frame[48 + 26] = 16;
    frame[48 + 28] = 8;
    checksum();
    REQUIRE(decode() && message.capabilities.keyLength == 8 &&
            message.capabilities.existKeyBatch == 16);
    frame[48 + 28] = 16;
    checksum();
    REQUIRE(decode() && message.capabilities.keyLength == 16 &&
            message.capabilities.controllerId == 1234);
    frame.back() ^= 1;
    REQUIRE(!decode());
    frame[47] = 129;  // Even a valid checksum cannot extend the private area.
    checksum();
    REQUIRE(!decode());
    QpInfo qp;
    REQUIRE(!EncodeConnectRequest(kWireCmdConnectRequest, qp, frame).ok());
    qp.totalQpNum = 2;
    qp.qpn[0] = 0xaabbcc;
    qp.qpn[1] = 9;
    qp.mtu = 5;
    REQUIRE(EncodeConnectRequest(kWireCmdConnectResponse, qp, frame).ok() && decode());
    REQUIRE(frame.size() == 56 && frame[49] == 0xaa && message.qp.qpn[1] == 9);
    frame[35] = 3;
    checksum();
    REQUIRE(!decode());
    frame[35] = 2;
    frame[34] = 6;
    checksum();
    REQUIRE(!decode());
    REQUIRE(EncodeConnectDone(frame).ok() && decode());
    REQUIRE(EncodeDisconnect(frame).ok() && decode());
}

void Lifecycle()
{
    cpu_roce::CpuRoceAppliance peer;
    CpuRoceProvider provider;
    BufferManager buffers;
    MemAddr addr{};
    REQUIRE(provider.Malloc(0, MemType::Share, addr).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(provider.Malloc(85, MemType::Share, addr).ok() && addr.hostAddr == addr.deviceAddr);
    REQUIRE(provider.Free(MemType::Mirror, addr).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(provider.Free(MemType::Share, addr).ok() && !addr.hostAddr && !addr.deviceAddr);
    REQUIRE(provider.Free(MemType::Share, addr).code == StatusCode::INVALID_ARGUMENT);
    QpEvent event;
    REQUIRE(provider.WaitQPEvent(event).code == StatusCode::NOT_INITIALIZED);
    IoLimits io;
    io.workersPerCore = 1;
    io.sgesPerGroup = 33;
    io.maxInflightWqe = io.sgesPerGroup;
    REQUIRE(buffers.Init(io, provider).ok());
    auto layout = buffers.Layout();
    static const auto normalProbe = layout.replyReady;
    static std::atomic<unsigned> testToken{0};
    layout.replyReady = [](const WriteRsp& reply, std::uint16_t token) noexcept {
        const auto expected = testToken.load();
        return expected ? expected == token : normalProbe(reply, token);
    };
    ConnectionOptions options;
    REQUIRE(provider.Init(io, options, layout).code == StatusCode::INVALID_ARGUMENT);
    SourceEndpoint src{};
    src.endpoint.ip = "127.0.0.1";
    src.endpoint.hcaPort = 1;
    src.role = SourceRole::Primary;
    options.sources.push_back(src);
    src.endpoint.port = 1;
    options.sources.push_back(src);
    auto bad = layout;
    bad.replyReady = nullptr;
    REQUIRE(provider.Init(io, options, bad).code == StatusCode::INVALID_ARGUMENT);
    bad = layout;
    --bad.sgesPerGroup;
    REQUIRE(provider.Init(io, options, bad).code == StatusCode::INVALID_ARGUMENT);
    bad = layout;
    ++bad.rings[0].stride;
    REQUIRE(provider.Init(io, options, bad).code == StatusCode::INVALID_ARGUMENT);
    options.rdmaRetryTime = 8;
    REQUIRE(provider.Init(io, options, layout).code == StatusCode::INVALID_ARGUMENT);
    options.rdmaRetryTime = 7;
    REQUIRE(provider.Init(io, options, layout).ok());
    REQUIRE(provider.Init(io, options, layout).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(provider.Free(MemType::Share, layout.shareAddr).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(provider.WaitQPEvent(event).code == StatusCode::TIMEOUT);
    REQUIRE(provider.AsyncSend({}, layout.mirrorAddr, layout.shareAddr).code ==
            StatusCode::INVALID_ARGUMENT);
    REQUIRE(peer.liveRegions == 2);
    ConnectionSpec spec{};
    spec.id = 12;
    spec.target = Target::M800;
    spec.destination.ip = "127.0.0.1";
    spec.destination.port = peer.Port();
    NegotiatedPath path;
    REQUIRE(provider.CreateConnection(spec, path).code == StatusCode::INVALID_ARGUMENT);
    spec.source = src;
    REQUIRE(provider.CreateConnection(spec, path).ok());
    REQUIRE(path.qpCount == 2 && path.maxIo.at(Command::Load) == 16);
    REQUIRE(provider.CreateConnection(spec, path).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(provider.RequestQPError({spec.id, 2}).code == StatusCode::NOT_FOUND);
    std::vector<RegisteredMemory> records;
    MemoryRegion mr{};
    mr.addr = std::numeric_limits<std::uintptr_t>::max();
    mr.size = 8;
    REQUIRE(provider.RegisterRegions({&mr, 1}, records).code == StatusCode::INVALID_ARGUMENT);
    std::uint64_t value = 777;
    mr.addr = reinterpret_cast<std::uintptr_t>(&value);
    REQUIRE(provider.RegisterRegions({&mr, 1}, records).ok() && peer.liveRegions == 4);

    // Both the data key and the response key must belong to the SECOND port's PD.
    ResolvedIo data{};
    data.key.back() = std::byte{1};
    data.buffer = {mr, records.front().handle};
    const auto* entry = &data;
    SubBatch batch{};
    batch.request = {spec.node, Command::Store, {}};
    batch.io = {&entry, 1};
    batch.realIoNum = 1;
    GroupId group{};
    // Fill an odd-sized group. The peer checks every WRITE against the registered MR.
    std::vector<SlotKey> slots(io.sgesPerGroup);
    REQUIRE(buffers.AllocateSGEGroup(0, group).ok());
    const auto allocated = buffers.AllocateSGEBuffer(group, {slots.data(), slots.size()});
    REQUIRE(allocated.status.ok() && allocated.allocated == slots.size());
    for (const auto& slot : slots) {
        REQUIRE(buffers.Encode(group, slot, batch, {spec.id, 1}).ok());
    }
    // The slot is already the final SQE and owns its registrations before Seal/AsyncSend.
    const auto& first = hostwire::Sending(layout, group).slots[0];
    REQUIRE(hostwire::SendBytes(first) == 100);
    REQUIRE(provider.UnregisterRegions({records.data(), 1}).code == StatusCode::RESOURCE_BUSY);
    buffers.MarkSignaled(group, slots.back().slotId);
    SealedGroup sealed;
    REQUIRE(buffers.SealSGEGroup(group, sealed).ok());
    REQUIRE(provider.AsyncSend(sealed, layout.mirrorAddr, layout.shareAddr).ok());
    ResponseView view;
    std::int64_t cursor = -1;
    REQUIRE(buffers.NextWRGroup(0, 1, cursor, view));
    PathId original{};
    std::size_t count{};
    IoResult result;
    Status status;
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    // Neither a completed SEND nor a disk WRITE decodes another scanner's slot.
    while (!peer.sentCompletions || peer.replies != slots.size()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    auto image = hostwire::Receiving(layout, view.Id());
    REQUIRE(provider.UnregisterRegions({records.data(), 1}).code == StatusCode::RESOURCE_BUSY);
    for (const auto& slot : slots) {
        REQUIRE(!hostwire::Published(image.slots[slot.slotId].meta[hostwire::kReady]));
        do {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
            status = view.ReadResponse(slot.slotId, original, count, {&result, 1});
        } while (status.code == StatusCode::IN_PROGRESS ||
                 status.code == StatusCode::RESOURCE_BUSY);
        REQUIRE(status.ok() && result.code == StatusCode::OK);
        REQUIRE(count == 1 && original.connId == spec.id && original.qpId == 1);
        view.MarkProcessed(slot.slotId);
    }
    REQUIRE(peer.replies == slots.size());
    REQUIRE(buffers.ReleaseInflightWQE(slots.size()).ok() &&
            buffers.ReleaseWRGroup(view.Id()).ok());
    // Replace the packet with opaque bytes. The transport must use the slot length and
    // the original port token even when neither can be recovered from the payload.
    SlotKey opaque{};
    REQUIRE(buffers.AllocateSGEGroup(0, group).ok());
    REQUIRE(buffers.AllocateSGEBuffer(group, {&opaque, 1}).allocated == 1);
    REQUIRE(buffers.Encode(group, opaque, batch, {spec.id, 1}).ok());
    auto& packet = hostwire::Sending(layout, group).slots[opaque.slotId];
    std::memset(packet.payload, 0, sizeof(packet.payload));
    REQUIRE(hostwire::SendBytes(packet) == 100);
    buffers.MarkSignaled(group, opaque.slotId);
    REQUIRE(buffers.SealSGEGroup(group, sealed).ok());
    peer.next = cpu_roce::CpuRoceAppliance::Fault::Stall;
    testToken = UINT16_MAX;
    const auto completions = peer.sentCompletions.load();
    REQUIRE(provider.AsyncSend(sealed, layout.mirrorAddr, layout.shareAddr).ok());
    cursor = -1;
    REQUIRE(buffers.NextWRGroup(0, 1, cursor, view));
    while (peer.sentCompletions == completions) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    REQUIRE(peer.lastSendBytes == 100 && peer.commands == slots.size() + 1);
    auto poll = [&] {
        do {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            status = view.ReadResponse(0, original, count, {&result, 1});
        } while (status.code == StatusCode::RESOURCE_BUSY);
        return status.code;
    };
    REQUIRE(poll() == StatusCode::IN_PROGRESS);
    REQUIRE(provider.UnregisterRegions({records.data(), 1}).code == StatusCode::RESOURCE_BUSY);
    testToken = static_cast<unsigned>(slots.size() + 1);
    REQUIRE(poll() == StatusCode::OK);
    testToken = 0;
    view.MarkProcessed(0);
    REQUIRE(buffers.ReleaseInflightWQE(1).ok() && buffers.ReleaseWRGroup(view.Id()).ok());

    // A local PackSqe rejection must not post, publish before submission, or leak the pinned MR.
    data.key = {};
    SlotKey rejected{};
    REQUIRE(buffers.AllocateSGEGroup(0, group).ok());
    REQUIRE(buffers.AllocateSGEBuffer(group, {&rejected, 1}).allocated == 1);
    REQUIRE(buffers.Encode(group, rejected, batch, {spec.id, 1}).ok());
    REQUIRE(buffers.SealSGEGroup(group, sealed).ok());
    cursor = -1;
    REQUIRE(buffers.NextWRGroup(0, 1, cursor, view));
    do {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        status = view.ReadResponse(0, original, count, {&result, 1});
    } while (status.code == StatusCode::RESOURCE_BUSY);
    REQUIRE(status.code == StatusCode::IN_PROGRESS);
    REQUIRE(provider.AsyncSend(sealed, layout.mirrorAddr, layout.shareAddr).ok());
    do {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
        status = view.ReadResponse(0, original, count, {&result, 1});
    } while (status.code == StatusCode::IN_PROGRESS || status.code == StatusCode::RESOURCE_BUSY);
    REQUIRE(status.ok() && result.code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(peer.commands == slots.size() + 1);
    view.MarkProcessed(0);
    REQUIRE(buffers.ReleaseInflightWQE(1).ok() && buffers.ReleaseWRGroup(view.Id()).ok());
    REQUIRE(provider.UnregisterRegions({records.data(), 1}).ok());
    // Exercise both a non-default event and zero (a valid CQ event code).
    for (std::uint32_t code : {23u, 0u}) {
        peer.nextEvent = code;
        do {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            status = provider.WaitQPEvent(event);
        } while (status.code == StatusCode::TIMEOUT);
        REQUIRE(status.ok() && event.deviceEvent == code && event.path.connId == spec.id);
        REQUIRE(provider.RequestQPError(event.path).ok());
    }
    REQUIRE(provider.RequestQPError(original).ok());
    REQUIRE(provider.DeleteConnection(spec.id).ok());
    REQUIRE(provider.DeleteConnection(spec.id).code == StatusCode::NOT_FOUND);
    peer.failSendReleaseOnce = true;
    REQUIRE(provider.Shutdown().code == StatusCode::IO_ERROR && peer.liveRegions == 2);
    peer.failDeregisterOnce = true;
    REQUIRE(provider.Shutdown().code == StatusCode::IO_ERROR && peer.liveRegions == 2);
    REQUIRE(provider.Init(io, options, layout).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(buffers.Shutdown().code == StatusCode::RESOURCE_BUSY);
    REQUIRE(provider.Shutdown().ok() && !peer.liveQueues && !peer.liveRegions);
    REQUIRE(provider.Init(io, options, layout).ok() && provider.Shutdown().ok());
    REQUIRE(buffers.Shutdown().ok());
}
void AcceleratorBackendRegistration()
{
    for (const auto backendType : {MemoryBackendType::CUDA, MemoryBackendType::ASCEND}) {
        cpu_roce::CpuRoceAppliance peer;
        MemoryBackendConfig backend;
        backend.type = backendType;
        backend.deviceId = 0;
        CpuRoceProvider provider(backend);
        BufferManager buffers;
        IoLimits io;
        io.workersPerCore = 1;
        io.sgesPerGroup = 33;
        io.maxInflightWqe = io.sgesPerGroup;
        REQUIRE(buffers.Init(io, provider).ok());
        auto layout = buffers.Layout();
        ConnectionOptions options;
        SourceEndpoint source{};
        source.endpoint.ip = "127.0.0.1";
        source.endpoint.hcaPort = 1;
        source.role = SourceRole::Primary;
        options.sources.push_back(source);
        REQUIRE(provider.Init(io, options, layout).ok());

        // The appliance only records this registration. It does not emulate accelerator DMA.
        MemoryRegion region{};
        region.memoryType = kv::MemoryType::DEVICE;
        region.addr = 0x100000000ULL;
        region.size = sizeof(std::uint64_t);
        std::vector<RegisteredMemory> records;
        region.deviceId = -2;
        REQUIRE(provider.RegisterRegions({&region, 1}, records).code ==
                StatusCode::INVALID_ARGUMENT);
        region.deviceId = 1;
        REQUIRE(provider.RegisterRegions({&region, 1}, records).code ==
                StatusCode::INVALID_ARGUMENT);
        region.deviceId = 0;
        REQUIRE(provider.RegisterRegions({&region, 1}, records).ok());
        REQUIRE(records.size() == 1 && records.front().region.addr == region.addr);
        REQUIRE(provider.UnregisterRegions({records.data(), records.size()}).ok());
        REQUIRE(provider.Shutdown().ok());
        REQUIRE(buffers.Shutdown().ok());
    }
}

}  // namespace

int main()
{
    Frames();
    Lifecycle();
    AcceleratorBackendRegistration();
}
