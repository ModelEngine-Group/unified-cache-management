// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <limits>
#include <new>
#include <vector>
#include "buffer/kv_codec.h"
#include "buffer/kv_protocol.h"
#include "kvclient/buffer_manager.h"
#include "stubs/provider.h"
#include "test_check.h"

using namespace kvclient;
using namespace kvclient::hostwire;

namespace {

// Only supply aligned memory. This test drives the consumer head and response bytes explicitly.
struct Storage : test::Provider {
    static constexpr std::align_val_t alignment{alignof(RingProgress)};
    unsigned live{};
    std::size_t mirrorBytes{};
    std::size_t shareBytes{};
    bool missingDevice{};
    bool mirrored{};
    alignas(64) RingProgress device[kSharePrefix / sizeof(RingProgress)]{};
    bool blockMirrorFree{};

    Status Malloc(std::size_t bytes, MemType type, MemAddr& out) override
    {
        void* ptr = ::operator new(bytes, alignment);
        (type == MemType::Mirror ? mirrorBytes : shareBytes) = bytes;
        out = {ptr, missingDevice ? nullptr : (mirrored ? device : ptr)};
        ++live;
        return Status::OK();
    }

    Status Free(MemType type, MemAddr& addr) override
    {
        if (type == MemType::Mirror && blockMirrorFree) { return {StatusCode::RESOURCE_BUSY, {}}; }
        REQUIRE(addr.hostAddr && live);
        ::operator delete(addr.hostAddr, alignment);
        addr = {};
        --live;
        return Status::OK();
    }

    ~Storage() override { REQUIRE(!live); }
};

void CheckLayout()
{
    Storage storage, other;
    BufferManager buffers;
    IoLimits limits;
    const auto invalid = [&] {
        REQUIRE(buffers.Init(limits, storage).code == StatusCode::INVALID_ARGUMENT);
        REQUIRE(!storage.live);
    };
    limits.sgesPerGroup = 1025;
    invalid();
    limits.sgesPerGroup = 1024;
    limits.maxInflightWqe = 0;
    invalid();
    limits.maxInflightWqe = std::numeric_limits<std::size_t>::max();
    invalid();
    limits.maxInflightWqe = 1;
    limits.sendCores = 0;
    invalid();
    limits.sendCores = 1;
    limits.workersPerCore = 0;
    invalid();
    limits.workersPerCore = kSharePrefix / sizeof(RingProgress) + 1;
    invalid();
    limits.workersPerCore = 3;
    storage.missingDevice = true;
    invalid();
    storage.missingDevice = false;
    REQUIRE(buffers.Init(limits, storage).ok());
    REQUIRE(buffers.Init(limits, other).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(storage.live == 2 && !other.live);
    const auto& layout = buffers.Layout();
    REQUIRE(layout.groupCount == 6 && layout.wrGroupCount == 24 && layout.rings.size() == 3);
    for (WorkerId i = 0; i < layout.rings.size(); ++i) {
        const auto& ring = layout.rings[i];
        REQUIRE(ring.worker == i && ring.firstSGEGroupId == i && ring.lastSGEGroupId == i + 3);
        REQUIRE(ring.stride == 3 && ring.host == ring.device);
        REQUIRE(Position(ring.host->head) == i + 3 && Position(ring.host->tail) == i + 3);
    }
    // Free(Share) succeeds first. A retry must only free Mirror.
    storage.blockMirrorFree = true;
    REQUIRE(buffers.Shutdown().code == StatusCode::RESOURCE_BUSY);
    REQUIRE(!layout.shareAddr.hostAddr && layout.mirrorAddr.hostAddr && storage.live == 1);
    REQUIRE(buffers.Init(limits, other).code == StatusCode::RESOURCE_BUSY);
    storage.blockMirrorFree = false;
    REQUIRE(buffers.Shutdown().ok() && layout.rings.empty() && !storage.live);
    REQUIRE(buffers.Init(limits, other).ok() && other.live == 2);
    REQUIRE(buffers.Shutdown().ok() && !other.live);
}

void CheckRingCapacity()
{
    Storage storage;
    BufferManager buffers;
    IoLimits limits;
    limits.sgesPerGroup = 32;
    limits.maxInflightWqe = 1;
    for (bool mirrored : {false, true}) {
        storage.mirrored = mirrored;
        limits.workersPerCore = 33;
        REQUIRE(buffers.Init(limits, storage).code == StatusCode::INVALID_ARGUMENT &&
                !storage.live);
        limits.workersPerCore = 32;
        REQUIRE(buffers.Init(limits, storage).ok());
        const auto& layout = buffers.Layout();
        REQUIRE(layout.rings.size() == 32 && layout.responseOffset == 4096);
        auto* host = static_cast<RingProgress*>(layout.shareAddr.hostAddr);
        auto* device = static_cast<RingProgress*>(layout.shareAddr.deviceAddr);
        for (const auto& ring : layout.rings) {
            REQUIRE(ring.host == host + ring.worker && ring.device == device + ring.worker);
            REQUIRE(Position(ring.host->head) == ring.lastSGEGroupId);
            REQUIRE(Position(ring.host->tail) == ring.lastSGEGroupId);
        }
        REQUIRE(buffers.Shutdown().ok());
    }
}

void CheckGroupStorage()
{
    Storage storage;
    BufferManager buffers;
    IoLimits limits;
    limits.workersPerCore = 1;
    limits.maxInflightWqe = 65;
    const auto check = [&](std::size_t capacity, std::size_t groups) {
        REQUIRE(buffers.Init(limits, storage).ok());
        const auto& layout = buffers.Layout();
        REQUIRE(layout.sgesPerGroup == capacity && layout.groupCount == groups);
        REQUIRE(layout.wrGroupCount == groups * kResponseRatio);
        const auto sendBytes = 256 + capacity * sizeof(SGEBuffer);
        const auto replyBytes = 256 + capacity * sizeof(WriteRsp);
        REQUIRE(storage.mirrorBytes == groups * sendBytes);
        REQUIRE(storage.shareBytes == kSharePrefix + groups * kResponseRatio * replyBytes);
        REQUIRE(Sending(layout, 1).meta ==
                static_cast<std::byte*>(layout.mirrorAddr.hostAddr) + sendBytes);
        REQUIRE(Receiving(layout, 1).meta ==
                static_cast<std::byte*>(layout.shareAddr.hostAddr) + kSharePrefix + replyBytes);
        REQUIRE(buffers.Shutdown().ok());
    };
    // One spare in the single Worker ring, in addition to the groups covering 65 WQEs.
    check(1024, 2);
    limits.sgesPerGroup = 32;
    check(32, 4);
    limits.sgesPerGroup = 33;
    check(33, 3);

    // Two Workers need two spares, even when the active groups split unevenly.
    limits.workersPerCore = 2;
    limits.maxInflightWqe = 256;
    limits.sgesPerGroup = 32;
    check(32, 10);
    limits.maxInflightWqe = 257;
    check(32, 11);
}

void CheckPayloadLimits()
{
    BufferManager buffers;
    // The first entry follows the fixed SQE header.
    struct Case {
        Command op;
        std::size_t firstIoBytes;
        std::size_t maxIo;
    };
    constexpr Case cases[] = {
        {Command::Load,          100, 110},
        {Command::Store,         100, 110},
        {Command::Delete,        80,  254},
        {Command::Exist,         80,  256},
        {Command::KeepAlive,     64,  1  },
        {Command::GetCustomInfo, 64,  1  }
    };
    for (auto [op, firstIoBytes, maxIo] : cases) {
        std::size_t count = 99;
        REQUIRE(buffers.PayloadLimit(op, firstIoBytes - 1, count).code ==
                StatusCode::INVALID_ARGUMENT);
        REQUIRE(count == 0);
        REQUIRE(buffers.PayloadLimit(op, firstIoBytes, count).ok() && count == 1);
        REQUIRE(buffers.PayloadLimit(op, 8192, count).ok());
        REQUIRE(count == maxIo);
    }
}

void CheckBatchResources()
{
    Storage storage;
    BufferManager buffers;
    IoLimits limits;
    limits.maxInflightWqe = 3;
    limits.sgesPerGroup = kMinSlotsPerGroup;
    REQUIRE(buffers.Init(limits, storage).ok());
    GroupId id{};
    REQUIRE(buffers.AllocateSGEGroup(0, id).ok());
    SlotKey keys[3]{};
    REQUIRE(buffers.AllocateSGEBuffer(id, {keys, 3}).allocated == 3);

    ResolvedIo io{};
    io.key.back() = std::byte{1};
    io.buffer.region.addr = 4096;
    io.buffer.region.size = 64;
    std::vector<const ResolvedIo*> entries(kv::kMaxExistBatchNumber, &io);
    SubBatch batch{};
    batch.io = {entries.data(), entries.size()};
    const auto group = Sending(buffers.Layout(), id);
    constexpr Command commands[] = {Command::Store, Command::Load, Command::Exist};
    for (std::size_t index = 0; index < std::size(commands); ++index) {
        const auto command = commands[index];
        batch.request = {10, command, {}};
        batch.realIoNum =
            command == Command::Exist ? kv::kMaxExistBatchNumber : kv::kMaxBatchNumber;
        if (command != Command::Exist) {
            // Reject an extra rkey before the provider can write into the scratch array.
            ++batch.realIoNum;
            REQUIRE(buffers.Encode(id, keys[index], batch, {7, 2}).code ==
                    StatusCode::INVALID_ARGUMENT);
            REQUIRE(storage.cid == index);
            --batch.realIoNum;
        }
        REQUIRE(buffers.Encode(id, keys[index], batch, {7, 2}).ok());
        const auto& slot = group.slots[index];
        REQUIRE(slot.meta[kEncoded] == std::byte{1});
        REQUIRE(Cid(slot) == index + 1);
        if (command == Command::Exist) {
            REQUIRE(SendBytes(slot) ==
                    kv::kSqeHeaderBytes + batch.realIoNum * kv::kKeyEntrySizeBytes);
        } else {
            const auto last =
                kv::kSqeHeaderBytes + (batch.realIoNum - 1) * kv::kBatchEntrySizeBytes;
            REQUIRE(Read<std::uint32_t>(slot.payload, last + 31) == batch.realIoNum + 1);
        }
    }
}

void CheckSlots()
{
    Storage storage;
    BufferManager buffers;
    IoLimits limits;
    limits.maxInflightWqe = 2;
    REQUIRE(buffers.Init(limits, storage).ok());
    GroupId id{};
    REQUIRE(!buffers.AllocateSGEGroup(2, id).ok());
    REQUIRE(buffers.AllocateSGEGroup(1, id).ok() && id == 1);
    REQUIRE(buffers.AllocateSGEGroup(1, id).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(buffers.AllocateSGEBuffer(id, {}).status.code == StatusCode::INVALID_ARGUMENT);
    SlotKey keys[3]{};
    auto slots = buffers.AllocateSGEBuffer(id, {keys, 2});
    REQUIRE(slots.status.ok() && slots.allocated == 2 && slots.exhaustedWqe);
    auto blocked = buffers.AllocateSGEBuffer(id, {keys + 2, 1});
    REQUIRE(blocked.status.code == StatusCode::RESOURCE_BUSY && !blocked.allocated &&
            blocked.exhaustedWqe);
    ResolvedIo data[9]{};
    // The command order need not match the order in Task storage.
    const ResolvedIo* const io[] = {&data[2], &data[1], &data[0], &data[3], &data[4],
                                    &data[5], &data[6], &data[7], &data[8]};
    data[2].key.back() = std::byte{11};
    data[2].buffer.region.addr = 4096;
    data[2].buffer.region.size = 64;
    data[1].key.back() = std::byte{47};
    data[1].buffer.handle = 19;
    data[1].buffer.region.addr = 1234;
    data[1].buffer.region.size = 32;
    data[1].offset = 13;
    SubBatch batch{};
    batch.request = {10, Command::Store, {}};
    batch.io = {io, 2};
    batch.realIoNum = 3;
    constexpr PathId path{7, 2};
    REQUIRE(!buffers.Encode(id, keys[0], batch, path).ok());
    batch.realIoNum = 2;
    REQUIRE(!buffers.Encode(id, {keys[0].wrGroupId + 1, 0}, batch, path).ok());
    REQUIRE(buffers.Encode(id, keys[0], batch, path).ok());
    REQUIRE(!buffers.Encode(id, keys[0], batch, path).ok());
    buffers.MarkSignaled(id, 0);
    SealedGroup sealed;
    REQUIRE(!buffers.SealSGEGroup(id, sealed).ok());
    batch.request.command = Command::Exist;
    batch.io = {io, 9};
    batch.realIoNum = 9;
    batch.retriesLeft = 0;
    REQUIRE(buffers.Encode(id, keys[1], batch, path).ok());
    auto start = std::chrono::steady_clock::now();
    REQUIRE(buffers.SealSGEGroup(id, sealed).ok() && sealed.SlotCount() == 2);
    const auto& layout = buffers.Layout();
    const auto& first = Sending(layout, id).slots[0];
    REQUIRE(first.meta[kSignal] == std::byte{1} && Op(first.meta) == Command::Store);
    REQUIRE(Cid(first) != 0 && SendBytes(first) == 136 && SqeSize(first) == 136);
    REQUIRE(Read<ResolvedKey>(first.payload, kv::kSqeHeaderBytes + 4) == data[2].key);
    const auto* secondIo = first.payload + kv::kSqeHeaderBytes + kv::kBatchEntrySizeBytes;
    REQUIRE(Read<ResolvedKey>(secondIo, 4) == data[1].key);
    REQUIRE(Read<std::uint32_t>(secondIo, 31) == 3);  // Port rkey, not MRHandle 19.
    REQUIRE(Read<std::uint64_t>(secondIo, 20) == 1234);
    REQUIRE((Read<std::uint32_t>(secondIo, 28) & 0xffffffU) == 32);
    REQUIRE(Read<std::uint32_t>(secondIo, 0) == 13);
    const auto& exist = Sending(layout, id).slots[1];
    REQUIRE(Cid(exist) && Cid(exist) != Cid(first));
    REQUIRE(Read<std::uint32_t>(exist.payload, 40) == (9U | 1U << 16));

    auto responses = Receiving(layout, sealed.ResponseGroupId());
    auto& store = responses.slots[0];
    auto& query = responses.slots[1];
    REQUIRE(Read<std::uintptr_t>(first.payload, 12) ==
            reinterpret_cast<std::uintptr_t>(Reply(store)));
    ResponseView view;
    std::int64_t cursor = -1;
    REQUIRE(!buffers.NextWRGroup(0, 0, cursor, view));
    REQUIRE(!buffers.NextWRGroup(1, 2, cursor, view));
    REQUIRE(buffers.NextWRGroup(0, 2, cursor, view) && cursor == sealed.ResponseGroupId());
    REQUIRE(view.SlotCount() == 2 && view.SendTime() >= start);
    REQUIRE(view.RetriesLeft(0) == 1 && view.RetriesLeft(1) == 0);
    PathId original{};
    std::size_t count{};
    IoResult result[9]{};
    REQUIRE(view.ReadResponse(0, original, count, {}).code == StatusCode::IN_PROGRESS);
    REQUIRE(count == 2 && original.connId == 7 && original.qpId == 2);
    view.MarkProcessed(0);
    REQUIRE(!view.IsProcessed(0) && !view.ResponseCount());
    REQUIRE(view.ReadResponse(2, original, count, {}).code == StatusCode::INVALID_ARGUMENT);

    // The query returns first. Bits 7 and 8 straddle a byte boundary.
    Write(Reply(query), 0, std::uint32_t{2});
    Write(Reply(query), 12, (0x732U << 17) | Cid(exist));
    Reply(query)[kv::kCqeHeaderBytes] = Bit(7);
    Reply(query)[kv::kCqeHeaderBytes + 1] = Bit(8);
    PublishReply(query);
    REQUIRE(view.ReadResponse(1, original, count, {result, 8}).code ==
            StatusCode::INVALID_ARGUMENT);
    REQUIRE(view.ReadResponse(1, original, count, {result, 9}).ok() && count == 9);
    for (std::size_t i = 0; i < count; ++i) { REQUIRE(result[i].exists == (i >= 7)); }
    view.MarkProcessed(1);
    view.MarkProcessed(1);
    REQUIRE(view.ResponseCount() == 1 && view.IsProcessed(1));
    REQUIRE(buffers.ReleaseWRGroup(view.Id()).code == StatusCode::RESOURCE_BUSY);
    SetEntry(store, 0, StatusCode::BUFFER_NOT_REGISTERED);
    SetEntry(store, 1, StatusCode::IO_ERROR);
    Complete(store, StatusCode::OK);
    REQUIRE(view.ReadResponse(0, original, count, {result, 2}).ok() && count == 2);
    REQUIRE(result[0].code == StatusCode::BUFFER_NOT_REGISTERED && !result[0].exists);
    REQUIRE(result[1].code == StatusCode::IO_ERROR);
    view.MarkProcessed(0);
    REQUIRE(!buffers.ReleaseInflightWQE(0).ok() && !buffers.ReleaseInflightWQE(3).ok());
    REQUIRE(buffers.ReleaseInflightWQE(2).ok());
    REQUIRE(buffers.ReleaseWRGroup(view.Id()).ok());
    REQUIRE(!buffers.NextWRGroup(0, 1, cursor, view));
}

// Cycle the send ring without completing any response. The 65th live WRGroup
// needs a second bitmap word, even though the same two send groups are reused.
void CheckResponsePartition()
{
    Storage storage;
    BufferManager buffers;
    IoLimits limits;
    limits.workersPerCore = 9;
    limits.sgesPerGroup = 33;
    limits.maxInflightWqe = 65;
    REQUIRE(buffers.Init(limits, storage).ok());
    const auto& layout = buffers.Layout();
    auto& ring = *layout.rings[0].host;
    SubBatch probe{};
    probe.request = {
        10, Command::KeepAlive, PathId{7, 2}
    };
    probe.realIoNum = 1;
    for (WRGroupId i = 0; i < 65; ++i) {
        GroupId id{};
        SlotKey slot{};
        SealedGroup group;
        REQUIRE(buffers.AllocateSGEGroup(0, id).ok() && id == (i % 2) * 9);
        REQUIRE(buffers.AllocateSGEBuffer(id, {&slot, 1}).allocated == 1);
        REQUIRE(slot.wrGroupId == i && !slot.slotId);
        REQUIRE(buffers.Encode(id, slot, probe, {7, 2}).ok());
        REQUIRE(Read<std::uintptr_t>(Sending(layout, id).slots[0].payload, 12) ==
                reinterpret_cast<std::uintptr_t>(Reply(Receiving(layout, i).slots[0])));
        REQUIRE(buffers.SealSGEGroup(id, group).ok() && Position(ring.tail) == id);
        Advance(ring.head, id);
    }
    std::int64_t cursor = 62;
    ResponseView view;
    REQUIRE(buffers.NextWRGroup(0, 2, cursor, view) && view.Id() == 64);
    REQUIRE(buffers.NextWRGroup(0, 2, cursor, view) && view.Id() == 0);
    cursor = 1;
    REQUIRE(buffers.NextWRGroup(1, 2, cursor, view) && view.Id() == 3);
    for (WRGroupId i = 0; i < 65; ++i) {
        cursor = -1;
        REQUIRE(buffers.NextWRGroup(0, 1, cursor, view) && view.Id() == i);
        REQUIRE(view.RetriesLeft(0) == 0);  // KeepAlive has no business retry.
        Complete(Receiving(layout, i).slots[0], StatusCode::OK);
        PathId path{};
        std::size_t count{};
        REQUIRE(view.ReadResponse(0, path, count, {}).ok() && count == 1);
        view.MarkProcessed(0);
        REQUIRE(buffers.ReleaseInflightWQE(1).ok() && buffers.ReleaseWRGroup(i).ok());
    }
}

}  // namespace

int main()
{
    CheckLayout();
    CheckRingCapacity();
    CheckGroupStorage();
    CheckPayloadLimits();
    CheckBatchResources();
    CheckSlots();
    CheckResponsePartition();
}
