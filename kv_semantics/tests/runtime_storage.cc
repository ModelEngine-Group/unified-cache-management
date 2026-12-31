// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "kvclient/buffer_manager.h"
#include "kvclient/fake_provider.h"
#include "kvclient/wire.h"

using namespace kvclient;
using namespace std::chrono_literals;

#define REQUIRE(expr)                                          \
    do {                                                       \
        if (!(expr)) {                                         \
            std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); \
            std::abort();                                      \
        }                                                      \
    } while (0)

namespace {

struct Fixture {
    FakeProvider fake;
    BufferManager buffers;
    IoLimits limits{};
    ConnectionOptions options{};
    ConnectionSpec spec{};

    Fixture()
    {
        limits.sendCores = 2;
        limits.workersPerCore = 2;
        limits.sgesPerGroup = 31;
        limits.maxInflightWqe = 4;
        REQUIRE(buffers.Init(limits, fake).code == StatusCode::INVALID_ARGUMENT);
        limits.sgesPerGroup = 32;
        spec.id = 44;
        spec.node = 8;
        options.dataQps = 2;
        Start();
    }

    void Start()
    {
        REQUIRE(buffers.Init(limits, fake).ok());
        const auto& layout = buffers.Layout();
        REQUIRE(layout.rings.size() == 4 && layout.groupCount == 8 && layout.wrGroupCount == 32);
        REQUIRE(layout.responseOffset == 4096);
        REQUIRE(fake.Init(limits, options, layout).ok());
        NegotiatedPath negotiated;
        REQUIRE(fake.CreateConnection(spec, negotiated).ok());
        REQUIRE(negotiated.qpCount == 2);
    }

    void Stop()
    {
        REQUIRE(fake.DeleteConnection(spec.id).ok());
        REQUIRE(fake.Shutdown().ok());
        REQUIRE(buffers.Shutdown().ok());
    }

    ~Fixture() { Stop(); }

    SealedGroup Submit(Command command, const std::vector<ResolvedIo>& entries, WorkerId worker = 0,
                       bool bad = false)
    {
        GroupId group{};
        SlotKey key{};
        REQUIRE(buffers.AllocateSGEGroup(worker, group).ok());
        REQUIRE(group % 4 == worker);
        auto allocated = buffers.AllocateSGEBuffer(group, {&key, 1});
        REQUIRE(allocated.allocated == 1 && allocated.status.ok());
        std::vector<const ResolvedIo*> io;
        io.reserve(entries.size());
        for (const auto& entry : entries) { io.push_back(&entry); }
        SubBatch batch{};
        batch.request = {8, command, std::nullopt};
        batch.kvns = 3;
        batch.realIoNum = command == Command::KeepAlive ? 1 : entries.size();
        batch.io = {io.data(), io.size()};
        REQUIRE(buffers.Encode(group, key, batch, {44, 0}).ok());
        buffers.MarkSignaled(group, key.slotId);
        SealedGroup sealed;
        REQUIRE(buffers.SealSGEGroup(group, sealed).ok());
        REQUIRE(buffers.SealSGEGroup(group, sealed).code == StatusCode::INVALID_ARGUMENT);
        const auto& layout = buffers.Layout();
        auto status = fake.AsyncSend(sealed, bad ? MemAddr{} : layout.mirrorAddr, layout.shareAddr);
        REQUIRE(bad ? status.code == StatusCode::INVALID_ARGUMENT : status.ok());
        return sealed;
    }

    std::vector<IoResult> Consume(const SealedGroup& group, std::size_t count, bool last = true)
    {
        std::int64_t cursor = -1;
        ResponseView view;
        const auto scanner = group.ResponseGroupId() % 3;
        REQUIRE(buffers.NextWRGroup(scanner, 3, cursor, view));
        REQUIRE(view.Id() == group.ResponseGroupId() && view.SlotCount() == group.SlotCount());
        REQUIRE(buffers.ReleaseWRGroup(view.Id()).code == StatusCode::RESOURCE_BUSY);
        std::vector<IoResult> results(count);
        for (SlotId slot = 0; slot < view.SlotCount(); ++slot) {
            PathId path{};
            std::size_t ios{};
            Status status;
            const auto until = std::chrono::steady_clock::now() + 5s;
            do {
                status = view.ReadResponse(slot, path, ios, {results.data(), results.size()});
                REQUIRE(path.connId == 44 && path.qpId == 0 && ios == (count ? count : 1));
                REQUIRE(std::chrono::steady_clock::now() < until);
                if (!status.ok()) { std::this_thread::yield(); }
            } while (status.code == StatusCode::IN_PROGRESS);
            REQUIRE(status.ok());
            REQUIRE(buffers.ReleaseInflightWQE(1).ok());
            view.MarkProcessed(slot);
            view.MarkProcessed(slot);
            REQUIRE(view.ResponseCount() == static_cast<std::size_t>(slot) + 1);
        }
        REQUIRE(buffers.ReleaseWRGroup(view.Id()).ok());
        if (last) {
            REQUIRE(!buffers.ReleaseWRGroup(view.Id()).ok());
            REQUIRE(!buffers.ReleaseInflightWQE(1).ok());
        }
        return results;
    }
};

void TestAllocation()
{
    Fixture f;
    GroupId id{};
    REQUIRE(f.buffers.AllocateSGEGroup(3, id).ok());
    SealedGroup group;
    REQUIRE(!f.buffers.SealSGEGroup(id, group).ok());
    SlotKey keys[6]{};
    auto allocation = f.buffers.AllocateSGEBuffer(id, {keys, 6});
    REQUIRE(allocation.status.ok() && allocation.exhaustedWqe && allocation.allocated == 4);
    REQUIRE(f.buffers.AllocateSGEBuffer(id, {keys + 4, 1}).status.code ==
            StatusCode::RESOURCE_BUSY);
    SubBatch probe{};
    probe.request = {
        8, Command::KeepAlive, PathId{44, 0}
    };
    probe.realIoNum = 1;
    for (SlotId i = 0; i < 4; ++i) {
        REQUIRE(keys[i].slotId == i && keys[i].wrGroupId == keys[0].wrGroupId);
        REQUIRE(f.buffers.Encode(id, keys[i], probe, {44, 0}).ok());
    }
    ResponseView view;
    std::int64_t cursor = -1;
    REQUIRE(!f.buffers.NextWRGroup(0, 1, cursor, view));
    REQUIRE(f.buffers.SealSGEGroup(id, group).ok());
    REQUIRE(group.Id() == id && group.Worker() == 3 && group.SlotCount() == 4);
    const auto& layout = f.buffers.Layout();
    REQUIRE(f.fake.AsyncSend(group, layout.mirrorAddr, layout.shareAddr).ok());
    f.Consume(group, 0);
    REQUIRE(f.fake.Stats().keepAlives == 4);
    std::vector<ResolvedIo> lookup(1);
    for (int i = 0; i < 32; ++i) {
        group = f.Submit(Command::Exist, lookup, i % 4);
        REQUIRE(f.Consume(group, 1)[0].exists == false);
    }
    REQUIRE(f.fake.Stats().signaled == 32);
    f.Stop();
    f.Start();
}

void TestSpareAndPartialAllocation(std::size_t capacity)
{
    Fixture f;
    REQUIRE(f.buffers.Shutdown().code == StatusCode::RESOURCE_BUSY);
    f.Stop();
    f.limits.maxInflightWqe = 128;
    f.limits.sgesPerGroup = capacity;
    f.Start();

    // A two-group ring permits preparing the spare even before the sender
    // consumes the first descriptor. Only sealing it needs the new head.
    GroupId first{}, spare{};
    REQUIRE(f.buffers.AllocateSGEGroup(0, first).ok());
    std::vector<SlotKey> keys(capacity + 1);
    auto allocation = f.buffers.AllocateSGEBuffer(first, {keys.data(), keys.size()});
    REQUIRE(allocation.status.ok() && !allocation.exhaustedWqe && allocation.allocated == capacity);
    SubBatch probe{};
    probe.request = {
        8, Command::KeepAlive, PathId{44, 0}
    };
    probe.realIoNum = 1;
    for (std::size_t i = 0; i < allocation.allocated; ++i) {
        REQUIRE(f.buffers.Encode(first, keys[i], probe, {44, 0}).ok());
    }
    SealedGroup group;
    REQUIRE(f.buffers.SealSGEGroup(first, group).ok());
    REQUIRE(f.buffers.AllocateSGEGroup(0, spare).ok());
    REQUIRE(first == 0 && spare == 4);
    const auto& layout = f.buffers.Layout();
    REQUIRE(f.fake.AsyncSend(group, layout.mirrorAddr, layout.shareAddr).ok());
    f.Consume(group, 0);
    REQUIRE(f.buffers.AllocateSGEBuffer(spare, {keys.data(), 1}).status.ok());
    REQUIRE(f.buffers.Encode(spare, keys[0], probe, {44, 0}).ok());
    REQUIRE(f.buffers.SealSGEGroup(spare, group).ok());
    REQUIRE(f.fake.AsyncSend(group, layout.mirrorAddr, layout.shareAddr).ok());
    f.Consume(group, 0);
    REQUIRE(f.fake.Stats().keepAlives == capacity + 1);
}

void TestGlobalWqeRetry()
{
    Fixture f;
    f.Stop();
    f.limits.maxInflightWqe = 1;
    f.Start();
    std::vector<ResolvedIo> entries(1);
    auto first = f.Submit(Command::Exist, entries, 0);
    std::atomic<bool> started{false};
    std::atomic<bool> submitted{false};
    SealedGroup next;
    std::thread other([&] {
        started = true;
        next = f.Submit(Command::Exist, entries, 3);
        submitted = true;
    });
    while (!started) { std::this_thread::yield(); }
    REQUIRE(!submitted);
    REQUIRE(f.Consume(first, 1, false)[0].code == StatusCode::OK);
    other.join();
    REQUIRE(submitted);
    REQUIRE(f.Consume(next, 1)[0].code == StatusCode::OK);
}

void TestData()
{
    Fixture f;
    std::array<unsigned char, 32> data{};
    data[5] = 188;
    MemoryRegion region{};
    region.addr = reinterpret_cast<std::uintptr_t>(data.data());
    region.size = data.size();
    std::vector<RegisteredMemory> records;
    REQUIRE(f.fake.RegisterRegions({&region, 1}, records).ok());
    std::vector<ResolvedIo> entries(2);
    entries[0].buffer = {region, records[0].handle};
    entries[0].buffer.region.addr += 5;
    entries[0].buffer.region.size = 6;
    entries[0].offset = 4095;
    entries[1] = entries[0];
    entries[1].key.back() = std::byte{1};
    entries[1].buffer.region.addr = region.addr + 30;
    f.fake.BusyNextCommands(2);
    for (int i = 0; i < 2; ++i) {
        auto rejected = f.Consume(f.Submit(Command::Store, entries), 2);
        REQUIRE(rejected[0].code == StatusCode::CQE_RESOURCE_BUSY);
        REQUIRE(rejected[1].code == StatusCode::CQE_RESOURCE_BUSY);
    }
    REQUIRE(f.Consume(f.Submit(Command::Exist, entries), 2)[0].exists == false);
    auto results = f.Consume(f.Submit(Command::Store, entries), 2);
    REQUIRE(results[0].code == StatusCode::OK &&
            results[1].code == StatusCode::BUFFER_NOT_REGISTERED);
    results = f.Consume(f.Submit(Command::Exist, entries), 2);
    REQUIRE(results[0].exists == true && results[1].exists == false);
    entries[0].buffer.region.addr = entries[1].buffer.region.addr = region.addr + 20;
    results = f.Consume(f.Submit(Command::Load, entries), 2);
    REQUIRE(results[0].code == StatusCode::OK && data[20] == 188);
    REQUIRE(results[1].code == StatusCode::ENTRY_KEY_NOT_FOUND);
    REQUIRE(f.fake.UnregisterRegions({records.data(), records.size()}).ok());
    results = f.Consume(f.Submit(Command::Load, entries), 2);
    REQUIRE(results[0].code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(f.Consume(f.Submit(Command::Delete, entries), 2)[0].code == StatusCode::OK);
    REQUIRE(f.Consume(f.Submit(Command::Exist, entries), 2)[0].exists == false);
}

void TestSparseValueAndPath()
{
    Fixture f;
    std::array<unsigned char, 16> bytes{};
    bytes.fill(0x5a);
    MemoryRegion region{};
    region.addr = reinterpret_cast<std::uintptr_t>(bytes.data());
    region.size = bytes.size();
    std::vector<RegisteredMemory> registered;
    REQUIRE(f.fake.RegisterRegions({&region, 1}, registered).ok());
    std::vector<ResolvedIo> entries(1);
    entries.front().buffer = {region, registered.at(0).handle};
    auto submit = [&](Command op) { return f.Consume(f.Submit(op, entries), 1)[0].code; };
    entries.front().offset = 8192;
    REQUIRE(submit(Command::Store) == StatusCode::OK);
    entries.front().offset = 4096;
    REQUIRE(submit(Command::Load) == StatusCode::OK);
    for (auto b : bytes) { REQUIRE(b == 0); }
    entries.front().offset = 8193;
    REQUIRE(submit(Command::Load) == StatusCode::INVALID_ARGUMENT);
    entries.front().offset = 8192;
    REQUIRE(submit(Command::Load) == StatusCode::OK);
    for (auto b : bytes) { REQUIRE(b == 0x5a); }
    REQUIRE(f.fake.UnregisterRegions({registered.data(), 1}).ok());
    REQUIRE(submit(Command::GetCustomInfo) == StatusCode::UNSUPPORTED);

    // The encoded Node must still match the service behind the connection.
    REQUIRE(f.fake.DeleteConnection(f.spec.id).ok());
    ++f.spec.node;
    NegotiatedPath negotiated{};
    REQUIRE(f.fake.CreateConnection(f.spec, negotiated).ok());
    REQUIRE(submit(Command::Exist) == StatusCode::INVALID_ARGUMENT);
}

void TestFaults()
{
    Fixture f;
    std::vector<ResolvedIo> entries(1);
    REQUIRE(f.Consume(f.Submit(Command::Exist, entries, 0, true), 1)[0].code ==
            StatusCode::INVALID_ARGUMENT);
    f.fake.FailNextCommand();
    REQUIRE(f.Consume(f.Submit(Command::Exist, entries), 1)[0].code == StatusCode::IO_ERROR);
    f.fake.StallNextCommand();
    auto group = f.Submit(Command::Exist, entries);
    const auto until = std::chrono::steady_clock::now() + 5s;
    while (f.fake.Stats().commands < 3) {
        REQUIRE(std::chrono::steady_clock::now() < until);
        std::this_thread::yield();
    }
    // The Worker can send the spare and reuse the first SGEGroup while its WRGroup is pending.
    const auto spare = f.Submit(Command::Exist, entries);
    REQUIRE(spare.Id() != group.Id() && spare.ResponseGroupId() != group.ResponseGroupId());
    REQUIRE(f.Consume(spare, 1, false)[0].code == StatusCode::OK);
    const auto reused = f.Submit(Command::Exist, entries);
    REQUIRE(reused.Id() == group.Id() && reused.ResponseGroupId() != group.ResponseGroupId());
    REQUIRE(f.Consume(reused, 1, false)[0].code == StatusCode::OK);
    REQUIRE(f.fake.InjectQPError({44, 0}).ok());
    QpEvent event{};
    REQUIRE(f.fake.WaitQPEvent(event).ok() && event.path.connId == 44 && event.path.qpId == 0);
    REQUIRE(f.Consume(group, 1)[0].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(f.Consume(f.Submit(Command::Exist, entries), 1)[0].code ==
            StatusCode::CONNECTION_ERROR);
}

}  // namespace

int main()
{
    TestAllocation();
    TestSpareAndPartialAllocation(32);
    TestSpareAndPartialAllocation(33);
    TestGlobalWqeRetry();
    TestData();
    TestSparseValueAndPath();
    TestFaults();
}
