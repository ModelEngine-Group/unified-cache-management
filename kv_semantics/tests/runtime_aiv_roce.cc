// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <thread>
#include "kvclient/aiv_roce_provider.h"
#include "runtime_test.h"
#include "stubs/aiv_appliance.h"

namespace {

using kv::CacheKey;
using kv::TaskId;
using kvclient::aiv_roce::AivAppliance;
using test::Slice;
using test::Until;
using test::Wait;

CacheKey Key(unsigned index)
{
    kv::BinaryKey raw{};
    raw.front() = std::byte{0x82};
    raw.back() = static_cast<std::byte>(index);
    return CacheKey::FromBytes(raw);
}

void CheckWindow(kv::KvClient& client, AivAppliance& fixture)
{
    // A full SQ alone does not trigger polling. Only the next attempted
    // insertion retires the signaled WQE and the preceding unsignaled prefix.
    auto& peer = fixture.peer;
    for (unsigned i = 1; i <= 257; ++i) {
        TaskId id{};
        REQUIRE(client.QueryAsync("demo", {Key(0)}, id).ok());
        const auto result = Wait(client, id);
        REQUIRE(result.queryResult && result.queryResult->matchedKeyCount == 0);
        if (i % 128 == 0) {
            Until([&] { return peer.sentCompletions == i / 128; });
            REQUIRE(fixture.acknowledgments == i / 128 - 1);
        }
        if (i == 129 || i == 257) {
            Until([&] { return fixture.acknowledgments == i / 128; });
            REQUIRE(fixture.sqWraps == i / 128);
        }
    }
    REQUIRE(peer.commands == 257 && peer.sentCompletions == 2 && !peer.errorCompletions);
}

void CheckData(kv::KvClient& client, AivAppliance& fixture, const kv::RegisteredMemory& mr,
               uint64_t* data)
{
    std::vector<CacheKey> keys;
    std::vector<kv::KVBuffer> store, load;
    for (unsigned i = 0; i < 19; ++i) {
        data[i] = 0x1234567800000000ULL + i;
        keys.push_back(Key(i));
        store.push_back(Slice(mr, keys.back(), i * 8, 8, 4000));
        load.push_back(Slice(mr, keys.back(), (20 + i) * 8, 8, 4000));
    }
    auto& peer = fixture.peer;
    TaskId id{};
    REQUIRE(client.StoreAsync("demo", store, id).ok());
    REQUIRE(Wait(client, id).entryStatus.size() == store.size());
    REQUIRE(peer.largestBatch == 16 && peer.largestPost >= 2);

    REQUIRE(client.QueryAsync("demo", keys, id, {}, kv::QueryMode::EXACT).ok());
    REQUIRE(Wait(client, id).queryResult->matchedKeyCount == keys.size());
    REQUIRE(client.QueryAsync("other", keys, id).ok());
    REQUIRE(Wait(client, id).queryResult->matchedKeyCount == 0);
    REQUIRE(client.LoadAsync("demo", load, id).ok());
    Wait(client, id);
    for (unsigned i = 0; i < keys.size(); ++i) { REQUIRE(data[20 + i] == data[i]); }

    const auto sent = peer.commands.load();
    peer.next = kvclient::cpu_roce::CpuRoceAppliance::Fault::Busy;
    REQUIRE(client.DeleteAsync("demo", {keys[1]}, id).ok());
    Wait(client, id);
    REQUIRE(peer.commands == sent + 2);
    REQUIRE(
        client.QueryAsync("demo", {keys[0], keys[1], keys[2]}, id, {}, kv::QueryMode::EXACT).ok());
    REQUIRE(Wait(client, id).queryResult->exists == std::vector<uint8_t>({1, 0, 1}));
    data[21] = 0x1234;
    REQUIRE(client.LoadAsync("demo", {load[0], load[1]}, id).ok());
    const auto partial = Wait(client, id, kv::StatusCode::PARTIAL_FAILED);
    REQUIRE(partial.entryStatus.size() == 2 && partial.entryStatus[0].ok());
    REQUIRE(partial.entryStatus[1].code == kv::StatusCode::ENTRY_KEY_NOT_FOUND);
    REQUIRE(data[21] == 0x1234);
}

void CheckConcurrent(kv::KvClient& client, const kv::RegisteredMemory& mr, uint64_t* data)
{
    std::array<std::thread, 4> submitters;
    for (unsigned i = 0; i < submitters.size(); ++i) {
        submitters[i] = std::thread([&, i] {
            const auto src = 40 + 2 * i;
            const auto dst = src + 1;
            for (unsigned round = 0; round < 8; ++round) {
                const auto key = Key(64 + 8 * i + round);
                data[src] = 0x9876000000000000ULL | (uint64_t{i} << 16) | round;
                data[dst] = 0;
                TaskId id{};
                REQUIRE(client.StoreAsync("demo", {Slice(mr, key, src * 8, 8)}, id).ok());
                Wait(client, id);
                REQUIRE(client.LoadAsync("demo", {Slice(mr, key, dst * 8, 8)}, id).ok());
                Wait(client, id);
                REQUIRE(data[dst] == data[src]);
            }
        });
    }
    for (auto& thread : submitters) { thread.join(); }
}

void RoundTrip()
{
    AivAppliance fixture;
    kvclient::KvClientInstance client(std::make_unique<kvclient::AivRoceProvider>(), nullptr);
    auto config = fixture.Config();
    // Four concurrent callers can each seal a separate group. Give each Worker
    // four usable groups and a spare. The per-QP SQ window remains 128.
    config.attrs["max.inflight.wqe"] = "256";
    config.attrs["io.prepare.cores.per.send.core"] = "2";
    REQUIRE(client.Init(config).ok());
    Until([&] { return fixture.peer.handshakes == 1; });
    CheckWindow(client, fixture);

    std::array<uint64_t, 48> data{};
    kv::MemoryRegion region{};
    region.addr = reinterpret_cast<uintptr_t>(data.data());
    region.size = sizeof(data);
    region.memoryType = kv::MemoryType::DEVICE;
    region.deviceId = 0;
    std::vector<kv::RegisteredMemory> records;
    REQUIRE(client.RegisterRegions({region}, records).ok());
    REQUIRE(records.size() == 1 && records[0].handle != kv::kInvalidMRHandle);
    REQUIRE(records[0].region.memoryType == kv::MemoryType::DEVICE);
    CheckData(client, fixture, records[0], data.data());
    CheckConcurrent(client, records[0], data.data());
    REQUIRE(client.UnregisterRegions(records).ok());
    REQUIRE(client.Shutdown().ok());
    REQUIRE(!fixture.peer.liveQueues && !fixture.peer.liveRegions);
    REQUIRE(fixture.peer.handshakes == 1 && fixture.peer.commands == fixture.peer.replies);
    REQUIRE(!fixture.peer.errorCompletions && !fixture.drains);
}

#ifdef KVCLIENT_ENABLE_AIV_ROCE
void SelectBackend()
{
    AivAppliance fixture;
    auto client = kv::CreateKvClient();
    REQUIRE(client->Init(fixture.Config()).ok());
    TaskId id{};
    REQUIRE(client->QueryAsync("demo", {Key(0)}, id).ok());
    REQUIRE(Wait(*client, id).queryResult->matchedKeyCount == 0);
    REQUIRE(client->Shutdown().ok());
    REQUIRE(fixture.peer.commands == 1 && !fixture.peer.liveQueues && !fixture.peer.liveRegions);
}
#endif

}  // namespace

int main()
{
    RoundTrip();
#ifdef KVCLIENT_ENABLE_AIV_ROCE
    SelectBackend();
#endif
}
