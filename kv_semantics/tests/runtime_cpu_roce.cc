// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include "runtime_test.h"
#include "stubs/cpu_roce_appliance.h"

namespace {

using namespace test;
using kv::CacheKey;
using kv::StatusCode;
using kv::TaskId;
using kvclient::cpu_roce::CpuRoceAppliance;
using Fault = CpuRoceAppliance::Fault;

kv::KvClientConfig CpuRoceConfig(const CpuRoceAppliance& peer)
{
    kv::KvClientConfig config;
    config.attrs["sge.group.capacity"] = "32";
    config.attrs["max.inflight.wqe"] = "32";
    config.attrs["max.inflight.node"] = "2";
    config.attrs["keepalive.timeout.s"] = "0";
    config.attrs["reconnection.interval.s"] = "1";
    config.defaultWaitTimeoutMs = 8000;
    config.attrs["provider.type"] = "cpu_roce";
    config.attrs["srcIpConfig"] = "127.0.0.1,0,master,0,1";
    config.attrs["qp.num"] = "1";
    config.attrs["batch.io.num"] = "32";  // The appliance limits each operation to 16.
    config.attrs["io.send.timeout.ms"] = "6000";
    config.attrs["busy.duration.s"] = "0";
    kv::NodeEndpoint destination;
    destination.ip = "127.0.0.1";
    destination.port = peer.Port();
    auto& node = config.transportConfigs.emplace_back();
    node.nodeId = 1;
    node.attrs["kvns"] = "demo,other";
    node.endpoints.push_back(destination);
    return config;
}

CacheKey MakeKey(unsigned index)
{
    kv::BinaryKey key{};
    key.front() = std::byte{0x80};
    key.back() = static_cast<std::byte>(index);
    return CacheKey::FromBytes(key);
}

void RoundTrip()
{
    // A queue depth of eight commands still allows a single command with 16 IOs.
    CpuRoceAppliance peer(8);
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs.erase("provider.type");
    config.transportConfigs.front().providerType = kv::TransProviderType::CPU_ROCE;
    REQUIRE(sdk->Init(config).ok());
    Until([&] { return peer.handshakes == 1; });
    REQUIRE(peer.liveRegions == 1 && peer.liveQueues == 1);
    std::array<std::uint64_t, 40> data{};
    auto mr = Register(*sdk, data.data(), sizeof(data));
    REQUIRE(peer.liveRegions == 2);
    std::vector<kv::KVBuffer> stores;
    std::vector<CacheKey> keys;
    for (unsigned i = 0; i < 19; ++i) {
        data[i] = 0x8000000000000000ULL + i;
        keys.push_back(MakeKey(i));
        stores.push_back(Slice(mr, keys.back(), i * 8, 8, 4000));
    }

    TaskId id;
    REQUIRE(sdk->StoreAsync("demo", stores, id).ok());
    REQUIRE(Wait(*sdk, id).entryStatus.size() == stores.size());
    REQUIRE(peer.largestBatch == 16 && peer.commands == 2);
    REQUIRE(sdk->QueryAsync("demo", keys, id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == keys.size());
    REQUIRE(sdk->QueryAsync("other", keys, id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 0);

    auto mixed = keys;
    mixed[1] = MakeKey(81);
    mixed[13] = MakeKey(82);
    mixed[18] = MakeKey(83);
    for (auto mode : {kv::QueryMode::PREFIX, kv::QueryMode::EXACT, kv::QueryMode::REVERSED}) {
        REQUIRE(sdk->QueryAsync("demo", mixed, id, {}, mode).ok());
        auto query = Wait(*sdk, id).queryResult;
        const auto expected = mode == kv::QueryMode::PREFIX  ? 1U
                              : mode == kv::QueryMode::EXACT ? 16U
                                                             : 0U;
        REQUIRE(query && query->matchedKeyCount == expected &&
                query->exists.size() == mixed.size());
        for (unsigned i = 0; i < mixed.size(); ++i) {
            REQUIRE(query->exists[i] == (i != 1 && i != 13 && i != 18));
        }
    }

    std::vector<kv::KVBuffer> loads;
    for (unsigned i = 0; i < mixed.size(); ++i) {
        loads.push_back(Slice(mr, mixed[i], (i + 20) * 8, 8, i == 12 ? 4008 : 4000));
    }
    REQUIRE(sdk->LoadAsync("demo", loads, id).ok());
    auto result = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == mixed.size());
    for (unsigned i = 0; i < mixed.size(); ++i) {
        const bool miss = i == 1 || i == 13 || i == 18;
        const auto expected = miss      ? StatusCode::ENTRY_KEY_NOT_FOUND
                              : i == 12 ? StatusCode::ENTRY_DATA_NOT_EXIST
                                        : StatusCode::OK;
        REQUIRE(result.entryStatus[i].code == expected);
        REQUIRE(data[i + 20] == (expected == StatusCode::OK ? data[i] : 0));
    }

    REQUIRE(sdk->DeleteAsync("demo", {keys[0], keys[1], MakeKey(81)}, id).ok());
    Wait(*sdk, id);
    REQUIRE(sdk->QueryAsync("demo", {keys[0], keys[1], keys[2]}, id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->exists == std::vector<std::uint8_t>({0, 0, 1}));
    REQUIRE(sdk->UnregisterRegions({mr}).ok());
    REQUIRE(peer.liveRegions == 1);
    const auto sent = peer.commands.load();
    REQUIRE(sdk->StoreAsync("demo", {stores[0]}, id).ok());
    REQUIRE(Wait(*sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(peer.commands == sent && peer.replies == sent);
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(!peer.liveQueues && !peer.liveRegions);
}

void SelectProviderOnRestart()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    const auto fake = Config(1, "demo");
    const auto cpuRoce = CpuRoceConfig(peer);
    auto query = [&](const kv::KvClientConfig& config, const kv::KvClientConfig& other) {
        REQUIRE(sdk->Init(config).ok());
        REQUIRE(sdk->Init(other).code == StatusCode::RESOURCE_BUSY);
        TaskId id;
        REQUIRE(sdk->QueryAsync("demo", {MakeKey(1)}, id).ok());
        const auto result = Wait(*sdk, id);
        REQUIRE(result.queryResult && result.queryResult->matchedKeyCount == 0);
        REQUIRE(sdk->Shutdown().ok());
        REQUIRE(!peer.liveRegions && !peer.liveQueues);
    };
    query(fake, cpuRoce);
    REQUIRE(!peer.handshakes && !peer.commands);
    query(cpuRoce, fake);
    REQUIRE(peer.handshakes == 1 && peer.commands == 1);
    query(fake, cpuRoce);
    REQUIRE(peer.handshakes == 1 && peer.commands == 1);
}

void ShutdownRetry()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(CpuRoceConfig(peer)).ok());
    std::vector<kv::RegisteredMemory> records;
    // A failed retry must keep the old provider alive and registration closed.
    for (int attempt = 0; attempt < 2; ++attempt) {
        peer.failDeregisterOnce = true;
        REQUIRE(sdk->Shutdown().code == StatusCode::IO_ERROR && peer.liveRegions == 1);
        REQUIRE(sdk->Init(Config()).code == StatusCode::RESOURCE_BUSY);
        REQUIRE(sdk->RegisterRegions({}, records).code == StatusCode::NOT_INITIALIZED);
        REQUIRE(sdk->UnregisterRegions({}).code == StatusCode::NOT_INITIALIZED);
    }
    REQUIRE(sdk->Shutdown().ok() && !peer.liveRegions);
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(sdk->Init(Config()).ok() && sdk->Shutdown().ok());
}

void RegistrationLifetime()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    REQUIRE(sdk->Init(config).ok());
    std::uint64_t words[2]{};
    kv::MemoryRegion mr;
    mr.addr = reinterpret_cast<std::uintptr_t>(words);
    mr.size = sizeof(words);
    mr.memoryType = kv::MemoryType::HOST_PINNED;
    auto unsupported = mr;
    unsupported.memoryType = kv::MemoryType::DEVICE;
    std::vector<kv::RegisteredMemory> records;
    REQUIRE(sdk->RegisterRegions({mr, unsupported}, records).code ==
            StatusCode::BUFFER_NOT_SUPPORTED);
    REQUIRE(records.empty() && peer.liveRegions == 1);
    REQUIRE(sdk->RegisterRegions({mr}, records).ok());
    REQUIRE(records.size() == 1 && peer.liveRegions == 2);
    auto stale = records.front();
    ++stale.tokenId;
    REQUIRE(sdk->UnregisterRegions({stale}).code == StatusCode::BUFFER_NOT_REGISTERED);
    TaskId id;
    auto rejected = [&](std::size_t start) {
        auto io = Slice(records.front(), MakeKey(1), start, sizeof(words));
        REQUIRE(sdk->StoreAsync("demo", {io}, id).ok());
        REQUIRE(Wait(*sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
                StatusCode::BUFFER_NOT_REGISTERED);
        REQUIRE(!peer.commands);
    };
    rejected(1);  // Slice extends one byte past the registered interval.
    peer.failDeregisterOnce = true;
    REQUIRE(sdk->UnregisterRegions(records).code == StatusCode::IO_ERROR);
    REQUIRE(peer.liveRegions == 2);
    rejected(0);  // Retiring region cannot be used between failed deregistration and retry.
    REQUIRE(sdk->UnregisterRegions(records).ok());
    REQUIRE(peer.liveRegions == 1);
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(sdk->Init(config).ok());
    rejected(0);
    REQUIRE(sdk->Shutdown().ok());
}

void LocalCompletionDoesNotSettle()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["batch.io.num"] = "1";
    config.attrs["max.inflight.wqe"] = "128";
    REQUIRE(sdk->Init(config).ok());
    TaskId id;
    const auto key = MakeKey(1);
    REQUIRE(sdk->QueryAsync("demo", std::vector<CacheKey>(127, key), id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 0);
    REQUIRE(peer.commands == 127 && !peer.sentCompletions);

    std::uint64_t value = 42;
    auto mr = Register(*sdk, &value, sizeof(value));
    // Command 128 retires the local SEND chain. Withhold only the remote WRITE.
    peer.next = Fault::HoldReply;
    REQUIRE(sdk->StoreAsync("demo", {Slice(mr, key, 0, 8)}, id).ok());
    Until([&] { return peer.sentCompletions == 1; });
    REQUIRE(!sdk->Check(id) && peer.commands == 128 && peer.replies == 127);
    REQUIRE(sdk->UnregisterRegions({mr}).code == StatusCode::RESOURCE_BUSY);
    peer.ReleaseReply();
    Wait(*sdk, id);
    REQUIRE(sdk->UnregisterRegions({mr}).ok());

    REQUIRE(sdk->QueryAsync("demo", std::vector<CacheKey>(129, key), id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 129);
    Until([&] { return peer.sentCompletions == 2; });
    REQUIRE(peer.commands == 257 && peer.replies == 257);
    REQUIRE(sdk->Shutdown().ok());
}

void FullSendQueue()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["batch.io.num"] = "1";
    config.attrs["max.inflight.wqe"] = "256";
    config.attrs["sge.group.capacity"] = "256";
    config.attrs["rdma.timeout.ms"] = "100";
    REQUIRE(sdk->Init(config).ok());
    // The peer replies to every WR. Delay only the local CQE that frees the SQ.
    peer.holdSendCompletions = true;
    TaskId id;
    REQUIRE(sdk->QueryAsync("demo", std::vector<CacheKey>(129, MakeKey(1)), id).ok());
    Until([&] { return peer.replies == 128; });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    REQUIRE(!sdk->Check(id) && peer.commands == 128 && !peer.sentCompletions);
    peer.holdSendCompletions = false;
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 0);
    REQUIRE(peer.commands == 129 && peer.replies == 129 && peer.sentCompletions == 1);
    REQUIRE(!peer.failedQueues && !peer.drainSignals && peer.handshakes == 1);
    REQUIRE(sdk->Shutdown().ok());
}

void DelayedPostReturn()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(CpuRoceConfig(peer)).ok());
    // The WRITE is visible, but the posting thread holds the connection lock past the deadline.
    peer.holdPostReturn = true;
    TaskId id;
    REQUIRE(sdk->QueryAsync("demo", {MakeKey(1)}, id).ok());
    Until([&] { return peer.replies == 1; });
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    peer.holdPostReturn = false;
    Wait(*sdk, id);
    REQUIRE(sdk->QueryAsync("demo", {MakeKey(2)}, id).ok());
    Wait(*sdk, id);
    REQUIRE(peer.commands == 2 && peer.replies == 2);
    REQUIRE(!peer.failedQueues && !peer.drainSignals && peer.handshakes == 1);

    // A missing WRITE still times out as soon as the scanner can inspect the slot.
    peer.holdPostReturn = true;
    peer.next = Fault::Stall;
    REQUIRE(sdk->QueryAsync("demo", {MakeKey(3)}, id).ok());
    Until([&] { return peer.commands == 3; });
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    peer.holdPostReturn = false;
    auto failure = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(failure.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(peer.commands == 3 && peer.replies == 2 && peer.drainSignals == 1);
    REQUIRE(sdk->Shutdown().ok());
}

void GroupDoorbells()
{
    for (unsigned qps : {1u, 2u}) {
        CpuRoceAppliance peer;
        auto sdk = kv::CreateKvClient();
        auto config = CpuRoceConfig(peer);
        config.attrs["qp.num"] = std::to_string(qps);
        config.attrs["batch.io.num"] = "1";
        config.attrs["max.inflight.wqe"] = "256";
        config.attrs["sge.group.capacity"] = "256";
        REQUIRE(sdk->Init(config).ok());
        // One group spans either a full SQ plus one WR or two interleaved QPs.
        const auto count = qps == 1 ? 129u : 16u;
        TaskId id;
        REQUIRE(sdk->QueryAsync("demo", std::vector<CacheKey>(count, MakeKey(1)), id).ok());
        REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 0);
        REQUIRE(peer.commands == count && peer.replies == count);
        REQUIRE(peer.posts == 2 && peer.largestPost == (qps == 1 ? 128u : 8u));
        REQUIRE(sdk->Shutdown().ok());
    }
}

void RejectedSignal()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["batch.io.num"] = "1";
    REQUIRE(sdk->Init(config).ok());
    TaskId id;
    const auto key = MakeKey(1);
    REQUIRE(sdk->QueryAsync("demo", std::vector<CacheKey>(125, key), id).ok());
    Wait(*sdk, id);
    // #126 entered the SQ. Both #127 and the signaled #128 were rejected.
    peer.next = Fault::RejectTail;
    REQUIRE(sdk->QueryAsync("demo", {key, key, key}, id).ok());
    const auto partial = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(partial.entryStatus[0].ok() && peer.commands == 126 && !peer.sentCompletions);
    REQUIRE(partial.entryStatus[1].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(partial.entryStatus[2].code == StatusCode::CONNECTION_ERROR);
    // The second accepted WR must carry the signal and retire the whole SQ.
    REQUIRE(sdk->QueryAsync("demo", {key, key}, id).ok());
    Wait(*sdk, id);
    Until([&] { return peer.sentCompletions == 1; });
    REQUIRE(peer.commands == 128 && peer.replies == 128 && peer.handshakes == 1);

    // An ordinary CQ error only fails its own slot, even inside a chain.
    peer.next = Fault::FailedCompletion;
    REQUIRE(sdk->QueryAsync("demo", {key, key}, id).ok());
    const auto failed = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(failed.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(failed.entryStatus[1].ok() && peer.handshakes == 1 && !peer.failedQueues);
    REQUIRE(sdk->Shutdown().ok());
}

void Recovery()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["batch.io.num"] = "1";
    REQUIRE(sdk->Init(config).ok());
    Until([&] { return peer.handshakes == 1; });
    const auto key = MakeKey(1);
    std::uint64_t data[2] = {1234, 0};
    auto mr = Register(*sdk, data, sizeof(data));
    TaskId id;
    peer.next = Fault::Busy;
    REQUIRE(sdk->StoreAsync("demo", {Slice(mr, key, 0, 8)}, id).ok());
    Wait(*sdk, id);
    REQUIRE(peer.commands == 2 && peer.replies == 2 && peer.handshakes == 1);
    // Post a two-command chain and accept only the prefix. Its already published
    // WRITE must be preserved while only the unsubmitted suffix fails.
    peer.next = Fault::RejectTail;
    REQUIRE(sdk->QueryAsync("demo", {key, MakeKey(2)}, id).ok());
    const auto partial = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(partial.entryStatus.size() == 2 && partial.entryStatus[0].ok());
    REQUIRE(partial.entryStatus[1].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(peer.handshakes == 1 && !peer.failedQueues);
    for (auto fault :
         {Fault::RejectPost, Fault::FailedCompletion, Fault::FlushCompletion, Fault::Stall}) {
        const auto sent = peer.commands.load();
        const auto replies = peer.replies.load();
        const auto connections = peer.handshakes.load();
        const auto start = std::chrono::steady_clock::now();
        peer.next = fault;
        REQUIRE(sdk->DeleteAsync("demo", {key}, id).ok());
        auto failure = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
        REQUIRE(failure.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
        if (fault == Fault::Stall) {
            REQUIRE(std::chrono::steady_clock::now() - start >= std::chrono::seconds(1));
        }
        REQUIRE(peer.commands == sent + 1 && peer.replies == replies);
        if (fault == Fault::RejectPost || fault == Fault::FailedCompletion) {
            REQUIRE(peer.handshakes == connections && !peer.failedQueues);
        } else {
            Until([&] { return peer.handshakes == connections + 1; });
        }
        data[1] = 0;
        REQUIRE(sdk->LoadAsync("demo", {Slice(mr, key, 8, 8)}, id).ok());
        Wait(*sdk, id);
        REQUIRE(data[1] == data[0]);
    }
    REQUIRE(sdk->UnregisterRegions({mr}).ok());
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(!peer.liveQueues && !peer.liveRegions);
}

void ConcurrentRings()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["qp.num"] = "2";
    config.attrs["qp.max.inflight.io"] = "3";
    config.attrs["io.send.core.num"] = "2";
    config.attrs["io.response.core.num"] = "2";
    config.attrs["max.inflight.wqe"] = "8";
    for (unsigned id = 2; id <= 4; ++id) {
        auto dst = config.transportConfigs.front();
        dst.nodeId = id;
        config.transportConfigs.push_back(dst);
    }
    REQUIRE(sdk->Init(config).ok());
    Until([&] { return peer.handshakes == 4; });
    REQUIRE(peer.liveQueues == 8);
    std::array<std::thread, 4> writers;
    for (unsigned lane = 0; lane < writers.size(); ++lane) {
        writers[lane] = std::thread([&, lane] {
            std::array<std::uint64_t, 64> words{};
            auto mr = Register(*sdk, words.data(), sizeof(words));
            std::vector<kv::KVBuffer> stores, loads;
            for (unsigned i = 0; i < 32; ++i) {
                const auto key = MakeKey(lane * 32 + i);
                stores.push_back(Slice(mr, key, i * 8, 8));
                loads.push_back(Slice(mr, key, (i + 32) * 8, 8));
            }
            for (unsigned round = 0; round < 4; ++round) {
                for (unsigned i = 0; i < 32; ++i) { words[i] = 1 + i + lane * 32 + round * 128; }
                TaskId id;
                REQUIRE(sdk->StoreAsync("demo", stores, id).ok());
                Wait(*sdk, id);
                REQUIRE(sdk->LoadAsync("demo", loads, id).ok());
                Wait(*sdk, id);
                REQUIRE(std::equal(words.begin(), words.begin() + 32, words.begin() + 32));
            }
            REQUIRE(sdk->UnregisterRegions({mr}).ok());
        });
    }
    for (auto& writer : writers) { writer.join(); }
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(peer.largestBatch <= 3 && peer.commands == peer.replies);
}

void NegotiateAndProbe()
{
    CpuRoceAppliance peer;
    auto sdk = kv::CreateKvClient();
    auto config = CpuRoceConfig(peer);
    config.attrs["node.type"] = "M900";
    config.attrs["admin.qp"] = "1";
    config.attrs["qp.num"] = "2";
    config.attrs["keepalive.timeout.s"] = "1";
    config.attrs["keepalive.interval.ms"] = "25";
    peer.mismatchedKeyOnce = true;
    REQUIRE(sdk->Init(config).ok());
    // A peer advertising 8-byte keys is rejected before opening a QP. The next
    // session accepts two of three requested queues, including the admin QP.
    Until([&] { return !peer.mismatchedKeyOnce; });
    Until([&] { return peer.handshakes == 1 && peer.probes > 0; });
    REQUIRE(peer.liveQueues == 2);
    TaskId id;
    std::uint64_t value = 99;
    auto mr = Register(*sdk, &value, sizeof(value));
    auto key = MakeKey(1);
    REQUIRE(sdk->StoreAsync("demo", {Slice(mr, key, 0, 8)}, id).ok());
    Wait(*sdk, id);
    REQUIRE(sdk->QueryAsync("demo", {key}, id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->matchedKeyCount == 1);
    REQUIRE(sdk->UnregisterRegions({mr}).ok());
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(peer.replies == peer.probes + 2 && peer.handshakes == 1);
}

}  // namespace

int main()
{
    RoundTrip();
    RegistrationLifetime();
    SelectProviderOnRestart();
    ShutdownRetry();
    LocalCompletionDoesNotSettle();
    FullSendQueue();
    DelayedPostReturn();
    GroupDoorbells();
    RejectedSignal();
    Recovery();
    ConcurrentRings();
    NegotiateAndProbe();
}
