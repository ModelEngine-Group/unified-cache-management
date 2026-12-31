// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <atomic>
#include "runtime_test.h"
#include "stubs/cpu_roce_appliance.h"

namespace {

using namespace test;
using namespace std::chrono_literals;
using kv::StatusCode;
using kv::TaskId;
using kvclient::cpu_roce::CpuRoceAppliance;
using Fault = CpuRoceAppliance::Fault;

kv::CacheKey Key(unsigned index)
{
    kv::BinaryKey key{};
    key.front() = std::byte{0x42};
    key.back() = static_cast<std::byte>(index);
    return kv::CacheKey::FromBytes(key);
}

// One command per key makes the appliance counts independent of group boundaries.
struct Session {
    CpuRoceAppliance peer;
    std::array<std::uint64_t, 8> words{17, 23, 41};
    std::unique_ptr<kv::KvClient> sdk{kv::CreateKvClient()};
    kv::RegisteredMemory mr;
    kv::KvClientConfig config;

    Session()
    {
        config.attrs = {
            {"provider.type",           "cpu_roce"              },
            {"kvns",                    "demo"                  },
            {"srcIpConfig",             "127.0.0.1,0,master,0,1"},
            {"batch.io.num",            "1"                     },
            {"qp.num",                  "1"                     },
            {"sge.group.capacity",      "32"                    },
            {"max.inflight.wqe",        "32"                    },
            {"keepalive.timeout.s",     "0"                     },
            {"reconnection.interval.s", "1"                     },
            {"io.send.timeout.ms",      "4000"                  }
        };
        config.defaultWaitTimeoutMs = 8000;
        auto& node = config.transportConfigs.emplace_back();
        node.nodeId = 1;
        auto& destination = node.endpoints.emplace_back();
        destination.ip = "127.0.0.1";
        destination.port = peer.Port();
    }

    void Open(unsigned queues = 1)
    {
        const auto before = peer.handshakes.load();
        REQUIRE(sdk->Init(config).ok());
        Until([&] { return peer.handshakes == before + 1; });
        mr = Register(*sdk, words.data(), sizeof(words));
        REQUIRE(peer.liveRegions == 2 && peer.liveQueues == queues);
    }

    void Close()
    {
        REQUIRE(sdk->UnregisterRegions({mr}).ok());
        REQUIRE(sdk->Shutdown().ok());
        REQUIRE(!peer.liveRegions && !peer.liveQueues);
    }

    void DrainHeldReply(unsigned expectedCommands)
    {
        std::atomic<bool> stopped{false};
        std::thread shutdown([&] {
            REQUIRE(sdk->Shutdown().ok());
            stopped = true;
        });
        // Shutdown closes registration before draining even a delayed retry.
        std::vector<kv::RegisteredMemory> empty;
        Until([&] { return sdk->RegisterRegions({}, empty).code == StatusCode::NOT_INITIALIZED; });
        Until([&] {
            return peer.commands == expectedCommands && peer.replies == expectedCommands - 1;
        });
        REQUIRE(!stopped && peer.liveRegions == 2 && peer.liveQueues == 1);
        peer.ReleaseReply();
        shutdown.join();
        REQUIRE(stopped && peer.commands == expectedCommands && peer.replies == expectedCommands);
        REQUIRE(!peer.liveRegions && !peer.liveQueues);
    }

    kv::KVBuffer Io(unsigned key, unsigned word) const
    {
        return Slice(mr, Key(key), word * sizeof(words[0]), sizeof(words[0]));
    }

    TaskId Store(unsigned index)
    {
        TaskId id;
        REQUIRE(sdk->StoreAsync("demo", {Io(index, index)}, id).ok());
        return id;
    }

    void CheckValue(unsigned index)
    {
        TaskId id;
        words[7] = 0;
        REQUIRE(sdk->LoadAsync("demo", {Io(index, 7)}, id).ok());
        Wait(*sdk, id);
        REQUIRE(words[7] == words[index]);
    }
};

void TimeoutAndDrain()
{
    Session s;
    s.Open();
    s.peer.next = Fault::HoldReply;
    const auto id = s.Store(0);
    Until([&] { return s.peer.commands == 1; });
    kv::TaskResult timeout;
    REQUIRE(s.sdk->Wait(id, 10, timeout).code == StatusCode::TIMEOUT);
    REQUIRE(timeout.status.code == StatusCode::TIMEOUT && timeout.entryStatus.empty());
    std::vector<kv::TaskResult> results;
    REQUIRE(s.sdk->GetFinished({id}, results).ok());
    REQUIRE(results.size() == 1 && results[0].status.code == StatusCode::TASK_NOT_FOUND);
    // The held command still pins its MR while independent requests can complete.
    TaskId other;
    REQUIRE(s.sdk->QueryAsync("demo", {Key(1)}, other).ok() && other != id);
    const auto query = Wait(*s.sdk, other).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({0}));
    REQUIRE(s.sdk->UnregisterRegions({s.mr}).code == StatusCode::RESOURCE_BUSY);
    s.DrainHeldReply(2);
    const auto stale = s.mr;
    s.Open();
    REQUIRE(s.mr.handle != stale.handle);
    REQUIRE(s.sdk->UnregisterRegions({stale}).code == StatusCode::BUFFER_NOT_REGISTERED);
    s.CheckValue(0);
    s.Close();
}

void BusyRetryIsSelective()
{
    Session s;
    s.config.attrs["busy.duration.s"] = "1";
    s.Open();
    kv::IoContext context;
    std::atomic<unsigned> prerequisites{0};
    context.prerequisite = [&] {
        ++prerequisites;
        return kv::Status::OK();
    };
    TaskId id;
    s.peer.next = Fault::Busy;
    REQUIRE(s.sdk->StoreAsync("demo", {s.Io(0, 0), s.Io(1, 1), s.Io(2, 2)}, id, context).ok());
    Until([&] { return s.peer.replies == 3; });
    s.peer.next = Fault::Busy;
    // Only index zero may be retried, exactly once. A second BUSY remains visible.
    auto result = Wait(*s.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 3);
    REQUIRE(result.entryStatus[0].code == StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(result.entryStatus[1].ok() && result.entryStatus[2].ok());
    REQUIRE(prerequisites == 1 && s.peer.commands == 4 && s.peer.replies == 4);
    REQUIRE(s.sdk->QueryAsync("demo", {Key(0), Key(1), Key(2)}, id).ok());
    auto query = Wait(*s.sdk, id).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({0, 1, 1}));
    s.CheckValue(1);
    s.CheckValue(2);
    // Wait consumes the ID. Hold the retry so shutdown must keep the MR and QP
    // alive until the original write actually completes.
    const auto before = s.peer.commands.load();
    s.peer.next = Fault::Busy;
    REQUIRE(s.sdk->StoreAsync("demo", {s.Io(0, 0)}, id, context).ok());
    Until([&] { return s.peer.replies == before + 1; });
    s.peer.next = Fault::HoldReply;
    kv::TaskResult timeout;
    REQUIRE(s.sdk->Wait(id, 1, timeout).code == StatusCode::TIMEOUT);
    Wait(*s.sdk, id, StatusCode::TASK_NOT_FOUND);
    s.DrainHeldReply(before + 2);
    REQUIRE(prerequisites == 2);
    s.Open();
    s.CheckValue(0);
    s.Close();
}

void FaultDrainsAllPending()
{
    Session s;
    s.Open();
    s.peer.next = Fault::HoldReply;
    auto first = s.Store(0);
    Until([&] { return s.peer.commands == 1; });
    Wait(*s.sdk, s.Store(1));
    REQUIRE(!s.sdk->Check(first) && s.peer.replies == 1);
    s.peer.next = Fault::FlushCompletion;
    const auto last = s.Store(2);
    // The delayed command and the failed command both retire on the same QP error.
    for (auto id : {last, first}) {
        auto failure = Wait(*s.sdk, id, StatusCode::PARTIAL_FAILED);
        REQUIRE(failure.entryStatus.size() == 1);
        REQUIRE(failure.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
    }
    Until([&] { return s.peer.handshakes == 2; });
    REQUIRE(s.peer.liveQueues == 1 && s.peer.liveRegions == 2);
    REQUIRE(s.peer.commands == 3 && s.peer.replies == 1);
    TaskId id;
    REQUIRE(s.sdk->QueryAsync("demo", {Key(0), Key(1), Key(2)}, id).ok());
    auto query = Wait(*s.sdk, id).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({0, 1, 0}));
    s.CheckValue(1);

    // A partially posted mutating chain must not replay or lose the successful prefix.
    s.peer.next = Fault::RejectTail;
    REQUIRE(s.sdk->StoreAsync("demo", {s.Io(0, 0), s.Io(2, 2)}, id).ok());
    auto result = Wait(*s.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 2 && result.entryStatus[0].ok());
    REQUIRE(result.entryStatus[1].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(s.peer.handshakes == 2 && !s.peer.failedQueues);
    REQUIRE(s.peer.commands == 8 && s.peer.replies == 6 && s.peer.liveQueues == 1);
    s.CheckValue(0);
    REQUIRE(s.sdk->QueryAsync("demo", {Key(2)}, id).ok());
    query = Wait(*s.sdk, id).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({0}));
    s.Close();
}

void DrainWaitsForCompletion()
{
    Session s;
    s.Open();
    TaskId id;
    REQUIRE(s.sdk->QueryAsync("demo", std::vector<kv::CacheKey>(127, Key(0)), id).ok());
    Wait(*s.sdk, id);
    // SEND 128 completes locally. Its missing WRITE is the only user of the data MR.
    s.peer.next = Fault::HoldReply;
    const auto held = s.Store(0);
    Until([&] { return s.peer.sentCompletions == 1; });
    REQUIRE(s.peer.commands == 128 && s.peer.replies == 127 && !s.sdk->Check(held));

    // The chain fits in one group but spans multiple 16-entry CQ polls.
    constexpr unsigned count = 24;
    s.peer.holdDrain = true;
    s.peer.next = Fault::FailedChain;
    REQUIRE(s.sdk->QueryAsync("demo", std::vector<kv::CacheKey>(count, Key(1)), id).ok());
    Until([&] { return s.peer.failedQueues == 1 && s.peer.errorCompletions == count; });
    REQUIRE(s.peer.errorPolls >= 2 && s.peer.errorPolls < count);
    // Cross a recovery scan with an empty CQ before device drain completion.
    std::this_thread::sleep_for(1200ms);
    REQUIRE(!s.peer.drainSignals && s.peer.handshakes == 1 && s.peer.liveQueues == 1);
    REQUIRE(!s.sdk->Check(held) && !s.sdk->Check(id));
    REQUIRE(s.sdk->UnregisterRegions({s.mr}).code == StatusCode::RESOURCE_BUSY);

    s.peer.holdDrain = false;
    for (auto task : {held, id}) {
        const auto failure = Wait(*s.sdk, task, StatusCode::PARTIAL_FAILED);
        REQUIRE(failure.entryStatus.size() == (task == held ? 1U : count));
        for (const auto& entry : failure.entryStatus) {
            REQUIRE(entry.code == StatusCode::CONNECTION_ERROR);
        }
    }
    Until([&] { return s.peer.handshakes == 2; });
    REQUIRE(s.peer.drainSignals == 1 && !s.peer.failedQueues && s.peer.liveQueues == 1);
    REQUIRE(s.peer.commands == 128 + count && s.peer.replies == 127);
    REQUIRE(s.sdk->QueryAsync("demo", {Key(0)}, id).ok());
    const auto query = Wait(*s.sdk, id).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({0}));
    Wait(*s.sdk, s.Store(1));
    s.CheckValue(1);
    s.Close();
}

void CommandIdWrap()
{
    Session s;
    s.config.defaultWaitTimeoutMs = 30000;
    s.Open();
    Wait(*s.sdk, s.Store(0));
    // Cross the 16-bit CID boundary inside one task. Distinguish a fresh response
    // from a stale hit or miss after reuse of the same slot and SQ position.
    constexpr unsigned count = (1U << 16) + 3;
    std::vector<kv::CacheKey> keys;
    keys.reserve(count);
    for (unsigned i = 0; i < count; ++i) { keys.push_back(Key(i % 3)); }
    TaskId id;
    REQUIRE(s.sdk->QueryAsync("demo", keys, id).ok());
    auto result = Wait(*s.sdk, id);
    REQUIRE(result.entryStatus.size() == count);
    REQUIRE(result.queryResult && result.queryResult->exists.size() == count);
    REQUIRE(result.queryResult->matchedKeyCount == 1);
    for (unsigned i = 0; i < count; ++i) {
        REQUIRE(result.entryStatus[i].ok());
        REQUIRE(result.queryResult->exists[i] == (i % 3 == 0));
    }
    REQUIRE(s.peer.commands == count + 1 && s.peer.replies == count + 1);
    REQUIRE(s.peer.cidWraps == 1);
    Until([&] { return s.peer.sentCompletions == (count + 1) / 128; });
    s.CheckValue(0);
    REQUIRE(s.peer.handshakes == 1);
    s.Close();
}

void RejectedSignalDoesNotExhaustSq()
{
    Session s;
    s.Open();
    TaskId id;
    REQUIRE(s.sdk->QueryAsync("demo", std::vector<kv::CacheKey>(127, Key(0)), id).ok());
    Wait(*s.sdk, id);
    REQUIRE(s.peer.commands == 127 && !s.peer.sentCompletions);
    // The 128th scheduled command requests a signal but fails local MR validation.
    auto invalid = s.Io(0, 0);
    invalid.buffer.region.addr = s.mr.region.addr + s.mr.region.size;
    REQUIRE(s.sdk->StoreAsync("demo", {invalid}, id).ok());
    const auto bad = Wait(*s.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(bad.entryStatus.size() == 1);
    REQUIRE(bad.entryStatus[0].code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(s.peer.commands == 127 && !s.peer.sentCompletions);
    // The next valid packet fills the actual SQ and must carry its own completion.
    Wait(*s.sdk, s.Store(0));
    Until([&] { return s.peer.sentCompletions == 1; });
    s.CheckValue(0);
    REQUIRE(s.peer.handshakes == 1 && s.peer.commands == 129 && s.peer.replies == 129);
    s.Close();
}

void SurvivingDataQueue()
{
    Session s;
    s.config.attrs["qp.num"] = "2";
    s.Open(2);
    s.peer.next = Fault::FlushCompletion;
    auto result = Wait(*s.sdk, s.Store(0), StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 1);
    REQUIRE(result.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(s.peer.liveQueues == 2 && s.peer.failedQueues == 1 && s.peer.drainSignals == 1);
    // Cover at least one recovery scan. A second data path can serve the same operations.
    std::this_thread::sleep_for(1200ms);
    Wait(*s.sdk, s.Store(1));
    s.CheckValue(1);
    REQUIRE(s.peer.handshakes == 1 && s.peer.liveQueues == 2 && s.peer.failedQueues == 1);
    REQUIRE(s.peer.commands == 3 && s.peer.replies == 2);
    s.Close();
    REQUIRE(!s.peer.failedQueues);
}

void RecoverQueueClass(bool failAdmin)
{
    Session s;
    s.config.attrs["node.type"] = "M900";
    s.config.attrs["admin.qp"] = "1";
    s.Open(2);
    Wait(*s.sdk, s.Store(0));
    TaskId id;
    REQUIRE(s.sdk->QueryAsync("demo", {Key(0)}, id).ok());
    const auto initial = Wait(*s.sdk, id).queryResult;
    REQUIRE(initial && initial->matchedKeyCount == 1);

    // Neither class can serve the other one's commands. Losing the only QP of one
    // class must not leave those commands permanently waiting on a healthy sibling.
    s.peer.next = Fault::FlushCompletion;
    if (failAdmin) {
        REQUIRE(s.sdk->QueryAsync("demo", {Key(0)}, id).ok());
    } else {
        id = s.Store(1);
    }
    auto result = Wait(*s.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 1);
    REQUIRE(result.entryStatus[0].code == StatusCode::CONNECTION_ERROR);
    Until([&] { return s.peer.handshakes == 2; });
    REQUIRE(s.peer.liveQueues == 2 && s.peer.liveRegions == 2);
    REQUIRE(s.peer.commands == 3 && s.peer.replies == 2);
    REQUIRE(s.sdk->QueryAsync("demo", {Key(0), Key(1)}, id).ok());
    auto query = Wait(*s.sdk, id).queryResult;
    REQUIRE(query && query->exists == std::vector<std::uint8_t>({1, 0}));
    Wait(*s.sdk, s.Store(1));
    s.CheckValue(0);
    s.CheckValue(1);
    REQUIRE(s.peer.handshakes == 2 && s.peer.liveQueues == 2);
    s.Close();
}

}  // namespace

int main()
{
    TimeoutAndDrain();
    BusyRetryIsSelective();
    FaultDrainsAllPending();
    DrainWaitsForCompletion();
    RejectedSignalDoesNotExhaustSq();
    CommandIdWrap();
    SurvivingDataQueue();
    RecoverQueueClass(true);
    RecoverQueueClass(false);
}
