// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <atomic>
#include <numeric>
#include "runtime_test.h"

namespace {

void Cycle(kv::KvClient& client, unsigned lane, std::size_t count, unsigned rounds)
{
    using namespace test;
    std::vector<std::uint64_t> bytes(count * 2);
    auto mr = Register(client, bytes.data(), bytes.size() * sizeof(bytes.front()));
    std::vector<kv::CacheKey> keys;
    std::vector<kv::KVBuffer> writes, reads;
    for (std::size_t i = 0; i < count; ++i) {
        keys.push_back(kv::CacheKey::FromString(std::to_string(lane) + "-" + std::to_string(i)));
        writes.push_back(Slice(mr, keys.back(), i * 8, 8, i % 3));
        reads.push_back(Slice(mr, keys.back(), (count + i) * 8, 8, i % 3));
    }
    std::reverse(reads.begin(), reads.end());
    for (unsigned round = 0; round < rounds; ++round) {
        std::iota(bytes.begin(), bytes.begin() + count, (lane + 1) * 1000000ULL + round * count);
        std::fill(bytes.begin() + count, bytes.end(), 0);
        kv::TaskId id;
        REQUIRE(client.StoreAsync("cache", writes, id).ok());
        REQUIRE(Wait(client, id).entryStatus.size() == count);
        REQUIRE(client.QueryAsync("cache", keys, id).ok());
        auto result = Wait(client, id);
        REQUIRE(result.queryResult->matchedKeyCount == count);
        REQUIRE(client.LoadAsync("cache", reads, id, {{}, result.epoch}).ok());
        REQUIRE(Wait(client, id).entryStatus.size() == count);
        REQUIRE(std::equal(bytes.begin(), bytes.begin() + count, bytes.begin() + count));
        REQUIRE(client.DeleteAsync("cache", keys, id).ok());
        Wait(client, id);
        REQUIRE(client.QueryAsync("cache", keys, id).ok());
        auto query = Wait(client, id).queryResult;
        REQUIRE(query && query->exists == std::vector<std::uint8_t>(count, 0));
    }
    REQUIRE(client.UnregisterRegions({mr}).ok());
}

void Run(unsigned nodes, unsigned nodeLimit, unsigned wqe, unsigned senders, unsigned lanes,
         unsigned keys, unsigned rounds)
{
    using namespace test;
    auto config = Config(nodes, "cache");
    config.defaultWaitTimeoutMs = 20000;
    config.attrs["qp.num"] = "1";
    config.attrs["qp.max.inflight.io"] = "3";
    config.attrs["io.send.core.num"] = std::to_string(senders);
    config.attrs["io.response.core.num"] = "2";
    config.attrs["max.inflight.node"] = std::to_string(nodeLimit);
    config.attrs["max.inflight.wqe"] = std::to_string(wqe);
    Client c;
    REQUIRE(c.sdk.Init(config).ok());
    std::vector<std::thread> threads;
    for (unsigned lane = 0; lane < lanes; ++lane) {
        threads.emplace_back(Cycle, std::ref(c.sdk), lane, keys, rounds);
    }
    for (auto& thread : threads) { thread.join(); }
    REQUIRE(c.sdk.Shutdown().ok());
    const auto stats = c.fake->Stats();
    REQUIRE(stats.ios == 5ULL * lanes * keys * rounds);
    REQUIRE(stats.commands <= stats.ios && stats.groups <= stats.commands);
    REQUIRE(stats.connectionsCreated == stats.connectionsDeleted);
}

void BusyAcrossWorkers()
{
    using namespace test;
    auto config = Config(8, "cache");
    config.attrs["io.send.core.num"] = "2";
    config.attrs["io.response.core.num"] = "2";
    config.attrs["qp.max.inflight.io"] = "1";
    config.attrs["max.inflight.node"] = "2";
    config.attrs["max.inflight.wqe"] = "3";
    config.attrs["batch.io.num"] = "1";
    config.attrs["busy.duration.s"] = "0";
    Client c;
    REQUIRE(c.sdk.Init(config).ok());
    std::vector<kv::TaskId> tasks(8);
    std::vector<kv::CacheKey> keys;
    for (unsigned i = 0; i < 32; ++i) {
        keys.push_back(kv::CacheKey::FromString(std::to_string(i)));
    }
    // Reject both attempts, including those sharing a Worker with other Nodes.
    // A third send would escape the fault budget and incorrectly report success.
    const auto expected = 2 * tasks.size() * keys.size();
    c.fake->BusyNextCommands(expected);
    for (auto& id : tasks) { REQUIRE(c.sdk.QueryAsync("cache", keys, id).ok()); }
    for (auto id : tasks) {
        const auto result = Wait(c.sdk, id, kv::StatusCode::PARTIAL_FAILED);
        REQUIRE(result.entryStatus.size() == keys.size());
        for (const auto& entry : result.entryStatus) {
            REQUIRE(entry.code == kv::StatusCode::CQE_RESOURCE_BUSY);
        }
    }
    REQUIRE(c.fake->Stats().commands == expected && !c.fake->Stats().qpErrors);
    // Exhaustion of the retry budget must not leave any path or Worker stuck.
    kv::TaskId id;
    REQUIRE(c.sdk.QueryAsync("cache", keys, id).ok());
    REQUIRE(Wait(c.sdk, id).queryResult->matchedKeyCount == 0);
    REQUIRE(c.sdk.Shutdown().ok());
}

}  // namespace

int main()
{
    BusyAcrossWorkers();
    Run(96, 9, 32, 2, 2, 1024, 1);
    Run(36, 32, 128, 1, 2, 256, 2);
    Run(8, 1, 1, 2, 3, 32, 2);
    Run(7, 2, 4, 2, 6, 64, 5);
    Run(1, 1, 8, 1, 4, 48, 6);
}
