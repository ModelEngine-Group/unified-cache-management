// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// Large logical topologies on the Host path. No hardware throughput is inferred.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include "runtime_test.h"

namespace {
using namespace test;
constexpr std::size_t kKeys = 8192;
constexpr std::size_t kRepeats = 10;
using Value = std::array<std::uint64_t, 64>;

void Run(unsigned nodes, int nodeLimit, unsigned groupCapacity)
{
    auto config = Config(nodes, "scale");
    config.defaultWaitTimeoutMs = 60000;
    config.attrs["qp.num"] = "8";
    config.attrs["batch.io.num"] = "16";
    config.attrs["qp.max.inflight.io"] = "256";
    config.attrs["sge.group.capacity"] = std::to_string(groupCapacity);
    config.attrs["max.inflight.node"] = std::to_string(nodeLimit);
    config.attrs["max.inflight.wqe"] = "8192";
    config.attrs["io.send.core.num"] = "2";
    config.attrs["io.response.core.num"] = "2";

    std::vector<Value> source(kKeys), target(kKeys * kRepeats);
    Client c;
    REQUIRE(c.sdk.Init(config).ok());
    Until([&] { return c.fake->Stats().connectionsCreated == nodes; });
    const auto src = Register(c.sdk, source.data(), source.size() * sizeof(Value));
    const auto dst = Register(c.sdk, target.data(), target.size() * sizeof(Value));
    std::vector<kv::CacheKey> keys;
    std::vector<kv::KVBuffer> writes, reads;
    for (std::size_t i = 0; i < kKeys; ++i) {
        std::iota(source[i].begin(), source[i].end(), (i + 1) << 16);
        keys.push_back(kv::CacheKey::FromString("scale-" + std::to_string(i)));
        writes.push_back(Slice(src, keys.back(), i * sizeof(Value), sizeof(Value)));
    }
    kv::TaskId id;
    REQUIRE(c.sdk.StoreAsync("scale", writes, id).ok());
    REQUIRE(Wait(c.sdk, id).entryStatus.size() == kKeys);
    REQUIRE(c.sdk.QueryAsync("scale", keys, id).ok());
    auto result = Wait(c.sdk, id);
    REQUIRE(result.queryResult && result.queryResult->matchedKeyCount == kKeys);
    for (std::size_t i = 0; i < target.size(); ++i) {
        reads.push_back(Slice(dst, keys[(i * 97) % kKeys], i * sizeof(Value), sizeof(Value)));
    }
    std::reverse(reads.begin(), reads.end());
    REQUIRE(c.sdk.LoadAsync("scale", reads, id, {{}, result.epoch}).ok());
    const auto loaded = Wait(c.sdk, id);
    REQUIRE(loaded.epoch == result.epoch && loaded.entryStatus.size() == target.size());
    for (std::size_t i = 0; i < target.size(); ++i) {
        REQUIRE(target[i] == source[(i * 97) % kKeys]);
    }
    REQUIRE(c.sdk.DeleteAsync("scale", keys, id).ok());
    Wait(c.sdk, id);
    REQUIRE(c.sdk.QueryAsync("scale", keys, id).ok());
    REQUIRE(Wait(c.sdk, id).queryResult->exists == std::vector<std::uint8_t>(kKeys, 0));
    REQUIRE(c.sdk.UnregisterRegions({src, dst}).ok());
    REQUIRE(c.sdk.Shutdown().ok());
    const auto stats = c.fake->Stats();
    REQUIRE(stats.connectionsCreated == nodes && stats.connectionsDeleted == nodes);
    REQUIRE(stats.ios == kKeys * (kRepeats + 4) && !stats.qpErrors);
    REQUIRE(stats.groups && stats.groups <= stats.commands && stats.commands < stats.ios);
    std::printf(
        "nodes=%u logical_qps=%u group_capacity=%u entries=%zu commands=%zu "
        "groups=%zu closed=%zu\n",
        nodes, nodes * 8, groupCapacity, stats.ios, stats.commands, stats.groups,
        stats.connectionsDeleted);
}
}  // namespace

int main()
{
    Run(800, 32, 1024);
    Run(200, -1, 128);
}
