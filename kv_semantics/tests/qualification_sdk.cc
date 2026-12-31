// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// Exercise the public SDK only. The oracle depends on submitted keys and payloads,
// never on the provider's storage, routing decisions or observed query results.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include "kv_client.h"
#include "test_check.h"

namespace {
using namespace std::chrono_literals;
using kv::StatusCode;
using Bytes = std::vector<std::uint8_t>;
constexpr unsigned kLanes = 4;
constexpr unsigned kGroups = 4;
constexpr unsigned kKeys = 65;
constexpr unsigned kStride = 288;
constexpr unsigned kDeleted = kKeys / 5;
constexpr auto kGuard = 0xd5;

kv::KvClientConfig Config(unsigned nodes, unsigned limit, unsigned wqe)
{
    kv::KvClientConfig c;
    c.defaultWaitTimeoutMs = 20000;
    c.namespaceValueSizes = {
        {"red",  8192 },
        {"blue", 16384}
    };
    c.attrs = {
        {"provider.type",                  "FAKE"               },
        {"kvns",                           "red,blue"           },
        {"io.send.core.num",               "2"                  },
        {"io.prepare.cores.per.send.core", "1"                  },
        {"io.response.core.num",           "2"                  },
        {"sge.group.capacity",             "32"                 },
        {"max.inflight.node",              std::to_string(limit)},
        {"max.inflight.wqe",               std::to_string(wqe)  },
        {"qp.num",                         "1"                  },
        {"qp.max.inflight.io",             "3"                  },
        {"batch.io.num",                   "16"                 },
        {"keepalive.timeout.s",            "0"                  }
    };
    for (unsigned i = 0; i < nodes; ++i) {
        auto& node = c.transportConfigs.emplace_back();
        node.nodeId = i + 1;
        node.providerType = kv::TransProviderType::FAKE;
    }
    return c;
}

kv::MemoryRegion Region(Bytes& data)
{
    kv::MemoryRegion region;
    region.addr = reinterpret_cast<std::uintptr_t>(data.data());
    region.size = data.size();
    return region;
}

kv::CacheKey Key(unsigned lane, unsigned group, unsigned i)
{
    // Adjacent lanes use identical keys in separate namespaces.
    kv::BinaryKey bytes{};
    bytes[0] = std::byte{0x43};
    bytes[2] = static_cast<std::byte>(lane / 2);
    bytes[5] = static_cast<std::byte>(group);
    bytes.back() = static_cast<std::byte>(i);
    return kv::CacheKey::FromBytes(bytes);
}

kv::KVBuffer Entry(const kv::RegisteredMemory& mr, kv::CacheKey key, unsigned i)
{
    kv::KVBuffer entry;
    entry.key = std::move(key);
    entry.offset = 4079 + (i % 11);
    entry.buffer = {mr.region, mr.handle};
    entry.buffer.region.addr += kStride * i + 7;
    entry.buffer.region.size = 33 + (i * 37) % 231;
    return entry;
}

bool Missing(unsigned i) { return i % 5 == 1; }

enum class Op { Store, Delete, Query, Load };

void Verify(Op op, const kv::TaskResult& result, unsigned lane, kv::QueryMode mode)
{
    REQUIRE(result.epoch == 0);
    REQUIRE(result.status.code == (op == Op::Load ? StatusCode::PARTIAL_FAILED : StatusCode::OK));
    REQUIRE(result.entryStatus.size() == (op == Op::Delete ? kDeleted : kKeys));
    for (unsigned i = 0; i < result.entryStatus.size(); ++i) {
        const bool miss = op == Op::Load && Missing(kKeys - 1 - i);
        REQUIRE(result.entryStatus[i].code ==
                (miss ? StatusCode::ENTRY_KEY_NOT_FOUND : StatusCode::OK));
    }
    REQUIRE(result.queryResult.has_value() == (op == Op::Query));
    if (op != Op::Query) { return; }
    const auto& q = *result.queryResult;
    REQUIRE(q.exists.size() == kKeys && q.valueSizes.size() == kKeys);
    // Missing positions are 1, 6, ..., 61 among 65 keys.
    const auto matched = mode == kv::QueryMode::PREFIX  ? 1U
                         : mode == kv::QueryMode::EXACT ? kKeys - kDeleted
                                                        : 3U;
    REQUIRE(q.matchedKeyCount == matched);
    for (unsigned i = 0; i < kKeys; ++i) {
        REQUIRE(q.exists[i] == !Missing(i));
        REQUIRE(q.valueSizes[i] == (Missing(i) ? 0U : (lane % 2 ? 16384U : 8192U)));
    }
}

template <class Condition>
void Until(Condition ready)
{
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (!ready()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(100us);
    }
}

void Lane(kv::KvClient& sdk, unsigned lane, unsigned passes)
{
    const char* ns = lane % 2 ? "blue" : "red";
    Bytes input(kStride * kKeys), output(input.size()), expected(input.size());
    // Four disjoint key sets rotate through Store -> Delete -> Query -> Load.
    // No two concurrent operations modify the same key or destination buffer.
    for (unsigned tick = 0; tick < passes * kGroups + kGroups - 1; ++tick) {
        std::vector<kv::RegisteredMemory> mr;
        REQUIRE(sdk.RegisterRegions({Region(input), Region(output)}, mr).ok());
        REQUIRE(mr.size() == 2 && mr[0].handle != mr[1].handle);
        std::fill(output.begin(), output.end(), kGuard);
        std::fill(expected.begin(), expected.end(), kGuard);
        std::vector<kv::TaskId> ids;
        std::vector<Op> ops;
        constexpr kv::QueryMode modes[] = {kv::QueryMode::PREFIX, kv::QueryMode::EXACT,
                                           kv::QueryMode::REVERSED};
        const auto mode = modes[(tick + lane) % 3];
        for (unsigned group = 0; group < kGroups; ++group) {
            if (tick < group || tick - group >= passes * kGroups) { continue; }
            const auto pass = (tick - group) / kGroups;
            const auto op = static_cast<Op>((tick - group) % kGroups);
            std::vector<kv::KVBuffer> entries;
            std::vector<kv::CacheKey> keys;
            for (unsigned i = 0; i < kKeys; ++i) {
                auto key = Key(lane, group, i);
                if (op == Op::Query || op == Op::Delete) {
                    if (op == Op::Query || Missing(i)) { keys.push_back(key); }
                    continue;
                }
                const bool store = op == Op::Store;
                const auto entry = Entry(mr[store ? 0 : 1], key, i);
                entries.push_back(entry);
                if (!store && Missing(i)) { continue; }
                auto& image = store ? input : expected;
                for (unsigned j = 0; j < entry.buffer.region.size; ++j) {
                    image[kStride * i + 7 + j] =
                        static_cast<std::uint8_t>(lane * 73 + group * 41 + pass * 29 + i * 13 + j);
                }
            }
            kv::TaskId id{};
            switch (op) {
                case Op::Store: REQUIRE(sdk.StoreAsync(ns, entries, id).ok()); break;
                case Op::Delete: REQUIRE(sdk.DeleteAsync(ns, keys, id).ok()); break;
                case Op::Query: REQUIRE(sdk.QueryAsync(ns, keys, id, {}, mode).ok()); break;
                case Op::Load:
                    std::reverse(entries.begin(), entries.end());
                    REQUIRE(sdk.LoadAsync(ns, entries, id, {{}, 0}).ok());
                    break;
            }
            REQUIRE(id != kv::kInvalidTaskId);
            ids.push_back(id);
            ops.push_back(op);
        }
        std::reverse(ids.begin(), ids.end());
        Until([&] {
            return std::all_of(ids.begin(), ids.end(), [&](auto id) { return sdk.Check(id); });
        });
        std::vector<kv::TaskResult> results;
        REQUIRE(sdk.GetFinished(ids, results).ok() && results.size() == ids.size());
        for (unsigned i = 0; i < ids.size(); ++i) {
            Verify(ops[ids.size() - i - 1], results[i], lane, mode);
        }
        REQUIRE(output == expected);  // Includes misses, padding and both guard regions.
        REQUIRE(sdk.UnregisterRegions(mr).ok());
        REQUIRE(sdk.GetFinished(ids, results).ok() && results.size() == ids.size());
        for (const auto& result : results) {
            REQUIRE(result.status.code == StatusCode::TASK_NOT_FOUND);
        }
    }
}

void Mixed(unsigned nodes, unsigned limit, unsigned wqe, unsigned passes)
{
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(Config(nodes, limit, wqe)).ok());
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < kLanes; ++i) { threads.emplace_back(Lane, std::ref(*sdk), i, passes); }
    for (auto& thread : threads) { thread.join(); }
    REQUIRE(sdk->Shutdown().ok());
    const auto cycles = kGroups * kLanes * passes;
    std::printf("mixed nodes=%u limit=%u wqe=%u tasks=%u entries=%u\n", nodes, limit, wqe,
                cycles * 4, cycles * (kKeys * 3 + kDeleted));
}

void Drain()
{
    auto config = Config(8, 1, 1);
    config.maxInflightTasks = 1;  // The legacy SDK setting must not throttle admission.
    Bytes input(kStride * kKeys, kGuard), output(input.size(), kGuard);
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(config).ok());
    std::vector<kv::RegisteredMemory> mr;
    REQUIRE(sdk->RegisterRegions({Region(input), Region(output)}, mr).ok());
    REQUIRE(mr.size() == 2);
    std::vector<kv::KVBuffer> stores;
    for (unsigned i = 0; i < kKeys; ++i) {
        stores.push_back(Entry(mr[0], Key(0, 0, i), i));
        std::fill_n(input.begin() + kStride * i + 7, stores.back().buffer.region.size, i);
    }
    kv::TaskId id{};
    kv::TaskResult result;
    REQUIRE(sdk->StoreAsync("red", stores, id).ok());
    REQUIRE(sdk->Wait(id, 0, result).ok());

    // Submit a new request while every earlier result is still unconsumed.
    std::vector<kv::TaskId> ready(kKeys);
    for (unsigned i = 0; i < kKeys; ++i) {
        REQUIRE(sdk->QueryAsync("red", {Key(0, 0, i)}, ready[i]).ok());
    }
    Until([&] {
        return std::all_of(ready.begin(), ready.end(), [&](auto task) { return sdk->Check(task); });
    });
    REQUIRE(sdk->QueryAsync("red", {Key(0, 0, 0)}, id).ok());
    REQUIRE(sdk->Wait(id, 0, result).ok() && result.queryResult->matchedKeyCount == 1);
    std::vector<kv::TaskResult> results;
    REQUIRE(sdk->GetFinished(ready, results).ok() && results.size() == ready.size());
    for (const auto& r : results) {
        REQUIRE(r.status.ok() && r.queryResult && r.queryResult->matchedKeyCount == 1);
    }

    // A timed-out ID does not block new work. Keep all memory alive and verify
    // that Shutdown still drains every load, including the one whose ID was consumed.
    std::promise<void> gate;
    kv::IoContext blocked;
    blocked.prerequisite = [signal = gate.get_future().share()] {
        signal.wait();
        return kv::Status::OK();
    };
    kv::TaskId first{};
    for (unsigned i = 0; i < kKeys; ++i) {
        REQUIRE(sdk->LoadAsync("red", {Entry(mr[1], Key(0, 0, i), i)}, id,
                               i ? kv::IoContext{} : blocked)
                    .ok());
        if (!i) { first = id; }
    }
    REQUIRE(sdk->Wait(first, 1, result).code == StatusCode::TIMEOUT);
    REQUIRE(sdk->QueryAsync("red", {Key(0, 0, 0)}, id).ok());
    REQUIRE(id != first && !sdk->Check(id));
    auto stopping = std::async(std::launch::async, [&] { return sdk->Shutdown(); });
    Until([&] {
        std::vector<kv::RegisteredMemory> scratch;
        return sdk->RegisterRegions({}, scratch).code == StatusCode::NOT_INITIALIZED;
    });
    REQUIRE(stopping.wait_for(1ms) == std::future_status::timeout);
    gate.set_value();
    REQUIRE(stopping.wait_for(20s) == std::future_status::ready && stopping.get().ok());
    REQUIRE(input == output);
    REQUIRE(sdk->Init(config).ok());
    REQUIRE(sdk->UnregisterRegions(mr).code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(sdk->QueryAsync("red", {Key(0, 0, 0)}, id).ok());
    REQUIRE(sdk->Wait(id, 0, result).ok() && result.queryResult);
    REQUIRE(result.queryResult->exists == std::vector<std::uint8_t>{0});
    REQUIRE(sdk->Shutdown().ok());
    std::printf("drain loaded=%u, restart isolated\n", kKeys);
}
}  // namespace

int main(int argc, char** argv)
{
    unsigned passes = 4;
    if (argc > 1) {
        std::string_view arg(argv[1]);
        auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, passes);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || !passes ||
            passes > 100000) {
            std::fprintf(stderr, "Usage: %s [passes=1..100000]\n", argv[0]);
            return 2;
        }
    }
    Mixed(36, 32, 128, passes);
    Mixed(8, 1, 1, passes);
    Mixed(1, 1, 32, passes);
    Drain();
}
