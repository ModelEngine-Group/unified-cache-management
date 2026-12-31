// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include "config.h"
#include "key_resolver.h"
#include "runtime_test.h"

namespace {

using namespace test;
using namespace std::chrono_literals;
using kv::CacheKey;
using kv::StatusCode;
using kv::TaskId;

void Lifecycle()
{
    auto sdk = kv::CreateKvClient();
    TaskId id = 42;
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(id == kv::kInvalidTaskId && sdk->Check(id));
    std::vector<kv::RegisteredMemory> registrations;
    REQUIRE(sdk->RegisterRegions({}, registrations).code == StatusCode::NOT_INITIALIZED);
    auto unnamed = Config(1, "");
    REQUIRE(sdk->Init(unnamed).ok());
    REQUIRE(sdk->Shutdown().ok());
    unnamed.attrs.erase("kvns");
    REQUIRE(sdk->Init(unnamed).ok());
    REQUIRE(sdk->Shutdown().ok());
    auto config = Config(1, "a");
    for (auto capacity : {"", "-1", "31", "1025", "64x", "18446744073709551616"}) {
        config.attrs["sge.group.capacity"] = capacity;
        REQUIRE(sdk->Init(config).code == StatusCode::INVALID_ARGUMENT);
    }
    auto invalidSource = Config();
    invalidSource.attrs["view.server.ips"] = "127.0.0.1";
    REQUIRE(sdk->Init(invalidSource).code == StatusCode::UNSUPPORTED);
    invalidSource.attrs["view.server.type"] = "invalid";
    REQUIRE(sdk->Init(invalidSource).code == StatusCode::INVALID_ARGUMENT);
    invalidSource = Config();
    invalidSource.attrs["refresh.interval.minute"] = "4294967295";
    REQUIRE(sdk->Init(invalidSource).code == StatusCode::INVALID_ARGUMENT);
    config.attrs["sge.group.capacity"] = "1024";
    for (const auto* backend : {"aiv_roce", "NPU-RoCE", "cuda_roce", "aiv_ub", "aicpu_ub",
                               "AIV", "AICPU"}) {
        config.attrs["provider.type"] = backend;
        REQUIRE(sdk->Init(config).code == StatusCode::UNSUPPORTED);
    }
    // No usable driver or port may silently select the in-memory provider.
    auto invalidPort = config;
    invalidPort.attrs["provider.type"] = "CPU-RoCE";
    Client injected;
    REQUIRE(injected.sdk.Init(invalidPort).code == StatusCode::UNSUPPORTED);
    REQUIRE(injected.sdk.Init(Config()).ok());
    REQUIRE(injected.sdk.Shutdown().ok());
    invalidPort.attrs["srcIpConfig"] = "192.0.2.1,0,master,256,1";
    const auto unavailable = sdk->Init(invalidPort);
    REQUIRE(unavailable.code == StatusCode::UNSUPPORTED ||
            unavailable.code == StatusCode::INVALID_ARGUMENT);
    config.attrs["provider.type"] = "FAKE";
    REQUIRE(sdk->Init(config).ok());
    REQUIRE(sdk->Init(config).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(sdk->LoadAsyncWithConsistence("a", {}, id).code == StatusCode::UNSUPPORTED);
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id, {}, static_cast<kv::QueryMode>(255)).code ==
            StatusCode::UNSUPPORTED);
    REQUIRE(sdk->QueryAsync("a", {}, id).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id, {{}, 9999}).ok());
    auto r = Wait(*sdk, id, StatusCode::NOT_FOUND);
    REQUIRE(r.epoch == kv::kInvalidEpoch);
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(sdk->Shutdown().ok());
    REQUIRE(sdk->Init(Config(3, "a")).ok());
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id).ok());
    REQUIRE(Wait(*sdk, id).epoch == 0);
    REQUIRE(sdk->Shutdown().ok());
}

void RoundTrip()
{
    std::array<std::uint8_t, 4096> data{};
    for (std::size_t i = 0; i < 1536; ++i) {
        data[i] = static_cast<std::uint8_t>((i / 512 + i) % 251);
    }
    auto sdk = kv::CreateKvClient();
    auto config = Config(4, "demo");
    config.namespaceValueSizes.emplace("demo", 8192);
    REQUIRE(sdk->Init(config).ok());
    auto mr = Register(*sdk, data.data(), data.size());
    kv::BinaryKey raw{};
    auto a = CacheKey::FromBytes(raw);
    raw.back() = std::byte{1};
    auto b = CacheKey::FromBytes(raw);
    auto c = CacheKey::FromString("key");
    auto missing = CacheKey::FromString("other");
    std::vector<kv::KVBuffer> entries = {Slice(mr, a, 0, 512), Slice(mr, b, 512, 512),
                                         Slice(mr, c, 1024, 512, 4000)};
    kv::IoContext io;
    std::atomic<int> calls{0};
    io.prerequisite = [&] {
        ++calls;
        return kv::Status::OK();
    };
    TaskId id;
    REQUIRE(sdk->StoreAsync("demo", entries, id, io).ok());
    entries.clear();
    REQUIRE(Wait(*sdk, id).entryStatus.size() == 3);
    REQUIRE(calls == 1);
    REQUIRE(sdk->Check(id));
    Wait(*sdk, id, StatusCode::TASK_NOT_FOUND);
    // A repeated key contributes twice to EXACT. All modes return the full bitmap.
    for (auto mode : {kv::QueryMode::PREFIX, kv::QueryMode::EXACT, kv::QueryMode::REVERSED}) {
        REQUIRE(sdk->QueryAsync("demo", {c, a, missing, b, a, c}, id, {}, mode).ok());
        auto result = Wait(*sdk, id);
        REQUIRE(result.epoch == 0 && result.queryResult);
        const auto& query = *result.queryResult;
        REQUIRE(query.exists == std::vector<std::uint8_t>({1, 1, 0, 1, 1, 1}));
        const auto expected = mode == kv::QueryMode::PREFIX  ? 2U
                              : mode == kv::QueryMode::EXACT ? 5U
                                                             : 3U;
        REQUIRE(query.matchedKeyCount == expected);
        REQUIRE(query.valueSizes == std::vector<std::size_t>({8192, 8192, 0, 8192, 8192, 8192}));
        io.epoch = result.epoch;
    }
    io.prerequisite = {};
    REQUIRE(sdk->LoadAsync("demo",
                           {Slice(mr, c, 3072, 512, 4000), Slice(mr, missing, 3584, 512),
                            Slice(mr, b, 2560, 512), Slice(mr, a, 2048, 512)},
                           id, io)
                .ok());
    auto result = Wait(*sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 4);
    REQUIRE(result.entryStatus[1].code == StatusCode::ENTRY_KEY_NOT_FOUND);
    REQUIRE(result.entryStatus[0].ok() && result.entryStatus[2].ok() && result.entryStatus[3].ok());
    REQUIRE(std::equal(data.begin(), data.begin() + 1536, data.begin() + 2048));
    REQUIRE(sdk->DeleteAsync("demo", {b, missing}, id).ok());
    Wait(*sdk, id);
    REQUIRE(sdk->QueryAsync("demo", {a, b, c}, id).ok());
    REQUIRE(Wait(*sdk, id).queryResult->exists == std::vector<std::uint8_t>({1, 0, 1}));
    REQUIRE(sdk->UnregisterRegions({mr}).ok());
    REQUIRE(sdk->StoreAsync("demo", {Slice(mr, c, 0, 512)}, id).ok());
    REQUIRE(Wait(*sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(sdk->Shutdown().ok());
}

void Namespaces()
{
    for (auto engine : {kv::InferenceEngine::VLLM_ASCEND, kv::InferenceEngine::SGLANG}) {
        const bool vllm = engine == kv::InferenceEngine::VLLM_ASCEND;
        auto config = Config(1, vllm ? "ns_group1,ns_group2" : "ns_pool1_pp0,ns_pool2_pp0");
        config.keyResolution.engine = engine;
        const auto a = CacheKey::FromString(vllm ? "k@group:1" : "k_cp0_pp0_pool1");
        const auto b = CacheKey::FromString(vllm ? "k@group:2" : "k_cp0_pp0_pool2");
        auto resolver = kv::CreateDefaultKeyResolver(config.keyResolution);
        kv::ResolvedCacheKey one{}, two{};
        REQUIRE(resolver->Resolve(a, "ns", one).ok() && resolver->Resolve(b, "ns", two).ok());
        REQUIRE(one.gnsid != two.gnsid && one.keyBytes == two.keyBytes);
        REQUIRE(std::any_of(one.keyBytes.begin(), one.keyBytes.end(),
                            [](std::byte x) { return x != std::byte{}; }));
        std::array<std::uint64_t, 4> values{101, 202, 0, 0};
        auto sdk = kv::CreateKvClient();
        REQUIRE(sdk->Init(config).ok());
        auto mr = Register(*sdk, values.data(), sizeof(values));
        TaskId id;
        REQUIRE(sdk->StoreAsync("ns", {Slice(mr, a, 0, 8), Slice(mr, b, 8, 8)}, id).ok());
        Wait(*sdk, id);
        REQUIRE(sdk->LoadAsync("ns", {Slice(mr, b, 16, 8), Slice(mr, a, 24, 8)}, id).ok());
        Wait(*sdk, id);
        REQUIRE(values[2] == 202 && values[3] == 101);
        REQUIRE(sdk->UnregisterRegions({mr}).ok());
        REQUIRE(sdk->Shutdown().ok());
    }
}

void TaskLifetime()
{
    auto config = Config();
    config.maxInflightTasks = 1;
    Client c;
    REQUIRE(c.sdk.Init(config).ok());
    std::promise<void> gate;
    auto wait = gate.get_future().share();
    kv::IoContext io;
    io.prerequisite = [wait] {
        wait.wait();
        return kv::Status::OK();
    };
    TaskId id, other, afterTimeout;
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id, io).ok());
    REQUIRE(!c.sdk.Check(id));
    std::vector<kv::TaskResult> results;
    REQUIRE(c.sdk.GetFinished({id, 0}, results).ok());
    REQUIRE(results[0].status.code == StatusCode::IN_PROGRESS);
    REQUIRE(results[1].status.code == StatusCode::TASK_NOT_FOUND);
    REQUIRE(c.sdk.DeleteAsync("ns", {CacheKey{}}, other).ok());
    REQUIRE(other != id && !c.sdk.Check(other));
    kv::TaskResult result;
    REQUIRE(c.sdk.Wait(id, 1, result).code == StatusCode::TIMEOUT);
    REQUIRE(c.sdk.Check(id));
    Wait(c.sdk, id, StatusCode::TASK_NOT_FOUND);
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, afterTimeout).ok());
    REQUIRE(afterTimeout != id && afterTimeout != other && !c.sdk.Check(afterTimeout));
    gate.set_value();
    REQUIRE(Wait(c.sdk, afterTimeout).queryResult->matchedKeyCount == 0);
    Until([&] { return c.sdk.Check(other); });
    REQUIRE(c.sdk.GetFinished({other, other, id}, results).ok());
    REQUIRE(results.size() == 3 && results[0].status.ok());
    REQUIRE(results[1].status.code == StatusCode::TASK_NOT_FOUND);
    REQUIRE(results[2].status.code == StatusCode::TASK_NOT_FOUND);
    const auto commands = c.fake->Stats().commands;
    REQUIRE(commands == 3);
    io.prerequisite = []() -> kv::Status { throw std::runtime_error("prerequisite"); };
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id, io).ok());
    Wait(c.sdk, id, StatusCode::INTERNAL_ERROR);
    io.prerequisite = []() -> kv::Status { throw std::bad_alloc(); };
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id, io).ok());
    Wait(c.sdk, id, StatusCode::INTERNAL_ERROR);
    io.prerequisite = [] { return kv::Status{StatusCode::CANCELED, {}}; };
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id, io).ok());
    Wait(c.sdk, id, StatusCode::CANCELED);
    REQUIRE(c.fake->Stats().commands == commands);
    c.fake->SetLatency(50ms);
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    REQUIRE(c.sdk.Shutdown().ok());
    REQUIRE(c.fake->Stats().commands == commands + 1);
}

void StopAndIsolate()
{
    std::array<std::uint64_t, 2> data{42, 0};
    Client c;
    auto other = kv::CreateKvClient();
    auto config = Config();
    REQUIRE(c.sdk.Init(config).ok());
    REQUIRE(other->Init(config).ok());
    const auto mr = Register(c.sdk, data.data(), sizeof(data));
    const auto foreign = Register(*other, data.data(), sizeof(data));
    REQUIRE(mr.handle != foreign.handle);
    TaskId id;
    REQUIRE(other->StoreAsync("ns", {Slice(mr, CacheKey{}, 0, 8)}, id).ok());
    REQUIRE(Wait(*other, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(other->Shutdown().ok());
    std::promise<void> gate, started;
    auto wait = gate.get_future().share();
    kv::IoContext io;
    io.prerequisite = [&] {
        started.set_value();
        wait.wait();
        return kv::Status::OK();
    };
    REQUIRE(c.sdk.StoreAsync("ns", {Slice(mr, CacheKey{}, 0, 8)}, id, io).ok());
    REQUIRE(started.get_future().wait_for(2s) == std::future_status::ready);
    auto stop = std::async(std::launch::async, [&] { return c.sdk.Shutdown(); });
    Until([&] {
        std::vector<kv::RegisteredMemory> out;
        return c.sdk.RegisterRegions({}, out).code == StatusCode::NOT_INITIALIZED;
    });
    REQUIRE(stop.wait_for(1ms) == std::future_status::timeout);
    gate.set_value();
    REQUIRE(stop.get().ok());
    REQUIRE(c.fake->Stats().commands == 1);
}

void BusyRetry()
{
    Client c;
    auto config = Config();
    config.attrs["batch.io.num"] = "1";
    config.attrs["busy.duration.s"] = "1";
    config.attrs["max.inflight.wqe"] = "1";
    REQUIRE(c.sdk.Init(config).ok());
    std::array<std::uint64_t, 2> values{1234, 5678};
    auto mr = Register(c.sdk, values.data(), sizeof(values));
    auto a = CacheKey::FromString("a");
    auto b = CacheKey::FromString("b");
    std::atomic<unsigned> calls{0};
    kv::IoContext io;
    io.prerequisite = [&] {
        ++calls;
        return kv::Status::OK();
    };
    TaskId id;
    c.fake->BusyNextCommands(1);
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(c.sdk.StoreAsync("ns", {Slice(mr, a, 0, 8), Slice(mr, b, 8, 8)}, id, io).ok());
    Until([&] { return c.fake->Stats().commands >= 2; });
    TaskId other;
    REQUIRE(c.sdk.QueryAsync("ns", {b}, other).ok());
    REQUIRE(Wait(c.sdk, other).queryResult->matchedKeyCount == 1);
    Wait(c.sdk, id);
    REQUIRE(std::chrono::steady_clock::now() - start >= 1s);
    REQUIRE(calls == 1 && c.fake->Stats().commands == 4 && c.fake->Stats().qpErrors == 0);
    c.fake->BusyNextCommands(2);
    REQUIRE(c.sdk.DeleteAsync("ns", {a}, id).ok());
    REQUIRE(Wait(c.sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::CQE_RESOURCE_BUSY);
    REQUIRE(c.fake->Stats().commands == 6);
    REQUIRE(c.sdk.QueryAsync("ns", {a, b}, id).ok());
    REQUIRE(Wait(c.sdk, id).queryResult->matchedKeyCount == 2);
    REQUIRE(c.sdk.UnregisterRegions({mr}).ok());
    REQUIRE(c.sdk.Shutdown().ok());
}

void BusyRetryBeforeSiblingCompletes()
{
    Client c;
    auto config = Config();
    config.attrs["io.prepare.cores.per.send.core"] = "1";
    config.attrs["batch.io.num"] = "1";
    config.attrs["busy.duration.s"] = "0";
    config.attrs["max.inflight.wqe"] = "2";
    config.attrs["qp.max.inflight.io"] = "1";
    REQUIRE(c.sdk.Init(config).ok());
    std::array<std::uint64_t, 3> values{1234, 5678, 0};
    const auto mr = Register(c.sdk, values.data(), sizeof(values));
    const auto a = CacheKey::FromString("retry");
    const auto b = CacheKey::FromString("stalled");
    TaskId id;
    c.fake->BusyNextCommands(1);
    c.fake->StallNextCommand();
    REQUIRE(c.sdk.StoreAsync("ns", {Slice(mr, a, 0, 8), Slice(mr, b, 8, 8)}, id).ok());

    // Both QPs have one credit. The BUSY slot must release its credit and retry
    // before the stalled sibling's QP times out and completes the second slot.
    Until([&] {
        const auto stats = c.fake->Stats();
        return stats.commands >= 3 || stats.qpErrors;
    });
    const auto stats = c.fake->Stats();
    REQUIRE(stats.commands == 3 && !stats.qpErrors && !c.sdk.Check(id));
    auto result = Wait(c.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(result.entryStatus.size() == 2 && result.entryStatus[0].ok());
    REQUIRE(result.entryStatus[1].code == StatusCode::CONNECTION_ERROR);
    REQUIRE(c.fake->Stats().commands == 3);

    REQUIRE(c.sdk.LoadAsync("ns", {Slice(mr, a, 16, 8)}, id).ok());
    Wait(c.sdk, id);
    REQUIRE(values[2] == values[0]);
    REQUIRE(c.sdk.UnregisterRegions({mr}).ok());
    REQUIRE(c.sdk.Shutdown().ok());
}

void Recovery()
{
    Client c;
    auto config = Config();
    config.attrs["qp.num"] = "1";
    config.attrs["max.inflight.wqe"] = "1";
    config.attrs["qp.max.inflight.io"] = "1";
    REQUIRE(c.sdk.Init(config).ok());
    TaskId id;
    c.fake->FailNextCommand();
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    REQUIRE(Wait(c.sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::IO_ERROR);
    c.fake->StallNextCommand();
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    REQUIRE(Wait(c.sdk, id, StatusCode::PARTIAL_FAILED).entryStatus[0].code ==
            StatusCode::CONNECTION_ERROR);
    Until([&] { return c.fake->Stats().connectionsCreated > 1; });
    REQUIRE(c.fake->Stats().qpErrors >= 1);
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    Wait(c.sdk, id);
    REQUIRE(c.sdk.Shutdown().ok());
    REQUIRE(c.fake->Stats().connectionsCreated == c.fake->Stats().connectionsDeleted);
}

void ProbesAndSignals()
{
    Client c;
    auto config = Config();
    config.attrs["node.type"] = "M900";
    config.attrs["admin.qp"] = "1";
    config.attrs["keepalive.timeout.s"] = "1";
    config.attrs["keepalive.interval.ms"] = "25";
    config.attrs["max.inflight.wqe"] = "1";
    REQUIRE(c.sdk.Init(config).ok());
    Until([&] { return c.fake->Stats().keepAlives > 0; });
    TaskId id;
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    Wait(c.sdk, id);
    REQUIRE(c.sdk.Shutdown().ok());
    const auto stats = c.fake->Stats();
    REQUIRE(stats.commands == stats.keepAlives + 1 && !stats.qpErrors);

    config = Config();
    config.attrs["qp.num"] = "1";
    config.attrs["batch.io.num"] = "1";
    config.attrs["max.inflight.wqe"] = "128";
    REQUIRE(c.sdk.Init(config).ok());
    REQUIRE(c.sdk.QueryAsync("ns", std::vector<CacheKey>(257), id).ok());
    REQUIRE(Wait(c.sdk, id).entryStatus.size() == 257);
    REQUIRE(c.fake->Stats().signaled == 2 && c.fake->Stats().commands == 257);
    REQUIRE(c.sdk.Shutdown().ok());
}

void ErrorQueue()
{
    Client c;
    auto config = Config();
    config.attrs["io.send.timeout.ms"] = "80";
    config.attrs["reconnection.interval.s"] = "2";
    c.fake->FailNextConnections(1);
    REQUIRE(c.sdk.Init(config).ok());
    TaskId id;
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}, CacheKey{}}, id).ok());
    const auto failed = Wait(c.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(std::chrono::steady_clock::now() - start >= 80ms);
    REQUIRE(failed.entryStatus[0].code == StatusCode::TIMEOUT);
    REQUIRE(failed.entryStatus[1].code == StatusCode::TIMEOUT);
    REQUIRE(!c.fake->Stats().commands);
    Until([&] { return c.fake->Stats().connectionsCreated == 1; });
    REQUIRE(c.sdk.QueryAsync("ns", {CacheKey{}}, id).ok());
    Wait(c.sdk, id);
    REQUIRE(c.sdk.Shutdown().ok());
}

void Files()
{
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
                      ("kvclient-sdk-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(path));
    std::ofstream(path / "client.cfg")
        << "provider.type = FAKE\nview.mode=0\nip.config.path=ip.cfg\n"
           "max.inflight.wqe = 8\nsge.group.capacity=32\nwait_timeout_ms=5000\n";
    std::ofstream(path / "ip.cfg")
        << "[SrcConfig]\nsrcIpConfig=127.0.0.1,1,master,0,1\n"
           "srcIpConfig=127.0.0.2,2,slaver,1,1\n[DstConfig]\ndstIpConfig=127.0.0.1,1000,17\n"
           "kvns=a,b\n[DstConfig]\ndstIpConfig=127.0.0.2,1001,18\nkvns=b\n";
    kv::KvClientConfig config;
    REQUIRE(kv::KvClientConfig::LoadFromFile((path / "client.cfg").string(), config).ok());
    REQUIRE(config.transportConfigs.size() == 2);
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(config).ok());
    TaskId id;
    REQUIRE(sdk->QueryAsync("b", {CacheKey{}}, id).ok());
    Wait(*sdk, id);
    REQUIRE(sdk->QueryAsync("c", {CacheKey{}}, id).ok());
    Wait(*sdk, id, StatusCode::NOT_FOUND);
    REQUIRE(sdk->Shutdown().ok());
    std::ofstream(path / "client.cfg")
        << "provider.type=FAKE\nmax.inflight.wqe=8\nwait_timeout_ms=5000\n"
           "[Native]\nview.server.name=example\nview.file=source.txt\n";
    std::ofstream(path / "source.txt") << "epoch 101\nnode 17 127.0.0.1 8000\nkvns a 17\n";
    REQUIRE(kv::KvClientConfig::LoadFromFile((path / "client.cfg").string(), config).ok());
    REQUIRE(sdk->Init(config).ok());
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id).ok());
    const auto epoch = Wait(*sdk, id).epoch;
    REQUIRE(epoch != 0 && epoch != kv::kInvalidEpoch);
    REQUIRE(sdk->QueryAsync("a", {CacheKey{}}, id, {{}, epoch}).ok());
    REQUIRE(Wait(*sdk, id).epoch == epoch);
    REQUIRE(sdk->Shutdown().ok());
    // An injected exchange belongs to the ViewManager across both client lifecycles.
    kvclient::KvClientInstance injected(std::make_unique<kvclient::FakeProvider>(),
                                        std::make_unique<kvclient::LocalViewExchange>());
    config.attrs["view.exchange.name"] = "../ignored";
    REQUIRE(injected.Init(config).ok());
    REQUIRE(injected.Shutdown().ok());
    auto follower = Config(0);
    follower.attrs["role"] = "Local-Slaver";
    REQUIRE(injected.Init(follower).ok());
    REQUIRE(injected.QueryAsync("a", {CacheKey{}}, id).ok());
    REQUIRE(Wait(injected, id).epoch == epoch);
    REQUIRE(injected.Shutdown().ok());
    // A separate client has no access to the unnamed exchange.
    REQUIRE(sdk->Init(follower).code == StatusCode::NOT_FOUND);
    for (auto file : {"client.cfg", "ip.cfg", "source.txt"}) { REQUIRE(fs::remove(path / file)); }
    REQUIRE(fs::remove(path));
}

}  // namespace

int main()
{
    Lifecycle();
    RoundTrip();
    Namespaces();
    TaskLifetime();
    StopAndIsolate();
    BusyRetry();
    BusyRetryBeforeSiblingCompletes();
    Recovery();
    ProbesAndSignals();
    ErrorQueue();
    Files();
}
