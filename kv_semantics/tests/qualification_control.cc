// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include "key_resolver.h"
#include "kvclient/view_manager.h"
#include "runtime_test.h"

namespace {
using namespace test;
using namespace std::chrono_literals;
using kv::CacheKey;
using kv::StatusCode;
namespace fs = std::filesystem;
using Epoch = std::uint64_t;
const auto key = CacheKey::FromString("same-key");

struct Views {
    fs::path dir;
    Views()
    {
        auto path = (fs::temp_directory_path() / "kv-control-XXXXXX").string();
        REQUIRE(mkdtemp(path.data()));
        dir = path;
    }

    ~Views()
    {
        fs::remove("/dev/shm/kvclient-" + std::to_string(geteuid()) + "-" +
                   dir.filename().string());
        for (const auto* file : {"left", "right", "snapshot", "master.cfg"}) {
            fs::remove(dir / file);
        }
        fs::remove(dir);
    }

    void Replace(const char* name, const std::string& data) const
    {
        auto next = dir / "next";
        std::ofstream file(next);
        file << data;
        file.close();
        REQUIRE(file.good());
        fs::rename(next, dir / name);
    }

    kv::KvClientConfig Config() const
    {
        Replace("master.cfg",
                "provider.type=FAKE\nkeepalive.timeout.s=0\nmax.inflight.wqe=16\n"
                "qp.num=1\nadmin.qp=1\nwait_timeout_ms=5000\nsnapshot.capacity=2\n"
                "view.master.file=snapshot\nrefresh.interval.minute=1\nview.exchange.name=" +
                    dir.filename().string() +
                    "\n[CephMonitor]\nview.server.name=left\nview.file=left\n"
                    "[Native]\nview.server.name=right\nview.file=right\n");
        kv::KvClientConfig config;
        REQUIRE(kv::KvClientConfig::LoadFromFile((dir / "master.cfg").string(), config).ok());
        return config;
    }

    void Left(bool moved = false) const
    {
        Replace("left", std::string(moved ? "epoch 2\n" : "epoch 1\n") +
                            "node 7 192.0.2.7 8000\nnode 9 192.0.2.9 8000\n"
                            "kvns shared 7\nkvns route " +
                            (moved ? "9\n" : "7\n"));
    }

    void Right(bool changed = false) const
    {
        Replace("right", std::string(changed ? "epoch 2\nnode 7 192.0.2.17 9001\n"
                                             : "epoch 1\nnode 7 192.0.2.17 9000\n") +
                             "kvns shared 7\nkvns right 7\n" + (changed ? "kvns added 7\n" : ""));
    }
};

Epoch Query(kv::KvClient& sdk, const char* ns, bool hit, Epoch epoch = kv::kInvalidEpoch)
{
    kv::TaskId id;
    REQUIRE(sdk.QueryAsync(ns, {key}, id, {{}, epoch}).ok());
    const auto r = Wait(sdk, id);
    REQUIRE(r.queryResult && r.queryResult->exists == std::vector<std::uint8_t>({hit}));
    REQUIRE(r.queryResult->matchedKeyCount == unsigned(hit));
    return r.epoch;
}

void Missing(kv::KvClient& sdk, const char* ns, Epoch epoch = kv::kInvalidEpoch)
{
    kv::TaskId id;
    REQUIRE(sdk.QueryAsync(ns, {key}, id, {{}, epoch}).ok());
    const auto result = Wait(sdk, id, StatusCode::NOT_FOUND);
    if (epoch != kv::kInvalidEpoch) { REQUIRE(result.epoch == kv::kInvalidEpoch); }
}

void Data(kv::KvClient& sdk, const char* ns, Epoch epoch, std::uint64_t value, bool store)
{
    std::uint64_t bytes = store ? value : ~value;
    auto mr = Register(sdk, &bytes, sizeof(bytes));
    const auto slice = Slice(mr, key, 0, sizeof(bytes));
    kv::TaskId id;
    kv::IoContext ctx{{}, epoch};
    auto status =
        store ? sdk.StoreAsync(ns, {slice}, id, ctx) : sdk.LoadAsync(ns, {slice}, id, ctx);
    REQUIRE(status.ok());
    auto r = Wait(sdk, id);
    REQUIRE(r.epoch == epoch && r.entryStatus.size() == 1 && r.entryStatus.at(0).ok());
    REQUIRE(bytes == value);
    REQUIRE(sdk.UnregisterRegions({mr}).ok());
}

// Only the named exchange or the exported snapshot is available to these fresh processes.
void ReadFollowers(const fs::path& dir, Epoch epoch, bool added)
{
    kvclient::LocalViewExchange exchange(dir.filename().string());
    kvclient::SharedView published{};
    REQUIRE(exchange.Read(published).ok());
    REQUIRE(published.globalEpoch == epoch);
    const auto& view = published.view;
    // Both sources use NodeId 7. Their global IDs must stay distinct on the same ring.
    const auto& shared = view.kvnsViews.at(kv::HashNamespace("shared"));
    REQUIRE(shared.size() == 2 && shared[0] != shared[1]);
    const auto& owner = view.kvnsViews.at(kv::HashNamespace("right"));
    REQUIRE(owner.size() == 1);
    REQUIRE(std::count(shared.begin(), shared.end(), owner[0]) == 1);
    const auto& right = view.nodeViews.at(owner[0]);
    REQUIRE(right.nodeType == kvclient::Target::M900 && right.viewServer == "right");
    REQUIRE(right.endpoints.size() == 1 && right.endpoints[0].port == (added ? 9001 : 9000));
    const auto& left = view.nodeViews.at(shared[shared[0] == owner[0] ? 1 : 0]);
    REQUIRE(left.nodeType == kvclient::Target::M800 && left.viewServer == "left");

    for (bool local : {true, false}) {
        auto config = Config(0);
        config.attrs["role"] = local ? "Local-Slaver" : "Remote-Slaver";
        if (local) {
            config.attrs["view.exchange.name"] = dir.filename().string();
        } else {
            config.attrs["view.master.file"] = (dir / "snapshot").string();
        }
        auto sdk = kv::CreateKvClient();
        REQUIRE(sdk->Init(config).ok());
        REQUIRE(Query(*sdk, "route", false) == epoch);
        REQUIRE(Query(*sdk, "right", false) == epoch);
        if (added) {
            REQUIRE(Query(*sdk, "added", false) == epoch);
        } else {
            Missing(*sdk, "added");
        }
        Data(*sdk, "shared", epoch, 57, true);
        Data(*sdk, "shared", epoch, 57, false);
        REQUIRE(sdk->Shutdown().ok());
    }
}

void CheckFollowers(const Views& views, Epoch epoch, bool added)
{
    std::array<std::string, 5> args{"/proc/self/exe", "--read", views.dir.string(),
                                    std::to_string(epoch), added ? "1" : "0"};
    char* argv[]{args[0].data(), args[1].data(), args[2].data(),
                 args[3].data(), args[4].data(), nullptr};
    pid_t child;
    REQUIRE(posix_spawn(&child, argv[0], nullptr, nullptr, argv, environ) == 0);
    int status{};
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

Epoch NextEpoch(kv::KvClient& sdk, Epoch old)
{
    const auto deadline = std::chrono::steady_clock::now() + 85s;
    for (;;) {
        const auto current = Query(sdk, "right", true);
        if (current != old) { return current; }
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(250ms);
    }
}

void LiveRefresh(Client& c, Views& views, Epoch first)
{
    // One malformed source must not suppress an independent endpoint and namespace change.
    views.Replace("left", "epoch 2\nnode 7 192.0.2.7 8000\nkvns route 404\n");
    views.Right(true);
    const auto second = NextEpoch(c.sdk, first);
    REQUIRE(Query(c.sdk, "added", false) == second);
    REQUIRE(Query(c.sdk, "route", true) == second);
    Data(c.sdk, "route", first, 17, false);
    Data(c.sdk, "right", second, 23, false);
    Until([&] { return c.fake->Stats().connectionsDeleted == 1; });
    REQUIRE(c.fake->Stats().connectionsCreated == 4);
    CheckFollowers(views, second, true);
    std::cout << "Control: retained failed source and applied peer update" << std::endl;

    // Only the owner of route changes. Both nodes stay up so the cached epoch remains usable.
    views.Left(true);
    const auto third = NextEpoch(c.sdk, second);
    REQUIRE(third != first);
    REQUIRE(Query(c.sdk, "route", false) == third);
    const auto before = c.fake->Stats().commands;
    Missing(c.sdk, "route", first);
    REQUIRE(c.fake->Stats().commands == before);
    Data(c.sdk, "route", third, 91, true);
    Data(c.sdk, "route", second, 17, false);
    Data(c.sdk, "route", third, 91, false);
    REQUIRE(c.fake->Stats().connectionsCreated == 4);
    CheckFollowers(views, third, true);
    std::cout << "Control: restored source, changed owner and verified snapshot eviction"
              << std::endl;
}

void StandbyAndFailback()
{
    auto config = Config(1, "stable");
    config.attrs["qp.num"] = "1";
    config.attrs["max.inflight.wqe"] = "1";
    config.attrs["qp.max.inflight.io"] = "1";
    config.attrs["rdma.timeout.ms"] = "10000";
    config.attrs["reconnection.interval.s"] = "30";
    config.attrs["srcIpConfig"] = "192.0.2.41,0,master,0,1;192.0.2.42,0,slaver,0,1";
    Client c;
    // The first primary dial fails. One source pair and one QP make the active path unambiguous.
    c.fake->FailNextConnections(1);
    REQUIRE(c.sdk.Init(config).ok());
    REQUIRE(c.fake->Stats().connectionsCreated == 1);
    Data(c.sdk, "stable", 0, 52, true);
    REQUIRE(c.fake->InjectQPError({1, 0}).code == StatusCode::NOT_FOUND);

    // An accepted but not executed overwrite must fail once, with its only credit released.
    std::uint64_t update = 83;
    const auto mr = Register(c.sdk, &update, sizeof(update));
    c.fake->StallNextCommand();
    kv::TaskId id;
    REQUIRE(c.sdk.StoreAsync("stable", {Slice(mr, key, 0, sizeof(update))}, id).ok());
    Until([&] { return c.fake->Stats().commands == 2; });
    REQUIRE(!c.sdk.Check(id));
    REQUIRE(c.fake->InjectQPError({2, 0}).ok());
    const auto failed = Wait(c.sdk, id, StatusCode::PARTIAL_FAILED);
    REQUIRE(failed.entryStatus.size() == 1);
    REQUIRE(failed.entryStatus.front().code == StatusCode::CONNECTION_ERROR);
    REQUIRE(c.sdk.UnregisterRegions({mr}).ok());
    Until([&] { return c.fake->Stats().connectionsCreated == 2; });
    REQUIRE(c.fake->InjectQPError({2, 0}).code == StatusCode::NOT_FOUND);
    Data(c.sdk, "stable", 0, 52, false);
    Data(c.sdk, "stable", 0, update, true);
    Data(c.sdk, "stable", 0, update, false);
    REQUIRE(c.sdk.Shutdown().ok());
    const auto stats = c.fake->Stats();
    REQUIRE(stats.connectionsCreated == 2 && stats.connectionsDeleted == 2);
    REQUIRE(stats.commands == 5 && stats.qpErrors == 1);
    std::cout << "Control: standby promotion, outstanding write failure and failback verified"
              << std::endl;
}

void MergeAndPublish(bool live)
{
    Views views;
    auto config = views.Config();
    views.Left();
    Client c;
    REQUIRE(c.sdk.Init(config).code == StatusCode::NOT_FOUND);
    REQUIRE(!fs::exists(views.dir / "snapshot"));
    views.Right();
    REQUIRE(c.sdk.Init(config).ok());
    REQUIRE(c.fake->Stats().connectionsCreated == 3);
    auto first = Query(c.sdk, "shared", false);
    REQUIRE(first && first != kv::kInvalidEpoch);
    Missing(c.sdk, "added");
    Data(c.sdk, "route", first, 17, true);
    Data(c.sdk, "right", first, 23, true);
    CheckFollowers(views, first, false);
    std::cout << "Control: two sources and local/remote follower processes verified" << std::endl;
    if (live) { LiveRefresh(c, views, first); }
    REQUIRE(c.sdk.Shutdown().ok());
    const auto stats = c.fake->Stats();
    REQUIRE(stats.connectionsCreated == stats.connectionsDeleted);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc == 5 && std::string(argv[1]) == "--read") {
        ReadFollowers(argv[2], std::stoull(argv[3]), std::string(argv[4]) == "1");
        return 0;
    }
    REQUIRE(argc == 1 || (argc == 2 && std::string(argv[1]) == "--live"));
    StandbyAndFailback();
    MergeAndPublish(argc == 2);
}
