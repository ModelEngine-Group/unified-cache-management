// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <unistd.h>
#include "stubs/view_adaptor.h"
#include "test_check.h"
#include "view/view_manager_impl.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

GlobalView Membership(NodeId id)
{
    GlobalView view;
    NodeEndpoint ep;
    ep.ip = "127.0.0.1";
    ep.port = 8001;
    view.nodeViews[id] = {id, Target::M900, 1, "source", NodeState::Up, {ep}};
    view.kvnsViews[42] = {id};
    return view;
}

struct Listener final : ViewListener {
    SnapshotRef seen;
    StatusCode reply{StatusCode::OK};
    Status NotifyViewUpdate(SnapshotRef snapshot) override
    {
        seen = std::move(snapshot);
        return {reply, {}};
    }
};

void TestListenersAndSnapshots()
{
    Listener first;
    Listener second;
    ViewManager manager;
    ViewConfig config{};
    config.mode = ViewMode::Static;
    config.staticView = Membership(11);
    REQUIRE(manager.Start().code == StatusCode::NOT_INITIALIZED);
    REQUIRE(manager.RegisterViewUpdateListener(first).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    config.virtualNodes = 1;
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.RegisterViewUpdateListener(first).ok());
    REQUIRE(manager.RegisterViewUpdateListener(second).ok());
    first.reply = StatusCode::IO_ERROR;
    REQUIRE(manager.Start().code == StatusCode::IO_ERROR);
    REQUIRE(first.seen && !second.seen);
    first.reply = StatusCode::OK;
    REQUIRE(manager.Start().ok());
    REQUIRE(first.seen && first.seen == second.seen);
    REQUIRE(manager.Start().code == StatusCode::RESOURCE_BUSY);
    REQUIRE(manager.Init(config).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(manager.RegisterViewUpdateListener(first).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(manager.Stop().ok());

    ResolvedKey key{};
    std::vector<NodeId> out;
    const auto old = first.seen;
    REQUIRE(old->RouteKeys(42, {&key, 1}, out).ok() && out == std::vector<NodeId>{11});
    REQUIRE(old->SetNodeViewState(12, NodeState::Down).code == StatusCode::NOT_FOUND);
    REQUIRE(old->SetNodeViewState(11, NodeState::Down).ok());
    REQUIRE(old->view.nodeViews.at(11).state == NodeState::Down);
    Snapshot next{};
    next.view = Membership(12);
    REQUIRE(next.RouteKeys(42, {&key, 1}, out).code == StatusCode::NOT_INITIALIZED);
    SnapshotDiff delta;
    REQUIRE(next.Compare(*old, delta).ok());
    REQUIRE(delta.addViews.size() == 1 && delta.addViews[0].nodeId == 12);
    REQUIRE(delta.deleteNodeIds == std::vector<NodeId>{11});
    auto& endpoints = next.view.nodeViews.at(12).endpoints;
    auto secondAddress = endpoints.front();
    ++secondAddress.port;
    endpoints.push_back(secondAddress);
    Snapshot before{};
    before.view = next.view;
    std::reverse(endpoints.begin(), endpoints.end());
    REQUIRE(next.Compare(before, delta).ok());
    REQUIRE(delta.addViews.empty() && delta.updateViews.empty() && delta.deleteNodeIds.empty());
    endpoints[0].port += 2;
    REQUIRE(next.Compare(before, delta).ok());
    REQUIRE(delta.updateViews.size() == 1 && delta.updateViews[0].nodeId == 12);
}

void TestSourceVersions()
{
    ViewManager manager;
    ViewConfig config{};
    config.mode = ViewMode::Dynamic;
    config.virtualNodes = 4;
    config.refreshInterval = config.refreshTimeout = 1min;
    config.role = ViewRole::LocalSlaver;
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);

    // Reinitialization must open the new exchange even if the previous read failed.
    config.exchangeName = "../invalid";
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.Start().code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(manager.Stop().ok());
    config.exchangeName = "missing-view-" + std::to_string(getpid());
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.Start().code == StatusCode::NOT_FOUND);
    REQUIRE(manager.Stop().ok());
    config.exchangeName.reset();
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    config.role = ViewRole::RemoteSlaver;
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    config.role = ViewRole::Master;
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);

    ViewServer server{};
    server.config = {5, "origin", Target::M800, {{}}};
    config.sources = {server.config, server.config};
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    auto adaptor = std::make_unique<test::FakeViewAdaptor>();
    auto& source = *adaptor;
    server.adaptor = std::move(adaptor);
    source.next.epoch = 3;
    source.next.view = Membership(11);
    SourceView out{};
    auto fetch = [&] { return server.GetAllView(out, std::chrono::steady_clock::now() + 5s); };
    REQUIRE(server.GetAllView(out, TimePoint{}).code == StatusCode::TIMEOUT);
    REQUIRE(source.calls == 0);
    REQUIRE(fetch().ok());
    REQUIRE(source.calls == 1 && !source.previousEpoch);
    REQUIRE(out.id == 5 && out.epoch == 3 && out.view.nodeViews.at(11).nodeType == Target::M800);
    REQUIRE(out.view.nodeViews.at(11).viewServer == "origin");
    server.lastGood = out;
    source.next.view = Membership(12);
    REQUIRE(fetch().ok() && out.view.nodeViews.count(11));
    REQUIRE(source.previousEpoch == 3 && source.lastIp == "127.0.0.1");
    source.next.epoch = 2;
    REQUIRE(fetch().code == StatusCode::INVALID_ARGUMENT);
    source.next.epoch = 4;
    source.next.view.kvnsViews[42] = {99};
    REQUIRE(fetch().code == StatusCode::INVALID_ARGUMENT);
    source.next.view = Membership(12);
    REQUIRE(fetch().ok() && out.epoch == 4 && out.view.nodeViews.count(12));
}

void TestRefreshByNode()
{
    struct Visits final : ViewAdaptor {
        std::vector<std::uint16_t> ports;
        Status GetAllView(const NodeEndpoint& ep, std::optional<std::uint64_t>,
                          SourceView&) override
        {
            ports.push_back(ep.port);
            return {StatusCode::IO_ERROR, {}};
        }
    };
    ViewServer server{};
    server.config = {5, "origin", Target::M900, {{}}};
    server.lastGood = SourceView{5, 1, Membership(11)};
    auto& view = server.lastGood->view;
    auto& endpoints = view.nodeViews.at(11).endpoints;
    auto extra = endpoints.front();
    extra.port = 8002;
    endpoints.push_back(extra);
    extra.port = 8003;
    endpoints.push_back(extra);
    view.nodeViews[12] = Membership(12).nodeViews.at(12);
    view.nodeViews.at(12).endpoints.front().port = 9001;
    view.kvnsViews.at(42).push_back(12);
    auto visits = std::make_unique<Visits>();
    auto& ports = visits->ports;
    server.adaptor = std::move(visits);
    // Either Node can be chosen first, but its endpoints must stay together.
    SourceView out{};
    for (int i = 0; i < 32; ++i) {
        ports.clear();
        REQUIRE(server.GetAllView(out, std::chrono::steady_clock::now() + 5s).code ==
                StatusCode::IO_ERROR);
        REQUIRE(ports.size() == 4);
        REQUIRE(ports.front() == 9001 || ports.back() == 9001);
        std::sort(ports.begin(), ports.end());
        REQUIRE((ports == std::vector<std::uint16_t>{8001, 8002, 8003, 9001}));
    }
}

void TestLocalEpoch()
{
    Listener observer;
    ViewManagerImpl reader(std::make_unique<LocalViewExchange>());
    reader.config = {};
    reader.config.mode = ViewMode::Dynamic;
    reader.config.role = ViewRole::LocalSlaver;
    reader.config.virtualNodes = 4;
    reader.listeners.push_back(&observer);
    REQUIRE(reader.local->Publish({0, Membership(11)}).ok());
    REQUIRE(reader.Refresh().ok() && observer.seen && observer.seen->globalEpoch == 0);
    const auto first = observer.seen;
    REQUIRE(reader.Refresh().ok() && observer.seen == first);
    REQUIRE(reader.local->Publish({1, Membership(12)}).ok());
    REQUIRE(reader.Refresh().ok() && observer.seen != first);
    REQUIRE(observer.seen->globalEpoch == 1 && observer.seen->view.nodeViews.count(12));
}

void TestViewIO()
{
    SharedView shared{17, Membership(9)};
    const std::string attr = "one \"two\" three";
    shared.view.nodeViews.at(9).endpoints.at(0).attrs.emplace("x", attr);
    LocalViewExchange invalid("../invalid");
    REQUIRE(invalid.Publish(shared).code == StatusCode::INVALID_ARGUMENT);
    SharedView copy{};
    REQUIRE(invalid.Read(copy).code == StatusCode::INVALID_ARGUMENT);
    LocalViewExchange exchange;
    REQUIRE(exchange.Read(copy).code == StatusCode::NOT_FOUND);
    REQUIRE(exchange.Publish(shared).ok());
    REQUIRE(exchange.Read(copy).ok() && copy.globalEpoch == 17);
    REQUIRE(copy.view.nodeViews.at(9).endpoints.at(0).attrs.at("x") == attr);
    REQUIRE(exchange.Read(copy, 17).ok() && copy.globalEpoch == 17 && copy.view.nodeViews.empty());
    REQUIRE(exchange.Read(copy, 1).ok() && copy.globalEpoch == 17 && copy.view.nodeViews.count(9));

    char path[] = "/tmp/kvc-view-ut-XXXXXX";
    const int fd = mkstemp(path);
    REQUIRE(fd >= 0 && close(fd) == 0);
    REQUIRE(ImportView(path, copy).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(ExportView(path, shared).ok());
    copy = {};
    REQUIRE(ImportView(path, copy).ok() && copy.globalEpoch == shared.globalEpoch);
    REQUIRE(copy.view.kvnsViews == shared.view.kvnsViews);
    REQUIRE(copy.view.nodeViews.at(9).endpoints.at(0).attrs.at("x") == attr);
    REQUIRE(ImportView(path, copy, 17).ok() && copy.globalEpoch == 17 &&
            copy.view.nodeViews.empty());
    REQUIRE(ImportView(path, copy, 1).ok() && copy.globalEpoch == 17 &&
            copy.view.nodeViews.count(9));
    // Only a reader that already has this exact epoch may skip parsing the body.
    std::ofstream(path) << "KVC1 17 malformed\n";
    REQUIRE(ImportView(path, copy, 17).ok() && copy.globalEpoch == 17 &&
            copy.view.nodeViews.empty());
    REQUIRE(ImportView(path, copy, 16).code == StatusCode::INVALID_ARGUMENT);

    NodeEndpoint endpoint;
    SourceView source{};
    ASUViewAdaptor native;
    DPUViewAdaptor dpu;
    auto read = [&](ViewAdaptor& adaptor) { return adaptor.GetAllView(endpoint, {}, source); };
    REQUIRE(read(native).code == StatusCode::UNSUPPORTED);
    endpoint.attrs["view.file"] = path;
    std::ofstream(path) << "epoch 1\nepoch 2\nnode 7 host 88\nkvns a 7\n";
    REQUIRE(read(native).code == StatusCode::INVALID_ARGUMENT);
    std::ofstream(path) << "epoch 8\nnode 7 host 88\nkvns a 7 # namespace\n";
    REQUIRE(read(native).ok() && source.epoch == 8);
    REQUIRE(source.view.nodeViews.at(7).nodeType == Target::M900);
    REQUIRE(read(dpu).ok() && source.view.nodeViews.at(7).nodeType == Target::M800);
    REQUIRE(unlink(path) == 0);
    REQUIRE(read(native).code == StatusCode::NOT_FOUND);
}

void TestRefreshFailures()
{
    struct ThrowingListener final : ViewListener {
        Status NotifyViewUpdate(SnapshotRef) override
        {
            throw std::runtime_error("listener failed");
        }
    } failing;
    Listener observer;
    ViewManager manager;
    ViewConfig config{};
    config.mode = ViewMode::Static;
    config.virtualNodes = 4;
    config.staticView = Membership(11);
    config.staticView.kvnsViews.clear();
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.RegisterViewUpdateListener(observer).ok());
    REQUIRE(manager.Start().code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(!observer.seen);
    config.staticView.kvnsViews[42] = {11};
    auto& endpoints = config.staticView.nodeViews.at(11).endpoints;
    endpoints.push_back(endpoints.front());
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.RegisterViewUpdateListener(observer).ok());
    REQUIRE(manager.Start().code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(!observer.seen);
    endpoints.pop_back();
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.RegisterViewUpdateListener(failing).ok());
    REQUIRE(manager.RegisterViewUpdateListener(observer).ok());
    REQUIRE(manager.Start().code == StatusCode::INTERNAL_ERROR);
    REQUIRE(!observer.seen);
    REQUIRE(manager.Stop().ok());

    config.mode = ViewMode::Dynamic;
    config.role = ViewRole::Master;
    config.sources.push_back({5, "origin", Target::M800, {{}}});
    config.refreshTimeout = 1min;
    config.refreshInterval = 0min;
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    config.refreshInterval = 1min;
    config.refreshTimeout = -1min;
    REQUIRE(manager.Init(config).code == StatusCode::INVALID_ARGUMENT);
    config.refreshTimeout = 1min;
    // No configured view file or native protocol client is available.
    REQUIRE(manager.Init(config).ok());
    REQUIRE(manager.RegisterViewUpdateListener(observer).ok());
    REQUIRE(manager.Start().code == StatusCode::UNSUPPORTED);
    REQUIRE(!observer.seen);
    REQUIRE(manager.Stop().ok());

    ViewManagerImpl failingSource(nullptr);
    failingSource.config = config;
    failingSource.listeners.push_back(&observer);
    auto adaptor = std::make_unique<test::FakeViewAdaptor>();
    auto& first = *adaptor;
    first.throwOnRead = true;
    failingSource.viewServers.push_back({config.sources.front(), {}, std::move(adaptor)});
    auto healthy = std::make_unique<test::FakeViewAdaptor>();
    auto& second = *healthy;
    second.next = {6, 1, Membership(12)};
    SourceConfig other{6, "other", Target::M900, {{}}};
    failingSource.viewServers.push_back({other, {}, std::move(healthy)});

    // Initial publication requires both sources, but the second still gets its own attempt.
    REQUIRE(failingSource.Refresh().code == StatusCode::IO_ERROR);
    REQUIRE(!observer.seen && !failingSource.lastGlobalEpoch);
    const auto& saved = failingSource.viewServers[1].lastGood;
    REQUIRE(second.calls == 1 && saved && saved->epoch == 1);
    first.throwOnRead = false;
    first.next = {5, 2, Membership(11)};
    REQUIRE(failingSource.Refresh().ok());
    REQUIRE(second.previousEpoch == 1);
    REQUIRE(observer.seen && observer.seen->view.nodeViews.size() == 2);

    // On a later failure, merge the last known first source with the newer second source.
    const auto previous = observer.seen;
    first.throwOnRead = true;
    second.next = {6, 3, Membership(13)};
    REQUIRE(failingSource.Refresh().ok());
    const auto& retained = failingSource.viewServers[0].lastGood;
    REQUIRE(retained && retained->epoch == 2);
    REQUIRE(saved && saved->epoch == 3);
    REQUIRE(observer.seen->globalEpoch != previous->globalEpoch);
    REQUIRE(observer.seen->view.kvnsViews.at(42).size() == 2);
}

}  // namespace

int main()
{
    TestListenersAndSnapshots();
    TestSourceVersions();
    TestRefreshByNode();
    TestLocalEpoch();
    TestViewIO();
    TestRefreshFailures();
}
