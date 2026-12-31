// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#include "connection/connection_manager_impl.h"
#include "key_resolver.h"
#include "kvclient/buffer_manager.h"
#include "kvclient/fake_provider.h"
#include "kvclient/router.h"
#include "kvclient/transport.h"
#include "stubs/view_adaptor.h"
#include "view/view_manager_impl.h"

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
using Clock = std::chrono::steady_clock;

template <typename Predicate>
void Eventually(Predicate done)
{
    const auto deadline = Clock::now() + 5s;
    while (!done()) {
        REQUIRE(Clock::now() < deadline);
        std::this_thread::sleep_for(2ms);
    }
}

GlobalView Membership(std::initializer_list<NodeId> members)
{
    GlobalView view;
    for (auto id : members) {
        auto& node = view.nodeViews[id];
        node.nodeId = id;
        node.state = NodeState::Up;
        NodeEndpoint ep{};
        ep.ip = "127.0.0.1";
        ep.port = static_cast<std::uint16_t>(2000 + id);
        node.endpoints.push_back(ep);
        view.kvnsViews[42].push_back(id);
    }
    return view;
}

SnapshotRef Candidate(GlobalEpoch epoch, GlobalView view)
{
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->globalEpoch = epoch;
    snapshot->view = std::move(view);
    REQUIRE(Router::Build(snapshot->view, 32, snapshot->router).ok());
    return snapshot;
}

void TestRoutingAndDiff()
{
    const auto first = Candidate(1, Membership({3, 7, 9}));
    const auto second = Candidate(2, Membership({9, 3, 7}));
    std::array<ResolvedKey, 12> keys{};
    for (std::size_t i = 0; i < keys.size(); ++i) { keys[i].back() = static_cast<std::byte>(i); }
    const Range<const ResolvedKey> input{keys.data(), keys.size()};
    // Independently computed CRC32 reference. Only the final key byte changes.
    const std::vector<NodeId> expected{7, 7, 9, 7, 7, 3, 7, 9, 7, 7, 7, 9};
    std::vector<NodeId> output;
    REQUIRE(first->RouteKeys(42, input, output).ok() && output == expected);
    REQUIRE(second->RouteKeys(42, input, output).ok() && output == expected);
    REQUIRE(first->RouteKeys(7, input, output).code == StatusCode::NOT_FOUND);
    REQUIRE(!first->RouteKeys(42, {nullptr, 1}, output).ok());
    auto nextView = Membership({3, 9, 11});
    nextView.nodeViews.at(9).endpoints[0].port++;
    auto next = Candidate(3, std::move(nextView));
    SnapshotDiff delta;
    REQUIRE(next->Compare(*first, delta).ok());
    REQUIRE(delta.addViews.size() == 1 && delta.addViews.front().nodeId == 11);
    REQUIRE(delta.deleteNodeIds.size() == 1 && delta.deleteNodeIds.front() == 7);
    REQUIRE(delta.updateViews.size() == 1 && delta.updateViews.front().nodeId == 9);
    REQUIRE(next->SetNodeViewState(3, NodeState::Down).ok());
    REQUIRE(next->view.nodeViews.at(3).state == NodeState::Down);
    REQUIRE(!next->SetNodeViewState(7, NodeState::Up).ok());

    auto invalid = Membership({3});
    invalid.kvnsViews.clear();
    Router bad;
    REQUIRE(Router::Build(invalid, 32, bad).code == StatusCode::INVALID_ARGUMENT);
    invalid.kvnsViews[7] = {13};
    REQUIRE(Router::Build(invalid, 32, bad).code == StatusCode::INVALID_ARGUMENT);
}

void TestConfiguredRouting()
{
    SharedView shared{1, Membership({9, 7, 3})};
    shared.view.kvnsViews[42].push_back(9);
    shared.view.kvnsViews[17] = {7};
    ViewManagerImpl manager(nullptr);
    manager.config = {};
    manager.config.virtualNodes = 32;
    auto& config = manager.config.routing;
    std::array<ResolvedKey, 12> keys{};
    for (std::size_t i = 0; i < keys.size(); ++i) { keys[i].back() = static_cast<std::byte>(i); }
    const Range<const ResolvedKey> input{keys.data(), keys.size()};
    std::vector<NodeId> output;
    SnapshotRef snapshot;
    auto check = [&](const std::vector<NodeId>& expected) {
        REQUIRE(manager.Build(shared, snapshot).ok());
        REQUIRE(snapshot->RouteKeys(42, input, output).ok() && output == expected);
        REQUIRE(snapshot->RouteKeys(17, input, output).ok());
        REQUIRE(output == std::vector<NodeId>(keys.size(), 7));
        REQUIRE(snapshot->RouteKeys(99, input, output).code == StatusCode::NOT_FOUND);
        REQUIRE(snapshot->RouteKeys(42, {nullptr, 0}, output).ok() && output.empty());
    };

    // Reference vectors use sorted, unique node IDs and the key followed by its KVNS.
    config.type = RouterType::Maglev;
    config.maglevTableSize = 18;  // Composite sizes fall back to the default prime.
    check({7, 9, 9, 9, 9, 9, 7, 9, 7, 7, 3, 7});
    config.maglevTableSize = 17;
    const std::vector<NodeId> maglev{9, 3, 9, 7, 3, 7, 9, 3, 9, 9, 7, 7};
    check(maglev);
    const auto first = snapshot;

    config.type = RouterType::ContiguousBlockAffinity;
    config.blockCount = 5;  // The last block has only two entries.
    check({7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 7, 7});
    config.fullSpreadType = RouterType::Maglev;
    check({9, 9, 9, 9, 9, 7, 7, 7, 7, 7, 7, 7});
    config.blockCount = 0;
    check(maglev);
    config.fullSpreadType = RouterType::BatchTopKAffinity;
    REQUIRE(manager.Build(shared, snapshot).code == StatusCode::INVALID_ARGUMENT);

    config.type = RouterType::BatchTopKAffinity;
    config.topK = 2;
    check({3, 3, 3, 3, 3, 3, 3, 3, 9, 9, 9, 9});
    config.topK = 0;
    check(std::vector<NodeId>(keys.size(), 9));
    config.topK = 9;
    check({9, 9, 9, 9, 9, 3, 3, 7, 3, 7, 9, 9});
    REQUIRE(first->RouteKeys(42, input, output).ok() && output == maglev);
}

struct Listener final : ViewListener {
    SnapshotRef seen;
    unsigned calls{};
    Status NotifyViewUpdate(SnapshotRef next) override
    {
        seen = std::move(next);
        ++calls;
        return Status::OK();
    }
};

struct TemporaryView {
    char path[40] = "/tmp/kvclient-control-XXXXXX";
    TemporaryView()
    {
        const int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        REQUIRE(close(fd) == 0);
    }
    ~TemporaryView() { unlink(path); }
};

void TestSharedViews()
{
    auto exchange = std::make_unique<LocalViewExchange>();
    auto& local = *exchange;
    SharedView shared{};
    REQUIRE(!local.Read(shared).ok());
    TemporaryView masterFile;
    ViewConfig config{};
    config.mode = ViewMode::Dynamic;
    config.role = ViewRole::Master;
    config.virtualNodes = 32;
    config.refreshTimeout = 1min;
    config.refreshInterval = 1min;
    config.masterFile = masterFile.path;
    // The sources intentionally reuse local NodeId 7 and share a KVNS.
    TemporaryView dpu, native;
    const auto kvns = kv::HashNamespace("shared");
    for (SourceId id : {8, 5}) {
        SourceConfig src{
            id, "source " + std::to_string(id), id == 5 ? Target::M800 : Target::M900, {{}}};
        const auto* path = id == 5 ? dpu.path : native.path;
        std::ofstream(path) << "epoch " << id + 1 << "\nnode 7 127.0.0.1 2007\nkvns shared 7\n";
        src.seeds.front().attrs["view.file"] = path;
        config.sources.push_back(std::move(src));
    }
    Listener a, b;
    // The injected exchange takes precedence and survives Stop/Init across role changes.
    config.exchangeName = "../ignored";
    ViewManager views(std::move(exchange));
    auto start = [&](const ViewConfig& cfg) {
        REQUIRE(views.Init(cfg).ok());
        REQUIRE(views.RegisterViewUpdateListener(a).ok());
        REQUIRE(views.RegisterViewUpdateListener(b).ok());
        REQUIRE(views.Start().ok());
        REQUIRE(a.seen && a.seen == b.seen);
        REQUIRE(views.Stop().ok());
    };
    start(config);
    const auto original = a.seen;
    REQUIRE(original->view.nodeViews.size() == 2);
    REQUIRE(original->view.kvnsViews.at(kvns).size() == 2);
    std::array<ResolvedKey, 8> keys{};
    for (std::size_t i = 0; i < keys.size(); ++i) { keys[i].back() = static_cast<std::byte>(i); }
    const Range<const ResolvedKey> input{keys.data(), keys.size()};
    std::vector<NodeId> expected;
    REQUIRE(original->RouteKeys(kvns, input, expected).ok() && expected.size() == keys.size());
    REQUIRE(local.Read(shared).ok() && shared.globalEpoch == original->globalEpoch);
    std::reverse(config.sources.begin(), config.sources.end());
    start(config);
    REQUIRE(a.seen->globalEpoch == original->globalEpoch);
    REQUIRE(a.seen->view.kvnsViews == original->view.kvnsViews);
    config.sources.clear();
    for (auto role : {ViewRole::LocalSlaver, ViewRole::RemoteSlaver}) {
        config.role = role;
        start(config);
        REQUIRE(a.seen->globalEpoch == original->globalEpoch);
        REQUIRE(a.seen != original);
        std::vector<NodeId> actual;
        REQUIRE(a.seen->RouteKeys(kvns, input, actual).ok() && actual == expected);
        REQUIRE(a.seen->view.kvnsViews == original->view.kvnsViews);
        for (const auto& entry : a.seen->view.nodeViews) {
            REQUIRE(entry.second.nodeId == entry.first);
            REQUIRE(entry.second.nodeType == original->view.nodeViews.at(entry.first).nodeType);
            REQUIRE(entry.second.endpoints.at(0).ip == "127.0.0.1");
            REQUIRE(entry.second.endpoints.at(0).port == 2007);
        }
    }
    REQUIRE(a.calls == 4 && b.calls == 4);
    std::ofstream(masterFile.path) << "KVC1 1 1";
    REQUIRE(!ImportView(masterFile.path, shared).ok());
    REQUIRE(shared.globalEpoch == original->globalEpoch);
}

void TestSourceRecovery()
{
    TemporaryView file;
    std::ofstream(file.path) << "epoch 4\nnode 7 10.0.0.1 4444\nkvns test 7\n";
    ViewManagerImpl manager(nullptr);
    manager.config = {};
    manager.config.mode = ViewMode::Dynamic;
    manager.config.role = ViewRole::Master;
    manager.config.refreshTimeout = 1min;
    manager.config.virtualNodes = 32;
    Listener observer;
    manager.listeners.push_back(&observer);
    SourceConfig disk{1, "a", Target::M800, {{}}};
    disk.seeds[0].attrs["view.file"] = file.path;
    manager.viewServers.push_back({disk, {}, std::make_unique<DPUViewAdaptor>()});
    SourceConfig live{2, "b", Target::M900, {{}}};
    auto adaptor = std::make_unique<test::FakeViewAdaptor>();
    auto& source = *adaptor;
    source.next.epoch = 1;
    source.next.view = Membership({8});
    manager.viewServers.push_back({live, {}, std::move(adaptor)});
    REQUIRE(manager.Refresh().ok());
    REQUIRE(source.calls == 1 && !source.previousEpoch);
    const auto saved = observer.seen;
    REQUIRE(manager.Refresh().ok() && observer.calls == 1);
    REQUIRE(source.previousEpoch == 1 && source.lastIp == "127.0.0.1");
    // A broken source retains its last known view while the other source advances.
    std::ofstream(file.path) << "epoch 5\nnode 9 10.0.0.1 4444\nkvns test 404\n";
    ++source.next.epoch;
    REQUIRE(manager.Refresh().ok() && observer.calls == 2);
    REQUIRE(observer.seen->globalEpoch != saved->globalEpoch);
    REQUIRE(observer.seen->view.kvnsViews == saved->view.kvnsViews);
    REQUIRE(manager.viewServers.front().lastGood->epoch == 4);
    std::ofstream(file.path) << "epoch 5\nnode 9 10.0.0.1 4444\nkvns test 9\n";
    REQUIRE(manager.Refresh().ok() && observer.calls == 3);
    REQUIRE(source.previousEpoch == 2 && source.lastIp == "127.0.0.1");
    REQUIRE(observer.seen->view.kvnsViews != saved->view.kvnsViews);
    REQUIRE(manager.viewServers.front().lastGood->epoch == 5);
}

void TestSelection()
{
    auto c = std::make_shared<Connection>();
    c->state = ConnectionState::Active;
    c->spec.id = 1;
    c->spec.node = 7;
    c->spec.target = Target::M900;
    c->spec.source.role = SourceRole::Primary;
    c->negotiation.mtuBytes = 4096;
    c->negotiation.maxIo[Command::Load] = 16;
    c->negotiation.maxIo[Command::Exist] = 64;
    c->qpHandlers = {
        {0, true,  ChannelState::Active, 8, 8, 0, {}},
        {1, false, ChannelState::Active, 8, 3, 0, {}},
        {2, false, ChannelState::Active, 8, 5, 0, {}}
    };
    ConnectionGroup group{7, Target::M900, {c}};
    const PathRequest load{7, Command::Load, {}};
    ConnectionSelection visit;
    REQUIRE(group.SelectConnection(load, visit));
    std::size_t ioLimit{}, mtuBytes{};
    REQUIRE(c->SelectQP(visit, load, 8, ioLimit, mtuBytes));
    REQUIRE(c->nextQp == 0 && ioLimit == 5 && mtuBytes == 4096);  // Fallback to QP 2.
    REQUIRE(c->SelectQP(visit, load, 3, ioLimit, mtuBytes));
    REQUIRE(c->nextQp == 2 && ioLimit == 3);  // Round-robin to QP 1.
    REQUIRE(c->SelectQP(visit, load, 3, ioLimit, mtuBytes));
    REQUIRE(c->nextQp == 0 && ioLimit == 5);
    // A disk limit of 2 must not turn QP 1's three credits into a match for 16.
    c->negotiation.maxIo[Command::Load] = 2;
    REQUIRE(c->SelectQP(visit, load, 16, ioLimit, mtuBytes));
    REQUIRE(c->nextQp == 0 && ioLimit == 2);
    bool signaled{};
    REQUIRE(c->qpHandlers[0].ConsumeInflightIO(8, signaled).ok());
    REQUIRE(!group.HasAvailableConnection({7, Command::Exist, {}}));
    REQUIRE(!group.HasAvailableConnection({
        7, Command::KeepAlive, PathId{1, 1}
    }));
    REQUIRE(group.HasAvailableConnection(load));
    REQUIRE(c->qpHandlers[0].ReleaseInflightIO(8).ok());
    REQUIRE(group.HasAvailableConnection({
        7, Command::KeepAlive, PathId{1, 1}
    }));
    REQUIRE(!group.HasAvailableConnection({
        7, Command::KeepAlive, PathId{2, 1}
    }));
    c->qpHandlers[1].channelState = ChannelState::Draining;
    REQUIRE(!c->NeedReconnect());  // A second data QP is still available.
    c->qpHandlers[2].channelState = ChannelState::Failed;
    REQUIRE(!group.HasAvailableConnection(load));
    REQUIRE(c->NeedReconnect());  // The admin QP cannot take over data traffic.
    c->qpHandlers[1].channelState = ChannelState::Active;
    c->qpHandlers[0].channelState = ChannelState::Failed;
    REQUIRE(c->NeedReconnect());  // Nor can a data QP take over admin traffic.
}

// Deterministically interleave an event between provider creation and handler installation.
void TestEarlyFault(FakeProvider& provider, Transport& transport, const ConnectionOptions& config)
{
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config = config;
    auto pending = std::make_shared<Connection>();
    pending->spec = {77, 7, Target::M800, {}, {}};
    pending->state = ConnectionState::Connecting;
    cm.nodeByConnection.emplace(77, 7);
    cm.connGroups.emplace(7, ConnectionGroup{7, Target::M800, {pending}});
    cm.MarkDraining({77, 0});
    cm.RunConnectionTask({7, pending, 0, {}});
    REQUIRE(pending->qpHandlers.size() == 1);
    REQUIRE(pending->qpHandlers[0].channelState == ChannelState::Draining);
    REQUIRE(pending->NeedReconnect());
    REQUIRE(provider.DeleteConnection(77).ok());
}

void TestSpareBackoff(FakeProvider& provider, Transport& transport, const ConnectionOptions& config)
{
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config = config;
    auto primary = std::make_shared<Connection>();
    primary->spec = {11, 7, Target::M800, config.sources[0], {}};
    primary->state = ConnectionState::Connecting;
    auto other = std::make_shared<Connection>();
    other->spec = {12, 7, Target::M800, config.sources[1], {}};
    other->spec.destination.port = 9999;  // Same Node, wrong destination.
    other->state = ConnectionState::Standby;
    auto spare = std::make_shared<Connection>();
    spare->spec = {13, 7, Target::M800, config.sources[1], {}};
    spare->state = ConnectionState::Standby;
    cm.connGroups.emplace(7, ConnectionGroup{
                                 7, Target::M800, {primary, other, spare}
    });
    provider.FailNextConnections(2);
    cm.RunConnectionTask({7, primary, 0, {}});
    REQUIRE(cm.connectionQueue.size() == 1 && cm.reconnectionQueue.empty());
    REQUIRE(cm.connectionQueue.front().target == spare);
    auto task = std::move(cm.connectionQueue.front());
    cm.connectionQueue.pop_front();
    auto before = Clock::now();
    cm.RunConnectionTask(std::move(task));
    REQUIRE(cm.connectionQueue.empty() && cm.reconnectionQueue.size() == 1);
    REQUIRE(cm.reconnectionQueue.front().target == primary);
    REQUIRE(cm.reconnectionQueue.front().due >= before + config.reconnectDelays.front());
    REQUIRE(other->state == ConnectionState::Standby);
}

void TestStandby()
{
    FakeProvider provider;
    BufferManager buffers;
    IoLimits limits{};
    limits.sgesPerGroup = 32;
    limits.maxInflightWqe = 32;
    ConnectionOptions options{};
    options.dataQps = 1;
    options.keepAliveTimeout = 0ms;
    options.maxInflightIo = 8;
    options.reconnectDelays = {2s};
    options.sources = {
        {{}, SourceRole::Primary, 0},
        {{}, SourceRole::Standby, 0}
    };
    REQUIRE(buffers.Init(limits, provider).ok());
    REQUIRE(provider.Init(limits, options, buffers.Layout()).ok());
    Transport transport;
    ConnectionManager cm(transport);
    REQUIRE(!cm.Start(options, provider).ok());  // Duplicate source identity.
    options.sources[0].endpoint.ip = "10.0.0.1";
    options.sources[1].endpoint.ip = "10.0.0.2";
    REQUIRE(cm.Start(options, provider).ok());
    const PathRequest load{7, Command::Load, {}};
    const PathId promoted{2, 0};
    const auto first = Candidate(1, Membership({7}));
    provider.FailNextConnections(1);
    REQUIRE(cm.NotifyViewUpdate(first).ok());
    ChannelState state{};
    Eventually(
        [&] { return cm.GetQPState(promoted, state).ok() && state == ChannelState::Active; });
    REQUIRE(provider.Stats().connectionsCreated == 1);
    bool signaled{};
    REQUIRE(cm.ConsumeQPInflight(promoted, 8, signaled).ok());
    REQUIRE(!cm.HasAvailableConnection(load));  // Flow control never promotes a spare.
    REQUIRE(cm.ReleaseQPInflight(promoted, 8).ok());
    auto extended = first->view;
    auto endpoint = extended.nodeViews.at(7).endpoints.front();
    ++endpoint.port;
    extended.nodeViews.at(7).endpoints.push_back(endpoint);
    REQUIRE(cm.NotifyViewUpdate(Candidate(2, extended)).ok());
    Eventually([&] { return provider.Stats().connectionsCreated >= 2; });
    REQUIRE(cm.NotifyViewUpdate(Candidate(3, first->view)).ok());
    SnapshotRef latest;
    Eventually([&] { return cm.GetSnapshot(3, latest).ok(); });
    ConnectionSelection visit;
    REQUIRE(cm.SelectConnection(load, visit));
    REQUIRE(provider.InjectQPError(promoted).ok());
    Eventually(
        [&] { return cm.GetQPState(promoted, state).ok() && state == ChannelState::Draining; });
    REQUIRE(!cm.HasAvailableConnection(load));
    std::size_t ioLimit{}, mtuBytes{};
    REQUIRE(cm.SelectQP(visit, load, 3, ioLimit, mtuBytes));
    REQUIRE(cm.ConsumeQPInflight(promoted, 3, signaled).ok());
    visit = {};
    REQUIRE(cm.ReleaseQPInflight(promoted, 3).ok());
    // Once all QPs on B fail and drain, the former primary A is eligible as a spare.
    Eventually([&] { return cm.GetQPState({1, 0}, state).ok() && state == ChannelState::Active; });
    REQUIRE(!cm.GetQPState(promoted, state).ok());
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, latest).ok() && latest->globalEpoch == 3);
    REQUIRE(cm.Stop().ok());
    const auto stats = provider.Stats();
    REQUIRE(stats.connectionsCreated == 3 && stats.connectionsDeleted == 3);
    TestSpareBackoff(provider, transport, options);
    REQUIRE(provider.Shutdown().ok());
    REQUIRE(buffers.Shutdown().ok());
}

void TestConnectionLifecycle()
{
    FakeProvider provider;
    BufferManager buffers;
    IoLimits limits{};
    limits.sgesPerGroup = 32;
    limits.maxInflightWqe = 32;
    ConnectionOptions options{};
    options.dataQps = 1;
    options.keepAliveTimeout = 0ms;
    options.snapshotCapacity = 2;
    options.maxInflightIo = 8;
    options.reconnectDelays = {2s};
    REQUIRE(buffers.Init(limits, provider).ok());
    REQUIRE(provider.Init(limits, options, buffers.Layout()).ok());
    Transport transport;
    ConnectionManager cm(transport);
    REQUIRE(cm.Start(options, provider).ok());
    const auto first = Candidate(1, Membership({7}));
    const PathRequest load{7, Command::Load, {}};
    const PathId initial{1, 0};
    provider.FailNextConnections(1);
    const auto before = Clock::now();
    REQUIRE(cm.NotifyViewUpdate(first).ok());
    SnapshotRef latest;
    Eventually([&] { return cm.GetSnapshot(kv::kInvalidEpoch, latest).ok() && latest == first; });
    REQUIRE(Clock::now() - before >= 1s);  // Publish after the window, independently of retry.
    Eventually([&] { return cm.HasAvailableConnection(load); });

    bool signal{};
    std::size_t ioLimit{}, mtuBytes{};
    for (int command = 1; command <= 256; ++command) {
        ConnectionSelection selected;
        REQUIRE(cm.SelectConnection(load, selected));
        REQUIRE(cm.SelectQP(selected, load, 16, ioLimit, mtuBytes));
        REQUIRE(ioLimit == 8 && mtuBytes == 4096);
        REQUIRE(cm.ConsumeQPInflight(initial, 8, signal).ok() && signal == (command % 128 == 0));
        REQUIRE(!cm.HasAvailableConnection(load));
        REQUIRE(cm.ReleaseQPInflight(initial, 8).ok());
        REQUIRE(!cm.ReleaseQPInflight(initial, 8).ok());
    }
    // A pending selection pins its original QP even if the fault precedes encoding.
    ConnectionSelection selected;
    REQUIRE(cm.SelectConnection(load, selected));
    REQUIRE(provider.InjectQPError(initial).ok());
    ChannelState state{};
    Eventually(
        [&] { return cm.GetQPState(initial, state).ok() && state == ChannelState::Draining; });
    REQUIRE(!cm.HasAvailableConnection(load));
    REQUIRE(cm.UpdateQPState(initial, ChannelState::Draining).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(cm.SelectQP(selected, load, 16, ioLimit, mtuBytes));
    REQUIRE(cm.ConsumeQPInflight(initial, 3, signal).ok());
    selected = {};
    NodeId node{};
    REQUIRE(cm.GetNodeId(initial.connId, node).ok() && node == 7);
    REQUIRE(cm.ReleaseQPInflight(initial, 3).ok());
    Eventually([&] { return cm.HasAvailableConnection(load); });
    REQUIRE(!cm.GetNodeId(initial.connId, node).ok());

    const PathId recovered{2, 0};
    REQUIRE(cm.SelectConnection(load, selected));
    auto update = Membership({7});
    update.nodeViews.at(7).endpoints[0].port++;
    REQUIRE(cm.NotifyViewUpdate(Candidate(2, update)).ok());
    Eventually([&] { return cm.GetSnapshot(2, latest).ok(); });
    REQUIRE(cm.GetSnapshot(1, latest).ok() && latest == first);
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, latest).ok() && latest->globalEpoch == 2);
    REQUIRE(cm.SelectQP(selected, load, 16, ioLimit, mtuBytes));
    REQUIRE(cm.ConsumeQPInflight(recovered, 2, signal).ok());
    selected = {};
    REQUIRE(cm.NotifyViewUpdate(Candidate(3, Membership({9}))).ok());
    Eventually([&] { return cm.GetSnapshot(3, latest).ok(); });
    REQUIRE(!cm.HasAvailableConnection(load));
    REQUIRE(cm.GetNodeId(recovered.connId, node).ok() && node == 7);
    REQUIRE(cm.ReleaseQPInflight(recovered, 2).ok());
    REQUIRE(!cm.GetSnapshot(1, latest).ok());
    REQUIRE(cm.GetSnapshot(2, latest).ok());
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, latest).ok() && latest->globalEpoch == 3);
    REQUIRE(first->view.nodeViews.count(7) == 1);
    // Eviction blocks new lookups by epoch. An existing SnapshotRef keeps its own ring.
    ResolvedKey key{};
    std::vector<NodeId> routed;
    REQUIRE(first->RouteKeys(42, {&key, 1}, routed).ok() && routed == std::vector<NodeId>{7});
    REQUIRE(latest->RouteKeys(42, {&key, 1}, routed).ok() && routed == std::vector<NodeId>{9});
    Eventually([&] { return !cm.GetNodeId(recovered.connId, node).ok(); });
    cm.Quiesce();
    REQUIRE(cm.Stop().ok());
    auto stats = provider.Stats();
    REQUIRE(stats.connectionsCreated == 4 && stats.connectionsDeleted == stats.connectionsCreated);
    TestEarlyFault(provider, transport, options);
    REQUIRE(provider.Shutdown().ok());
    REQUIRE(buffers.Shutdown().ok());
}

}  // namespace

int main()
{
    TestRoutingAndDiff();
    TestConfiguredRouting();
    TestSharedViews();
    TestSourceRecovery();
    TestSelection();
    TestStandby();
    TestConnectionLifecycle();
    return 0;
}
