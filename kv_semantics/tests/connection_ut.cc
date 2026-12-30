// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <atomic>
#include <future>
#include <stdexcept>
#include "connection/connection_manager_impl.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "test_check.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

struct Negotiator final : test::Provider {
    NegotiatedPath next{
        2, 4096, {{Command::Load, 16}, {Command::Exist, 16}}
    };
    std::atomic<ConnectionId> id{};
    std::atomic<unsigned> closes{};
    std::shared_ptr<std::atomic<bool>> drained;

    std::shared_ptr<const std::atomic<bool>> DrainFlag(PathId id) override
    {
        return id.qpId == 0 ? drained : nullptr;
    }

    Status CreateConnection(const ConnectionSpec& spec, NegotiatedPath& out) override
    {
        id = spec.id;
        out = next;
        return Status::OK();
    }

    Status DeleteConnection(ConnectionId old) override
    {
        REQUIRE(old == id);
        ++closes;
        return Status::OK();
    }
};

SnapshotRef Candidate(GlobalEpoch epoch)
{
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->globalEpoch = epoch;
    snapshot->view.nodeViews[11] = {11, Target::M900, 1, {}, NodeState::Up, {{}}};
    return snapshot;
}

void WaitPublished(ConnectionManager& cm, GlobalEpoch epoch)
{
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    SnapshotRef snapshot;
    while (!cm.GetSnapshot(epoch, snapshot).ok()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}

void TestBackgroundPublication()
{
    struct Delayed final : test::Provider {
        std::promise<void> entered;
        std::promise<void> resume;

        Status CreateConnection(const ConnectionSpec& spec, NegotiatedPath& out) override
        {
            if (spec.destination.port == 8002) {
                entered.set_value();
                resume.get_future().wait();
            }
            out.qpCount = 1;
            out.mtuBytes = 4096;
            return Status::OK();
        }
        Status DeleteConnection(ConnectionId) override { return Status::OK(); }
    } provider;
    Transport transport;
    ConnectionManager cm(transport);
    ConnectionOptions options;
    options.keepAliveTimeout = 0ms;
    REQUIRE(cm.Start(options, provider).ok());
    const auto first = Candidate(1);
    const auto second = Candidate(2);
    second->view.nodeViews.at(11).endpoints.front().port = 8002;
    REQUIRE(cm.NotifyViewUpdate(first).ok());
    WaitPublished(cm, 1);
    SnapshotRef found;
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, found).ok() && found == first);
    REQUIRE(cm.NotifyViewUpdate(second).ok());
    REQUIRE(provider.entered.get_future().wait_for(5s) == std::future_status::ready);
    // A slow dial cannot hold up notification, a subsequent candidate, or an old-epoch read.
    auto third = Candidate(3);
    third->view = second->view;
    REQUIRE(cm.NotifyViewUpdate(third).ok());
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, found).ok() && found == first);
    REQUIRE(cm.GetSnapshot(2, found).code == StatusCode::NOT_FOUND && !found);
    provider.resume.set_value();
    WaitPublished(cm, 3);
    REQUIRE(cm.GetSnapshot(2, found).ok() && found == second);
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, found).ok() && found == third);
    REQUIRE(cm.Stop().ok());

    // Even the latest-epoch lookup must return before the first publication or Stop.
    Delayed blocked;
    REQUIRE(cm.Start(options, blocked).ok());
    REQUIRE(cm.NotifyViewUpdate(second).ok());
    REQUIRE(blocked.entered.get_future().wait_for(5s) == std::future_status::ready);
    REQUIRE(cm.NotifyViewUpdate(third).ok());
    auto reader =
        std::async(std::launch::async, [&] { return cm.GetSnapshot(kv::kInvalidEpoch, found); });
    REQUIRE(reader.wait_for(500ms) == std::future_status::ready);
    REQUIRE(reader.get().code == StatusCode::NOT_FOUND && !found);
    REQUIRE(cm.GetSnapshot(2, found).code == StatusCode::NOT_FOUND && !found);
    auto stop = std::async(std::launch::async, [&] { return cm.Stop(); });
    blocked.resume.set_value();
    REQUIRE(stop.get().ok());
    REQUIRE(cm.Start(options, provider).ok());
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, found).code == StatusCode::NOT_FOUND);
    REQUIRE(cm.Stop().ok());
}

void TestOptionsAndVersions()
{
    Negotiator provider, other;
    Transport transport;
    ConnectionManager cm(transport);
    REQUIRE(cm.NotifyViewUpdate({}).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(cm.NotifyViewUpdate(Candidate(1)).code == StatusCode::NOT_INITIALIZED);
    ConnectionOptions options;
    options.adminQp = true;
    options.dataQps = 256;
    REQUIRE(cm.Start(options, provider).code == StatusCode::INVALID_ARGUMENT);
    options.dataQps = 1;
    options.keepAliveInterval = 0ms;
    REQUIRE(cm.Start(options, provider).code == StatusCode::INVALID_ARGUMENT);
    options.keepAliveTimeout = 0ms;
    options.sources = {
        {{}, SourceRole::Standby, 0}
    };
    REQUIRE(cm.Start(options, provider).code == StatusCode::INVALID_ARGUMENT);
    options.sources.clear();
    options.reconnectDelays = {-1s};
    REQUIRE(cm.Start(options, provider).code == StatusCode::INVALID_ARGUMENT);
    options.reconnectDelays.clear();
    options.snapshotCapacity = 2;
    REQUIRE(cm.Start(options, provider).ok());
    REQUIRE(cm.Start(options, other).code == StatusCode::RESOURCE_BUSY);
    const auto first = Candidate(1);
    REQUIRE(cm.NotifyViewUpdate(first).ok());
    REQUIRE(cm.NotifyViewUpdate(Candidate(1)).ok());
    REQUIRE(cm.NotifyViewUpdate(Candidate(2)).ok());
    WaitPublished(cm, 2);
    SnapshotRef found;
    REQUIRE(cm.GetSnapshot(1, found).ok() && found == first);
    // Reading epoch 1 made it more recent than epoch 2.
    REQUIRE(cm.NotifyViewUpdate(Candidate(3)).ok());
    WaitPublished(cm, 3);
    REQUIRE(cm.GetSnapshot(2, found).code == StatusCode::NOT_FOUND && !found);
    REQUIRE(cm.GetSnapshot(1, found).ok() && found == first);
    REQUIRE(cm.GetSnapshot(kv::kInvalidEpoch, found).ok() && found->globalEpoch == 3);
    cm.Quiesce();
    REQUIRE(cm.Stop().ok() && cm.Stop().ok() && provider.closes == 1);
    REQUIRE(cm.GetSnapshot(3, found).code == StatusCode::NOT_FOUND);
    REQUIRE(!other.id && !other.closes);
    REQUIRE(cm.Start(options, other).ok());
    REQUIRE(cm.NotifyViewUpdate(Candidate(4)).ok());
    WaitPublished(cm, 4);
    REQUIRE(cm.Stop().ok() && other.closes == 1 && provider.closes == 1);
}

void TestEqualCreditSelection()
{
    auto a = std::make_shared<Connection>();
    a->state = ConnectionState::Active;
    a->spec = {1, 11, Target::M800, {}, {}};
    a->negotiation = {1, 4096, {{Command::Load, 16}}};
    a->qpHandlers.push_back({0, false, ChannelState::Active, 256, 256, 0, {}});
    auto b = std::make_shared<Connection>(*a);
    b->spec.id = 2;
    auto spare = std::make_shared<Connection>();
    spare->state = ConnectionState::Standby;
    spare->spec.source.role = SourceRole::Standby;
    auto failed = std::make_shared<Connection>();
    failed->state = ConnectionState::Failed;
    ConnectionGroup group{
        11, Target::M800, {a, b, spare, failed}
    };
    ConnectionSelection visit;
    const PathRequest load{11, Command::Load, {}};
    std::size_t limit{}, mtu{}, first{};
    // A start over all four entries gives A 75% of equal-credit visits.
    constexpr std::size_t trials = 10000;
    for (std::size_t i = 0; i < trials; ++i) {
        REQUIRE(group.SelectConnection(load, visit));
        if (a->SelectQP(visit, load, 16, limit, mtu)) {
            ++first;
        } else {
            REQUIRE(b->SelectQP(visit, load, 16, limit, mtu));
        }
    }
    REQUIRE(first > trials * 4 / 10 && first < trials * 6 / 10);

    const PathRequest probe{
        11, Command::KeepAlive, PathId{2, 0}
    };
    REQUIRE(group.SelectConnection(probe, visit));
    REQUIRE(b->SelectQP(visit, probe, 1, limit, mtu));
    a->state = b->state = ConnectionState::Failed;
    REQUIRE(!group.SelectConnection(load, visit));
}

void TestSeparateAdminCredit()
{
    auto a = std::make_shared<Connection>();
    a->state = ConnectionState::Active;
    a->spec = {1, 11, Target::M900, {}, {}};
    a->negotiation = {
        2, 4096, {{Command::Load, 16}, {Command::Exist, 16}}
    };
    a->qpHandlers = {
        {0, true,  ChannelState::Active, 256, 256, 0, {}},
        {1, false, ChannelState::Active, 256, 1,   0, {}}
    };
    auto b = std::make_shared<Connection>(*a);
    b->spec.id = 2;
    b->qpHandlers[0].availableInflightIO = 1;
    b->qpHandlers[1].availableInflightIO = 128;
    ConnectionGroup group{
        11, Target::M900, {a, b}
    };
    ConnectionSelection visit;
    const PathRequest load{11, Command::Load, {}};
    const PathRequest exist{11, Command::Exist, {}};
    std::size_t limit{}, mtu{};
    // A has more management credit, B can serve the full data batch.
    REQUIRE(a->GetAvailableInflight() == 1 && b->GetAvailableInflight() == 128);
    REQUIRE(group.SelectConnection(load, visit));
    REQUIRE(b->SelectQP(visit, load, 16, limit, mtu) && limit == 16);
    REQUIRE(group.SelectConnection(exist, visit));
    REQUIRE(a->SelectQP(visit, exist, 16, limit, mtu) && limit == 16);
    // Neither kind of request can borrow from the other when its own budget runs out.
    a->qpHandlers[1].availableInflightIO = b->qpHandlers[1].availableInflightIO = 0;
    REQUIRE(!group.HasAvailableConnection() && !group.HasAvailableConnection(load));
    REQUIRE(!group.SelectConnection(load, visit));
    REQUIRE(group.SelectConnection(exist, visit));
    REQUIRE(a->SelectQP(visit, exist, 16, limit, mtu) && limit == 16);
    a->qpHandlers[0].availableInflightIO = b->qpHandlers[0].availableInflightIO = 0;
    b->qpHandlers[1].availableInflightIO = 128;
    REQUIRE(!group.HasAvailableConnection(exist) && !group.SelectConnection(exist, visit));
    REQUIRE(group.SelectConnection(load, visit));
    REQUIRE(b->SelectQP(visit, load, 16, limit, mtu) && limit == 16);
    visit = {};
    // Two Active data QPs contribute jointly. Draining removes only that QP's share.
    a->qpHandlers[1].availableInflightIO = 80;
    a->negotiation.qpCount = 3;
    a->qpHandlers.push_back({2, false, ChannelState::Active, 256, 64, 0, {}});
    REQUIRE(a->GetAvailableInflight() == 144 && group.SelectConnection(load, visit));
    REQUIRE(a->SelectQP(visit, load, 16, limit, mtu));
    a->qpHandlers.back().channelState = ChannelState::Draining;
    REQUIRE(a->GetAvailableInflight() == 80 && group.SelectConnection(load, visit));
    REQUIRE(b->SelectQP(visit, load, 16, limit, mtu));
}

void TestCapturedPathAndAdminIsolation()
{
    Negotiator provider;
    Transport transport;
    ConnectionManager cm(transport);
    ConnectionOptions options;
    options.adminQp = true;
    // Request two data queues and one admin queue. The peer establishes only two in total.
    options.dataQps = 2;
    options.maxInflightIo = 3;
    options.keepAliveTimeout = 0ms;
    REQUIRE(cm.Start(options, provider).ok());
    REQUIRE(cm.NotifyViewUpdate(Candidate(1)).ok());
    WaitPublished(cm, 1);
    const PathRequest load{11, Command::Load, {}};
    const PathRequest exist{11, Command::Exist, {}};
    const PathId admin{provider.id, 0};
    const PathId data{provider.id, 1};
    NodeId node{};
    REQUIRE(cm.GetNodeId(data.connId, node).ok() && node == 11);
    ChannelState state{};
    REQUIRE(cm.GetQPState({data.connId, 2}, state).code == StatusCode::NOT_FOUND);
    bool signaled{};
    // Each queue gets its own configured credit, independent of the batch limit.
    REQUIRE(cm.ConsumeQPInflight(admin, 4, signaled).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(cm.ConsumeQPInflight(data, 4, signaled).code == StatusCode::INVALID_ARGUMENT);
    for (unsigned i = 1; i <= 128; ++i) {
        REQUIRE(cm.ConsumeQPInflight(data, 3, signaled).ok() && signaled == (i == 128));
        REQUIRE(!cm.HasAvailableConnection(load) && cm.HasAvailableConnection(exist));
        REQUIRE(cm.ReleaseQPInflight(data, 3).ok());
    }
    REQUIRE(cm.ReleaseQPInflight(data, 1).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(cm.ConsumeQPInflight(admin, 3, signaled).ok() && !signaled);
    REQUIRE(!cm.HasAvailableConnection(exist) && cm.HasAvailableConnection(load));
    REQUIRE(!cm.HasAvailableConnection({11, Command::KeepAlive, data}));
    REQUIRE(cm.ReleaseQPInflight(admin, 3).ok());
    REQUIRE(cm.HasAvailableConnection({11, Command::KeepAlive, data}));

    ConnectionSelection visit;
    REQUIRE(cm.SelectConnection(load, visit));
    REQUIRE(cm.UpdateQPState(data, ChannelState::Failed).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(cm.UpdateQPState(data, ChannelState::Draining).ok());
    REQUIRE(cm.UpdateQPState(data, ChannelState::Draining).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(!cm.HasAvailableConnection(load));
    std::size_t ioLimit{}, mtuBytes{};
    REQUIRE(cm.SelectQP(visit, load, 8, ioLimit, mtuBytes));
    REQUIRE(ioLimit == 3 && mtuBytes == 4096);
    REQUIRE(cm.ConsumeQPInflight(data, 2, signaled).ok());
    REQUIRE(cm.ReleaseQPInflight(data, 1).ok());
    REQUIRE(cm.GetQPState(data, state).ok() && state == ChannelState::Draining);
    REQUIRE(cm.UpdateQPState(data, ChannelState::Failed).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(cm.ReleaseQPInflight(data, 1).ok());
    REQUIRE(cm.GetQPState(data, state).ok() && state == ChannelState::Failed);
    REQUIRE(cm.GetQPState(admin, state).ok() && state == ChannelState::Active);
    REQUIRE(cm.UpdateQPState(admin, ChannelState::Draining).ok());
    REQUIRE(cm.UpdateQPState(admin, ChannelState::Failed).ok());
    REQUIRE(!cm.HasAvailableConnection(exist));
    visit = {};
    REQUIRE(cm.Stop().ok());
}

void TestRecoveryWaitsForSelectionsAndCredits()
{
    Negotiator provider;
    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config.adminQp = true;
    auto path = std::make_shared<Connection>();
    path->spec = {7, 11, Target::M900, {}, {}};
    auto& group = cm.connGroups[11];
    group.connections.push_back(path);
    cm.nodeByConnection.emplace(7, 11);
    cm.RunConnectionTask({11, std::move(path), 0, {}});

    const PathRequest load{11, Command::Load, {}};
    ConnectionSelection visit;
    REQUIRE(group.HasAvailableConnection());
    REQUIRE(group.SelectConnection(load, visit));
    cm.MarkDraining({7, 0});
    REQUIRE(cm.Lookup(7)->NeedReconnect());
    REQUIRE(group.HasAvailableConnection());
    cm.Recover();
    // Losing only the admin QP closes admission, even with a healthy data QP.
    REQUIRE(!group.HasAvailableConnection());
    REQUIRE(!group.HasAvailableConnection(load));
    cm.MarkDraining({7, 1});
    // All credits are free, but the selected connection still belongs to a Worker.
    REQUIRE(cm.Lookup(7) && provider.closes == 0);
    std::size_t ioLimit{}, mtuBytes{};
    REQUIRE(cm.Lookup(7)->SelectQP(visit, load, 1, ioLimit, mtuBytes));
    bool signaled{};
    REQUIRE(cm.Lookup({7, 1})->ConsumeInflightIO(1, signaled).ok());
    visit = {};
    cm.Recover();
    // The Worker dropped its selection, leaving the command as the last user.
    REQUIRE(cm.Lookup(7) && provider.closes == 0);
    REQUIRE(cm.Lookup({7, 0})->channelState == ChannelState::Failed);
    REQUIRE(cm.Lookup({7, 1})->channelState == ChannelState::Draining);
    REQUIRE(cm.Lookup({7, 1})->ReleaseInflightIO(1).ok());
    cm.Recover();
    REQUIRE(!cm.Lookup(7) && provider.closes == 1);
    REQUIRE(cm.connectionQueue.size() == 1);
    const auto& retry = cm.connectionQueue.front();
    REQUIRE(retry.nodeId == 11 && retry.target->spec.id != 7);
    REQUIRE(retry.target->state == ConnectionState::Connecting && retry.target->qpHandlers.empty());
}

void TestDataQPRecovery(Target target, bool enableAdmin)
{
    Negotiator provider;
    const bool admin = target == Target::M900 && enableAdmin;
    const QpId first = admin ? 1 : 0;
    const QpId last = first + 1;
    provider.next.qpCount = 2 + admin;

    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config.adminQp = enableAdmin;
    cm.config.dataQps = 2;
    cm.config.maxInflightIo = 1;
    auto path = std::make_shared<Connection>();
    path->spec = {7, 11, target, {}, {}};
    cm.connGroups[11].connections.push_back(path);
    cm.nodeByConnection.emplace(7, 11);
    cm.RunConnectionTask({11, std::move(path), 0, {}});

    REQUIRE(cm.Lookup(7)->qpHandlers.size() == provider.next.qpCount);
    REQUIRE(cm.Lookup({7, 0})->isAdminQP == admin);
    REQUIRE(!cm.Lookup({7, first})->isAdminQP && !cm.Lookup({7, last})->isAdminQP);
    cm.MarkDraining({7, first});
    REQUIRE(!cm.Lookup(7)->NeedReconnect());
    bool signaled{};
    REQUIRE(cm.Lookup({7, last})->ConsumeInflightIO(1, signaled).ok());
    REQUIRE(!cm.Lookup(7)->NeedReconnect());  // No data credit, but one data QP is still Active.

    cm.MarkDraining({7, last});
    REQUIRE(cm.Lookup(7)->NeedReconnect());  // Both data QPs are still Draining.
    cm.Recover();
    REQUIRE(provider.closes == 0 && cm.Lookup(7)->state == ConnectionState::Failed);
    if (admin) { REQUIRE(cm.Lookup({7, 0})->channelState == ChannelState::Active); }
    REQUIRE(cm.Lookup({7, last})->channelState == ChannelState::Draining);
    REQUIRE(cm.Lookup({7, last})->ReleaseInflightIO(1).ok());
    cm.Recover();
    REQUIRE(provider.closes == 1 && cm.connectionQueue.size() == 1);
}

void TestCreditsBeforeCqDrain()
{
    Negotiator provider;
    provider.next.qpCount = 1;
    provider.drained = std::make_shared<std::atomic<bool>>(false);
    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    auto path = std::make_shared<Connection>();
    path->spec = {7, 11, Target::M800, {}, {}};
    cm.connGroups[11].connections.push_back(path);
    cm.nodeByConnection.emplace(7, 11);
    cm.RunConnectionTask({11, std::move(path), 0, {}});

    bool signaled{};
    auto* qp = cm.Lookup({7, 0});
    REQUIRE(qp && qp->ConsumeInflightIO(1, signaled).ok());
    cm.MarkDraining({7, 0});
    REQUIRE(!qp->GetAvailableInflight());
    // Disk replied first. Neither the last credit nor a recovery pass can
    // retire this QP until all error/flush completions have been consumed.
    REQUIRE(qp->ReleaseInflightIO(1).ok() && qp->availableInflightIO == qp->capacity);
    REQUIRE(qp->channelState == ChannelState::Draining);
    cm.Recover();
    REQUIRE(!provider.closes && qp->channelState == ChannelState::Draining);
    provider.drained->store(true, std::memory_order_release);
    cm.Recover();
    REQUIRE(provider.closes == 1 && !cm.Lookup(7) && cm.connectionQueue.size() == 1);
}

void TestMaximumQueueCount()
{
    Negotiator provider;
    provider.next.qpCount = 256;
    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config.dataQps = 256;
    cm.config.maxInflightIo = 37;
    auto path = std::make_shared<Connection>();
    path->spec = {7, 11, Target::M800, {}, {}};
    cm.connGroups[11].connections.push_back(path);
    cm.RunConnectionTask({11, path, 0, {}});
    REQUIRE(path->state == ConnectionState::Active && path->qpHandlers.size() == 256);
    for (std::size_t i = 0; i < path->qpHandlers.size(); ++i) {
        const auto& qp = path->qpHandlers[i];
        REQUIRE(qp.id == i && !qp.isAdminQP);
        REQUIRE(qp.capacity == 37 && qp.availableInflightIO == 37);
    }
}

// Exercise malformed negotiations without starting a real retry thread or waiting for backoff.
void TestRejectedNegotiation()
{
    Negotiator provider;
    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config.reconnectDelays = {1s, 3s};
    cm.config.adminQp = true;
    cm.config.dataQps = 2;
    auto path = std::make_shared<Connection>();
    path->spec = {7, 11, Target::M900, {}, {}};
    cm.connGroups[11].connections.push_back(path);
    for (const auto& invalid : std::vector<NegotiatedPath>{
             {0,   4096, {}}, // No queues.
             {1,   4096, {}}, // Admin only.
             {2,   0,    {}}, // Missing MTU.
             {4,   4096, {}}, // More queues than requested.
             {257, 4096, {}}  // The final index would overflow QpId.
    }) {
        provider.next = invalid;
        path->state = ConnectionState::Connecting;
        const auto before = std::chrono::steady_clock::now();
        cm.RunConnectionTask({11, path, 2, {}});
        REQUIRE(path->state == ConnectionState::Failed && !path->connected);
        REQUIRE(cm.reconnectionQueue.size() == 1 && cm.connectionQueue.empty());
        const auto& retry = cm.reconnectionQueue.front();
        REQUIRE(retry.target == path && retry.backoffStep == 2 && retry.due >= before + 3s);
        cm.reconnectionQueue.clear();
    }
    REQUIRE(provider.closes == 5);
}

// Drive the queues without sleeping. The provider rejects every dial.
void TestReconnectSteps(std::size_t sources, bool recovering)
{
    struct Reject : test::Provider {
        Status DeleteConnection(ConnectionId) override { return Status::OK(); }
    } provider;
    Transport transport;
    ConnectionManagerImpl cm(transport);
    cm.provider = &provider;
    cm.running = true;
    cm.config.reconnectDelays = {5s, 10s, 30s, 60s};
    auto& paths = cm.connGroups[11].connections;
    for (std::size_t i = 0; i < sources; ++i) {
        auto c = std::make_shared<Connection>();
        c->spec = {static_cast<ConnectionId>(7 + i), 11, Target::M800, {}, {}};
        c->spec.source.endpoint.ip = "10.0.0." + std::to_string(i + 1);
        c->spec.source.role = i ? SourceRole::Standby : SourceRole::Primary;
        c->state = i ? ConnectionState::Standby : ConnectionState::Connecting;
        cm.nodeByConnection.emplace(c->spec.id, 11);
        paths.push_back(std::move(c));
    }
    auto before = std::chrono::steady_clock::now();
    if (recovering) {
        paths.front()->state = ConnectionState::Failed;
        paths.front()->connected = true;
        cm.Recover();
    } else {
        cm.RunConnectionTask({11, paths.front(), 0, {}});
    }

    // Only the first spare can bypass the timer, including after a disconnect.
    std::size_t index = 0;
    if (sources > 1) {
        REQUIRE(cm.connectionQueue.size() == 1 && cm.reconnectionQueue.empty());
        auto spare = std::move(cm.connectionQueue.front());
        cm.connectionQueue.pop_front();
        REQUIRE(spare.target == paths[1] && spare.backoffStep == 1);
        index = 1;
        cm.RunConnectionTask(std::move(spare));
    }
    for (auto delay : {5s, 10s, 30s, 60s, 60s}) {
        REQUIRE(cm.connectionQueue.empty() && cm.reconnectionQueue.size() == 1);
        auto retry = std::move(cm.reconnectionQueue.front());
        cm.reconnectionQueue.pop_front();
        index = (index + 1) % sources;
        REQUIRE(retry.target == paths[index]);
        REQUIRE(retry.due >= before + delay);
        REQUIRE(retry.due <= std::chrono::steady_clock::now() + delay);
        before = std::chrono::steady_clock::now();
        retry.target->state = ConnectionState::Connecting;
        cm.RunConnectionTask(std::move(retry));
    }
}

void TestReplacementCancelsRetry()
{
    struct Faults final : test::Provider {
        std::atomic<ConnectionId> retired{};
        std::atomic<unsigned> waits{};
        Status CreateConnection(const ConnectionSpec& spec, NegotiatedPath& path) override
        {
            if (spec.destination.port == 8001) {
                retired = spec.id;
                throw std::runtime_error("old endpoint unavailable");
            }
            path.qpCount = 1;
            path.mtuBytes = 4096;
            path.maxIo[Command::Load] = 8;
            return Status::OK();
        }
        Status WaitQPEvent(QpEvent& event) override
        {
            if (++waits == 1) { throw std::runtime_error("transient event failure"); }
            return test::Provider::WaitQPEvent(event);
        }
        Status DeleteConnection(ConnectionId id) override
        {
            REQUIRE(id != retired.load());
            throw std::runtime_error("close failed");
        }
    } provider;
    Transport transport;
    ConnectionManager cm(transport);
    ConnectionOptions options;
    options.dataQps = 1;
    options.keepAliveTimeout = 0ms;
    options.reconnectDelays = {60s};
    REQUIRE(cm.Start(options, provider).ok());
    auto old = Candidate(1);
    old->view.nodeViews.at(11).endpoints.front().port = 8001;
    REQUIRE(cm.NotifyViewUpdate(old).ok());
    WaitPublished(cm, 1);
    NodeId node{};
    REQUIRE(cm.GetNodeId(provider.retired, node).ok() && node == 11);
    REQUIRE(!cm.HasAvailableConnection({11, Command::Load, {}}));

    auto next = Candidate(2);
    next->view.nodeViews.at(11).endpoints.front().port = 8002;
    REQUIRE(cm.NotifyViewUpdate(next).ok());
    // The retry would pin the old connection for 60 s. Replacing its endpoint must
    // drop that reference so the next recovery pass can remove its ID.
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (cm.GetNodeId(provider.retired, node).ok() || provider.waits < 2) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(2ms);
    }
    REQUIRE(cm.GetNodeId(provider.retired, node).code == StatusCode::NOT_FOUND);
    REQUIRE(cm.HasAvailableConnection({11, Command::Load, {}}));
    REQUIRE(cm.Stop().code == StatusCode::INTERNAL_ERROR);
    REQUIRE(cm.Stop().ok());
}

}  // namespace

int main()
{
    TestBackgroundPublication();
    TestOptionsAndVersions();
    TestEqualCreditSelection();
    TestSeparateAdminCredit();
    TestCapturedPathAndAdminIsolation();
    TestRecoveryWaitsForSelectionsAndCredits();
    TestCreditsBeforeCqDrain();
    TestMaximumQueueCount();
    TestDataQPRecovery(Target::M800, false);
    TestDataQPRecovery(Target::M800, true);
    TestDataQPRecovery(Target::M900, false);
    TestDataQPRecovery(Target::M900, true);
    TestRejectedNegotiation();
    TestReconnectSteps(1, false);
    TestReconnectSteps(3, false);
    TestReconnectSteps(2, true);
    TestReplacementCancelsRetry();
}
