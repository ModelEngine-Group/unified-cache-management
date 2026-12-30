// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdio>
#include <limits>
#include <utility>
#include "connection_manager_impl.h"
#include "kvclient/transport.h"
#include "kvclient/transport_provider.h"
#include "logger.h"
#include "view/view_manager_impl.h"

namespace kvclient {
using namespace std::chrono_literals;
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kMaxConnections = std::numeric_limits<ConnectionId>::max();
constexpr std::size_t kMaxQps = std::numeric_limits<QpId>::max() + 1U;

bool SameSource(const SourceEndpoint& a, const SourceEndpoint& b)
{
    // Failover changes the role, not the configured source identity.
    return SameEndpoint(a.endpoint, b.endpoint) && a.gidIndex == b.gidIndex &&
           a.endpoint.hcaPort == b.endpoint.hcaPort && a.endpoint.hcaName == b.endpoint.hcaName &&
           a.endpoint.protocol == b.endpoint.protocol;
}

bool Usable(const Connection& c)
{
    return c.state == ConnectionState::Active && c.spec.source.role == SourceRole::Primary &&
           !c.NeedReconnect();
}

bool Drained(const Connection& connection)
{
    return std::all_of(connection.qpHandlers.begin(), connection.qpHandlers.end(),
                       [](const auto& qp) {
                           return qp.availableInflightIO == qp.capacity &&
                                  qp.channelState != ChannelState::Draining;
                       });
}

Status MissingPath() { return Status::Error(StatusCode::NOT_FOUND, "connection or QP not found"); }

Status Close(TransportProvider& provider, ConnectionId id)
{
    try {
        return provider.DeleteConnection(id);
    } catch (...) {
        return Status::Error(StatusCode::INTERNAL_ERROR, "provider threw during disconnect");
    }
}

bool MakeHandlers(const NegotiatedPath& path, const ConnectionOptions& config, Target target,
                  std::vector<QPHandler>& qps)
{
    const bool admin = target == Target::M900 && config.adminQp;
    if (!path.mtuBytes || path.qpCount <= static_cast<std::size_t>(admin) ||
        path.qpCount > kMaxQps || path.qpCount > config.dataQps + admin) {
        return false;
    }
    const auto capacity = config.maxInflightIo;
    const auto now = Clock::now();
    qps.reserve(path.qpCount);
    for (std::size_t i = 0; i < path.qpCount; ++i) {
        qps.push_back({static_cast<QpId>(i), admin && i == 0, ChannelState::Active, capacity,
                       capacity, 0, now});
    }
    return true;
}

}  // namespace

ConnectionManager::ConnectionManager(Transport& transport)
    : impl_(std::make_unique<ConnectionManagerImpl>(transport))
{
}

ConnectionManager::~ConnectionManager() { Stop(); }

Status ConnectionManager::Start(const ConnectionOptions& options, TransportProvider& provider)
{
    auto& state = *impl_;
    if (!options.maxInflightIo || !options.dataQps || options.dataQps > kMaxQps ||
        (options.adminQp && options.dataQps == kMaxQps) ||
        (options.keepAliveTimeout > 0ms && options.keepAliveInterval <= 0ms) ||
        std::any_of(options.reconnectDelays.begin(), options.reconnectDelays.end(),
                    [](auto delay) { return delay < 0s; })) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid connection options");
    }
    std::unique_lock<std::mutex> lock(state.lock);
    if (state.running) { return Status::Error(StatusCode::RESOURCE_BUSY, "CM already running"); }
    state.config = options;
    if (!state.config.snapshotCapacity) { state.config.snapshotCapacity = 4; }
    if (state.config.sources.empty()) {
        state.config.sources.push_back({{}, SourceRole::Primary, 0});
    }
    if (std::none_of(state.config.sources.begin(), state.config.sources.end(),
                     [](const auto& source) { return source.role == SourceRole::Primary; })) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "no primary source");
    }
    const auto& sources = state.config.sources;
    for (auto it = sources.begin(); it != sources.end(); ++it) {
        if (std::any_of(sources.begin(), it,
                        [&](const auto& other) { return SameSource(*it, other); })) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "duplicate connection source");
        }
    }
    if (state.config.reconnectDelays.empty()) {
        state.config.reconnectDelays = {5s, 10s, 30s, 60s};
    }
    state.provider = &provider;
    state.initialError = StatusCode::OK;
    state.running = true;
    state.keepAlive =
        options.keepAliveTimeout > 0ms && options.keepAliveTimeout > options.keepAliveInterval;
    try {
        const auto count = std::clamp(std::thread::hardware_concurrency(), 2U, 8U);
        for (unsigned i = 0; i < count; ++i) {
            state.pool.emplace_back(&ConnectionManagerImpl::ProcessQueue, &state);
        }
        state.publisher = std::thread(&ConnectionManagerImpl::ProcessViews, &state);
        state.recovery = std::thread(&ConnectionManagerImpl::RecoveryLooper, &state);
        state.watcher = std::thread(&ConnectionManagerImpl::QPErrorWatcher, &state);
        if (state.keepAlive) {
            state.probes = std::thread(&ConnectionManagerImpl::KeepAliveLooper, &state);
        }
    } catch (...) {
        lock.unlock();
        Stop();
        return Status::Error(StatusCode::INTERNAL_ERROR, "cannot start connection threads");
    }
    return Status::OK();
}

void ConnectionManager::Quiesce() noexcept
{
    auto& state = *impl_;
    {
        std::lock_guard<std::mutex> guard(state.lock);
        state.keepAlive = false;
    }
    state.stopping.notify_all();
    if (state.probes.joinable()) { state.probes.join(); }
}

Status ConnectionManager::Stop()
{
    auto& state = *impl_;
    Quiesce();
    {
        std::lock_guard<std::mutex> guard(state.lock);
        if (!state.running) { return Status::OK(); }
        state.running = false;
    }
    state.changed.notify_all();
    state.work.notify_all();
    state.stopping.notify_all();
    if (state.publisher.joinable()) { state.publisher.join(); }
    for (auto& thread : state.pool) { thread.join(); }
    state.pool.clear();
    if (state.recovery.joinable()) { state.recovery.join(); }
    if (state.watcher.joinable()) { state.watcher.join(); }

    TransportProvider* provider;
    decltype(state.connGroups) groups;
    {
        std::lock_guard<std::mutex> guard(state.lock);
        state.connectionQueue.clear();
        state.reconnectionQueue.clear();
        state.pendingViews.clear();
        groups.swap(state.connGroups);
        provider = std::exchange(state.provider, nullptr);
        state.nodeByConnection.clear();
        state.snapshots.clear();
        state.latest.reset();
    }
    auto result = Status::OK();
    for (const auto& item : groups) {
        for (const auto& c : item.second.connections) {
            if (!c->connected) { continue; }
            auto status = Close(*provider, c->spec.id);
            if (!status.ok() && result.ok()) { result = std::move(status); }
        }
    }
    return result;
}

ConnectionId ConnectionManagerImpl::AllocateId()
{
    for (std::size_t i = 0; i < kMaxConnections; ++i) {
        auto id = nextId++;
        if (!nextId) { nextId = 1; }
        if (nodeByConnection.count(id) == 0) { return id; }
    }
    return 0;
}

Connection* ConnectionManagerImpl::Lookup(ConnectionId id)
{
    auto it = nodeByConnection.find(id);
    if (it == nodeByConnection.end()) { return nullptr; }
    const auto& group = connGroups.at(it->second);
    for (const auto& c : group.connections) {
        if (c->spec.id == id) { return c.get(); }
    }
    return nullptr;
}

QPHandler* ConnectionManagerImpl::Lookup(PathId path)
{
    auto* c = Lookup(path.connId);
    if (!c || path.qpId >= c->qpHandlers.size()) { return nullptr; }
    return &c->qpHandlers[path.qpId];
}

void ConnectionManagerImpl::CheckPublication(PublishRound& round, TimePoint now)
{
    if (round.published) { return; }
    if (round.firstSubmission && now < *round.firstSubmission + 1s) {
        for (auto id : round.affected) {
            const auto& group = connGroups.at(id);
            if (std::none_of(group.connections.begin(), group.connections.end(),
                             [](const auto& c) { return Usable(*c); })) {
                return;
            }
        }
    }
    // Keep the published epoch intact if allocating the new LRU entry fails.
    const auto previous = std::find_if(snapshots.begin(), snapshots.end(), [&](const auto& s) {
        return s->globalEpoch == round.candidate->globalEpoch;
    });
    snapshots.push_front(round.candidate);
    if (previous != snapshots.end()) { snapshots.erase(previous); }
    latest = round.candidate;
    while (snapshots.size() > config.snapshotCapacity) { snapshots.pop_back(); }
    round.published = true;
}

Status ConnectionManager::NotifyViewUpdate(SnapshotRef candidate)
{
    if (!candidate) { return Status::Error(StatusCode::INVALID_ARGUMENT, "missing candidate"); }
    auto& state = *impl_;
    std::lock_guard<std::mutex> guard(state.lock);
    if (!state.running) { return Status::Error(StatusCode::NOT_INITIALIZED, "CM is stopped"); }
    const auto& last = state.pendingViews.empty() ? state.latest : state.pendingViews.back();
    if (last && last->globalEpoch == candidate->globalEpoch) { return Status::OK(); }
    try {
        state.pendingViews.push_back(std::move(candidate));
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    state.changed.notify_all();
    return Status::OK();
}

void ConnectionManagerImpl::ProcessViews()
{
    std::unique_lock<std::mutex> guard(lock);
    while (running) {
        changed.wait(guard, [this] { return !running || !pendingViews.empty(); });
        if (!running) { break; }
        Status status;
        try {
            status = UpdateView(pendingViews.front(), guard);
        } catch (const std::bad_alloc&) {
            status.code = StatusCode::RESOURCE_BUSY;
        } catch (...) {
            status.code = StatusCode::INTERNAL_ERROR;
        }
        if (running && !status.ok()) {
            if (!latest) { initialError = status.code; }
            std::fprintf(stderr, "kvclient: view publication failed (%d)\n",
                         static_cast<int>(status.code));
        }
        pendingViews.pop_front();
        changed.notify_all();
    }
}

Status ConnectionManagerImpl::UpdateView(SnapshotRef candidate, std::unique_lock<std::mutex>& guard)
{
    // Prepare the delta before retiring any existing path. An exhausted ID space
    // must not invalidate the previously published snapshot's connections.
    SnapshotDiff delta;
    const Snapshot empty{};
    auto status = candidate->Compare(latest ? *latest : empty, delta);
    if (!status.ok()) { return status; }
    std::vector<std::shared_ptr<Connection>> add;
    std::vector<Connection*> retire;
    auto reconcile = [&](const NodeView& node) {
        auto it = connGroups.find(node.nodeId);
        const auto exists = it != connGroups.end();
        if (exists) {
            for (const auto& c : it->second.connections) {
                const auto present = [&](const auto& ep) {
                    return SameEndpoint(c->spec.destination, ep);
                };
                if (node.nodeType != c->spec.target ||
                    std::none_of(node.endpoints.begin(), node.endpoints.end(), present)) {
                    retire.push_back(c.get());
                }
            }
        }
        for (const auto& ep : node.endpoints) {
            for (const auto& src : config.sources) {
                auto match = [&](const auto& c) {
                    return c->state != ConnectionState::Deleting &&
                           node.nodeType == c->spec.target &&
                           SameEndpoint(c->spec.destination, ep) && SameSource(c->spec.source, src);
                };
                if (exists && std::any_of(it->second.connections.begin(),
                                          it->second.connections.end(), match)) {
                    continue;
                }
                auto connection = std::make_shared<Connection>();
                connection->spec = {0, node.nodeId, node.nodeType, src, ep};
                connection->state = src.role == SourceRole::Primary ? ConnectionState::Connecting
                                                                    : ConnectionState::Standby;
                add.push_back(std::move(connection));
            }
        }
    };
    for (const auto& node : delta.addViews) { reconcile(node); }
    for (const auto& node : delta.updateViews) { reconcile(node); }
    if (add.size() > kMaxConnections - nodeByConnection.size()) {
        return Status::Error(StatusCode::RESOURCE_BUSY, "connection ID space exhausted");
    }
    for (auto node : delta.deleteNodeIds) {
        const auto it = connGroups.find(node);
        if (it == connGroups.end()) { continue; }
        for (const auto& c : it->second.connections) { retire.push_back(c.get()); }
    }
    for (auto* c : retire) { c->state = ConnectionState::Deleting; }
    auto canceled = [](const auto& task) {
        return task.target->state == ConnectionState::Deleting;
    };
    auto& retries = reconnectionQueue;
    retries.erase(std::remove_if(retries.begin(), retries.end(), canceled), retries.end());

    PublishRound round{std::move(candidate), {}, {}, false};
    for (auto& c : add) {
        const auto node = c->spec.node;
        auto& group = connGroups[node];
        group.nodeId = node;
        group.nodeType = c->spec.target;
        c->spec.id = AllocateId();
        nodeByConnection.emplace(c->spec.id, node);
        group.connections.push_back(c);
        if (c->state == ConnectionState::Connecting) {
            if (!round.firstSubmission) { round.firstSubmission = Clock::now(); }
            if (round.affected.empty() || round.affected.back() != node) {
                round.affected.push_back(node);
            }
            connectionQueue.push_back({node, c, 0, {}});
        }
    }
    add.clear();
    work.notify_all();
    CheckPublication(round, Clock::now());
    while (running && !round.published) {
        changed.wait_until(guard, *round.firstSubmission + 1s);
        if (running) { CheckPublication(round, Clock::now()); }
    }
    return round.published ? Status::OK()
                           : Status::Error(StatusCode::CANCELED, "CM stopped during publication");
}

Status ConnectionManager::WaitForInitialPublication() const
{
    auto& state = *impl_;
    std::unique_lock<std::mutex> lock(state.lock);
    state.changed.wait(
        lock, [&] { return !state.running || state.latest || state.pendingViews.empty(); });
    if (!state.running) { return {StatusCode::CANCELED, {}}; }
    if (state.latest) { return Status::OK(); }
    return {state.initialError == StatusCode::OK ? StatusCode::NOT_FOUND : state.initialError, {}};
}

Status ConnectionManager::GetSnapshot(std::uint64_t epoch, SnapshotRef& out) const
{
    auto& state = *impl_;
    std::lock_guard<std::mutex> lock(state.lock);
    out.reset();
    if (epoch == kv::kInvalidEpoch) {
        if (!state.latest) { return {StatusCode::NOT_FOUND, {}}; }
        epoch = state.latest->globalEpoch;
    }
    auto& list = state.snapshots;
    auto it = std::find_if(list.begin(), list.end(),
                           [epoch](const auto& s) { return s->globalEpoch == epoch; });
    if (it != list.end()) {
        out = *it;
        list.splice(list.begin(), list, it);
    }
    return out ? Status::OK() : Status::Error(StatusCode::NOT_FOUND, "snapshot unavailable");
}

void ConnectionManagerImpl::ProcessQueue()
{
    std::unique_lock<std::mutex> guard(lock);
    while (running) {
        auto* queue = &connectionQueue;
        if (queue->empty()) {
            if (reconnectionQueue.empty()) {
                work.wait(guard);
                continue;
            }
            auto due = reconnectionQueue.front().due;
            if (due > Clock::now()) {
                work.wait_until(guard, due);
                continue;
            }
            queue = &reconnectionQueue;
        }
        auto task = std::move(queue->front());
        queue->pop_front();
        if (task.target->state == ConnectionState::Deleting) { continue; }
        task.target->state = ConnectionState::Connecting;
        task.target->earlyErrors.reset();
        guard.unlock();
        RunConnectionTask(std::move(task));
        guard.lock();
    }
}

bool ConnectionManagerImpl::PromoteStandby(ConnectionTask& task)
{
    auto& failed = *task.target;
    if (failed.spec.source.role != SourceRole::Primary || failed.connected) { return false; }
    const auto& paths = connGroups.at(task.nodeId).connections;
    auto next = std::find(paths.begin(), paths.end(), task.target);
    if (next == paths.end()) { return false; }
    // Start after the failed source so that consecutive failures can reach every spare.
    for (std::size_t i = 1; i < paths.size(); ++i) {
        if (++next == paths.end()) { next = paths.begin(); }
        auto& spare = **next;
        if (spare.state != ConnectionState::Standby || spare.spec.target != failed.spec.target ||
            !SameEndpoint(spare.spec.destination, failed.spec.destination)) {
            continue;
        }
        std::swap(failed.spec.source.role, spare.spec.source.role);
        failed.state = ConnectionState::Standby;
        spare.state = ConnectionState::Connecting;
        task.target = *next;
        return true;
    }
    return false;
}

void ConnectionManagerImpl::RunConnectionTask(ConnectionTask task)
{
    auto& c = *task.target;
    NegotiatedPath negotiated{};
    std::vector<QPHandler> qps;
    bool created = false;
    bool valid = false;
    try {
        created = provider->CreateConnection(c.spec, negotiated).ok();
        valid = created && MakeHandlers(negotiated, config, c.spec.target, qps);
        if (valid) {
            for (auto& qp : qps) { qp.cqDrained = provider->DrainFlag({c.spec.id, qp.id}); }
        }
    } catch (...) {
        valid = false;
    }
    if (!valid) {
        KV_WARN("Connection setup failed for node {}, connection {}", c.spec.node, c.spec.id);
    }
    if (created && !valid) {
        auto result = Close(*provider, c.spec.id);
        created = !result.ok() && result.code != StatusCode::NOT_FOUND;
    }
    std::lock_guard<std::mutex> guard(lock);
    c.connected = created;
    if (!running || c.state == ConnectionState::Deleting) { return; }
    if (valid) {
        for (auto& qp : qps) {
            if (c.earlyErrors.test(qp.id)) { qp.channelState = ChannelState::Draining; }
        }
        c.negotiation = std::move(negotiated);
        c.qpHandlers = std::move(qps);
        c.state = ConnectionState::Active;
        changed.notify_all();
    } else {
        c.state = ConnectionState::Failed;
        if (created) { return; }  // Recovery must retire a malformed path that failed to close.
        // One primary owns exactly one dial/retry chain. A spare replaces its
        // failed predecessor, so the original is never retried concurrently.
        const bool switched = PromoteStandby(task);
        if (task.backoffStep == 0) {
            task.backoffStep = 1;
            if (switched) {
                connectionQueue.push_back(std::move(task));
                work.notify_one();
                return;
            }
        }
        task.target->state = ConnectionState::Failed;
        task.due = Clock::now() + config.reconnectDelays[task.backoffStep - 1];
        if (task.backoffStep < config.reconnectDelays.size()) { ++task.backoffStep; }
        const auto pos =
            std::upper_bound(reconnectionQueue.begin(), reconnectionQueue.end(), task.due,
                             [](auto due, const auto& other) { return due < other.due; });
        reconnectionQueue.insert(pos, std::move(task));
        work.notify_all();
    }
}

void ConnectionManagerImpl::KeepAliveLooper()
{
    std::unique_lock<std::mutex> guard(lock);
    while (keepAlive) {
        if (stopping.wait_for(guard, config.keepAliveInterval, [this] { return !keepAlive; })) {
            break;
        }
        const auto cutoff = Clock::now() - config.keepAliveInterval;
        std::vector<std::pair<NodeId, PathId>> targets;
        for (const auto& [node, group] : connGroups) {
            for (const auto& c : group.connections) {
                if (!Usable(*c)) { continue; }
                for (const auto& qp : c->qpHandlers) {
                    if (qp.channelState != ChannelState::Active ||
                        qp.capacity != qp.availableInflightIO || qp.lastSendTime > cutoff) {
                        continue;
                    }
                    targets.emplace_back(node, PathId{c->spec.id, qp.id});
                }
            }
        }
        if (targets.empty()) { continue; }
        guard.unlock();
        auto task = std::make_shared<Task>();
        task->command = Command::KeepAlive;
        task->subTasks = std::vector<SubTask>(targets.size());
        for (std::size_t i = 0; i < targets.size(); ++i) {
            task->subTasks[i].nodeId = targets[i].first;
            task->subTasks[i].keepAliveTarget = targets[i].second;
        }
        // A rejected probe is retried on the next idle scan without issuing a user TaskId.
        transport.AddSubTasks(task);
        guard.lock();
    }
}

std::shared_ptr<Connection> ConnectionManagerImpl::MarkDraining(PathId path)
{
    const auto node = nodeByConnection.find(path.connId);
    if (node == nodeByConnection.end()) { return {}; }
    for (const auto& c : connGroups.at(node->second).connections) {
        if (c->spec.id != path.connId) { continue; }
        if (c->state == ConnectionState::Connecting) {
            // The event can precede handler installation.
            c->earlyErrors.set(path.qpId);
        } else {
            if (path.qpId >= c->qpHandlers.size()) { return {}; }
            auto& qp = c->qpHandlers[path.qpId];
            if (qp.channelState != ChannelState::Active) { return {}; }
            qp.channelState = ChannelState::Draining;
        }
        return c;
    }
    return {};
}

void ConnectionManagerImpl::QPErrorWatcher()
{
    std::unique_lock<std::mutex> guard(lock);
    while (running) {
        QpEvent event{};
        guard.unlock();
        Status result;
        try {
            result = provider->WaitQPEvent(event);
        } catch (...) {
            result.code = StatusCode::INTERNAL_ERROR;
        }
        guard.lock();
        if (!running) { break; }
        if (result.ok()) {
            // Keep the ID pinned until the hardware backend accepts the request.
            const auto pin = MarkDraining(event.path);
            if (!pin || (pin->state != ConnectionState::Connecting &&
                         !pin->qpHandlers[event.path.qpId].cqDrained)) {
                continue;
            }
            guard.unlock();
            try {
                provider->RequestQPError(event.path);
            } catch (...) {
                // A provider exception must not terminate the watcher.
            }
            guard.lock();
        } else if (result.code != StatusCode::TIMEOUT) {
            stopping.wait_for(guard, 100ms, [this] { return !running; });
        }
    }
}

void ConnectionManagerImpl::Recover()
{
    std::vector<std::shared_ptr<Connection>> ready;
    {
        std::lock_guard<std::mutex> guard(lock);
        for (auto& item : connGroups) {
            for (const auto& c : item.second.connections) {
                // Close admission under the same lock as SelectConnection. Otherwise a
                // healthy class could keep acquiring the path while the other starves,
                // or acquire it after the drain check but before provider teardown.
                if (c->state == ConnectionState::Active && c->NeedReconnect()) {
                    c->state = ConnectionState::Failed;
                }
                // The group must be the sole owner. Selection references pin a
                // connection before any charge, as do queued and executing dials.
                if (c.use_count() != 1) { continue; }
                for (auto& qp : c->qpHandlers) {
                    if (qp.channelState == ChannelState::Draining && qp.Drained()) {
                        qp.channelState = ChannelState::Failed;
                    }
                }
                if ((c->state == ConnectionState::Deleting ||
                     c->state == ConnectionState::Failed) &&
                    Drained(*c)) {
                    ready.push_back(c);
                }
            }
        }
    }
    for (const auto& c : ready) {
        if (c->connected) {
            const auto status = Close(*provider, c->spec.id);
            if (!status.ok() && status.code != StatusCode::NOT_FOUND) { continue; }
        }
        std::lock_guard<std::mutex> guard(lock);
        c->connected = false;
        nodeByConnection.erase(c->spec.id);
        if (c->state == ConnectionState::Deleting || !running) {
            auto& group = connGroups.at(c->spec.node);
            auto& paths = group.connections;
            paths.erase(std::remove(paths.begin(), paths.end(), c), paths.end());
            if (paths.empty()) { connGroups.erase(c->spec.node); }
        } else {
            // Reassign the ID only after the previous path is fully retired.
            c->spec.id = AllocateId();
            nodeByConnection.emplace(c->spec.id, c->spec.node);
            c->state = ConnectionState::Connecting;
            c->qpHandlers.clear();
            c->nextQp = 0;
            ConnectionTask task{c->spec.node, c, 0, {}};
            // A spare selected during recovery is already the immediate attempt.
            if (PromoteStandby(task)) { task.backoffStep = 1; }
            connectionQueue.push_back(std::move(task));
            work.notify_one();
        }
    }
}

void ConnectionManagerImpl::RecoveryLooper()
{
    std::unique_lock<std::mutex> guard(lock);
    while (!stopping.wait_for(guard, 1s, [this] { return !running; })) {
        guard.unlock();
        Recover();
        guard.lock();
    }
}

Status ConnectionManager::GetNodeId(ConnectionId id, NodeId& node) const
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto it = impl_->nodeByConnection.find(id);
    if (it == impl_->nodeByConnection.end()) { return MissingPath(); }
    node = it->second;
    return Status::OK();
}

bool ConnectionManager::HasAvailableConnection(const PathRequest& request) const
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto group = impl_->connGroups.find(request.node);
    return impl_->running && group != impl_->connGroups.end() &&
           group->second.HasAvailableConnection(request);
}

bool ConnectionManager::SelectConnection(const PathRequest& request, ConnectionSelection& visit)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto group = impl_->connGroups.find(request.node);
    if (!impl_->running || group == impl_->connGroups.end()) {
        visit = {};
        return false;
    }
    return group->second.SelectConnection(request, visit);
}

bool ConnectionManager::SelectQP(ConnectionSelection& visit, const PathRequest& request,
                                 std::size_t batchIo, std::size_t& ioLimit, std::size_t& mtuBytes)
{
    visit.batchLimit = 0;
    std::lock_guard<std::mutex> guard(impl_->lock);
    return impl_->running && visit.connection &&
           visit.connection->SelectQP(visit, request, batchIo, ioLimit, mtuBytes);
}

Status ConnectionManager::ConsumeQPInflight(PathId path, std::size_t ioNum, bool& signaled)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto* qp = impl_->Lookup(path);
    if (!qp) { return MissingPath(); }
    return qp->ConsumeInflightIO(ioNum, signaled);
}

Status ConnectionManager::ReleaseQPInflight(PathId path, std::size_t ioNum)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto* qp = impl_->Lookup(path);
    if (!qp) { return MissingPath(); }
    return qp->ReleaseInflightIO(ioNum);
}

Status ConnectionManager::GetQPState(PathId path, ChannelState& state) const
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto* qp = impl_->Lookup(path);
    if (!qp) { return MissingPath(); }
    state = qp->channelState;
    return Status::OK();
}

Status ConnectionManager::UpdateQPState(PathId path, ChannelState state)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    auto* qp = impl_->Lookup(path);
    if (!qp) { return MissingPath(); }
    if (state == ChannelState::Draining) {
        if (qp->channelState != ChannelState::Active) {
            return Status::Error(StatusCode::RESOURCE_BUSY, "QP fault already reported");
        }
        qp->channelState = state;
    } else if (state == ChannelState::Failed && qp->Drained() &&
               qp->channelState == ChannelState::Draining) {
        qp->channelState = state;
    } else if (qp->channelState != state) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid QP transition");
    }
    return Status::OK();
}

}  // namespace kvclient
