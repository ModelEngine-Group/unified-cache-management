// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdio>
#include <random>
#include <unordered_set>
#include "kvclient/router.h"
#include "view_manager_impl.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

namespace kvclient {
namespace {

using Clock = std::chrono::steady_clock;

Status Invalid(std::string message)
{
    return Status::Error(StatusCode::INVALID_ARGUMENT, std::move(message));
}

bool SameEndpoints(const NodeView& a, const NodeView& b)
{
    return a.nodeType == b.nodeType &&
           std::is_permutation(a.endpoints.begin(), a.endpoints.end(), b.endpoints.begin(),
                               b.endpoints.end(), SameEndpoint);
}

bool ValidView(const GlobalView& view)
{
    if (view.nodeViews.empty() || view.kvnsViews.empty()) { return false; }
    for (const auto& [id, node] : view.nodeViews) {
        if (id != node.nodeId || node.endpoints.empty()) { return false; }
        for (auto it = node.endpoints.begin(); it != node.endpoints.end(); ++it) {
            if (std::any_of(node.endpoints.begin(), it,
                            [&](const auto& ep) { return SameEndpoint(*it, ep); })) {
                return false;
            }
        }
    }
    for (const auto& entry : view.kvnsViews) {
        if (entry.second.empty()) { return false; }
        for (auto node : entry.second) {
            if (!view.nodeViews.count(node)) { return false; }
        }
    }
    return true;
}

NodeId GlobalNode(SourceId source, NodeId local)
{
    const auto name = std::to_string(source) + "_" + std::to_string(local);
    return XXH32(name.data(), name.size(), 0);
}

Status Fetch(ViewServer& server, const NodeEndpoint& ep, SourceView& out)
{
    auto previous = server.lastGood ? std::make_optional(server.lastGood->epoch) : std::nullopt;
    if (!server.adaptor) { return Invalid("no view adaptor"); }
    if (!ep.attrs.count("view.file")) {
        // Refresh from advertised nodes. File-backed adapters still read the source's configured
        // file.
        for (const auto& seed : server.config.seeds) {
            if (seed.attrs.count("view.file")) {
                return server.adaptor->GetAllView(seed, previous, out);
            }
        }
    }
    return server.adaptor->GetAllView(ep, previous, out);
}

Status MergeSources(ViewManagerImpl& manager, SharedView& shared)
{
    std::string epochs;
    Status missingSource = Status::OK();
    for (auto& server : manager.viewServers) {
        SourceView candidate{};
        // Each source shares its own deadline across its candidate endpoints.
        auto status = server.GetAllView(candidate, Clock::now() + manager.config.refreshTimeout);
        if (status.ok()) {
            server.lastGood = std::move(candidate);
        } else {
            std::fprintf(stderr, "kvclient: view source %u failed (%d)\n", server.config.id,
                         static_cast<int>(status.code));
            if (!server.lastGood) {
                if (missingSource.ok()) { missingSource = std::move(status); }
                continue;
            }
        }
        const auto& source = *server.lastGood;
        if (!epochs.empty()) { epochs.push_back(','); }
        epochs += std::to_string(source.id) + "_" + std::to_string(source.epoch);
    }
    // Refresh every source even on startup, but never publish an incomplete first view.
    if (!missingSource.ok()) { return missingSource; }
    shared.globalEpoch = XXH32(epochs.data(), epochs.size(), 0);
    if (manager.lastGlobalEpoch == shared.globalEpoch) { return Status::OK(); }
    for (const auto& server : manager.viewServers) {
        auto status = manager.AddView(*server.lastGood, shared.view);
        if (!status.ok()) { return status; }
    }
    return Status::OK();
}

}  // namespace

bool SameEndpoint(const NodeEndpoint& a, const NodeEndpoint& b)
{
    return a.ip == b.ip && a.port == b.port;
}

Status Snapshot::Compare(const Snapshot& previous, SnapshotDiff& out) const
{
    SnapshotDiff delta;
    for (const auto& [node, current] : view.nodeViews) {
        auto old = previous.view.nodeViews.find(node);
        if (old == previous.view.nodeViews.end()) {
            delta.addViews.push_back(current);
        } else if (!SameEndpoints(current, old->second)) {
            delta.updateViews.push_back(current);
        }
    }
    for (const auto& old : previous.view.nodeViews) {
        if (!view.nodeViews.count(old.first)) { delta.deleteNodeIds.push_back(old.first); }
    }
    out = std::move(delta);
    return Status::OK();
}

Status Snapshot::RouteKeys(KvnsId id, Range<const ResolvedKey> keys, std::vector<NodeId>& out) const
{
    return router.RouteKeys(id, keys, out);
}

Status Snapshot::SetNodeViewState(NodeId node, NodeState state)
{
    auto it = view.nodeViews.find(node);
    if (it == view.nodeViews.end()) { return Status::Error(StatusCode::NOT_FOUND, "unknown node"); }
    it->second.state = state;
    return Status::OK();
}

Status ViewServer::GetAllView(SourceView& out, TimePoint deadline)
{
    thread_local std::mt19937 random(std::random_device{}());
    std::vector<const NodeEndpoint*> candidates;
    if (lastGood) {
        // Each Node gets one place in the shuffle, independent of its port count.
        std::vector<const NodeView*> nodes;
        nodes.reserve(lastGood->view.nodeViews.size());
        for (const auto& item : lastGood->view.nodeViews) { nodes.push_back(&item.second); }
        std::shuffle(nodes.begin(), nodes.end(), random);
        for (const auto* node : nodes) {
            for (const auto& ep : node->endpoints) { candidates.push_back(&ep); }
        }
    } else {
        for (const auto& ep : config.seeds) { candidates.push_back(&ep); }
        std::shuffle(candidates.begin(), candidates.end(), random);
    }
    auto failure = Status::Error(StatusCode::NOT_FOUND, "no view endpoint");
    for (auto* ep : candidates) {
        if (Clock::now() >= deadline) { break; }
        SourceView next{};
        try {
            failure = Fetch(*this, *ep, next);
        } catch (...) {
            failure = Status::Error(StatusCode::IO_ERROR, "view source threw");
        }
        if (Clock::now() >= deadline) { break; }
        if (!failure.ok()) { continue; }
        if (lastGood && next.epoch == lastGood->epoch) {
            out = *lastGood;
            return Status::OK();
        }
        if ((lastGood && next.epoch < lastGood->epoch) || !ValidView(next.view)) {
            failure = Invalid("invalid or stale source view");
            continue;
        }
        next.id = config.id;
        for (auto& item : next.view.nodeViews) {
            item.second.viewServer = config.name;
            item.second.nodeType = config.target;
        }
        out = std::move(next);
        return Status::OK();
    }
    if (Clock::now() >= deadline) {
        return Status::Error(StatusCode::TIMEOUT, "view refresh timed out");
    }
    return failure;
}

Status ViewManagerImpl::AddView(const SourceView& source, GlobalView& merged)
{
    std::unordered_map<NodeId, NodeId> mapping;
    for (const auto& [id, node] : source.view.nodeViews) {
        const auto global = GlobalNode(source.id, id);
        auto [it, inserted] = merged.nodeViews.emplace(global, node);
        if (!inserted) { return Invalid("duplicate global node ID"); }
        it->second.nodeId = global;
        mapping.emplace(id, global);
    }
    for (const auto& [kvns, members] : source.view.kvnsViews) {
        auto& nodes = merged.kvnsViews[kvns];
        for (auto node : members) {
            auto it = mapping.find(node);
            if (it == mapping.end()) { return Invalid("missing source node"); }
            nodes.push_back(it->second);
        }
    }
    return Status::OK();
}

Status ViewManagerImpl::Build(const SharedView& shared, SnapshotRef& out)
{
    if (!ValidView(shared.view)) { return Invalid("incomplete view"); }
    auto snapshot = std::make_shared<Snapshot>();
    snapshot->globalEpoch = shared.globalEpoch;
    snapshot->view = shared.view;
    auto status = Router::BuildConfigured(snapshot->view, config.virtualNodes, config.routing,
                                          snapshot->router);
    if (!status.ok()) { return status; }
    out = std::move(snapshot);
    return Status::OK();
}

Status ViewManagerImpl::Refresh()
{
    SharedView shared{};
    Status status;
    if (config.mode == ViewMode::Static) {
        shared.view = config.staticView;
    } else if (config.role == ViewRole::LocalSlaver) {
        status = local->Read(shared, lastGlobalEpoch);
    } else if (config.role == ViewRole::RemoteSlaver) {
        status = ImportView(config.masterFile, shared);
    } else {
        status = MergeSources(*this, shared);
    }
    if (!status.ok() || lastGlobalEpoch == shared.globalEpoch) { return status; }
    SnapshotRef snapshot;
    status = Build(shared, snapshot);
    if (!status.ok()) { return status; }
    if (config.role == ViewRole::Master) {
        if (local) {
            status = local->Publish(shared);
            if (!status.ok()) { return status; }
        }
        if (!config.masterFile.empty()) {
            status = ExportView(config.masterFile, shared);
            if (!status.ok()) { return status; }
        }
    }
    // The same immutable routing table is shared by both listeners. CM alone
    // controls when this version becomes visible to task admission.
    for (auto* listener : listeners) {
        status = listener->NotifyViewUpdate(snapshot);
        if (!status.ok()) { return status; }
    }
    lastGlobalEpoch = shared.globalEpoch;
    return Status::OK();
}

void ViewManagerImpl::ViewLooper()
{
    std::unique_lock<std::mutex> guard(lock);
    while (!wake.wait_for(guard, config.refreshInterval, [this] { return !running; })) {
        guard.unlock();
        try {
            const auto status = Refresh();
            if (!status.ok()) {
                std::fprintf(stderr, "kvclient: view refresh failed (%d)\n",
                             static_cast<int>(status.code));
            }
        } catch (...) {
            std::fputs("kvclient: view refresh threw\n", stderr);
        }
        guard.lock();
    }
}

ViewManager::ViewManager(std::unique_ptr<LocalViewExchange> local)
    : impl_(std::make_unique<ViewManagerImpl>(std::move(local)))
{
}
ViewManager::~ViewManager() { Stop(); }

Status ViewManager::Init(const ViewConfig& config)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (impl_->running) { return Status::Error(StatusCode::RESOURCE_BUSY, "view manager running"); }
    if (!config.virtualNodes) { return Invalid("zero virtual nodes"); }
    std::vector<ViewServer> sources;
    if (config.mode == ViewMode::Dynamic) {
        if (config.refreshInterval.count() <= 0 || config.refreshTimeout.count() <= 0) {
            return Invalid("invalid refresh interval or timeout");
        }
        if (config.role == ViewRole::Master) {
            if (config.sources.empty()) { return Invalid("view Master needs sources"); }
            std::unordered_set<std::string> names;
            std::unordered_set<SourceId> ids;
            for (const auto& source : config.sources) {
                if (source.seeds.empty() || source.name.empty() ||
                    !names.insert(source.name).second || !ids.insert(source.id).second) {
                    return Invalid("duplicate or incomplete view source");
                }
                ViewServer server{source, {}, {}};
                if (source.target == Target::M800) {
                    server.adaptor = std::make_unique<DPUViewAdaptor>();
                } else {
                    server.adaptor = std::make_unique<ASUViewAdaptor>();
                }
                sources.push_back(std::move(server));
            }
            std::sort(sources.begin(), sources.end(),
                      [](const auto& a, const auto& b) { return a.config.id < b.config.id; });
        } else if (config.role == ViewRole::LocalSlaver && !impl_->injected &&
                   !config.exchangeName) {
            return Invalid("local view exchange required");
        } else if (config.role == ViewRole::RemoteSlaver && config.masterFile.empty()) {
            return Invalid("remote Master snapshot path required");
        }
    }
    std::unique_ptr<LocalViewExchange> configured;
    if (!impl_->injected && config.exchangeName && config.role != ViewRole::RemoteSlaver) {
        configured = std::make_unique<LocalViewExchange>(*config.exchangeName);
    }
    impl_->config = config;
    if (!impl_->injected) { impl_->local = std::move(configured); }
    impl_->viewServers = std::move(sources);
    impl_->listeners.clear();
    impl_->lastGlobalEpoch.reset();
    impl_->configured = true;
    return Status::OK();
}

Status ViewManager::RegisterViewUpdateListener(ViewListener& listener)
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (!impl_->configured) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "missing view configuration");
    }
    if (impl_->running) { return Status::Error(StatusCode::RESOURCE_BUSY, "view manager running"); }
    auto& list = impl_->listeners;
    if (std::find(list.begin(), list.end(), &listener) == list.end()) { list.push_back(&listener); }
    return Status::OK();
}

Status ViewManager::Start()
{
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (!impl_->configured) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "missing view configuration");
    }
    if (impl_->running) { return Status::Error(StatusCode::RESOURCE_BUSY, "view manager running"); }
    try {
        auto status = impl_->Refresh();
        if (!status.ok()) { return status; }
        impl_->running = true;
        if (impl_->config.mode == ViewMode::Dynamic) {
            impl_->looper = std::thread(&ViewManagerImpl::ViewLooper, impl_.get());
        }
        return Status::OK();
    } catch (...) {
        impl_->running = false;
        return Status::Error(StatusCode::INTERNAL_ERROR, "cannot start view management");
    }
}

Status ViewManager::Stop()
{
    {
        std::lock_guard<std::mutex> guard(impl_->lock);
        impl_->running = false;
    }
    impl_->wake.notify_all();
    if (impl_->looper.joinable()) { impl_->looper.join(); }
    std::lock_guard<std::mutex> guard(impl_->lock);
    impl_->listeners.clear();
    if (!impl_->injected) { impl_->local.reset(); }
    impl_->configured = false;
    return Status::OK();
}

}  // namespace kvclient
