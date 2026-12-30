// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include "kvclient/router.h"
#include "view/view_manager_impl.h"

namespace kvclient {

bool SameEndpoint(const NodeEndpoint& a, const NodeEndpoint& b)
{
    return a.ip == b.ip && a.port == b.port;
}

Status Snapshot::Compare(const Snapshot& previous, SnapshotDiff& out) const
{
    out = {};
    for (const auto& [id, node] : view.nodeViews) {
        const auto old = previous.view.nodeViews.find(id);
        if (old == previous.view.nodeViews.end()) {
            out.addViews.push_back(node);
        } else if (old->second.nodeType != node.nodeType ||
                   !std::is_permutation(node.endpoints.begin(), node.endpoints.end(),
                                        old->second.endpoints.begin(), old->second.endpoints.end(),
                                        SameEndpoint)) {
            out.updateViews.push_back(node);
        }
    }
    for (const auto& old : previous.view.nodeViews) {
        if (!view.nodeViews.count(old.first)) { out.deleteNodeIds.push_back(old.first); }
    }
    return Status::OK();
}

Status Snapshot::RouteKeys(KvnsId id, Range<const ResolvedKey> keys, std::vector<NodeId>& out) const
{
    return router.RouteKeys(id, keys, out);
}

Status Snapshot::SetNodeViewState(NodeId node, NodeState state)
{
    const auto it = view.nodeViews.find(node);
    if (it == view.nodeViews.end()) { return {StatusCode::NOT_FOUND, {}}; }
    it->second.state = state;
    return Status::OK();
}

// Publish once to the registered listeners without starting background refresh or view IO.
ViewManager::ViewManager(std::unique_ptr<LocalViewExchange> local)
    : impl_(std::make_unique<ViewManagerImpl>(std::move(local)))
{
}
ViewManager::~ViewManager() = default;

Status ViewManager::Init(const ViewConfig& config)
{
    impl_->config = config;
    impl_->configured = true;
    return Status::OK();
}

Status ViewManager::RegisterViewUpdateListener(ViewListener& listener)
{
    if (!impl_->configured) { return {StatusCode::NOT_INITIALIZED, {}}; }
    impl_->listeners.push_back(&listener);
    return Status::OK();
}

Status ViewManager::Start()
{
    if (!impl_->configured) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (impl_->config.mode != ViewMode::Static) { return {StatusCode::UNSUPPORTED, {}}; }
    auto candidate = std::make_shared<Snapshot>();
    candidate->view = impl_->config.staticView;
    auto status = Router::Build(candidate->view, impl_->config.virtualNodes, candidate->router);
    if (!status.ok()) { return status; }
    for (auto* listener : impl_->listeners) {
        status = listener->NotifyViewUpdate(candidate);
        if (!status.ok()) { return status; }
    }
    return Status::OK();
}

Status ViewManager::Stop()
{
    impl_->listeners.clear();
    impl_->configured = false;
    return Status::OK();
}

}  // namespace kvclient
