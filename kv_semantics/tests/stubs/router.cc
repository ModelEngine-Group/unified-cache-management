// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// Pin each namespace to its first member. No hashing or virtual nodes.
#include "kvclient/router.h"
#include "kvclient/view.h"

namespace kvclient {

struct RouterImpl {
    std::unordered_map<KvnsId, NodeId> first;
};

Router::Router() noexcept = default;
Router::~Router() = default;

Status Router::BuildConfigured(const GlobalView& view, std::size_t virtualNodes,
                               const RouterConfig&, Router& out)
{
    return Build(view, virtualNodes, out);
}

Status Router::Build(const GlobalView& view, std::size_t, Router& out)
{
    if (view.kvnsViews.empty()) {
        return {view.nodeViews.empty() ? StatusCode::NOT_FOUND : StatusCode::INVALID_ARGUMENT, {}};
    }
    auto state = std::make_unique<RouterImpl>();
    for (const auto& [id, nodes] : view.kvnsViews) {
        if (nodes.empty()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        state->first.emplace(id, nodes.front());
    }
    out.impl_ = std::move(state);
    return Status::OK();
}

Status Router::RouteKeys(KvnsId id, Range<const ResolvedKey> keys, std::vector<NodeId>& out) const
{
    if (!impl_) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (keys.size && !keys.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    const auto it = impl_->first.find(id);
    if (it == impl_->first.end()) { return {StatusCode::NOT_FOUND, {}}; }
    out.assign(keys.size, it->second);
    return Status::OK();
}

}  // namespace kvclient
