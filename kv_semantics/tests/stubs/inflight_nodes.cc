// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "transport/inflight_nodes.h"

namespace kvclient {

// One Worker claims one Node. The response scanner can settle it during sealing.
InflightNodes::Node InflightNodes::Get(NodeId id) const
{
    if (partitions.empty()) { return {}; }
    auto* slot = partitions.front().head.load();
    return slot && slot->node->nodeId == id && count ? slot->node : nullptr;
}

std::size_t InflightNodes::Occupied(WorkerId worker) const
{
    return worker == 0 ? count.load() : 0;
}

bool InflightNodes::PinExisting(NodeId id) { return Get(id) != nullptr; }

Status InflightNodes::Allocate(NodeId id, WorkerId worker, bool, bool& needSeal)
{
    needSeal = false;
    if (worker != 0 || partitions.empty()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (Get(id)) { return Status::OK(); }
    if (count) { return {StatusCode::UNSUPPORTED, {}}; }
    auto& part = partitions.front();
    auto& slot = part.storage.emplace_back();
    slot.node->nodeId = id;
    part.head = &slot;
    count = 1;
    return Status::OK();
}

Status InflightNodes::AddNodeWQE(NodeId id, GroupId group, std::size_t n) noexcept
{
    std::lock_guard<std::mutex> guard(waitLock);
    auto node = Get(id);
    if (!node || !n) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    node->sgeGroupId = group;
    node->state += n;
    return Status::OK();
}

void InflightNodes::GroupSealed(WorkerId worker, GroupId group) noexcept
{
    std::lock_guard<std::mutex> guard(waitLock);
    if (!Occupied(worker)) { return; }
    auto& current = partitions[worker].head.load()->node->sgeGroupId;
    if (current == group) { current.reset(); }
}

Status InflightNodes::ReduceNodeWQE(NodeId id, std::size_t n) noexcept
{
    {
        std::lock_guard<std::mutex> guard(waitLock);
        auto node = Get(id);
        if (!node || !n || n > node->WqeNum()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        if ((node->state -= n) == 0) { count = 0; }
    }
    if (onWqeReturned) { onWqeReturned(id); }
    return Status::OK();
}

Status InflightNodes::Release(NodeId id)
{
    auto node = Get(id);
    if (node && node->WqeNum()) { return {StatusCode::RESOURCE_BUSY, {}}; }
    if (node) { count = 0; }
    return Status::OK();
}

void InflightNodes::WaitDrained() {}

}  // namespace kvclient
