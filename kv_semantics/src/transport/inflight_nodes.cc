// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "inflight_nodes.h"

namespace kvclient {

static_assert(std::atomic<std::size_t>::is_always_lock_free &&
              std::atomic<NodeId>::is_always_lock_free);

InflightNodes::Node InflightNodes::Get(NodeId id) const
{
    if (partitions.empty()) { return {}; }
    const auto& part = partitions[id % partitions.size()];
    for (auto* slot = part.head.load(); slot; slot = slot->next) {
        if (slot->node->nodeId != id) { continue; }
        // The slot may have held this ID in a previous round. Retain it and
        // recheck its identity after observing the newly published state.
        auto node = slot->node;
        if (node->state && node->nodeId == id) { return node; }
    }
    return {};
}

std::size_t InflightNodes::Occupied(WorkerId worker) const
{
    return partitions.at(worker).occupied.load();
}

bool InflightNodes::PinExisting(NodeId id)
{
    const auto node = Get(id);
    if (!node) { return false; }
    auto state = node->state.load();
    while (state) {
        if (node->state.compare_exchange_weak(state, state | InflightNode::kPreparing)) {
            return true;
        }
    }
    return false;
}

bool InflightNodes::TryCharge() noexcept
{
    auto used = count.load();
    while (limit < 0 || used < static_cast<std::size_t>(limit)) {
        if (count.compare_exchange_weak(used, used + 1)) { return true; }
    }
    return false;
}

void InflightNodes::ReturnCredit() noexcept
{
    auto used = count.load();
    while (!count.compare_exchange_weak(used, used - 1)) {}
    if (!sleepers.load()) { return; }
    std::lock_guard guard(waitLock);
    if (!count) { drained.notify_all(); }
    if (!waiters.empty()) { available[waiters.front()].notify_one(); }
}

bool InflightNodes::NeedSeal(WorkerId worker) const noexcept
{
    std::size_t outside = 0;
    bool canSeal = false;
    for (WorkerId i = 0; i < partitions.size(); ++i) {
        for (auto* slot = partitions[i].head.load(); slot; slot = slot->next) {
            const auto state = slot->node->state.load();
            if (!state) { continue; }
            if (!(state & InflightNode::kOpen)) {
                ++outside;
            } else if (i == worker) {
                canSeal = true;
            }
        }
    }
    return canSeal && outside < waiters.size() + 1;
}

void InflightNodes::Publish(NodeId id, Partition& part)
{
    // The sole producer reuses retired storage up to the peak concurrent Node
    // count. A borrowed handle must keep its original identity until released.
    auto* slot = part.head.load();
    while (slot && (slot->node->state || slot->node.use_count() != 1)) { slot = slot->next; }
    if (!slot) {
        slot = &part.storage.emplace_back();
        slot->next = part.head.load();
        part.head.store(slot);
    }
    auto& node = *slot->node;
    node.nodeId = id;
    node.sgeGroupId.reset();
    ++part.occupied;
    node.state.store(InflightNode::kPreparing);
}

Status InflightNodes::Allocate(NodeId id, WorkerId worker, bool blocking, bool& needSeal)
{
    needSeal = false;
    if (worker >= partitions.size() || id % partitions.size() != worker || limit == 0 ||
        limit < -1) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (PinExisting(id)) { return Status::OK(); }

    bool charged = !sleepers.load() && TryCharge();
    if (charged && sleepers.load()) {
        // A waiter may have queued before our CAS took a newly returned credit.
        ReturnCredit();
        charged = false;
    }
    if (!charged) {
        if (!blocking) { return {StatusCode::RESOURCE_BUSY, {}}; }
        std::unique_lock guard(waitLock);
        if (!waiters.empty() || !TryCharge()) {
            if (NeedSeal(worker)) {
                needSeal = true;
                return {StatusCode::RESOURCE_BUSY, {}};
            }
            waiters.push_back(worker);
            // Publish interest before checking the predicate. A return racing
            // with enqueue will either wake us or be seen by TryCharge.
            ++sleepers;
            available.at(worker).wait(guard,
                                      [&] { return waiters.front() == worker && TryCharge(); });
            waiters.pop_front();
            --sleepers;
            if (!waiters.empty()) { available[waiters.front()].notify_one(); }
        }
    }

    try {
        Publish(id, partitions[worker]);
    } catch (...) {
        ReturnCredit();
        throw;
    }
    return Status::OK();
}

Status InflightNodes::AddNodeWQE(NodeId id, GroupId group, std::size_t n) noexcept
{
    if (partitions.empty() || !n) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    auto node = Get(id);
    if (!node) { return {StatusCode::NOT_FOUND, {}}; }
    auto state = node->state.load();
    while (state) {
        const auto current = state & InflightNode::kCount;
        if (n > InflightNode::kCount - current) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        if (node->state.compare_exchange_weak(state, (current + n) | InflightNode::kOpen)) {
            node->sgeGroupId = group;
            return Status::OK();
        }
    }
    return {StatusCode::NOT_FOUND, {}};
}

void InflightNodes::GroupSealed(WorkerId worker, GroupId group) noexcept
{
    if (worker >= partitions.size()) { return; }
    for (auto* slot = partitions[worker].head.load(); slot; slot = slot->next) {
        auto& node = *slot->node;
        if (node.sgeGroupId == group) {
            node.sgeGroupId.reset();
            node.state.fetch_and(~InflightNode::kOpen);
        }
    }
}

Status InflightNodes::ReduceNodeWQE(NodeId id, std::size_t n) noexcept
{
    if (partitions.empty() || !n) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    auto node = Get(id);
    if (!node) { return {StatusCode::NOT_FOUND, {}}; }
    auto state = node->state.load();
    for (;;) {
        const auto current = state & InflightNode::kCount;
        if (n > current) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        const auto next = n == current ? state & InflightNode::kPreparing : state - n;
        if (!node->state.compare_exchange_weak(state, next)) { continue; }
        if (!next) {
            --partitions[id % partitions.size()].occupied;
            ReturnCredit();
        }
        break;
    }
    if (onWqeReturned) { onWqeReturned(id); }
    return Status::OK();
}

Status InflightNodes::Release(NodeId id)
{
    auto node = Get(id);
    if (!node) { return Status::OK(); }
    const auto old = node->state.fetch_and(~InflightNode::kPreparing);
    if (old & InflightNode::kCount) { return {StatusCode::RESOURCE_BUSY, {}}; }
    if (old == InflightNode::kPreparing) {
        --partitions[id % partitions.size()].occupied;
        ReturnCredit();
    }
    return Status::OK();
}

void InflightNodes::WaitDrained()
{
    std::unique_lock guard(waitLock);
    ++sleepers;
    drained.wait(guard, [this] { return count == 0; });
    --sleepers;
}

}  // namespace kvclient
