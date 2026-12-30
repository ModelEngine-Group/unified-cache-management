// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// InflightNodes tracks the instance Node budget and FIFO waiters. Workers reuse a Node entry or
// acquire credit. On contention they rescan admitted Nodes before considering a blocking wait.

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include "kvclient/base.h"

namespace kvclient {

// One Node credit covers all outstanding commands for this Node.
struct InflightNode {
    // Publish the preparation pin and open-group membership with the WQE count.
    // A last response cannot retire the Node between pinning and charging.
    static constexpr std::size_t kPreparing = std::size_t{1}
                                              << (std::numeric_limits<std::size_t>::digits - 1);
    static constexpr std::size_t kOpen = kPreparing >> 1;
    static constexpr std::size_t kCount = kOpen - 1;
    std::atomic<NodeId> nodeId{0};
    std::atomic<std::size_t> state{0};  // Zero means the slot can be reused.
    std::size_t WqeNum() const { return state.load() & kCount; }
    // Only the owning Worker reads or writes the ID. Other Workers inspect kOpen.
    std::optional<GroupId> sgeGroupId;
};

struct InflightNodes {
    using Node = std::shared_ptr<InflightNode>;
    // One Worker publishes slots per partition. Addresses and links stay stable
    // until shutdown, so response scanners never traverse a mutating container.
    struct Slot {
        Node node{std::make_shared<InflightNode>()};
        Slot* next{};
    };
    struct Partition {
        std::deque<Slot> storage;
        std::atomic<Slot*> head{nullptr};
        std::atomic<std::size_t> occupied{0};
    };
    std::deque<Partition> partitions;
    std::atomic<std::size_t> count{0};
    std::int32_t limit;  // IoLimits::maxInflightNode, -1 for unlimited.
    std::mutex waitLock;
    std::deque<std::condition_variable> available;  // Indexed by WorkerId.
    std::deque<WorkerId> waiters;

    // Only waiters and their wakeups need the queue lock.
    std::atomic<std::size_t> sleepers{0};
    std::condition_variable drained;
    // Installed before scanners start. Notify outside waitLock on every successful return.
    std::function<void(NodeId)> onWqeReturned;
    std::size_t Occupied(WorkerId) const;
    bool PinExisting(NodeId);
    void WaitDrained();

    // Return the current entry, or null if the Node has no credit.
    Node Get(NodeId) const;
    // Reuse or claim Node credit. Worker chooses blockingAcquire on each attempt.
    // Nonblocking contention leaves needSeal false and sends the Worker back to rescan.
    // Before parking, return with needSeal set if the number of Nodes outside unsealed SGEGroups
    // is less than the number of waiting Workers. Otherwise wait in FIFO order.
    Status Allocate(NodeId, WorkerId, bool blockingAcquire, bool& needSeal);
    // Record the unsealed SGEGroup and add command WQEs to an existing Node.
    Status AddNodeWQE(NodeId, GroupId, std::size_t) noexcept;
    // Clear the association with the newly sealed SGEGroup without decrementing WQE counts.
    void GroupSealed(WorkerId, GroupId) noexcept;
    // Settle commands on the original Node. Only a zero WQE count permits Node release.
    Status ReduceNodeWQE(NodeId, std::size_t) noexcept;
    // Release a zero-WQE Node and wake the first waiter. A missing Node needs no action.
    Status Release(NodeId);

private:
    bool TryCharge() noexcept;
    void ReturnCredit() noexcept;
    bool NeedSeal(WorkerId) const noexcept;
    void Publish(NodeId, Partition&);
};

}  // namespace kvclient
