// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// InflightNodes tracks the instance Node budget and FIFO waiters. Workers reuse a Node entry or
// acquire credit. On contention they rescan admitted Nodes before considering a blocking wait.

#include "kvclient/base.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace kvclient {

// One Node credit covers all outstanding commands for this Node.
struct InflightNode {
    NodeId nodeId;
    std::atomic<std::size_t> wqeNum{0};
    // Workers scanning before a wait use this ID to exclude Nodes in unsealed SGEGroups.
    std::optional<GroupId> sgeGroupId;
};

struct InflightNodes {
    using Node = std::shared_ptr<InflightNode>;
    // Partition by NodeId modulo the Worker count.
    std::vector<std::unordered_map<NodeId, Node>> partitions;
    std::atomic<std::size_t> count{0};
    std::int32_t limit;  // IoLimits::maxInflightNode, -1 for unlimited.
    std::mutex waitLock;
    std::deque<std::condition_variable> available;  // Indexed by WorkerId.
    std::deque<WorkerId> waiters;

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
};

}  // namespace kvclient
