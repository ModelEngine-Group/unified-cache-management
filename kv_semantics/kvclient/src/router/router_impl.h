// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Each snapshot owns a set of KVNS rings. Lookup combines the KVNS ID and the full key to
// locate a Node.

#include "kvclient/router.h"
#include <unordered_map>

namespace kvclient {

// Private routing state shared by readers of one snapshot.
struct RouterImpl {
    // One point on the ring and the physical node responsible for that position.
    struct VirtualNode {
        std::uint64_t position;
        NodeId node;
    };
    using Ring = std::vector<VirtualNode>;
    std::unordered_map<KvnsId, Ring> dhtViews;
    // Use the borrowed member list and configured virtual node count to build one KVNS ring.
    Status BuildRing(KvnsId, Range<const NodeId>, std::size_t virtualNodes);
    // Return the owner of a hash position on a nonempty ring, wrapping at the end.
    static NodeId Locate(const Ring&, std::uint64_t);
};

}  // namespace kvclient
