// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Router builds per-KVNS routes for each snapshot and returns Node IDs in input order.

#include "kvclient/base.h"

namespace kvclient {

struct GlobalView;

struct RouterImpl;

enum class RouterType { RingHash, Maglev, ContiguousBlockAffinity, BatchTopKAffinity };

// Options shared by the namespaces of one client. ViewConfig carries the ring size.
struct RouterConfig {
    RouterType type{RouterType::RingHash};
    RouterType fullSpreadType{RouterType::RingHash};
    std::size_t maglevTableSize{65537};
    std::size_t blockCount{1};
    std::size_t topK{1};
};

// A Router serves a single snapshot version. Readers share its completed routing tables.
class Router final {
public:
    // An empty Router returns NOT_INITIALIZED until Build succeeds.
    Router() noexcept;
    // Build the KVNS rings before publishing the snapshot. Failure leaves out unchanged.
    static Status Build(const GlobalView&, std::size_t virtualNodes, Router& out);
    // Release all per-namespace tables owned by this Router.
    ~Router();
    // Hash each key together with its KVNS ID, then return NodeIds in input order.
    // Fail when the namespace has no usable routing table.
    Status RouteKeys(KvnsId, Range<const ResolvedKey>, std::vector<NodeId>&) const;

private:
    friend struct ViewManagerImpl;
    static Status BuildConfigured(const GlobalView&, std::size_t virtualNodes, const RouterConfig&,
                                  Router& out);
    std::unique_ptr<RouterImpl> impl_;
};

}  // namespace kvclient
