// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// A snapshot pairs a versioned cluster view with its routes. CM publishes the snapshot and
// Scheduler retains it for the lifetime of the Task.

#include <optional>
#include <string>
#include <unordered_map>
#include "kvclient/base.h"
#include "kvclient/router.h"

namespace kvclient {

enum class ViewRole { Master, LocalSlaver, RemoteSlaver };
enum class ViewMode { Static, Dynamic };
enum class NodeState : std::uint32_t { Up, Down };
using SourceId = std::uint32_t;
// Published nodes use the same global ID as the snapshot membership lists.
struct NodeView {
    NodeId nodeId;
    Target nodeType;
    std::uint64_t nodeVersion;
    std::string viewServer;  // SourceConfig::name
    NodeState state;
    std::vector<NodeEndpoint> endpoints;
};
// The node directory and the member IDs for each KV namespace.
struct GlobalView {
    std::unordered_map<NodeId, NodeView> nodeViews;
    std::unordered_map<KvnsId, std::vector<NodeId>> kvnsViews;
};
// The master shares the merged view and epoch. Each client builds its own routes.
struct SharedView {
    GlobalEpoch globalEpoch;
    GlobalView view;  // Logical copy. Never put STL pointers in shared memory.
};
// The source name identifies the server. The target determines the view protocol.
struct SourceConfig {
    SourceId id;
    std::string name;
    Target target;
    std::vector<NodeEndpoint> seeds;
};
// Static mode uses staticView. Dynamic mode obtains views according to the client role.
struct ViewConfig {
    ViewMode mode;
    ViewRole role;
    std::vector<SourceConfig> sources;
    GlobalView staticView;
    std::size_t virtualNodes;
    std::chrono::minutes refreshInterval;
    std::chrono::minutes refreshTimeout;
    std::string masterFile{};  // Shared snapshot export or remote Master input.
    // Absent disables automatic exchange creation. An empty name selects process-local storage.
    std::optional<std::string> exchangeName{};
    RouterConfig routing{};
};

// Changes from the previous snapshot. updateViews contains nodes with changed endpoints.
struct SnapshotDiff {
    std::vector<NodeView> addViews;
    std::vector<NodeView> updateViews;
    std::vector<NodeId> deleteNodeIds;
};

// A task retains the same view and routing tables even if a newer version is published.
struct Snapshot {
    GlobalEpoch globalEpoch;
    GlobalView view;
    Router router;
    // Compute additions, endpoint changes and removals relative to previous for CM.
    Status Compare(const Snapshot& previous, SnapshotDiff& out) const;
    // Use the routes for this epoch. Each output position matches one input key.
    Status RouteKeys(KvnsId, Range<const ResolvedKey>, std::vector<NodeId>&) const;
    // Update the state of the specified node in the attached GlobalView.
    Status SetNodeViewState(NodeId, NodeState);
};
using SnapshotRef = std::shared_ptr<Snapshot>;

// ConnectionManager and Transport each register a listener with ViewManager.
class ViewListener {
public:
    // Allow a listener to be destroyed through its interface after notifications stop.
    virtual ~ViewListener() = default;
    // Receive the same candidate as the other listener. CM controls publication.
    virtual Status NotifyViewUpdate(SnapshotRef candidate) = 0;
};
}  // namespace kvclient
