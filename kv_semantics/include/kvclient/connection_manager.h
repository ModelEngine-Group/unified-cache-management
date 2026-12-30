// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// ConnectionManager reconciles connections with each view and publishes snapshots to Scheduler.
// It selects paths for SendPipeline, accounts for QP credits and recovers failed connections.

#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
#include "kvclient/base.h"
#include "kvclient/view.h"

namespace kvclient {

class TransportProvider;
class Transport;
struct Connection;
struct QPHandler;

// Identify the original QP for both normal responses and local error responses.
struct PathId {
    ConnectionId connId;
    QpId qpId;
};
// CM assigns the connection ID and supplies both endpoints to the provider.
struct ConnectionSpec {
    ConnectionId id;
    NodeId node;
    Target target;
    SourceEndpoint source;
    NodeEndpoint destination;
};
// The provider returns the actual queue count and the limits used for batching.
struct NegotiatedPath {
    // IDs are contiguous from zero. On M900 with AdminQP enabled, the total
    // includes the admin queue at index zero. At least one data QP is required.
    std::size_t qpCount{};
    std::size_t mtuBytes{};
    std::unordered_map<Command, std::size_t> maxIo;
};
enum class ChannelState { Active, Draining, Failed };
// One visit owns the selection from connection choice through submission. Worker can
// pass it back to SendPipeline, but only CM and SendPipeline can access the path.
class ConnectionSelection final {
public:
    ConnectionSelection() = default;
    ConnectionSelection(ConnectionSelection&&) noexcept = default;
    ConnectionSelection& operator=(ConnectionSelection&&) noexcept = default;

private:
    friend class ConnectionManager;
    friend struct ConnectionGroup;
    friend struct Connection;
    friend class SendPipeline;
    // SelectConnection pins the original handlers across Node waits and rescans.
    std::shared_ptr<const Connection> connection;
    std::vector<const QPHandler*> availableQps;
    PathId id{};
    // Only GetBatchLimit sets a positive limit for submission on this path.
    std::size_t batchLimit{};
};
// A business command names a Node. A directed KeepAlive also identifies its original path.
struct PathRequest {
    NodeId node;
    Command command;
    std::optional<PathId> keepAliveTarget;
};

struct ConnectionManagerImpl;

class ConnectionManager final : public ViewListener {
public:
    // Borrow Transport for directed KeepAlive throughout the instance lifetime.
    explicit ConnectionManager(Transport&);
    // Release the CM instance after its loops and consumers stop using its paths.
    ~ConnectionManager() override;
    // Borrow the selected provider through Stop, including recovery and final disconnects.
    Status Start(const ConnectionOptions&, TransportProvider&);
    // Join the KeepAlive producer before Transport stops accepting tasks.
    void Quiesce() noexcept;
    // Stop CM background work and close managed connections after outstanding users finish.
    Status Stop();
    // Compare the candidate with the current snapshot. Connect new endpoints and retire removed
    // paths. Start the publication window at the first connection submission.
    Status NotifyViewUpdate(SnapshotRef) override;
    // Read published snapshots only. Return NOT_FOUND immediately when the requested
    // epoch is missing or no version has yet been published for kv::kInvalidEpoch.
    Status GetSnapshot(std::uint64_t epoch, SnapshotRef&) const;
    // Map the connection recorded in WriteRsp to its Node for WQE accounting.
    Status GetNodeId(ConnectionId, NodeId&) const;
    // Check a Node for a rescan without selecting a path or consuming credits.
    bool HasAvailableConnection(const PathRequest&) const;
    // Select before Node admission. Return the chosen connection and the QPs eligible at that
    // instant. A directed probe stays on its original connection.
    bool SelectConnection(const PathRequest&, ConnectionSelection&);
    // Invalidate any previous batch limit. Choose by live credit against batchIo without
    // rechecking state or charging. Record the path and return min(disk limit, QP credit)
    // and the negotiated MTU in bytes.
    // On M900 with AdminQP, use it for Exist, Delete, GetCustomInfo and KeepAlive.
    // Otherwise probes use their target QP.
    bool SelectQP(ConnectionSelection&, const PathRequest&, std::size_t batchIo,
                  std::size_t& ioLimit, std::size_t& mtuBytes);
    // Charge real IOs on the captured QP even if it has entered Draining. Set signaled
    // on every 128th charged command on this QP.
    Status ConsumeQPInflight(PathId, std::size_t ioNum, bool& signaled);
    // Apply a single settlement to the original QP using the IO count stored with the command.
    Status ReleaseQPInflight(PathId, std::size_t ioNum);
    // Report the state of the specified QP on its owning connection.
    Status GetQPState(PathId, ChannelState&) const;
    // Exclude a draining QP from new selections while existing commands settle.
    // Only the first Active-to-Draining caller initiates error handling. Later callers get
    // RESOURCE_BUSY.
    Status UpdateQPState(PathId, ChannelState);

private:
    friend class KvClientInstance;
    // Only Init waits for the first publication, before starting the Scheduler.
    Status WaitForInitialPublication() const;
    std::unique_ptr<ConnectionManagerImpl> impl_;
};

}  // namespace kvclient
