// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// CM groups connections by Node and tracks IO credit per QP. Its background loops handle
// publication, KeepAlive, fault detection and connection retries.

#include <atomic>
#include <bitset>
#include <condition_variable>
#include <deque>
#include <limits>
#include <list>
#include <mutex>
#include <thread>
#include "kvclient/connection_manager.h"

namespace kvclient {

// CM tracks the IO budget and signaling count independently for each QP.
struct QPHandler {
    QpId id;
    bool isAdminQP;
    ChannelState channelState;
    std::size_t capacity;  // Configured qp.max.inflight.io for both data and admin QPs.
    std::size_t availableInflightIO;
    std::size_t unsignalWQENum;
    TimePoint lastSendTime;  // Time of the previous WQE send on this QP for KeepAlive.
    // A successful disk response can precede the last local SEND completion.
    std::shared_ptr<const std::atomic<bool>> cqDrained{};
    bool Drained() const noexcept
    {
        return availableInflightIO == capacity &&
               (!cqDrained || cqDrained->load(std::memory_order_acquire));
    }
    // Read available IOs for a new selection. A non-Active path contributes zero.
    std::size_t GetAvailableInflight() const;
    // Charge ioNum IOs after SGE encoding. Increment the per-QP command count once, set signaled
    // on the 128th charge and restart the count.
    Status ConsumeInflightIO(std::size_t ioNum, bool& signaled);
    // Restore exactly the IO count recorded in the response metadata.
    Status ReleaseInflightIO(std::size_t ioNum);
};
enum class ConnectionState { Connecting, Active, Standby, Failed, Deleting };

// One source and destination pair with the limits negotiated at connection setup.
struct Connection {
    ConnectionSpec spec;
    ConnectionState state;
    NegotiatedPath negotiation;
    // Build before publication. Keep the same elements at stable addresses while selected
    // or in flight, including during recovery.
    std::vector<QPHandler> qpHandlers;
    mutable std::size_t nextQp{};
    bool connected{};
    // Provider events may arrive before CM installs the new QP handlers.
    std::bitset<std::numeric_limits<QpId>::max() + 1U> earlyErrors{};
    // Retry Failed connections. An Active connection needs recovery when no data QP is
    // Active (M800 and M900), or when its configured M900 AdminQP is no longer Active.
    // Draining counts as inactive immediately. Exhausted IO credit alone does not.
    bool NeedReconnect() const;
    // Sum Active data QPs only. A dedicated admin QP has its own budget.
    std::size_t GetAvailableInflight() const;
    // Poll captured data QPs in order. Choose the first with room for batchIo,
    // otherwise the one with the most positive credit.
    bool SelectQP(ConnectionSelection&, const PathRequest&, std::size_t batchIo,
                  std::size_t& ioLimit, std::size_t& mtuBytes) const;
};
// All paths for one Node. CM owns their lifetime across selection and settlement.
struct ConnectionGroup {
    NodeId nodeId;
    Target nodeType;
    std::vector<std::shared_ptr<Connection>> connections;
    bool HasAvailableConnection(const PathRequest&) const;
    // Report data credit for a rescan without selecting a connection.
    bool HasAvailableConnection() const;
    // From a random start, select the Active primary with the most available IOs. Capture
    // eligible QPs for the visit. Keep a directed probe on its target connection.
    bool SelectConnection(const PathRequest&, ConnectionSelection&) const;
};
struct ConnectionManagerImpl {
    explicit ConnectionManagerImpl(Transport& t) : transport(t) {}
    TransportProvider* provider{};
    Transport& transport;
    ConnectionOptions config;
    // Track one candidate and its deadline across queueing and connection retries.
    struct PublishRound {
        SnapshotRef candidate;
        std::optional<TimePoint> firstSubmission;
        std::vector<NodeId> affected;
        bool published{};
    };
    // Keep the target alive while a first attempt or a deferred retry is queued.
    struct ConnectionTask {
        NodeId nodeId;
        std::shared_ptr<Connection> target;
        // Zero allows one immediate switch to a spare. Steps 1..N select
        // the next configured delay, saturating at the last interval.
        std::size_t backoffStep;
        TimePoint due;
    };
    std::list<SnapshotRef> snapshots;  // LRU of published snapshots.
    SnapshotRef latest;
    // The front stays queued through publication. Only the publisher consumes candidates.
    std::deque<SnapshotRef> pendingViews;
    StatusCode initialError{StatusCode::OK};
    std::unordered_map<NodeId, ConnectionGroup> connGroups;
    std::unordered_map<ConnectionId, NodeId> nodeByConnection;
    std::deque<ConnectionTask> connectionQueue;
    std::deque<ConnectionTask> reconnectionQueue;
    // Protect groups, live credits, ID mappings, queues and snapshot publication together.
    // The provider and Transport are always called outside this lock.
    std::mutex lock;
    std::condition_variable changed;
    std::condition_variable work;
    std::condition_variable stopping;
    bool running{};
    bool keepAlive{};
    ConnectionId nextId{1};
    std::vector<std::thread> pool;
    std::thread publisher;
    std::thread recovery;
    std::thread watcher;
    std::thread probes;

    ConnectionId AllocateId();
    Connection* Lookup(ConnectionId);
    QPHandler* Lookup(PathId);
    void ProcessQueue();
    void ProcessViews();
    Status UpdateView(SnapshotRef, std::unique_lock<std::mutex>&);
    void Recover();
    // Exchange primary/standby roles under lock only after the failed path is unused.
    bool PromoteStandby(ConnectionTask&);
    std::shared_ptr<Connection> MarkDraining(PathId);
    // Publish immediately if no connections are needed. Otherwise publish once every
    // affected Node has an Active primary or one second elapses from first submission.
    void CheckPublication(PublishRound&, TimePoint);
    // Ask the provider to connect the endpoint pair. Save the negotiated limits on success or
    // schedule a retry with backoff on failure.
    void RunConnectionTask(ConnectionTask);
    // Enable when keepAliveTimeout is positive and exceeds keepAliveInterval. Each interval,
    // submit a directed SubTask per idle Active QP with no IOs in flight, bypassing DHT.
    void KeepAliveLooper();
    // Block in WaitQPEvent and put affected QPs in Draining so new selections skip them.
    void QPErrorWatcher();
    // Stop new selections before retiring a path. A pending selection can still charge IO
    // even when all credits are free. Keep the path and its ID mapping until both pending
    // selections and charged commands drain, including on reconnect.
    void RecoveryLooper();
};

}  // namespace kvclient
