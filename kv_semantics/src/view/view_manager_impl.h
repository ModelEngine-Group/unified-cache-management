// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// View servers fetch source epochs and membership. ViewManager merges them, builds the snapshot
// and notifies both listeners when the epoch changes.

#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include "kvclient/view_manager.h"

namespace kvclient {

// Compare the IP address and port of two node endpoints.
bool SameEndpoint(const NodeEndpoint& a, const NodeEndpoint& b);

// Source nodes and KVNS membership use local IDs until AddView maps both to global IDs.
struct SourceView {
    SourceId id;
    std::uint64_t epoch;
    GlobalView view;
};

Status ExportView(const std::string& path, const SharedView&);
Status ImportView(const std::string& path, SharedView&,
                  std::optional<GlobalEpoch> knownEpoch = std::nullopt);

// Each ViewServer owns the adaptor for its configured source protocol.
class ViewAdaptor {
public:
    // Release protocol resources through the common adaptor interface.
    virtual ~ViewAdaptor() = default;
    // Fetch the view and epoch from one endpoint. Supply previousEpoch when available.
    virtual Status GetAllView(const NodeEndpoint&, std::optional<std::uint64_t> previousEpoch,
                              SourceView&) = 0;
};
// Read an M800 view through the DPU adaptor.
class DPUViewAdaptor final : public ViewAdaptor {
    // Return M800 node metadata and the source epoch from the configured endpoint.
    Status GetAllView(const NodeEndpoint&, std::optional<std::uint64_t>, SourceView&) override;
};
// Use the native view protocol to read an M900 view.
class ASUViewAdaptor final : public ViewAdaptor {
    // Return M900 node metadata and the source epoch from the chosen native endpoint.
    Status GetAllView(const NodeEndpoint&, std::optional<std::uint64_t>, SourceView&) override;
};
// Maintain the candidate addresses and most recent successful view for one source.
struct ViewServer {
    SourceConfig config;
    std::optional<SourceView> lastGood;  // Retain this source when every endpoint fails.
    std::unique_ptr<ViewAdaptor> adaptor;
    // Try candidates in order within the refresh deadline. On failure, retain lastGood.
    Status GetAllView(SourceView&, TimePoint deadline);
};
// Per-instance refresh state. Own the local exchange and borrow the listeners.
struct ViewManagerImpl {
    explicit ViewManagerImpl(std::unique_ptr<LocalViewExchange> exchange)
        : injected(exchange != nullptr), local(std::move(exchange))
    {
    }
    const bool injected;  // Keep an injected exchange across Stop/Init cycles.
    std::unique_ptr<LocalViewExchange> local;
    ViewConfig config;
    std::vector<ViewServer> viewServers;
    std::vector<ViewListener*> listeners;
    std::optional<GlobalEpoch> lastGlobalEpoch;
    std::mutex lock;
    std::condition_variable wake;
    bool configured{};
    bool running{};
    std::thread looper;
    // Refresh dynamic membership at the configured interval until Stop.
    void ViewLooper();
    // Merge source nodes and KVNS member lists using the same global NodeId mapping.
    // Derive each global ID with xxHash32 from the source ID and local node ID.
    Status AddView(const SourceView&, GlobalView&);
    // Build the candidate snapshot's own KVNS rings from the merged membership.
    Status Build(const SharedView&, SnapshotRef&);
    // Obtain the view for the configured mode and role. Notify CM and Transport of the
    // same candidate on the first view or an epoch change.
    Status Refresh();
};

}  // namespace kvclient
