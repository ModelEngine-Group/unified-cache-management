// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// ViewManager merges source views and builds routes for each new epoch. It sends the same
// candidate snapshot to ConnectionManager and Transport.

#include <optional>
#include "kvclient/view.h"

namespace kvclient {

struct LocalViewExchangeImpl;

// Local clients exchange view data. Routing tables are built within each process.
class LocalViewExchange final {
public:
    // Own the local exchange state independently of the snapshots built from it.
    LocalViewExchange();
    explicit LocalViewExchange(std::string name);
    // Release the exchange after local readers and publishers stop.
    ~LocalViewExchange();
    // Make the merged membership and epoch available to local readers on behalf of the master.
    Status Publish(const SharedView&);
    // Read the epoch and matching membership together. If knownEpoch matches,
    // return just that epoch with an empty view, without reading the membership.
    Status Read(SharedView&, std::optional<GlobalEpoch> knownEpoch = std::nullopt);

private:
    std::unique_ptr<LocalViewExchangeImpl> impl_;
};

struct ViewManagerImpl;

// Each KVClient instance has one ViewManager. CM publishes its candidate snapshots.
class ViewManager final {
public:
    // Take ownership of an optional exchange. Otherwise use the view configuration at Init.
    explicit ViewManager(std::unique_ptr<LocalViewExchange> local = nullptr);
    // Release the source state after view updates stop.
    ~ViewManager();
    // Configure the static membership or the dynamic sources, role and refresh settings.
    Status Init(const ViewConfig&);
    // Borrow a listener through Stop so that it receives the first and subsequent candidates.
    Status RegisterViewUpdateListener(ViewListener&);
    // After both registrations, deliver the first candidate and start periodic dynamic refresh.
    Status Start();
    // Stop and join the refresh thread before releasing listeners and configured exchange state.
    Status Stop();

private:
    std::unique_ptr<ViewManagerImpl> impl_;
};

}  // namespace kvclient
