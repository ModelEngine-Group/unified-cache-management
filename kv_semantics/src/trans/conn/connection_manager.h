/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>
#include "kv_transport.h"
#include "kv_types.h"
#include "proto/kv_protocol.h"
#include "trans_provider.h"

namespace kv {

using ConnectionHandle = void*;

enum class RoutingPolicy : std::uint8_t {
    ROUND_ROBIN,
    LEAST_LOADED,
};

class ConnectionChannel;
class ConnectionGroup;
struct ScatterGatherEntry;

class ConnectionManager {
public:
    ConnectionManager(TransProvider& provider, const std::string& localIp, std::uint32_t timeout,
                      std::uint32_t maxErrorCount = 2, std::int32_t deviceId = -1);
    ~ConnectionManager();

    Status AddGroup(const NodeEndpoint& endpoint, std::uint32_t qp_num);
    Status Shutdown();

    // Two-level failover selection: candidates in groups other than the
    // excluded channels' groups are preferred; same-group non-excluded
    // channels are the fallback. Exclusion uses channel object identity;
    // shared_ptr keeps the identity alive even after the recover loop
    // rebuilt (and destroyed) the recorded channels.
    std::shared_ptr<ConnectionChannel> SelectConnection(
        const std::vector<std::shared_ptr<ConnectionChannel>>& excludedChannels = {});
    // Original-channel retry acquisition: succeeds only while the preferred
    // channel is still ACTIVE and under its inflight limit; does not reset
    // the caller's channel field.
    std::shared_ptr<ConnectionChannel> AcquireChannel(
        const std::shared_ptr<ConnectionChannel>& preferred);

    std::shared_ptr<ConnectionChannel> GetActiveConnection();
    void SetRoutingPolicy(RoutingPolicy policy);
    void ReportFailure(const std::shared_ptr<ConnectionChannel>& channel);
    void ReportSuccess(const std::shared_ptr<ConnectionChannel>& channel);

    void StartRecoverLoop();
    void StopRecoverLoop();

    std::int64_t TotalInflightCount();
    std::vector<ServerKvCapabilities> GetServerCapabilities();

private:
    std::vector<std::unique_ptr<ConnectionGroup>> groups_;
    std::shared_mutex structureMu_;  // shared_mutex allows concurrent reads

    std::vector<std::shared_ptr<ConnectionChannel>> channelCache_;
    std::mutex channelCacheMu_;
    std::atomic<bool> cacheDirty_{false};

    std::atomic<bool> shuttingDown_{false};

    std::atomic<std::uint32_t> rrIndex_{0};
    RoutingPolicy routingPolicy_{RoutingPolicy::ROUND_ROBIN};
    static constexpr std::uint64_t kRecoverIntervalMs = 100;

    std::thread recoverWorker_;
    std::atomic<bool> stopRecover_{false};

    std::shared_mutex drainMu_;
    std::vector<std::shared_ptr<ConnectionChannel>> drainList_;

    TransProvider& provider_;
    std::string localIp_;
    std::uint32_t timeout_;
    std::uint32_t maxErrorCount_;
    std::uint32_t maxInflightPerChannel_{256};
    // Device the provider runs on. The recover thread must bind it before it
    // calls back into the provider. A negative value means "no binding".
    std::int32_t deviceId_{-1};

    void RecoverLoop();
    void RebuildChannelCache();
    std::shared_ptr<ConnectionChannel> SelectByRoundRobin();
    std::shared_ptr<ConnectionChannel> SelectByLeastLoaded();
    std::shared_ptr<ConnectionChannel> SelectByPolicyLocked(
        const std::vector<std::shared_ptr<ConnectionChannel>>& candidates);
};

}  // namespace kv
