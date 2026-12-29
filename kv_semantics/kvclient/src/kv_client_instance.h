// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// KvClientInstance owns the SDK lifecycle. Scheduler handles tasks and the selected provider
// handles registration of caller-owned memory.

#include "kv_client.h"
#include "kvclient/buffer_manager.h"
#include "kvclient/connection_manager.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "kvclient/transport_provider.h"
#include "kvclient/view_manager.h"
#include <utility>

namespace kvclient {

// Read sge.group.capacity before buffer allocation. Missing selects the default.
// Reject non-decimal values or capacities outside [32, 1024] without changing limits.
Status ReadSgeGroupCapacity(const kv::KvClientConfig& config, IoLimits& limits);

class KvClientInstance final : public kv::KvClient {
public:
    // Own any injected provider across restarts. Otherwise select one at Init.
    // Pass the optional exchange directly to ViewManager.
    KvClientInstance(std::unique_ptr<TransportProvider>, std::unique_ptr<LocalViewExchange>);
    // Destroy instance services after the client and its background work have stopped.
    ~KvClientInstance() override;

    // Parse configuration, including ReadSgeGroupCapacity, before allocating buffers.
    // For NPU, prepare the allocation thread's device context before Malloc.
    // Pass the selected provider to buffers_.Init, then initialize it with buffers_.Layout().
    // Start CM and Transport with the same provider.
    // Bind Transport to scheduler_ and register both listeners before the first view
    // update. Start the scheduler after the dependencies are ready.
    Status Init(const kv::KvClientConfig&) override;
    // Drain scheduler_ and stop view updates. Call connections_.Quiesce() before
    // transport_.Stop() so no new KeepAlive tasks arrive while Transport drains.
    // Then call connections_.Stop(), provider_->Shutdown() and buffers_.Shutdown()
    // in order. Keep the provider available for Free until buffers are released.
    Status Shutdown() override;

    // Scheduler owns the task IDs, inputs and ordered results.
    Status QueryAsync(std::string kvns, const std::vector<CacheKey>& keys, TaskId& id,
                      const IoContext& context = {}, QueryMode mode = QueryMode::PREFIX) override
    {
        return scheduler_.QueryAsync(std::move(kvns), keys, id, context, mode);
    }
    Status LoadAsync(std::string kvns, const std::vector<KVBuffer>& entries, TaskId& id,
                     const IoContext& context = {}) override
    {
        return scheduler_.LoadAsync(std::move(kvns), entries, id, context);
    }
    Status LoadAsyncWithConsistence(std::string kvns, const std::vector<KVBuffer>& entries,
                                    TaskId& id, const IoContext& context = {}) override
    {
        return scheduler_.LoadAsyncWithConsistence(std::move(kvns), entries, id, context);
    }
    Status StoreAsync(std::string kvns, const std::vector<KVBuffer>& entries, TaskId& id,
                      const IoContext& context = {}) override
    {
        return scheduler_.StoreAsync(std::move(kvns), entries, id, context);
    }
    Status DeleteAsync(std::string kvns, const std::vector<CacheKey>& keys, TaskId& id,
                       const IoContext& context = {}) override
    {
        return scheduler_.DeleteAsync(std::move(kvns), keys, id, context);
    }
    bool Check(TaskId id) override { return scheduler_.Check(id); }
    Status Wait(TaskId id, std::uint64_t timeoutMs, TaskResult& result) override
    {
        return scheduler_.Wait(id, timeoutMs, result);
    }
    Status GetFinished(const std::vector<TaskId>& ids, std::vector<TaskResult>& results) override
    {
        return scheduler_.GetFinished(ids, results);
    }

    // Borrow the caller's descriptors for the duration of each provider call.
    Status RegisterRegions(const std::vector<MemoryRegion>& regions,
                           std::vector<RegisteredMemory>& registered) override
    {
        if (!provider_) { return {StatusCode::NOT_INITIALIZED, {}}; }
        return provider_->RegisterRegions({regions.data(), regions.size()}, registered);
    }
    Status UnregisterRegions(const std::vector<RegisteredMemory>& registered) override
    {
        if (!provider_) { return {StatusCode::NOT_INITIALIZED, {}}; }
        return provider_->UnregisterRegions({registered.data(), registered.size()});
    }

private:
    std::unique_ptr<TransportProvider> provider_;
    BufferManager buffers_;
    Transport transport_;
    ConnectionManager connections_;
    ViewManager views_;
    Scheduler scheduler_;
};

}  // namespace kvclient
