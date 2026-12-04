/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#include "key_resolver.h"
#include "kv_client.h"
#include "kv_types.h"
#include "spsc_ring_queue.h"
#include "task/task_manager.h"
#include "view/view_server.h"

namespace kv {
class Router;
class RefreshScheduler;
class AsuTransportPool;
}  // namespace kv

namespace kv {

using TransportFactory = std::function<std::unique_ptr<AsuTransport>()>;
using TransProviderFactory =
    std::function<Status(const TransportConfig&, std::shared_ptr<TransProvider>&)>;

std::unique_ptr<KvClient> CreateKvClient(TransportFactory transportFactory);
std::unique_ptr<KvClient> CreateKvClient(TransportFactory transportFactory,
                                         TransProviderFactory transProviderFactory);

// ViewSnapshot is the immutable routing state used by foreground IO and submitted tasks.
struct ViewSnapshot {
    // Namespace this snapshot was built from; kDefaultKvNsId for legacy single-view servers.
    KvNsId nsId{kDefaultKvNsId};
    std::shared_ptr<kv::Router> router;
    std::vector<NodeId> asuIds;
    GlobalView view;
    std::unordered_map<NodeId, std::shared_ptr<AsuTransport>> transports;
};

using ViewSnapshotPtr = std::shared_ptr<ViewSnapshot>;
using ViewSnapshotMap = std::unordered_map<KvNsId, ViewSnapshotPtr>;

class KvClientImpl;

// KvClientImpl coordinates routing, transports, and aggregate task tracking.
class KvClientImpl final : public KvClient {
public:
    // Builds a client with the provided transport factory.
    explicit KvClientImpl(TransportFactory transportFactory,
                          ViewServerFactory viewServerFactory = nullptr,
                          TransProviderFactory transProviderFactory = nullptr);
    // Shuts down the client during destruction.
    ~KvClientImpl() override;

    // Initializes routing and transport resources from an already parsed config.
    Status Init(const KvClientConfig& config) override;
    // Gracefully drains tracked client tasks and releases resources.
    Status Shutdown() override;

    // Submits query operations to routed transports.
    Status QueryAsync(const std::vector<CacheKey>& keys, TaskId& taskId,
                      const IoOptions& options = {}) override;
    // Submits load operations to routed transports.
    Status LoadAsync(const std::vector<KVBuffer>& entries, TaskId& taskId,
                     const IoOptions& options = {}) override;
    // Submits store operations to routed transports.
    Status StoreAsync(const std::vector<KVBuffer>& entries, TaskId& taskId,
                      const IoOptions& options = {}) override;
    // Submits delete operations to routed transports.
    Status DeleteAsync(const std::vector<CacheKey>& keys, TaskId& taskId,
                       const IoOptions& options = {}) override;

    // Checks an aggregate task.
    bool Check(TaskId taskId) override;
    // Waits for an aggregate task.
    Status Wait(TaskId taskId, std::uint64_t timeoutMs, TaskResult& result) override;

    // Registers regions and remembers successful resources for future views.
    Status RegisterRegions(const std::vector<MemoryRegion>& regions,
                           std::vector<RegisteredMemory>& registeredRegions) override;
    // Unregisters regions and forgets successful resources.
    Status UnregisterRegions(const std::vector<MRHandle>& handles) override;
    // Returns the immutable snapshot of one namespace. This is an internal
    // implementation accessor, not part of the public KvClient ABI.
    std::shared_ptr<ViewSnapshot> GetSnapshotByKvnsId(KvNsId nsId) const;

private:
    struct ProviderMemoryState {
        std::shared_ptr<TransProvider> provider;
        std::unordered_map<MRHandle, MRHandle> regionHandles;
    };

    // Creates and queues one entry-based client task.
    Status SubmitAsync(AsuOpType opType, const std::vector<KVBuffer>& entries, TaskId& taskId,
                       const IoOptions& options);
    // Creates and queues one key-based client task.
    Status SubmitAsync(AsuOpType opType, const std::vector<CacheKey>& keys, TaskId& taskId,
                       const IoOptions& options);

    // Runs queued tasks until shutdown and the queue are both complete.
    void WorkerLoop();

    // Performs one register operation on the current snapshot.
    Status RegisterRegionsOnce(const std::vector<MemoryRegion>& regions,
                               std::vector<RegisteredMemory>& registeredRegions, bool& needRefresh);
    // Builds a complete immutable snapshot for a view.
    Status BuildSnapshot(const GlobalView& view, std::shared_ptr<ViewSnapshot>& snapshot);
    // Builds a complete immutable snapshot for one namespace view.
    Status BuildSnapshotByKvnsId(KvNsId nsId, const GlobalView& view,
                                 std::shared_ptr<ViewSnapshot>& snapshot);
    // Builds every namespace snapshot before any state is published. A failure
    // leaves the old universe and snapshot map untouched.
    Status BuildSnapshots(const std::unordered_map<KvNsId, GlobalView>& views,
                          ViewSnapshotMap& snapshots);
    // Prepares the transport config used by the global transport pool.
    Status MakeTransportConfig(NodeId nodeId, const NodeInfo& asuInfo, TransportConfig& config);
    // Creates one transport and binds its provider memory; used by the pool.
    Status CreateTransport(const TransportConfig& config, std::shared_ptr<AsuTransport>& transport);
    Status BindProviderRegions(const std::shared_ptr<TransProvider>& transProvider,
                               const std::vector<RegisteredMemory>& registeredRegions,
                               std::vector<MRHandle>& localHandles);
    Status UnregisterProviderRegions(const std::shared_ptr<TransProvider>& transProvider,
                                     const std::vector<MRHandle>& handles);
    // Returns the current immutable snapshot if initialized.
    std::shared_ptr<ViewSnapshot> GetSnapshot() const;
    // Checks that registration has an initialized view. M800 registration is
    // provider-wide and must not depend on the legacy default snapshot.
    Status CheckRegistrationReadiness(bool& hasTransports) const;
    // Selects the immutable snapshot for a request. M800 resolves the exact
    // namespace; the legacy single-view path keeps using snapshot_.
    Status GetSnapshotForRequest(KvNsId nsId, std::shared_ptr<ViewSnapshot>& snapshot) const;
    // Returns whether the selected view provider requires per-namespace snapshots.
    bool IsMultiNamespaceView() const;
    // Shuts the global transport pool after task drain.
    Status ShutdownTransportPool();

    // Refreshes the view and publishes it if it is newer.
    Status RefreshView();
    // Starts a non-blocking refresh after a status indicates stale routing or transport state.
    void RequestBackgroundRefresh();

    // Returns whether a status suggests the published snapshot should be refreshed.
    bool IsRefreshNeeded(const Status& status) const;
    // Extracts sorted ASU ids from a view.
    static std::vector<NodeId> GetSortedAsuIds(const GlobalView& view);
    // Adds context to a status message.
    static Status WithContext(Status status, const std::string& context);
    // Builds the standard not-initialized status.
    static Status NotInitialized();

    // Tracks aggregate client tasks returned through public TaskId values.
    ClientTaskManager taskManager_;
    // Serializes producers and protects the shutdown acceptance boundary.
    std::mutex producerMu_;
    std::condition_variable workerCv_;
    kv::SpscRingQueue<ClientTaskPtr> taskQueue_;
    std::atomic_bool stopWorker_{true};
    std::thread worker_;
    // Creates ASU transports; tests inject fake transports through this hook.
    TransportFactory transportFactory_;
    // Creates providers; tests inject fake providers through this hook.
    TransProviderFactory transProviderFactory_;
    // Creates the external view server during Init.
    ViewServerFactory viewServerFactory_;
    std::unique_ptr<KeyResolver> keyResolver_;
    // mutex_ protects background refresh state and resource/view caches.
    mutable std::mutex mutex_;
    // memoryMu_ serializes provider creation with business-memory register/bind/unregister.
    std::mutex memoryMu_;
    // Tracks whether Init has published a usable snapshot.
    bool initialized_{false};
    // Allows a refresh accepted before Shutdown to finish while new IO is rejected.
    bool shutdownRequested_{false};
    // Last accepted initialization config.
    KvClientConfig config_;
    // Source for dynamic global views; may be backed by viewServiceAddrs.
    std::shared_ptr<ViewServer> viewServer_;
    // True only when the selected provider requires multi-namespace snapshots.
    bool multiNamespaceView_{false};
    // Resident scheduler that serializes timer- and IO-triggered view refreshes.
    std::unique_ptr<RefreshScheduler> refreshScheduler_;
    // Transport configs indexed by ASU id for snapshot construction.
    std::unordered_map<NodeId, TransportConfig> transportConfigs_;
    // Provider-local handles indexed by the canonical handles returned by this client.
    std::vector<ProviderMemoryState> providerMemoryStates_;
    // Provider selected for all client business-memory registration operations.
    std::shared_ptr<TransProvider> memoryProvider_;
    // Regions registered by the client and rebound to newly added providers.
    std::unordered_map<MRHandle, RegisteredMemory> registeredRegions_;
    // Current immutable routing and transport snapshot.
    std::shared_ptr<ViewSnapshot> snapshot_;
    // Per-namespace snapshots; publishing and construction are owned by the view layer.
    ViewSnapshotMap snapshots_;
    // Global per-node transport pool shared by every namespace snapshot.
    std::unique_ptr<AsuTransportPool> transportPool_;
};

}  // namespace kv
