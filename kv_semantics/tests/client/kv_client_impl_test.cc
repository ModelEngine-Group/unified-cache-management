// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "kv_client_impl.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "kv_metrics/metrics.h"
#include "router/router.h"
#include "utils/config_utils.h"

namespace kv::test {

static CacheKey MakeCacheKey(std::string_view text)
{
    BinaryKey key{};
    if (text.size() <= key.size()) {
        if (!text.empty()) { std::memcpy(key.data(), text.data(), text.size()); }
        return CacheKey::FromBytes(key);
    }
    const auto hash = std::hash<std::string_view>{}(text);
    std::memcpy(key.data(), &hash, key.size());
    return CacheKey::FromBytes(key);
}

MRHandle MakeTestMrHandle(std::uintptr_t value) { return static_cast<MRHandle>(value); }

struct TestState {
    std::uint32_t createdTransports{0};
    std::uint32_t createdProviders{0};
    std::unordered_map<NodeId, TransportConfig> initConfigs;
    std::unordered_map<NodeId, TransProvider*> initProviders;
    bool failFirstQuery{false};
    bool firstQueryFailed{false};
    StatusCode firstQueryFailureCode{StatusCode::CONNECTION_ERROR};
    std::string firstQueryFailureMessage{"fake connection error"};
    bool failFirstLoad{false};
    bool firstLoadFailed{false};
    bool failFirstStore{false};
    bool firstStoreFailed{false};
    bool failStoreAfterFirstDispatch{false};
    std::size_t storeDispatchAttempts{0};
    bool failFirstDelete{false};
    bool firstDeleteFailed{false};
    bool deferCompletionCallbacks{false};
    bool blockStoreDispatch{false};
    bool storeDispatchStarted{false};
    bool releaseStoreDispatch{false};
    std::mutex storeDispatchMu;
    std::condition_variable storeDispatchCv;
    std::mutex completionMu;
    std::condition_variable completionCv;
    std::unordered_map<NodeId, Status> queryFailures;
    std::unordered_map<NodeId, Status> loadFailures;
    std::unordered_map<NodeId, Status> storeFailures;
    std::unordered_map<NodeId, Status> deleteFailures;
    std::unordered_map<NodeId, std::vector<Status>> checkEntryStatus;
    std::unordered_map<NodeId, Status> checkResultStatus;
    std::vector<NodeId> registerCalls;
    std::vector<NodeId> providerBindCalls;
    std::vector<KVBuffer> submittedEntries;
    std::vector<CacheKey> submittedKeys;
    std::vector<ResolvedCacheKey> submittedResolvedKeys;
    std::vector<std::pair<std::uint32_t, std::vector<std::size_t>>> submittedNamespaceGroups;
    std::vector<NodeId> unregisterCalls;
    bool failRegister{false};
    bool failProviderBind{false};
    bool returnPartialRegister{false};
    bool mismatchRegisterResultCount{false};
    bool failUnregister{false};
    std::vector<NodeId> queryCalls;
    std::unordered_map<NodeId, std::size_t> queryKeyCounts;
    std::unordered_map<NodeId, std::vector<CacheKey>> queryKeys;
    std::vector<NodeId> loadCalls;
    std::vector<NodeId> storeCalls;
    std::vector<AsuOpType> submittedOpTypes;
    std::vector<NodeId> deleteCalls;
    std::vector<NodeId> cancelCalls;
    std::unordered_map<NodeId, TaskId> childTaskIds;
    std::unordered_map<NodeId, TaskCompletionCallback> pendingCompletionCallbacks;
    std::size_t completionCallbackCount{0};
};

namespace {

class ClientTestTransProvider final : public TransProvider {
public:
    ClientTestTransProvider(NodeId nodeId, std::shared_ptr<TestState> state)
        : asuId_(nodeId), state_(std::move(state))
    {
    }

    Status CreateConnection(const std::string&, const std::string&, uint32_t, uint32_t, uint32_t,
                            std::vector<ConnectionHandle>&) override
    {
        return Status::OK();
    }

    std::vector<Status> DeleteConnections(const std::vector<ConnectionHandle>& handles) override
    {
        return std::vector<Status>(handles.size(), Status::OK());
    }

    std::vector<Status> Send(const std::vector<SendIoBatch>& ioBatches, uint32_t, uint32_t) override
    {
        return std::vector<Status>(ioBatches.size(), Status::OK());
    }

    Status RegisterMemory(const std::vector<RegisterMemoryDesc>& memoryDescs,
                          std::vector<MRHandle>& mrHandles) override
    {
        state_->registerCalls.emplace_back(asuId_);
        mrHandles.clear();
        if (state_->failRegister) {
            return Status::Error(StatusCode::BUFFER_NOT_REGISTERED, "fake register failure");
        }
        if (state_->returnPartialRegister) {
            if (!memoryDescs.empty()) { mrHandles.emplace_back(MakeTestMrHandle(500)); }
            return Status::Error(StatusCode::PARTIAL_FAILED,
                                 "one or more memory regions failed to register");
        }
        auto resultCount = memoryDescs.size();
        if (state_->mismatchRegisterResultCount && resultCount > 0) { --resultCount; }
        for (std::size_t index = 0; index < resultCount; ++index) {
            mrHandles.emplace_back(MakeTestMrHandle(500 + index));
        }
        return Status::OK();
    }

    Status BindMemory(const std::vector<BindMemoryDesc>& memoryDescs,
                      std::vector<MRHandle>& mrHandles) override
    {
        state_->providerBindCalls.emplace_back(asuId_);
        mrHandles.clear();
        if (state_->failProviderBind) {
            return Status::Error(StatusCode::BUFFER_NOT_REGISTERED, "fake provider bind failure");
        }
        for (std::size_t index = 0; index < memoryDescs.size(); ++index) {
            mrHandles.emplace_back(MakeTestMrHandle(500 + index));
        }
        return Status::OK();
    }

    std::vector<Status> UnregisterMemory(
        const std::vector<UnregisterMemoryDesc>& memoryDescs) override
    {
        state_->unregisterCalls.emplace_back(asuId_);
        const auto status = state_->failUnregister
                                ? Status::Error(StatusCode::IO_ERROR, "fake unregister failure")
                                : Status::OK();
        return std::vector<Status>(memoryDescs.size(), status);
    }

    Status AllocThread(uint32_t, const std::vector<uint32_t>&, std::vector<ThreadHandle>&) override
    {
        return Status::OK();
    }

    std::vector<Status> FreeThread(const std::vector<ThreadHandle>& threads) override
    {
        return std::vector<Status>(threads.size(), Status::OK());
    }

    Status GetMemTokenId(MRHandle mrHandle, uint32_t& tokenId) override
    {
        tokenId = 900 + static_cast<std::uint32_t>(mrHandle - MakeTestMrHandle(500));
        return Status::OK();
    }

private:
    NodeId asuId_;
    std::shared_ptr<TestState> state_;
};

}  // namespace

class FakeTransport : public AsuTransport {
public:
    explicit FakeTransport(std::shared_ptr<TestState> state) : state_(std::move(state)) {}

    Status Init(const TransportConfig& config,
                std::shared_ptr<TransProvider> transProvider) override
    {
        (void)transProvider;
        config_ = config;
        state_->initConfigs[config_.nodeId] = config_;
        state_->initProviders[config_.nodeId] = transProvider.get();
        initialized_ = true;
        return Status::OK();
    }

    Status Init(const std::string& configPath,
                std::shared_ptr<TransProvider> transProvider) override
    {
        (void)configPath;
        (void)transProvider;
        return Status::Error(StatusCode::UNSUPPORTED, "fake transport config path is unsupported");
    }

    Status Shutdown() override
    {
        initialized_ = false;
        return Status::OK();
    }

    Status CheckHealth() override { return initialized_ ? Status::OK() : NotInitialized(); }

    virtual Status RunQuery(BatchView<ResolvedCacheKey> keys, QueryResult& result)
    {
        if (!initialized_) { return NotInitialized(); }
        if (state_->failFirstQuery && !state_->firstQueryFailed) {
            state_->firstQueryFailed = true;
            return Status::Error(state_->firstQueryFailureCode, state_->firstQueryFailureMessage);
        }

        state_->queryCalls.emplace_back(config_.nodeId);
        state_->queryKeyCounts[config_.nodeId] += keys.size;
        auto& routedKeys = state_->queryKeys[config_.nodeId];
        routedKeys.reserve(routedKeys.size() + keys.size);
        for (std::size_t index = 0; index < keys.size; ++index) {
            routedKeys.emplace_back(CacheKey::FromBytes(keys[index].keyBytes));
        }
        auto failureIter = state_->queryFailures.find(config_.nodeId);
        if (failureIter != state_->queryFailures.end()) { return failureIter->second; }

        result.exists.clear();
        result.exists.reserve(keys.size);
        for (std::size_t index = 0; index < keys.size; ++index) {
            result.exists.emplace_back(
                keys[index].keyBytes == *MakeCacheKey("k15").TryGetBinaryKey() ||
                keys[index].keyBytes == *MakeCacheKey("k25").TryGetBinaryKey());
        }
        result.matchedKeyCount = 0;
        return Status::OK();
    }

    Status Submit(const TransportTaskPtr& task) override
    {
        if (!task) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "fake transport task is null");
        }
        state_->submittedNamespaceGroups.emplace_back(task->namespaceId, task->originalIndices);
        state_->submittedEntries.clear();
        state_->submittedKeys.clear();
        state_->submittedResolvedKeys.clear();
        for (const auto& entry : task->entries) {
            state_->submittedEntries.push_back(
                {CacheKey::FromBytes(entry.key.keyBytes), entry.buffer, entry.offset, entry.mrKey});
            state_->submittedResolvedKeys.push_back(entry.key);
        }
        for (const auto& key : task->keys) {
            state_->submittedKeys.push_back(CacheKey::FromBytes(key.keyBytes));
            state_->submittedResolvedKeys.push_back(key);
        }
        state_->submittedOpTypes.emplace_back(task->opType);
        switch (task->opType) {
            case AsuOpType::QUERY: {
                QueryResult queryResult;
                auto status = RunQuery({task->keys.data(), task->keys.size()}, queryResult);
                if (!status.ok()) {
                    task->taskId = kInvalidTaskId;
                    return status;
                }

                task->taskId = 4000 + config_.nodeId;
                TaskResult taskResult;
                auto statusIter = state_->checkResultStatus.find(config_.nodeId);
                taskResult.status = statusIter == state_->checkResultStatus.end()
                                        ? Status::OK()
                                        : statusIter->second;
                taskResult.entryStatus.assign(task->keys.size(), taskResult.status);
                taskResult.queryResult = std::move(queryResult);
                Complete(std::move(taskResult), std::move(task->onComplete));
                return Status::OK();
            }
            case AsuOpType::LOAD:
            case AsuOpType::BATCH_LOAD: {
                if (state_->failFirstLoad && !state_->firstLoadFailed) {
                    state_->firstLoadFailed = true;
                    return Status::Error(StatusCode::CONNECTION_ERROR,
                                         "fake load connection error");
                }
                auto failureIter = state_->loadFailures.find(config_.nodeId);
                if (failureIter != state_->loadFailures.end()) { return failureIter->second; }

                state_->loadCalls.emplace_back(config_.nodeId);
                task->taskId = 1000 + config_.nodeId;
                state_->childTaskIds[config_.nodeId] = task->taskId;
                Complete(task->entries.size(), std::move(task->onComplete));
                return Status::OK();
            }
            case AsuOpType::STORE:
            case AsuOpType::BATCH_STORE: {
                if (state_->blockStoreDispatch) {
                    std::unique_lock<std::mutex> lock{state_->storeDispatchMu};
                    state_->storeDispatchStarted = true;
                    state_->storeDispatchCv.notify_all();
                    state_->storeDispatchCv.wait(lock,
                                                 [this] { return state_->releaseStoreDispatch; });
                }
                if (state_->failFirstStore && !state_->firstStoreFailed) {
                    state_->firstStoreFailed = true;
                    return Status::Error(StatusCode::CONNECTION_ERROR,
                                         "fake store connection error");
                }
                auto failureIter = state_->storeFailures.find(config_.nodeId);
                if (failureIter != state_->storeFailures.end()) { return failureIter->second; }
                if (state_->failStoreAfterFirstDispatch && ++state_->storeDispatchAttempts > 1) {
                    return Status::Error(StatusCode::CONNECTION_ERROR,
                                         "fake partial dispatch failure");
                }

                state_->storeCalls.emplace_back(config_.nodeId);
                task->taskId = 2000 + config_.nodeId;
                state_->childTaskIds[config_.nodeId] = task->taskId;
                Complete(task->entries.size(), std::move(task->onComplete));
                return Status::OK();
            }
            case AsuOpType::DELETE: {
                if (state_->failFirstDelete && !state_->firstDeleteFailed) {
                    state_->firstDeleteFailed = true;
                    return Status::Error(StatusCode::CONNECTION_ERROR,
                                         "fake delete connection error");
                }
                auto failureIter = state_->deleteFailures.find(config_.nodeId);
                if (failureIter != state_->deleteFailures.end()) { return failureIter->second; }

                state_->deleteCalls.emplace_back(config_.nodeId);
                task->taskId = 3000 + config_.nodeId;
                state_->childTaskIds[config_.nodeId] = task->taskId;
                Complete(task->keys.size(), std::move(task->onComplete));
                return Status::OK();
            }
            default:
                task->taskId = kInvalidTaskId;
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "unsupported fake transport operation");
        }
    }

    Status Cancel(TaskId) override
    {
        state_->cancelCalls.emplace_back(config_.nodeId);
        return Status::OK();
    }

private:
    void Complete(std::size_t entryCount, TaskCompletionCallback onComplete)
    {
        TaskResult result;
        auto statusIter = state_->checkResultStatus.find(config_.nodeId);
        result.status =
            statusIter == state_->checkResultStatus.end() ? Status::OK() : statusIter->second;
        auto entryIter = state_->checkEntryStatus.find(config_.nodeId);
        result.entryStatus = entryIter == state_->checkEntryStatus.end()
                                 ? std::vector<Status>(entryCount, result.status)
                                 : entryIter->second;
        Complete(std::move(result), std::move(onComplete));
    }

    void Complete(TaskResult result, TaskCompletionCallback onComplete)
    {
        if (!onComplete) { return; }
        if (state_->deferCompletionCallbacks) {
            {
                std::lock_guard<std::mutex> lock{state_->completionMu};
                state_->pendingCompletionCallbacks[config_.nodeId] = std::move(onComplete);
            }
            state_->completionCv.notify_all();
            return;
        }

        ++state_->completionCallbackCount;
        onComplete(std::move(result));
    }

    static Status NotInitialized()
    {
        return Status::Error(StatusCode::NOT_INITIALIZED, "fake transport is not initialized");
    }

    std::shared_ptr<TestState> state_;
    TransportConfig config_;
    bool initialized_{false};
};

bool InvokePendingCompletion(const std::shared_ptr<TestState>& state, NodeId nodeId,
                             TaskResult result)
{
    TaskCompletionCallback callback;
    {
        std::lock_guard<std::mutex> lock{state->completionMu};
        auto callbackIter = state->pendingCompletionCallbacks.find(nodeId);
        if (callbackIter == state->pendingCompletionCallbacks.end()) { return false; }
        callback = std::move(callbackIter->second);
        state->pendingCompletionCallbacks.erase(callbackIter);
    }
    ++state->completionCallbackCount;
    callback(std::move(result));
    return true;
}

bool WaitForPendingCompletion(const std::shared_ptr<TestState>& state, NodeId nodeId)
{
    std::unique_lock<std::mutex> lock{state->completionMu};
    return state->completionCv.wait_for(lock, std::chrono::milliseconds(100), [&] {
        return state->pendingCompletionCallbacks.find(nodeId) !=
               state->pendingCompletionCallbacks.end();
    });
}

class FakeViewServer final : public ViewServer {
public:
    explicit FakeViewServer(std::vector<std::vector<NodeId>> views) : views_(std::move(views)) {}

    FakeViewServer(std::vector<std::vector<NodeId>> views, std::vector<std::uint64_t> epochs)
        : views_(std::move(views)), epochs_(std::move(epochs))
    {
    }

    Status GetGlobalView(GlobalView& view) override
    {
        std::lock_guard<std::mutex> lock{mutex_};
        if (failFetchFrom_ != 0 && fetchCount_ + 1 >= failFetchFrom_) {
            ++fetchCount_;
            return Status::Error(StatusCode::IO_ERROR, "fake view fetch failed");
        }

        auto index = fetchCount_;
        if (index >= views_.size()) { index = views_.size() - 1; }
        ++fetchCount_;

        view = GlobalView{};
        for (auto nodeId : views_[index]) { view.asuMap.emplace(nodeId, NodeInfo{}); }
        view.viewEpoch = index < epochs_.size() ? epochs_[index] : fetchCount_;
        return Status::OK();
    }

    void FailFetchFrom(std::size_t fetchCount)
    {
        std::lock_guard<std::mutex> lock{mutex_};
        failFetchFrom_ = fetchCount;
    }
    std::size_t FetchCount() const
    {
        std::lock_guard<std::mutex> lock{mutex_};
        return fetchCount_;
    }

private:
    mutable std::mutex mutex_;
    std::size_t fetchCount_{0};
    std::size_t failFetchFrom_{0};
    std::vector<std::vector<NodeId>> views_;
    std::vector<std::uint64_t> epochs_;
};

bool WaitForFetchCount(const std::shared_ptr<FakeViewServer>& viewServer,
                       std::size_t expectedFetchCount)
{
    for (std::uint32_t attempt = 0; attempt < 100; ++attempt) {
        if (viewServer->FetchCount() >= expectedFetchCount) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

bool CheckUntilComplete(KvClient& client, TaskId taskId)
{
    for (std::uint32_t attempt = 0; attempt < 100; ++attempt) {
        if (client.Check(taskId)) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

ViewServerFactory MakeViewServerFactory(const std::shared_ptr<ViewServer>& viewServer)
{
    return [viewServer](const KvClientConfig&) { return viewServer; };
}

KvClientConfig MakeConfig(const std::vector<NodeId>& asuIds)
{
    KvClientConfig config;
    for (auto nodeId : asuIds) {
        TransportConfig transportConfig;
        transportConfig.nodeId = nodeId;
        transportConfig.providerType = TransProviderType::FAKE;
        config.transportConfigs.emplace_back(std::move(transportConfig));
    }
    return config;
}

TransportFactory MakeFactory(const std::shared_ptr<TestState>& state)
{
    return [state] {
        ++state->createdTransports;
        return std::make_unique<FakeTransport>(state);
    };
}

TransProviderFactory MakeProviderFactory(const std::shared_ptr<TestState>& state)
{
    return [state](const TransportConfig& config, std::shared_ptr<TransProvider>& transProvider) {
        ++state->createdProviders;
        transProvider = std::make_shared<ClientTestTransProvider>(config.nodeId, state);
        return Status::OK();
    };
}

void ExpectSameAsuSet(std::vector<NodeId> actual, std::vector<NodeId> expected)
{
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(actual, expected);
}

Status QueryAndWait(KvClient& client, const std::vector<CacheKey>& keys, QueryResult& result,
                    std::uint64_t timeoutMs = 0)
{
    TaskId taskId{kInvalidTaskId};
    auto status = client.QueryAsync("", keys, taskId);
    if (!status.ok()) { return status; }

    TaskResult taskResult;
    status = client.Wait(taskId, timeoutMs, taskResult);
    if (taskResult.queryResult.has_value()) {
        result = std::move(*taskResult.queryResult);
    } else if (status.ok()) {
        return Status::Error(StatusCode::INTERNAL_ERROR, "client query result is missing");
    }
    return status;
}

CacheKey FindKeyForAsu(const std::vector<NodeId>& asuIds, NodeId targetAsuId)
{
    std::vector<kv::NodeId> nodeIds(asuIds.begin(), asuIds.end());
    auto router = kv::CreateRouter(nodeIds, kv::HashFunction{}, kv::RouterConfig{});
    for (std::uint32_t index = 1; index < 1000000; ++index) {
        std::uint64_t combined = (static_cast<std::uint64_t>(targetAsuId) << 32) | index;
        BinaryKey cacheKey{};
        std::memcpy(cacheKey.data(), &combined, sizeof(combined));
        auto routeKey = std::string(CacheKeyView(CacheKey::FromBytes(cacheKey)));
        auto routes = router->RouteKeys({routeKey});
        if (routes.size() == 1 && routes.begin()->first == targetAsuId) {
            return CacheKey::FromBytes(cacheKey);
        }
    }
    return {};
}

std::vector<KVBuffer> BuildRoutedEntries(const std::vector<NodeId>& routeOrder)
{
    std::vector<KVBuffer> entries;
    entries.reserve(routeOrder.size());
    for (auto nodeId : routeOrder) {
        entries.emplace_back(KVBuffer{FindKeyForAsu(routeOrder, nodeId), {}});
    }
    return entries;
}

TEST(KvClientImplTest, Metrics_CombineSingleAndBatchProtocols)
{
    struct Backend : metrics::KvMetricsBackend {
        std::mutex mutex;
        std::unordered_map<std::string, double> values;
        void UpdateStats(metrics::CachedMetric& metric, double value) noexcept override
        {
            std::lock_guard<std::mutex> lock(mutex);
            values[metric.Name()] += value;
        }
        void UpdateStats(const metrics::MetricUpdate* updates, std::size_t count) noexcept override
        {
            for (std::size_t i = 0; i < count; ++i) {
                UpdateStats(*updates[i].metric, updates[i].value);
            }
        }
    };
    auto backend = std::make_shared<Backend>();
    ASSERT_TRUE(metrics::InstallBackend(backend));
    struct Cleanup {
        ~Cleanup() { metrics::Shutdown(); }
    } cleanup;
    for (bool useBatch : {false, true}) {
        auto state = std::make_shared<TestState>();
        auto client = CreateKvClient(MakeFactory(state));
        auto config = MakeConfig({10});
        config.useBatchIoForSingleKey = useBatch;
        ASSERT_TRUE(client->Init(config).ok());
        for (std::size_t count : {1U, 2U}) {
            std::vector<KVBuffer> entries(count, KVBuffer{MakeCacheKey("metric"), {}});
            TaskId id = kInvalidTaskId;
            TaskResult result;
            ASSERT_TRUE(client->StoreAsync("", entries, id).ok());
            ASSERT_TRUE(client->Wait(id, 1000, result).ok());
            ASSERT_TRUE(client->LoadAsync("", entries, id).ok());
            ASSERT_TRUE(client->Wait(id, 1000, result).ok());
        }
        ASSERT_TRUE(client->Shutdown().ok());
        TaskId id = kInvalidTaskId;
        EXPECT_FALSE(client
                         ->StoreAsync("",
                                      {
                                          KVBuffer{MakeCacheKey("metric"), {}}
        },
                                      id)
                         .ok());
        EXPECT_FALSE(client
                         ->LoadAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("metric"), {}}
        },
                                     id)
                         .ok());
    }
    std::lock_guard<std::mutex> lock(backend->mutex);
    for (const auto* op : {"load", "store"}) {
        const auto prefix = std::string("kv_client_") + op;
        EXPECT_DOUBLE_EQ(backend->values[prefix + "_requests_total"], 6.0);
        EXPECT_DOUBLE_EQ(backend->values[prefix + "_entries_total"], 8.0);
        EXPECT_DOUBLE_EQ(backend->values[prefix + "_errors_total"], 2.0);
    }
    for (const auto& item : backend->values) {
        EXPECT_EQ(item.first.find("kv_client_batch_"), std::string::npos);
    }
}

TEST(KvClientImplTest, Lifecycle_OperationsBeforeInitReturnExpectedErrors)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));

    QueryResult queryResult;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult);
    EXPECT_EQ(status.code, StatusCode::NOT_INITIALIZED);

    TaskId taskId = kInvalidTaskId;
    status = client->StoreAsync("",
                                {
                                    KVBuffer{MakeCacheKey("k05"), {}}
    },
                                taskId);
    EXPECT_EQ(status.code, StatusCode::NOT_INITIALIZED);

    EXPECT_TRUE(client->Check(1));
}

TEST(KvClientImplTest, Lifecycle_InitTwiceReturnsResourceBusy)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    ASSERT_TRUE(client->Init(config).ok());

    auto status = client->Init(config);

    EXPECT_EQ(status.code, StatusCode::RESOURCE_BUSY);
}

TEST(KvClientImplTest, Provider_IndependentModeCreatesMemoryProviderAndOnePerTransport)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));

    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());

    EXPECT_EQ(state->createdProviders, std::uint32_t{4});
    EXPECT_NE(state->initProviders[10], state->initProviders[20]);
    EXPECT_NE(state->initProviders[20], state->initProviders[30]);
}

TEST(KvClientImplTest, Provider_SharedModeUsesOneProviderForAllTransports)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20, 30});
    config.sharedProviderMode = SharedProviderMode::SHARED;
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));

    ASSERT_TRUE(client->Init(config).ok());

    EXPECT_EQ(state->createdProviders, std::uint32_t{1});
    EXPECT_EQ(state->initProviders[10], state->initProviders[20]);
    EXPECT_EQ(state->initProviders[20], state->initProviders[30]);
}

TEST(KvClientImplTest, ProvidersReceiveResolvedNamespaceSizes)
{
    for (auto mode : {SharedProviderMode::INDEPENDENT, SharedProviderMode::SHARED}) {
        auto state = std::make_shared<TestState>();
        auto config = MakeConfig({10, 20});
        config.sharedProviderMode = mode;
        if (mode == SharedProviderMode::INDEPENDENT) {
            config.transportConfigs.back().providerType = TransProviderType::AIV;
        }
        config.namespaceValueSizes.emplace("cache", 1024);
        auto factory = MakeProviderFactory(state);
        auto client = CreateKvClient(
            MakeFactory(state),
            [&](const TransportConfig& transport, std::shared_ptr<TransProvider>& provider) {
                EXPECT_EQ(transport.valueSizesByGnsid.at(HashNamespace("cache")), 1024U);
                return factory(transport, provider);
            });
        ASSERT_TRUE(client->Init(config).ok());
        EXPECT_EQ(state->createdProviders, mode == SharedProviderMode::SHARED ? 1U : 3U);
    }
}

TEST(KvClientImplTest, Provider_InvalidSharedModeIsRejected)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10});
    config.sharedProviderMode = static_cast<SharedProviderMode>(2);
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));

    const auto status = client->Init(config);

    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(state->createdProviders, std::uint32_t{0});
    EXPECT_EQ(state->createdTransports, std::uint32_t{0});
}

TEST(KvClientImplTest, Provider_SharedModeReusesProviderForAddedTransport)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    config.sharedProviderMode = SharedProviderMode::SHARED;
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    state->failFirstQuery = true;
    QueryResult result;
    EXPECT_EQ(QueryAndWait(*client, {MakeCacheKey("k05")}, result).code,
              StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(WaitForFetchCount(viewServer, 2));
    ASSERT_TRUE(client->Shutdown().ok());

    EXPECT_EQ(state->createdProviders, std::uint32_t{1});
    EXPECT_EQ(state->initProviders[10], state->initProviders[20]);
}

TEST(KvClientImplTest, Lifecycle_ShutdownClearsTasksAndRejectsFutureOperations)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_TRUE(client->Shutdown().ok());

    QueryResult queryResult;
    status = QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult);
    EXPECT_EQ(status.code, StatusCode::NOT_INITIALIZED);

    EXPECT_TRUE(client->Check(taskId));
}

TEST(KvClientImplTest, Lifecycle_ShutdownDrainsFullTaskQueue)
{
    auto state = std::make_shared<TestState>();
    state->blockStoreDispatch = true;
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.maxInflightTasks = 2;
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("active"), {}}
    },
                                 taskId)
                    .ok());

    {
        std::unique_lock<std::mutex> lock{state->storeDispatchMu};
        EXPECT_TRUE(state->storeDispatchCv.wait_for(lock, std::chrono::milliseconds(100),
                                                    [&] { return state->storeDispatchStarted; }));
    }

    for (std::size_t index = 0; index < 2; ++index) {
        EXPECT_TRUE(
            client
                ->StoreAsync("",
                             {
                                 KVBuffer{MakeCacheKey("queued-" + std::to_string(index)), {}}
        },
                             taskId)
                .ok());
    }

    auto shutdown = std::async(std::launch::async, [&] { return client->Shutdown(); });
    EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

    {
        std::lock_guard<std::mutex> lock{state->storeDispatchMu};
        state->releaseStoreDispatch = true;
    }
    state->storeDispatchCv.notify_all();

    ASSERT_EQ(shutdown.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
    EXPECT_TRUE(shutdown.get().ok());
    EXPECT_EQ(state->storeCalls.size(), std::size_t{3});
}

TEST(KvClientImplTest, Input_EmptyQueryReturnsEmptyResult)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {}, result);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_TRUE(result.exists.empty());
    EXPECT_EQ(result.matchedKeyCount, std::uint32_t{0});
    EXPECT_TRUE(state->queryCalls.empty());
}

TEST(KvClientImplTest, Dispatch_UsesSingleProtocolForSingleEntryOperations)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.useBatchIoForSingleKey = false;
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("store-single"), {}}
    },
                                 taskId)
                    .ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_TRUE(client
                    ->LoadAsync("",
                                {
                                    KVBuffer{MakeCacheKey("load-single"), {}}
    },
                                taskId)
                    .ok());
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("store-batch-0"), {}},
                                     KVBuffer{MakeCacheKey("store-batch-1"), {}}
    },
                                 taskId)
                    .ok());
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_TRUE(client
                    ->LoadAsync("",
                                {
                                    KVBuffer{MakeCacheKey("load-batch-0"), {}},
                                    KVBuffer{MakeCacheKey("load-batch-1"), {}}
    },
                                taskId)
                    .ok());
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    EXPECT_EQ(state->submittedOpTypes,
              std::vector<AsuOpType>({AsuOpType::STORE, AsuOpType::LOAD, AsuOpType::BATCH_STORE,
                                      AsuOpType::BATCH_LOAD}));
}

TEST(KvClientImplTest, Dispatch_WaitFailurePreventsSendAndWorkerContinues)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());
    TaskId taskId = kInvalidTaskId;
    TaskResult result;
    const std::vector<KVBuffer> entries{
        KVBuffer{MakeCacheKey("wait-key"), {}}
    };
    bool waited = false;
    ASSERT_TRUE(client
                    ->StoreAsync("", entries, taskId, IoContext{[&]() {
                                     waited = true;
                                     EXPECT_TRUE(state->submittedOpTypes.empty());
                                     return Status::Error(StatusCode::IO_ERROR, "wait failed");
                                 }})
                    .ok());
    EXPECT_EQ(client->Wait(taskId, 1000, result).code, StatusCode::IO_ERROR);
    EXPECT_TRUE(waited);
    EXPECT_TRUE(state->submittedOpTypes.empty());

    ASSERT_TRUE(
        client->StoreAsync("", entries, taskId, IoContext{[]() -> Status { throw 1; }}).ok());
    EXPECT_EQ(client->Wait(taskId, 1000, result).code, StatusCode::INTERNAL_ERROR);
    EXPECT_TRUE(state->submittedOpTypes.empty());

    ASSERT_TRUE(client
                    ->StoreAsync("", entries, taskId, IoContext{[&]() {
                                     EXPECT_TRUE(state->submittedOpTypes.empty());
                                     return Status::OK();
                                 }})
                    .ok());
    EXPECT_TRUE(client->Wait(taskId, 1000, result).ok());
    EXPECT_EQ(state->submittedOpTypes.size(), 1U);
}

TEST(KvClientImplTest, Dispatch_WaitCallbackUsesStoreProtocols)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.useBatchIoForSingleKey = false;
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("store-single"), {}}
    },
                                 taskId, IoContext{})
                    .ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("store-batch-0"), {}},
                                     KVBuffer{MakeCacheKey("store-batch-1"), {}}
    },
                                 taskId, IoContext{})
                    .ok());
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    EXPECT_EQ(state->submittedOpTypes,
              std::vector<AsuOpType>({AsuOpType::STORE, AsuOpType::BATCH_STORE}));
}

TEST(KvClientImplTest, Dispatch_DefaultsToBatchProtocolForSingleEntry)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("store-single"), {}}
    },
                                 taskId)
                    .ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_TRUE(client
                    ->LoadAsync("",
                                {
                                    KVBuffer{MakeCacheKey("load-single"), {}}
    },
                                taskId)
                    .ok());
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    EXPECT_EQ(state->submittedOpTypes,
              std::vector<AsuOpType>({AsuOpType::BATCH_STORE, AsuOpType::BATCH_LOAD}));
}

TEST(KvClientImplTest, SwaGroupsUseSharedStorageAndReportIndividualSizes)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    auto config = MakeConfig({10});
    config.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    config.enableOffsetMapping = true;
    config.attrs = {
        {"model.name",             "deepseek-v4.1-flash"},
        {"model.base_kvns",        "cache"              },
        {"model.block_size",       "128"                },
        {"model.kv_cache_dtype",   "bf16"               },
        {"model.vllm.device_type", "a5"                 },
        {"model.mtp_layers",       "3"                  }
    };
    ASSERT_TRUE(client->Init(config).ok());

    const std::string kvns = "cache";
    const auto target = HashNamespace("cache_swa_pp0");
    const auto main = CacheKey::FromString("model@group:3@pp_rank:0@block");
    const auto draft = CacheKey::FromString("model@group:12@pp_rank:0@block");
    TaskId id = kInvalidTaskId;
    TaskResult result;
    ASSERT_TRUE(client->QueryAsync(kvns, {main, draft}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_TRUE(result.queryResult.has_value());
    constexpr std::size_t slice = 69632;
    EXPECT_EQ(result.queryResult->valueSizes, (std::vector<std::size_t>{4 * slice, 3 * slice}));
    ASSERT_EQ(state->submittedResolvedKeys.size(), 2U);
    for (const auto& key : state->submittedResolvedKeys) { EXPECT_EQ(key.gnsid, target); }

    std::vector<std::byte> bytes(slice);
    MemoryRegion region{MemoryType::HOST, reinterpret_cast<uintptr_t>(bytes.data()), slice};
    std::vector<RegisteredMemory> memory;
    ASSERT_TRUE(client->RegisterRegions({region}, memory).ok());
    ASSERT_EQ(memory.size(), 1U);
    const Buffer buffer{memory[0].region, memory[0].handle};
    const KVBuffer invalid{main, buffer, 4 * slice};
    EXPECT_EQ(client->StoreAsync(kvns, {invalid}, id).code, StatusCode::INVALID_ARGUMENT);
    const KVBuffer mainSlice{main, buffer, 0};
    ASSERT_TRUE(client->StoreAsync(kvns, {mainSlice}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_EQ(state->submittedEntries.size(), 1U);
    EXPECT_EQ(state->submittedEntries.front().offset, 4 * slice);
    EXPECT_EQ(state->submittedResolvedKeys.front().gnsid, target);
    const KVBuffer draftSlice{draft, buffer, 2 * slice};
    ASSERT_TRUE(client->LoadAsync(kvns, {draftSlice}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_EQ(state->submittedEntries.size(), 1U);
    EXPECT_EQ(state->submittedEntries.front().offset, 42 * slice);
    EXPECT_EQ(state->submittedResolvedKeys.front().gnsid, target);

    ASSERT_TRUE(client->DeleteAsync(kvns, {draft}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_EQ(state->submittedResolvedKeys.size(), 1U);
    EXPECT_EQ(state->submittedResolvedKeys.front().gnsid, target);
    ASSERT_TRUE(client->Shutdown().ok());
}

TEST(KvClientImplTest, GlmBulkQueryStoreAndLoadUseTheSameLayout)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    auto config = MakeConfig({10});
    config.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    config.enableOffsetMapping = true;
    config.attrs = {
        {"model.name",             "glm-5.3"},
        {"model.base_kvns",        "cache"  },
        {"model.block_size",       "128"    },
        {"model.kv_cache_dtype",   "c8"     },
        {"model.indexer_kv_dtype", "int8"   }
    };
    ASSERT_TRUE(client->Init(config).ok());

    const std::string kvns = "cache";
    const auto key = CacheKey::FromString("model@group:0@pp_rank:0@block");
    TaskId id = kInvalidTaskId;
    TaskResult result;
    ASSERT_TRUE(client->QueryAsync(kvns, {key}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_TRUE(result.queryResult.has_value());
    EXPECT_EQ(result.queryResult->valueSizes, std::vector<std::size_t>{6979584U});

    // Start at layer 7. The preceding 256-byte indexer scale needs 256 bytes of padding.
    std::vector<std::byte> bytes(83968);
    MemoryRegion region{MemoryType::HOST, reinterpret_cast<uintptr_t>(bytes.data()), bytes.size()};
    std::vector<RegisteredMemory> memory;
    ASSERT_TRUE(client->RegisterRegions({region}, memory).ok());
    ASSERT_EQ(memory.size(), 1U);
    const Buffer buffer{memory[0].region, memory[0].handle};
    const KVBuffer slice{key, buffer, 702720};
    ASSERT_TRUE(client->StoreAsync(kvns, {slice}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_EQ(state->submittedEntries.size(), 1U);
    EXPECT_EQ(state->submittedEntries.front().offset, 702976U);
    ASSERT_TRUE(client->LoadAsync(kvns, {slice}, id).ok());
    ASSERT_TRUE(client->Wait(id, 1000, result).ok());
    ASSERT_EQ(state->submittedEntries.size(), 1U);
    EXPECT_EQ(state->submittedEntries.front().offset, 702976U);
    ASSERT_TRUE(client->Shutdown().ok());
}

TEST(KvClientImplTest, SglangIndexerReadsOnlyAlignWithModelLayout)
{
    constexpr std::uint32_t rawOffset = 16896;
    std::array<std::byte, 8448> data{};
    const MemoryRegion region{MemoryType::HOST, reinterpret_cast<uintptr_t>(data.data()),
                              data.size()};
    const struct {
        bool enableMapping;
        std::uint32_t expectedOffset;
    } cases[] = {
        {false, rawOffset},
        {true,  17408U   }
    };
    for (const auto& [enableMapping, expectedOffset] : cases) {
        SCOPED_TRACE(expectedOffset);
        auto state = std::make_shared<TestState>();
        auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
        auto config = MakeConfig({10});
        config.keyResolution.engine = InferenceEngine::SGLANG;
        config.enableOffsetMapping = enableMapping;
        config.attrs = {
            {"model.name",             "glm-5.2" },
            {"model.base_kvns",        "cache"   },
            {"model.block_size",       "64"      },
            {"model.kv_cache_dtype",   "fp8_e4m3"},
            {"model.indexer_kv_dtype", "fp8_e4m3"}
        };
        ASSERT_TRUE(client->Init(config).ok());

        std::vector<RegisteredMemory> memory;
        ASSERT_TRUE(client->RegisterRegions({region}, memory).ok());
        ASSERT_EQ(memory.size(), 1U);
        const Buffer buffer{memory[0].region, memory[0].handle};
        const KVBuffer entry{CacheKey::FromString("model_block_cp0_pp0_indexer"), buffer,
                             rawOffset};
        const std::string kvns = "cache";
        TaskId taskId = kInvalidTaskId;
        TaskResult result;
        ASSERT_TRUE(client->LoadAsync(kvns, {entry}, taskId).ok());
        ASSERT_TRUE(client->Wait(taskId, 100, result).ok());
        ASSERT_EQ(state->submittedEntries.size(), 1U);
        EXPECT_EQ(state->submittedEntries[0].offset, expectedOffset);
        EXPECT_EQ(state->submittedEntries[0].buffer.region.size, data.size());

        if (enableMapping) {
            // Reject the entire batch before enqueueing, even for an identity map.
            auto invalid = entry;
            ++invalid.offset;
            EXPECT_EQ(client->LoadAsync(kvns, {entry, invalid}, taskId).code,
                      StatusCode::INVALID_ARGUMENT);
            EXPECT_EQ(taskId, kInvalidTaskId);
            invalid = entry;
            --invalid.buffer.region.size;
            EXPECT_EQ(client->StoreAsync(kvns, {invalid}, taskId).code,
                      StatusCode::INVALID_ARGUMENT);
            EXPECT_EQ(taskId, kInvalidTaskId);
        }
    }
}

TEST(KvClientImplTest, Input_EmptyStoreCreatesCompletableEmptyTask)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("", {}, taskId);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_TRUE(result.entryStatus.empty());
    EXPECT_TRUE(state->storeCalls.empty());
}

TEST(KvClientImplTest, Input_EmptyDeleteCreatesCompletableEmptyTask)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->DeleteAsync("", {}, taskId);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_TRUE(result.entryStatus.empty());
    EXPECT_TRUE(state->deleteCalls.empty());
}

TEST(KvClientImplTest, Input_EmptyRegisterReturnsEmptyResults)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({}, results);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_TRUE(results.empty());
    EXPECT_TRUE(state->registerCalls.empty());
}

TEST(KvInitTest, InitFromTwoFilesReturnsUnsupported)
{
    EXPECT_EQ(kv::Init("default.conf", "merge.conf").code, StatusCode::UNSUPPORTED);
}

TEST(KvClientImplTest, Config_LoadFromFileProvidesClientInitConfig)
{
    constexpr const char* kConfigPath = "kv_client_impl_client_config_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "client.client_id=file-init-test\n";
        configFile << "client.namespace_value_sizes=cache:8448\n";
        configFile << "client.asu_shared_provider=1\n";
        configFile << "client.hash_table.type=RING_HASH\n";
        configFile << "client.ring_hash.virtual_node_count=128\n";
        configFile << "transport.asuIds=10,20\n";
        configFile << "transport.send_buffer_slot_size=8192\n";
        configFile << "transport.send_buffer_slot_num=2\n";
        configFile << "transport.flag_buffer_slot_size=256\n";
        configFile << "transport.flag_buffer_slot_num=32\n";
        configFile << "transport.batch_load_io_num=11\n";
        configFile << "transport.batch_store_io_num=12\n";
        configFile << "transport.delete_io_num=13\n";
        configFile << "transport.query_io_num=14\n";
        configFile << "transport.device_id=6\n";
        configFile << "transport.provider_type=fake\n";
        configFile << "transport.max_error_count=5\n";
        configFile << "transport.completion_poll_spin_limit=23\n";
        configFile << "asuInfo.20=protocol=roce,placement=device,port=6000,"
                   << "local.comm_id=192.168.1.20\n";
    }

    auto state = std::make_shared<TestState>();
    std::unique_ptr<KvClient> client =
        CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    KvClientConfig config;
    auto status = KvClientConfig::LoadFromFile(kConfigPath, config);
    if (status.ok()) { status = client->Init(config); }
    std::remove(kConfigPath);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(config.clientId, "file-init-test");
    ASSERT_EQ(config.namespaceValueSizes.count("cache"), 1U);
    EXPECT_EQ(config.namespaceValueSizes.at("cache"), 8448U);
    EXPECT_EQ(config.sharedProviderMode, SharedProviderMode::SHARED);
    EXPECT_EQ(config.attrs.at("hash_table.type"), "RING_HASH");
    EXPECT_EQ(config.attrs.at("ring_hash.virtual_node_count"), "128");
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_EQ(state->createdProviders, std::uint32_t{1});
    EXPECT_EQ(state->initProviders[10], state->initProviders[20]);
    ASSERT_EQ(state->initConfigs[20].endpoints.size(), std::size_t{1});
    EXPECT_EQ(state->initConfigs[20].endpoints[0].ip, "192.168.1.20");
    EXPECT_EQ(state->initConfigs[20].endpoints[0].protocol, Protocol::ROCE);
    EXPECT_EQ(state->initConfigs[20].deviceId, std::int32_t{6});
    for (auto nodeId : {NodeId{10}, NodeId{20}}) {
        EXPECT_EQ(state->initConfigs[nodeId].sendBufferSlotSize, std::size_t{8192});
        EXPECT_EQ(state->initConfigs[nodeId].sendBufferSlotNum, std::size_t{2});
        EXPECT_EQ(state->initConfigs[nodeId].flagBufferSlotSize, std::size_t{256});
        EXPECT_EQ(state->initConfigs[nodeId].flagBufferSlotNum, std::size_t{32});
        EXPECT_EQ(state->initConfigs[nodeId].batchLoadIoNum, std::size_t{11});
        EXPECT_EQ(state->initConfigs[nodeId].batchStoreIoNum, std::size_t{12});
        EXPECT_EQ(state->initConfigs[nodeId].deleteIoNum, std::size_t{13});
        EXPECT_EQ(state->initConfigs[nodeId].queryIoNum, std::size_t{14});
        EXPECT_EQ(state->initConfigs[nodeId].maxErrorCount, std::uint32_t{5});
        EXPECT_EQ(state->initConfigs[nodeId].completionPollSpinLimit, std::size_t{23});
    }
}

TEST(KvClientImplTest, Config_SeparatesClientAndTransportMaxInflightTasks)
{
    constexpr const char* kConfigPath = "kv_client_impl_max_inflight_tasks_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "client.maxInflightTasks=3\n";
        configFile << "client.use_batch_io_for_single_key=false\n";
        configFile << "wait_timeout_ms=321\n";
        configFile << "transport.asuIds=10\n";
        configFile << "transport.maxInflightTasks=7\n";
    }

    KvClientConfig config;
    const auto status = KvClientConfig::LoadFromFile(kConfigPath, config);
    std::remove(kConfigPath);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(config.maxInflightTasks, std::uint32_t{3});
    EXPECT_FALSE(config.useBatchIoForSingleKey);
    EXPECT_EQ(config.defaultWaitTimeoutMs, std::uint64_t{321});
    EXPECT_EQ(config.timeoutMs, std::uint64_t{321});
    ASSERT_EQ(config.transportConfigs.size(), std::size_t{1});
    EXPECT_EQ(config.transportConfigs.front().timeoutMs, std::uint64_t{321});
    EXPECT_EQ(config.transportConfigs.front().maxInflightTasks, std::uint32_t{7});
}

TEST(KvClientImplTest, Lifecycle_PublicInitRejectsInvalidSharedProviderMode)
{
    constexpr const char* kConfigPath = "kv_client_impl_invalid_shared_provider_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "client.asu_shared_provider=2\n";
        configFile << "transport.asuIds=10,20\n";
    }

    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    KvClientConfig config;
    auto status = KvClientConfig::LoadFromFile(kConfigPath, config);
    if (status.ok()) { status = client->Init(config); }
    std::remove(kConfigPath);

    EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(state->createdProviders, std::uint32_t{0});
    EXPECT_EQ(state->createdTransports, std::uint32_t{0});
}

TEST(KvClientImplTest, Lifecycle_PublicInitIndependentModeBindsMemoryAcrossMultipleAsus)
{
    constexpr const char* kConfigPath = "kv_client_impl_multi_asu_bind_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "client.asu_shared_provider=0\n";
        configFile << "transport.asuIds=10,20\n";
    }

    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    KvClientConfig config;
    auto status = KvClientConfig::LoadFromFile(kConfigPath, config);
    if (status.ok()) { status = client->Init(config); }
    std::remove(kConfigPath);
    ASSERT_TRUE(status.ok()) << status.message;

    std::vector<RegisteredMemory> registeredRegions;
    status = client->RegisterRegions({MemoryRegion{}}, registeredRegions);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(state->createdProviders, std::uint32_t{3});
    EXPECT_EQ(state->registerCalls, std::vector<NodeId>({10}));
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10, 20}));
}

TEST(KvClientImplTest, Routing_UsesRouterConfigFromClientConfigAttrs)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    config.attrs["hash_table.type"] = "CONTIGUOUS_BLOCK_AFFINITY";
    config.attrs["contiguous_block_affinity.block_count"] = "2";
    config.attrs["contiguous_block_affinity.full_spread_type"] = "RING_HASH";

    auto keyForAsu10 = FindKeyForAsu({10, 20}, 10);
    auto keyForAsu20 = FindKeyForAsu({10, 20}, 20);
    ASSERT_NE(keyForAsu10, CacheKey{});
    ASSERT_NE(keyForAsu20, CacheKey{});

    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{keyForAsu10, {}},
                                         KVBuffer{keyForAsu20, {}}
    },
                                     taskId);

    ASSERT_TRUE(status.ok()) << status.message;
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());
    EXPECT_EQ(state->storeCalls, std::vector<NodeId>({10}));
}

TEST(KvClientImplTest, ViewServer_InitFailsWhenViewReferencesMissingTransportConfig)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10, 20}
    },
        std::vector<std::uint64_t>{1});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));

    auto status = client->Init(config);

    EXPECT_EQ(status.code, StatusCode::NOT_FOUND);
    EXPECT_NE(status.message.find("nodeId=20"), std::string::npos);
}

TEST(KvClientImplTest, Query_PerKeyKeepsOriginalOrder)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    QueryResult result;
    auto status = QueryAndWait(
        *client, {MakeCacheKey("k05"), MakeCacheKey("k15"), MakeCacheKey("k25")}, result);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(result.exists, std::vector<std::uint8_t>({0, 1, 1}));
    EXPECT_EQ(result.matchedKeyCount, std::uint32_t{0});
    ExpectSameAsuSet(state->queryCalls, {10, 20});
}

TEST(KvClientImplTest, QueryAsync_CompletesThroughTransportCallback)
{
    auto state = std::make_shared<TestState>();
    state->deferCompletionCallbacks = true;
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId{kInvalidTaskId};
    auto status = client->QueryAsync("", {MakeCacheKey("k15")}, taskId);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_NE(taskId, kInvalidTaskId);

    EXPECT_FALSE(client->Check(taskId));

    ASSERT_TRUE(WaitForPendingCompletion(state, 10));
    std::vector<TaskResult> results;
    ASSERT_TRUE(client->GetFinished({taskId, kInvalidTaskId}, results).ok());
    ASSERT_EQ(results.size(), 2U);
    EXPECT_EQ(results[0].status.code, StatusCode::IN_PROGRESS);
    EXPECT_EQ(results[1].status.code, StatusCode::TASK_NOT_FOUND);

    TaskResult completionResult;
    completionResult.status = Status::OK();
    completionResult.entryStatus = {Status::OK()};
    completionResult.queryResult = QueryResult{{1}, 0};
    ASSERT_TRUE(InvokePendingCompletion(state, 10, std::move(completionResult)));

    ASSERT_TRUE(client->GetFinished({taskId, taskId}, results).ok());
    ASSERT_EQ(results.size(), 2U);
    ASSERT_TRUE(results[0].status.ok());
    ASSERT_TRUE(results[0].queryResult.has_value());
    EXPECT_EQ(results[0].queryResult->exists, std::vector<std::uint8_t>({1}));
    EXPECT_EQ(results[1].status.code, StatusCode::TASK_NOT_FOUND);
}

TEST(KvClientImplTest, Query_PerKeyDispatchFailureCancelsOtherTransports)
{
    auto state = std::make_shared<TestState>();
    state->queryFailures[20] = Status::Error(StatusCode::IO_ERROR, "fake per-key query failure");
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05"), MakeCacheKey("k15")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_EQ(result.exists, std::vector<std::uint8_t>({0, 0}));
    ExpectSameAsuSet(state->queryCalls, {20});
}

TEST(KvClientImplTest, Query_PerKeyResultSizeMismatchReturnsPartialFailed)
{
    class ShortQueryTransport final : public FakeTransport {
    public:
        explicit ShortQueryTransport(std::shared_ptr<TestState> state)
            : FakeTransport(std::move(state))
        {
        }

        Status RunQuery(BatchView<ResolvedCacheKey>, QueryResult& result) override
        {
            result.exists.clear();
            result.matchedKeyCount = 0;
            return Status::OK();
        }
    };

    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient([state] {
        ++state->createdTransports;
        return std::unique_ptr<AsuTransport>(new ShortQueryTransport(state));
    });
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
}

TEST(KvClientImplTest, Query_ComputesPrefixInOriginalKeyOrder)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    QueryResult result;
    auto status = QueryAndWait(
        *client, {MakeCacheKey("k15"), MakeCacheKey("k25"), MakeCacheKey("k05")}, result);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(result.exists, std::vector<std::uint8_t>({1, 1, 0}));
    EXPECT_EQ(result.matchedKeyCount, std::uint32_t{2});
    ExpectSameAsuSet(state->queryCalls, {10, 20});
}

TEST(KvClientImplTest, Query_PrefixAndExactCountHitsFromFirstKey)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    const std::vector<CacheKey> keys{MakeCacheKey("k15"), MakeCacheKey("k25"), MakeCacheKey("k05"),
                                     MakeCacheKey("k15")};
    QueryResult expected;
    ASSERT_TRUE(QueryAndWait(*client, keys, expected).ok());
    EXPECT_EQ(expected.exists, std::vector<std::uint8_t>({1, 1, 0, 1}));
    EXPECT_EQ(expected.matchedKeyCount, 2U);
    for (auto mode : {QueryMode::PREFIX, QueryMode::EXACT}) {
        TaskId taskId = kInvalidTaskId;
        ASSERT_TRUE(client->QueryAsync("", keys, taskId, {}, mode).ok());
        TaskResult result;
        ASSERT_TRUE(client->Wait(taskId, 1000, result).ok());
        ASSERT_TRUE(result.queryResult.has_value());
        EXPECT_EQ(result.queryResult->exists, expected.exists);
        EXPECT_EQ(result.queryResult->matchedKeyCount, expected.matchedKeyCount);
    }
}

TEST(KvClientImplTest, Query_CompletionFailuresDoNotSkipOtherTransports)
{
    auto state = std::make_shared<TestState>();
    state->checkResultStatus[10] =
        Status::Error(StatusCode::IO_ERROR, "fake query completion failure");
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05"), MakeCacheKey("k15")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ExpectSameAsuSet(state->queryCalls, {10, 20});
    EXPECT_EQ(result.exists, std::vector<std::uint8_t>({0, 1}));
}

TEST(KvClientImplTest, BackgroundRefresh_QueryReturnsErrorWithoutRetry)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);

    status = QueryAndWait(*client, {MakeCacheKey("k15")}, result);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(result.exists, std::vector<std::uint8_t>({1}));
}

TEST(KvClientImplTest, BackgroundRefresh_QueryDoesNotRefreshNonRefreshableError)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    state->firstQueryFailureCode = StatusCode::INVALID_ARGUMENT;
    state->firstQueryFailureMessage = "fake invalid argument";
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto config = MakeConfig({10, 20});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_EQ(viewServer->FetchCount(), std::size_t{1});
    EXPECT_EQ(state->createdTransports, std::uint32_t{1});
}

TEST(KvClientImplTest, BackgroundRefresh_QueryRefreshesOnIoError)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    state->firstQueryFailureCode = StatusCode::IO_ERROR;
    state->firstQueryFailureMessage = "fake io error";
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
}

TEST(KvClientImplTest, BackgroundRefresh_QueryRefreshesOnTimeout)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    state->firstQueryFailureCode = StatusCode::TIMEOUT;
    state->firstQueryFailureMessage = "fake timeout";
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
}

TEST(KvClientImplTest, BackgroundRefresh_QueryReturnsPartialFailedWhenViewFetchFails)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    viewServer->FailFetchFrom(2);
    auto config = MakeConfig({10, 20});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{1});
}

TEST(KvClientImplTest, BackgroundRefresh_LoadRecordsDispatchErrorWithoutRetry)
{
    auto state = std::make_shared<TestState>();
    state->failFirstLoad = true;
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->LoadAsync("",
                                    {
                                        KVBuffer{MakeCacheKey("k05"), {}}
    },
                                    taskId);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);
    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), std::size_t{1});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::CONNECTION_ERROR);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_TRUE(state->loadCalls.empty());
}

TEST(KvClientImplTest, BackgroundRefresh_StoreRecordsDispatchErrorWithoutRetry)
{
    auto state = std::make_shared<TestState>();
    state->failFirstStore = true;
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);
    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), std::size_t{1});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::CONNECTION_ERROR);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_TRUE(state->storeCalls.empty());
}

TEST(KvClientImplTest, BackgroundRefresh_DeleteRecordsDispatchErrorWithoutRetry)
{
    auto state = std::make_shared<TestState>();
    state->failFirstDelete = true;
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = kInvalidTaskId;
    auto status = client->DeleteAsync("", {MakeCacheKey("k05")}, taskId);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);
    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_EQ(result.entryStatus.size(), std::size_t{1});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::CONNECTION_ERROR);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_TRUE(state->deleteCalls.empty());
}

TEST(KvClientImplTest, ViewEpoch_DoesNotPublishSameOrOlderViewEpoch)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20},
            {10, 20}
    },
        std::vector<std::uint64_t>{5, 5, 4});
    auto config = MakeConfig({10, 20});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{1});
}

TEST(KvClientImplTest, SnapshotRefresh_BuildFailureKeepsOldSnapshot)
{
    auto state = std::make_shared<TestState>();
    state->failFirstQuery = true;
    auto config = MakeConfig({10});
    auto viewServer = std::make_shared<FakeViewServer>(std::vector<std::vector<NodeId>>{{10}, {20}},
                                                       std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    QueryResult result;
    auto status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(WaitForFetchCount(viewServer, 2));

    status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(state->createdTransports, std::uint32_t{1});
    EXPECT_EQ(state->queryCalls, std::vector<NodeId>({10}));
}

TEST(KvClientImplTest, MemoryRegister_RegistersOwnerAndBindsAllIndependentProviders)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}, MemoryRegion{}}, results);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(state->registerCalls, std::vector<NodeId>({10}));
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10, 20, 30}));
    ASSERT_EQ(results.size(), std::size_t{2});
    EXPECT_EQ(results[0].handle, MakeTestMrHandle(500));
    EXPECT_EQ(results[1].handle, MakeTestMrHandle(501));
    EXPECT_EQ(results[0].tokenId, std::uint32_t{900});
    EXPECT_EQ(results[1].tokenId, std::uint32_t{901});
}

TEST(KvClientImplTest, MemoryRegister_NewIndependentProviderBindsRememberedRegions)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<RegisteredMemory> results;
    ASSERT_TRUE(client->RegisterRegions({MemoryRegion{}}, results).ok());
    ASSERT_EQ(results.size(), std::size_t{1});

    state->failFirstQuery = true;
    QueryResult queryResult;
    EXPECT_EQ(QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult).code,
              StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(WaitForFetchCount(viewServer, 2));
    ASSERT_TRUE(client->Shutdown().ok());

    EXPECT_EQ(state->createdProviders, std::uint32_t{3});
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10, 20}));
}

TEST(KvClientImplTest, MemoryRegister_PartialRegisterFailureDoesNotBindProviders)
{
    auto state = std::make_shared<TestState>();
    state->returnPartialRegister = true;
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}, MemoryRegion{}}, results);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_EQ(state->registerCalls, std::vector<NodeId>({10}));
    EXPECT_EQ(state->unregisterCalls, std::vector<NodeId>({10}));
    EXPECT_TRUE(results.empty());
}

TEST(KvClientImplTest, MemoryRegister_ProviderBindFailureRollsBackOwner)
{
    auto state = std::make_shared<TestState>();
    state->failProviderBind = true;
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    std::vector<RegisteredMemory> results;
    const auto status = client->RegisterRegions({MemoryRegion{}}, results);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_EQ(state->registerCalls, std::vector<NodeId>({10}));
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10}));
    EXPECT_EQ(state->unregisterCalls, std::vector<NodeId>({10}));
    EXPECT_TRUE(results.empty());
}

TEST(KvClientImplTest, MemoryRegister_RegisterFailureDoesNotBindProviders)
{
    auto state = std::make_shared<TestState>();
    state->failRegister = true;
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
}

TEST(KvClientImplTest, MemoryRegister_SuccessWithMismatchedResultCountReturnsInternalError)
{
    auto state = std::make_shared<TestState>();
    state->mismatchRegisterResultCount = true;
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
}

TEST(KvClientImplTest, MemoryRegister_ProviderBindFailureIncludesProviderContext)
{
    auto state = std::make_shared<TestState>();
    state->failProviderBind = true;
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_NE(status.message.find("providerIndex=1"), std::string::npos);
}

TEST(KvClientImplTest, MemoryRegister_ProviderBindFailureDoesNotCacheResource)
{
    auto state = std::make_shared<TestState>();
    state->failProviderBind = true;
    auto config = MakeConfig({10, 20, 30});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10, 20},
            {10, 20, 30}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);
    ASSERT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    state->failProviderBind = false;

    state->failFirstQuery = true;
    QueryResult queryResult;
    status = QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{3});
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10}));
}

TEST(KvClientImplTest, MemoryRegister_UnregisterFailureIncludesAsuContext)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    std::vector<RegisteredMemory> registeredRegions;
    ASSERT_TRUE(client->RegisterRegions({MemoryRegion{}}, registeredRegions).ok());
    ASSERT_EQ(registeredRegions.size(), std::size_t{1});
    state->failUnregister = true;

    auto status = client->UnregisterRegions(registeredRegions);

    EXPECT_EQ(status.code, StatusCode::IO_ERROR);
    EXPECT_NE(status.message.find("handle_count=1"), std::string::npos);
}

TEST(KvClientImplTest, MemoryRegister_UnregisterReleasesBoundProvidersBeforeOwner)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());

    std::vector<RegisteredMemory> registeredRegions;
    ASSERT_TRUE(client->RegisterRegions({MemoryRegion{}}, registeredRegions).ok());
    state->unregisterCalls.clear();

    const auto status = client->UnregisterRegions(registeredRegions);

    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(state->unregisterCalls, std::vector<NodeId>({30, 20, 10, 10}));
}

TEST(KvClientImplTest, MemoryRegister_UnregisterRemovesCachedResourceBeforeFutureAsuIsAdded)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(results.size(), std::size_t{1});

    status = client->UnregisterRegions(results);
    ASSERT_TRUE(status.ok()) << status.message;
    state->providerBindCalls.clear();

    state->failFirstQuery = true;
    QueryResult queryResult;
    status = QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_TRUE(state->providerBindCalls.empty());
}

TEST(KvClientImplTest, Task_CheckKeepsTaskForWait)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    ASSERT_TRUE(CheckUntilComplete(*client, taskId));
    EXPECT_TRUE(client->Check(taskId));

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    ASSERT_TRUE(status.ok()) << status.message;

    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::TASK_NOT_FOUND);
}

TEST(ClientTaskTest, TransportTaskCompletionDoesNotReplaceLifecycleState)
{
    ClientTask ctx;
    ctx.remainingTransportTasks.store(1, std::memory_order_release);
    ctx.state.store(ClientTaskState::INFLIGHT, std::memory_order_release);

    EXPECT_FALSE(ctx.AllTransportTasksCompleted());
    EXPECT_FALSE(ctx.Done());

    ctx.remainingTransportTasks.fetch_sub(1, std::memory_order_acq_rel);

    EXPECT_TRUE(ctx.AllTransportTasksCompleted());
    EXPECT_FALSE(ctx.Done());

    ctx.state.store(ClientTaskState::COMPLETED, std::memory_order_release);
    EXPECT_TRUE(ctx.Done());
}

TEST(KvClientImplTest, Task_PassesOneCompletionCallbackPerTransportTask)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20})).ok());
    auto entries = BuildRoutedEntries({10, 20});
    ASSERT_EQ(entries.size(), std::size_t{2});

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("", entries, taskId);

    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    EXPECT_TRUE(client->Wait(taskId, 100, result).ok());
    EXPECT_EQ(state->completionCallbackCount, std::size_t{2});
}

TEST(KvClientImplTest, Task_SubmitReturnsWhileWorkerDispatchIsBlocked)
{
    auto state = std::make_shared<TestState>();
    state->blockStoreDispatch = true;
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = kInvalidTaskId;
    auto submit = std::async(std::launch::async, [&] {
        return client->StoreAsync("",
                                  {
                                      KVBuffer{MakeCacheKey("k05"), {}}
        },
                                  taskId);
    });

    bool dispatchStarted = false;
    {
        std::unique_lock<std::mutex> lock{state->storeDispatchMu};
        dispatchStarted = state->storeDispatchCv.wait_for(
            lock, std::chrono::milliseconds(100), [&] { return state->storeDispatchStarted; });
    }
    const bool submitReturned =
        submit.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready;
    {
        std::lock_guard<std::mutex> lock{state->storeDispatchMu};
        state->releaseStoreDispatch = true;
    }
    state->storeDispatchCv.notify_all();

    auto status = submit.get();
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_TRUE(dispatchStarted);
    EXPECT_TRUE(submitReturned);
    EXPECT_NE(taskId, kInvalidTaskId);

    TaskResult result;
    EXPECT_TRUE(client->Wait(taskId, 100, result).ok());
}

TEST(KvClientImplTest, Task_SubmitReturnsResourceBusyWhenQueueIsFull)
{
    auto state = std::make_shared<TestState>();
    state->blockStoreDispatch = true;
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.maxInflightTasks = 2;
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<TaskId> taskIds;
    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client
                    ->StoreAsync("",
                                 {
                                     KVBuffer{MakeCacheKey("k05"), {}}
    },
                                 taskId)
                    .ok());
    taskIds.emplace_back(taskId);

    bool dispatchStarted = false;
    {
        std::unique_lock<std::mutex> lock{state->storeDispatchMu};
        dispatchStarted = state->storeDispatchCv.wait_for(
            lock, std::chrono::milliseconds(100), [&] { return state->storeDispatchStarted; });
    }

    std::vector<Status> queuedStatuses;
    for (std::size_t index = 0; index < 2; ++index) {
        taskId = kInvalidTaskId;
        queuedStatuses.emplace_back(
            client->StoreAsync("",
                               {
                                   KVBuffer{MakeCacheKey("queued-" + std::to_string(index)), {}}
        },
                               taskId));
        if (queuedStatuses.back().ok()) { taskIds.emplace_back(taskId); }
    }

    taskId = 0;
    const auto status = client->StoreAsync("",
                                           {
                                               KVBuffer{MakeCacheKey("queue-full"), {}}
    },
                                           taskId);
    EXPECT_EQ(status.code, StatusCode::RESOURCE_BUSY);
    EXPECT_EQ(taskId, kInvalidTaskId);

    {
        std::lock_guard<std::mutex> lock{state->storeDispatchMu};
        state->releaseStoreDispatch = true;
    }
    state->storeDispatchCv.notify_all();

    ASSERT_TRUE(dispatchStarted);
    ASSERT_EQ(queuedStatuses.size(), std::size_t{2});
    EXPECT_TRUE(queuedStatuses[0].ok()) << queuedStatuses[0].message;
    EXPECT_TRUE(queuedStatuses[1].ok()) << queuedStatuses[1].message;
    for (const auto submittedTaskId : taskIds) {
        TaskResult result;
        EXPECT_TRUE(client->Wait(submittedTaskId, 100, result).ok());
    }
}

TEST(KvClientImplTest, Task_CheckUsesClientStateUntilCompletionCallback)
{
    auto state = std::make_shared<TestState>();
    state->deferCompletionCallbacks = true;
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    EXPECT_FALSE(client->Check(taskId));

    ASSERT_TRUE(WaitForPendingCompletion(state, 10));
    TaskResult completionResult;
    completionResult.status = Status::OK();
    completionResult.entryStatus = {Status::OK()};
    ASSERT_TRUE(InvokePendingCompletion(state, 10, std::move(completionResult)));
    EXPECT_TRUE(client->Check(taskId));

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    ASSERT_TRUE(status.ok()) << status.message;

    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::TASK_NOT_FOUND);
}

TEST(KvClientImplTest, Task_CheckThenWaitHandlesRefreshableChildFailure)
{
    auto state = std::make_shared<TestState>();
    state->checkResultStatus[10] = Status::Error(StatusCode::IO_ERROR, "fake child io error");
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10},
            {10, 20}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    ASSERT_TRUE(CheckUntilComplete(*client, taskId));
    EXPECT_TRUE(client->Check(taskId));
    EXPECT_EQ(viewServer->FetchCount(), std::size_t{1});

    TaskResult result;
    status = client->Wait(taskId, 100, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(WaitForFetchCount(viewServer, 2));
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
}

TEST(KvClientImplTest, Task_PartialDispatchFailureWaitsForDispatchedSubtasks)
{
    auto state = std::make_shared<TestState>();
    state->failStoreAfterFirstDispatch = true;
    state->deferCompletionCallbacks = true;
    auto client = CreateKvClient(MakeFactory(state));
    const std::vector<NodeId> asuIds{10, 20, 30};
    ASSERT_TRUE(client->Init(MakeConfig(asuIds)).ok());
    auto entries = BuildRoutedEntries(asuIds);
    ASSERT_EQ(entries.size(), asuIds.size());

    TaskId taskId = kInvalidTaskId;
    auto status = client->StoreAsync("", entries, taskId);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_NE(taskId, kInvalidTaskId);
    NodeId dispatchedAsuId = 0;
    {
        std::unique_lock<std::mutex> lock{state->completionMu};
        ASSERT_TRUE(state->completionCv.wait_for(lock, std::chrono::milliseconds(100), [&] {
            return !state->pendingCompletionCallbacks.empty();
        }));
        dispatchedAsuId = state->pendingCompletionCallbacks.begin()->first;
    }
    ASSERT_EQ(state->storeCalls.size(), std::size_t{1});
    EXPECT_EQ(state->storeCalls[0], dispatchedAsuId);
    EXPECT_FALSE(client->Check(taskId));
    EXPECT_TRUE(state->cancelCalls.empty());

    TaskResult completionResult;
    completionResult.status = Status::OK();
    completionResult.entryStatus = {Status::OK()};
    ASSERT_TRUE(InvokePendingCompletion(state, dispatchedAsuId, std::move(completionResult)));

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    EXPECT_EQ(state->completionCallbackCount, std::size_t{1});
    ASSERT_EQ(result.entryStatus.size(), std::size_t{3});
    EXPECT_EQ(std::count_if(result.entryStatus.begin(), result.entryStatus.end(),
                            [](const Status& entryStatus) { return entryStatus.ok(); }),
              1);
    EXPECT_EQ(std::count_if(result.entryStatus.begin(), result.entryStatus.end(),
                            [](const Status& entryStatus) {
                                return entryStatus.code == StatusCode::CONNECTION_ERROR;
                            }),
              1);
    EXPECT_EQ(std::count_if(result.entryStatus.begin(), result.entryStatus.end(),
                            [](const Status& entryStatus) {
                                return entryStatus.code == StatusCode::CANCELED;
                            }),
              1);
}

TEST(KvClientImplTest, Task_WaitRemovesTaskAfterCompletion)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    status = client->Wait(taskId, 10, result);
    ASSERT_TRUE(status.ok()) << status.message;

    status = client->Wait(taskId, 10, result);
    EXPECT_EQ(status.code, StatusCode::TASK_NOT_FOUND);
}

TEST(KvClientImplTest, Task_WaitTimeoutRemovesTask)
{
    auto state = std::make_shared<TestState>();
    state->deferCompletionCallbacks = true;
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k05"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    status = client->Wait(taskId, 100, result);
    EXPECT_EQ(status.code, StatusCode::TIMEOUT);

    EXPECT_TRUE(client->Check(taskId));

    ASSERT_TRUE(WaitForPendingCompletion(state, 10));
    TaskResult completionResult;
    completionResult.status = Status::OK();
    completionResult.entryStatus = {Status::OK()};
    EXPECT_TRUE(InvokePendingCompletion(state, 10, std::move(completionResult)));
    EXPECT_EQ(client->Wait(taskId, 100, result).code, StatusCode::TASK_NOT_FOUND);
}

TEST(KvClientImplTest, Task_CheckKeepsEntryStatusInOriginalOrderAcrossAsus)
{
    auto state = std::make_shared<TestState>();
    state->checkEntryStatus[10] = {Status::OK()};
    state->checkEntryStatus[20] = {Status::Error(StatusCode::IO_ERROR, "entry on asu 20")};
    state->checkEntryStatus[30] = {Status::Error(StatusCode::NOT_FOUND, "entry on asu 30")};
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());
    auto entries = BuildRoutedEntries({30, 10, 20});
    ASSERT_EQ(entries.size(), std::size_t{3});
    ASSERT_NE(entries[0].key, CacheKey{});
    ASSERT_NE(entries[1].key, CacheKey{});
    ASSERT_NE(entries[2].key, CacheKey{});

    TaskId taskId = 0;
    auto status = client->StoreAsync("", entries, taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    status = client->Wait(taskId, 100, result);

    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(result.entryStatus.size(), std::size_t{3});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::NOT_FOUND);
    EXPECT_EQ(result.entryStatus[1].code, StatusCode::OK);
    EXPECT_EQ(result.entryStatus[2].code, StatusCode::IO_ERROR);
}

TEST(KvClientImplTest, Task_LoadKeepsEntryStatusInOriginalOrderAcrossAsus)
{
    auto state = std::make_shared<TestState>();
    state->checkEntryStatus[10] = {Status::OK()};
    state->checkEntryStatus[20] = {Status::Error(StatusCode::IO_ERROR, "load entry on asu 20")};
    state->checkEntryStatus[30] = {Status::Error(StatusCode::NOT_FOUND, "load entry on asu 30")};
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());
    auto entries = BuildRoutedEntries({30, 10, 20});
    ASSERT_EQ(entries.size(), std::size_t{3});
    ASSERT_NE(entries[0].key, CacheKey{});
    ASSERT_NE(entries[1].key, CacheKey{});
    ASSERT_NE(entries[2].key, CacheKey{});

    TaskId taskId = kInvalidTaskId;
    auto status = client->LoadAsync("", entries, taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    status = client->Wait(taskId, 100, result);

    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(result.entryStatus.size(), std::size_t{3});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::NOT_FOUND);
    EXPECT_EQ(result.entryStatus[1].code, StatusCode::OK);
    EXPECT_EQ(result.entryStatus[2].code, StatusCode::IO_ERROR);
}

TEST(KvClientImplTest, Task_DeleteKeepsEntryStatusInOriginalOrderAcrossAsus)
{
    auto state = std::make_shared<TestState>();
    state->checkEntryStatus[10] = {Status::OK()};
    state->checkEntryStatus[20] = {Status::Error(StatusCode::IO_ERROR, "delete entry on asu 20")};
    state->checkEntryStatus[30] = {Status::Error(StatusCode::NOT_FOUND, "delete entry on asu 30")};
    auto client = CreateKvClient(MakeFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10, 20, 30})).ok());
    auto entries = BuildRoutedEntries({30, 10, 20});
    ASSERT_EQ(entries.size(), std::size_t{3});
    ASSERT_NE(entries[0].key, CacheKey{});
    ASSERT_NE(entries[1].key, CacheKey{});
    ASSERT_NE(entries[2].key, CacheKey{});
    std::vector<CacheKey> keys;
    keys.reserve(entries.size());
    for (const auto& entry : entries) { keys.emplace_back(entry.key); }

    TaskId taskId = kInvalidTaskId;
    auto status = client->DeleteAsync("", keys, taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    TaskResult result;
    status = client->Wait(taskId, 100, result);

    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(result.entryStatus.size(), std::size_t{3});
    EXPECT_EQ(result.entryStatus[0].code, StatusCode::NOT_FOUND);
    EXPECT_EQ(result.entryStatus[1].code, StatusCode::OK);
    EXPECT_EQ(result.entryStatus[2].code, StatusCode::IO_ERROR);
}

TEST(KvClientImplTest, SnapshotRefresh_ReusesTransportAndBindsProviderForAddedAsu)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(std::vector<std::vector<NodeId>>{
        {10},
        {10, 20}
    });
    auto client = std::make_unique<KvClientImpl>(
        MakeFactory(state), MakeViewServerFactory(viewServer), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(config).ok());

    std::vector<RegisteredMemory> results;
    auto status = client->RegisterRegions({MemoryRegion{}}, results);
    ASSERT_TRUE(status.ok()) << status.message;
    state->failFirstQuery = true;

    QueryResult result;
    status = QueryAndWait(*client, {MakeCacheKey("k05")}, result);

    EXPECT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(client->Shutdown().ok());
    EXPECT_EQ(state->createdTransports, std::uint32_t{2});
    EXPECT_EQ(state->providerBindCalls, std::vector<NodeId>({10, 20}));
}

TEST(KvClientImplTest, MemoryRegister_StoreTaskCarriesMrKeyInEntry)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state), MakeProviderFactory(state));
    ASSERT_TRUE(client->Init(MakeConfig({10})).ok());

    std::vector<RegisteredMemory> registeredRegions;
    ASSERT_TRUE(client->RegisterRegions({MemoryRegion{}}, registeredRegions).ok());
    ASSERT_EQ(registeredRegions.size(), std::size_t{1});
    KVBuffer entry{MakeCacheKey("k05"), {}};
    entry.buffer.handle = registeredRegions[0].handle;

    TaskId taskId = kInvalidTaskId;
    ASSERT_TRUE(client->StoreAsync("", {entry}, taskId).ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(taskId, 100, result).ok());

    ASSERT_EQ(state->submittedEntries.size(), std::size_t{1});
    ASSERT_TRUE(state->submittedEntries[0].mrKey.has_value());
    EXPECT_EQ(*state->submittedEntries[0].mrKey, registeredRegions[0].tokenId);
}

TEST(KvClientImplTest,
     SnapshotRefresh_RemovedAsuStopsReceivingNewRequestsButExistingTaskCanComplete)
{
    auto state = std::make_shared<TestState>();
    auto config = MakeConfig({10, 20});
    auto viewServer = std::make_shared<FakeViewServer>(
        std::vector<std::vector<NodeId>>{
            {10, 20},
            {10}
    },
        std::vector<std::uint64_t>{1, 2});
    auto client =
        std::make_unique<KvClientImpl>(MakeFactory(state), MakeViewServerFactory(viewServer));
    ASSERT_TRUE(client->Init(config).ok());

    TaskId taskId = 0;
    auto status = client->StoreAsync("",
                                     {
                                         KVBuffer{MakeCacheKey("k15"), {}}
    },
                                     taskId);
    ASSERT_TRUE(status.ok()) << status.message;

    state->failFirstQuery = true;
    QueryResult queryResult;
    status = QueryAndWait(*client, {MakeCacheKey("k05")}, queryResult);
    ASSERT_EQ(status.code, StatusCode::PARTIAL_FAILED);
    ASSERT_TRUE(WaitForFetchCount(viewServer, 2));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    TaskResult taskResult;
    ASSERT_TRUE(CheckUntilComplete(*client, taskId));
    status = client->Wait(taskId, 100, taskResult);
    EXPECT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(state->storeCalls, std::vector<NodeId>({20}));

    status = client->StoreAsync("",
                                {
                                    KVBuffer{MakeCacheKey("k15"), {}}
    },
                                taskId);
    EXPECT_TRUE(status.ok()) << status.message;
    TaskResult secondTaskResult;
    EXPECT_TRUE(client->Wait(taskId, 100, secondTaskResult).ok());
    EXPECT_EQ(state->storeCalls, std::vector<NodeId>({20, 10}));
}

TEST(KvClientImplTest, CacheKeyFactoriesOwnInputAndPreserveRepresentation)
{
    std::string text = "model@hash@1";
    const auto engine = CacheKey::FromString(text);
    text.clear();
    ASSERT_NE(engine.TryGetStringKey(), nullptr);
    EXPECT_EQ(*engine.TryGetStringKey(), "model@hash@1");
    EXPECT_EQ(engine.TryGetBinaryKey(), nullptr);
    BinaryKey bytes{};
    bytes[0] = std::byte{7};
    const auto encoded = CacheKey::FromBytes(bytes);
    bytes[0] = std::byte{9};
    ASSERT_NE(encoded.TryGetBinaryKey(), nullptr);
    EXPECT_EQ((*encoded.TryGetBinaryKey())[0], std::byte{7});
    EXPECT_EQ(encoded.TryGetStringKey(), nullptr);
    EXPECT_NE(CacheKey::FromBytes(BinaryKey{}), CacheKey::FromString(std::string(8, '\0')));
}

namespace {

std::uint32_t BaseNamespaceGnsid(std::string_view kvns)
{
    auto resolver = CreateDefaultKeyResolver({}, 0);
    ResolvedCacheKey resolvedKey;
    EXPECT_TRUE(resolver->Resolve(CacheKey::FromString(""), kvns, resolvedKey).ok());
    return resolvedKey.gnsid;
}

}  // namespace

TEST(KvClientImplTest, StringKeysUseXxh64WithAsuSeedAndLittleEndianEncoding)
{
    auto resolver = CreateDefaultKeyResolver({}, 0);
    ResolvedCacheKey result;
    for (const auto& [text, hex] : std::vector<std::pair<std::string, std::string>>{
             {"",           "cfcac3d5462138af"},
             {"abc",        "1f4573c6b5c1d119"},
             {"model@hash", "bcce7875d1eb6ebb"}
    }) {
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(text), "tenant", result).ok());
        EXPECT_EQ(CacheKeyToHex(CacheKey::FromBytes(result.keyBytes)), hex);
        EXPECT_EQ(result.gnsid, BaseNamespaceGnsid("tenant"));
    }
}

TEST(KvClientImplTest, BinaryKeysPreserveBytesAndUseRequestNamespaceOrConfiguredDefault)
{
    const BinaryKey bytes{std::byte{1}, std::byte{2}, std::byte{3}};
    for (auto engine :
         {InferenceEngine::GENERIC, InferenceEngine::VLLM_ASCEND, InferenceEngine::SGLANG}) {
        auto resolver = CreateDefaultKeyResolver({engine}, 6);
        for (const auto& [kvns, gnsid] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"",       6U         },
                 {"tenant", 463994117U },
                 {"100",    3487791290U},
                 {"0100",   2281143408U}
        }) {
            ResolvedCacheKey result;
            ASSERT_TRUE(resolver->Resolve(CacheKey::FromBytes(bytes), kvns, result).ok());
            EXPECT_EQ(result.keyBytes, bytes);
            EXPECT_EQ(result.gnsid, gnsid);
        }
    }
    EXPECT_EQ(BaseNamespaceGnsid(""), 0xa3316a09U);
}

TEST(KvClientImplTest, VllmNamespaceUsesOnlyPresentGroupAndPpFields)
{
    auto resolver = CreateDefaultKeyResolver({InferenceEngine::VLLM_ASCEND}, 0);
    auto generic = CreateDefaultKeyResolver({}, 0);
    struct Example {
        const char* input;
        const char* identity;
        const char* kvns;
    };
    for (const auto& item : std::vector<Example>{
             {"model@hash",                                             "model@hash", "tenant"           },
             {"model@group:0@hash",                                     "model@hash", "tenant_group0"    },
             {"model@pp_rank:0@hash",                                   "model@hash", "tenant_pp0"       },
             {"model@group:2@pp_rank:1@hash",                           "model@hash", "tenant_group2_pp1"},
             {"model@pp_rank:1@group:2@hash",                           "model@hash", "tenant_group2_pp1"},
             {"model@tp_rank:3@group:2@pp_rank:1@cache_role:kv@hash@7",
              "model@tp_rank:3@cache_role:kv@hash@7",                                 "tenant_group2_pp1"}
    }) {
        ResolvedCacheKey actual, expected;
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(item.input), "tenant", actual).ok());
        ASSERT_TRUE(generic->Resolve(CacheKey::FromString(item.identity), "", expected).ok());
        EXPECT_EQ(actual.keyBytes, expected.keyBytes);
        EXPECT_EQ(actual.gnsid, BaseNamespaceGnsid(item.kvns));
    }
}

TEST(KvClientImplTest, SglangPoolAndPpSelectNamespaceButCpRemainsInKey)
{
    auto resolver = CreateDefaultKeyResolver({InferenceEngine::SGLANG}, 0);
    auto generic = CreateDefaultKeyResolver({}, 0);
    ResolvedCacheKey expected;
    ASSERT_TRUE(generic->Resolve(CacheKey::FromString("model_hash_tp0_cp0"), "", expected).ok());
    for (const auto* pool : {"kv", "indexer", "indexer_scale", "swa", "future_custom_pool",
                             "custom_cp_pool", "custom_pp_pool", "custom_cp1_pp2_pool"}) {
        ResolvedCacheKey actual;
        const auto input = std::string("model_hash_tp0_cp0_pp1_") + pool;
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(input), "tenant", actual).ok());
        EXPECT_EQ(actual.keyBytes, expected.keyBytes);
        EXPECT_EQ(actual.gnsid, BaseNamespaceGnsid(std::string("tenant_") + pool + "_pp1"));
    }
    ResolvedCacheKey cp1, pp0;
    ASSERT_TRUE(
        resolver->Resolve(CacheKey::FromString("model_hash_tp0_cp1_pp1_kv"), "tenant", cp1).ok());
    EXPECT_NE(cp1.keyBytes, expected.keyBytes);
    ASSERT_TRUE(
        resolver->Resolve(CacheKey::FromString("model_hash_tp0_cp0_pp0_kv"), "tenant", pp0).ok());
    EXPECT_EQ(pp0.keyBytes, expected.keyBytes);
    EXPECT_EQ(pp0.gnsid, BaseNamespaceGnsid("tenant_kv_pp0"));
}

TEST(KvClientImplTest, UnrecognizedKeyFormatsRemainUnchanged)
{
    auto generic = CreateDefaultKeyResolver({}, 0);
    for (auto engine : {InferenceEngine::GENERIC, InferenceEngine::SGLANG}) {
        auto resolver = CreateDefaultKeyResolver({engine}, 6);
        const auto input = CacheKey::FromString("model@group:2@pp_rank:1@hash@7");
        ResolvedCacheKey actual, expected;
        ASSERT_TRUE(resolver->Resolve(input, "base", actual).ok());
        ASSERT_TRUE(generic->Resolve(input, "base", expected).ok());
        EXPECT_EQ(actual.keyBytes, expected.keyBytes);
        EXPECT_EQ(actual.gnsid, expected.gnsid);
    }
}

TEST(KvClientImplTest, InvalidNamespaceFieldsLeaveResolverOutputUnchanged)
{
    for (const auto& [engine, input] : std::vector<std::pair<InferenceEngine, const char*>>{
             {InferenceEngine::VLLM_ASCEND, "model@group:x@hash"           },
             {InferenceEngine::VLLM_ASCEND, "model@pp_rank:-1@hash"        },
             {InferenceEngine::VLLM_ASCEND, "model@pp_rank:4294967296@hash"},
             {InferenceEngine::VLLM_ASCEND, "model@group:0@group:1@hash"   },
             {InferenceEngine::SGLANG,      "model_hash_cp0_ppx_kv"        },
             {InferenceEngine::SGLANG,      "model_hash_cp0_pp1_"          }
    }) {
        auto resolver = CreateDefaultKeyResolver({engine}, 6);
        ResolvedCacheKey result{BinaryKey{std::byte{7}}, 99};
        EXPECT_EQ(resolver->Resolve(CacheKey::FromString(input), "base", result).code,
                  StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(result.keyBytes[0], std::byte{7});
        EXPECT_EQ(result.gnsid, 99U);
    }
}

TEST(IoContextTest, OnlyInvalidEpochIsUnset)
{
    IoContext context;
    EXPECT_EQ(context.epoch, kInvalidEpoch);
    EXPECT_FALSE(context.HasEpoch());
    context.epoch = 0;
    EXPECT_TRUE(context.HasEpoch());
}

TEST(KvClientImplTest, BinaryRequestsUseTheNamespaceFromTransportConfig)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10, 20});
    for (auto& transport : config.transportConfigs) { transport.attrs["kv_ns_id"] = "6"; }
    ASSERT_TRUE(client->Init(config).ok());

    TaskId task = kInvalidTaskId;
    ASSERT_TRUE(client->QueryAsync("", {MakeCacheKey("k1")}, task).ok());
    TaskResult result;
    ASSERT_TRUE(client->Wait(task, 100, result).ok());
    ASSERT_EQ(state->submittedNamespaceGroups.size(), 1U);
    EXPECT_EQ(state->submittedNamespaceGroups[0].first, 6U);

    state->submittedNamespaceGroups.clear();
    ASSERT_TRUE(client->QueryAsync("100", {MakeCacheKey("k1")}, task).ok());
    ASSERT_TRUE(client->Wait(task, 100, result).ok());
    ASSERT_EQ(state->submittedNamespaceGroups.size(), 1U);
    EXPECT_EQ(state->submittedNamespaceGroups[0].first, 3487791290U);
}

TEST(KvClientImplTest, EveryOperationUsesPerKeyNamespacesAndPreservesCallerOffsets)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    config.transportConfigs.front().attrs["kv_ns_id"] = "6";
    ASSERT_TRUE(client->Init(config).ok());
    const std::vector<KVBuffer> entries{
        {CacheKey::FromString("model@group:0@pp_rank:0@hash@7"),  {}, 17},
        {CacheKey::FromString("model@group:1@pp_rank:0@hash@7"),  {}, 31},
        {CacheKey::FromString("model@group:0@pp_rank:0@other@7"), {}, 47}
    };
    const std::vector<CacheKey> keys{entries[0].key, entries[1].key, entries[2].key};
    auto resolver = CreateDefaultKeyResolver(config.keyResolution, 6);
    const std::string kvns = "tenant";
    std::vector<ResolvedCacheKey> expected(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        ASSERT_TRUE(resolver->Resolve(keys[i], kvns, expected[i]).ok());
    }
    EXPECT_EQ(expected[0].keyBytes, expected[1].keyBytes);
    EXPECT_NE(expected[0].gnsid, expected[1].gnsid);
    for (int op = 0; op < 4; ++op) {
        state->submittedNamespaceGroups.clear();
        TaskId task = kInvalidTaskId;
        auto status = op == 0   ? client->StoreAsync(kvns, entries, task)
                      : op == 1 ? client->LoadAsync(kvns, entries, task)
                      : op == 2 ? client->QueryAsync(kvns, keys, task)
                                : client->DeleteAsync(kvns, keys, task);
        ASSERT_TRUE(status.ok()) << status.message;
        TaskResult result;
        ASSERT_TRUE(client->Wait(task, 100, result).ok());
        ASSERT_EQ(state->submittedNamespaceGroups.size(), 2U);
        EXPECT_EQ(state->submittedNamespaceGroups[0],
                  std::make_pair(expected[0].gnsid, std::vector<std::size_t>{0, 2}));
        EXPECT_EQ(state->submittedNamespaceGroups[1],
                  std::make_pair(expected[1].gnsid, std::vector<std::size_t>{1}));
        ASSERT_EQ(state->submittedResolvedKeys.size(), 1U);
        EXPECT_EQ(state->submittedResolvedKeys[0].keyBytes, expected[1].keyBytes);
        if (op < 2) { EXPECT_EQ(state->submittedEntries[0].offset, entries[1].offset); }
        EXPECT_EQ(result.entryStatus.size(), keys.size());
    }
    EXPECT_EQ(entries[0].key, keys[0]);
    EXPECT_EQ(entries[0].offset, 17U);
    EXPECT_EQ(state->createdTransports, 1U);
}

TEST(KvClientImplTest, InvalidKeysAreRejectedBeforeAnyOperationIsSubmitted)
{
    auto state = std::make_shared<TestState>();
    auto client = CreateKvClient(MakeFactory(state));
    auto config = MakeConfig({10});
    config.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
    ASSERT_TRUE(client->Init(config).ok());
    const auto key = CacheKey::FromString("model@group:bad@hash");
    const std::vector<KVBuffer> entries{
        {key, {}}
    };
    TaskId task = 42;
    EXPECT_EQ(client->StoreAsync("", entries, task).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(task, kInvalidTaskId);
    EXPECT_EQ(client->LoadAsync("", entries, task).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(client->QueryAsync("", {key}, task).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(client->DeleteAsync("", {key}, task).code, StatusCode::INVALID_ARGUMENT);
    EXPECT_TRUE(state->submittedOpTypes.empty());
}

TEST(KvClientImplTest, KeyEngineConfigIsParsedWithoutLayerLayoutParameters)
{
    const std::string path = "key-engine-test.conf";
    for (const auto& [name, engine] : std::vector<std::pair<const char*, InferenceEngine>>{
             {"vllm_ascend", InferenceEngine::VLLM_ASCEND},
             {"sglang",      InferenceEngine::SGLANG     },
             {"generic",     InferenceEngine::GENERIC    },
             {"other",       InferenceEngine::GENERIC    }
    }) {
        {
            std::ofstream file(path);
            file << "inference.engine=" << name << "\n";
        }
        KvClientConfig config;
        ASSERT_TRUE(KvClientConfig::LoadFromFile(path, config).ok());
        EXPECT_EQ(config.keyResolution.engine, engine);
    }
    std::remove(path.c_str());
}

}  // namespace kv::test
