// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <vector>
#include "kv_client.h"

namespace UC::AsuStore::test {

inline kv::Status Failure(const char* text)
{
    return kv::Status::Error(kv::StatusCode::IO_ERROR, text);
}

struct FakeSharedState {
    int shutdowns{0};
    int submitCalls{0};
    int registerCalls{0};
    bool failAfterFirstRegion{false};
    bool failUnregister{false};
    kv::Status initStatus;
    kv::Status submitStatus;
    std::vector<kv::KvClientConfig> initConfigs;
    std::vector<std::string> requestNamespaces;
    std::vector<std::function<kv::Status()>> prerequisites;
    std::vector<kv::MRHandle> entryHandles;
    std::vector<kv::MRHandle> registered;
    std::vector<kv::MRHandle> unregisterAttempts;
    std::set<kv::TaskId> pending;
};

class FakeSharedClient final : public kv::KvClient {
public:
    explicit FakeSharedClient(std::shared_ptr<FakeSharedState> state) : state_(std::move(state)) {}

    kv::Status Init(const kv::KvClientConfig& config) override
    {
        state_->initConfigs.push_back(config);
        return state_->initStatus;
    }
    kv::Status Shutdown() override
    {
        ++state_->shutdowns;
        if (state_->failAfterFirstRegion && state_->failUnregister) {
            return Failure("injected unregistration failure for A");
        }
        return UnregisterRegions(state_->registered);
    }
    kv::Status QueryAsync(const std::vector<kv::CacheKey>& keys, kv::TaskId& task,
                          const kv::IoOptions& options) override
    {
        queryCount_ = keys.size();
        return Submit(task, options);
    }
    kv::Status LoadAsync(const std::vector<kv::KVBuffer>& entries, kv::TaskId& task,
                         const kv::IoOptions& options) override
    {
        return StoreAsync(entries, task, options);
    }
    kv::Status StoreAsync(const std::vector<kv::KVBuffer>& entries, kv::TaskId& task,
                          const kv::IoOptions& options) override
    {
        for (const auto& entry : entries) { state_->entryHandles.push_back(entry.buffer.handle); }
        return Submit(task, options);
    }
    kv::Status DeleteAsync(const std::vector<kv::CacheKey>&, kv::TaskId&,
                           const kv::IoOptions&) override { return Failure("unsupported"); }
    bool Check(kv::TaskId) override { return true; }
    kv::Status Wait(kv::TaskId task, std::uint64_t, kv::TaskResult& result) override
    {
        if (!state_->pending.erase(task)) { return Failure("task is absent"); }
        if (queryCount_) {
            result.queryResult.emplace();
            result.queryResult->exists.assign(queryCount_, 1);
            queryCount_ = 0;
        }
        return kv::Status::OK();
    }
    kv::Status RegisterRegions(const std::vector<kv::MemoryRegion>& regions,
                               std::vector<kv::RegisteredMemory>& registered) override
    {
        ++state_->registerCalls;
        if (state_->failAfterFirstRegion && regions.size() == 2) {
            state_->registered.push_back(1);
            const auto status = UnregisterRegions(state_->registered);
            if (status.ok()) { state_->registered.clear(); }
            return Failure("injected registration failure for B");
        }
        for (const auto& region : regions) {
            const auto handle = static_cast<kv::MRHandle>(state_->registered.size() + 1);
            state_->registered.push_back(handle);
            registered.push_back({region, handle, 0});
        }
        return kv::Status::OK();
    }
    kv::Status UnregisterRegions(const std::vector<kv::MRHandle>& handles) override
    {
        state_->unregisterAttempts.insert(state_->unregisterAttempts.end(), handles.begin(), handles.end());
        return state_->failUnregister ? Failure("injected unregistration failure") : kv::Status::OK();
    }

private:
    kv::Status Submit(kv::TaskId& task, const kv::IoOptions& options)
    {
        ++state_->submitCalls;
        if (!state_->submitStatus.ok()) { return state_->submitStatus; }
        state_->requestNamespaces.push_back(options.kvns);
        state_->prerequisites.push_back(options.prerequisite);
        task = next_++;
        state_->pending.insert(task);
        return kv::Status::OK();
    }
    std::shared_ptr<FakeSharedState> state_;
    std::size_t queryCount_{0};
    kv::TaskId next_{1};
};

inline std::unique_ptr<kv::KvClient> MakeFakeSharedClient(const std::shared_ptr<FakeSharedState>& state)
{
    return std::make_unique<FakeSharedClient>(state);
}

}  // namespace UC::AsuStore::test
