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

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include "offloadable.h"
#include "prefetchable.h"
#include "proxy_interface.h"
#include "proxy_store.h"
#include "status/status.h"
#include "store.h"
#include "type/dict.h"

namespace UC::Proxy {

using UC::Store::Offloadable;
using UC::Store::Prefetchable;

/**
 * @brief An assembled Store pipeline: the layers, their setup, and their
 *        teardown.
 *
 * The pipeline description names the layers "'|'-separated, head first";
 * each layer is created by a StoreFactory and configured with one and
 * the same merged dict. Assembly is two passes: every instance is
 * created first (nothing is set up while the chain is incomplete), then
 * the layers are set up bottom-up -- the pipeline's only wiring rule is
 * that a non-tail layer finds the Store below it under the
 * "__ucm_lower_store__" pointer key of its own config copy.
 *
 * On any failure the already-created layers are destroyed head first, so
 * a half-set-up pipeline leaves nothing behind; a successfully created
 * pipeline is destroyed the same way in ~Pipeline, because every layer
 * holds a raw pointer to the layer below it.
 */
class Pipeline final {
public:
    /** Creates one Store instance per layer name. */
    using StoreFactory =
        std::function<Expected<std::unique_ptr<StoreHandle>>(const std::string& name)>;

    /**
     * @brief Assembles the pipeline over the built-in plugin factory.
     *        See the three-argument overload for the contract.
     */
    static Expected<std::unique_ptr<Pipeline>> Create(const std::string& spec, const Dict& merged)
    {
        return Create(spec, merged, DefaultFactory());
    }

    /**
     * @brief Assembles the pipeline over an injected factory.
     *
     * @param spec   Pipeline description: "'|'-separated layer names,
     *               head first"; whitespace around a name is trimmed and
     *               matching is case-insensitive (names normalize to the
     *               lower-case built-in names). An empty name or a name
     *               repeating an earlier one is rejected.
     * @param merged Configuration handed, as one and the same dict, to
     *               every layer's Setup; each Store picks the keys it
     *               knows and ignores the rest.
     * @param factory Creates the instances, head first; the names it
     *                receives are the normalized spec segments.
     * @return The assembled pipeline; a non-Ok status names the layer
     *         and the failure.
     */
    static Expected<std::unique_ptr<Pipeline>> Create(const std::string& spec, const Dict& merged,
                                                      const StoreFactory& factory)
    {
        auto names = ParseSpec(spec);
        if (!names) { return names.Error(); }

        constexpr std::size_t kDirectIoAlignment = 4096;
        Dict normalized = merged;
        std::size_t blockSize{0};
        normalized.Get("block_size", blockSize, Dict::Optional, Dict::Positive);
        if (Status st = normalized.Result(); st.Failure()) { return st; }
        if (blockSize != 0) {
            const std::size_t aligned =
                (blockSize + kDirectIoAlignment - 1) & ~(kDirectIoAlignment - 1);
            if (aligned > static_cast<std::size_t>(INT64_MAX)) {
                return Status::InvalidParam("pipeline: block size {} supports no {}-byte alignment",
                                            blockSize, kDirectIoAlignment);
            }
            normalized.Set("block_size", static_cast<std::int64_t>(aligned));
        }

        std::unique_ptr<Pipeline> pipeline{new Pipeline()};
        // Pass 1: create every layer, head first; nothing is set up yet.
        for (const auto& name : names.Value()) {
            auto handle = factory(name);
            if (!handle) { return handle.Error(); }
            if (handle.Value()->Get() == nullptr) {
                return Status::InvalidParam("pipeline: layer '{}' has no store instance", name);
            }
            pipeline->layers_.push_back(std::move(handle.Value()));
        }
        // Pass 2: set up bottom-up; a non-tail layer finds the layer
        // below it under the "__ucm_lower_store__" pointer key.
        for (std::size_t i = pipeline->layers_.size(); i-- > 0;) {
            Dict layerConfig = normalized;
            if (i + 1 < pipeline->layers_.size()) {
                layerConfig.Set("__ucm_lower_store__", pipeline->layers_[i + 1]->Get());
            }
            if (Status st = pipeline->layers_[i]->Get()->Setup(layerConfig); st.Failure()) {
                return Status::InvalidParam("pipeline: layer '{}' setup failed: {}",
                                            names.Value()[i], st.ToString());
            }
        }
        return pipeline;
    }

    ~Pipeline()
    {
        // Head dies first: every layer holds a raw pointer to the layer
        // below it, so all users go before the used.
        for (auto& layer : layers_) { layer.reset(); }
    }

    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    /** The head layer: the only Store the proxy's callers ever touch. */
    Store* Head() const { return layers_.front()->Get(); }

private:
    Pipeline() = default;

    static Expected<std::vector<std::string>> ParseSpec(const std::string& spec)
    {
        const auto normalize = [](std::string text) {
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
                text.erase(text.begin());
            }
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
                text.erase(text.end() - 1);
            }
            for (char& c : text) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return text;
        };

        std::vector<std::string> names;
        std::unordered_set<std::string> seen;
        std::size_t begin = 0;
        while (true) {
            const std::size_t bar = spec.find('|', begin);
            std::string segment =
                spec.substr(begin, bar == std::string::npos ? std::string::npos : bar - begin);
            segment = normalize(std::move(segment));
            if (segment.empty()) {
                return Status::InvalidParam("pipeline spec '{}': empty layer name", spec);
            }
            if (!seen.insert(segment).second) {
                return Status::InvalidParam("pipeline spec '{}': duplicate layer '{}'", spec,
                                            segment);
            }
            names.push_back(std::move(segment));
            if (bar == std::string::npos) { break; }
            begin = bar + 1;
        }
        return names;
    }

    static StoreFactory DefaultFactory()
    {
        return [](const std::string& name) -> Expected<std::unique_ptr<StoreHandle>> {
            auto opened = PluginStoreHandle::Open(name);
            if (!opened) { return opened.Error(); }
            return std::move(opened.Value());
        };
    }

    std::vector<std::unique_ptr<StoreHandle>> layers_;  // head first
};

/**
 * @brief Scheduler of a pipeline: the metadata plane of the head Store,
 *        plus the offload bookkeeping.
 */
class ProxyScheduler final : public Scheduler {
public:
    explicit ProxyScheduler(Store* head) : head_{head} {}

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        return head_->Lookup(blockIds);
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override
    {
        return head_->LookupOnPrefix(blockIds);
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override
    {
        return head_->LookupOnReverse(blockIds);
    }

    void Touch(const std::vector<BlockId>& blockIds) override { head_->Touch(blockIds); }

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override
    {
        return head_->PrepareLoad(blockIds);
    }

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override
    {
        head_->FinishLoad(blockIds, success);
    }

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override
    {
        return head_->PrepareDump(blockIds);
    }

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override
    {
        head_->FinishDump(blockIds, success);
        if (success && head_->AsOffloadable() != nullptr) {
            pendingOffload_.insert(blockIds.begin(), blockIds.end());
        }
    }

    Expected<std::vector<BlockId>> PreparePrefetch(const std::vector<BlockId>& blockIds) override
    {
        if (Prefetchable* prefetchable = head_->AsPrefetchable()) {
            return prefetchable->PreparePrefetch(blockIds);
        }
        return std::vector<BlockId>{};
    }

    void FinishPrefetch(const std::vector<BlockId>& blockIds, bool success) override
    {
        if (Prefetchable* prefetchable = head_->AsPrefetchable()) {
            prefetchable->FinishPrefetch(blockIds, success);
        }
    }

    Expected<std::vector<BlockId>> PrepareOffload() override
    {
        if (Offloadable* offloadable = head_->AsOffloadable()) {
            std::vector<BlockId> offered(pendingOffload_.begin(), pendingOffload_.end());
            auto accepted = offloadable->PrepareOffload(offered);
            if (accepted) { pendingOffload_.clear(); }
            return accepted;
        }
        return std::vector<BlockId>{};
    }

    void FinishOffload(const std::vector<BlockId>& blockIds, bool success) override
    {
        if (Offloadable* offloadable = head_->AsOffloadable()) {
            offloadable->FinishOffload(blockIds, success);
            if (!success) { pendingOffload_.insert(blockIds.begin(), blockIds.end()); }
        }
    }

private:
    Store* head_;
    /* dumped, not yet demoted */
    std::unordered_set<BlockId> pendingOffload_;
};

/**
 * @brief Worker of a pipeline: the data plane of the head Store, plus
 *        the null-object fallbacks for the capability jobs.
 */
class ProxyWorker final : public Worker {
public:
    explicit ProxyWorker(Store* head) : head_{head} {}

    Status Load(std::size_t jobId, JobDescriptor job) override
    {
        return head_->Load(jobId, std::move(job));
    }

    Status Dump(std::size_t jobId, JobDescriptor job) override
    {
        return head_->Dump(jobId, std::move(job));
    }

    Status Prefetch(std::size_t jobId, std::vector<BlockId> blockIds) override
    {
        if (Prefetchable* prefetchable = head_->AsPrefetchable()) {
            return prefetchable->Prefetch(jobId, std::move(blockIds));
        }
        return AcceptNullJob(jobId);
    }

    Status Offload(std::size_t jobId, std::vector<BlockId> blockIds) override
    {
        if (Offloadable* offloadable = head_->AsOffloadable()) {
            return offloadable->Offload(jobId, std::move(blockIds));
        }
        return AcceptNullJob(jobId);
    }

    std::vector<std::pair<std::size_t, bool>> GetFinished() override
    {
        std::vector<std::pair<std::size_t, bool>> finished = head_->GetFinished();
        for (const std::size_t jobId : nullJobs_) { finished.emplace_back(jobId, true); }
        nullJobs_.clear();
        return finished;
    }

    Status Wait(std::size_t jobId) override
    {
        const auto nullJob = std::find(nullJobs_.begin(), nullJobs_.end(), jobId);
        if (nullJob != nullJobs_.end()) {
            nullJobs_.erase(nullJob);
            return Status::Ok();
        }
        return head_->Wait(jobId);
    }

private:
    /* Accepted and completed immediately; a duplicate id is still loud. */
    Status AcceptNullJob(std::size_t jobId)
    {
        if (std::find(nullJobs_.begin(), nullJobs_.end(), jobId) != nullJobs_.end()) {
            return Status::DuplicateKey("job {} is already in flight", jobId);
        }
        nullJobs_.push_back(jobId);
        return Status::Ok();
    }

    Store* head_;
    /* accepted null jobs awaiting their synthesized completion */
    std::vector<std::size_t> nullJobs_;
};

}  // namespace UC::Proxy
