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
#include "cache_store.h"
#include <algorithm>
#include <new>
#include <string>
#include "cache_buffer.h"
#include "logger.h"
#include "memory/dma/dma_engine_registry.h"
#include "policy/replacement_policy_registry.h"

namespace UC::Store {
namespace {

void ShowConfig(const CacheConfig& cfg)
{
    constexpr const char* ns = "CacheStore";
    std::string buildType = UCM_BUILD_TYPE;
    if (buildType.empty()) { buildType = "Release"; }
    UC_INFO_UNLIMITED("{}-{}({}).", ns, UCM_COMMIT_ID, buildType);
    UC_INFO_UNLIMITED("Set {}::UniqueId to {}.", ns, cfg.uniqueId);
    UC_INFO_UNLIMITED("Set {}::LlmRole to {}.", ns, cfg.llmRole);
    UC_INFO_UNLIMITED("Set {}::WorkerNumber to {}.", ns, cfg.nWorker);
    UC_INFO_UNLIMITED("Set {}::WorkerIndex to {}.", ns, cfg.workerIndex);
    UC_INFO_UNLIMITED("Set {}::DeviceId to {}.", ns, cfg.deviceId);
    UC_INFO_UNLIMITED("Set {}::BlockSize to {}.", ns, cfg.blockSize);
    UC_INFO_UNLIMITED("Set {}::CapacityGb to {}.", ns, cfg.capacityGb);
    UC_INFO_UNLIMITED("Set {}::BlockTotalNumber to {}.", ns, cfg.blockTotalNumber);
    UC_INFO_UNLIMITED("Set {}::ReplacementPolicy to {}.", ns, cfg.replacementPolicy);
    UC_INFO_UNLIMITED("Set {}::ForceHugePage to {}.", ns, cfg.forceHugePage);
    const std::string dmaEngine = cfg.dmaEngine.empty() ? "<default>" : cfg.dmaEngine;
    UC_INFO_UNLIMITED("Set {}::DmaEngine to {}.", ns, dmaEngine);
    UC_INFO_UNLIMITED("Set {}::DmaStreamNumber to {}.", ns, cfg.nDmaStream);
    UC_INFO_UNLIMITED("Set {}::TierBatchSize to {}.", ns, cfg.tierBatchSize);
    UC_INFO_UNLIMITED("Set {}::IsolationMs to {}.", ns, cfg.isolationMs);
    UC_INFO_UNLIMITED("Set {}::PrefetchWindowRatio to {}.", ns, cfg.prefetchWindowRatio);
    UC_INFO_UNLIMITED("Set {}::LoadExclusiveBufferNumber to {} ({} effective).", ns,
                      cfg.loadExclusiveNum,
                      std::min(cfg.loadExclusiveNum, cfg.blockTotalNumber / 2));
}

}  // namespace

Status CacheStore::Setup(const Dict& config)
{
    auto parsed = CacheConfig::From(config);
    if (!parsed) { return parsed.Error(); }
    CacheConfig cfg = std::move(parsed.Value());
    ShowConfig(cfg);

    // Pool shape: a block count with no layout is rejected before any
    // resource is touched; the 0 of RequiredMetaSize also absorbs every
    // wraparound of the narrowed slot count.
    const std::uint32_t nSlot = static_cast<std::uint32_t>(cfg.blockTotalNumber);
    const std::size_t metaSize = CacheBuffer::RequiredMetaSize(nSlot);
    if (metaSize == 0) {
        return Status::InvalidParam(
            "CacheStore::Setup: block total number {} supports no pool layout",
            cfg.blockTotalNumber);
    }
    const std::size_t dataSize = CacheBuffer::RequiredDataSize(nSlot, cfg.blockSize);

    // Resolve the policy before the domain is grabbed: a configuration
    // error must hold no name and make no peer wait.
    std::unique_ptr<ReplacementPolicy> policy;
    const bool scheduler = cfg.llmRole == "scheduler";
    if (scheduler) {
        try {
            auto created = ReplacementPolicyRegistry::Instance().Create(cfg.replacementPolicy);
            if (!created) { return created.Error(); }
            policy.reset(created.Value());
        } catch (const std::bad_alloc&) {
            return Status::OutOfMemory("CacheStore::Setup: allocating the replacement policy");
        }
    }

    if (Status st =
            region_.Setup(cfg.uniqueId, cfg.nWorker + 1, metaSize, dataSize, cfg.forceHugePage);
        st.Failure()) {
        return st;
    }
    // Workers race for the name; the scheduler joins directly.
    if (Status st = scheduler ? region_.Attach() : region_.Create(); st.Failure()) {
        UnwindBootstrap();
        return st;
    }
    if (Status st = scheduler ? BootstrapAsScheduler(cfg, std::move(policy))
                              : BootstrapAsWorker(cfg, nSlot);
        st.Failure()) {
        UnwindBootstrap();
        return st;
    }
    return Status::Ok();
}

std::pair<std::vector<std::uint8_t>, bool> CacheStore::Lookup(const std::vector<BlockId>& blockIds)
{
    return scheduler_->Lookup(blockIds);
}

std::pair<std::int64_t, bool> CacheStore::LookupOnPrefix(const std::vector<BlockId>& blockIds)
{
    return scheduler_->LookupOnPrefix(blockIds);
}

std::pair<std::int64_t, bool> CacheStore::LookupOnReverse(const std::vector<BlockId>& blockIds)
{
    return scheduler_->LookupOnReverse(blockIds);
}

void CacheStore::Touch(const std::vector<BlockId>& blockIds) { scheduler_->Touch(blockIds); }

Status CacheStore::PrepareLoad(const std::vector<BlockId>& blockIds)
{
    return scheduler_->PrepareLoad(blockIds);
}

void CacheStore::FinishLoad(const std::vector<BlockId>& blockIds, bool success)
{
    scheduler_->FinishLoad(blockIds, success);
}

Expected<std::vector<std::uint8_t>> CacheStore::PrepareDump(const std::vector<BlockId>& blockIds)
{
    return scheduler_->PrepareDump(blockIds);
}

void CacheStore::FinishDump(const std::vector<BlockId>& blockIds, bool success)
{
    scheduler_->FinishDump(blockIds, success);
}

Status CacheStore::Load(std::size_t jobId, JobDescriptor job)
{
    return worker_->Load(jobId, std::move(job));
}

Status CacheStore::Dump(std::size_t jobId, JobDescriptor job)
{
    return worker_->Dump(jobId, std::move(job));
}

std::vector<std::pair<std::size_t, bool>> CacheStore::GetFinished()
{
    return worker_->GetFinished();
}

Status CacheStore::Wait(std::size_t jobId) { return worker_->Wait(jobId); }

Expected<std::vector<BlockId>> CacheStore::PreparePrefetch(const std::vector<BlockId>& blockIds)
{
    return scheduler_->PreparePrefetch(blockIds);
}

void CacheStore::FinishPrefetch(const std::vector<BlockId>& blockIds, bool success)
{
    scheduler_->FinishPrefetch(blockIds, success);
}

Status CacheStore::Prefetch(std::size_t jobId, std::vector<BlockId> blockIds)
{
    return worker_->Prefetch(jobId, std::move(blockIds));
}

Prefetchable* CacheStore::AsPrefetchable() { return this; }

Expected<std::vector<BlockId>> CacheStore::PrepareOffload(const std::vector<BlockId>& blockIds)
{
    return scheduler_->PrepareOffload(blockIds);
}

void CacheStore::FinishOffload(const std::vector<BlockId>& blockIds, bool success)
{
    scheduler_->FinishOffload(blockIds, success);
}

Status CacheStore::Offload(std::size_t jobId, std::vector<BlockId> blockIds)
{
    return worker_->Offload(jobId, std::move(blockIds));
}

Offloadable* CacheStore::AsOffloadable() { return this; }

Status CacheStore::BootstrapAsScheduler(CacheConfig& cfg, std::unique_ptr<ReplacementPolicy> policy)
{
    auto buffer = CacheBuffer::Open(region_.MetaRegion(), region_.DataRegion(), policy.get(),
                                    static_cast<std::uint64_t>(cfg.isolationMs));
    if (!buffer) { return buffer.Error(); }
    try {
        scheduler_ = std::make_unique<CacheScheduler>(std::move(buffer.Value()), std::move(policy),
                                                      std::move(cfg));
    } catch (const std::bad_alloc&) {
        return Status::OutOfMemory("CacheStore::Setup: allocating the scheduler core");
    }
    return Status::Ok();
}

Status CacheStore::BootstrapAsWorker(CacheConfig& cfg, std::uint32_t nSlot)
{
    // The engine kind is a configuration verdict: it is resolved before
    // the core is allocated, so a bogus name fails while nothing is
    // held. Each half of the data plane drives its own instance.
    auto dumpCreated = Transfer::DmaEngineRegistry::Instance().Create(cfg.dmaEngine);
    if (!dumpCreated) { return dumpCreated.Error(); }
    auto relayCreated = Transfer::DmaEngineRegistry::Instance().Create(cfg.dmaEngine);
    if (!relayCreated) { return relayCreated.Error(); }
    std::unique_ptr<Transfer::DmaEngine> dumpEngine{dumpCreated.Value()};
    std::unique_ptr<Transfer::DmaEngine> relayEngine{relayCreated.Value()};

    const auto adopt = [this, &cfg](Expected<CacheBuffer> buffer) -> Status {
        if (!buffer) { return buffer.Error(); }
        try {
            worker_ = std::make_unique<CacheWorker>(std::move(buffer.Value()), std::move(cfg));
        } catch (const std::bad_alloc&) {
            return Status::OutOfMemory("CacheStore::Setup: allocating the worker core");
        }
        return Status::Ok();
    };
    // The creator initializes the pool and keeps the instance Create built:
    // its local view holds by construction what an Open would have rebuilt
    // from the shared state.
    Expected<CacheBuffer> buffer =
        region_.Creator()
            ? CacheBuffer::Create(region_.MetaRegion(), region_.DataRegion(), nSlot, cfg.blockSize)
            : CacheBuffer::Open(region_.MetaRegion(), region_.DataRegion());
    if (Status st = adopt(std::move(buffer)); st.Failure()) { return st; }
    return worker_->Setup(std::move(dumpEngine), std::move(relayEngine), region_.DataRegion(),
                          region_.DataSize());
}

void CacheStore::UnwindBootstrap() noexcept
{
    scheduler_.reset();
    worker_.reset();
    // The fresh region joins the serve thread, closes the listener, and
    // releases the mappings: the instance is back to the pre-Setup state.
    region_ = CacheRegion{};
}

}  // namespace UC::Store
