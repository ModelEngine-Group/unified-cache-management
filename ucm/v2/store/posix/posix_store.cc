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
#include "posix_store.h"
#include <string>
#include <unordered_set>
#include <utility>
#include "logger.h"

namespace UC::Store {
namespace {

void ShowConfig(const PosixConfig& cfg)
{
    constexpr const char* ns = "PosixStore";
    std::string buildType = UCM_BUILD_TYPE;
    if (buildType.empty()) { buildType = "Release"; }
    UC_INFO_UNLIMITED("{}-{}({}).", ns, UCM_COMMIT_ID, buildType);
    UC_INFO_UNLIMITED("Set {}::UniqueId to {}.", ns, cfg.uniqueId);
    UC_INFO_UNLIMITED("Set {}::LlmRole to {}.", ns, cfg.llmRole);
    UC_INFO_UNLIMITED("Set {}::WorkerNumber to {}.", ns, cfg.nWorker);
    UC_INFO_UNLIMITED("Set {}::WorkerIndex to {}.", ns, cfg.workerIndex);
    UC_INFO_UNLIMITED("Set {}::DeviceId to {}.", ns, cfg.deviceId);
    UC_INFO_UNLIMITED("Set {}::BlockSize to {}.", ns, cfg.blockSize);
    UC_INFO_UNLIMITED("Set {}::RootPaths to {}.", ns, cfg.rootPaths);
    UC_INFO_UNLIMITED("Set {}::Capacity to {} bytes ({}GB).", ns, cfg.capacity, cfg.capacity >> 30);
    UC_INFO_UNLIMITED("Set {}::ShardBytes to {}.", ns, cfg.shardBytes);
    UC_INFO_UNLIMITED("Set {}::SuffixMode to {}.", ns, cfg.suffixMode);
    const std::string ioEngine = cfg.ioEngine.empty() ? "<default>" : cfg.ioEngine;
    UC_INFO_UNLIMITED("Set {}::IoEngine to {}.", ns, ioEngine);
    UC_INFO_UNLIMITED("Set {}::IoDepth to {}.", ns, cfg.ioDepth);
    UC_INFO_UNLIMITED("Set {}::IoDirect to {}.", ns, cfg.ioDirect);
    UC_INFO_UNLIMITED("Set {}::IoChunkBytes to {}.", ns, cfg.ioChunkBytes);
    UC_INFO_UNLIMITED("Set {}::IoTimeoutMs to {}.", ns, cfg.ioTimeoutMs);
    UC_INFO_UNLIMITED("Set {}::OpTimeoutMs to {}.", ns, cfg.opTimeoutMs);
    UC_INFO_UNLIMITED("Set {}::OpenThreads to {}.", ns, cfg.openThreads);
    UC_INFO_UNLIMITED("Set {}::HotnessRefresh to {}.", ns, cfg.hotnessRefresh);
    UC_INFO_UNLIMITED("Set {}::LookupThreads to {}.", ns, cfg.lookupThreads);
    UC_INFO_UNLIMITED("Set {}::RefreshThreads to {}.", ns, cfg.refreshThreads);
    UC_INFO_UNLIMITED("Set {}::FinalizeThreads to {}.", ns, cfg.finalizeThreads);
}

}  // namespace

Status PosixStore::Setup(const Dict& config)
{
    auto parsed = PosixConfig::From(config);
    if (!parsed) { return parsed.Error(); }
    cfg_ = std::move(parsed.Value());
    ShowConfig(cfg_);
    if (cfg_.capacity > 0) {
        UC_WARN(
            "posix store: posix_capacity={} is not enforced yet -- capacity governance is not "
            "implemented",
            cfg_.capacity);
    }
    fs_ = std::make_unique<PosixFs>(cfg_.uniqueId, cfg_.rootPaths, cfg_.shardBytes, cfg_.suffixMode,
                                    cfg_.ioDirect);
    if (cfg_.llmRole == "scheduler") {
        if (Status st = fs_->Bootstrap(); st.Failure()) { return st; }
        if (Status st = MakeProber(); st.Failure()) { return st; }
        if (cfg_.hotnessRefresh) {
            if (Status st = MakeToucher(); st.Failure()) { return st; }
        }
        if (Status st = MakeFinalizer(); st.Failure()) { return st; }
        return Status::Ok();
    }
    if (Status st = MakeReactor(); st.Failure()) { return st; }
    return Status::Ok();
}

std::pair<std::vector<std::uint8_t>, bool> PosixStore::Lookup(const std::vector<BlockId>& blockIds)
{
    if (!prober_) { return {std::vector<std::uint8_t>(blockIds.size(), 0), false}; }
    // Nothing sits below this store: no miss of the query is prefetchable.
    return {prober_->ProbeAll(blockIds), false};
}

std::pair<std::int64_t, bool> PosixStore::LookupOnPrefix(const std::vector<BlockId>& blockIds)
{
    if (!prober_) { return {-1, false}; }
    return {prober_->ProbeOnPrefix(blockIds), false};
}

std::pair<std::int64_t, bool> PosixStore::LookupOnReverse(const std::vector<BlockId>& blockIds)
{
    if (!prober_) { return {-1, false}; }
    return {prober_->ProbeOnReverse(blockIds), false};
}

// Fire-and-forget: the caller's thread never waits on storage.
void PosixStore::Touch(const std::vector<BlockId>& blockIds)
{
    if (toucher_) { toucher_->Touch(blockIds); }
}

Status PosixStore::PrepareLoad(const std::vector<BlockId>& /*blockIds*/)
{
    // The gate this method would hold is left open on purpose: the read's
    // own open is the existence check -- a missing block fails its job
    // with the same NotFound a pre-walk would have returned, one open
    // later -- and a pre-walk would cost every load a round trip per
    // block to re-establish what the dispatching Lookup already knew.
    return Status::Ok();
}

void PosixStore::FinishLoad(const std::vector<BlockId>& /*blockIds*/, bool /*success*/)
{
    // No read window to close: every read holds its own file descriptors,
    // and the shared storage leaves no cross-process state to release.
}

Expected<std::vector<std::uint8_t>> PosixStore::PrepareDump(const std::vector<BlockId>& blockIds)
{
    // The window this method would open is left closed on purpose: the
    // write is not destructive. It goes to the block's active form, and
    // content-addressed blocks make a concurrent writer converge with
    // this one rather than corrupt it. The mask folds in-batch
    // duplicates: a job never carries one key twice.
    std::vector<std::uint8_t> mask(blockIds.size(), 1);
    std::unordered_set<BlockId> seen;
    seen.reserve(blockIds.size());
    for (std::size_t i = 0; i < blockIds.size(); ++i) {
        if (!seen.insert(blockIds[i]).second) { mask[i] = 0; }
    }
    return mask;
}

void PosixStore::FinishDump(const std::vector<BlockId>& blockIds, bool success)
{
    // Fire-and-forget: the conclusion runs asynchronously and the caller's
    // thread never waits on storage.
    if (!finalizer_) { return; }
    finalizer_->Conclude(blockIds, success);
}

Status PosixStore::Load(std::size_t jobId, JobDescriptor job)
{
    if (!reactor_) { return Status::Unsupported("posix store: no io machinery in this role"); }
    return reactor_->Load(jobId, std::move(job));
}

Status PosixStore::Dump(std::size_t jobId, JobDescriptor job)
{
    if (!reactor_) { return Status::Unsupported("posix store: no io machinery in this role"); }
    return reactor_->Dump(jobId, std::move(job));
}

std::vector<std::pair<std::size_t, bool>> PosixStore::GetFinished()
{
    if (!reactor_) { return {}; }
    return reactor_->GetFinished();
}

Status PosixStore::Wait(std::size_t jobId)
{
    if (!reactor_) { return Status::Unsupported("posix store: no io machinery in this role"); }
    return reactor_->Wait(jobId);
}

Status PosixStore::MakeProber()
{
    prober_ = std::make_unique<PosixProber>(*fs_);
    auto s = prober_->Setup(cfg_.lookupThreads, cfg_.opTimeoutMs);
    if (s.Failure()) { prober_.reset(); }
    return s;
}

Status PosixStore::MakeToucher()
{
    toucher_ = std::make_unique<PosixToucher>(*fs_);
    auto s = toucher_->Setup(cfg_.refreshThreads, cfg_.opTimeoutMs);
    if (s.Failure()) { toucher_.reset(); }
    return s;
}

Status PosixStore::MakeFinalizer()
{
    finalizer_ = std::make_unique<PosixFinalizer>(*fs_);
    auto s = finalizer_->Setup(cfg_.finalizeThreads, cfg_.opTimeoutMs);
    if (s.Failure()) { finalizer_.reset(); }
    return s;
}

Status PosixStore::MakeReactor()
{
    reactor_ = std::make_unique<PosixReactor>(*fs_, cfg_);
    auto s = reactor_->Setup();
    if (s.Failure()) { reactor_.reset(); }
    return s;
}

}  // namespace UC::Store
