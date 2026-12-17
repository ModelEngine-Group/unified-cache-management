/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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
#include "space_manager.h"
#include <algorithm>
#include <atomic>
#include "logger/logger.h"
#include "metrics_api.h"
#include "posix_file.h"

namespace UC::PosixStore {

Status SpaceManager::Setup(const Config& config)
{
    hotnessTrackerEnable_ = config.deviceId == -1 || config.posixHotnessEnable;
    gcEnable_ = config.posixGcEnable && config.posixCapacityGb > 0;
    UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("posix_gc_running"), 0.0);
    auto s = layout_.Setup(config);
    if (s.Failure()) [[unlikely]] { return s; }
    s = backendMgr_.Setup(config, &layout_);
    if (s.Failure()) { return s; }
    if (config.posixGcEnable) {
        s = gcConfigGuard_.Setup(config, &backendMgr_);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    if (hotnessTrackerEnable_) {
        s = hotnessTracker_.Setup(&layout_, &backendMgr_,
                                  static_cast<size_t>(config.posixHotnessConcurrency));
        if (s.Failure()) [[unlikely]] { return s; }
    }
    if (gcEnable_) {
        s = gcMgr_.Setup(&layout_, &backendMgr_, config);
        if (s.Failure()) [[unlikely]] { return s; }
    }
    auto prefixSuccess =
        prefixLookupSrv_
            .SetWorkerFn([this](PrefixLookupContext& ctx, auto&) { OnLookupPrefix(ctx); })
            .SetWorkerTimeoutFn(
                [this](PrefixLookupContext& ctx, auto) { OnLookupPrefixTimeout(ctx); },
                backendMgr_.IoTimeoutMs())
            .SetNWorker(config.lookupConcurrency)
            .SetCpuAffinity(config.cpuAffinityCores)
            .Run();
    if (!prefixSuccess) [[unlikely]] {
        return Status::Error("failed to run prefix lookup service thread pool");
    }
    auto lookupSuccess =
        lookupSrv_.SetWorkerFn([this](LookupContext& ctx, auto&) { OnLookup(ctx); })
            .SetWorkerTimeoutFn([this](LookupContext& ctx, auto) { OnLookupTimeout(ctx); },
                                backendMgr_.IoTimeoutMs())
            .SetNWorker(config.lookupConcurrency)
            .SetCpuAffinity(config.cpuAffinityCores)
            .Run();
    if (!lookupSuccess) [[unlikely]] {
        return Status::Error("failed to run lookup service thread pool");
    }
    return Status::OK();
}

Expected<std::vector<uint8_t>> SpaceManager::Lookup(const Detail::BlockId* blocks, size_t num)
{
    if (num == 0) { return std::vector<uint8_t>{}; }
    if (!backendMgr_.LookupEnabled()) { return std::vector<uint8_t>(num, false); }

    std::shared_ptr<const std::vector<Detail::BlockId>> ownedBlocks;
    std::shared_ptr<std::vector<uint8_t>> results;

    try {
        ownedBlocks = std::make_shared<std::vector<Detail::BlockId>>(blocks, blocks + num);
        results = std::make_shared<std::vector<uint8_t>>(num, false);
    } catch (const std::exception& e) {
        UC_ERROR("Failed({}) to allocate lookup context.", e.what());
        return Status::OutOfMemory();
    }

    const size_t nWorker = std::min(num, lookupSrv_.NWorker());
    auto s = LookupOnBackends([&](size_t backendIndex) {
        results = std::make_shared<std::vector<uint8_t>>(num, false);
        auto status = std::make_shared<std::atomic<int32_t>>(Status::OK().Underlying());
        auto waiter = std::make_shared<Latch>();
        waiter->Set(nWorker);
        for (size_t begin = 0; begin < nWorker; ++begin) {
            lookupSrv_.Push(
                {ownedBlocks, begin, num, nWorker, results, status, waiter, backendIndex});
        }
        waiter->Wait();
        return Status{status->load(), {}};
    });
    if (s.Failure()) [[unlikely]] { return Status{s.Underlying(), "failed to lookup some blocks"}; }

    return std::move(*results);
}

Expected<ssize_t> SpaceManager::LookupOnPrefix(const Detail::BlockId* blocks, size_t num)
{
    if (num == 0 || !backendMgr_.LookupEnabled()) { return static_cast<ssize_t>(-1); }

    std::shared_ptr<const std::vector<Detail::BlockId>> ownedBlocks;
    std::shared_ptr<std::atomic<ssize_t>> firstFail;

    try {
        ownedBlocks = std::make_shared<std::vector<Detail::BlockId>>(blocks, blocks + num);
        firstFail = std::make_shared<std::atomic<ssize_t>>(0);
    } catch (const std::exception& e) {
        UC_ERROR("Failed({}) to allocate prefix lookup context.", e.what());
        return Status::OutOfMemory();
    }

    const size_t nWorker = prefixLookupSrv_.NWorker();
    auto s = LookupOnBackends([&](size_t backendIndex) {
        firstFail = std::make_shared<std::atomic<ssize_t>>(static_cast<ssize_t>(num));
        auto status = std::make_shared<std::atomic<int32_t>>(Status::OK().Underlying());
        auto waiter = std::make_shared<Latch>();
        waiter->Set(nWorker);
        for (size_t begin = 0; begin < nWorker; begin++) {
            prefixLookupSrv_.Push(
                {ownedBlocks, begin, num, nWorker, firstFail, status, waiter, backendIndex});
        }
        waiter->Wait();
        return Status{status->load(), {}};
    });
    if (s.Failure()) [[unlikely]] { return Status{s.Underlying(), "failed to lookup some blocks"}; }

    return firstFail->load() - 1;
}

Expected<ssize_t> SpaceManager::LookupOnReverse(const Detail::BlockId* blocks, size_t num)
{
    if (num == 0 || !backendMgr_.LookupEnabled()) { return static_cast<ssize_t>(-1); }
    std::vector<std::string> attempted;
    auto attempt = backendMgr_.SelectNextBackend({}, attempted);
    if (attempt) {
        for (ssize_t i = static_cast<ssize_t>(num) - 1; i >= 0; --i) {
            if (LookupBlock(blocks + i, attempt.Value().index)) {
                if (hotnessTrackerEnable_) { hotnessTracker_.Touch(*(blocks + i)); }
                return i;
            }
        }
    }
    return static_cast<ssize_t>(-1);
}

// Run the given function with a healthy backend, try another backend if failed
Status SpaceManager::LookupOnBackends(const std::function<Status(size_t backendIndex)>& runRound)
{
    std::vector<std::string> attempted;
    auto status = Status::OK();
    while (auto attempt = backendMgr_.SelectNextBackend({}, attempted)) {
        status = runRound(attempt.Value().index);
        if (status == Status::Timeout()) {
            UC_ERROR("Lookup in backend({}:{}) timed out after {} ms.", attempt.Value().index,
                     attempted.back(), backendMgr_.IoTimeoutMs());
            backendMgr_.RecordResult(attempt.Value(), status);
        } else {
            break;
        }
    }
    return status;
}

uint8_t SpaceManager::LookupBlock(const Detail::BlockId* block, size_t backendIndex)
{
    const auto& backend = backendMgr_.Backends()[backendIndex];
    if (!layout_.GetReadView(backend, *block).available) { return false; }
    const auto& path = layout_.ArchivedFilePath(backend, *block);
    PosixFile file{path};
    constexpr auto mode =
        PosixFile::AccessMode::EXIST | PosixFile::AccessMode::READ | PosixFile::AccessMode::WRITE;
    auto s = file.Access(mode);
    if (s.Failure()) {
        if (s != Status::NotFound()) { UC_ERROR("Failed({}) to access file({}).", s, path); }
        return false;
    }
    return true;
}

void SpaceManager::Prefetch(const Detail::BlockId* blocks, size_t num)
{
    if (!hotnessTrackerEnable_ || !backendMgr_.LookupEnabled()) { return; }

    for (size_t i = 0; i < num; i++) { hotnessTracker_.Touch(blocks[i]); }
}

void SpaceManager::OnLookup(LookupContext& ctx)
{
    for (size_t i = ctx.begin; i < ctx.end; i += ctx.nWorker) {
        if (ctx.status->load() != Status::OK().Underlying()) { break; }

        const auto& block = (*ctx.blocks)[i];
        auto hit = LookupBlock(&block, ctx.backendIndex);
        (*ctx.results)[i] = hit;
        if (hit && hotnessTrackerEnable_) { hotnessTracker_.Touch(block); }
    }
    ctx.waiter->Done();
}

void SpaceManager::OnLookupTimeout(LookupContext& ctx)
{
    auto ok = Status::OK().Underlying();
    auto timeout = Status::Timeout().Underlying();
    ctx.status->compare_exchange_weak(ok, timeout, std::memory_order_acq_rel);
    ctx.waiter->Done();
}

void SpaceManager::OnLookupPrefix(PrefixLookupContext& ctx)
{
    for (size_t i = ctx.begin; i < ctx.end; i += ctx.nWorker) {
        if (ctx.status->load() != Status::OK().Underlying()) { break; }

        auto curFail = ctx.firstFail->load();
        if (curFail >= 0 && static_cast<size_t>(curFail) < i) { break; }

        const auto& block = (*ctx.blocks)[i];
        if (!LookupBlock(&block, ctx.backendIndex)) {
            ssize_t cur = ctx.firstFail->load();
            while (static_cast<ssize_t>(i) < cur) {
                if (ctx.firstFail->compare_exchange_weak(cur, static_cast<ssize_t>(i),
                                                         std::memory_order_acq_rel)) {
                    break;
                }
            }
            break;
        }
        if (hotnessTrackerEnable_) { hotnessTracker_.Touch(block); }
    }
    ctx.waiter->Done();
}

void SpaceManager::OnLookupPrefixTimeout(PrefixLookupContext& ctx)
{
    auto ok = Status::OK().Underlying();
    auto timeout = Status::Timeout().Underlying();
    ctx.status->compare_exchange_weak(ok, timeout, std::memory_order_acq_rel);
    ctx.waiter->Done();
}
}  // namespace UC::PosixStore
