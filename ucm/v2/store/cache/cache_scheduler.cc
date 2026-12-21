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
#include "cache_scheduler.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include "cache_metrics.h"

namespace UC::Store {

CacheScheduler::CacheScheduler(CacheBuffer&& buffer, std::unique_ptr<ReplacementPolicy> policy,
                               CacheConfig cfg) noexcept
    : cfg_{std::move(cfg)}, policy_{std::move(policy)}, buffer_{std::move(buffer)}
{
    prefetchBudget_ =
        std::min(static_cast<std::size_t>(std::ceil(cfg_.prefetchWindowRatio *
                                                    static_cast<double>(cfg_.blockTotalNumber))),
                 cfg_.blockTotalNumber);
    loadExclusiveSlots_ = std::min(cfg_.loadExclusiveNum, cfg_.blockTotalNumber / 2);
}

std::size_t CacheScheduler::ClaimableHeadroom() const
{
    if (loadExclusiveSlots_ == 0) { return std::numeric_limits<std::size_t>::max(); }
    const std::size_t claimable = buffer_.ClaimableSlots();
    return claimable - std::min(claimable, loadExclusiveSlots_);
}

std::pair<std::vector<std::uint8_t>, bool> CacheScheduler::Lookup(
    const std::vector<BlockId>& blockIds)
{
    const std::size_t n = blockIds.size();
    std::vector<std::uint8_t> hits(n, 0);
    std::vector<std::size_t> missIdx;
    missIdx.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (buffer_.Exist(blockIds[i])) {
            hits[i] = 1;
        } else {
            missIdx.push_back(i);
        }
    }
    if (missIdx.empty() || cfg_.lowerStore == nullptr) { return {std::move(hits), false}; }
    std::vector<BlockId> missIds;
    missIds.reserve(missIdx.size());
    for (std::size_t i : missIdx) { missIds.push_back(blockIds[i]); }
    const std::pair<std::vector<std::uint8_t>, bool> verdict = cfg_.lowerStore->Lookup(missIds);
    const std::vector<std::uint8_t>& lower = verdict.first;
    if (lower.size() != missIdx.size()) {
        // A malformed lower verdict counts as none: the pool's stands alone.
        return {std::move(hits), false};
    }
    bool servedFromLower = false;
    for (std::size_t k = 0; k < missIdx.size(); ++k) {
        if (lower[k] != 0) {
            hits[missIdx[k]] = 1;
            servedFromLower = true;
        }
    }
    return {std::move(hits), servedFromLower};
}

std::pair<std::int64_t, bool> CacheScheduler::LookupOnPrefix(const std::vector<BlockId>& blockIds)
{
    const std::size_t n = blockIds.size();
    std::vector<std::size_t> missIdx;
    missIdx.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!buffer_.Exist(blockIds[i])) { missIdx.push_back(i); }
    }
    std::int64_t bridged = -1;
    if (!missIdx.empty() && cfg_.lowerStore != nullptr) {
        std::vector<BlockId> missIds;
        missIds.reserve(missIdx.size());
        for (std::size_t i : missIdx) { missIds.push_back(blockIds[i]); }
        const std::int64_t run = cfg_.lowerStore->LookupOnPrefix(missIds).first;
        if (run >= -1 && run < static_cast<std::int64_t>(missIdx.size())) { bridged = run; }
    }
    // The run ends right before the first unbridged miss, or one past the
    // array when every miss bridges.
    const std::size_t stop = static_cast<std::size_t>(bridged + 1) < missIdx.size()
                                 ? missIdx[static_cast<std::size_t>(bridged + 1)]
                                 : n;
    return {static_cast<std::int64_t>(stop) - 1, bridged >= 0};
}

std::pair<std::int64_t, bool> CacheScheduler::LookupOnReverse(const std::vector<BlockId>& blockIds)
{
    const std::size_t n = blockIds.size();
    std::int64_t deepest = -1;
    for (std::size_t i = n; i-- > 0;) {
        if (buffer_.Exist(blockIds[i])) {
            deepest = static_cast<std::int64_t>(i);
            break;
        }
    }
    const std::size_t tail = n - static_cast<std::size_t>(deepest + 1);
    std::int64_t depth = -1;
    if (tail > 0 && cfg_.lowerStore != nullptr) {
        std::vector<BlockId> tailIds(blockIds.begin() + static_cast<std::ptrdiff_t>(deepest + 1),
                                     blockIds.end());
        const std::int64_t run = cfg_.lowerStore->LookupOnReverse(tailIds).first;
        if (run >= -1 && run < static_cast<std::int64_t>(tail)) { depth = run; }
    }
    if (depth < 0) { return {deepest, false}; }
    // The tail starts past the deepest local hit: offset the lower answer back.
    return {deepest + 1 + depth, true};
}

void CacheScheduler::Touch(const std::vector<BlockId>& blockIds)
{
    for (const BlockId& key : blockIds) { buffer_.Touch(key); }
    if (cfg_.lowerStore != nullptr) { cfg_.lowerStore->Touch(blockIds); }
}

Status CacheScheduler::PrepareLoad(const std::vector<BlockId>& blockIds)
{
    std::vector<BlockId> miss;
    for (const BlockId& key : blockIds) {
        if (!buffer_.Exist(key)) { miss.push_back(key); }
    }
    for (std::size_t i = 0; i < blockIds.size(); ++i) {
        const Status st = buffer_.PrepareLoad(blockIds[i]);
        if (st.Failure()) {
            // Conclude the windows this batch opened with failure: each
            // restores the pool as if the read never happened, so the batch
            // can simply be retried.
            for (std::size_t j = 0; j < i; ++j) { (void)buffer_.FinishLoad(blockIds[j], false); }
            return st;
        }
    }
    if (miss.empty() || cfg_.lowerStore == nullptr) { return Status::Ok(); }
    if (Status st = cfg_.lowerStore->PrepareLoad(miss); st.Failure()) {
        for (const BlockId& key : blockIds) { (void)buffer_.FinishLoad(key, false); }
        return st;
    }
    for (const BlockId& key : miss) { ++lowerWindows_[key]; }
    return Status::Ok();
}

void CacheScheduler::FinishLoad(const std::vector<BlockId>& blockIds, bool success)
{
    std::vector<BlockId> concluded;
    for (const BlockId& key : blockIds) {
        const auto it = lowerWindows_.find(key);
        if (it == lowerWindows_.end()) { continue; }
        concluded.push_back(key);
        if (--it->second == 0) { lowerWindows_.erase(it); }
    }
    if (!concluded.empty()) { cfg_.lowerStore->FinishLoad(concluded, success); }
    for (const BlockId& key : blockIds) {
        // A failure here means the caller broke the pairing discipline; a
        // void conclusion has no channel to report it through.
        (void)buffer_.FinishLoad(key, success);
    }
    CacheMetrics::ReportQuarantineSlots(static_cast<double>(buffer_.QuarantineCount()));
}

Expected<std::vector<std::uint8_t>> CacheScheduler::PrepareDump(
    const std::vector<BlockId>& blockIds)
{
    std::vector<std::uint8_t> mask(blockIds.size(), 1);
    std::vector<BlockId> opened;
    opened.reserve(blockIds.size());
    std::size_t spare = ClaimableHeadroom();
    for (std::size_t i = 0; i < blockIds.size(); ++i) {
        // Only a fresh key spends the headroom.
        if (!buffer_.Present(blockIds[i])) {
            if (spare == 0) {
                mask[i] = 0;
                continue;
            }
            --spare;
        }
        const Status st = buffer_.PrepareDump(blockIds[i]);
        if (st == Status::DuplicateKey()) {
            mask[i] = 0;
            continue;
        }
        if (st.Failure()) {
            // Conclude the windows this batch opened with failure: newly
            // reserved blocks leave as never requested.
            for (const BlockId& key : opened) { (void)buffer_.FinishDump(key, false); }
            return st;
        }
        opened.push_back(blockIds[i]);
    }
    return mask;
}

void CacheScheduler::FinishDump(const std::vector<BlockId>& blockIds, bool success)
{
    for (const BlockId& key : blockIds) {
        // A failure here means the caller broke the pairing discipline; a
        // void conclusion has no channel to report it through.
        (void)buffer_.FinishDump(key, success);
    }
}

Expected<std::vector<BlockId>> CacheScheduler::PreparePrefetch(const std::vector<BlockId>& blockIds)
{
    std::vector<BlockId> accepted;
    std::unordered_set<BlockId> seen;
    seen.reserve(blockIds.size());
    const std::size_t room = prefetchBudget_ - std::min(prefetchWindows_.size(), prefetchBudget_);
    const std::size_t spare = ClaimableHeadroom();
    for (const BlockId& key : blockIds) {
        if (buffer_.Present(key) || !seen.insert(key).second) { continue; }
        if (accepted.size() >= room || accepted.size() >= spare) { continue; }
        accepted.push_back(key);
    }
    if (cfg_.lowerStore == nullptr) { return std::vector<BlockId>{}; }
    if (accepted.empty()) { return accepted; }
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        const Status st = buffer_.PrepareLoad(accepted[i]);
        if (st.Failure()) {
            // Unwind the opened windows; the batch is retriable.
            for (std::size_t j = 0; j < i; ++j) { (void)buffer_.FinishLoad(accepted[j], false); }
            return st;
        }
    }
    if (Status st = cfg_.lowerStore->PrepareLoad(accepted); st.Failure()) {
        for (const BlockId& key : accepted) { (void)buffer_.FinishLoad(key, false); }
        return st;
    }
    for (const BlockId& key : accepted) {
        ++lowerWindows_[key];
        prefetchWindows_.insert(key);
    }
    CacheMetrics::ReportPrefetchWindows(static_cast<double>(prefetchWindows_.size()));
    return accepted;
}

void CacheScheduler::FinishPrefetch(const std::vector<BlockId>& blockIds, bool success)
{
    for (const BlockId& key : blockIds) { (void)prefetchWindows_.erase(key); }
    CacheMetrics::ReportPrefetchWindows(static_cast<double>(prefetchWindows_.size()));
    FinishLoad(blockIds, success);
}

Expected<std::vector<BlockId>> CacheScheduler::PrepareOffload(const std::vector<BlockId>& blockIds)
{
    std::vector<BlockId> accepted;
    std::unordered_set<BlockId> seen;
    seen.reserve(blockIds.size());
    for (const BlockId& key : blockIds) {
        if (!seen.insert(key).second || !buffer_.Exist(key) || lowerDumpWindows_.count(key) != 0) {
            continue;
        }
        accepted.push_back(key);
    }
    if (cfg_.lowerStore == nullptr) { return std::vector<BlockId>{}; }
    if (accepted.empty()) { return accepted; }
    // A demoted block is kLcReady, so its window is a plain pin: the
    // local step cannot fail.
    for (const BlockId& key : accepted) { (void)buffer_.PrepareLoad(key); }
    auto lowerMask = cfg_.lowerStore->PrepareDump(accepted);
    if (!lowerMask) {
        // Unwind the opened windows; the batch is retriable.
        for (const BlockId& key : accepted) { (void)buffer_.FinishLoad(key, false); }
        return lowerMask.Error();
    }
    if (lowerMask.Value().size() != accepted.size()) {
        // A malformed mask is a broken tier below, not a verdict to guess.
        for (const BlockId& key : accepted) { (void)buffer_.FinishLoad(key, false); }
        return Status::Unhealthy("cache scheduler: malformed lower dump mask");
    }
    std::vector<BlockId> forwarded;
    forwarded.reserve(accepted.size());
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        if (lowerMask.Value()[i] != 0) {
            forwarded.push_back(accepted[i]);
            lowerDumpWindows_.insert(accepted[i]);
        } else {
            // The tier below filtered the key out: un-pin it.
            (void)buffer_.FinishLoad(accepted[i], false);
        }
    }
    return forwarded;
}

void CacheScheduler::FinishOffload(const std::vector<BlockId>& blockIds, bool success)
{
    std::vector<BlockId> concluded;
    for (const BlockId& key : blockIds) {
        if (lowerDumpWindows_.erase(key) != 0) { concluded.push_back(key); }
    }
    if (!concluded.empty()) { cfg_.lowerStore->FinishDump(concluded, success); }
    for (const BlockId& key : concluded) {
        // The flight ends while the pin still guards the slot.
        buffer_.ReleaseDrain(key);
        (void)buffer_.FinishLoad(key, success);
    }
}

}  // namespace UC::Store
