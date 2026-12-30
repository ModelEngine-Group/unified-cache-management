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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "cache_config.h"
#include "policy/replacement_policy.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Metadata-plane core of CacheStore: the cache's presence in the
 *        scheduler process.
 *
 * Holds the eviction-capable CacheBuffer and owns the replacement policy
 * it was attached with; serves the metadata-plane queries by combining
 * the pool with the store below. Internal to CacheStore -- not exported,
 * not instantiated outside the shell.
 * @note Threading contract: the methods are not thread-safe; the caller
 *       serializes them, as the single writer of the pool's metadata
 *       channel demands.
 */
class CacheScheduler {
public:
    /**
     * @brief Adopts the attached buffer, its policy, and the assembly
     *        configuration.
     * @note Move-only members; never throws.
     */
    CacheScheduler(CacheBuffer&& buffer, std::unique_ptr<ReplacementPolicy> policy,
                   CacheConfig cfg) noexcept;

    /**
     * @brief Checks the hit status of every block, combining the pool
     *        with the store below.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  hit-status array, same length and order as the
     *                  input; 1 means hit, 0 means miss
     *          second: whether the store below holds at least one
     *                  block this pool lacks
     * @note Every block is probed in the pool; the local misses are
     *       then probed in one batched query of the lower store, and
     *       a lower hit counts as a hit.
     * @note second stays false whenever the lower store has nothing to
     *       add: no local miss, no lower store, or no miss held below.
     */
    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds);

    /**
     * @brief Checks how far the block array hits from the front.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  the largest index of the run of consecutive hits
     *                  from the front; -1 when nothing hits
     *          second: whether the returned prefix range contains a
     *                  block served from below
     * @note The pool is scanned in full and the local misses are handed
     *       in order to the lower store's own LookupOnPrefix; its run
     *       tells how far the misses bridge, so a lower hit extends the
     *       run over the miss.
     * @note second is true exactly when a bridged gap lies inside the
     *       returned range.
     */
    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds);

    /**
     * @brief Finds the deepest hit in the block array.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  the largest index among all hit blocks, with no
     *                  consecutiveness required; -1 when nothing hits
     *          second: whether the returned deepest hit itself is a
     *                  block served from below
     * @note The pool is scanned backwards for the deepest local hit;
     *       only the tail beyond it is handed to the lower store's own
     *       LookupOnReverse, whose answer offsets back into the array,
     *       so a query whose last block is cached locally never reaches
     *       the lower store.
     * @note second is true exactly when the deepest hit comes from the
     *       lower store: the answer index is a local miss the lower
     *       store holds.
     */
    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds);

    /**
     * @brief Refreshes the recency of the given blocks.
     * @note Refreshes every block in the pool and forwards the whole
     *       array to the store below: the caller does not care how
     *       many layers the pipe holds.
     * @note Best-effort; a block unknown to a layer is ignored there.
     */
    void Touch(const std::vector<BlockId>& blockIds);

    /**
     * @brief Opens a read window on every block of the array, here and
     *        below.
     *
     * @param blockIds Block array to read.
     * @return Status of the preparation.
     * @note Opens the windows one by one; on a mid-batch failure,
     *       every window this batch opened is concluded with failure
     *       -- the pool is left as if the read never happened -- and
     *       the first error is returned before anything is forwarded
     *       below, so the batch is retriable.
     * @note The keys invisible in this pool -- never seen or still
     *       filling -- are then handed, duplicates included, to the
     *       lower store's PrepareLoad; its refusal concludes this
     *       batch's pool windows the same way and is returned.
     * @note The load-exclusive reserve never bounds this path.
     */
    Status PrepareLoad(const std::vector<BlockId>& blockIds);

    /**
     * @brief Concludes the read windows opened by PrepareLoad, here and
     *        below.
     *
     * @param blockIds Block array that was read.
     * @param success Whether the reads succeeded.
     * @note The tier below unwinds first, one occurrence per forwarded
     *       one.
     * @note Concludes the windows one by one; a per-block failure is a
     *       pairing-discipline violation of the caller and is ignored.
     */
    void FinishLoad(const std::vector<BlockId>& blockIds, bool success);

    /**
     * @brief Opens a write window on every block of the array that is
     *        free to be written.
     *
     * @param blockIds Block array to write.
     * @return On success, an acceptance mask, same length and order as
     *         the input: 1 means a write window was opened, 0 means the
     *         block was filtered; on failure, a status code.
     * @note A filtered block is already present -- inside another window
     *       (a write already in flight, an earlier duplicate in this
     *       array included, a read, or a demotion) or published -- or
     *       would spend the reserve; either way it is skipped, not
     *       failed.
     * @note An error unwinds every window this batch opened with failure:
     *       newly reserved blocks leave as never requested. The call is
     *       retriable unchanged.
     */
    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds);

    /**
     * @brief Concludes the write windows opened by PrepareDump.
     *
     * @param blockIds The accepted blocks that were written.
     * @param success Whether the writes succeeded.
     * @note Concludes the windows one by one; a per-block failure is a
     *       pairing-discipline violation of the caller and is ignored.
     */
    void FinishDump(const std::vector<BlockId>& blockIds, bool success);

    /**
     * @brief Opens a read window on every candidate the pool still lacks,
     *        within the prefetch window budget.
     *
     * @param blockIds Candidate array; duplicates collapse in first-seen
     *                 order.
     * @return On success, the accepted array; on failure, a status code.
     * @note A candidate known to the pool in any form -- visible, filling,
     *       or being written -- is skipped: this pool's presence is the
     *       whole filter.
     * @note The windows in flight are capped at a fraction of the pool:
     *       a candidate beyond the cap is left out of the accepted array.
     * @note The reserve bounds this path the same way.
     * @note Without the store below nothing can be staged and the
     *       accepted array is empty.
     * @note The accepted keys are handed to the lower store's PrepareLoad
     *       in one batch; a mid-batch failure unwinds everything this
     *       batch opened and is returned for a retry.
     */
    Expected<std::vector<BlockId>> PreparePrefetch(const std::vector<BlockId>& blockIds);

    /**
     * @brief Concludes the prefetch windows opened by PreparePrefetch,
     *        here and below.
     *
     * @param blockIds The accepted array the preparation returned.
     * @param success Whether the staging succeeded.
     * @note A prefetch window is a read window: this conclusion is
     *       FinishLoad's own.
     * @note Each concluded key also gives its budget share back; a key
     *       without a prefetch window leaves the budget alone.
     */
    void FinishPrefetch(const std::vector<BlockId>& blockIds, bool success);

    /**
     * @brief Opens a demotion window on every visible block of the array
     *        and forwards it below.
     *
     * @param blockIds Candidate array; duplicates collapse in first-seen
     *                 order.
     * @return On success, the accepted array; on failure, a status code.
     * @note A demotion window is a read window: it pins the block
     *       against eviction and against writes, while reads keep
     *       joining it. A candidate that is not visible, or already
     *       demoting, is skipped.
     * @note Without the store below nothing can be drained and the
     *       accepted array is empty.
     * @note The accepted keys are handed to the lower store's PrepareDump
     *       in one batch; its mask narrows the flight -- a key it filters
     *       out loses its local pin and stays out of the returned array
     *       -- and a failure unwinds everything this batch opened and is
     *       returned for a retry.
     */
    Expected<std::vector<BlockId>> PrepareOffload(const std::vector<BlockId>& blockIds);

    /**
     * @brief Concludes the demotion windows opened by PrepareOffload,
     *        here and below.
     *
     * @param blockIds The accepted array the preparation returned.
     * @param success Whether the drain succeeded.
     * @note The tier below unwinds first; locally the window only drops
     *       its pin -- the demoted block stays visible here until
     *       eviction, whatever success says.
     */
    void FinishOffload(const std::vector<BlockId>& blockIds, bool success);

private:
    /* Claimable slots beyond the reserve; unbounded with the reserve off. */
    std::size_t ClaimableHeadroom() const;

    CacheConfig cfg_;  // the lower store: the source the queries combine
    // Destroyed before the policy (reverse declaration order); the buffer
    // holds a raw alias of the policy and never dereferences it at death.
    std::unique_ptr<ReplacementPolicy> policy_;
    CacheBuffer buffer_;
    /* Forwarded occurrences per key, one count each: the finish side
     * cannot recompute what the prepare side handed below. */
    std::unordered_map<BlockId, std::size_t> lowerWindows_;
    /* The keys with a demotion window in flight; at most one per key, so
     * the set is both the below-forwarding account and the demotion
     * mark the preparation filters on. */
    std::unordered_set<BlockId> lowerDumpWindows_;
    /* The keys with a prefetch window in flight; at most one per key (a
     * known key is never a candidate), so the set is the budget account
     * the preparation admits against. */
    std::unordered_set<BlockId> prefetchWindows_;
    std::size_t prefetchBudget_{0};      // the window count prefetchWindows_ may hold
    std::size_t loadExclusiveSlots_{0};  // the reserve, clamped to half the pool
};

}  // namespace UC::Store
