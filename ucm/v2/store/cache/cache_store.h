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

#include <memory>
#include "cache_config.h"
#include "cache_region.h"
#include "cache_scheduler.h"
#include "cache_worker.h"
#include "offloadable.h"
#include "prefetchable.h"
#include "store.h"

namespace UC::Store {

/**
 * @brief Shared-memory cache store: the two-plane Store assembled over a
 *        cross-process CacheRegion and the CacheBuffer it carries.
 *
 * The shell routes by the llm_role of this process:
 *   - worker processes race for the domain name. The winning worker
 *     allocates the regions, initializes the pool, and serves the peers;
 *     every losing worker falls back to the attach path of its own call.
 *   - the scheduler process joins the domain directly. It adopts the
 *     replacement policy, so eviction belongs to the scheduler alone.
 * The instance holds exactly one core -- the one its role selects -- and
 * every plane method forwards to it directly: calling a plane the role
 * does not carry is a caller discipline violation. The data plane --
 * dump and load alike -- forwards to the worker core.
 */
class CacheStore : public Store, public Prefetchable, public Offloadable {
public:
    /**
     * @brief Assembles the domain this process joins.
     *
     * @param config The domain configuration; see CacheConfig for the
     *               key set.
     * @return Status of the assembly.
     * @note Derives the region shapes from the configured blocks
     *       (CacheBuffer::RequiredMetaSize/RequiredDataSize) and joins
     *       the domain as one of nWorker + 1 sharers: the workers and
     *       this scheduler.
     * @note Rejects a block count with no pool layout outright.
     * @note Resolves the replacement policy before the domain is
     *       grabbed: a configuration error holds no name and makes no
     *       peer wait.
     * @note A failed Setup leaves the instance as it was and may be
     *       retried; a successful Setup is never repeated.
     */
    Status Setup(const Dict& config) override;

    std::pair<std::vector<std::uint8_t>, bool> Lookup(
        const std::vector<BlockId>& blockIds) override;

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override;

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override;

    void Touch(const std::vector<BlockId>& blockIds) override;

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override;

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override;

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override;

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override;

    Status Load(std::size_t jobId, JobDescriptor job) override;

    Status Dump(std::size_t jobId, JobDescriptor job) override;

    std::vector<std::pair<std::size_t, bool>> GetFinished() override;

    Status Wait(std::size_t jobId) override;

    Expected<std::vector<BlockId>> PreparePrefetch(const std::vector<BlockId>& blockIds) override;

    void FinishPrefetch(const std::vector<BlockId>& blockIds, bool success) override;

    Status Prefetch(std::size_t jobId, std::vector<BlockId> blockIds) override;

    Prefetchable* AsPrefetchable() override;

    Expected<std::vector<BlockId>> PrepareOffload(const std::vector<BlockId>& blockIds) override;

    void FinishOffload(const std::vector<BlockId>& blockIds, bool success) override;

    Status Offload(std::size_t jobId, std::vector<BlockId> blockIds) override;

    Offloadable* AsOffloadable() override;

private:
    Status BootstrapAsScheduler(CacheConfig& cfg, std::unique_ptr<ReplacementPolicy> policy);
    Status BootstrapAsWorker(CacheConfig& cfg, std::uint32_t nSlot);
    void UnwindBootstrap() noexcept;

    CacheRegion region_;                         // declared first: the mappings outlive the cores
    std::unique_ptr<CacheScheduler> scheduler_;  // exactly one core lives
    std::unique_ptr<CacheWorker> worker_;
};

}  // namespace UC::Store
