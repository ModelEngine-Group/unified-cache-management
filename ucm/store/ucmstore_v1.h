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
#ifndef UNIFIEDCACHE_STORE_V1_H
#define UNIFIEDCACHE_STORE_V1_H

#include "status/status.h"
#include "type/dictionary.h"
#include "type/types.h"

namespace UC {

/**
 * @brief Abstract interface for a key-value store that supports
 *        asynchronous load/dump of cached blocks.
 *
 * Thread safety: All public methods must be thread-safe.  Concurrent calls
 * are allowed; implementations are responsible for internal synchronization.
 */
class StoreV1 {
public:
    virtual ~StoreV1() = default;

    /**
     * @brief Sets up and configures the Store instance with the provided configuration.
     *
     * @param config A dictionary containing configuration key-value pairs specific
     *               to this Store instance. The content and structure of the dictionary
     *               may vary depending on the concrete implementation.
     *
     * @return Status indicating the result of the setup operation:
     *         - Status::OK() if setup was successful
     *         - Error status with appropriate code and message if configuration is
     *           invalid or setup fails
     *
     * @note Implementations should validate all required configuration parameters
     *       and perform any necessary resource allocation or initialization.
     * @note This method is called after object construction but before any processing
     *       operations that depend on the configuration.
     */
    virtual Status Setup(const Detail::Dictionary& config) = 0;

    /**
     * @brief Get the readme information of the Store instance.
     *
     * @return Self descriptive information.
     */
    virtual std::string Readme() const = 0;


    /**
     * @brief Check whether the given blocks exist in storage.
     *
     * @param blocks Array of block identifiers to test.
     * @param num Number of block identifiers to test.
     * @return Expected<std::vector<uint8_t>>
     *   - On success: a vector whose i-th element is **true** if blocks[i]
     *     is present, otherwise **false**.
     *   - On failure: appropriate Status code.
     */
    virtual Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) = 0;

    /**
     * @brief Check whether the given blocks exist in storage.
     *
     * @param blocks Array of block identifiers to test.
     * @param num Number of block identifiers to test.
     * @return Expected<ssize_t>
     *   - On success: an index representing the maximum index of blocks found in storage
     *     is present, returns -1 if none are found.
     *   - On failure: appropriate Status code.
     * */
    virtual Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) = 0;

    /**
     * @brief Check whether the given blocks exist in storage (reverse scan).
     *
     * Scans blocks from the last index (num-1) down to 0 and stops at the
     * first block that *exists* in storage (reverse semantics).  This is the
     * dual of LookupOnPrefix: prefix scanning stops at the first *missing*
     * block, whereas reverse scanning stops at the first *present* block.
     *
     * Typical use case: hybrid (full-attention + Mamba) models.  Full
     * attention blocks are looked up with LookupOnPrefix (front-to-back,
     * stop at first miss).  Mamba blocks are looked up with LookupOnReverse
     * (back-to-front, stop at first hit) to maximise the reuse window.
     *
     * @param blocks Array of block identifiers to test.
     * @param num Number of block identifiers to test.
     * @return Expected<ssize_t>
     *   - On success: the index of the rightmost block present in storage.
     *     Returns -1 if none of the blocks are found.
     *   - On failure: appropriate Status code.
     * */
    virtual Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) = 0;

    /**
     * @brief Hint the store to prefetch given blocks into high-speed cache.
     *
     * This call is **non-blocking** and **fire-and-forget**; it returns
     * immediately and carries no completion guarantee. Implementations may
     * ignore the hint if prefetching is not supported or resources are
     * unavailable.
     *
     * @param blocks Array of block identifiers to be prefetched.
     * @param num Number of block identifiers to be prefetched.
     *
     * @note Thread-safe; may be called concurrently with other operations.
     * @note Default implementation does nothing.
     */
    virtual void Prefetch(const Detail::BlockId* blocks, size_t num) = 0;

    /**
     * @brief Check whether this store's own read/write path is healthy.
     *
     * Overrides must use bounded I/O and clean up any temporary data they create.
     */
    virtual Status CheckHealth() { return Status::OK(); }

    /**
     * @brief Check whether this store is healthy according to its local health state.
     *
     * Must be a lightweight in-memory check without performing probe I/O.
     */
    virtual bool IsHealthy() const { return true; }

    /**
     * @brief Enable or disable lookup and prefetch on this store.
     *
     * Used by the scheduler to bypass unhealthy layers reported by workers without
     * mutating local health tracker or probe state.
     */
    virtual void SetLookupEnabled(bool enabled) { (void)enabled; }

    /**
     * @brief Start an asynchronous load (storage → device) transfer.
     *
     * @param task Description of shards to be loaded.
     * @return Expected<TaskHandle>
     *   - On success: a task handle that can be passed to Wait() or Check().
     *   - On failure: relevant Status code.
     */
    virtual Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) = 0;

    /**
     * @brief Load shards into cache slots, then apply per-tensor token filters.
     *
     * Default: unsupported. CacheStore implements DDR-only: ensure each shard
     * resides in a cache slot, then splice the selected ranges into the caller
     * buffer. range.offset is relative to that tensor.
     *
     * @param task Description of shards (DDR: one host address per shard).
     * @param filter Per-shard filters; filter.size() must equal task.size().
     * @return Expected<TaskHandle> on success, or Unsupported / InvalidParam / etc.
     */
    virtual Expected<Detail::TaskHandle> LoadOnToken(Detail::TaskDesc task,
                                                     const std::vector<Detail::TokenFilter>& filter)
    {
        (void)task;
        (void)filter;
        return Status::Unsupported();
    }

    /**
     * @brief Start an asynchronous dump (device → storage) transfer.
     *
     * @param task Description of shards to be stored.
     * @return Expected<TaskHandle>
     *   - On success: a task handle that can be passed to Wait() or Check().
     *   - On failure: relevant Status code.
     */
    virtual Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) = 0;

    /**
     * @brief Poll for task completion without blocking.
     *
     * @param taskId Task handle returned by Load() or Dump().
     * @return Expected<bool>
     *   - **true**  if the task has finished (successfully or with an error).
     *   - **false** if the task is still running.
     *   - Any other value indicates an error in the poll itself.
     */
    virtual Expected<bool> Check(Detail::TaskHandle taskId) = 0;

    /**
     * @brief Block until the specified task completes.
     *
     * @param taskId Task handle returned by Load() or Dump().
     * @return Status::OK on successful completion, otherwise an error code
     *         describing the failure.
     */
    virtual Status Wait(Detail::TaskHandle taskId) = 0;

    virtual bool SupportsStagedDump() const { return false; }
    virtual Status FinishStagedDump(const Detail::BlockId&, uint64_t, bool)
    {
        return Status::Unsupported();
    }
    virtual Detail::ReadView GetReadView(const Detail::BlockId& key) const { return {key}; }
    virtual Status QuarantineBlock(const Detail::BlockId&, uint64_t) { return Status::OK(); }

protected:
    /**
     * @brief Protected default constructor.
     *
     * Prevents direct instantiation and enforces derivation.
     */
    StoreV1() = default;
};

}  // namespace UC

#endif
