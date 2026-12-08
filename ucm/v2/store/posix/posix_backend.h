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

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "posix_config.h"
#include "posix_layout.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Channel pool over one shared storage: serves the blocks' files
 *        through any number of roots that all address the same storage
 *        (multiple mount points of one export).
 *
 * @note All roots must address the same storage: every channel can reach
 *       every block, and capacity or permission errors are global --
 *       switching channels cannot help them. Setup enforces the premise
 *       with direct-I/O probes and rejects a missing, read-only or
 *       non-direct-I/O root, a foreign storage and one propagating updates
 *       too slowly.
 * @note Failover: the pool's operations switch channels transparently on
 *       their failures, presupposing that IO on the roots fails with
 *       errors rather than blocking indefinitely. When disabled, no
 *       channel is marked and no re-probe thread runs: failures surface
 *       unchanged, while the channel rotation -- load spreading -- stays.
 * @note Health recovery: an unhealthy channel is re-probed once its cooldown
 *       has elapsed and recovers only when its data path answers; a hung
 *       probe pauses only that channel's recovery.
 * @note Threading contract: operation methods are const and safe to call
 *       concurrently from any number of threads; they require a successful
 *       Setup, and Setup and destruction must be externally serialized.
 */
class PosixBackend {
public:
    /**
     * @brief Stops the re-probe threads and releases the pool.
     * @note A probe hung on an unresponsive root delays destruction until it
     *       returns.
     */
    ~PosixBackend();
    /**
     * @brief Configures the pool: validates the roots, composes the shard
     *        geometry, creates the shard directory structure and starts the
     *        re-probe threads.
     *
     * @return Status::Ok() on success; InvalidParam on a malformed
     *         configuration, OsApiError when a root fails its probe.
     */
    Status Setup(const PosixConfig& config);
    /**
     * @brief Reports whether the given block's stable form exists.
     *
     * @return True when the block's stable form exists; a miss and a failed
     *         probe both report false.
     */
    bool Exists(const BlockId& blockId) const;
    /**
     * @brief Concludes one block into its stable form; an already-stable
     *        block is a success.
     *
     * @note Best effort: a failure is silent.
     */
    void Stabilize(const BlockId& blockId) const;
    /**
     * @brief Refreshes the modification time of one stable block to the
     *        current time.
     *
     * @note Best effort: a failure is silent.
     */
    void Touch(const BlockId& blockId) const;
    /**
     * @brief Deletes one block, removing its file.
     *
     * @param active true deletes the active (being written) form, false
     *               the stable (finalized) form.
     *
     * @note Best effort: a failure is silent.
     */
    void Remove(const BlockId& blockId, bool active) const;
    /**
     * @brief Counts the stable blocks stored in one shard.
     *
     * @param shardIndex Shard index, must be smaller than ShardCount().
     *
     * @return Expected the number of stable blocks on success; InvalidParam
     *         on a bad index, NotFound when the shard directory does not
     *         exist, OsApiError when it cannot be read.
     */
    Expected<std::size_t> CountBlocks(std::size_t shardIndex) const;
    /**
     * @brief Reports the oldest stable blocks of one shard.
     *
     * @param shardIndex Shard index, must be smaller than ShardCount().
     * @param ratio      Fraction of the shard's blocks to report, within
     *                   (0, 1].
     * @param maxCount   Physical cap on the reported count, at least 1;
     *                   SIZE_MAX disables the cap.
     *
     * @return Expected the oldest stable blocks on success -- at most
     *         min(maxCount, ceil(ratio * total)) id-and-mtime records,
     *         sorted by ascending modification time, ties by ascending id;
     *         active-state and foreign entries never count. InvalidParam
     *         on a bad index, ratio or max count; NotFound when the shard
     *         directory does not exist; OsApiError when it cannot be read.
     */
    Expected<std::vector<BlockMtime>> FindOldestBlocks(std::size_t shardIndex, double ratio,
                                                       std::size_t maxCount) const;
    /**
     * @brief Draws a uniformly random sample of shard indices.
     *
     * @param ratio Fraction of the shard count to draw, within (0, 1].
     *
     * @return Expected ceil(ratio * count) distinct indices in draw order
     *         (ratio of 1 yields every index in ascending order); error
     *         status otherwise.
     */
    Expected<std::vector<std::size_t>> SampleShards(double ratio) const;
    /**
     * @brief Returns the configured shard count.
     */
    std::size_t ShardCount() const;
    /**
     * @brief Opens one block's file and returns its file descriptor.
     *
     * @param active true selects the active (being written) state path, false
     *              the stable (finalized) state path.
     *
     * @return Expected the file descriptor on success; a miss reports
     *         NotFound, other open failures OsApiError.
     *
     * @note With direct IO configured, the descriptor carries O_DIRECT: IO
     *       on it must keep the direct-I/O alignment discipline.
     */
    Expected<int32_t> Open(const BlockId& blockId, bool active) const;

private:
    std::size_t PickChannelFrom(std::size_t start) const;
    std::size_t PickChannel() const;
    void MarkFailure(std::size_t channel) const;
    Status BootstrapDirectories();
    void ProberLoop(std::size_t channel);
    void StopProbers();

    PosixLayout layout_;
    std::vector<std::string> roots_;
    bool rootFailover_{true};
    bool odirect_{true};
    /* Channel health: healthy_ gates the picking; failedAt_, in steady
     * nanoseconds, is the moment the re-probe cooldown runs from. Marking
     * and the probers hold probeMutex_ (with stop_); the picking reads the
     * flags lock-free. */
    std::unique_ptr<std::atomic<bool>[]> healthy_;
    std::unique_ptr<std::atomic<std::int64_t>[]> failedAt_;
    std::int64_t reprobeCooldownNanos_{30000000000};
    mutable std::atomic<std::size_t> next_{0};
    std::vector<std::thread> probers_;
    mutable std::mutex probeMutex_;
    mutable std::condition_variable probeCv_;
    bool stop_{false};
};

}  // namespace UC::Store
