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

#include <cstdint>
#include <string>
#include <vector>
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Block record pairing a content-addressed id with the modification time of
 *        its file.
 */
struct BlockMtime {
    /** Content-addressed id decoded from the file name. */
    BlockId id;
    /** Last modification time of the block file, nanoseconds since the epoch. */
    std::int64_t mtimeNanos;
};

/**
 * @brief Deterministic block-to-file layout: maps every BlockId to exactly one
 *        file path, spread uniformly across 16^shardBytes shards named after
 *        the leading hex characters of the block's file name.
 *
 * @note The layout requires the BlockId to be a uniformly mixed content
 *       hash: any pattern in the id's leading bits would skew the shards.
 *
 * @note Two block states exist: an active block is being written and is not
 *       readable yet, a stable block is finalized and readable. Stabilize
 *       concludes a block into its stable form; the data-plane capabilities
 *       CountBlocks, FindOldestBlocks, Exists, Touch and Remove address
 *       stable blocks only. The state is reflected by the file path.
 * @note The layout owns geometry only: a successful Setup validates and stores
 *       the shard geometry and mode but creates no directories.
 * @note One instance serves any number of storage roots: every
 *       filesystem-touching method takes its root as the trailing argument
 *       and no state is kept per root.
 * @note Threading contract: every method requires a successful Setup; after
 *       it the layout is immutable and every method is const, so any number
 *       of threads may call any methods concurrently without external
 *       synchronization.
 */
class PosixLayout {
public:
    /**
     * @brief Configures the layout geometry.
     *
     * @param shardBytes Number of leading hex characters of the block's
     *                   32-character hex file name used as the shard
     *                   directory name; the shard count is 16^shardBytes.
     * @param suffixMode false parks active files in one flat ".active"
     *                   directory (default); true co-locates them in the
     *                   shard directories behind a ".tmp" name suffix.
     *
     * @return Status::Ok() on success; Status::InvalidParam when shardBytes
     *         is outside [1, 4].
     *
     * @note Reconfiguration by another Setup call requires external
     *       synchronization: no method may run concurrently with it.
     */
    Status Setup(std::uint32_t shardBytes, bool suffixMode = false);
    /**
     * @brief Returns the path of the given block's file.
     *
     * @param blockId Content-addressed id of the block.
     * @param active  true selects the active (being written) state path, false
     *                the stable (finalized) state path.
     * @param root    Storage root directory; a trailing slash is tolerated.
     *
     * @return The file path under the root.
     *
     * @note The root must be non-empty.
     */
    std::string PathOf(const BlockId& blockId, bool active, const std::string& root) const;
    /**
     * @brief Reports whether the given block's stable file exists.
     *
     * @param blockId Content-addressed id of the block.
     * @param root    Storage root directory.
     *
     * @return Expected true when the block's stable form exists, false when
     *         it does not; Status::OsApiError when the stat fails otherwise.
     */
    Expected<bool> Exists(const BlockId& blockId, const std::string& root) const;
    /**
     * @brief Draws a uniformly random sample of shard indices.
     *
     * @param ratio Fraction of the shard count to draw, within (0, 1].
     *
     * @return Expected the sampled indices on success, ceil(ratio * count) of
     *         them, distinct, in draw order (ratio of 1 yields every index in
     *         ascending order); error status otherwise.
     *
     * @note Pure computation: no filesystem is touched, the result may
     *       reference directories that do not exist. Each call draws an
     *       independent sample.
     */
    Expected<std::vector<std::size_t>> SampleShards(double ratio) const;
    /**
     * @brief Counts the stable blocks stored in one shard.
     *
     * @param shardIndex Shard index, must be smaller than ShardCount().
     * @param root       Storage root directory.
     *
     * @return Expected the number of stable blocks on success;
     *         Status::InvalidParam when the index is out of range;
     *         Status::NotFound when the shard directory does not exist;
     *         Status::OsApiError when it cannot be opened or read.
     *
     * @note Active-state blocks and foreign entries, including well-formed
     *       names sitting in the wrong shard directory, never count.
     */
    Expected<std::size_t> CountBlocks(std::size_t shardIndex, const std::string& root) const;
    /**
     * @brief Reports the oldest stable blocks of one shard.
     *
     * @param shardIndex Shard index, must be smaller than ShardCount().
     * @param ratio      Fraction of the shard's blocks to report, within
     *                   (0, 1].
     * @param maxCount   Physical cap on the reported count, at least 1;
     *                   SIZE_MAX disables the cap.
     * @param root       Storage root directory.
     *
     * @return Expected the oldest stable blocks on success: at most
     *         min(maxCount, ceil(ratio * total)) records sorted by ascending
     *         modification time (ties broken by ascending id bytes); error
     *         status otherwise (Status::InvalidParam on a bad index, ratio or
     *         max count, Status::NotFound when the shard directory does not
     *         exist, Status::OsApiError when it cannot be opened or read).
     *
     * @note One pass over the shard; memory stays bounded by maxCount.
     * @note As CountBlocks: active-state blocks and foreign entries are
     *       invisible; blocks vanishing mid-scan are skipped, not counted.
     */
    Expected<std::vector<BlockMtime>> FindOldestBlocks(std::size_t shardIndex, double ratio,
                                                       std::size_t maxCount,
                                                       const std::string& root) const;
    /**
     * @brief Concludes one block into its stable form.
     *
     * @param blockId Block to conclude.
     * @param root    Storage root directory.
     *
     * @return Status::Ok() when the block ended up in its stable form;
     *         Status::NotFound when the block is neither active nor stable;
     *         Status::OsApiError otherwise.
     *
     * @note Idempotent and safe to retry: a block already stable is a success.
     */
    Status Stabilize(const BlockId& blockId, const std::string& root) const;
    /**
     * @brief Refreshes the modification time of one stable block to the
     *        current time.
     *
     * @param blockId Stable block whose modification time to refresh.
     * @param root    Storage root directory.
     *
     * @return Status::Ok() when the modification time was successfully refreshed;
     *         Status::NotFound when the block is not stable;
     *         Status::OsApiError otherwise.
     */
    Status Touch(const BlockId& blockId, const std::string& root) const;
    /**
     * @brief Deletes one block, removing its file.
     *
     * @param blockId Block to delete.
     * @param root    Storage root directory.
     * @param active  true deletes the active (being written) form, false
     *                the stable (finalized) form.
     *
     * @return Status::Ok() when the file was successfully deleted or did not
     *         exist; Status::OsApiError otherwise.
     */
    Status Remove(const BlockId& blockId, const std::string& root, bool active) const;
    /**
     * @brief Returns the configured shard count (16^shardBytes).
     */
    std::size_t ShardCount() const;
    /**
     * @brief Returns the directory path of one shard.
     *
     * @param shardIndex Shard index, must be smaller than ShardCount().
     * @param active     true selects the active-state directory (the shard
     *                   index is ignored in split mode), false the
     *                   stable-state one.
     * @param root       Storage root directory; a trailing slash is tolerated.
     *
     * @return The shard directory path.
     */
    std::string ShardPathOf(std::size_t shardIndex, bool active, const std::string& root) const;
    /**
     * @brief Opens one block's file and returns its file descriptor.
     *
     * @param blockId Content-addressed id of the block.
     * @param active  true selects the active (being written) state path, false
     *                the stable (finalized) state path.
     * @param root    Storage root directory.
     * @param odirect true requests O_DIRECT, false does not.
     *
     * @return Expected the file descriptor on success; a miss reports
     *         NotFound, other open failures OsApiError.
     */
    Expected<int32_t> Open(const BlockId& blockId, bool active, const std::string& root,
                           bool odirect) const;

private:
    std::size_t ShardOf(const BlockId& blockId) const;
    std::string ShardName(std::size_t shard) const;

    std::uint32_t shardBytes_{0};
    std::size_t shardCount_{0};
    std::size_t nameWidth_{1};
    bool suffixMode_{false};
};

}  // namespace UC::Store
