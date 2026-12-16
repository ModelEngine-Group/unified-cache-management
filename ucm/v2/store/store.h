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

#include "export/export.h"
#include "status/status.h"
#include "type/block.h"
#include "type/dict.h"

namespace UC::Store {

class Offloadable;
class Prefetchable;

struct JobDescriptor {
    // BlockIds of the blocks to transfer in this job.
    std::vector<BlockId> blockIds;
    // Payloads to transfer; payloads[i] corresponds to blockIds[i] (same length).
    std::vector<BlockPayload> payloads;
    // Optional: short human-readable description of the job.
    std::string description;
    // Optional: prerequisite handle the stream waits on before transfer; 0 when the job
    // has no prerequisite.
    std::uintptr_t prerequisiteHandle{0};
};

/**
 * @brief Abstract storage interface for KV cache blocks.
 *
 * The interface splits into two planes by calling process:
 *   - metadata plane (Scheduler process): Lookup, LookupOnPrefix,
 *     LookupOnReverse, Touch, PrepareLoad, FinishLoad, PrepareDump,
 *     FinishDump;
 *   - data plane (Worker process): Load, Dump, GetFinished, Wait.
 *
 * One logical Store is held as one instance in the Scheduler process and one
 * in the Worker process; the two instances cooperate over the control plane.
 * Stores are organized in layers: each instance represents one storage layer
 * and knows the Store below it.
 */
class UC_EXPORT Store {
public:
    virtual ~Store() = default;

    /**
     * @brief Configures and initializes this Store with the given parameters.
     *
     * @param config A dictionary of configuration key-value pairs owned by
     *               this Store; its content and structure are
     *               implementation-specific.
     * @return Status::Ok() on success; another status otherwise.
     * @note Called exactly once at initialization, before any other interface
     *       method; never repeated afterwards.
     */
    virtual Status Setup(const Dict& config) = 0;

    /**
     * @brief Checks the hit status of every block in the given array.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  hit-status array, same length and order as the input;
     *                  1 means hit, 0 means miss; other values are reserved
     *                  encodings (e.g. location, layer) and do not occur today
     *          second: whether the missed blocks of this query can be
     *                  prefetched from the stores below; meaningless when
     *                  every block hits
     * @note The hit scope covers this Store and the stores below it: a hit
     *       means the block can be read via this Store.
     * @note Best-effort query: a Store that cannot answer reliably reports
     *       the block as a miss.
     */
    virtual std::pair<std::vector<std::uint8_t>, bool> Lookup(
        const std::vector<BlockId>& /*blockIds*/) = 0;
    /**
     * @brief Checks block hits in order.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  the largest index of the run of consecutive hits from
     *                  the front; -1 when nothing hits
     *          second: whether the missed blocks of this query can be
     *                  prefetched from the stores below; meaningless when
     *                  every block hits
     * @note The hit scope covers this Store and the stores below it.
     * @note Best-effort in the sense of Lookup.
     */
    virtual std::pair<std::int64_t, bool> LookupOnPrefix(
        const std::vector<BlockId>& /*blockIds*/) = 0;
    /**
     * @brief Finds the deepest hit in the given block array.
     *
     * @param blockIds Block array to check.
     * @return A pair:
     *          first:  the largest index among all hit blocks, with no
     *                  consecutiveness required; -1 when nothing hits
     *          second: whether the missed blocks of this query can be
     *                  prefetched from the stores below; meaningless when
     *                  every block hits
     * @note The hit scope covers this Store and the stores below it; unlike
     *       LookupOnPrefix, this method does not require consecutive hits.
     * @note Best-effort in the sense of Lookup.
     */
    virtual std::pair<std::int64_t, bool> LookupOnReverse(
        const std::vector<BlockId>& /*blockIds*/) = 0;

    /**
     * @brief Refreshes the recency of the given blocks.
     *
     * @param blockIds Block array whose recency to refresh.
     * @note Best-effort hint that implementations may ignore; does not change
     *       the visibility or readability of the blocks.
     */
    virtual void Touch(const std::vector<BlockId>& /*blockIds*/) {}

    /**
     * @brief Prepares for a read.
     *
     * @param blockIds Block array to read.
     * @return Status of the preparation.
     *
     * @note blockIds must all be blocks that can be read via this Store;
     *       otherwise an error is returned
     * @note After Ok is returned, the blocks stay readable via this Store
     *       until the corresponding FinishLoad call
     * @note This method does not change the Lookup visibility of the blocks
     */
    virtual Status PrepareLoad(const std::vector<BlockId>& /*blockIds*/) = 0;
    /**
     * @brief Concludes a read.
     *
     * @param blockIds Block array that was read.
     * @param success Whether the read succeeded.
     *
     * @note Paired one-to-one with PrepareLoad: called exactly once after
     *       PrepareLoad returns Ok
     * @note The readability guarantee given by PrepareLoad ends with this call
     * @note With success=true, blocks newly staged by this read become
     *       visible to Lookup; with success=false, the Store is left as if
     *       the read never happened
     */
    virtual void FinishLoad(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) = 0;

    /**
     * @brief Prepares for a write.
     *
     * @param blockIds Block array to write.
     * @return On success, an acceptance mask, same length and order as the
     *         input: 1 means a write window was opened on the block, 0
     *         means the block was filtered out; on failure, a status
     *         code.
     *
     * @note A block is filtered when its write cannot start safely: inside
     *       another write window (an earlier duplicate of this array
     *       included), a read window, or a demotion. The caller writes and
     *       concludes only the accepted (mask-1) blocks -- nothing is lost,
     *       since concurrent writers of one block carry the same content
     *       and the window in the way ends on its own.
     * @note After a 1, visible content stays as before this call until the
     *       corresponding FinishDump, and the written data does not become
     *       visible early.
     * @note An error return concludes every window this call opened with
     *       failure and may be retried unchanged.
     */
    virtual Expected<std::vector<std::uint8_t>> PrepareDump(
        const std::vector<BlockId>& /*blockIds*/) = 0;
    /**
     * @brief Concludes a write.
     *
     * @param blockIds The accepted blocks that were written.
     * @param success Whether the writes succeeded.
     *
     * @note Paired one-to-one with PrepareDump: called exactly once over
     *       the accepted blocks; a key outside a window this caller opened
     *       is ignored
     * @note With success=true, the blocks become visible to Lookup with
     *       the content written by this job
     * @note With success=false, the blocks are invisible to Lookup from this
     *       point on, regardless of their prior visibility: newly written
     *       blocks stay invisible and overwritten blocks are invalidated; the
     *       Store never presents the content of this write
     */
    virtual void FinishDump(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) = 0;

    /**
     * @brief Submits an asynchronous read job.
     *
     * @param jobId Job id, allocated by the caller; read and write jobs share
     *              one id space.
     * @param job   Job descriptor.
     * @return Whether the job was accepted.
     * @note A jobId duplicating an in-flight job yields an error (e.g.
     *       DuplicateKey); a non-Ok return means the job was not accepted and
     *       no completion event for it will be reported.
     * @note An Ok return puts the job in flight; its completion event is
     *       reported exactly once via GetFinished or Wait.
     * @note The memory pointed to by job.payloads must remain valid until the
     *       job's completion event is reported.
     */
    virtual Status Load(std::size_t /*jobId*/, JobDescriptor /*job*/) = 0;
    /**
     * @brief Submits an asynchronous write job.
     *
     * @param jobId Job id, allocated by the caller; read and write jobs share
     *              one id space.
     * @param job   Job descriptor.
     * @return Whether the job was accepted.
     * @note A jobId duplicating an in-flight job yields an error (e.g.
     *       DuplicateKey); a non-Ok return means the job was not accepted and
     *       no completion event for it will be reported.
     * @note An Ok return puts the job in flight; its completion event is
     *       reported exactly once via GetFinished or Wait.
     * @note The memory pointed to by job.payloads must remain valid until the
     *       job's completion event is reported.
     */
    virtual Status Dump(std::size_t /*jobId*/, JobDescriptor /*job*/) = 0;

    /**
     * @brief Fetches completed jobs, which may be reads or writes.
     *
     * @return One pair per completed job:
     *          first:  job id
     *          second: whether the job succeeded
     */
    virtual std::vector<std::pair<std::size_t, bool>> GetFinished() = 0;
    /**
     * @brief Blocks until the given job completes.
     *
     * @param jobId Job id; must be in flight.
     * @return Status::Ok() when the job succeeded; an error status carrying
     *         the failure detail when it failed.
     * @note Waiting on a job id that is not in flight (unknown or already
     *       consumed) yields InvalidParam.
     * @note A completion event consumed here is not reported again via
     *       GetFinished.
     */
    virtual Status Wait(std::size_t /*jobId*/) = 0;

    /** @brief The prefetch capability view; null when this Store has none. */
    virtual Prefetchable* AsPrefetchable() { return nullptr; }
    /** @brief Same contract as AsPrefetchable. */
    virtual Offloadable* AsOffloadable() { return nullptr; }
};

}  // namespace UC::Store
