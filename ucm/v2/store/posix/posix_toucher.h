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

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>
#include "posix_executor.h"
#include "posix_router.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Asynchronous hotness-refresh machine: the callers enqueue their
 *        blocks here, and one dedicated thread carries the refreshes to
 *        the storage.
 *
 * Touch never blocks on storage: the blocks land in a pending set and the
 * drain thread carries them out. The set deduplicates (refresh order
 * carries no meaning), so the backlog is bounded by the number of distinct
 * blocks, not by the rate of the calls.
 *
 * A batch whose walk outruns its deadline is dropped: a refresh is best
 * effort, and the next Touch of a dropped block reschedules it.
 *
 * @note Threading contract: Touch is safe from any number of threads.
 * @note Destruction abandons the pending refreshes (best effort): a batch
 *       hung on an unresponsive root delays destruction until it returns.
 */
class PosixToucher {
public:
    /**
     * @brief Adopts the router's operations seam it serves.
     * @note The router must outlive this machine; never throws.
     */
    explicit PosixToucher(PosixRouter::Ops ops) noexcept;
    /**
     * @brief Signals the stop, wakes the drain thread and joins it.
     */
    ~PosixToucher();

    /**
     * @brief Assembles the refresh workforce and spawns the drain thread.
     *
     * @param threads Lane count of the refresh workforce; the drain
     *                thread feeds it and waits, the lanes run the ops.
     * @param opTimeoutMs Deadline of every walk in ms; 0 walks
     *                    undeadlined, a timed-out batch is dropped.
     *
     * @return Status of the assembly; a workforce that failed to assemble
     *         leaves the machine without one and the Setup retryable, a
     *         drain spawn failure leaves the workforce assembled -- the
     *         owner discards and recreates the machine rather than
     *         re-setting it up.
     */
    Status Setup(std::size_t threads, std::uint64_t opTimeoutMs);
    /**
     * @brief Schedules the stable forms of the given blocks for a hotness
     *        refresh.
     */
    void Touch(const std::vector<BlockId>& blockIds);

private:
    void DrainLoop();

    PosixRouter::Ops ops_;                // declared first: the bound router outlives this machine
    PosixExecutor executor_;              // this machine's own refresh workforce
    std::unordered_set<BlockId> pending_; /* under mutex_ */
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_{false}; /* under mutex_ */
    std::thread worker_;
};

}  // namespace UC::Store
