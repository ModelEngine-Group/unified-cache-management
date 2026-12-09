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
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "posix_executor.h"
#include "posix_router.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Asynchronous dump-conclusion machine: the callers enqueue their
 *        blocks' conclusions here, and one dedicated thread carries them
 *        to the storage.
 *
 * Conclude never blocks on storage: the blocks land in a pending map and
 * the drain thread carries them out, so the visibility a conclusion moves
 * lands within the drain's lag, not at the call's return. The map
 * overwrites: a block scheduled twice before its conclusion runs holds one
 * slot under its latest intent -- only the most recent conclusion may act.
 * A failed conclusion is an island: nothing is skipped, aborted or
 * retried; a lost one keeps its blocks active and invisible, and the next
 * dump of the same content-addressed blocks concludes them. A batch whose
 * walk outruns its deadline is exactly such a lost one.
 *
 * @note Threading contract: Conclude is safe from any number of threads.
 * @note Destruction abandons the pending conclusions (a cache's content is
 *       expendable): a batch hung on an unresponsive root delays
 *       destruction until it returns.
 */
class PosixFinalizer {
public:
    /**
     * @brief Adopts the router's operations seam it serves.
     * @note The router must outlive this machine; never throws.
     */
    explicit PosixFinalizer(PosixRouter::Ops ops) noexcept;
    /**
     * @brief Signals the stop, wakes the drain thread and joins it.
     */
    ~PosixFinalizer();

    /**
     * @brief Assembles the conclusion workforce and spawns the drain
     *        thread.
     *
     * @param threads Lane count of the conclusion workforce; the drain
     *                thread feeds it and waits, the lanes run the ops.
     * @param opTimeoutMs Deadline of every walk in ms; 0 walks
     *                    undeadlined, a timed-out batch is lost to the
     *                    island semantics.
     *
     * @return Status of the assembly; a workforce that failed to assemble
     *         leaves the machine without one and the Setup retryable, a
     *         drain spawn failure leaves the workforce assembled -- the
     *         owner discards and recreates the machine rather than
     *         re-setting it up.
     */
    Status Setup(std::size_t threads, std::uint64_t opTimeoutMs);
    /**
     * @brief Schedules the conclusion of the given blocks: a success
     *        publishes their written content, a failure invalidates them
     *        in both forms.
     */
    void Conclude(const std::vector<BlockId>& blockIds, bool success);

private:
    void DrainLoop();

    /* The conclusion a block is waiting for: publishing or invalidating. */
    enum class Intent : std::uint8_t { kStable, kGone };

    PosixRouter::Ops ops_;    // declared first: the bound router outlives this machine
    PosixExecutor executor_;  // this machine's own conclusion workforce
    std::unordered_map<BlockId, Intent> pending_;  // under mutex_
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_{false};  // under mutex_
    std::thread worker_;
};

}  // namespace UC::Store
