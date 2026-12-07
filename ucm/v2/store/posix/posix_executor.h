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
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "status/status.h"

namespace UC::Store {

/**
 * @brief Fixed-width scatter-gather workforce: runs a batch of independent
 *        per-index operations across a small resident set of worker
 *        threads.
 *
 * The calling thread rides as a lane of its own job, so a job completes
 * on its caller's thread alone when no worker picks it up: the machine is
 * never a liveness dependency.
 *
 * @note The primitive is narrow on purpose: no general task submission,
 *       no cancellation -- an early exit belongs to fn, not to the walk.
 * @note fn must not throw (an escaping exception terminates the process)
 *       and may run on any lane, including the caller's own; each index
 *       runs on exactly one lane, so per-index state needs no
 *       synchronization.
 * @note Any number of threads may call ParallelFor concurrently: the
 *       jobs are independent and interleave on the shared lanes instead
 *       of waiting out another job's completion.
 * @note Setup and destruction are a control-plane affair: externally
 *       serialized, no ParallelFor in flight when destruction begins,
 *       and a hung fn delays the join until it returns.
 */
class PosixExecutor {
public:
    PosixExecutor() noexcept = default;
    ~PosixExecutor();
    PosixExecutor(const PosixExecutor&) = delete;
    PosixExecutor& operator=(const PosixExecutor&) = delete;

    /**
     * @brief Spawns the resident workers.
     *
     * @param threads Total lane count; the workers are threads - 1 and the
     *                calling thread of every job is the extra lane.
     *
     * @return Status::Ok() on success; Status::InvalidParam when threads is
     *         zero or the workforce is already assembled; Status::OsApiError
     *         when a spawn fails (the already-spawned workers are joined and
     *         the machine stays retryable).
     */
    Status Setup(std::size_t threads);
    /**
     * @brief Runs fn exactly once for every index of [0, count), on at
     *        most width lanes, and returns when the last fn has returned.
     *
     * @note Before Setup, and at the width of 1, the caller alone runs
     *       the whole walk: the serial degenerate.
     */
    void ParallelFor(std::size_t count, const std::function<void(std::size_t)>& fn);

private:
    struct Job {
        std::function<void(std::size_t)> fn;
        std::size_t count{0};
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> remaining{0};
        std::atomic<std::size_t> lanes{0};
        std::mutex doneMutex;
        std::condition_variable doneCv;
    };

    void WorkerLoop();
    void Claim(Job& job);

    mutable std::mutex mutex_;
    std::condition_variable cv_;  // under mutex_
    std::deque<Job*> queue_;      // under mutex_: borrowed pointers of in-flight jobs
    std::vector<std::thread> workers_;
    std::size_t width_{0};
    bool stop_{false};  // under mutex_
};

}  // namespace UC::Store
