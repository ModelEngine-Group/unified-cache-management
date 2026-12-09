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
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "status/status.h"

namespace UC::Store {

/**
 * @brief Fixed-width scatter-gather workforce: runs a batch of independent
 *        per-index operations across a resident set of worker threads.
 *
 * The caller only ever waits: every walk lands on the workers. A walk
 * that outlives its configured deadline is abandoned -- claimed indexes
 * run out, unclaimed ones never start, and lanes inside fn become
 * zombies, capped by a breaker.
 *
 * @note The primitive is narrow on purpose: no general task submission,
 *       no cancellation -- an early exit belongs to fn, not to the walk.
 * @note fn must not throw (an escaping exception terminates the process)
 *       and runs on a worker lane; each index runs on exactly one lane,
 *       so per-index state needs no synchronization. fn must not submit
 *       walks to this executor: with every lane inside fn, nothing would
 *       progress.
 * @note Any number of threads may call ParallelFor concurrently: the
 *       jobs are independent and interleave on the shared lanes instead
 *       of waiting out another job's completion.
 * @note Setup and destruction are a control-plane affair: Setup precedes
 *       every walk and happens exactly once; no walk is in flight when
 *       destruction begins -- a violation surfaces as a Timeout when a
 *       deadline is configured, and as a hang otherwise, while a hung fn
 *       delays the join until it returns.
 */
class PosixExecutor {
public:
    PosixExecutor() noexcept = default;
    ~PosixExecutor();
    PosixExecutor(const PosixExecutor&) = delete;
    PosixExecutor& operator=(const PosixExecutor&) = delete;

    /**
     * @brief Spawns the resident workers and adopts the walk deadline.
     *
     * @param threads The worker count.
     * @param timeoutMs The deadline of every walk in milliseconds; 0 walks
     *                  undeadlined.
     *
     * @return Status::Ok() on success; Status::InvalidParam when threads is
     *         zero; Status::OsApiError when a spawn fails (the partial
     *         workforce is joined).
     */
    Status Setup(std::size_t threads, std::uint64_t timeoutMs);
    /**
     * @brief Runs fn exactly once for every index of [0, count) and waits
     *        for the walk.
     *
     * @note With a deadline configured, the caller returns Status::Timeout
     *       when the walk outlives it: the walk is then abandoned -- fn
     *       must capture by value or shared_ptr only, a reference capture
     *       dangles once the caller returns. The breaker fail-fasts a new
     *       walk with Status::Unhealthy while every worker is stuck in
     *       zombies; Zombies() pruning reopens it.
     *
     * @return Status::Ok() when the walk settled; Status::Timeout on the
     *         deadline; Status::Unhealthy from the breaker.
     */
    Status ParallelFor(std::size_t count, const std::function<void(std::size_t)>& fn);
    /**
     * @brief Prunes the zombie table and returns the lanes stuck inside
     *        abandoned walks.
     */
    std::size_t Zombies();

private:
    struct Job {
        std::function<void(std::size_t)> fn;
        std::size_t count{0};
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> remaining{0};
        std::atomic<std::size_t> lanes{0};
        std::atomic<std::size_t> running{0};  // lanes currently inside fn
        std::atomic<bool> abandoned{false};   // the caller stopped waiting
        std::mutex doneMutex;
        std::condition_variable doneCv;
    };

    void WorkerLoop();
    void Claim(Job& job);

    mutable std::mutex mutex_;
    std::condition_variable cv_;                    // under mutex_
    std::deque<std::shared_ptr<Job>> queue_;        // under mutex_
    std::vector<std::shared_ptr<Job>> zombieJobs_;  // under mutex_: abandoned with lanes inside fn
    std::vector<std::thread> workers_;
    std::size_t width_{0};        // the worker count
    std::uint64_t timeoutMs_{0};  // the walk deadline; 0 walks undeadlined
    bool stop_{false};            // under mutex_
};

}  // namespace UC::Store
