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
#include "posix_executor.h"
#include <algorithm>
#include <chrono>
#include <system_error>
#include <utility>

namespace UC::Store {

PosixExecutor::~PosixExecutor()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& lane : workers_) {
        if (lane.joinable()) { lane.join(); }
    }
}

Status PosixExecutor::Setup(std::size_t threads, std::uint64_t timeoutMs)
{
    if (threads == 0) {
        return Status::InvalidParam("posix executor: the worker count must be at least 1");
    }
    std::vector<std::thread> spawned;
    spawned.reserve(threads);
    try {
        for (std::size_t lane = 0; lane < threads; ++lane) {
            spawned.emplace_back(&PosixExecutor::WorkerLoop, this);
        }
    } catch (const std::system_error& error) {
        // A partial workforce is no workforce: the spawned workers are
        // joined and the machine returns to its unassembled state.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& lane : spawned) { lane.join(); }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = false;
        }
        return Status::OsApiError("posix executor: spawning the workers failed: {}", error.what());
    }
    workers_ = std::move(spawned);
    width_ = threads;
    timeoutMs_ = timeoutMs;
    return Status::Ok();
}

Status PosixExecutor::ParallelFor(std::size_t count, const std::function<void(std::size_t)>& fn)
{
    if (count == 0) { return Status::Ok(); }
    if (timeoutMs_ > 0) {
        const std::size_t stalled = Zombies();
        if (stalled >= width_) {
            return Status::Unhealthy("posix executor: every resident worker is stuck in zombies");
        }
    }
    auto job = std::make_shared<Job>();
    job->fn = fn;
    job->count = count;
    job->remaining.store(count, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(job);
    }
    {
        // Wake just as many workers as there is work; the rest stay parked.
        const std::size_t useful = std::min(width_, count);
        for (std::size_t lane = 0; lane < useful; ++lane) { cv_.notify_one(); }
    }
    bool settled = true;
    {
        std::unique_lock<std::mutex> done(job->doneMutex);
        const auto settledWhen = [&] {
            return job->remaining.load(std::memory_order_relaxed) == 0 &&
                   job->lanes.load(std::memory_order_relaxed) == 0;
        };
        if (timeoutMs_ > 0) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs_);
            settled = job->doneCv.wait_until(done, deadline, settledWhen);
        } else {
            job->doneCv.wait(done, settledWhen);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!settled) { job->abandoned.store(true, std::memory_order_release); }
        for (std::deque<std::shared_ptr<Job>>::iterator it = queue_.begin(); it != queue_.end();) {
            it = (*it == job) ? queue_.erase(it) : std::next(it);
        }
        if (!settled && job->running.load(std::memory_order_acquire) > 0) {
            zombieJobs_.push_back(std::move(job));
        }
    }
    return settled ? Status::Ok()
                   : Status::Timeout("posix executor: the walk exceeded {} ms", timeoutMs_);
}

std::size_t PosixExecutor::Zombies()
{
    std::size_t stalled = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = zombieJobs_.begin(); it != zombieJobs_.end();) {
        const std::size_t running = (*it)->running.load(std::memory_order_acquire);
        if (running == 0) {
            // Abandoned walks never gain lanes: zero is the absorbing state.
            it = zombieJobs_.erase(it);
            continue;
        }
        stalled += running;
        ++it;
    }
    return stalled;
}

void PosixExecutor::Claim(Job& job)
{
    for (;;) {
        if (job.abandoned.load(std::memory_order_acquire)) { return; }
        const std::size_t index = job.next.fetch_add(1, std::memory_order_relaxed);
        if (index >= job.count) { return; }
        job.running.fetch_add(1, std::memory_order_relaxed);
        job.fn(index);
        job.running.fetch_sub(1, std::memory_order_relaxed);
        if (job.abandoned.load(std::memory_order_acquire)) { return; }
        if (job.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // The last disposition: hand the completion to the waiting
            // caller. The mutex is the memory barrier that makes this
            // store visible to the predicate under it.
            std::lock_guard<std::mutex> done(job.doneMutex);
            job.doneCv.notify_one();
        }
    }
}

void PosixExecutor::WorkerLoop()
{
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_) { return; }
            // Attach to the first job that still has open claims: a queued
            // job may already be drained by other lanes, and an abandoned
            // one is running its claims out. The local hold keeps a job
            // alive across a lane stuck inside its fn.
            for (auto candidate = queue_.begin(); candidate != queue_.end(); ++candidate) {
                if ((*candidate)->abandoned.load(std::memory_order_acquire)) { continue; }
                if ((*candidate)->next.load(std::memory_order_relaxed) < (*candidate)->count) {
                    (*candidate)->lanes.fetch_add(1, std::memory_order_acq_rel);
                    job = *candidate;
                    break;
                }
            }
        }
        if (!job) { continue; }
        Claim(*job);
        {
            std::lock_guard<std::mutex> done(job->doneMutex);
            if (job->lanes.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                job->doneCv.notify_one();
            }
        }
    }
}

}  // namespace UC::Store
