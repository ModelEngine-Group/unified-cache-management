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

Status PosixExecutor::Setup(std::size_t threads)
{
    if (threads == 0) {
        return Status::InvalidParam("posix executor: the lane count must be at least 1");
    }
    if (width_ != 0) { return Status::InvalidParam("posix executor: already assembled"); }
    // The caller of every job rides as the extra lane: the resident workers
    // are one fewer than the width.
    std::vector<std::thread> spawned;
    spawned.reserve(threads - 1);
    try {
        for (std::size_t lane = 0; lane + 1 < threads; ++lane) {
            spawned.emplace_back(&PosixExecutor::WorkerLoop, this);
        }
    } catch (const std::system_error& error) {
        // A partial workforce is no workforce: the spawned workers are
        // joined and the machine stays retryable.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& lane : spawned) { lane.join(); }
        return Status::OsApiError("posix executor: spawning the workers failed: {}", error.what());
    }
    workers_ = std::move(spawned);
    width_ = threads;
    return Status::Ok();
}

void PosixExecutor::ParallelFor(std::size_t count, const std::function<void(std::size_t)>& fn)
{
    if (count == 0) { return; }
    if (width_ <= 1) {
        // Not assembled, or the serial degenerate: the caller alone walks.
        for (std::size_t i = 0; i < count; ++i) { fn(i); }
        return;
    }
    Job job;
    job.fn = fn;
    job.count = count;
    job.remaining.store(count, std::memory_order_relaxed);
    const std::size_t useful = std::min(width_ - 1, count - 1);
    bool queued = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // A stop mid-flight is a caller discipline violation; the job still
        // completes -- the caller below drains it alone instead of hanging.
        queued = !stop_;
        if (queued) { queue_.push_back(&job); }
    }
    if (queued) {
        // Wake just as many workers as there is work beyond the caller's
        // own share; the rest stay parked.
        for (std::size_t lane = 0; lane < useful; ++lane) { cv_.notify_one(); }
    }
    Claim(job);
    {
        // The queue entry must go before the wait: past this point no worker
        // can newly attach, the ones already attached finish their claims
        // into the still-alive stack object.
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::deque<Job*>::iterator it = queue_.begin(); it != queue_.end();) {
            it = (*it == &job) ? queue_.erase(it) : std::next(it);
        }
    }
    std::unique_lock<std::mutex> done(job.doneMutex);
    job.doneCv.wait(done, [&] {
        return job.remaining.load(std::memory_order_relaxed) == 0 &&
               job.lanes.load(std::memory_order_relaxed) == 0;
    });
}

void PosixExecutor::Claim(Job& job)
{
    for (;;) {
        const std::size_t index = job.next.fetch_add(1, std::memory_order_relaxed);
        if (index >= job.count) { return; }
        job.fn(index);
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
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_) { return; }
            // Attach to the first job that still has open claims: a queued
            // job may already be drained by other lanes.
            for (Job* candidate : queue_) {
                if (candidate->next.load(std::memory_order_relaxed) < candidate->count) {
                    candidate->lanes.fetch_add(1, std::memory_order_acq_rel);
                    job = candidate;
                    break;
                }
            }
        }
        if (job == nullptr) { continue; }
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
