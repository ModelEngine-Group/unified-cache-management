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
#include "posix_toucher.h"
#include <cstddef>
#include <system_error>
#include <utility>
#include "posix_metrics.h"

namespace UC::Store {

PosixToucher::PosixToucher(PosixBlockOps& ops) noexcept : ops_{ops} {}

PosixToucher::~PosixToucher()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

Status PosixToucher::Setup(std::size_t threads, std::uint64_t opTimeoutMs)
{
    // The workforce first: an assembly failure leaves the machine without
    // one and the Setup retryable.
    if (Status st = executor_.Setup(threads, opTimeoutMs); st.Failure()) { return st; }
    try {
        worker_ = std::thread(&PosixToucher::DrainLoop, this);
    } catch (const std::system_error& error) {
        // The workforce stays assembled without its feeder.
        return Status::OsApiError("posix toucher: spawning the drain thread failed: {}",
                                  error.what());
    }
    return Status::Ok();
}

void PosixToucher::Touch(const std::vector<BlockId>& blockIds)
{
    std::size_t backlog = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // The set is the dedup and the bound: a block scheduled again before
        // its refresh ran holds one slot, not one per call.
        pending_.insert(blockIds.begin(), blockIds.end());
        backlog = pending_.size();
    }
    cv_.notify_one();
    // The report rides off the mutex like every IO: a metric write must not
    // gate the enqueues of the other threads.
    PosixMetrics::ReportTouchPending(backlog);
}

void PosixToucher::DrainLoop()
{
    for (;;) {
        std::vector<BlockId> drained;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !pending_.empty(); });
            // The stop abandons the pending refreshes rather than draining
            // them: a backlog must not stretch the teardown.
            if (stop_) { return; }
            drained.assign(pending_.begin(), pending_.end());
            pending_.clear();
        }
        // Both the report and the storage calls run off the mutex -- an
        // enqueue never queues behind either.
        PosixMetrics::ReportTouchBatch(drained.size());
        // The whole batch as one job, held on the heap so it outlives the
        // lanes a timed-out caller abandons inside it: the queue holds one
        // job at most, this drain thread being the workforce's only feeder.
        const auto batch = std::make_shared<std::vector<BlockId>>(std::move(drained));
        const Status walk = executor_.ParallelFor(
            batch->size(),
            [batch, ops = &ops_](std::size_t index) { ops->Touch((*batch)[index]); });
        if (walk == Status::Unhealthy()) { PosixMetrics::ReportTouchStalled(1); }
        if (walk == Status::Timeout()) { PosixMetrics::ReportTouchTimeouts(1); }
    }
}

}  // namespace UC::Store
