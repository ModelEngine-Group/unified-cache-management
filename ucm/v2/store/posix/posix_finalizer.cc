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
#include "posix_finalizer.h"
#include <system_error>
#include <utility>
#include "posix_metrics.h"

namespace UC::Store {

PosixFinalizer::PosixFinalizer(PosixRouter::Ops ops) noexcept : ops_{std::move(ops)} {}

PosixFinalizer::~PosixFinalizer()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

Status PosixFinalizer::Setup(std::size_t threads, std::uint64_t opTimeoutMs)
{
    // The workforce first: an assembly failure leaves the machine without
    // one and the Setup retryable.
    if (Status st = executor_.Setup(threads, opTimeoutMs); st.Failure()) { return st; }
    try {
        worker_ = std::thread(&PosixFinalizer::DrainLoop, this);
    } catch (const std::system_error& error) {
        // The workforce stays assembled without its feeder.
        return Status::OsApiError("posix finalizer: spawning the drain thread failed: {}",
                                  error.what());
    }
    return Status::Ok();
}

void PosixFinalizer::Conclude(const std::vector<BlockId>& blockIds, bool success)
{
    std::size_t backlog = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // The overwrite is the last-intent-wins semantics: only a block's
        // most recent conclusion may act, and a block scheduled twice
        // before its conclusion runs holds one slot, not one per call.
        const Intent intent = success ? Intent::kStable : Intent::kGone;
        for (const BlockId& blockId : blockIds) { pending_[blockId] = intent; }
        backlog = pending_.size();
    }
    cv_.notify_one();
    // The report rides off the mutex like every IO: a metric write must not
    // gate the enqueues of the other threads.
    PosixMetrics::ReportFinalizePending(backlog);
}

void PosixFinalizer::DrainLoop()
{
    for (;;) {
        std::vector<std::pair<BlockId, Intent>> drained;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !pending_.empty(); });
            // The stop abandons the pending conclusions rather than draining
            // them: a cache's content is expendable, and a backlog must not
            // stretch the teardown.
            if (stop_) { return; }
            drained.assign(pending_.begin(), pending_.end());
            pending_.clear();
        }
        // Both the reports and the storage calls run off the mutex -- an
        // enqueue never queues behind either.
        PosixMetrics::ReportFinalizeBatch(drained.size());
        // The whole batch as one job, held on the heap so it outlives the
        // lanes a timed-out caller abandons inside it: the queue holds one
        // job at most, this drain thread being the workforce's only feeder.
        const auto batch =
            std::make_shared<std::vector<std::pair<BlockId, Intent>>>(std::move(drained));
        const Status walk =
            executor_.ParallelFor(batch->size(), [batch, ops = ops_](std::size_t index) {
                const BlockId& blockId = (*batch)[index].first;
                if ((*batch)[index].second == Intent::kGone) {
                    // The invalidation move: a failed write never surfaces, so
                    // both forms go whatever the block's prior visibility was.
                    ops.remove(blockId, true);
                    ops.remove(blockId, false);
                    return;
                }
                ops.stabilize(blockId);
            });
        if (walk == Status::Unhealthy()) { PosixMetrics::ReportFinalizeStalled(1); }
        if (walk == Status::Timeout()) { PosixMetrics::ReportFinalizeTimeouts(1); }
    }
}

}  // namespace UC::Store
