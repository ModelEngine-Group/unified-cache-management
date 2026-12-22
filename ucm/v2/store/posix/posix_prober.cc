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
#include "posix_prober.h"
#include <atomic>
#include <limits>
#include <memory>
#include <utility>
#include "posix_metrics.h"

namespace UC::Store {

namespace {

/* The no-such-index sentinel of a walk's outcome. */
constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

/* Stores the lower of the two into the hint. Relaxed is enough: the hint
 * only steers lanes away from the region a serial walk would have
 * abandoned, the answers themselves come from these atomics' converged
 * minima. */
void Lower(std::atomic<std::size_t>& hint, std::size_t value)
{
    std::size_t current = hint.load(std::memory_order_relaxed);
    while (current > value &&
           !hint.compare_exchange_weak(current, value, std::memory_order_relaxed)) {}
}

/* Unhealthy is every lane stuck (stalled); Timeout is the deadline met mid-walk. */
void ReportWalkFailure(const Status& walk)
{
    if (walk == Status::Unhealthy()) { PosixMetrics::ReportLookupStalled(1); }
    if (walk == Status::Timeout()) { PosixMetrics::ReportLookupTimeouts(1); }
}

/*
 * The outcome of one front-to-back walk: settled carries whether the
 * caller waited the walk out; an unsettled one carries no verdicts at
 * all. On settling, the hits carry the per-index verdict of every index
 * that was actually probed (all of them, unless the walk stopped early),
 * and the firstMiss is the lowest miss -- the exact verdict a serial
 * walk would have reached first.
 */
struct FrontOutcome {
    std::vector<std::uint8_t> hits;
    std::size_t firstMiss{kNone};
    bool settled{false};
};

/* Heap-held: it outlives the caller that abandons the walk while its
 * lanes run it out. */
struct FrontState {
    std::vector<std::uint8_t> hits;
    std::atomic<std::size_t> firstMiss{kNone};
};

/*
 * Walks the stable existence of the blocks front to back, executor-wide,
 * with the serial walk's stop discipline: with stopOnMiss the first miss
 * abandons the walk past itself. Skipped indexes still count as disposed
 * claims, so the stop costs at most one extra wave of in-flight round
 * trips over the serial walk.
 */
FrontOutcome WalkToFront(PosixBlockOps& ops, PosixExecutor& executor,
                         const std::vector<BlockId>& blockIds, bool stopOnMiss)
{
    const std::size_t count = blockIds.size();
    const auto ids = std::make_shared<std::vector<BlockId>>(blockIds);
    const auto state = std::make_shared<FrontState>();
    state->hits.assign(count, 0);
    const Status walk =
        executor.ParallelFor(count, [ids, state, ops = &ops, stopOnMiss](std::size_t index) {
            if (stopOnMiss && index >= state->firstMiss.load(std::memory_order_relaxed)) { return; }
            if (ops->Exists((*ids)[index])) {
                state->hits[index] = 1;
            } else if (stopOnMiss) {
                Lower(state->firstMiss, index);
            }
        });
    ReportWalkFailure(walk);
    if (walk.Failure()) { return FrontOutcome{}; }
    return FrontOutcome{std::move(state->hits), state->firstMiss.load(std::memory_order_relaxed),
                        true};
}

/*
 * The outcome of one back-to-front walk: the position of the deepest hit
 * -- or no verdict at all when the walk did not settle.
 */
struct BackOutcome {
    std::size_t firstHit{kNone};
    bool settled{false};
};

/* Heap-held: it outlives the caller that abandons the walk while its
 * lanes run it out. */
struct BackState {
    std::atomic<std::size_t> firstHit{kNone};
};

/*
 * Walks the stable existence of the blocks back to front, executor-wide,
 * stopping at the first hit: everything deeper than it was already probed
 * and missed, so that hit is the largest hit index by definition.
 */
BackOutcome WalkToBack(PosixBlockOps& ops, PosixExecutor& executor,
                       const std::vector<BlockId>& blockIds)
{
    const std::size_t count = blockIds.size();
    const auto ids = std::make_shared<std::vector<BlockId>>(blockIds);
    const auto state = std::make_shared<BackState>();
    const Status walk =
        executor.ParallelFor(count, [ids, state, ops = &ops, count](std::size_t position) {
            // Walk order is the position: 0 is the deepest block, count - 1 the first.
            if (position > state->firstHit.load(std::memory_order_relaxed)) { return; }
            // A hit ends everything shallower; a miss walks on.
            if (ops->Exists((*ids)[count - 1 - position])) { Lower(state->firstHit, position); }
        });
    ReportWalkFailure(walk);
    if (walk.Failure()) { return BackOutcome{}; }
    return BackOutcome{state->firstHit.load(std::memory_order_relaxed), true};
}

}  // namespace

PosixProber::PosixProber(PosixBlockOps& ops) noexcept : ops_{ops} {}

Status PosixProber::Setup(std::size_t threads, std::uint64_t opTimeoutMs)
{
    return executor_.Setup(threads, opTimeoutMs);
}

std::vector<std::uint8_t> PosixProber::ProbeAll(const std::vector<BlockId>& blockIds)
{
    FrontOutcome walked = WalkToFront(ops_, executor_, blockIds, false);
    if (!walked.settled) { return std::vector<std::uint8_t>(blockIds.size(), 0); }
    return std::move(walked.hits);
}

std::int64_t PosixProber::ProbeOnPrefix(const std::vector<BlockId>& blockIds)
{
    FrontOutcome walked = WalkToFront(ops_, executor_, blockIds, true);
    // An unsettled walk verified nothing: reporting the run it almost
    // found would flip misses into hits.
    if (!walked.settled) { return std::int64_t{-1}; }
    // The stop lands on whichever index a serial walk would have reached
    // first: a miss anywhere truncates the run at itself.
    const std::int64_t run = (walked.firstMiss == kNone)
                                 ? static_cast<std::int64_t>(blockIds.size()) - 1
                                 : static_cast<std::int64_t>(walked.firstMiss) - 1;
    return run;
}

std::int64_t PosixProber::ProbeOnReverse(const std::vector<BlockId>& blockIds)
{
    BackOutcome walked = WalkToBack(ops_, executor_, blockIds);
    if (!walked.settled || walked.firstHit == kNone) { return std::int64_t{-1}; }
    return static_cast<std::int64_t>(blockIds.size() - 1 - walked.firstHit);
}

}  // namespace UC::Store
