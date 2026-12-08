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
#include <utility>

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

/*
 * The outcome of one front-to-back walk: the hits carry the per-index
 * verdict of every index that was actually probed (all of them, unless
 * the walk stopped early), and the index is the lowest miss -- the exact
 * verdict a serial walk would have reached first.
 */
struct FrontOutcome {
    std::vector<std::uint8_t> hits;
    std::size_t firstMiss{kNone};
};

/*
 * Walks the stable existence of the blocks front to back, executor-wide,
 * with the serial walk's stop discipline: with stopOnMiss the first miss
 * abandons the walk past itself. Skipped indexes still count as disposed
 * claims, so the stop costs at most one extra wave of in-flight round
 * trips over the serial walk.
 */
FrontOutcome WalkToFront(const PosixBackend& backend, PosixExecutor& executor,
                         const std::vector<BlockId>& blockIds, bool stopOnMiss)
{
    const std::size_t count = blockIds.size();
    FrontOutcome outcome;
    outcome.hits.assign(count, 0);
    std::atomic<std::size_t> sharedMiss{kNone};
    executor.ParallelFor(count, [&](std::size_t index) {
        if (stopOnMiss && index >= sharedMiss.load(std::memory_order_relaxed)) { return; }
        if (backend.Exists(blockIds[index])) {
            outcome.hits[index] = 1;
        } else if (stopOnMiss) {
            Lower(sharedMiss, index);
        }
    });
    outcome.firstMiss = sharedMiss.load(std::memory_order_relaxed);
    return outcome;
}

/*
 * The outcome of one back-to-front walk: the position of the deepest hit
 * (0 is the last index, positions count up towards the front).
 */
struct BackOutcome {
    std::size_t firstHit{kNone};
};

/*
 * Walks the stable existence of the blocks back to front, executor-wide,
 * stopping at the first hit: everything deeper than it was already probed
 * and missed, so that hit is the largest hit index by definition.
 */
BackOutcome WalkToBack(const PosixBackend& backend, PosixExecutor& executor,
                       const std::vector<BlockId>& blockIds)
{
    const std::size_t count = blockIds.size();
    BackOutcome outcome;
    std::atomic<std::size_t> sharedHit{kNone};
    executor.ParallelFor(count, [&](std::size_t position) {
        // Walk order is the position: 0 is the deepest block, count - 1 the first.
        if (position > sharedHit.load(std::memory_order_relaxed)) { return; }
        // A hit ends everything shallower; a miss walks on.
        if (backend.Exists(blockIds[count - 1 - position])) { Lower(sharedHit, position); }
    });
    outcome.firstHit = sharedHit.load(std::memory_order_relaxed);
    return outcome;
}

}  // namespace

PosixProber::PosixProber(const PosixBackend& backend) noexcept : backend_{backend} {}

Status PosixProber::Setup(std::size_t threads) { return executor_.Setup(threads); }

std::vector<std::uint8_t> PosixProber::ProbeAll(const std::vector<BlockId>& blockIds)
{
    FrontOutcome walked = WalkToFront(backend_, executor_, blockIds, false);
    return std::move(walked.hits);
}

std::int64_t PosixProber::ProbeOnPrefix(const std::vector<BlockId>& blockIds)
{
    FrontOutcome walked = WalkToFront(backend_, executor_, blockIds, true);
    // The stop lands on whichever index a serial walk would have reached
    // first: a miss anywhere truncates the run at itself.
    const std::int64_t run = (walked.firstMiss == kNone)
                                 ? static_cast<std::int64_t>(blockIds.size()) - 1
                                 : static_cast<std::int64_t>(walked.firstMiss) - 1;
    return run;
}

std::int64_t PosixProber::ProbeOnReverse(const std::vector<BlockId>& blockIds)
{
    BackOutcome walked = WalkToBack(backend_, executor_, blockIds);
    if (walked.firstHit == kNone) { return std::int64_t{-1}; }
    return static_cast<std::int64_t>(blockIds.size() - 1 - walked.firstHit);
}

}  // namespace UC::Store
