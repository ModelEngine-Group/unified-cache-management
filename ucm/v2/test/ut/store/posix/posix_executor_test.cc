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
#include <atomic>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <set>
#include <thread>
#include <vector>
#include "status/status.h"

namespace UC::Store {
namespace {

/* Every index is disposed by exactly one lane, so plain slots carry the
 * verdicts: no atomics needed on the per-index state. */
TEST(PosixExecutorTest, RunsEveryIndexExactlyOnceAcrossWaves)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4), Status::Ok());
    std::vector<int> seen(1000, 0);
    executor.ParallelFor(1000, [&](std::size_t index) { seen[index] += 1; });
    for (std::size_t index = 0; index < seen.size(); ++index) {
        ASSERT_EQ(seen[index], 1) << "index " << index;
    }
}

TEST(PosixExecutorTest, FewerItemsThanLanes)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(8), Status::Ok());
    std::vector<int> seen(3, 0);
    executor.ParallelFor(3, [&](std::size_t index) { seen[index] += 1; });
    EXPECT_EQ(seen, (std::vector<int>{1, 1, 1}));
}

TEST(PosixExecutorTest, SkippedClaimsStillComplete)
{
    // An early-exit fn abandons indexes without work: the walk counts them
    // as disposed and returns, not hanging on the leftovers -- the very
    // invariant the store's probe skip leans on.
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4), Status::Ok());
    std::atomic<std::size_t> worked{0};
    executor.ParallelFor(200, [&](std::size_t index) {
        if (index % 2 == 1) { return; }
        worked.fetch_add(1, std::memory_order_relaxed);
    });
    EXPECT_EQ(worked.load(), std::size_t{100});
}

TEST(PosixExecutorTest, SerialWidthRunsOnTheCallerAlone)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(1), Status::Ok());
    // No worker exists at the width of 1: the caller is the only lane.
    std::set<std::thread::id> lanes;
    executor.ParallelFor(100, [&](std::size_t) { lanes.insert(std::this_thread::get_id()); });
    EXPECT_EQ(lanes.size(), std::size_t{1});
}

TEST(PosixExecutorTest, UnassembledExecutorWalksOnTheCaller)
{
    PosixExecutor executor;
    std::vector<int> seen(10, 0);
    executor.ParallelFor(10, [&](std::size_t index) { seen[index] += 1; });
    EXPECT_EQ(seen, (std::vector<int>(10, 1)));
}

TEST(PosixExecutorTest, ConcurrentParallelForCallsInterleave)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4), Status::Ok());
    std::vector<int> mine(300, 0);
    std::vector<int> yours(300, 0);
    std::thread first(
        [&] { executor.ParallelFor(mine.size(), [&](std::size_t index) { mine[index] += 1; }); });
    std::thread second(
        [&] { executor.ParallelFor(yours.size(), [&](std::size_t index) { yours[index] += 1; }); });
    first.join();
    second.join();
    EXPECT_EQ(mine, std::vector<int>(300, 1));
    EXPECT_EQ(yours, std::vector<int>(300, 1));
}

TEST(PosixExecutorTest, SecondSetupIsRejected)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(2), Status::Ok());
    EXPECT_EQ(executor.Setup(2), Status::InvalidParam("repeated"));
    EXPECT_EQ(executor.Setup(1), Status::InvalidParam("repeated"));
}

TEST(PosixExecutorTest, DestructionAfterWorkJoinsCleanly)
{
    std::unique_ptr<PosixExecutor> executor = std::make_unique<PosixExecutor>();
    ASSERT_EQ(executor->Setup(4), Status::Ok());
    executor->ParallelFor(50, [](std::size_t) {});
    executor.reset();
    SUCCEED();
}

}  // namespace
}  // namespace UC::Store
