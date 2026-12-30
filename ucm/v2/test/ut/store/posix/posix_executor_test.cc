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
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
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
    ASSERT_EQ(executor.Setup(4, 0), Status::Ok());
    std::vector<int> seen(1000, 0);
    executor.ParallelFor(1000, [&](std::size_t index) { seen[index] += 1; });
    for (std::size_t index = 0; index < seen.size(); ++index) {
        ASSERT_EQ(seen[index], 1) << "index " << index;
    }
}

TEST(PosixExecutorTest, FewerItemsThanLanes)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(8, 0), Status::Ok());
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
    ASSERT_EQ(executor.Setup(4, 0), Status::Ok());
    std::atomic<std::size_t> worked{0};
    executor.ParallelFor(200, [&](std::size_t index) {
        if (index % 2 == 1) { return; }
        worked.fetch_add(1, std::memory_order_relaxed);
    });
    EXPECT_EQ(worked.load(), std::size_t{100});
}

TEST(PosixExecutorTest, WidthOfOneWalksOnTheSingleWorker)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(1, 0), Status::Ok());
    // The caller only waits: the lone resident worker is the only lane.
    std::set<std::thread::id> lanes;
    executor.ParallelFor(100, [&](std::size_t) { lanes.insert(std::this_thread::get_id()); });
    EXPECT_EQ(lanes.size(), std::size_t{1});
    EXPECT_EQ(lanes.count(std::this_thread::get_id()), std::size_t{0});
}

TEST(PosixExecutorTest, ConcurrentParallelForCallsInterleave)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4, 0), Status::Ok());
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

TEST(PosixExecutorTest, DestructionAfterWorkJoinsCleanly)
{
    std::unique_ptr<PosixExecutor> executor = std::make_unique<PosixExecutor>();
    ASSERT_EQ(executor->Setup(4, 0), Status::Ok());
    executor->ParallelFor(50, [](std::size_t) {});
    executor.reset();
    SUCCEED();
}

/* A test-local stall primitive: fn lanes block on Wait until Open. The
 * gate object must outlive every blocked lane, which every test below
 * honors by draining before it ends. */
class Gate {
public:
    void Open()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            open_ = true;
        }
        cv_.notify_all();
    }
    void Wait()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return open_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool open_{false};
};

/* Poll the zombie table back to zero with a hard cap: a wedged lane
 * fails the test instead of hanging its teardown. */
bool AwaitZombiesDrained(PosixExecutor& executor, std::size_t capMillis = 2000)
{
    const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
    while (executor.Zombies() != 0) {
        if (std::chrono::steady_clock::now() > limit) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

TEST(PosixExecutorTest, DeadlineWalkCompletesEveryIndex)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4, 5000), Status::Ok());
    std::vector<int> seen(1000, 0);
    // Per-index lane ids: a shared set would race across the lanes.
    std::vector<std::thread::id> laneOf(1000);
    const Status walk = executor.ParallelFor(1000, [&](std::size_t index) {
        seen[index] += 1;
        laneOf[index] = std::this_thread::get_id();
    });
    EXPECT_EQ(walk, Status::Ok());
    for (std::size_t index = 0; index < seen.size(); ++index) {
        ASSERT_EQ(seen[index], 1) << "index " << index;
    }
    EXPECT_EQ(executor.Zombies(), std::size_t{0});
    // The caller only waits: it never runs fn itself.
    const std::set<std::thread::id> lanes(laneOf.begin(), laneOf.end());
    EXPECT_EQ(lanes.count(std::this_thread::get_id()), std::size_t{0});
}

TEST(PosixExecutorTest, DeadlineWalkTimesOutBehindStalledLanes)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(3, 50), Status::Ok());
    Gate gate;
    const auto began = std::chrono::steady_clock::now();
    const Status walk = executor.ParallelFor(3, [&](std::size_t) { gate.Wait(); });
    const auto elapsed = std::chrono::steady_clock::now() - began;
    EXPECT_EQ(walk, Status::Timeout());
    EXPECT_LT(elapsed, std::chrono::seconds(5));
    gate.Open();
    ASSERT_TRUE(AwaitZombiesDrained(executor));
}

TEST(PosixExecutorTest, AbandonedWalkStopsClaimingNewIndexes)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(2, 50), Status::Ok());
    Gate gate;
    std::atomic<std::size_t> done{0};
    const Status walk = executor.ParallelFor(100, [&](std::size_t index) {
        if (index < 2) { gate.Wait(); }
        done.fetch_add(1, std::memory_order_relaxed);
    });
    EXPECT_EQ(walk, Status::Timeout());
    gate.Open();
    ASSERT_TRUE(AwaitZombiesDrained(executor));
    // Both workers hold one stalled index each, so no unclaimed index ever
    // ran: the abandonment gates the claims.
    EXPECT_EQ(done.load(), std::size_t{2});
}

TEST(PosixExecutorTest, ZombieSaturationTripsAndReopensTheBreaker)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(1, 50), Status::Ok());  // a single resident worker
    Gate gate;
    const Status stalled = executor.ParallelFor(1, [&](std::size_t) { gate.Wait(); });
    EXPECT_EQ(stalled, Status::Timeout());
    EXPECT_EQ(executor.Zombies(), std::size_t{1});

    // Every resident worker is a zombie: the next walk fails fast.
    const auto began = std::chrono::steady_clock::now();
    const Status refused = executor.ParallelFor(1, [](std::size_t) {});
    const auto elapsed = std::chrono::steady_clock::now() - began;
    EXPECT_EQ(refused, Status::Unhealthy());
    EXPECT_LT(elapsed, std::chrono::seconds(5));

    gate.Open();
    ASSERT_TRUE(AwaitZombiesDrained(executor));

    const Status recovered = executor.ParallelFor(10, [](std::size_t) {});
    EXPECT_EQ(recovered, Status::Ok());
}

TEST(PosixExecutorTest, SingleWorkerServesTheDeadlineWalk)
{
    // The lone worker serves the deadline as well as any wider workforce:
    // there is no width requirement.
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(1, 5000), Status::Ok());
    std::vector<int> seen(100, 0);
    const Status walk = executor.ParallelFor(100, [&](std::size_t index) { seen[index] += 1; });
    EXPECT_EQ(walk, Status::Ok());
    EXPECT_EQ(seen, (std::vector<int>(100, 1)));
}

TEST(PosixExecutorTest, ZeroTimeoutWalksUndeadlined)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(1, 0), Status::Ok());
    std::vector<int> seen(100, 0);
    const Status walk = executor.ParallelFor(100, [&](std::size_t index) { seen[index] += 1; });
    EXPECT_EQ(walk, Status::Ok());
    EXPECT_EQ(seen, (std::vector<int>(100, 1)));
}

TEST(PosixExecutorTest, ConcurrentDeadlineWalksInterleave)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(4, 5000), Status::Ok());
    std::vector<int> mine(300, 0);
    std::vector<int> yours(300, 0);
    Status mineWalk = Status::Ok();
    Status yoursWalk = Status::Ok();
    std::thread first([&] {
        mineWalk = executor.ParallelFor(mine.size(), [&](std::size_t index) { mine[index] += 1; });
    });
    std::thread second([&] {
        yoursWalk =
            executor.ParallelFor(yours.size(), [&](std::size_t index) { yours[index] += 1; });
    });
    first.join();
    second.join();
    EXPECT_EQ(mineWalk, Status::Ok());
    EXPECT_EQ(yoursWalk, Status::Ok());
    EXPECT_EQ(mine, (std::vector<int>(300, 1)));
    EXPECT_EQ(yours, (std::vector<int>(300, 1)));
}

TEST(PosixExecutorTest, EmptyWalkShortCircuits)
{
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(2, 100), Status::Ok());
    EXPECT_EQ(executor.ParallelFor(0, [](std::size_t) {}), Status::Ok());
}

TEST(PosixExecutorTest, LateLaneWritesStayAliveAfterAbandon)
{
    // fn captures the cell by shared_ptr only: after the caller returns on
    // timeout, the zombie lane's late write must stay well-defined.
    PosixExecutor executor;
    ASSERT_EQ(executor.Setup(2, 50), Status::Ok());
    Gate gate;
    auto cell = std::make_shared<std::atomic<int>>(0);
    const Status walk = executor.ParallelFor(1, [&](std::size_t) {
        cell->store(1, std::memory_order_relaxed);
        gate.Wait();
        cell->store(2, std::memory_order_relaxed);
    });
    EXPECT_EQ(walk, Status::Timeout());
    gate.Open();
    ASSERT_TRUE(AwaitZombiesDrained(executor));
    EXPECT_EQ(cell->load(), 2);
}

}  // namespace
}  // namespace UC::Store
