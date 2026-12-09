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
#include <chrono>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "posix_router.h"
#include "status/status.h"
#include "testing_posix.h"
#include "type/block.h"

namespace UC::Store {
namespace {

BlockId MakeBlock(std::uint64_t seed)
{
    const std::uint64_t low = seed * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL;
    const std::uint64_t high = ~low * 0xff51afd7ed558ccdULL;
    BlockId blockId;
    std::memcpy(blockId.bytes.data(), &low, sizeof(low));
    std::memcpy(blockId.bytes.data() + sizeof(low), &high, sizeof(high));
    return blockId;
}

using TempRoot = OdirectTempRoot;

void WriteFileAt(const std::string& path)
{
    const std::string content(64, 'x');
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

/* Writes the block's active form -- what a dump's write leaves behind
 * before its conclusion runs. */
void WriteActive(const std::string& root, const BlockId& key)
{
    WriteFileAt(LayoutPathOf(root, key, true));
}

/* Writes the block's stable form -- the prior visibility an invalidation
 * must erase. */
void WriteStable(const std::string& root, const BlockId& key)
{
    WriteFileAt(LayoutPathOf(root, key, false));
}

bool FilePresent(const std::string& path)
{
    struct ::stat info{};
    return ::stat(path.c_str(), &info) == 0;
}

class PosixFinalizerTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        ASSERT_EQ(router_.Setup(RouterConfigOf({root_.Path()})), Status::Ok());
        finalizer_ = std::make_unique<PosixFinalizer>(router_.MakeOps());
        ASSERT_EQ(finalizer_->Setup(4, 0), Status::Ok());
    }

    void TearDown() override { finalizer_.reset(); }

    /* Polls until the block's content is published -- the stable form
     * exists -- or a deadline passes; the caller asserts on the outcome. */
    bool SettlesPublished(const BlockId& key)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (;;) {
            if (ops_.exists(key)) { return true; }
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    /* Polls until the block is fully gone -- no stable form to hit, no
     * active residue to keep -- or a deadline passes. */
    bool SettlesGone(const BlockId& key)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (;;) {
            if (!ops_.exists(key) && !FilePresent(LayoutPathOf(root_.Path(), key, true))) {
                return true;
            }
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    TempRoot root_;
    PosixRouter router_;
    PosixRouter::Ops ops_{router_.MakeOps()};
    std::unique_ptr<PosixFinalizer> finalizer_;
};

TEST_F(PosixFinalizerTest, SuccessfulConclusionsPublishTheContent)
{
    // A batch far wider than the four lanes publishes as one job, and every
    // block's stable form lands.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 1; seed < 29; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteActive(root_.Path(), key);
        keys.push_back(key);
    }
    finalizer_->Conclude(keys, true);
    for (const BlockId& key : keys) { EXPECT_TRUE(SettlesPublished(key)); }
}

TEST_F(PosixFinalizerTest, FailedConclusionsEraseBothForms)
{
    // Blocks that were visible and blocks that were only written: a failed
    // write erases both forms of both, so nothing of it can surface.
    std::vector<BlockId> rewritten;
    std::vector<BlockId> fresh;
    for (std::uint64_t seed = 40; seed < 52; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteStable(root_.Path(), key);
        WriteActive(root_.Path(), key);
        rewritten.push_back(key);
    }
    for (std::uint64_t seed = 52; seed < 60; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteActive(root_.Path(), key);
        fresh.push_back(key);
    }
    finalizer_->Conclude(rewritten, false);
    finalizer_->Conclude(fresh, false);
    for (const BlockId& key : rewritten) { EXPECT_TRUE(SettlesGone(key)); }
    for (const BlockId& key : fresh) { EXPECT_TRUE(SettlesGone(key)); }
}

TEST_F(PosixFinalizerTest, ALostConclusionIsAnIsland)
{
    // The middle block of the batch has no active form: its stabilization
    // is lost, and its neighbours publish regardless -- the walk has no
    // abort discipline to inherit a serial walk's stop.
    const BlockId first = MakeBlock(70);
    const BlockId missing = MakeBlock(71);
    const BlockId second = MakeBlock(72);
    WriteActive(root_.Path(), first);
    WriteActive(root_.Path(), second);
    finalizer_->Conclude({first, missing, second}, true);
    EXPECT_TRUE(SettlesPublished(first));
    EXPECT_TRUE(SettlesPublished(second));

    // The drain thread survived the loss: a later conclusion of the
    // block, once its write exists, still lands.
    WriteActive(root_.Path(), missing);
    finalizer_->Conclude({missing}, true);
    EXPECT_TRUE(SettlesPublished(missing));
}

TEST_F(PosixFinalizerTest, LastIntentWins)
{
    const BlockId key = MakeBlock(80);
    WriteActive(root_.Path(), key);

    // A failed conclusion, then the next dump's write, then its success:
    // the latest intent is the one the storage ends with.
    finalizer_->Conclude({key}, false);
    EXPECT_TRUE(SettlesGone(key));
    WriteActive(root_.Path(), key);
    finalizer_->Conclude({key}, true);
    EXPECT_TRUE(SettlesPublished(key));

    // A success immediately overwritten by a failure: whichever order the
    // drain takes the two intents in, the block ends invisible.
    finalizer_->Conclude({key}, true);
    finalizer_->Conclude({key}, false);
    EXPECT_TRUE(SettlesGone(key));
}

TEST_F(PosixFinalizerTest, EmptyBatchesChangeNothing)
{
    finalizer_->Conclude({}, true);
    finalizer_->Conclude({}, false);
    // The drain kept its appetite: a real conclusion still lands.
    const BlockId key = MakeBlock(90);
    WriteActive(root_.Path(), key);
    finalizer_->Conclude({key}, true);
    EXPECT_TRUE(SettlesPublished(key));
}

TEST_F(PosixFinalizerTest, SerialWidthWalksOnTheSingleWorker)
{
    // A width of 1 runs on a single resident worker: the drain thread
    // feeds it and waits, and the moves still land.
    PosixFinalizer serial(router_.MakeOps());
    ASSERT_EQ(serial.Setup(1, 0), Status::Ok());
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 100; seed < 108; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteActive(root_.Path(), key);
        keys.push_back(key);
    }
    serial.Conclude(keys, true);
    for (const BlockId& key : keys) { EXPECT_TRUE(SettlesPublished(key)); }
}

TEST_F(PosixFinalizerTest, ConcurrentConcludesInterleave)
{
    // Two callers at once, one publishing and one invalidating: neither
    // steals the other's blocks.
    std::vector<BlockId> published;
    std::vector<BlockId> erased;
    for (std::uint64_t seed = 110; seed < 120; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteActive(root_.Path(), key);
        published.push_back(key);
    }
    for (std::uint64_t seed = 120; seed < 130; ++seed) {
        const BlockId key = MakeBlock(seed);
        WriteStable(root_.Path(), key);
        WriteActive(root_.Path(), key);
        erased.push_back(key);
    }
    std::thread first([&] { finalizer_->Conclude(published, true); });
    std::thread second([&] { finalizer_->Conclude(erased, false); });
    first.join();
    second.join();
    for (const BlockId& key : published) { EXPECT_TRUE(SettlesPublished(key)); }
    for (const BlockId& key : erased) { EXPECT_TRUE(SettlesGone(key)); }
}

TEST_F(PosixFinalizerTest, DestructionWithPendingConclusionsDoesNotHang)
{
    // The stop abandons the backlog rather than draining it through the
    // storage: destroying with pending work returns, and the batch being
    // executed is all the join waits for.
    for (std::uint64_t seed = 140; seed < 160; ++seed) {
        finalizer_->Conclude({MakeBlock(seed)}, true);
    }
    finalizer_.reset();
    SUCCEED();
}

TEST_F(PosixFinalizerTest, TimeoutDropsTheBatchAndKeepsDraining)
{
    // The first batch never settles: it is lost, and the machine keeps
    // concluding.
    OpsGate gate;
    PosixFinalizer finalizer(gate.Ops());
    ASSERT_EQ(finalizer.Setup(2, 100), Status::Ok());
    std::vector<BlockId> first;
    for (std::uint64_t seed = 500; seed < 506; ++seed) { first.push_back(MakeBlock(seed)); }
    finalizer.Conclude(first, true);
    gate.AwaitHeld(2);
    gate.Open();
    gate.AwaitPassed(2);
    finalizer.Conclude({MakeBlock(510), MakeBlock(511)}, true);
    gate.AwaitPassed(4);
}

}  // namespace
}  // namespace UC::Store
