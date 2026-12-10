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

/* Modification time as comparable nanoseconds since the epoch. */
std::int64_t MtimeNanos(const std::string& path)
{
    struct ::stat st{};
    if (::stat(path.c_str(), &st) != 0) { return -1; }
    return st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
}

/* Pins a file's modification time to a known past instant, so a later
 * refresh is observable without sleeping out a clock tick. */
void SetMtimeToEpoch(const std::string& path)
{
    const struct ::timespec past[2]{
        {1, 0},
        {1, 0}
    };
    ASSERT_EQ(::utimensat(AT_FDCWD, path.c_str(), past, 0), 0);
}

void WriteStableFile(const std::string& path)
{
    const std::string content(64, 'x');
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

class PosixToucherTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        ASSERT_EQ(router_.Setup(RouterConfigOf({root_.Path()})), Status::Ok());
        toucher_ = std::make_unique<PosixToucher>(router_.MakeOps());
        ASSERT_EQ(toucher_->Setup(4, 0), Status::Ok());
    }

    void TearDown() override { toucher_.reset(); }

    /* Polls until the path's modification time leaves the pinned past, or
     * fails the test when no refresh shows up in time. */
    void AwaitRefresh(const std::string& path)
    {
        for (int spin = 0; spin < 5000; ++spin) {
            if (MtimeNanos(path) > 1000000000LL) { return; }  // past 1s past the epoch
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        FAIL() << "the hotness refresh never reached " << path;
    }

    TempRoot root_;
    PosixRouter router_;
    std::unique_ptr<PosixToucher> toucher_;
};

TEST_F(PosixToucherTest, RefreshReachesTheStableFiles)
{
    const BlockId first = MakeBlock(1);
    const BlockId second = MakeBlock(2);
    const BlockId missing = MakeBlock(3);
    const std::string firstPath = LayoutPathOf(root_.Path(), first, false);
    const std::string secondPath = LayoutPathOf(root_.Path(), second, false);
    WriteStableFile(firstPath);
    WriteStableFile(secondPath);
    SetMtimeToEpoch(firstPath);
    SetMtimeToEpoch(secondPath);

    // One batch over present and absent blocks alike: the refresh of the
    // missing one is a silent skip, the rest still lands.
    toucher_->Touch({first, second, missing});
    AwaitRefresh(firstPath);
    AwaitRefresh(secondPath);
}

TEST_F(PosixToucherTest, RescheduledBlocksHoldOneSlot)
{
    const BlockId key = MakeBlock(4);
    const std::string path = LayoutPathOf(root_.Path(), key, false);
    WriteStableFile(path);
    SetMtimeToEpoch(path);

    // The same hot block scheduled again and again: the dedup keeps the
    // backlog flat, and the refresh still reaches the file.
    for (int i = 0; i < 1000; ++i) { toucher_->Touch({key}); }
    AwaitRefresh(path);
}

TEST_F(PosixToucherTest, DestructionWithPendingRefreshesDoesNotHang)
{
    // The stop abandons the backlog rather than draining it through the
    // storage: destroying with pending work returns, and the batch being
    // executed is all the join waits for.
    for (std::uint64_t seed = 10; seed < 30; ++seed) { toucher_->Touch({MakeBlock(seed)}); }
    toucher_.reset();
    SUCCEED();
}

TEST_F(PosixToucherTest, LargeBatchDrainsAcrossTheWorkforce)
{
    // A batch far wider than the four lanes drains as one job, and every
    // block's refresh still lands.
    std::vector<BlockId> batch;
    std::vector<std::string> paths;
    for (std::uint64_t seed = 100; seed < 164; ++seed) {
        const BlockId key = MakeBlock(seed);
        const std::string path = LayoutPathOf(root_.Path(), key, false);
        WriteStableFile(path);
        SetMtimeToEpoch(path);
        batch.push_back(key);
        paths.push_back(path);
    }
    toucher_->Touch(batch);
    for (const std::string& path : paths) { AwaitRefresh(path); }
}

TEST_F(PosixToucherTest, TimeoutDropsTheBatchAndKeepsDraining)
{
    // The first batch never settles: the drain thread drops it and waits
    // for the next one.
    OpsGate gate;
    PosixToucher toucher(gate.Ops());
    ASSERT_EQ(toucher.Setup(2, 100), Status::Ok());
    std::vector<BlockId> first;
    for (std::uint64_t seed = 400; seed < 406; ++seed) { first.push_back(MakeBlock(seed)); }
    toucher.Touch(first);
    gate.AwaitHeld(2);
    gate.Open();
    gate.AwaitPassed(2);
    // The workforce shook off the abandoned walk: the next batch rides
    // the machine to the storage as if nothing happened.
    toucher.Touch({MakeBlock(410), MakeBlock(411)});
    gate.AwaitPassed(4);
}

}  // namespace
}  // namespace UC::Store
