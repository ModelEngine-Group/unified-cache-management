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
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <memory>
#include <string>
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

void WriteStableFile(const std::string& path)
{
    const std::string content(64, 'x');
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

class PosixProberTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        ASSERT_EQ(router_.Setup(RouterConfigOf({root_.Path()})), Status::Ok());
        prober_ = std::make_unique<PosixProber>(router_.MakeOps());
        ASSERT_EQ(prober_->Setup(4), Status::Ok());
    }

    void TearDown() override { prober_.reset(); }

    /* Places the stable form of the given blocks into the storage. */
    void PlaceStable(const std::vector<BlockId>& blockIds)
    {
        for (const BlockId& key : blockIds) {
            WriteStableFile(LayoutPathOf(root_.Path(), key, false));
        }
    }

    TempRoot root_;
    PosixRouter router_;
    std::unique_ptr<PosixProber> prober_;
};

TEST_F(PosixProberTest, AllWalkReportsEveryVerdict)
{
    // Wide enough to force several waves over the four lanes.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 1; seed < 29; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<BlockId> present;
    for (std::size_t index = 0; index * 2 < keys.size(); ++index) {
        present.push_back(keys[index * 2]);
    }
    PlaceStable(present);
    std::vector<std::uint8_t> expected(keys.size(), 0);
    for (std::size_t index = 0; index * 2 < keys.size(); ++index) { expected[index * 2] = 1; }
    const std::vector<std::uint8_t> hits = prober_->ProbeAll(keys);
    EXPECT_EQ(hits, expected);
}

TEST_F(PosixProberTest, PrefixRunStopsAtTheFirstMiss)
{
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 40; seed < 68; ++seed) { keys.push_back(MakeBlock(seed)); }

    // Nothing placed: the run ends before it starts.
    EXPECT_EQ(prober_->ProbeOnPrefix(keys), -1);

    // The first ten only: the run stops at the first miss.
    PlaceStable({keys.begin(), keys.begin() + 10});
    EXPECT_EQ(prober_->ProbeOnPrefix(keys), 9);

    // Everything present: the run spans the whole batch.
    PlaceStable(keys);
    EXPECT_EQ(prober_->ProbeOnPrefix(keys), static_cast<std::int64_t>(keys.size()) - 1);
}

TEST_F(PosixProberTest, ReverseDepthIsTheDeepestHit)
{
    // The tail misses, so the walk runs in from the back and stops at the
    // first hit it meets -- the largest hit index.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 70; seed < 98; ++seed) { keys.push_back(MakeBlock(seed)); }
    PlaceStable({keys[3], keys[11], keys[19]});
    EXPECT_EQ(prober_->ProbeOnReverse(keys), 19);
}

TEST_F(PosixProberTest, ReverseWithNothingHit)
{
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 100; seed < 108; ++seed) { keys.push_back(MakeBlock(seed)); }
    EXPECT_EQ(prober_->ProbeOnReverse(keys), -1);
    // The empty batch is the degenerate: no walk runs, nothing hits.
    EXPECT_EQ(prober_->ProbeOnReverse({}), -1);
}

TEST_F(PosixProberTest, ReverseWalksToTheFrontForAShallowHit)
{
    // The tail misses: the walk runs to the very front, and its answer is
    // still exact.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 110; seed < 138; ++seed) { keys.push_back(MakeBlock(seed)); }
    PlaceStable({keys[0], keys[5]});
    EXPECT_EQ(prober_->ProbeOnReverse(keys), 5);
}

TEST_F(PosixProberTest, SerialWidthWalksOnTheCallerAlone)
{
    // A width of 1 assembles no workers: the caller alone walks, and the
    // verdicts are the same as the parallel ones.
    PosixProber serial(router_.MakeOps());
    ASSERT_EQ(serial.Setup(1), Status::Ok());
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 140; seed < 160; ++seed) { keys.push_back(MakeBlock(seed)); }
    PlaceStable({keys[0], keys[7], keys[19]});
    const std::vector<std::uint8_t> all = serial.ProbeAll(keys);
    EXPECT_EQ(all.size(), keys.size());
    EXPECT_EQ(all[0], 1);
    EXPECT_EQ(all[7], 1);
    EXPECT_EQ(all[19], 1);
    EXPECT_EQ(all[1], 0);
    EXPECT_EQ(serial.ProbeOnReverse(keys), 19);
}

TEST_F(PosixProberTest, ConcurrentWalksInterleave)
{
    // Two callers at once interleave their walks without stealing each
    // other's verdicts.
    std::vector<BlockId> mine;
    std::vector<BlockId> yours;
    for (std::uint64_t seed = 160; seed < 176; ++seed) { mine.push_back(MakeBlock(seed)); }
    for (std::uint64_t seed = 176; seed < 192; ++seed) { yours.push_back(MakeBlock(seed)); }
    PlaceStable({mine[3], yours[5]});
    std::vector<std::uint8_t> mineHits;
    std::thread first([&] { mineHits = prober_->ProbeAll(mine); });
    std::int64_t yoursDepth = -2;
    std::thread second([&] { yoursDepth = prober_->ProbeOnReverse(yours); });
    first.join();
    second.join();
    ASSERT_EQ(mineHits.size(), mine.size());
    EXPECT_EQ(mineHits[3], 1);
    EXPECT_EQ(mineHits[4], 0);
    EXPECT_EQ(yoursDepth, 5);
}

}  // namespace
}  // namespace UC::Store
