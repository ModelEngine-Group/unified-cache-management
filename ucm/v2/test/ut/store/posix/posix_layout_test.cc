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
#include "posix_layout.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "status/status.h"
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

std::int64_t NowNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

class TempRoot {
public:
    TempRoot()
    {
        std::string pattern = ::testing::TempDir() + "ucm_posix_layout_test_XXXXXX";
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        char* created = ::mkdtemp(buffer.data());
        path_ = (created != nullptr) ? created : ::testing::TempDir();
    }
    ~TempRoot() { RemoveTree(path_); }
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    const std::string& Path() const { return path_; }

private:
    static void RemoveTree(const std::string& path)
    {
        ::DIR* dir = ::opendir(path.c_str());
        if (dir == nullptr) { return; }
        while (const ::dirent* entry = ::readdir(dir)) {
            const std::string name = entry->d_name;
            if (name == "." || name == "..") { continue; }
            const std::string child = path + "/" + name;
            if (entry->d_type == DT_DIR) {
                RemoveTree(child);
            } else {
                ::unlink(child.c_str());
            }
        }
        ::closedir(dir);
        ::rmdir(path.c_str());
    }

    std::string path_;
};

void MakeDirs(const std::string& path)
{
    if (::mkdir(path.c_str(), 0755) == 0 || errno == EEXIST) { return; }
    ASSERT_EQ(errno, ENOENT);
    const std::size_t slash = path.find_last_of('/');
    ASSERT_NE(slash, std::string::npos);
    ASSERT_GT(slash, std::size_t{0});
    MakeDirs(path.substr(0, slash));
    ASSERT_EQ(::mkdir(path.c_str(), 0755), 0);
}

// The external assembler: creates every shard directory of both states, which
// is what a store owner does once per backend root.
void MakeLayoutDirs(const PosixLayout& layout, const std::string& root)
{
    for (std::size_t index = 0; index < layout.ShardCount(); index++) {
        MakeDirs(layout.ShardPathOf(index, false, root));
        MakeDirs(layout.ShardPathOf(index, true, root));
    }
}

void WriteFile(const std::string& path, const std::string& content)
{
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

void SetMtime(const std::string& path, std::int64_t mtimeNanos)
{
    const struct ::timespec time{static_cast<time_t>(mtimeNanos / 1000000000),
                                 static_cast<long>(mtimeNanos % 1000000000)};
    const struct ::timespec times[2]{time, time};
    ASSERT_EQ(::utimensat(AT_FDCWD, path.c_str(), times, 0), 0);
}

std::int64_t StatMtime(const std::string& path)
{
    struct ::stat st{};
    EXPECT_EQ(::stat(path.c_str(), &st), 0);
    return static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
}

bool Exists(const std::string& path)
{
    struct ::stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

// Value of the leading shardBytes hex characters of the block's name: the
// expected shard index, computed independently of the layout.
std::size_t PrefixShardOf(const BlockId& id, std::uint32_t shardBytes)
{
    const std::size_t prefix = (std::size_t{static_cast<std::uint8_t>(id.bytes[0])} << 8) |
                               static_cast<std::uint8_t>(id.bytes[1]);
    return prefix >> (16 - shardBytes * 4);
}

// Number of leading hex characters the layout takes from a block's name,
// recovered from the shard count (16^shardBytes).
std::uint32_t ShardBytesOf(const PosixLayout& layout)
{
    for (std::uint32_t shardBytes = 1; shardBytes <= 4; shardBytes++) {
        if (layout.ShardCount() == (std::size_t{1} << (shardBytes * 4))) { return shardBytes; }
    }
    return 0;
}

// Collects blocks that belong to the given shard, in discovery order.
std::vector<BlockId> BlocksInShard(const PosixLayout& layout, std::size_t shard, std::size_t count)
{
    const std::uint32_t shardBytes = ShardBytesOf(layout);
    std::vector<BlockId> found;
    for (std::uint64_t seed = 0; found.size() < count; seed++) {
        const BlockId id = MakeBlock(seed);
        if (PrefixShardOf(id, shardBytes) == shard) { found.push_back(id); }
    }
    return found;
}

class PosixLayoutTest : public ::testing::Test {
protected:
    PosixLayout layout_;
    TempRoot root_;
};

TEST_F(PosixLayoutTest, SetupRejectsShardBytesOutOfRange)
{
    EXPECT_EQ(layout_.Setup(0), Status::InvalidParam());
    EXPECT_EQ(layout_.Setup(5), Status::InvalidParam());
    EXPECT_EQ(layout_.Setup(1000), Status::InvalidParam());
    EXPECT_TRUE(layout_.Setup(1).Success());
    EXPECT_EQ(layout_.ShardCount(), std::size_t{16});
    EXPECT_TRUE(layout_.Setup(4).Success());
    EXPECT_EQ(layout_.ShardCount(), std::size_t{1} << 16);
}

TEST_F(PosixLayoutTest, SetupTouchesNoFilesystem)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    ::DIR* dir = ::opendir(root_.Path().c_str());
    ASSERT_NE(dir, nullptr);
    std::size_t entries = 0;
    while (::readdir(dir) != nullptr) { entries++; }
    ::closedir(dir);
    EXPECT_EQ(entries, std::size_t{2});  // "." and ".." only
}

TEST_F(PosixLayoutTest, PathOfIsDeterministicAndWellFormed)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    const BlockId id = MakeBlock(42);
    const std::string stable = layout_.PathOf(id, false, root_.Path());
    EXPECT_EQ(stable, layout_.PathOf(id, false, root_.Path()));
    const std::string prefix = root_.Path() + "/";
    ASSERT_EQ(stable.compare(0, prefix.size(), prefix), 0);
    const std::string rest = stable.substr(prefix.size());
    ASSERT_EQ(std::count(rest.begin(), rest.end(), '/'), 1);
    const std::size_t slash = rest.find('/');
    const std::string shardName = rest.substr(0, slash);
    const std::string fileName = rest.substr(slash + 1);
    EXPECT_EQ(shardName.size(), std::size_t{1});  // 16 shards, single hex digit
    EXPECT_EQ(fileName.size(), std::size_t{32});
    for (const char c : fileName) {
        EXPECT_TRUE((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) << fileName;
    }
    const std::size_t shard = PrefixShardOf(id, 1);
    EXPECT_EQ(std::stoul(shardName, nullptr, 16), shard);
}

TEST_F(PosixLayoutTest, PathOfSplitTreeSeparatesStates)
{
    ASSERT_TRUE(layout_.Setup(1, false).Success());
    const BlockId id = MakeBlock(7);
    const std::string stable = layout_.PathOf(id, false, root_.Path());
    const std::string active = layout_.PathOf(id, true, root_.Path());
    const std::string activePrefix = root_.Path() + "/.active/";
    EXPECT_EQ(active.compare(0, activePrefix.size(), activePrefix), 0);
    EXPECT_NE(stable.compare(0, activePrefix.size(), activePrefix), 0);
    const std::string activeRest = active.substr(activePrefix.size());
    EXPECT_EQ(activeRest.find('/'), std::string::npos);
    EXPECT_EQ(activeRest, stable.substr(stable.rfind('/') + 1));
}

TEST_F(PosixLayoutTest, PathOfSuffixModeUsesTmpSuffix)
{
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    const BlockId id = MakeBlock(9);
    EXPECT_EQ(layout_.PathOf(id, true, root_.Path()),
              layout_.PathOf(id, false, root_.Path()) + ".tmp");
}

TEST_F(PosixLayoutTest, ActiveFilesShareOneFlatDirectory)
{
    ASSERT_TRUE(layout_.Setup(1, false).Success());  // 16 shards
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId first = BlocksInShard(layout_, 2, 1)[0];
    const BlockId second = BlocksInShard(layout_, 9, 1)[0];
    ASSERT_NE(PrefixShardOf(first, 1), PrefixShardOf(second, 1));
    WriteFile(layout_.PathOf(first, true, root_.Path()), "a");
    WriteFile(layout_.PathOf(second, true, root_.Path()), "b");
    const std::string activeDir = layout_.ShardPathOf(0, true, root_.Path());
    EXPECT_EQ(activeDir, root_.Path() + "/.active");
    ::DIR* dir = ::opendir(activeDir.c_str());
    ASSERT_NE(dir, nullptr);
    std::size_t files = 0;
    std::size_t subdirectories = 0;
    while (const ::dirent* entry = ::readdir(dir)) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") { continue; }
        if (entry->d_type == DT_DIR) {
            subdirectories++;
        } else {
            files++;
        }
    }
    ::closedir(dir);
    EXPECT_EQ(files, std::size_t{2});
    EXPECT_EQ(subdirectories, std::size_t{0});
}

TEST_F(PosixLayoutTest, PathOfNormalizesTrailingSlash)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    const BlockId id = MakeBlock(3);
    EXPECT_EQ(layout_.PathOf(id, false, root_.Path() + "/"),
              layout_.PathOf(id, false, root_.Path()));
}

TEST_F(PosixLayoutTest, PathOfShardNameIsIdPrefix)
{
    for (const std::uint32_t shardBytes : {1u, 2u, 3u, 4u}) {
        ASSERT_TRUE(layout_.Setup(shardBytes).Success());
        const BlockId id = MakeBlock(shardBytes * 9);
        const std::string path = layout_.PathOf(id, false, root_.Path());
        const std::string rest = path.substr(root_.Path().size() + 1);
        const std::size_t slash = rest.find('/');
        const std::string shardName = rest.substr(0, slash);
        const std::string fileName = rest.substr(slash + 1);
        ASSERT_EQ(fileName.size(), std::size_t{32});
        EXPECT_EQ(shardName.size(), std::size_t{shardBytes});
        EXPECT_EQ(shardName, fileName.substr(0, shardBytes)) << shardBytes;
    }
}

TEST_F(PosixLayoutTest, PathOfSpreadsBlocksEvenly)
{
    ASSERT_TRUE(layout_.Setup(2).Success());  // 256 shards
    constexpr std::size_t kBlocks = 100000;
    std::vector<std::size_t> counts(layout_.ShardCount(), 0);
    for (std::size_t i = 0; i < kBlocks; i++) {
        const std::string path = layout_.PathOf(MakeBlock(i), false, root_.Path());
        const std::string prefix = root_.Path() + "/";
        const std::string rest = path.substr(prefix.size());
        const std::size_t slash = rest.find('/');
        counts[std::stoul(rest.substr(0, slash), nullptr, 16)]++;
    }
    const std::size_t expected = kBlocks / counts.size();  // 390
    for (std::size_t shard = 0; shard < counts.size(); shard++) {
        EXPECT_GE(counts[shard], expected - expected / 4) << shard;
        EXPECT_LE(counts[shard], expected + expected / 4 + 1) << shard;
    }
}

TEST_F(PosixLayoutTest, ShardPathOfForms)
{
    ASSERT_TRUE(layout_.Setup(3, false).Success());
    EXPECT_EQ(layout_.ShardPathOf(5, false, root_.Path()), root_.Path() + "/005");
    EXPECT_EQ(layout_.ShardPathOf(5, true, root_.Path()), root_.Path() + "/.active");
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    EXPECT_EQ(layout_.ShardPathOf(15, false, root_.Path()), root_.Path() + "/f");
    EXPECT_EQ(layout_.ShardPathOf(15, true, root_.Path()), root_.Path() + "/f");
}

TEST_F(PosixLayoutTest, ShardCountReflectsShardBytes)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    EXPECT_EQ(layout_.ShardCount(), std::size_t{16});
    ASSERT_TRUE(layout_.Setup(2).Success());
    EXPECT_EQ(layout_.ShardCount(), std::size_t{256});
    ASSERT_TRUE(layout_.Setup(4).Success());
    EXPECT_EQ(layout_.ShardCount(), std::size_t{1} << 16);
}

TEST_F(PosixLayoutTest, StabilizeRenamesActiveFile)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId id = MakeBlock(11);
    const std::string active = layout_.PathOf(id, true, root_.Path());
    const std::string stable = layout_.PathOf(id, false, root_.Path());
    const std::int64_t writtenAt = NowNanos() - 100000000000LL;
    WriteFile(active, "payload");
    SetMtime(active, writtenAt);
    ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    EXPECT_FALSE(Exists(active));
    ASSERT_TRUE(Exists(stable));
    struct ::stat st{};
    ASSERT_EQ(::stat(stable.c_str(), &st), 0);
    EXPECT_EQ(st.st_size, static_cast<off_t>(7));
    EXPECT_EQ(StatMtime(stable), writtenAt);  // rename preserves mtime
}

TEST_F(PosixLayoutTest, StabilizeRenamesActiveFileSuffixMode)
{
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId id = MakeBlock(12);
    WriteFile(layout_.PathOf(id, true, root_.Path()), "payload");
    ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    EXPECT_FALSE(Exists(layout_.PathOf(id, true, root_.Path())));
    EXPECT_TRUE(Exists(layout_.PathOf(id, false, root_.Path())));
}

TEST_F(PosixLayoutTest, StabilizeIsIdempotent)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId id = MakeBlock(13);
    WriteFile(layout_.PathOf(id, true, root_.Path()), "x");
    ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    EXPECT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    EXPECT_TRUE(Exists(layout_.PathOf(id, false, root_.Path())));
    EXPECT_FALSE(Exists(layout_.PathOf(id, true, root_.Path())));
}

TEST_F(PosixLayoutTest, StabilizeReportsUnknownBlock)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    EXPECT_EQ(layout_.Stabilize(MakeBlock(99), root_.Path()), Status::NotFound());
}

TEST_F(PosixLayoutTest, SampleRejectsInvalidRatio)
{
    ASSERT_TRUE(layout_.Setup(2).Success());
    EXPECT_EQ(layout_.SampleShards(0.0).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.SampleShards(-0.5).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.SampleShards(1.5).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.SampleShards(std::numeric_limits<double>::quiet_NaN()).Error(),
              Status::InvalidParam());
}

TEST_F(PosixLayoutTest, SampleFullRatioReturnsAllIndicesInOrder)
{
    ASSERT_TRUE(layout_.Setup(2).Success());
    auto sampled = layout_.SampleShards(1.0);
    ASSERT_TRUE(sampled);
    ASSERT_EQ(sampled.Value().size(), std::size_t{256});
    for (std::size_t i = 0; i < sampled.Value().size(); i++) { EXPECT_EQ(sampled.Value()[i], i); }
}

TEST_F(PosixLayoutTest, SampleCountFollowsRatioAndStaysDistinct)
{
    ASSERT_TRUE(layout_.Setup(2).Success());  // 256 shards
    auto quarter = layout_.SampleShards(0.25);
    ASSERT_TRUE(quarter);
    EXPECT_EQ(quarter.Value().size(), std::size_t{64});
    auto eighth = layout_.SampleShards(0.125);  // 0.125 * 256 = 32
    ASSERT_TRUE(eighth);
    EXPECT_EQ(eighth.Value().size(), std::size_t{32});
    std::vector<std::size_t> values = eighth.Value();
    std::sort(values.begin(), values.end());
    EXPECT_EQ(std::adjacent_find(values.begin(), values.end()), values.end());
    for (const std::size_t index : values) { EXPECT_LT(index, std::size_t{256}); }
}

TEST_F(PosixLayoutTest, SampleCoversShardsOverRounds)
{
    ASSERT_TRUE(layout_.Setup(2).Success());
    std::vector<bool> seen(layout_.ShardCount(), false);
    for (std::size_t round = 0; round < 50; round++) {
        auto sampled = layout_.SampleShards(0.25);
        ASSERT_TRUE(sampled);
        for (const std::size_t index : sampled.Value()) { seen[index] = true; }
    }
    EXPECT_GE(std::count(seen.begin(), seen.end(), true), std::ptrdiff_t{250});
}

TEST_F(PosixLayoutTest, CountBlocksCountsStableBlocksOnly)
{
    ASSERT_TRUE(layout_.Setup(1).Success());  // 16 shards
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 3;
    for (const BlockId& id : BlocksInShard(layout_, shard, 5)) {
        WriteFile(layout_.PathOf(id, false, root_.Path()), "x");
    }
    for (std::uint64_t seed = 100; seed < 103; seed++) {  // active blocks live apart
        WriteFile(layout_.PathOf(MakeBlock(seed), true, root_.Path()), "x");
    }
    const std::string shardDir = layout_.ShardPathOf(shard, false, root_.Path());
    MakeDirs(shardDir + "/junk");
    WriteFile(shardDir + "/not-a-block.txt", "x");
    auto counted = layout_.CountBlocks(shard, root_.Path());
    ASSERT_TRUE(counted);
    EXPECT_EQ(counted.Value(), std::size_t{5});
}

TEST_F(PosixLayoutTest, CountBlocksSuffixModeIgnoresStagingBlocks)
{
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 5;
    const std::vector<BlockId> stable = BlocksInShard(layout_, shard, 5);
    for (const BlockId& id : stable) { WriteFile(layout_.PathOf(id, false, root_.Path()), "x"); }
    for (std::size_t i = 0; i < 3; i++) {  // ".tmp" staging blocks share the directory
        WriteFile(layout_.PathOf(stable[i], true, root_.Path()), "x");
    }
    const std::string shardDir = layout_.ShardPathOf(shard, false, root_.Path());
    MakeDirs(shardDir + "/junk");
    WriteFile(shardDir + "/stray.txt", "x");
    auto counted = layout_.CountBlocks(shard, root_.Path());
    ASSERT_TRUE(counted);
    EXPECT_EQ(counted.Value(), std::size_t{5});
}

TEST_F(PosixLayoutTest, CountBlocksEmptyShardIsZero)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    auto counted = layout_.CountBlocks(7, root_.Path());
    ASSERT_TRUE(counted);
    EXPECT_EQ(counted.Value(), std::size_t{0});
}

TEST_F(PosixLayoutTest, CountBlocksValidatesArguments)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    EXPECT_EQ(layout_.CountBlocks(16, root_.Path()).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.CountBlocks(3, root_.Path()).Error(),
              Status::NotFound());  // shard not created
    PosixLayout fresh;
    EXPECT_EQ(fresh.CountBlocks(0, root_.Path()).Error(), Status::InvalidParam());
}

TEST_F(PosixLayoutTest, FindOldestBlocksReturnsOldestAscending)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 20);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        const std::string path = layout_.PathOf(blocks[i], false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000000LL);
    }
    auto found = layout_.FindOldestBlocks(shard, 0.25, 100, root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{5});
    for (std::size_t i = 0; i < found.Value().size(); i++) {
        EXPECT_EQ(found.Value()[i].id, blocks[i]);
        EXPECT_EQ(found.Value()[i].mtimeNanos, base + static_cast<std::int64_t>(i) * 1000000000LL);
    }
}

TEST_F(PosixLayoutTest, FindOldestBlocksAppliesMaxCountCap)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 20);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        const std::string path = layout_.PathOf(blocks[i], false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000000LL);
    }
    auto found = layout_.FindOldestBlocks(shard, 1.0, 5, root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{5});
    for (std::size_t i = 0; i < found.Value().size(); i++) {
        EXPECT_EQ(found.Value()[i].id, blocks[i]);
    }
}

TEST_F(PosixLayoutTest, FindOldestBlocksAppliesRatioAfterScan)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 20);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        const std::string path = layout_.PathOf(blocks[i], false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000000LL);
    }
    // ratio alone would report 10, the cap of 3 binds instead.
    auto found = layout_.FindOldestBlocks(shard, 0.5, 3, root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{3});
    for (std::size_t i = 0; i < found.Value().size(); i++) {
        EXPECT_EQ(found.Value()[i].id, blocks[i]);
    }
}

TEST_F(PosixLayoutTest, FindOldestBlocksTruncationIsLossless)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 200);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        const std::string path = layout_.PathOf(blocks[i], false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000LL);
    }
    auto found = layout_.FindOldestBlocks(shard, 0.25, 1000, root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{50});
    for (std::size_t i = 0; i < found.Value().size(); i++) {
        EXPECT_EQ(found.Value()[i].id, blocks[i]) << i;
    }
}

TEST_F(PosixLayoutTest, FindOldestBlocksUnboundedMaxCountReturnsAll)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 20);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        const std::string path = layout_.PathOf(blocks[i], false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000000LL);
    }
    auto found =
        layout_.FindOldestBlocks(shard, 1.0, std::numeric_limits<std::size_t>::max(), root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{20});
    for (std::size_t i = 0; i < found.Value().size(); i++) {
        EXPECT_EQ(found.Value()[i].id, blocks[i]);
    }
}

TEST_F(PosixLayoutTest, FindOldestBlocksTieBreaksByBlockId)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 6;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 5);
    const std::int64_t same = NowNanos() - 1000000000000LL;
    for (const BlockId& id : blocks) {
        const std::string path = layout_.PathOf(id, false, root_.Path());
        WriteFile(path, "x");
        SetMtime(path, same);
    }
    auto found =
        layout_.FindOldestBlocks(shard, 1.0, std::numeric_limits<std::size_t>::max(), root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), blocks.size());
    std::vector<BlockId> sorted = blocks;
    std::sort(sorted.begin(), sorted.end(),
              [](const BlockId& a, const BlockId& b) { return a.bytes < b.bytes; });
    for (std::size_t i = 0; i < sorted.size(); i++) { EXPECT_EQ(found.Value()[i].id, sorted[i]); }
}

TEST_F(PosixLayoutTest, FindOldestBlocksIgnoresNonStableEntries)
{
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 2;
    const std::vector<BlockId> blocks = BlocksInShard(layout_, shard, 3);
    for (const BlockId& id : blocks) { WriteFile(layout_.PathOf(id, false, root_.Path()), "x"); }
    for (const BlockId& id : blocks) { WriteFile(layout_.PathOf(id, true, root_.Path()), "x"); }
    const std::string shardDir = layout_.ShardPathOf(shard, false, root_.Path());
    MakeDirs(shardDir + "/junk");
    WriteFile(shardDir + "/stray.txt", "x");
    auto found =
        layout_.FindOldestBlocks(shard, 1.0, std::numeric_limits<std::size_t>::max(), root_.Path());
    ASSERT_TRUE(found);
    ASSERT_EQ(found.Value().size(), std::size_t{3});
    std::vector<BlockId> ids;
    for (const BlockMtime& record : found.Value()) { ids.push_back(record.id); }
    for (const BlockId& id : blocks) {
        EXPECT_NE(std::find(ids.begin(), ids.end(), id), ids.end());
    }
    auto empty = layout_.FindOldestBlocks(shard + 1, 1.0, 10, root_.Path());
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty.Value().empty());
}

TEST_F(PosixLayoutTest, ScansIgnoreMisfiledBlocks)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const std::size_t shard = 3;
    std::uint64_t seed = 0;
    while (PrefixShardOf(MakeBlock(seed), 1) == shard) { seed++; }
    const BlockId foreign = MakeBlock(seed);  // belongs elsewhere, planted into shard 3
    const std::string home = layout_.PathOf(foreign, false, root_.Path());
    const std::string planted =
        layout_.ShardPathOf(shard, false, root_.Path()) + "/" + home.substr(home.rfind('/') + 1);
    WriteFile(planted, "x");
    auto counted = layout_.CountBlocks(shard, root_.Path());
    ASSERT_TRUE(counted);
    EXPECT_EQ(counted.Value(), std::size_t{0});
    auto found = layout_.FindOldestBlocks(shard, 1.0, 10, root_.Path());
    ASSERT_TRUE(found);
    EXPECT_TRUE(found.Value().empty());
}

TEST_F(PosixLayoutTest, FindOldestBlocksValidatesArguments)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    EXPECT_EQ(layout_.FindOldestBlocks(16, 1.0, 1, root_.Path()).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.FindOldestBlocks(3, 0.0, 1, root_.Path()).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.FindOldestBlocks(3, 1.5, 1, root_.Path()).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.FindOldestBlocks(3, 1.0, 0, root_.Path()).Error(), Status::InvalidParam());
    EXPECT_EQ(layout_.FindOldestBlocks(3, 1.0, 1, root_.Path()).Error(), Status::NotFound());
    PosixLayout fresh;
    EXPECT_EQ(fresh.FindOldestBlocks(0, 1.0, 1, root_.Path()).Error(), Status::InvalidParam());
}

TEST_F(PosixLayoutTest, TouchRefreshesMtimeOfStableFiles)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId id = MakeBlock(21);
    const std::string stable = layout_.PathOf(id, false, root_.Path());
    WriteFile(layout_.PathOf(id, true, root_.Path()), "x");
    SetMtime(layout_.PathOf(id, true, root_.Path()), NowNanos() - 100000000000LL);
    ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    const std::int64_t before = StatMtime(stable);
    layout_.Touch(id, root_.Path());
    EXPECT_GT(StatMtime(stable), before);
}

TEST_F(PosixLayoutTest, RemoveDeletesStableFilesIdempotently)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    std::vector<BlockId> blocks{MakeBlock(31), MakeBlock(32), MakeBlock(33)};
    for (const BlockId& id : blocks) {
        WriteFile(layout_.PathOf(id, true, root_.Path()), "x");
        ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    }
    for (const BlockId& id : blocks) {
        ASSERT_TRUE(layout_.Remove(id, root_.Path(), false).Success());
        ASSERT_TRUE(layout_.Remove(id, root_.Path(), false).Success());  // idempotent
    }
    for (const BlockId& id : blocks) {
        EXPECT_FALSE(Exists(layout_.PathOf(id, false, root_.Path())));
    }
}

TEST_F(PosixLayoutTest, RemoveProtectsActiveFiles)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    const BlockId splitId = MakeBlock(41);
    WriteFile(layout_.PathOf(splitId, true, root_.Path()), "x");
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    const BlockId suffixId = MakeBlock(42);
    WriteFile(layout_.PathOf(suffixId, true, root_.Path()), "x");
    ASSERT_TRUE(layout_.Remove(splitId, root_.Path(), false).Success());
    ASSERT_TRUE(layout_.Remove(suffixId, root_.Path(), false).Success());
    ASSERT_TRUE(layout_.Setup(1, false).Success());
    EXPECT_TRUE(Exists(layout_.PathOf(splitId, true, root_.Path())));
    ASSERT_TRUE(layout_.Setup(1, true).Success());
    EXPECT_TRUE(Exists(layout_.PathOf(suffixId, true, root_.Path())));
}

TEST_F(PosixLayoutTest, ParallelScansAggregateConsistently)
{
    ASSERT_TRUE(layout_.Setup(1).Success());  // 16 shards
    MakeLayoutDirs(layout_, root_.Path());
    constexpr std::size_t kShards = 16;
    constexpr std::size_t kPerShard = 3;
    std::vector<std::vector<BlockId>> perShard(kShards);
    const std::int64_t base = NowNanos() - 1000000000000LL;
    for (std::size_t shard = 0; shard < kShards; shard++) {
        perShard[shard] = BlocksInShard(layout_, shard, kPerShard);
        for (std::size_t i = 0; i < kPerShard; i++) {
            const std::string path = layout_.PathOf(perShard[shard][i], false, root_.Path());
            WriteFile(path, "x");
            SetMtime(path, base + static_cast<std::int64_t>(i) * 1000000000LL);
        }
    }
    std::vector<std::vector<BlockMtime>> results(kShards);
    std::vector<std::thread> workers;
    for (std::size_t worker = 0; worker < 4; worker++) {
        workers.emplace_back([this, worker, &results] {
            for (std::size_t shard = worker; shard < kShards; shard += 4) {
                auto found = layout_.FindOldestBlocks(shard, 1.0, kPerShard, root_.Path());
                if (found) { results[shard] = std::move(found.Value()); }
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    std::size_t total = 0;
    for (std::size_t shard = 0; shard < kShards; shard++) {
        ASSERT_EQ(results[shard].size(), kPerShard);
        for (std::size_t i = 0; i + 1 < results[shard].size(); i++) {
            EXPECT_LE(results[shard][i].mtimeNanos, results[shard][i + 1].mtimeNanos);
        }
        total += results[shard].size();
    }
    EXPECT_EQ(total, kShards * kPerShard);
}

TEST_F(PosixLayoutTest, ParallelRemovalConverges)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    MakeLayoutDirs(layout_, root_.Path());
    std::vector<BlockId> blocks;
    for (std::uint64_t seed = 0; seed < 48; seed++) {
        const BlockId id = MakeBlock(seed);
        WriteFile(layout_.PathOf(id, true, root_.Path()), "x");
        blocks.push_back(id);
        ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
    }
    const std::vector<BlockId> firstHalf(blocks.begin(), blocks.begin() + 32);
    const std::vector<BlockId> secondHalf(blocks.begin() + 16, blocks.end());
    std::thread removerA([this, &firstHalf] {
        for (const BlockId& id : firstHalf) {
            EXPECT_TRUE(layout_.Remove(id, root_.Path(), false).Success());
        }
    });
    std::thread removerB([this, &secondHalf] {
        for (const BlockId& id : secondHalf) {
            EXPECT_TRUE(layout_.Remove(id, root_.Path(), false).Success());
        }
    });
    removerA.join();
    removerB.join();
    for (const BlockId& id : blocks) {
        EXPECT_FALSE(Exists(layout_.PathOf(id, false, root_.Path())));
    }
}

TEST_F(PosixLayoutTest, MultipleBackendsAreIndependent)
{
    ASSERT_TRUE(layout_.Setup(1).Success());
    TempRoot other;
    MakeLayoutDirs(layout_, root_.Path());
    MakeLayoutDirs(layout_, other.Path());
    const BlockId onlyFirst = MakeBlock(51);
    const BlockId onlySecond = MakeBlock(52);
    WriteFile(layout_.PathOf(onlyFirst, true, root_.Path()), "x");
    WriteFile(layout_.PathOf(onlySecond, true, other.Path()), "x");
    ASSERT_TRUE(layout_.Stabilize(onlyFirst, root_.Path()).Success());
    ASSERT_TRUE(layout_.Stabilize(onlySecond, other.Path()).Success());
    EXPECT_TRUE(Exists(layout_.PathOf(onlyFirst, false, root_.Path())));
    EXPECT_FALSE(Exists(layout_.PathOf(onlyFirst, false, other.Path())));
    EXPECT_TRUE(Exists(layout_.PathOf(onlySecond, false, other.Path())));
    ASSERT_TRUE(layout_.Remove(onlyFirst, root_.Path(), false).Success());
    EXPECT_FALSE(Exists(layout_.PathOf(onlyFirst, false, root_.Path())));
    EXPECT_TRUE(Exists(layout_.PathOf(onlySecond, false, other.Path())));
}

TEST_F(PosixLayoutTest, FullPipelineEndToEnd)
{
    ASSERT_TRUE(layout_.Setup(1).Success());  // 16 shards
    MakeLayoutDirs(layout_, root_.Path());
    constexpr std::size_t kShards = 16;
    constexpr std::size_t kPerShard = 3;
    std::vector<std::vector<BlockId>> perShard(kShards);
    const std::int64_t now = NowNanos();
    for (std::size_t shard = 0; shard < kShards; shard++) {
        perShard[shard] = BlocksInShard(layout_, shard, kPerShard);
        WriteFile(layout_.PathOf(perShard[shard][0], true, root_.Path()), "cold");
        WriteFile(layout_.PathOf(perShard[shard][1], true, root_.Path()), "warm");
        WriteFile(layout_.PathOf(perShard[shard][2], true, root_.Path()), "hot");
    }
    for (std::size_t shard = 0; shard < kShards; shard++) {
        for (const auto& id : perShard[shard]) {
            ASSERT_TRUE(layout_.Stabilize(id, root_.Path()).Success());
        }
    }
    for (std::size_t shard = 0; shard < kShards; shard++) {
        SetMtime(layout_.PathOf(perShard[shard][0], false, root_.Path()), now - 300000000000LL);
        SetMtime(layout_.PathOf(perShard[shard][1], false, root_.Path()), now - 100000000000LL);
    }
    for (std::size_t shard = 0; shard < kShards; shard++) {
        layout_.Touch(perShard[shard][2], root_.Path());
    }
    // Phase 1: sample a quarter of the shards and extrapolate the workload.
    auto sampled = layout_.SampleShards(0.25);
    ASSERT_TRUE(sampled);
    ASSERT_EQ(sampled.Value().size(), std::size_t{4});
    for (const std::size_t shard : sampled.Value()) {
        auto counted = layout_.CountBlocks(shard, root_.Path());
        ASSERT_TRUE(counted);
        EXPECT_EQ(counted.Value(), kPerShard);
    }
    // Phase 2: every shard yields its single oldest block.
    std::vector<BlockId> victims;
    for (std::size_t shard = 0; shard < kShards; shard++) {
        auto found = layout_.FindOldestBlocks(shard, 1.0, 1, root_.Path());
        ASSERT_TRUE(found);
        ASSERT_EQ(found.Value().size(), std::size_t{1});
        EXPECT_EQ(found.Value()[0].id, perShard[shard][0]);  // the cold one
        victims.push_back(found.Value()[0].id);
    }
    // Phase 3: remove the aggregated victims.
    for (const BlockId& id : victims) {
        ASSERT_TRUE(layout_.Remove(id, root_.Path(), false).Success());
    }
    for (std::size_t shard = 0; shard < kShards; shard++) {
        auto counted = layout_.CountBlocks(shard, root_.Path());
        ASSERT_TRUE(counted);
        EXPECT_EQ(counted.Value(), kPerShard - 1);
        EXPECT_FALSE(Exists(layout_.PathOf(perShard[shard][0], false, root_.Path())));
        EXPECT_TRUE(Exists(layout_.PathOf(perShard[shard][2], false, root_.Path())));
    }
}

}  // namespace
}  // namespace UC::Store
