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
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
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
    ~TempRoot() { ::rmdir(path_.c_str()); }
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    const std::string& Path() const { return path_; }

private:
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

void WriteFile(const std::string& path, const std::string& content)
{
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

// Value of the leading shardBytes hex characters of the block's name: the
// expected shard index, computed independently of the layout.
std::size_t PrefixShardOf(const BlockId& id, std::uint32_t shardBytes)
{
    const std::size_t prefix = (std::size_t{static_cast<std::uint8_t>(id.bytes[0])} << 8) |
                               static_cast<std::uint8_t>(id.bytes[1]);
    return prefix >> (16 - shardBytes * 4);
}

// Collects blocks that belong to the given shard, in discovery order.
std::vector<BlockId> BlocksInShard(std::uint32_t shardBytes, std::size_t shard, std::size_t count)
{
    std::vector<BlockId> found;
    for (std::uint64_t seed = 0; found.size() < count; seed++) {
        const BlockId id = MakeBlock(seed);
        if (PrefixShardOf(id, shardBytes) == shard) { found.push_back(id); }
    }
    return found;
}

class PosixLayoutTest : public ::testing::Test {
protected:
    TempRoot root_;

    /* The block paths never carry the unique id, so any id serves the
     * geometry checks; the roots and the two mode knobs are the geometry. */
    PosixLayout Layout(std::size_t shardBytes, bool suffixMode) const
    {
        return PosixLayout("posix-ut", {root_.Path()}, shardBytes, suffixMode);
    }
};

TEST_F(PosixLayoutTest, BlockPathIsDeterministicAndWellFormed)
{
    const PosixLayout layout = Layout(1, false);
    const BlockId id = MakeBlock(42);
    const std::string stable = layout.GetBlockPath(id, false);
    EXPECT_EQ(stable, layout.GetBlockPath(id, false));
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
    EXPECT_EQ(std::stoul(shardName, nullptr, 16), PrefixShardOf(id, 1));
}

TEST_F(PosixLayoutTest, BlockPathSeparatesActiveFromStable)
{
    const PosixLayout layout = Layout(1, false);
    const BlockId id = MakeBlock(7);
    const std::string stable = layout.GetBlockPath(id, false);
    const std::string active = layout.GetBlockPath(id, true);
    const std::string activePrefix = root_.Path() + "/.active/";
    EXPECT_EQ(active.compare(0, activePrefix.size(), activePrefix), 0);
    EXPECT_NE(stable.compare(0, activePrefix.size(), activePrefix), 0);
    const std::string activeRest = active.substr(activePrefix.size());
    EXPECT_EQ(activeRest.find('/'), std::string::npos);
    EXPECT_EQ(activeRest, stable.substr(stable.rfind('/') + 1));
}

TEST_F(PosixLayoutTest, SuffixModeParksActiveBehindTmpSuffix)
{
    const PosixLayout layout = Layout(1, true);
    const BlockId id = MakeBlock(9);
    const std::string stable = layout.GetBlockPath(id, false);
    const std::string active = layout.GetBlockPath(id, true);
    EXPECT_EQ(active, stable + ".tmp");
    // Both forms sit in the block's own shard directory.
    EXPECT_EQ(active.substr(0, active.rfind('/')), stable.substr(0, stable.rfind('/')));
}

TEST_F(PosixLayoutTest, ActiveFilesShareOneFlatDirectory)
{
    const PosixLayout layout = Layout(1, false);
    const BlockId first = BlocksInShard(1, 2, 1)[0];
    const BlockId second = BlocksInShard(1, 9, 1)[0];
    ASSERT_NE(PrefixShardOf(first, 1), PrefixShardOf(second, 1));
    MakeDirs(layout.GetAllShardPaths().back());  // the flat .active directory
    WriteFile(layout.GetBlockPath(first, true), "a");
    WriteFile(layout.GetBlockPath(second, true), "b");
    const std::string activeDir = root_.Path() + "/.active";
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

TEST_F(PosixLayoutTest, BlockPathNormalizesTrailingSlash)
{
    const BlockId id = MakeBlock(3);
    const PosixLayout slashed("posix-ut", {root_.Path() + "/"}, 1, false);
    EXPECT_EQ(slashed.GetBlockPath(id, false), Layout(1, false).GetBlockPath(id, false));
}

TEST_F(PosixLayoutTest, ShardNameIsTheFileNamePrefix)
{
    for (const std::size_t shardBytes :
         {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        const PosixLayout layout = Layout(shardBytes, false);
        const BlockId id = MakeBlock(shardBytes * 9);
        const std::string path = layout.GetBlockPath(id, false);
        const std::string rest = path.substr(root_.Path().size() + 1);
        const std::size_t slash = rest.find('/');
        const std::string shardName = rest.substr(0, slash);
        const std::string fileName = rest.substr(slash + 1);
        ASSERT_EQ(fileName.size(), std::size_t{32});
        EXPECT_EQ(shardName.size(), shardBytes);
        EXPECT_EQ(shardName, fileName.substr(0, shardBytes)) << shardBytes;
    }
}

TEST_F(PosixLayoutTest, BlocksSpreadEvenlyAcrossShards)
{
    const PosixLayout layout = Layout(2, false);  // 256 shards
    constexpr std::size_t kBlocks = 100000;
    std::vector<std::size_t> counts(std::size_t{1} << 8, 0);
    for (std::size_t i = 0; i < kBlocks; i++) {
        const std::string path = layout.GetBlockPath(MakeBlock(i), false);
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

TEST_F(PosixLayoutTest, GetAllShardPathsForms)
{
    const PosixLayout split = Layout(3, false);
    const auto splitPaths = split.GetAllShardPaths();
    ASSERT_EQ(splitPaths.size(), (std::size_t{1} << 12) + 1);  // shards plus .active
    EXPECT_EQ(splitPaths[5], root_.Path() + "/005");
    EXPECT_EQ(splitPaths.back(), root_.Path() + "/.active");

    const PosixLayout suffix = Layout(1, true);
    const auto suffixPaths = suffix.GetAllShardPaths();
    ASSERT_EQ(suffixPaths.size(), std::size_t{16});
    EXPECT_EQ(suffixPaths[15], root_.Path() + "/f");
    EXPECT_EQ(std::find(suffixPaths.begin(), suffixPaths.end(), root_.Path() + "/.active"),
              suffixPaths.end());  // no flat active directory in suffix mode
}

TEST_F(PosixLayoutTest, BlockPathRoutesAcrossRoots)
{
    const std::vector<std::string> roots{root_.Path(), root_.Path() + "/second"};
    const PosixLayout layout("posix-ut", roots, 1, false);
    std::vector<std::size_t> perRoot(roots.size(), 0);
    for (std::uint64_t seed = 0; seed < 64; ++seed) {
        const BlockId id = MakeBlock(seed);
        const std::string path = layout.GetBlockPath(id, false);
        const std::size_t root = static_cast<std::size_t>(id.bytes.front()) % roots.size();
        // The chosen root's normalized form is the path's prefix.
        const std::string expected = roots[root].back() == '/' ? roots[root] : roots[root] + "/";
        EXPECT_EQ(path.compare(0, expected.size(), expected), 0) << seed;
        perRoot[root]++;
    }
    EXPECT_GT(perRoot[0], std::size_t{0});
    EXPECT_GT(perRoot[1], std::size_t{0});
}

TEST_F(PosixLayoutTest, ProbeFilePathsFollowRootAndUniqueId)
{
    const PosixLayout layout("domain-7", {root_.Path(), root_.Path() + "/alias"}, 1, false);
    const auto probes = layout.GetProbeFilePaths();
    ASSERT_EQ(probes.size(), std::size_t{2});
    EXPECT_EQ(probes[0], root_.Path() + "/.probe_domain-7");
    EXPECT_EQ(probes[1], root_.Path() + "/alias/.probe_domain-7");
}

}  // namespace
}  // namespace UC::Store
