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
#include "posix_router.h"
#include <cerrno>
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
#include <unistd.h>
#include <vector>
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

std::int64_t NowNanos()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

using TempRoot = OdirectTempRoot;

void WriteFile(const std::string& path, const std::string& content)
{
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);
}

// A second path to the same storage: a symlinked root, mirroring one export
// mounted at multiple points.
class TempAlias {
public:
    explicit TempAlias(const std::string& target)
    {
        std::string pattern = ::testing::TempDir() + "ucm_backend_pool_alias_XXXXXX";
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        const std::int32_t fd = ::mkstemp(buffer.data());
        path_ = buffer.data();
        if (fd >= 0) { ::close(fd); }
        ::unlink(path_.c_str());
        EXPECT_EQ(::symlink(target.c_str(), path_.c_str()), 0);
    }
    ~TempAlias() { ::unlink(path_.c_str()); }
    TempAlias(const TempAlias&) = delete;
    TempAlias& operator=(const TempAlias&) = delete;
    const std::string& Path() const { return path_; }
    // Resolves to a regular file instead of a directory: path resolution below
    // the root now fails with ENOTDIR, an open error rather than a miss.
    void Break()
    {
        ::unlink(path_.c_str());
        WriteFile(path_, "not a directory");
    }

private:
    std::string path_;
};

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

// Entry count, "." and ".." included: an exact count catches residue.
std::size_t CountEntries(const std::string& path)
{
    ::DIR* dir = ::opendir(path.c_str());
    if (dir == nullptr) { return 0; }
    std::size_t entries = 0;
    while (::readdir(dir) != nullptr) { entries++; }
    ::closedir(dir);
    return entries;
}

class PosixRouterTest : public ::testing::Test {
protected:
    PosixRouter router_;
    TempRoot storage_;
    TempAlias alias_{storage_.Path()};
    PosixRouter::Ops ops_{router_.MakeOps()};

    void SetUp() override { RequireDirectRoot(); }

    std::vector<std::string> Roots() const { return {storage_.Path(), alias_.Path()}; }

    void SetUpPool(std::int64_t cooldownMillis = 30000, bool rootFailover = true)
    {
        ASSERT_TRUE(router_.Setup(BackendConfigOf(Roots(), cooldownMillis, rootFailover)).Success());
    }
};

TEST_F(PosixRouterTest, SetupRejectsInvalidArguments)
{
    const Status empty = router_.Setup(BackendConfigOf({}));
    EXPECT_EQ(empty, Status::InvalidParam());
    const Status blank = router_.Setup(BackendConfigOf({""}));
    EXPECT_EQ(blank, Status::InvalidParam());
    PosixConfig noShard = BackendConfigOf(Roots());
    noShard.shardBytes = 0;
    const Status none = router_.Setup(noShard);
    EXPECT_EQ(none, Status::InvalidParam());
    PosixConfig beyondShard = BackendConfigOf(Roots());
    beyondShard.shardBytes = 5;
    const Status beyond = router_.Setup(beyondShard);
    EXPECT_EQ(beyond, Status::InvalidParam());
    PosixConfig strayShard = BackendConfigOf(Roots());
    strayShard.shardBytes = 17;
    const Status geometry = router_.Setup(strayShard);
    EXPECT_EQ(geometry, Status::InvalidParam());
    PosixConfig hugeShard = BackendConfigOf(Roots());
    hugeShard.shardBytes = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1;
    const Status overflow = router_.Setup(hugeShard);
    EXPECT_EQ(overflow, Status::InvalidParam());
}

TEST_F(PosixRouterTest, SetupRejectsDifferentStorage)
{
    TempRoot other;
    const Status setup = router_.Setup(BackendConfigOf({storage_.Path(), other.Path()}));
    EXPECT_EQ(setup, Status::OsApiError());
}

TEST_F(PosixRouterTest, SetupRejectsPrestructuredForeignRoot)
{
    TempRoot other;
    PosixRouter bootstrap;  // a foreign storage already carrying the structure
    ASSERT_TRUE(bootstrap.Setup(BackendConfigOf({other.Path()})).Success());
    // The probe's name is random: carrying the structure vouches for nothing.
    const Status setup = router_.Setup(BackendConfigOf({storage_.Path(), other.Path()}));
    EXPECT_EQ(setup, Status::OsApiError());
}

TEST_F(PosixRouterTest, SetupRejectsMissingRoot)
{
    const Status setup = router_.Setup(BackendConfigOf({storage_.Path() + "/missing"}));
    EXPECT_EQ(setup, Status::OsApiError());
}

TEST_F(PosixRouterTest, SetupRejectsNonDirectoryRoot)
{
    TempAlias broken(storage_.Path());
    broken.Break();  // resolves to a regular file: path walks below it fail
    const Status setup = router_.Setup(BackendConfigOf({storage_.Path(), broken.Path()}));
    EXPECT_EQ(setup, Status::OsApiError());
}

TEST_F(PosixRouterTest, SetupFailsFastBeforeBootstrapping)
{
    // A rejected configuration must not leave shard directories behind.
    TempRoot foreign;
    const Status setup = router_.Setup(BackendConfigOf({storage_.Path(), foreign.Path()}));
    EXPECT_EQ(setup, Status::OsApiError());
    EXPECT_EQ(CountEntries(storage_.Path()), std::size_t{2});  // "." and ".."
    EXPECT_EQ(CountEntries(foreign.Path()), std::size_t{2});
}

TEST_F(PosixRouterTest, SetupRejectsNonDirectRoot)
{
    const std::string& nonDirect = NonDirectBase();
    if (nonDirect.empty()) { GTEST_SKIP() << "no writable non-direct-I/O directory available"; }
    std::string pattern = nonDirect + "/ucm_non_direct_XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char* const created = ::mkdtemp(buffer.data());
    ASSERT_NE(created, nullptr);
    const std::string root = created;
    const Status single = router_.Setup(BackendConfigOf({root}));
    EXPECT_EQ(single, Status::OsApiError());
    const Status asPeer = router_.Setup(BackendConfigOf({storage_.Path(), root}));
    EXPECT_EQ(asPeer, Status::OsApiError());
    ::rmdir(root.c_str());
}

TEST_F(PosixRouterTest, SetupWithSingleRootSucceeds)
{
    EXPECT_TRUE(router_.Setup(BackendConfigOf({storage_.Path()})).Success());
}

TEST_F(PosixRouterTest, SetupIsIdempotent)
{
    SetUpPool();
    const BlockId id = MakeBlock(1);
    WriteFile(LayoutPathOf(storage_.Path(), id, true), "x");
    ops_.stabilize(id);
    SetUpPool();  // re-setup: stop, join, restart
    EXPECT_TRUE(Exists(LayoutPathOf(storage_.Path(), id, false)));
}

TEST_F(PosixRouterTest, StabilizeConcludesBlocks)
{
    SetUpPool();
    const std::vector<BlockId> blocks{MakeBlock(1), MakeBlock(2), MakeBlock(3), MakeBlock(4)};
    for (const BlockId& id : blocks) { WriteFile(LayoutPathOf(storage_.Path(), id, true), "x"); }
    for (const BlockId& id : blocks) { ops_.stabilize(id); }
    for (const BlockId& id : blocks) {
        EXPECT_TRUE(Exists(LayoutPathOf(storage_.Path(), id, false)));
        EXPECT_FALSE(Exists(LayoutPathOf(storage_.Path(), id, true)));
    }
}

TEST_F(PosixRouterTest, TouchRefreshesStableBlocks)
{
    SetUpPool();
    const BlockId id = MakeBlock(5);
    WriteFile(LayoutPathOf(storage_.Path(), id, true), "x");
    ops_.stabilize(id);
    const std::string stable = LayoutPathOf(storage_.Path(), id, false);
    const std::int64_t before = NowNanos() - 100000000000LL;
    SetMtime(stable, before);
    ops_.touch(id);
    EXPECT_GT(StatMtime(stable), before);
}

TEST_F(PosixRouterTest, RemoveDeletesStableBlocksIdempotently)
{
    SetUpPool();
    const std::vector<BlockId> blocks{MakeBlock(1), MakeBlock(2), MakeBlock(3)};
    for (const BlockId& id : blocks) {
        WriteFile(LayoutPathOf(storage_.Path(), id, true), "x");
        ops_.stabilize(id);
    }
    for (const BlockId& id : blocks) { ops_.remove(id, false); }
    for (const BlockId& id : blocks) { ops_.remove(id, false); }  // idempotent
    for (const BlockId& id : blocks) {
        EXPECT_FALSE(Exists(LayoutPathOf(storage_.Path(), id, false)));
    }
}

TEST_F(PosixRouterTest, RemoveProtectsActiveBlocks)
{
    SetUpPool();
    const BlockId id = MakeBlock(6);
    WriteFile(LayoutPathOf(storage_.Path(), id, true), "x");
    ops_.remove(id, false);
    EXPECT_TRUE(Exists(LayoutPathOf(storage_.Path(), id, true)));
}

}  // namespace
}  // namespace UC::Store
