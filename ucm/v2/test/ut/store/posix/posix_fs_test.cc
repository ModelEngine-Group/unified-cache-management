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
#include "posix_fs.h"
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "posix_layout.h"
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

// A second path to the same storage: a symlinked root, mirroring one
// export mounted at multiple points.
class TempAlias {
public:
    explicit TempAlias(const std::string& target)
    {
        std::string pattern = ::testing::TempDir() + "ucm_fs_alias_XXXXXX";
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

private:
    std::string path_;
};

void WriteFile(const std::string& path)
{
    const std::int32_t fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, "x", 1), 1);
    ::close(fd);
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

class PosixFsTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        fs_ = MakeFs({root_.Path()});
    }

    /* Writes one block's file straight into the tree, bypassing the ops. */
    void WriteAt(bool active, const BlockId& key)
    {
        WriteFile(LayoutPathOf(root_.Path(), key, active));
    }

    bool FilePresent(const std::string& path)
    {
        struct ::stat st{};
        return ::stat(path.c_str(), &st) == 0;
    }

    TempRoot root_;
    std::unique_ptr<PosixFs> fs_;
};

TEST_F(PosixFsTest, BootstrapAcceptsAliasedRoots)
{
    // Two paths to the same storage verify through the probe: aliasing one
    // export at several mount points is the supported multi-root shape.
    TempAlias alias(root_.Path());
    const auto fs = MakeFs({root_.Path(), alias.Path()});
    EXPECT_EQ(fs->Bootstrap(), Status::Ok());
}

TEST_F(PosixFsTest, BootstrapIsIdempotentAndKeepsPublishedBlocks)
{
    ASSERT_EQ(fs_->Bootstrap(), Status::Ok());
    const BlockId id = MakeBlock(1);
    WriteAt(true, id);
    fs_->Stabilize(id);
    ASSERT_TRUE(fs_->Exists(id));
    EXPECT_EQ(fs_->Bootstrap(), Status::Ok());  // re-bootstrap changes nothing
    EXPECT_TRUE(fs_->Exists(id));
}

TEST_F(PosixFsTest, BootstrapRejectsDivergentRoots)
{
    // Roots must be one storage seen twice: a probe written through the
    // first root must read back through every other.
    TempRoot other;
    const auto fs = MakeFs({root_.Path(), other.Path()});
    EXPECT_EQ(fs->Bootstrap(), Status::OsApiError());
    // The probe runs before any shard is raised: both roots stay empty.
    EXPECT_EQ(CountEntries(root_.Path()), std::size_t{2});
    EXPECT_EQ(CountEntries(other.Path()), std::size_t{2});
}

TEST_F(PosixFsTest, BootstrapRejectsMissingRoot)
{
    const auto fs = MakeFs({root_.Path() + "/missing"});
    EXPECT_EQ(fs->Bootstrap(), Status::OsApiError());
}

TEST_F(PosixFsTest, BootstrapRejectsNonDirectoryRoot)
{
    const std::string plain = root_.Path() + "/plain";
    WriteFile(plain);
    const auto fs = MakeFs({plain});
    EXPECT_EQ(fs->Bootstrap(), Status::OsApiError());
}

TEST_F(PosixFsTest, BootstrapRejectsNonDirectIoRoot)
{
    // The probe write carries O_DIRECT whenever the ops will: a root that
    // cannot take one is rejected at bootstrap, not mid-dump.
    const std::string& nonDirect = NonDirectBase();
    if (nonDirect.empty()) { GTEST_SKIP() << "no writable non-direct-I/O directory available"; }
    std::string pattern = nonDirect + "/ucm_non_direct_XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char* const created = ::mkdtemp(buffer.data());
    ASSERT_NE(created, nullptr);
    const std::string root = created;
    const auto fs = MakeFs({root});
    EXPECT_EQ(fs->Bootstrap(), Status::OsApiError());
    ::rmdir(root.c_str());
}

TEST_F(PosixFsTest, StabilizeMovesActiveToStable)
{
    ASSERT_EQ(fs_->Bootstrap(), Status::Ok());
    const std::vector<BlockId> blocks{MakeBlock(1), MakeBlock(2), MakeBlock(3), MakeBlock(4)};
    for (const BlockId& id : blocks) { WriteAt(true, id); }
    for (const BlockId& id : blocks) { fs_->Stabilize(id); }
    for (const BlockId& id : blocks) {
        EXPECT_TRUE(fs_->Exists(id));
        EXPECT_FALSE(FilePresent(LayoutPathOf(root_.Path(), id, true)));
    }
}

TEST_F(PosixFsTest, StabilizeSuffixModeStripsTheTmpSuffix)
{
    const PosixFs suffixFs("suffix-ut", {root_.Path()}, 1, true, false);
    ASSERT_EQ(suffixFs.Bootstrap(), Status::Ok());
    const BlockId id = MakeBlock(11);
    const PosixLayout twin("suffix-ut", {root_.Path()}, 1, true);
    const std::string active = twin.GetBlockPath(id, true);
    WriteFile(active);
    suffixFs.Stabilize(id);
    EXPECT_TRUE(suffixFs.Exists(id));
    EXPECT_FALSE(FilePresent(active));
}

TEST_F(PosixFsTest, RemoveIsIdempotent)
{
    ASSERT_EQ(fs_->Bootstrap(), Status::Ok());
    const std::vector<BlockId> blocks{MakeBlock(1), MakeBlock(2), MakeBlock(3)};
    for (const BlockId& id : blocks) { WriteAt(false, id); }
    for (const BlockId& id : blocks) { fs_->Remove(id, false); }
    for (const BlockId& id : blocks) { fs_->Remove(id, false); }  // a miss stays silent
    for (const BlockId& id : blocks) { EXPECT_FALSE(fs_->Exists(id)); }
}

TEST_F(PosixFsTest, RemoveTargetsTheChosenForm)
{
    ASSERT_EQ(fs_->Bootstrap(), Status::Ok());
    const BlockId id = MakeBlock(6);
    WriteAt(true, id);
    WriteAt(false, id);
    fs_->Remove(id, false);  // the stable form goes...
    EXPECT_FALSE(fs_->Exists(id));
    EXPECT_TRUE(FilePresent(LayoutPathOf(root_.Path(), id, true)));  // ...the active survives
    fs_->Remove(id, true);
    EXPECT_FALSE(FilePresent(LayoutPathOf(root_.Path(), id, true)));
}

}  // namespace
}  // namespace UC::Store
