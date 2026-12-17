/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <chrono>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <sys/stat.h>
#include <thread>
#include <utime.h>
#include "detail/path_base.h"
#include "detail/types_helper.h"
#include "posix/cc/posix_file.h"
#include "posix/cc/space_manager.h"
#include "type/random_block_id.h"

class UCPosixSpaceManagerTest : public UC::Test::Detail::PathBase {};

TEST(RandomBlockIdTest, GeneratesDistinctIds)
{
    EXPECT_NE(UC::Detail::RandomBlockId(), UC::Detail::RandomBlockId());
}

TEST_F(UCPosixSpaceManagerTest, SetStorageBackends)
{
    using namespace UC::PosixStore;
    {
        SpaceManager spaceMgr;
        auto invalidPath = this->Path() + "invalid";
        Config config;
        config.storageBackends.push_back(std::move(invalidPath));
        auto s = spaceMgr.Setup(config);
        ASSERT_EQ(s, UC::Status::OsApiError());
    }
    {
        SpaceManager spaceMgr;
        auto validPath = this->Path();
        auto invalidPath = this->Path() + "invalid";
        Config config;
        config.storageBackends.push_back(std::move(validPath));
        config.storageBackends.push_back(std::move(invalidPath));
        auto s = spaceMgr.Setup(config);
        ASSERT_EQ(s, UC::Status::NotFound());
    }
    {
        SpaceManager spaceMgr;
        Config config;
        config.storageBackends.push_back(this->Path());
        config.storageBackends.push_back(this->Path());
        auto s = spaceMgr.Setup(config);
        ASSERT_EQ(s, UC::Status::OK());
    }
}

TEST_F(UCPosixSpaceManagerTest, DataFilePath)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends.push_back(this->Path());
    auto s = spaceMgr.Setup(config);
    ASSERT_EQ(s, UC::Status::OK());
    auto blockId = UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ab");
    auto activated = spaceMgr.GetLayout()->ActivatedFilePath(Path(), blockId);
    ASSERT_EQ(activated, fmt::format("{}data/{:02x}.tmp", this->Path(), fmt::join(blockId, "")));
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::NotFound());
    ASSERT_EQ(PosixFile{activated}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::OK());
    ASSERT_EQ(spaceMgr.Lookup(&blockId, 1).Value(), std::vector<uint8_t>{false});
    ASSERT_EQ(spaceMgr.GetLayout()->CommitFile(Path(), blockId, true), UC::Status::OK());
    ASSERT_EQ(spaceMgr.Lookup(&blockId, 1).Value(), std::vector<uint8_t>{true});
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::NotFound());
    auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), blockId);
    ASSERT_EQ(archived, fmt::format("{}data/{:02x}", this->Path(), fmt::join(blockId, "")));
    ASSERT_EQ(PosixFile{archived}.Access(PosixFile::AccessMode::EXIST), UC::Status::OK());
}

TEST_F(UCPosixSpaceManagerTest, ShardFilePath)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 2;
    config.storageBackends.push_back(this->Path());
    auto s = spaceMgr.Setup(config);
    ASSERT_EQ(s, UC::Status::OK());
    auto blockId = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    const auto& file = fmt::format("{:02x}", fmt::join(blockId, ""));
    const auto& shard = file.substr(0, config.dataDirShardBytes);
    auto activated = spaceMgr.GetLayout()->ActivatedFilePath(Path(), blockId);
    ASSERT_EQ(activated, fmt::format("{}{}/{}.tmp", this->Path(), shard, file));
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::NotFound());
    ASSERT_EQ(PosixFile{activated}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::OK());
    ASSERT_EQ(spaceMgr.Lookup(&blockId, 1).Value(), std::vector<uint8_t>{false});
    ASSERT_EQ(spaceMgr.GetLayout()->CommitFile(Path(), blockId, true), UC::Status::OK());
    ASSERT_EQ(spaceMgr.Lookup(&blockId, 1).Value(), std::vector<uint8_t>{true});
    ASSERT_EQ(PosixFile{activated}.Access(PosixFile::AccessMode::EXIST), UC::Status::NotFound());
    auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), blockId);
    ASSERT_EQ(archived, fmt::format("{}{}/{}", this->Path(), shard, file));
    ASSERT_EQ(PosixFile{archived}.Access(PosixFile::AccessMode::EXIST), UC::Status::OK());
}

TEST_F(UCPosixSpaceManagerTest, ShardScansIgnoreSharedFilesystemProbe)
{
    using namespace UC::PosixStore;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends.push_back(Path());
    SpaceLayout layout;
    ASSERT_TRUE(layout.Setup(config).Success());
    ASSERT_TRUE(layout.InitBackend(Path(), true).Success());
    const auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    const auto probe = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    const auto blockFile = layout.ArchivedFilePath(Path(), block);
    const auto probeFile = layout.ArchivedFilePath(Path(), probe) + SHARED_FS_PROBE_EXTENSION;
    for (const auto& file : {blockFile, probeFile}) {
        ASSERT_EQ(PosixFile{file}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    }

    EXPECT_EQ(layout.CountFilesInShard(Path(), "data"), 1U);
    const auto oldest = layout.GetOldestFiles(Path(), "data", 1.0, 10);
    ASSERT_EQ(oldest.size(), 1U);
    EXPECT_EQ(oldest.front().blockId, block);
    const auto candidates = layout.GetColdestCandidates(Path(), "data", 1.0, 10);
    ASSERT_EQ(candidates.size(), 1U);
    EXPECT_EQ(candidates.front().blockId, block);
}

TEST_F(UCPosixSpaceManagerTest, SharedQuarantineSurvivesReopenAndRejectsOldRepair)
{
    using namespace UC::PosixStore;
    Config config;
    config.dataDirShardBytes = 0;
    config.sharedQuarantine = true;
    config.storageBackends.push_back(Path());
    SpaceLayout writer;
    ASSERT_TRUE(writer.Setup(config).Success());
    ASSERT_TRUE(writer.InitBackend(Path(), true).Success());

    const auto key = UC::Detail::RandomBlockId();
    const auto archive = writer.ArchivedFilePath(Path(), key);
    constexpr auto create = PosixFile::OpenFlag::CREATE | PosixFile::OpenFlag::READ_WRITE;
    ASSERT_TRUE(PosixFile{archive}.Open(create).Success());
    ASSERT_TRUE(PosixFile{writer.StagedFilePath(Path(), key, 11)}.Open(create).Success());
    ASSERT_TRUE(writer.QuarantineBlock(Path(), key, 37).Success());
    EXPECT_FALSE(writer.FinishStagedFile(Path(), key, 11, true, 0).Success());
    ASSERT_TRUE(writer.FinishStagedFile(Path(), key, 11, false).Success());

    SpaceLayout reopened;
    ASSERT_TRUE(reopened.Setup(config).Success());
    const auto hidden = reopened.GetReadView(Path(), key);
    EXPECT_FALSE(hidden.available);
    EXPECT_NE(hidden.cacheKey, key);
    EXPECT_EQ(reopened.CountFilesInShard(Path(), "data"), 1U);

    constexpr char value = 'R';
    {
        PosixFile staged{writer.StagedFilePath(Path(), key, 12)};
        ASSERT_TRUE(staged.Open(create).Success());
        ASSERT_TRUE(staged.Write(&value, sizeof(value), 0).Success());
    }
    ASSERT_TRUE(writer.FinishStagedFile(Path(), key, 12, true, 37).Success());
    const auto restored = reopened.GetReadView(Path(), key);
    EXPECT_TRUE(restored.available);
    EXPECT_EQ(restored.cacheKey, hidden.cacheKey);
    PosixFile file{archive};
    ASSERT_TRUE(file.Open(PosixFile::OpenFlag::READ_ONLY).Success());
    char read = 0;
    ASSERT_TRUE(file.Read(&read, sizeof(read), 0).Success());
    EXPECT_EQ(read, value);
}

TEST_F(UCPosixSpaceManagerTest, Lookup)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 0;
    config.lookupConcurrency = 2;
    config.storageBackends.push_back(Path());
    ASSERT_TRUE(spaceMgr.Setup(config).Success());
    std::vector<UC::Detail::BlockId> blocks(3);
    std::for_each(blocks.begin(), blocks.end(), [](auto& block) {
        block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    });
    {
        auto foundIdx = spaceMgr.LookupOnPrefix(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(foundIdx, -1);
        auto ReverseIdx = spaceMgr.LookupOnReverse(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(ReverseIdx, -1);
        auto founds = spaceMgr.Lookup(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(founds.size(), blocks.size());
        std::for_each(founds.begin(), founds.end(), [](auto found) { ASSERT_FALSE(found); });
    }
    std::for_each(blocks.begin(), blocks.end(), [&](const auto& block) {
        auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), block);
        ASSERT_EQ(PosixFile{archived}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    });
    {
        auto foundIdx = spaceMgr.LookupOnPrefix(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(foundIdx, 2);
        auto ReverseIdx = spaceMgr.LookupOnReverse(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(ReverseIdx, 2);
        auto founds = spaceMgr.Lookup(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(founds.size(), blocks.size());
        std::for_each(founds.begin(), founds.end(), [](auto found) { ASSERT_TRUE(found); });
    }
    auto pos = blocks.begin();
    std::advance(pos, 2);
    blocks.insert(pos, UC::Test::Detail::TypesHelper::MakeBlockIdRandomly());
    {
        auto foundIdx = spaceMgr.LookupOnPrefix(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(foundIdx, 1);
        auto ReverseIdx = spaceMgr.LookupOnReverse(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(ReverseIdx, 3);
        auto founds = spaceMgr.Lookup(blocks.data(), blocks.size()).Value();
        ASSERT_EQ(founds.size(), blocks.size());
        std::vector<uint8_t> expected{true, true, false, true};
        ASSERT_TRUE(founds == expected);
    }
}

TEST_F(UCPosixSpaceManagerTest, PrimaryBackendFailsWhenUnhealthy)
{
    using namespace UC::PosixStore;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends = {Path(), Path() + "./"};
    SpaceLayout layout;
    ASSERT_TRUE(layout.Setup(config).Success());
    BackendManager backendMgr;
    ASSERT_TRUE(backendMgr.Setup(config, &layout).Success());
    const auto& backends = backendMgr.Backends();

    // Pick a block whose primary is the second backend, then trip that backend.
    auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    while (backendMgr.GetBackendForBlock(block).Value() != backends[1]) {
        block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    }
    auto attempt = backendMgr.PrimaryBackend(block);
    ASSERT_TRUE(attempt.HasValue());
    ASSERT_EQ(attempt.Value().index, 1);
    for (size_t i = 0; i < config.backendHealth.passiveFailureThreshold; ++i) {
        backendMgr.RecordResult(attempt.Value(), UC::Status::Error());
    }
    // Load can move to the other backend, but dump does not.
    EXPECT_EQ(backendMgr.GetBackendForBlock(block).Value(), backends[0]);
    attempt = backendMgr.PrimaryBackend(block);
    ASSERT_FALSE(attempt.HasValue());
    EXPECT_EQ(attempt.Error(), UC::Status::StoreUnhealthy());
}

TEST_F(UCPosixSpaceManagerTest, LookupBypassBlocksLookupsWithoutMutatingLocalHealth)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends.push_back(Path());
    ASSERT_TRUE(spaceMgr.Setup(config).Success());

    auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), block);
    ASSERT_EQ(PosixFile{archived}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());

    ASSERT_EQ(spaceMgr.LookupOnPrefix(&block, 1).Value(), 0);
    ASSERT_EQ(spaceMgr.LookupOnReverse(&block, 1).Value(), 0);
    ASSERT_EQ(spaceMgr.Lookup(&block, 1).Value(), (std::vector<uint8_t>{true}));

    auto* backendMgr = spaceMgr.GetBackendManager();
    backendMgr->SetLookupEnabled(false);
    EXPECT_EQ(backendMgr->CheckHealth(), UC::Status::OK());
    EXPECT_FALSE(backendMgr->LookupEnabled());
    EXPECT_EQ(spaceMgr.LookupOnPrefix(&block, 1).Value(), -1);
    EXPECT_EQ(spaceMgr.LookupOnReverse(&block, 1).Value(), -1);
    EXPECT_EQ(spaceMgr.Lookup(&block, 1).Value(), (std::vector<uint8_t>{false}));

    backendMgr->SetLookupEnabled(true);
    EXPECT_EQ(backendMgr->CheckHealth(), UC::Status::OK());
    EXPECT_TRUE(backendMgr->LookupEnabled());
    EXPECT_EQ(spaceMgr.LookupOnPrefix(&block, 1).Value(), 0);
    EXPECT_EQ(spaceMgr.LookupOnReverse(&block, 1).Value(), 0);
    EXPECT_EQ(spaceMgr.Lookup(&block, 1).Value(), (std::vector<uint8_t>{true}));
}

TEST_F(UCPosixSpaceManagerTest, SelectNextBackendFallsBackOnceToPrimaryWhenAllUnhealthy)
{
    using namespace UC::PosixStore;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends = {Path(), Path() + "./"};
    SpaceLayout layout;
    ASSERT_TRUE(layout.Setup(config).Success());
    BackendManager backendMgr;
    ASSERT_TRUE(backendMgr.Setup(config, &layout).Success());
    const auto& backends = backendMgr.Backends();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    while (backendMgr.GetBackendForBlock(block).Value() != backends[1]) {
        block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    }

    // Trip primary backend (index 1); backend 0 remains healthy.
    auto primary = backendMgr.PrimaryBackend(block);
    ASSERT_TRUE(primary.HasValue());
    ASSERT_EQ(primary.Value().index, 1);
    for (size_t i = 0; i < config.backendHealth.passiveFailureThreshold; ++i) {
        backendMgr.RecordResult(primary.Value(), UC::Status::Error());
    }
    std::vector<std::string> attempted;
    auto selected = backendMgr.SelectNextBackend(block, attempted, /*fallbackToPrimary=*/true);
    ASSERT_TRUE(selected.HasValue());
    EXPECT_EQ(selected.Value().index, 0);

    // Trip the remaining healthy backend (index 0) so none is healthy.
    for (size_t i = 0; i < config.backendHealth.passiveFailureThreshold; ++i) {
        backendMgr.RecordResult(selected.Value(), UC::Status::Error());
    }
    EXPECT_EQ(backendMgr.CheckHealth(), UC::Status::StoreUnhealthy());

    // Without fallback (Lookup/GC), SelectNextBackend fails fast.
    attempted.clear();
    EXPECT_EQ(backendMgr.SelectNextBackend(block, attempted).Error(), UC::Status::StoreUnhealthy());
    EXPECT_TRUE(attempted.empty());

    // With fallback (Load), SelectNextBackend tries primary once, then stops.
    auto fallback = backendMgr.SelectNextBackend(block, attempted, /*fallbackToPrimary=*/true);
    ASSERT_TRUE(fallback.HasValue());
    EXPECT_EQ(fallback.Value().index, 1);
    ASSERT_EQ(attempted.size(), 1);
    EXPECT_EQ(attempted[0], backends[1]);
    EXPECT_EQ(backendMgr.SelectNextBackend(block, attempted, /*fallbackToPrimary=*/true).Error(),
              UC::Status::StoreUnhealthy());
}

TEST_F(UCPosixSpaceManagerTest, ShouldRetryRetriesNotFoundWithoutRecordingFailure)
{
    using namespace UC::PosixStore;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends = {Path(), Path() + "./"};
    config.backendHealth.passiveFailureThreshold = 2;
    SpaceLayout layout;
    ASSERT_TRUE(layout.Setup(config).Success());
    BackendManager backendMgr;
    ASSERT_TRUE(backendMgr.Setup(config, &layout).Success());

    auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    auto primary = backendMgr.PrimaryBackend(block);
    ASSERT_TRUE(primary.HasValue());

    for (size_t i = 0; i < config.backendHealth.passiveFailureThreshold + 2; ++i) {
        EXPECT_TRUE(backendMgr.ShouldRetry(primary.Value(), UC::Status::NotFound()));
    }
    EXPECT_TRUE(backendMgr.PrimaryBackend(block).HasValue());

    for (size_t i = 0; i < config.backendHealth.passiveFailureThreshold + 2; ++i) {
        EXPECT_FALSE(backendMgr.ShouldRetry(primary.Value(), UC::Status::NoSpace()));
    }
    EXPECT_TRUE(backendMgr.PrimaryBackend(block).HasValue());
}

TEST_F(UCPosixSpaceManagerTest, PrefetchTouchesFileThroughBatchPool)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 0;
    config.storageBackends.push_back(Path());
    ASSERT_TRUE(spaceMgr.Setup(config).Success());
    auto block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), block);
    ASSERT_EQ(PosixFile{archived}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    constexpr time_t kOldTime = 1000;
    struct utimbuf old{kOldTime, kOldTime};
    ASSERT_EQ(utime(archived.c_str(), &old), 0);

    spaceMgr.Prefetch(&block, 1);
    time_t mtime = kOldTime;
    for (size_t i = 0; i < 200 && mtime == kOldTime; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        struct stat st{};
        ASSERT_EQ(stat(archived.c_str(), &st), 0);
        mtime = st.st_mtime;
    }
    EXPECT_GT(mtime, kOldTime);
}

TEST_F(UCPosixSpaceManagerTest, LookupParallelPreservesOrder)
{
    using namespace UC::PosixStore;
    SpaceManager spaceMgr;
    Config config;
    config.dataDirShardBytes = 0;
    config.lookupConcurrency = 3;
    config.storageBackends.push_back(Path());
    ASSERT_TRUE(spaceMgr.Setup(config).Success());

    constexpr size_t numBlocks = 8;
    std::vector<UC::Detail::BlockId> blocks(numBlocks);
    std::for_each(blocks.begin(), blocks.end(), [](auto& block) {
        block = UC::Test::Detail::TypesHelper::MakeBlockIdRandomly();
    });

    const std::vector<uint8_t> expected{true, false, true, false, false, true, false, true};
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (!expected[i]) { continue; }
        auto archived = spaceMgr.GetLayout()->ArchivedFilePath(Path(), blocks[i]);
        ASSERT_EQ(PosixFile{archived}.Open(PosixFile::OpenFlag::CREATE), UC::Status::OK());
    }

    auto founds = spaceMgr.Lookup(blocks.data(), blocks.size());
    ASSERT_TRUE(founds.HasValue());
    ASSERT_EQ(founds.Value(), expected);
}
