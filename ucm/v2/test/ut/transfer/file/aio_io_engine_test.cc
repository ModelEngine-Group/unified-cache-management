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
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include "file/io/io_engine.h"
#include "file/io/io_engine_registry.h"
#include "status/status.h"

namespace UC::Transfer {
namespace {

constexpr std::size_t kBlockSize = 4096;
constexpr std::size_t kIoDepth = 4;

std::vector<std::uint8_t> MakePattern(std::size_t size, std::uint8_t seed)
{
    std::vector<std::uint8_t> bytes(size);
    for (std::size_t i = 0; i < size; ++i) { bytes[i] = static_cast<std::uint8_t>(seed + i); }
    return bytes;
}

int WriteAt(int fd, const void* data, std::size_t size, std::size_t offset)
{
    const char* const cursor = static_cast<const char*>(data);
    std::size_t done = 0;
    while (done < size) {
        const ssize_t moved =
            ::pwrite(fd, cursor + done, size - done, static_cast<off_t>(offset + done));
        if (moved <= 0) { return -1; }
        done += static_cast<std::size_t>(moved);
    }
    return 0;
}

int ReadAt(int fd, void* data, std::size_t size, std::size_t offset)
{
    char* const cursor = static_cast<char*>(data);
    std::size_t done = 0;
    while (done < size) {
        const ssize_t moved =
            ::pread(fd, cursor + done, size - done, static_cast<off_t>(offset + done));
        if (moved <= 0) { return -1; }
        done += static_cast<std::size_t>(moved);
    }
    return 0;
}

std::vector<std::pair<std::size_t, Status>> DrainEngine(IoEngine& engine, std::size_t expectedCount)
{
    std::vector<std::pair<std::size_t, Status>> collected;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (collected.size() < expectedCount && std::chrono::steady_clock::now() < deadline) {
        auto finished = engine.GetFinished();
        if (finished.HasValue()) {
            collected.insert(collected.end(), finished.Value().begin(), finished.Value().end());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return collected;
}

IoEngine::IoJob MakeIoJob(std::vector<int32_t> fileHandles, std::vector<std::size_t> offsets,
                          std::vector<std::size_t> lengths, std::vector<void*> addresses)
{
    IoEngine::IoJob job;
    job.fileHandles = std::move(fileHandles);
    job.offsets = std::move(offsets);
    job.lengths = std::move(lengths);
    job.addresses = std::move(addresses);
    return job;
}

class TempFile {
public:
    TempFile()
    {
        path_ = ::testing::TempDir() + "ucm_aio_io_engine_test_XXXXXX";
        path_.push_back('\0');
        fd_ = ::mkstemp(path_.data());
    }
    ~TempFile()
    {
        if (fd_ >= 0) {
            ::close(fd_);
            ::remove(path_.c_str());
        }
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    int Fd() const { return fd_; }

private:
    std::string path_;
    int fd_ = -1;
};

class AioIoEngineTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
        ASSERT_TRUE(created.HasValue()) << created.Error().ToString();
        engine_.reset(*created);
        const IoEngine::InitParam param{kIoDepth};
        ASSERT_TRUE(engine_->Setup(param).Success());
    }

    void TearDown() override { engine_.reset(); }

    std::vector<std::pair<std::size_t, Status>> DrainFinished(std::size_t expectedCount)
    {
        return DrainEngine(*engine_, expectedCount);
    }

    std::unique_ptr<IoEngine> engine_;
};

TEST(AioIoEngineSetupTest, SetupRejectsZeroIoDepth)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    const IoEngine::InitParam param{0};
    EXPECT_EQ(engine->Setup(param), Status::InvalidParam());
}

TEST_F(AioIoEngineTest, MalformedJobsAreRejectedWithoutOccupyingTheJobId)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    std::vector<std::uint8_t> buffer(kBlockSize);

    EXPECT_EQ(engine_->SubmitReadV(1, IoEngine::IoJob{}), Status::InvalidParam());
    EXPECT_EQ(engine_->SubmitReadV(
                  1, MakeIoJob({file.Fd(), file.Fd()}, {0, 0}, {kBlockSize}, {buffer.data()})),
              Status::InvalidParam());
    EXPECT_EQ(engine_->SubmitReadV(1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {nullptr})),
              Status::InvalidParam());
    EXPECT_EQ(engine_->SubmitReadV(1, MakeIoJob({file.Fd()}, {0}, {0}, {buffer.data()})),
              Status::InvalidParam());

    EXPECT_TRUE(engine_->SubmitWriteV(1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(1), Status::Ok());
}

TEST_F(AioIoEngineTest, DuplicateJobIdIsRejectedWhileInFlightAndReusableAfterConsumption)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x10);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    std::vector<std::uint8_t> buffer(kBlockSize);
    EXPECT_TRUE(engine_->SubmitReadV(7, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine_->SubmitReadV(7, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()})),
              Status::DuplicateKey());

    EXPECT_EQ(engine_->Wait(7), Status::Ok());
    EXPECT_EQ(std::memcmp(buffer.data(), pattern.data(), pattern.size()), 0);

    EXPECT_TRUE(engine_->SubmitReadV(7, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(7), Status::Ok());
}

TEST_F(AioIoEngineTest, ReadRoundTripAcrossSegments)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto first = MakePattern(kBlockSize, 0x00);
    const auto second = MakePattern(kBlockSize / 2, 0x40);
    const auto third = MakePattern(kBlockSize, 0x80);
    ASSERT_EQ(WriteAt(file.Fd(), first.data(), first.size(), 0), 0);
    ASSERT_EQ(WriteAt(file.Fd(), second.data(), second.size(), kBlockSize), 0);
    ASSERT_EQ(WriteAt(file.Fd(), third.data(), third.size(), kBlockSize + kBlockSize / 2), 0);

    std::vector<std::uint8_t> bufferFirst(kBlockSize);
    std::vector<std::uint8_t> bufferSecond(kBlockSize / 2);
    std::vector<std::uint8_t> bufferThird(kBlockSize);
    EXPECT_TRUE(engine_
                    ->SubmitReadV(
                        1, MakeIoJob({file.Fd(), file.Fd(), file.Fd()},
                                     {0, kBlockSize, kBlockSize + kBlockSize / 2},
                                     {kBlockSize, kBlockSize / 2, kBlockSize},
                                     {bufferFirst.data(), bufferSecond.data(), bufferThird.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(1), Status::Ok());
    EXPECT_EQ(std::memcmp(bufferFirst.data(), first.data(), first.size()), 0);
    EXPECT_EQ(std::memcmp(bufferSecond.data(), second.data(), second.size()), 0);
    EXPECT_EQ(std::memcmp(bufferThird.data(), third.data(), third.size()), 0);
}

TEST_F(AioIoEngineTest, WriteRoundTripAcrossSegments)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    auto first = MakePattern(kBlockSize, 0x11);
    auto second = MakePattern(kBlockSize, 0x22);
    auto third = MakePattern(kBlockSize / 4, 0x33);

    EXPECT_TRUE(engine_
                    ->SubmitWriteV(3, MakeIoJob({file.Fd(), file.Fd(), file.Fd()},
                                                {kBlockSize, 0, 2 * kBlockSize},
                                                {kBlockSize, kBlockSize, kBlockSize / 4},
                                                {first.data(), second.data(), third.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(3), Status::Ok());

    std::vector<std::uint8_t> check(2 * kBlockSize + kBlockSize / 4);
    ASSERT_EQ(ReadAt(file.Fd(), check.data(), check.size(), 0), 0);
    EXPECT_EQ(std::memcmp(check.data(), second.data(), kBlockSize), 0);
    EXPECT_EQ(std::memcmp(check.data() + kBlockSize, first.data(), kBlockSize), 0);
    EXPECT_EQ(std::memcmp(check.data() + 2 * kBlockSize, third.data(), kBlockSize / 4), 0);
}

TEST_F(AioIoEngineTest, JobWithMoreSegmentsThanIoDepthCompletesViaThePendingQueue)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    constexpr std::size_t kSegmentCount = 32; /* exceeds the fixture's io depth of 4 */
    std::array<std::vector<std::uint8_t>, kSegmentCount> patterns;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        patterns[segment] = MakePattern(kBlockSize, static_cast<std::uint8_t>(0xb0 + segment));
    }
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kBlockSize);
        lengths.push_back(kBlockSize);
        addresses.push_back(patterns[segment].data());
    }

    ASSERT_TRUE(engine_->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    EXPECT_EQ(engine_->Wait(1), Status::Ok());

    std::vector<std::uint8_t> check(kSegmentCount * kBlockSize);
    ASSERT_EQ(ReadAt(file.Fd(), check.data(), check.size(), 0), 0);
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        EXPECT_EQ(
            std::memcmp(check.data() + segment * kBlockSize, patterns[segment].data(), kBlockSize),
            0);
    }
}

TEST_F(AioIoEngineTest, GetFinishedReportsEachCompletionExactlyOnce)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x55);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    constexpr std::size_t kJobCount = 8;
    std::vector<std::uint8_t> buffer(kBlockSize);
    for (std::size_t id = 1; id <= kJobCount; ++id) {
        EXPECT_TRUE(
            engine_->SubmitReadV(id, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                .Success());
    }

    const auto collected = DrainFinished(kJobCount);
    ASSERT_EQ(collected.size(), kJobCount);
    for (std::size_t id = 1; id <= kJobCount; ++id) {
        const auto found = std::find_if(
            collected.begin(), collected.end(),
            [id](const std::pair<std::size_t, Status>& entry) { return entry.first == id; });
        ASSERT_TRUE(found != collected.end());
        EXPECT_EQ(found->second, Status::Ok());
    }

    auto again = engine_->GetFinished();
    ASSERT_TRUE(again.HasValue());
    EXPECT_TRUE(again.Value().empty());

    EXPECT_TRUE(
        engine_
            ->SubmitReadV(kJobCount + 1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
            .Success());
    EXPECT_EQ(engine_->Wait(kJobCount + 1), Status::Ok());
    auto drained = engine_->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

TEST_F(AioIoEngineTest, WaitOnlyUsageKeepsExactlyOnceAcrossIdReuse)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x99);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    constexpr std::size_t kJobCount = 8;
    std::vector<std::uint8_t> buffer(kBlockSize);
    for (std::size_t id = 1; id <= kJobCount; ++id) {
        ASSERT_TRUE(
            engine_->SubmitReadV(id, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                .Success());
        EXPECT_EQ(engine_->Wait(id), Status::Ok());
    }

    auto stale = engine_->GetFinished();
    ASSERT_TRUE(stale.HasValue());
    EXPECT_TRUE(stale.Value().empty());

    for (std::size_t id = 1; id <= kJobCount; ++id) {
        ASSERT_TRUE(
            engine_->SubmitReadV(id, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                .Success());
    }
    const auto collected = DrainFinished(kJobCount);
    ASSERT_EQ(collected.size(), kJobCount);
    for (std::size_t id = 1; id <= kJobCount; ++id) {
        const auto found = std::find_if(
            collected.begin(), collected.end(),
            [id](const std::pair<std::size_t, Status>& entry) { return entry.first == id; });
        ASSERT_TRUE(found != collected.end());
        EXPECT_EQ(found->second, Status::Ok());
    }
    auto again = engine_->GetFinished();
    ASSERT_TRUE(again.HasValue());
    EXPECT_TRUE(again.Value().empty());
}

TEST_F(AioIoEngineTest, WaitRejectsUnknownAndConsumedJobIds)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x66);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    std::vector<std::uint8_t> buffer(kBlockSize);
    EXPECT_EQ(engine_->Wait(42), Status::InvalidParam());
    EXPECT_TRUE(engine_->SubmitReadV(1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(1), Status::Ok());
    EXPECT_EQ(engine_->Wait(1), Status::InvalidParam());
}

TEST_F(AioIoEngineTest, ReadPastEndOfFileFailsTheJob)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x77);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    std::vector<std::uint8_t> buffer(2 * kBlockSize);
    EXPECT_TRUE(
        engine_->SubmitReadV(1, MakeIoJob({file.Fd()}, {0}, {buffer.size()}, {buffer.data()}))
            .Success());
    EXPECT_EQ(engine_->Wait(1), Status::OsApiError());

    EXPECT_TRUE(
        engine_->SubmitReadV(2, MakeIoJob({file.Fd()}, {kBlockSize}, {kBlockSize}, {buffer.data()}))
            .Success());
    const auto collected = DrainFinished(1);
    ASSERT_EQ(collected.size(), std::size_t{1});
    EXPECT_EQ(collected[0].first, std::size_t{2});
    EXPECT_EQ(collected[0].second, Status::OsApiError());
}

TEST_F(AioIoEngineTest, BadFileDescriptorFailsTheJob)
{
    std::vector<std::uint8_t> buffer(kBlockSize);
    EXPECT_TRUE(
        engine_->SubmitReadV(1, MakeIoJob({-1}, {0}, {kBlockSize}, {buffer.data()})).Success());
    EXPECT_EQ(engine_->Wait(1), Status::OsApiError());
}

TEST(AioIoEngineFailureTest, FirstSegmentFailureCancelsUnstartedSegments)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    // A ring capacity of one keeps segment execution strictly in queue order,
    // so the cancellation of the trailing segments is observable exactly.
    const IoEngine::InitParam param{1};
    ASSERT_TRUE(engine->Setup(param).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    constexpr std::size_t kSegmentCount = 16;
    std::array<std::vector<std::uint8_t>, kSegmentCount> patterns;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        patterns[segment] = MakePattern(kBlockSize, static_cast<std::uint8_t>(0xa0 + segment));
    }

    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    fds.push_back(-1);  // the first segment fails instantly, cancelling the rest
    offsets.push_back(0);
    lengths.push_back(kBlockSize);
    addresses.push_back(patterns[0].data());
    for (std::size_t segment = 1; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kBlockSize);
        lengths.push_back(kBlockSize);
        addresses.push_back(patterns[segment].data());
    }

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    EXPECT_EQ(engine->Wait(1), Status::OsApiError());
    EXPECT_EQ(::lseek(file.Fd(), 0, SEEK_END), 0);  // no trailing segment ever wrote
}

TEST(AioIoEngineFailureTest, SubmitErrorOnOneJobDoesNotFailUnrelatedQueuedJobs)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    // One ring slot holds job 1 in flight while jobs 2 (bad fd) and 3 (healthy)
    // wait together in pending_.
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

    TempFile blockerFile;
    TempFile healthyFile;
    ASSERT_GE(blockerFile.Fd(), 0);
    ASSERT_GE(healthyFile.Fd(), 0);

    constexpr std::size_t kSlowBytes = 32 * 1024 * 1024;
    std::vector<std::uint8_t> slow(kSlowBytes, 0x11);
    auto healthyPattern = MakePattern(kBlockSize, 0x5a);
    std::vector<std::uint8_t> badBuf(kBlockSize, 0x22);

    ASSERT_TRUE(
        engine->SubmitWriteV(1, MakeIoJob({blockerFile.Fd()}, {0}, {kSlowBytes}, {slow.data()}))
            .Success());
    // Job 2 fails synchronously inside io_submit (EBADF) on its first segment;
    // its second segment must be cancelled while unrelated job 3 still runs.
    ASSERT_TRUE(
        engine
            ->SubmitWriteV(2, MakeIoJob({-1, healthyFile.Fd()}, {0, kBlockSize},
                                        {kBlockSize, kBlockSize}, {badBuf.data(), badBuf.data()}))
            .Success());
    ASSERT_TRUE(engine
                    ->SubmitWriteV(3, MakeIoJob({healthyFile.Fd()}, {0}, {kBlockSize},
                                                {healthyPattern.data()}))
                    .Success());

    EXPECT_EQ(engine->Wait(1), Status::Ok());
    EXPECT_EQ(engine->Wait(2), Status::OsApiError());
    EXPECT_EQ(engine->Wait(3), Status::Ok());

    std::vector<std::uint8_t> check(kBlockSize);
    ASSERT_EQ(ReadAt(healthyFile.Fd(), check.data(), check.size(), 0), 0);
    EXPECT_EQ(std::memcmp(check.data(), healthyPattern.data(), kBlockSize), 0);
    EXPECT_EQ(::lseek(healthyFile.Fd(), 0, SEEK_END), static_cast<off_t>(kBlockSize));
}

TEST(AioIoEngineFailureTest, MidJobSubmitErrorPreservesTrailingHealthyJob)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{2}).Success());

    TempFile job1File;
    TempFile healthyFile;
    ASSERT_GE(job1File.Fd(), 0);
    ASSERT_GE(healthyFile.Fd(), 0);

    auto validPattern = MakePattern(kBlockSize, 0x33);
    auto healthyPattern = MakePattern(kBlockSize, 0x7c);

    // Segment 0 enters the kernel, segment 1 fails synchronously in io_submit
    // (EBADF), and segment 2 must be cancelled without harming job 2 behind it.
    ASSERT_TRUE(
        engine
            ->SubmitWriteV(
                1, MakeIoJob({job1File.Fd(), -1, healthyFile.Fd()}, {0, 0, kBlockSize},
                             {kBlockSize, kBlockSize, kBlockSize},
                             {validPattern.data(), validPattern.data(), validPattern.data()}))
            .Success());
    ASSERT_TRUE(engine
                    ->SubmitWriteV(2, MakeIoJob({healthyFile.Fd()}, {0}, {kBlockSize},
                                                {healthyPattern.data()}))
                    .Success());

    EXPECT_EQ(engine->Wait(1), Status::OsApiError());
    EXPECT_EQ(engine->Wait(2), Status::Ok());

    std::vector<std::uint8_t> check(kBlockSize);
    ASSERT_EQ(ReadAt(healthyFile.Fd(), check.data(), check.size(), 0), 0);
    EXPECT_EQ(std::memcmp(check.data(), healthyPattern.data(), kBlockSize), 0);
    EXPECT_EQ(::lseek(healthyFile.Fd(), 0, SEEK_END), static_cast<off_t>(kBlockSize));
}

TEST_F(AioIoEngineTest, FailureWithConcurrentSiblingsSettlesExactlyOnce)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    const auto pattern = MakePattern(kBlockSize, 0x88);
    ASSERT_EQ(WriteAt(file.Fd(), pattern.data(), pattern.size(), 0), 0);

    constexpr std::size_t kSegmentCount = 32;
    std::vector<std::uint8_t> buffer(kBlockSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets(kSegmentCount, 0);
    std::vector<std::size_t> lengths(kSegmentCount, kBlockSize);
    std::vector<void*> addresses(kSegmentCount, buffer.data());
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(segment == kSegmentCount / 2 ? -1 : file.Fd());
    }

    ASSERT_TRUE(engine_->SubmitReadV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    const auto collected = DrainFinished(1);
    ASSERT_EQ(collected.size(), std::size_t{1});
    EXPECT_EQ(collected[0].first, std::size_t{1});
    EXPECT_EQ(collected[0].second, Status::OsApiError());

    auto drained = engine_->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());

    // the cancelled job must not corrupt the accounting: the id is reusable
    EXPECT_TRUE(engine_->SubmitReadV(1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine_->Wait(1), Status::Ok());
}

TEST_F(AioIoEngineTest, ConcurrentJobsWriteDisjointRegionsOfOneFile)
{
    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    constexpr std::size_t kJobCount = 8;
    std::array<std::vector<std::uint8_t>, kJobCount> patterns;
    for (std::size_t job = 0; job < kJobCount; ++job) {
        patterns[job] = MakePattern(kBlockSize, static_cast<std::uint8_t>(job * 0x10));
    }
    for (std::size_t job = 0; job < kJobCount; ++job) {
        EXPECT_TRUE(engine_
                        ->SubmitWriteV(job + 1, MakeIoJob({file.Fd()}, {job * kBlockSize},
                                                          {kBlockSize}, {patterns[job].data()}))
                        .Success());
    }
    const auto collected = DrainFinished(kJobCount);
    ASSERT_EQ(collected.size(), kJobCount);
    for (const auto& entry : collected) { EXPECT_EQ(entry.second, Status::Ok()); }

    std::vector<std::uint8_t> check(kJobCount * kBlockSize);
    ASSERT_EQ(ReadAt(file.Fd(), check.data(), check.size(), 0), 0);
    for (std::size_t job = 0; job < kJobCount; ++job) {
        EXPECT_EQ(std::memcmp(check.data() + job * kBlockSize, patterns[job].data(), kBlockSize),
                  0);
    }
}

TEST(AioIoEngineCancelTest, CancelReportsOnceAndRingAccountingStaysUsable)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    // one ring slot: requests fly strictly in queue order, so the cancelled
    // job's late requests drain through the ring exactly once each
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    constexpr std::size_t kSegmentCount = 16;
    constexpr std::size_t kSegmentSize = 4 * 1024 * 1024;
    std::vector<std::uint8_t> buffer(kSegmentSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kSegmentSize);
        lengths.push_back(kSegmentSize);
        addresses.push_back(buffer.data());
    }

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    engine->Cancel(1);
    const auto collected = DrainEngine(*engine, 1);
    ASSERT_EQ(collected.size(), std::size_t{1});
    EXPECT_EQ(collected[0].first, std::size_t{1});
    EXPECT_EQ(collected[0].second, Status::OsApiError());

    // the ring accounting must survive: a fresh job settles normally after
    // the cancelled job's late requests drain through the ring
    ASSERT_TRUE(engine->SubmitWriteV(2, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    const auto finished = DrainEngine(*engine, 1);
    ASSERT_EQ(finished.size(), std::size_t{1});
    EXPECT_EQ(finished[0].first, std::size_t{2});
    EXPECT_EQ(finished[0].second, Status::Ok());

    auto drained = engine->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

TEST(AioIoEngineCancelTest, DoubleCancelStaysSilent)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    // one large request: the job is still in flight when both cancels land
    constexpr std::size_t kSlowBytes = 64 * 1024 * 1024;
    std::vector<std::uint8_t> buffer(kSlowBytes);

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob({file.Fd()}, {0}, {kSlowBytes}, {buffer.data()}))
                    .Success());
    engine->Cancel(1);
    engine->Cancel(1);

    const auto collected = DrainEngine(*engine, 1);
    ASSERT_EQ(collected.size(), std::size_t{1});
    EXPECT_EQ(collected[0].first, std::size_t{1});
    EXPECT_EQ(collected[0].second, Status::OsApiError());

    auto drained = engine->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());

    // the cancelled request holds its ring slot until it really completes;
    // a fresh job settles normally after it drains
    ASSERT_TRUE(engine->SubmitWriteV(2, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    const auto finished = DrainEngine(*engine, 1);
    ASSERT_EQ(finished.size(), std::size_t{1});
    EXPECT_EQ(finished[0].first, std::size_t{2});
    EXPECT_EQ(finished[0].second, Status::Ok());
}

TEST(AioIoEngineCancelTest, WaitWakesOnCancellation)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    // job 1 occupies the single ring slot, so job 2 stays queued and
    // unsettled; Wait(2) blocks until Cancel(2) wakes it. Concurrent Wait +
    // Cancel is outside the serialized contract -- covered defensively.
    constexpr std::size_t kSlowBytes = 64 * 1024 * 1024;
    std::vector<std::uint8_t> slow(kSlowBytes);
    std::vector<std::uint8_t> small(kBlockSize);

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob({file.Fd()}, {0}, {kSlowBytes}, {slow.data()}))
                    .Success());
    ASSERT_TRUE(engine->SubmitWriteV(2, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {small.data()}))
                    .Success());
    auto waiting = std::async(std::launch::async, [&engine] { return engine->Wait(2); });
    engine->Cancel(2);
    EXPECT_EQ(waiting.get(), Status::OsApiError());

    EXPECT_EQ(engine->Wait(1), Status::Ok());

    // job 2's late request still flies and must not report again; this
    // follow-up also proves the ring keeps working after the cancellation
    ASSERT_TRUE(engine->SubmitWriteV(3, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {small.data()}))
                    .Success());
    EXPECT_EQ(engine->Wait(3), Status::Ok());
    auto drained = engine->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

TEST(AioIoEngineCancelTest, DestroyTerminatesWhileCancelledTasksAreStillQueued)
{
    // Each round races the engine's destruction against the completion
    // thread's first top-up: the submit and stop kicks may coalesce into
    // the same wake, and that pass must purge the cancelled tasks before
    // judging the queue drained, or destruction never returns.
    constexpr std::size_t kSegmentCount = 16;
    constexpr std::size_t kSegmentSize = 4 * 1024 * 1024;
    for (std::size_t round = 0; round < 32; ++round) {
        // the buffer and the file outlive the engine: a losing round's
        // destruction may leave requests in flight for io_destroy
        TempFile file;
        ASSERT_GE(file.Fd(), 0);
        std::vector<std::uint8_t> buffer(kSegmentSize);
        std::vector<int32_t> fds;
        std::vector<std::size_t> offsets;
        std::vector<std::size_t> lengths;
        std::vector<void*> addresses;
        for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
            fds.push_back(file.Fd());
            offsets.push_back(segment * kSegmentSize);
            lengths.push_back(kSegmentSize);
            addresses.push_back(buffer.data());
        }

        auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
        ASSERT_TRUE(created.HasValue());
        // one ring slot: whichever segments lose the race stay queued
        std::unique_ptr<IoEngine> engine(*created);
        ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

        ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
        engine->Cancel(1);
        auto finished = engine->GetFinished();
        ASSERT_TRUE(finished.HasValue());
        ASSERT_EQ(finished.Value().size(), std::size_t{1});
        EXPECT_EQ(finished.Value()[0].first, std::size_t{1});
        EXPECT_EQ(finished.Value()[0].second, Status::OsApiError());

        engine.reset();  // must return: the stop never outlives its kicks
    }
}

TEST(AioIoEngineDeadlineTest, CompletionThreadTimesOutWithoutCallers)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1, 1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    // 16 x 4MB through one ring slot far outlasts the 1ms budget, so a
    // report can only come from the completion thread's own deadline scan:
    // no API call happens while the queue drains, and a natural completion
    // of all 64MB within the sleep would report success instead
    constexpr std::size_t kSegmentCount = 16;
    constexpr std::size_t kSegmentSize = 4 * 1024 * 1024;
    std::vector<std::uint8_t> buffer(kSegmentSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kSegmentSize);
        lengths.push_back(kSegmentSize);
        addresses.push_back(buffer.data());
    }

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    auto finished = engine->GetFinished();
    ASSERT_TRUE(finished.HasValue());
    ASSERT_EQ(finished.Value().size(), std::size_t{1});
    EXPECT_EQ(finished.Value()[0].first, std::size_t{1});
    EXPECT_EQ(finished.Value()[0].second, Status::Timeout());

    // the id is reusable once the late in-flight request drained
    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine->Wait(1), Status::Ok());
}

TEST(AioIoEngineDeadlineTest, WaitTimesOutThroughItsOwnDeadline)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    // one ring slot and a 1ms budget: queued segments cannot all finish in
    // time, so Wait cannot come home Ok
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1, 1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    constexpr std::size_t kSegmentCount = 16;
    constexpr std::size_t kSegmentSize = 4 * 1024 * 1024;
    std::vector<std::uint8_t> buffer(kSegmentSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kSegmentSize);
        lengths.push_back(kSegmentSize);
        addresses.push_back(buffer.data());
    }

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    const Status waited = engine->Wait(1);
    EXPECT_EQ(waited, Status::Timeout());
    EXPECT_NE(waited.ToString().find("timed out"), std::string::npos);

    auto drained = engine->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

TEST(AioIoEngineDeadlineTest, CancelledJobsQueuedSegmentsNeverEnterTheKernel)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1, 1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    // one 64MB segment holds the sole ring slot past the 1ms budget, so
    // the deadline fires while segments 2..15 still queue; the purge must
    // drop them before they reach the kernel -- the file stays exactly one
    // segment big (mark-only behaviour would append 15 more)
    constexpr std::size_t kSlowBytes = 64 * 1024 * 1024;
    constexpr std::size_t kSegmentCount = 16;
    std::vector<std::uint8_t> slow(kSlowBytes);
    std::vector<std::uint8_t> small(kBlockSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    fds.push_back(file.Fd());
    offsets.push_back(0);
    lengths.push_back(kSlowBytes);
    addresses.push_back(slow.data());
    for (std::size_t segment = 1; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(kSlowBytes + (segment - 1) * kBlockSize);
        lengths.push_back(kBlockSize);
        addresses.push_back(small.data());
    }

    ASSERT_TRUE(engine->SubmitWriteV(1, MakeIoJob(fds, offsets, lengths, addresses)).Success());
    const auto collected = DrainEngine(*engine, 1);
    ASSERT_EQ(collected.size(), std::size_t{1});
    EXPECT_EQ(collected[0].first, std::size_t{1});
    EXPECT_EQ(collected[0].second, Status::Timeout());

    // the timeout reports before the late 64MB request finishes, so a
    // barrier without a deadline must drain the ring first: its completion
    // implies every earlier request reaped -- only then the file tells the
    // truth. Reading keeps the file untouched by the barrier itself
    auto barrier = MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {small.data()});
    barrier.timeoutMs = UINT64_MAX;
    ASSERT_TRUE(engine->SubmitReadV(2, barrier).Success());
    const auto drained = DrainEngine(*engine, 1);
    ASSERT_EQ(drained.size(), std::size_t{1});
    EXPECT_EQ(drained[0].first, std::size_t{2});
    EXPECT_EQ(drained[0].second, Status::Ok());

    struct stat st{};
    ASSERT_EQ(::fstat(file.Fd(), &st), 0);
    EXPECT_EQ(static_cast<std::size_t>(st.st_size), kSlowBytes);
}

TEST(AioIoEngineDeadlineTest, RacingCancelsKeepThePendingQueueExact)
{
    auto created = IoEngineRegistry::Instance().Create(IoEngineKind::Aio);
    ASSERT_TRUE(created.HasValue());
    std::unique_ptr<IoEngine> engine(*created);
    ASSERT_TRUE(engine->Setup(IoEngine::InitParam{1}).Success());

    TempFile file;
    ASSERT_GE(file.Fd(), 0);
    // each round cancels while the completion thread tops the ring up, so
    // the cancel lands anywhere around the snapshot-submit window; whichever
    // side wins, the job reports exactly once
    constexpr std::size_t kSegmentCount = 16;
    std::vector<std::uint8_t> buffer(kBlockSize);
    std::vector<int32_t> fds;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lengths;
    std::vector<void*> addresses;
    for (std::size_t segment = 0; segment < kSegmentCount; ++segment) {
        fds.push_back(file.Fd());
        offsets.push_back(segment * kBlockSize);
        lengths.push_back(kBlockSize);
        addresses.push_back(buffer.data());
    }

    for (std::size_t round = 1; round <= 20; ++round) {
        ASSERT_TRUE(
            engine->SubmitWriteV(round, MakeIoJob(fds, offsets, lengths, addresses)).Success());
        engine->Cancel(round);
        const auto collected = DrainEngine(*engine, 1);
        ASSERT_EQ(collected.size(), std::size_t{1});
        EXPECT_EQ(collected[0].first, round);
    }

    // the ring and the queue still account exactly after the races
    ASSERT_TRUE(engine->SubmitWriteV(21, MakeIoJob({file.Fd()}, {0}, {kBlockSize}, {buffer.data()}))
                    .Success());
    EXPECT_EQ(engine->Wait(21), Status::Ok());
    auto drained = engine->GetFinished();
    ASSERT_TRUE(drained.HasValue());
    EXPECT_TRUE(drained.Value().empty());
}

}  // namespace
}  // namespace UC::Transfer
