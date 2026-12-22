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
#include "posix_reactor.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "posix_config.h"
#include "status/status.h"
#include "testing_posix.h"
#include "type/block.h"

namespace UC::Store {
namespace {

constexpr std::size_t kBlock = 4096;
constexpr std::size_t kMb = 1024 * 1024;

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

/* A buffer aligned for direct IO, so the pass-through path is exercised
 * whole; the alignment discipline is the payload's business, not the
 * store's. */
class AlignedBuffer {
public:
    explicit AlignedBuffer(std::size_t size) : size_{size}
    {
        void* memory = nullptr;
        if (::posix_memalign(&memory, 512, size) != 0) {
            memory = nullptr;
            size_ = 0;
        }
        memory_ = static_cast<std::byte*>(memory);
    }
    ~AlignedBuffer() { ::free(memory_); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    std::byte* Data() { return memory_; }
    std::size_t Size() const { return size_; }

private:
    std::byte* memory_{nullptr};
    std::size_t size_;
};

void FillPattern(std::byte* data, std::size_t size, std::uint8_t seed)
{
    for (std::size_t i = 0; i < size; ++i) { data[i] = static_cast<std::byte>(seed + i * 7); }
}

BlockPayload WholeBlock(void* base, std::size_t size) { return BlockPayload{{base}, {size}, {0}}; }

/* A block ops seam whose opens park until opened, the rest passing
 * through: the stand-in for a root whose opens stopped returning. Each
 * released open's fd is remembered so a test can watch it close -- and
 * the gate must be opened before the machine dies, or its lanes park in
 * the teardown join. */
class OpenGate : public PosixBlockOps {
public:
    explicit OpenGate(PosixBlockOps& inner) : inner_{inner} {}

    bool Exists(const BlockId& key) const override { return inner_.Exists(key); }
    void Touch(const BlockId& key) const override { inner_.Touch(key); }
    void Stabilize(const BlockId& key) const override { inner_.Stabilize(key); }
    void Remove(const BlockId& key, bool active) const override { inner_.Remove(key, active); }
    Expected<int32_t> Open(const BlockId& key, bool active) const override
    {
        Park();
        const Expected<std::int32_t> opened = inner_.Open(key, active);
        if (opened) { Remember(opened.Value()); }
        Crossed();
        return opened;
    }

    /* Opens the gate: everything passes from here on. */
    void Open()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            open_ = true;
        }
        cv_.notify_all();
    }

    /* A no-show fails the test instead of hanging it. */
    void AwaitHeld(std::size_t count, std::size_t capMillis = 2000)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
        while (ReadHeld() < count) {
            if (std::chrono::steady_clock::now() > limit) {
                ADD_FAILURE() << count << " opens never reached the gate";
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    /* A no-show fails the test instead of hanging it. */
    void AwaitCrossed(std::size_t count, std::size_t capMillis = 2000)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
        while (ReadCrossed() < count) {
            if (std::chrono::steady_clock::now() > limit) {
                ADD_FAILURE() << count << " opens never crossed the gate";
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    /* The fd of the open that crossed the gate last. */
    std::int32_t LastFd()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return lastFd_;
    }

    /* A no-show fails the test instead of hanging it. */
    void AwaitClosed(std::int32_t fd, std::size_t capMillis = 2000)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(capMillis);
        while (::fcntl(fd, F_GETFD) != -1) {
            if (std::chrono::steady_clock::now() > limit) {
                ADD_FAILURE() << "the fd " << fd << " never closed";
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

private:
    void Park() const
    {
        std::unique_lock<std::mutex> lock(mutex_);
        ++held_;
        cv_.wait(lock, [&] { return open_; });
    }

    void Crossed() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++crossed_;
    }

    void Remember(std::int32_t fd) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        lastFd_ = fd;
    }

    std::size_t ReadHeld() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return held_;
    }

    std::size_t ReadCrossed() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return crossed_;
    }

    PosixBlockOps& inner_;
    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;  // parks the opens until open_
    mutable std::size_t held_{0};         // under mutex_: the opens that entered
    mutable std::size_t crossed_{0};      // under mutex_: the opens that returned
    bool open_{false};                    // under mutex_
    mutable std::int32_t lastFd_{-1};     // under mutex_: the latest fd brought home
};

class PosixReactorTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        // The block ops' opens carry O_DIRECT from their own construction;
        // the buffered default keeps the suite's payloads free of the
        // alignment discipline, and the direct cases re-assemble with the
        // flag on.
        cfg_.blockSize = kBlock;
        cfg_.ioDepth = 4;
        cfg_.ioEngine = "psync";
        Assemble();
    }

    void TearDown() override { reactor_.reset(); }

    void Assemble(bool ioDirect = false)
    {
        // The old reactor dies before the fs it is bound to is replaced.
        reactor_.reset();
        fs_ = MakeFs({root_.Path()}, ioDirect);
        ASSERT_EQ(fs_->Bootstrap(), Status::Ok());
        reactor_ = std::make_unique<PosixReactor>(*fs_, cfg_);
        ASSERT_EQ(reactor_->Setup(), Status::Ok());
    }

    /* Collects GetFinished reports until every given job has been reported,
     * or fails the test when one never shows up. */
    void AwaitFinished(const std::vector<std::size_t>& jobIds)
    {
        std::vector<std::size_t> pending = jobIds;
        for (int spin = 0; spin < 10000 && !pending.empty(); ++spin) {
            for (const auto& entry : reactor_->GetFinished()) {
                const auto it = std::find(pending.begin(), pending.end(), entry.first);
                ASSERT_NE(it, pending.end());  // no unexpected job reports
                EXPECT_TRUE(entry.second);
                pending.erase(it);
            }
            if (pending.empty()) { return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(pending.empty());  // every job must report
    }

    TempRoot root_;
    PosixConfig cfg_{};
    std::unique_ptr<PosixFs> fs_;
    std::unique_ptr<PosixReactor> reactor_;
};

TEST_F(PosixReactorTest, DumpThenLoadRoundTrip)
{
    const BlockId key = MakeBlock(1);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x5a);

    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), kBlock));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    // The reactor is the data plane alone: the pipeline's FinishDump is
    // what concludes the write, and this stabilize call is its substance.
    fs_->Stabilize(key);

    std::vector<std::byte> back(kBlock, std::byte{0});
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.data(), kBlock));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixReactorTest, DirectIoRoundTrip)
{
    // The whole path is 512-aligned, so the engine carries O_DIRECT; the
    // opens hand the flag straight through, and the content must come
    // back whole.
    const BlockId key = MakeBlock(2);
    AlignedBuffer payload(kBlock);
    FillPattern(payload.Data(), payload.Size(), 0xa7);

    Assemble(true);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.Data(), kBlock));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    AlignedBuffer back(kBlock);
    std::memset(back.Data(), 0, back.Size());
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.Data(), kBlock));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(std::memcmp(back.Data(), payload.Data(), kBlock), 0);
}

TEST_F(PosixReactorTest, SegmentsLandAtTheirOffsets)
{
    const BlockId key = MakeBlock(3);
    std::vector<std::byte> first(512);
    std::vector<std::byte> second(512);
    FillPattern(first.data(), first.size(), 0x11);
    FillPattern(second.data(), second.size(), 0x22);

    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(BlockPayload{
        {first.data(), second.data()},
        {512,          512          },
        {1024,         2048         }
    });
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    // The file carries exactly the extent the payload wrote: the segments at
    // their offsets, sparse zeros in the holes around them, nothing past
    // the end.
    std::vector<std::byte> head(1024, std::byte{0xee});
    std::vector<std::byte> firstBack(512, std::byte{0xee});
    std::vector<std::byte> gap(512, std::byte{0xee});
    std::vector<std::byte> secondBack(512, std::byte{0xee});
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(BlockPayload{
        {head.data(), firstBack.data(), gap.data(), secondBack.data()},
        {1024,        512,              512,        512              },
        {0,           1024,             1536,       2048             }
    });
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(head, std::vector<std::byte>(1024, std::byte{0}));
    EXPECT_EQ(firstBack, first);
    EXPECT_EQ(gap, std::vector<std::byte>(512, std::byte{0}));
    EXPECT_EQ(secondBack, second);

    // A read that reaches past the file's end fails the job loud: a short
    // dump is a miss, not zeros dressed as content.
    std::vector<std::byte> whole(kBlock, std::byte{0});
    JobDescriptor beyond;
    beyond.blockIds = {key};
    beyond.payloads.push_back(WholeBlock(whole.data(), kBlock));
    ASSERT_EQ(reactor_->Load(3, std::move(beyond)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(3), Status::OsApiError());
}

TEST_F(PosixReactorTest, LoadWithoutStableFileYieldsNotFound)
{
    const BlockId key = MakeBlock(4);
    std::vector<std::byte> buffer(kBlock);
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(buffer.data(), kBlock));
    ASSERT_EQ(reactor_->Load(1, std::move(load)), Status::Ok());
    const Status settled = reactor_->Wait(1);
    EXPECT_EQ(settled, Status::NotFound());
}

TEST_F(PosixReactorTest, LoadOfShortFileFails)
{
    // A file smaller than the block: the engine's read stops at the end of
    // the file, and the re-stat sees the file intact -- the failure sits on
    // the block, no channel switch applies.
    const BlockId key = MakeBlock(5);
    const std::string shortPath = LayoutPathOf(root_.Path(), key, false);
    const std::string content(64, 'x');
    const std::int32_t fd = ::open(shortPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, content.data(), content.size()), static_cast<ssize_t>(content.size()));
    ::close(fd);

    std::vector<std::byte> buffer(kBlock);
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(buffer.data(), kBlock));
    ASSERT_EQ(reactor_->Load(1, std::move(load)), Status::Ok());
    const Status settled = reactor_->Wait(1);
    EXPECT_EQ(settled, Status::OsApiError());
}

TEST_F(PosixReactorTest, OneMissingBlockFailsTheWholeJob)
{
    const BlockId present = MakeBlock(6);
    const BlockId missing = MakeBlock(7);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x33);
    JobDescriptor dump;
    dump.blockIds = {present};
    dump.payloads.push_back(WholeBlock(payload.data(), kBlock));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(present);

    std::vector<std::byte> first(kBlock);
    std::vector<std::byte> second(kBlock);
    JobDescriptor load;
    load.blockIds = {present, missing};
    load.payloads.push_back(WholeBlock(first.data(), kBlock));
    load.payloads.push_back(WholeBlock(second.data(), kBlock));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    const Status settled = reactor_->Wait(2);
    EXPECT_EQ(settled, Status::NotFound());
    // The present block ran to its end before the missing one
    // settled the job: its content was delivered even though the job
    // failed as a whole.
    EXPECT_EQ(first, payload);
}

TEST_F(PosixReactorTest, EmptyJobCompletesWithoutIo)
{
    JobDescriptor empty;
    ASSERT_EQ(reactor_->Load(7, std::move(empty)), Status::Ok());
    const auto finished = reactor_->GetFinished();
    ASSERT_EQ(finished.size(), 1u);
    EXPECT_EQ(finished[0].first, 7u);
    EXPECT_TRUE(finished[0].second);
    // The report was consumed: the id answers again, and a wait on it no
    // longer finds a job.
    EXPECT_EQ(reactor_->Wait(7), Status::InvalidParam());
}

TEST_F(PosixReactorTest, DuplicateJobIdRejectedWhileInFlight)
{
    JobDescriptor empty;
    ASSERT_EQ(reactor_->Load(7, std::move(empty)), Status::Ok());
    JobDescriptor again;
    EXPECT_EQ(reactor_->Load(7, std::move(again)), Status::DuplicateKey());
    EXPECT_EQ(reactor_->Dump(7, JobDescriptor{}), Status::DuplicateKey());
    (void)reactor_->GetFinished();
    JobDescriptor third;
    EXPECT_EQ(reactor_->Load(7, std::move(third)), Status::Ok());
    (void)reactor_->GetFinished();
}

TEST_F(PosixReactorTest, WaitOnUnknownJobYieldsInvalidParam)
{
    EXPECT_EQ(reactor_->Wait(42), Status::InvalidParam());
}

TEST_F(PosixReactorTest, ShapeMismatchesRejectedAtSubmission)
{
    const BlockId key = MakeBlock(8);
    std::vector<std::byte> buffer(kBlock);

    JobDescriptor countMismatch;
    countMismatch.blockIds = {key};
    EXPECT_EQ(reactor_->Load(1, std::move(countMismatch)), Status::InvalidParam());

    JobDescriptor duplicateBlock;
    duplicateBlock.blockIds = {key, key};
    duplicateBlock.payloads.push_back(WholeBlock(buffer.data(), kBlock));
    duplicateBlock.payloads.push_back(WholeBlock(buffer.data(), kBlock));
    EXPECT_EQ(reactor_->Load(2, std::move(duplicateBlock)), Status::InvalidParam());

    JobDescriptor overflow;
    overflow.blockIds = {key};
    overflow.payloads.push_back(BlockPayload{{buffer.data()}, {kBlock}, {1}});
    EXPECT_EQ(reactor_->Load(3, std::move(overflow)), Status::InvalidParam());

    JobDescriptor tooLong;
    tooLong.blockIds = {key};
    tooLong.payloads.push_back(BlockPayload{{buffer.data()}, {kBlock + 1}, {0}});
    EXPECT_EQ(reactor_->Load(4, std::move(tooLong)), Status::InvalidParam());

    JobDescriptor columns;
    columns.blockIds = {key};
    columns.payloads.push_back(BlockPayload{
        {buffer.data(), buffer.data()},
        {kBlock},
        {0, 0}
    });
    EXPECT_EQ(reactor_->Load(5, std::move(columns)), Status::InvalidParam());

    JobDescriptor nullSegment;
    nullSegment.blockIds = {key};
    nullSegment.payloads.push_back(BlockPayload{{nullptr}, {kBlock}, {0}});
    EXPECT_EQ(reactor_->Load(6, std::move(nullSegment)), Status::InvalidParam());

    JobDescriptor emptySegment;
    emptySegment.blockIds = {key};
    emptySegment.payloads.push_back(BlockPayload{{buffer.data()}, {0}, {0}});
    EXPECT_EQ(reactor_->Load(8, std::move(emptySegment)), Status::InvalidParam());

    JobDescriptor noSegments;
    noSegments.blockIds = {key};
    noSegments.payloads.push_back(BlockPayload{{}, {}, {}});
    EXPECT_EQ(reactor_->Load(9, std::move(noSegments)), Status::InvalidParam());
}

TEST_F(PosixReactorTest, GetFinishedReportsEveryJob)
{
    const BlockId first = MakeBlock(9);
    const BlockId second = MakeBlock(10);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x44);
    for (std::size_t id = 1; id <= 2; ++id) {
        JobDescriptor dump;
        dump.blockIds = {id == 1 ? first : second};
        dump.payloads.push_back(WholeBlock(payload.data(), kBlock));
        ASSERT_EQ(reactor_->Dump(id, std::move(dump)), Status::Ok());
    }
    AwaitFinished({1, 2});
}

TEST_F(PosixReactorTest, SerialOpenWidthStaysCorrect)
{
    // One lane is the floor: every block of every job queues behind it, one
    // open at a time, and the content still comes back whole.
    cfg_.openThreads = 1;
    Assemble();

    const std::size_t n = 8;
    std::vector<BlockId> keys;
    std::vector<std::byte> payload(n * kBlock);
    for (std::size_t i = 0; i < n; ++i) {
        keys.push_back(MakeBlock(100 + i));
        FillPattern(payload.data() + i * kBlock, kBlock, static_cast<std::uint8_t>(0x60 + i));
    }
    JobDescriptor dump;
    dump.blockIds = keys;
    for (std::size_t i = 0; i < n; ++i) {
        dump.payloads.push_back(WholeBlock(payload.data() + i * kBlock, kBlock));
    }
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    for (const BlockId& key : keys) { fs_->Stabilize(key); }

    std::vector<std::byte> back(n * kBlock, std::byte{0});
    JobDescriptor load;
    load.blockIds = keys;
    for (std::size_t i = 0; i < n; ++i) {
        load.payloads.push_back(WholeBlock(back.data() + i * kBlock, kBlock));
    }
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixReactorTest, WideBatchRidesTheOpenWorkforce)
{
    // The default workforce is sixteen lanes wide; seventeen blocks force
    // one to queue behind them, and the batch still lands whole.
    const std::size_t n = 17;
    std::vector<BlockId> keys;
    std::vector<std::byte> payload(n * kBlock);
    for (std::size_t i = 0; i < n; ++i) {
        keys.push_back(MakeBlock(150 + i));
        FillPattern(payload.data() + i * kBlock, kBlock, static_cast<std::uint8_t>(0x70 + i));
    }
    JobDescriptor dump;
    dump.blockIds = keys;
    for (std::size_t i = 0; i < n; ++i) {
        dump.payloads.push_back(WholeBlock(payload.data() + i * kBlock, kBlock));
    }
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    for (const BlockId& key : keys) { fs_->Stabilize(key); }

    std::vector<std::byte> back(n * kBlock, std::byte{0});
    JobDescriptor load;
    load.blockIds = keys;
    for (std::size_t i = 0; i < n; ++i) {
        load.payloads.push_back(WholeBlock(back.data() + i * kBlock, kBlock));
    }
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixReactorTest, ChunkedRoundTripWithSegmentStraddling)
{
    // A 4MiB block whose payload is three segments around two holes -- 1.5MiB
    // at 0, 1MiB at 2MiB, 0.5MiB at 3.5MiB -- cuts, at a 1MiB budget, into
    // exactly three pieces, and the second and third each straddle a
    // segment boundary: {0.5MiB of the first + 0.5MiB of the
    // second} and {0.5MiB of the second + all of the third}.
    //
    // The three segments live in independently allocated buffers, each
    // carrying its own pattern: nothing in a payload says its pointers
    // touch -- in memory or in the file -- and a straddling piece bundles
    // spans that must each carry their own address. A cut that walked one
    // pointer across the boundary would fetch the wrong memory here, and
    // the byte-for-byte readback -- segments whole, holes zero -- would
    // say so.
    cfg_.blockSize = 4 * kMb;
    cfg_.ioChunkBytes = kMb;  // the cut is opt-in; the geometry names its own budget
    Assemble();

    const BlockId key = MakeBlock(300);
    std::vector<std::byte> first(3 * kMb / 2);
    std::vector<std::byte> second(kMb);
    std::vector<std::byte> third(kMb / 2);
    FillPattern(first.data(), first.size(), 0x5a);
    FillPattern(second.data(), second.size(), 0x71);
    FillPattern(third.data(), third.size(), 0x8d);

    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(BlockPayload{
        {first.data(), second.data(), third.data()     },
        {first.size(), second.size(), third.size()     },
        {0,            2 * kMb,       3 * kMb + kMb / 2}
    });
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    // The file carries exactly the extent the payload wrote: 4MiB, the
    // third segment's end. The whole-block load reads it whole -- it cuts
    // into four pieces of its own -- and the holes must come back zeros,
    // not the 0xee sentinel.
    std::vector<std::byte> back(4 * kMb, std::byte{0xee});
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.data(), 4 * kMb));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(std::vector<std::byte>(back.begin(), back.begin() + 3 * kMb / 2), first);
    EXPECT_EQ(std::vector<std::byte>(back.begin() + 3 * kMb / 2, back.begin() + 2 * kMb),
              std::vector<std::byte>(kMb / 2, std::byte{0}));
    EXPECT_EQ(std::vector<std::byte>(back.begin() + 2 * kMb, back.begin() + 3 * kMb), second);
    EXPECT_EQ(std::vector<std::byte>(back.begin() + 3 * kMb, back.begin() + 7 * kMb / 2),
              std::vector<std::byte>(kMb / 2, std::byte{0}));
    EXPECT_EQ(std::vector<std::byte>(back.begin() + 7 * kMb / 2, back.end()), third);
}

TEST_F(PosixReactorTest, ChunkedShortFileDrainsToOneVerdict)
{
    // A 2MiB load over a 64-byte file cuts, at a 1MiB budget, into two
    // pieces and both fail short reads. The block's verdict passes once, at
    // the drain: the one re-stat classifies the failure onto the block
    // itself, not once per piece, and the job settles as the
    // single-file shape did.
    cfg_.blockSize = 2 * kMb;
    cfg_.ioChunkBytes = kMb;
    Assemble();

    const BlockId key = MakeBlock(301);
    const std::string shortPath = LayoutPathOf(root_.Path(), key, false);
    const std::int32_t fd = ::open(shortPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, "x", 1), 1);
    ::close(fd);

    std::vector<std::byte> buffer(2 * kMb);
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(buffer.data(), 2 * kMb));
    ASSERT_EQ(reactor_->Load(1, std::move(load)), Status::Ok());
    const Status settled = reactor_->Wait(1);
    EXPECT_EQ(settled, Status::OsApiError());
}

TEST_F(PosixReactorTest, ChunkFloorZeroKeepsBlocksWhole)
{
    // A budget of zero -- the default posture -- keeps the payload as
    // one submission, whatever its extent: the pre-chunking shape. The
    // cut is opt-in, and this pin keeps the off-by-default a contract,
    // not an accident.
    cfg_.blockSize = 4 * kMb;
    cfg_.ioChunkBytes = 0;
    Assemble();

    const BlockId key = MakeBlock(302);
    std::vector<std::byte> payload(4 * kMb);
    FillPattern(payload.data(), payload.size(), 0xc3);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), 4 * kMb));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    std::vector<std::byte> back(4 * kMb, std::byte{0});
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.data(), 4 * kMb));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixReactorTest, DirectIoChunkedRoundTrip)
{
    // The whole 4MiB path is 512-aligned, so the cuts land on 1MiB
    // multiples and every piece stays direct-IO shaped: the block ops'
    // opens carry the flag, and the content must come back whole.
    cfg_.blockSize = 4 * kMb;
    cfg_.ioChunkBytes = kMb;
    Assemble(true);

    const BlockId key = MakeBlock(303);
    AlignedBuffer payload(4 * kMb);
    FillPattern(payload.Data(), payload.Size(), 0xa7);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.Data(), payload.Size()));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    AlignedBuffer back(4 * kMb);
    std::memset(back.Data(), 0, back.Size());
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.Data(), back.Size()));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(std::memcmp(back.Data(), payload.Data(), 4 * kMb), 0);
}

TEST_F(PosixReactorTest, IoTimeoutFailsSlowJob)
{
    // A 64MiB payload cannot land within a 1ms budget on any medium, so the
    // timeout fires deterministically. The rounds that follow drain the late
    // write before the payload dies: queueing counts against the budget, so
    // rounds behind the write time out too, but one lands on the idle worker
    // and comes home Ok -- implying every task before it drained. A timed
    // out round's task is dropped unexecuted, so its buffer is never written.
    cfg_.ioDepth = 1;
    cfg_.ioTimeoutMs = 1;
    cfg_.blockSize = 64 * kMb;
    Assemble();

    const BlockId key = MakeBlock(400);
    std::vector<std::byte> payload(64 * kMb);
    FillPattern(payload.data(), payload.size(), 0x3c);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Timeout());

    bool landed = false;
    std::vector<std::byte> buffer(kBlock);
    FillPattern(buffer.data(), buffer.size(), 0x77);
    for (int round = 2; round < 2000 && !landed; ++round) {
        JobDescriptor again;
        again.blockIds = {MakeBlock(401 + round)};
        again.payloads.push_back(WholeBlock(buffer.data(), buffer.size()));
        ASSERT_EQ(reactor_->Dump(round, std::move(again)), Status::Ok());
        const Status settled = reactor_->Wait(round);
        if (settled == Status::Ok()) {
            landed = true;
            continue;
        }
        // The failure can only be the budget: queueing behind the write.
        EXPECT_EQ(settled, Status::Timeout());
    }
    // The write is finite: some round must ride the idle worker home.
    EXPECT_TRUE(landed);
}

TEST_F(PosixReactorTest, IoTimeoutZeroKeepsCurrentBehavior)
{
    // A budget of zero -- the opt-out -- answers every job the way the
    // pre-timeout reactor did.
    cfg_.ioTimeoutMs = 0;
    Assemble();

    const BlockId key = MakeBlock(402);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x64);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Ok());
    fs_->Stabilize(key);

    std::vector<std::byte> back(kBlock, std::byte{0});
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(WholeBlock(back.data(), kBlock));
    ASSERT_EQ(reactor_->Load(2, std::move(load)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(2), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixReactorTest, DefaultEngineHonoursTimeout)
{
    // The build's default engine (aio) fails the same 64MiB write the same
    // way. The rounds that follow drain the late request before the payload
    // dies: queueing counts against the budget, so rounds behind the write
    // time out too, but one crosses the drained lane and comes home Ok --
    // implying every request before it completed. Unlike psync, a timed out
    // round's request still flies, so the rounds share one buffer.
    cfg_.ioEngine = "";
    cfg_.ioDepth = 1;
    cfg_.ioTimeoutMs = 1;
    cfg_.blockSize = 64 * kMb;
    Assemble();

    const BlockId key = MakeBlock(403);
    std::vector<std::byte> payload(64 * kMb);
    FillPattern(payload.data(), payload.size(), 0x2e);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor_->Dump(1, std::move(dump)), Status::Ok());
    EXPECT_EQ(reactor_->Wait(1), Status::Timeout());

    bool landed = false;
    std::vector<std::byte> buffer(kBlock);
    FillPattern(buffer.data(), buffer.size(), 0x19);
    for (int round = 2; round < 2000 && !landed; ++round) {
        JobDescriptor again;
        again.blockIds = {MakeBlock(404 + round)};
        again.payloads.push_back(WholeBlock(buffer.data(), buffer.size()));
        ASSERT_EQ(reactor_->Dump(round, std::move(again)), Status::Ok());
        const Status settled = reactor_->Wait(round);
        if (settled == Status::Ok()) {
            landed = true;
            continue;
        }
        // The failure can only be the budget: queueing behind the write.
        EXPECT_EQ(settled, Status::Timeout());
    }
    // The write is finite: some round must cross the drained lane home.
    EXPECT_TRUE(landed);
}

TEST_F(PosixReactorTest, OpenTimeoutFailsTheJob)
{
    // The open parks; the deadline settles the block without it and the
    // job answers Timeout on the clock, not on the syscall's return.
    cfg_.opTimeoutMs = 100;
    OpenGate gate(*fs_);
    std::unique_ptr<PosixReactor> reactor = std::make_unique<PosixReactor>(gate, cfg_);
    ASSERT_EQ(reactor->Setup(), Status::Ok());

    const BlockId key = MakeBlock(410);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x46);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor->Dump(1, std::move(dump)), Status::Ok());
    gate.AwaitHeld(1);

    const auto began = std::chrono::steady_clock::now();
    EXPECT_EQ(reactor->Wait(1), Status::Timeout());
    EXPECT_LT(std::chrono::steady_clock::now() - began, std::chrono::milliseconds(1000));

    // The parked lane must cross and its fd close before the teardown.
    gate.Open();
    gate.AwaitCrossed(1);
    gate.AwaitClosed(gate.LastFd());
}

TEST_F(PosixReactorTest, LateOpenClosesItsFd)
{
    // The open that finally returns finds its block settled: it owes
    // nothing but the fd's close, and the poll watches the number go
    // dead -- the leak no detector reports.
    cfg_.opTimeoutMs = 100;
    OpenGate gate(*fs_);
    std::unique_ptr<PosixReactor> reactor = std::make_unique<PosixReactor>(gate, cfg_);
    ASSERT_EQ(reactor->Setup(), Status::Ok());

    const BlockId key = MakeBlock(420);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x58);
    JobDescriptor dump;
    dump.blockIds = {key};
    dump.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor->Dump(1, std::move(dump)), Status::Ok());
    gate.AwaitHeld(1);
    EXPECT_EQ(reactor->Wait(1), Status::Timeout());

    gate.Open();
    gate.AwaitCrossed(1);
    gate.AwaitClosed(gate.LastFd());
}

TEST_F(PosixReactorTest, BlockedThenReleasedReactorStaysHealthy)
{
    // A timed-out open leaves the machine whole: the crossing fd closes
    // and the next job rides the same reactor to a clean verdict.
    cfg_.opTimeoutMs = 100;
    OpenGate gate(*fs_);
    std::unique_ptr<PosixReactor> reactor = std::make_unique<PosixReactor>(gate, cfg_);
    ASSERT_EQ(reactor->Setup(), Status::Ok());

    const BlockId stuck = MakeBlock(430);
    std::vector<std::byte> first(kBlock);
    FillPattern(first.data(), first.size(), 0x6b);
    JobDescriptor dump;
    dump.blockIds = {stuck};
    dump.payloads.push_back(WholeBlock(first.data(), first.size()));
    ASSERT_EQ(reactor->Dump(1, std::move(dump)), Status::Ok());
    gate.AwaitHeld(1);
    EXPECT_EQ(reactor->Wait(1), Status::Timeout());
    gate.Open();
    gate.AwaitCrossed(1);
    gate.AwaitClosed(gate.LastFd());

    const BlockId key = MakeBlock(431);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x6c);
    JobDescriptor again;
    again.blockIds = {key};
    again.payloads.push_back(WholeBlock(payload.data(), payload.size()));
    ASSERT_EQ(reactor->Dump(2, std::move(again)), Status::Ok());
    EXPECT_EQ(reactor->Wait(2), Status::Ok());
}

}  // namespace
}  // namespace UC::Store
