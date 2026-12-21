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
#include "cache/cache_buffer.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <thread>
#include <vector>
#include "cache/policy/replacement_policy.h"
#include "cache/policy/replacement_policy_registry.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {
namespace {

using LoadHandle = CacheBuffer::LoadHandle;
using HandleState = CacheBuffer::HandleState;

constexpr std::size_t kSlotSize = 256;
/* The mapping layer only guarantees physical pages, never their content:
 * every pool starts from pages full of garbage. */
constexpr std::byte kGarbage{0xA5};

BlockId KeyOf(uint64_t seed)
{
    BlockId key;
    std::memcpy(key.bytes.data(), &seed, sizeof(seed));
    const uint64_t mirror = ~seed;
    std::memcpy(key.bytes.data() + sizeof(seed), &mirror, sizeof(mirror));
    return key;
}

std::vector<std::byte> PatternOf(uint64_t round)
{
    std::vector<std::byte> pattern(kSlotSize);
    uint64_t word = round ^ 0xc0ffee11b0a7ba5eull;
    for (std::size_t offset = 0; offset + sizeof(word) <= pattern.size(); offset += sizeof(word)) {
        std::memcpy(pattern.data() + offset, &word, sizeof(word));
    }
    return pattern;
}

std::unique_ptr<ReplacementPolicy> MakeLru()
{
    auto created = ReplacementPolicyRegistry::Instance().Create("lru");
    if (!created.HasValue()) { return nullptr; }
    return std::unique_ptr<ReplacementPolicy>(*created);
}

/* Suggests victims in a scripted order; used to exercise the claim-time
 * re-checks of the eviction path. */
class ScriptedVictimPolicy final : public ReplacementPolicy {
public:
    Status OnSetup(std::uint32_t) override { return Status::Ok(); }
    Expected<std::uint32_t> SelectVictim(PinnedView) override
    {
        if (next_ < script_.size()) { return script_[next_++]; }
        return Status::NoSpace();
    }
    void Script(std::initializer_list<std::uint32_t> suggestions)
    {
        script_.assign(suggestions);
        next_ = 0;
    }

private:
    std::vector<std::uint32_t> script_;
    std::size_t next_ = 0;
};

template <typename Pred>
bool WaitFor(Pred pred, std::chrono::milliseconds budget = std::chrono::milliseconds{5000})
{
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) { return true; }
        std::this_thread::sleep_for(std::chrono::microseconds{100});
    }
    return pred();
}

class CacheBufferTest : public testing::Test {
protected:
    void SetUpPool(uint32_t nSlot, std::size_t slotSize)
    {
        nSlot_ = nSlot;
        slotSize_ = slotSize;
        metaSize_ = CacheBuffer::RequiredMetaSize(nSlot);
        dataSize_ = CacheBuffer::RequiredDataSize(nSlot, slotSize);
        meta_ = static_cast<std::byte*>(::operator new(metaSize_, std::align_val_t{64}));
        data_ = static_cast<std::byte*>(::operator new(dataSize_, std::align_val_t{64}));
        std::fill_n(meta_, metaSize_, kGarbage);
        std::fill_n(data_, dataSize_, kGarbage);
    }

    void TearDown() override
    {
        ::operator delete(meta_, std::align_val_t{64});
        ::operator delete(data_, std::align_val_t{64});
    }

    BlockId KeyOf(uint64_t seed) const { return UC::Store::KeyOf(seed); }

    /* Publishes one block through the full window discipline: the
     * reservation, the fill it demands, and the conclusion. */
    void Publish(CacheBuffer& scheduler, CacheBuffer& worker, const BlockId& key)
    {
        ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
        auto acquired = worker.AcquireLoad(key);
        ASSERT_TRUE(acquired.HasValue());
        acquired.Value().MarkReady();
        ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    }

    /* The slot index a handle's data pointer sits at: slot memory is the
     * data region at fixed stride. */
    uint32_t SlotIndexOf(const void* slotData) const
    {
        const std::ptrdiff_t offset = static_cast<const std::byte*>(slotData) - data_;
        return static_cast<uint32_t>(offset / static_cast<std::ptrdiff_t>(slotSize_));
    }

    std::byte* meta_ = nullptr;
    std::byte* data_ = nullptr;
    std::size_t metaSize_ = 0;
    std::size_t dataSize_ = 0;
    uint32_t nSlot_ = 0;
    std::size_t slotSize_ = 0;
};

TEST_F(CacheBufferTest, CreateRejectsInvalidArguments)
{
    SetUpPool(4, kSlotSize);
    EXPECT_FALSE(CacheBuffer::Create(nullptr, data_, 4, kSlotSize).HasValue());
    EXPECT_FALSE(CacheBuffer::Create(meta_, nullptr, 4, kSlotSize).HasValue());
    EXPECT_FALSE(CacheBuffer::Create(meta_, data_, 0, kSlotSize).HasValue());
    EXPECT_FALSE(CacheBuffer::Create(meta_, data_, 4, 0).HasValue());
    EXPECT_FALSE(
        CacheBuffer::Create(static_cast<std::byte*>(meta_) + 1, data_, 4, kSlotSize).HasValue());
    EXPECT_TRUE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());
}

TEST_F(CacheBufferTest, CreateInitializesGarbageAndRejectsReinitialization)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    /* The data region carries block content only; initialization never
     * touches it. */
    EXPECT_EQ(data_[0], kGarbage);
    EXPECT_EQ(data_[dataSize_ - 1], kGarbage);

    /* An initialized pool is never initialized again. */
    EXPECT_FALSE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());

    /* The rejected re-initialization left the pool intact. */
    const BlockId key = KeyOf(1);
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    Publish(*created, *opened, key);
    EXPECT_TRUE(created->Exist(key));
}

TEST_F(CacheBufferTest, OpenWaitsForAnInFlightCreate)
{
    SetUpPool(4, kSlotSize);
    std::thread creator([this] {
        std::this_thread::sleep_for(std::chrono::milliseconds{150});
        auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
        EXPECT_TRUE(created.HasValue());
    });
    /* The region is garbage: not published, so the attach must wait for
     * the create above to publish rather than fail outright. */
    auto opened = CacheBuffer::Open(meta_, data_);
    creator.join();
    ASSERT_TRUE(opened.HasValue());
    EXPECT_FALSE(opened->Exist(KeyOf(1)));
}

TEST_F(CacheBufferTest, LoadWindowFlowPublishesAndServesReaders)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(1);
    EXPECT_FALSE(scheduler.Exist(key));
    EXPECT_EQ(worker.AcquireLoad(key).Error(), Status::NotFound());

    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    EXPECT_FALSE(scheduler.Exist(key)); /* filling blocks are invisible */

    auto acquired = worker.AcquireLoad(key);
    ASSERT_TRUE(acquired.HasValue());
    LoadHandle owner = *acquired;
    EXPECT_TRUE(owner.Owner());
    EXPECT_EQ(owner.GetState(), HandleState::Pending);
    std::memcpy(owner.Data(), PatternOf(1).data(), kSlotSize);
    owner.MarkReady();
    EXPECT_EQ(owner.GetState(), HandleState::Ready);

    /* The fill notification never changes metadata visibility. */
    EXPECT_FALSE(scheduler.Exist(key));
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));

    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    LoadHandle reader = *reading;
    EXPECT_FALSE(reader.Owner());
    EXPECT_EQ(reader.GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reader.Data(), PatternOf(1).data(), kSlotSize), 0);

    /* Handles are passive views: copies read the same slot. */
    LoadHandle copy = reader;
    EXPECT_EQ(copy.GetState(), HandleState::Ready);
    EXPECT_EQ(copy.Data(), reader.Data());

    /* A read window on a published block only pins it. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    EXPECT_TRUE(scheduler.Exist(key));
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));

    /* Finishing without an open window is a caller bug. */
    EXPECT_EQ(scheduler.FinishLoad(key, true), Status::InvalidParam());
}

TEST_F(CacheBufferTest, AcquireSingleFlightYieldsExactlyOneOwner)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(42);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());

    constexpr int kThreads = 16;
    std::atomic<int> owners{0};
    std::atomic<int> waiters{0};
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&] {
            auto acquired = worker.AcquireLoad(key);
            if (!acquired.HasValue()) {
                ++failures;
                return;
            }
            LoadHandle handle = *acquired;
            if (handle.Owner()) {
                ++owners;
                std::memcpy(handle.Data(), PatternOf(42).data(), kSlotSize);
                handle.MarkReady();
            } else {
                ++waiters;
                if (!WaitFor([&] { return handle.GetState() == HandleState::Ready; })) {
                    ++failures;
                    return;
                }
                if (std::memcmp(handle.Data(), PatternOf(42).data(), kSlotSize) != 0) {
                    ++failures;
                    return;
                }
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(owners.load(), 1);
    EXPECT_EQ(waiters.load(), kThreads - 1);
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, JoinedWindowsConcludeWhenTheLastCloses)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(7);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success()); /* the reserving window */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success()); /* the joined window */

    auto first = worker.AcquireLoad(key);
    auto second = worker.AcquireLoad(key);
    ASSERT_TRUE(first.HasValue());
    ASSERT_TRUE(second.HasValue());
    EXPECT_TRUE(first->Owner());
    EXPECT_FALSE(second->Owner());
    std::memcpy(first->Data(), PatternOf(7).data(), kSlotSize);
    first->MarkReady();
    ASSERT_TRUE(WaitFor([&] { return second->GetState() == HandleState::Ready; }));
    EXPECT_EQ(std::memcmp(second->Data(), PatternOf(7).data(), kSlotSize), 0);

    /* The reservation outlives the first closing window: a slot is never
     * torn down while another window on it is still open. */
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_FALSE(scheduler.Exist(key));
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, FailedLoadFreesTheSlotAndResetsNotification)
{
    SetUpPool(2, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 2, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    /* The filler occupies the other slot, so the pool is full. */
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(4)).Success());
    auto acquired = worker.AcquireLoad(key);
    ASSERT_TRUE(acquired.HasValue());
    LoadHandle owner = *acquired;
    owner.MarkFailed();
    EXPECT_EQ(owner.GetState(), HandleState::Failed);

    ASSERT_TRUE(scheduler.FinishLoad(key, false).Success());
    EXPECT_FALSE(scheduler.Exist(key));
    EXPECT_EQ(worker.AcquireLoad(key).Error(), Status::NotFound());

    /* The freed slot re-reserves with a fresh notification round: no
     * stale failure survives the slot's reuse. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    auto again = worker.AcquireLoad(key);
    ASSERT_TRUE(again.HasValue());
    EXPECT_TRUE(again->Owner()); /* the claim was reset as well */
    EXPECT_EQ(again->GetState(), HandleState::Pending);
    EXPECT_EQ(again->Data(),
              owner.Data()); /* the pool is full, so the freed slot is the only one left */
    ASSERT_TRUE(scheduler.FinishLoad(key, false).Success());
}

TEST_F(CacheBufferTest, FreedSlotWaitsBehindOtherFreeSlots)
{
    SetUpPool(3, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 3, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId keyA = KeyOf(1);
    const BlockId keyB = KeyOf(2);
    const BlockId keyD = KeyOf(3);
    const BlockId keyE = KeyOf(4);

    ASSERT_TRUE(scheduler.PrepareLoad(keyA).Success());
    ASSERT_TRUE(scheduler.PrepareLoad(keyB).Success());
    ASSERT_TRUE(scheduler.FinishLoad(keyA, false).Success());

    ASSERT_TRUE(scheduler.PrepareLoad(keyD).Success());
    auto acquiredD = worker.AcquireLoad(keyD);
    ASSERT_TRUE(acquiredD.HasValue());
    const std::size_t slotD =
        static_cast<std::size_t>(static_cast<const std::byte*>(acquiredD->Data()) - data_) /
        kSlotSize;
    EXPECT_EQ(slotD, 2);

    ASSERT_TRUE(scheduler.FinishLoad(keyB, false).Success());
    ASSERT_TRUE(scheduler.FinishLoad(keyD, false).Success());
    ASSERT_TRUE(scheduler.PrepareLoad(keyE).Success());
    auto acquiredE = worker.AcquireLoad(keyE);
    ASSERT_TRUE(acquiredE.HasValue());
    const std::size_t slotE =
        static_cast<std::size_t>(static_cast<const std::byte*>(acquiredE->Data()) - data_) /
        kSlotSize;
    EXPECT_EQ(slotE, 0);
}

TEST_F(CacheBufferTest, DumpWindowsPublishFilterAndInvalidate)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    /* Seed a published block through a load window. */
    const BlockId key = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    auto seeding = worker.AcquireLoad(key);
    ASSERT_TRUE(seeding.HasValue());
    std::memcpy(seeding->Data(), PatternOf(1).data(), kSlotSize);
    seeding->MarkReady();
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));

    /* A re-dump of a published block opens no window: the block never
     * stops being visible or readable. */
    EXPECT_EQ(scheduler.PrepareDump(key), Status::DuplicateKey());
    EXPECT_TRUE(scheduler.Exist(key));
    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    EXPECT_EQ(reading->GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reading->Data(), PatternOf(1).data(), kSlotSize), 0);

    /* A failed write invalidates its fresh block. A failed write never
     * concludes: the window is released by its own false conclusion
     * alone. */
    const BlockId doomed = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareDump(doomed).Success());
    auto staged = worker.AcquireDump(doomed);
    ASSERT_TRUE(staged.HasValue());
    ASSERT_TRUE(scheduler.FinishDump(doomed, false).Success());
    EXPECT_FALSE(scheduler.Exist(doomed));
    EXPECT_EQ(worker.AcquireLoad(doomed).Error(), Status::NotFound());

    /* A fresh block dumped through a write window publishes likewise. */
    const BlockId fresh = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareDump(fresh).Success());
    auto writing2 = worker.AcquireDump(fresh);
    ASSERT_TRUE(writing2.HasValue());
    std::memcpy(writing2->Data(), PatternOf(2).data(), kSlotSize);
    writing2->Conclude();
    ASSERT_TRUE(scheduler.FinishDump(fresh, true).Success());
    EXPECT_TRUE(scheduler.Exist(fresh));
}

TEST_F(CacheBufferTest, APublishedBlockSurvivesARedumpPreparation)
{
    SetUpPool(2, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 2, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(1);
    Publish(scheduler, worker, key);

    /* The re-dump preparation opens no window: a read flow that saw the
     * block reads it right through the call. */
    EXPECT_EQ(scheduler.PrepareDump(key), Status::DuplicateKey());
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    EXPECT_EQ(reading->GetState(), HandleState::Ready);
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, AWriteWindowAdmitsManyWriters)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(9);
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());

    /* Every acquirer receives its own writing Handle: no single flight,
     * no Owner -- the window itself is the exclusion. */
    auto first = worker.AcquireDump(key);
    auto second = worker.AcquireDump(key);
    ASSERT_TRUE(first.HasValue());
    ASSERT_TRUE(second.HasValue());

    /* Each column refuses the other's reservation: a write window's
     * content is nobody's to read until the window publishes, and an
     * unwritten block yields nothing to write. */
    EXPECT_EQ(worker.AcquireLoad(key).Error(), Status::NotFound());
    EXPECT_EQ(worker.AcquireDump(KeyOf(99)).Error(), Status::NotFound());
    EXPECT_EQ(worker.AcquireLoad(KeyOf(99)).Error(), Status::NotFound());

    /* Two writers, disjoint offsets, each concludes its own bytes. */
    std::memcpy(first->Data(), PatternOf(1).data(), kSlotSize / 2);
    std::memcpy(static_cast<std::byte*>(second->Data()) + kSlotSize / 2,
                PatternOf(2).data() + kSlotSize / 2, kSlotSize / 2);
    first->Conclude();
    second->Conclude();

    ASSERT_TRUE(scheduler.FinishDump(key, true).Success());
    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    EXPECT_EQ(reading->GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reading->Data(), PatternOf(1).data(), kSlotSize / 2), 0);
    EXPECT_EQ(std::memcmp(static_cast<const std::byte*>(reading->Data()) + kSlotSize / 2,
                          PatternOf(2).data() + kSlotSize / 2, kSlotSize / 2),
              0);
}

TEST_F(CacheBufferTest, ConcludingTwiceIsTheRoundsIdempotentNoOp)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(10);
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());
    auto first = worker.AcquireDump(key);
    auto second = worker.AcquireDump(key);
    ASSERT_TRUE(first.HasValue());
    ASSERT_TRUE(second.HasValue());

    std::memcpy(first->Data(), PatternOf(1).data(), kSlotSize);
    /* Interleaved and repeated conclusions all land on the one flip of
     * the round; whichever lands last publishes every writer's bytes. */
    first->Conclude();
    second->Conclude();
    first->Conclude();
    second->Conclude();

    ASSERT_TRUE(scheduler.FinishDump(key, true).Success());
    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    EXPECT_EQ(reading->GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reading->Data(), PatternOf(1).data(), kSlotSize), 0);
}

TEST_F(CacheBufferTest, AStaleWriterCannotCorruptTheNextRound)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    /* The writing Handle of a window the Scheduler will give up on. */
    const BlockId abandoned = KeyOf(11);
    ASSERT_TRUE(scheduler.PrepareDump(abandoned).Success());
    /* Fillers occupy the other slots, so the pool is full. */
    for (uint64_t seed = 21; seed <= 23; ++seed) {
        ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(seed)).Success());
    }
    auto first = worker.AcquireDump(abandoned);
    ASSERT_TRUE(first.HasValue());

    /* Timeout: the Scheduler concludes the window and frees the slot. */
    ASSERT_TRUE(scheduler.FinishDump(abandoned, false).Success());
    EXPECT_FALSE(scheduler.Exist(abandoned));

    /* The pool is full, so the next reservation -- this time a read's --
     * takes the freed slot back. */
    const BlockId fresh = KeyOf(12);
    ASSERT_TRUE(scheduler.PrepareLoad(fresh).Success());
    auto taken = worker.AcquireLoad(fresh);
    ASSERT_TRUE(taken.HasValue());
    LoadHandle owner = *taken;
    ASSERT_TRUE(owner.Owner());
    EXPECT_EQ(owner.GetState(), HandleState::Pending);

    /* The stale writer's late conclusion must not touch the new round's
     * word. */
    first->Conclude();
    EXPECT_EQ(owner.GetState(), HandleState::Pending);

    /* The new round concludes normally. */
    std::memcpy(owner.Data(), PatternOf(12).data(), kSlotSize);
    owner.MarkReady();
    EXPECT_EQ(owner.GetState(), HandleState::Ready);
    ASSERT_TRUE(scheduler.FinishLoad(fresh, true).Success());
    EXPECT_TRUE(scheduler.Exist(fresh));
}

TEST_F(CacheBufferTest, AnUnconcludedWriteLeavesNoResidueForTheNextRound)
{
    SetUpPool(2, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 2, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    /* A write that never concluded: the failure leg drops the Handle
     * without a flip, and the window's false conclusion frees the slot
     * with the notification word still mid-round. */
    const BlockId key = KeyOf(13);
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());
    /* The filler occupies the other slot, so the pool is full. */
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(14)).Success());
    auto abandoned = worker.AcquireDump(key);
    ASSERT_TRUE(abandoned.HasValue());
    std::memcpy(abandoned->Data(), PatternOf(1).data(), kSlotSize);
    ASSERT_TRUE(scheduler.FinishDump(key, false).Success());
    EXPECT_FALSE(scheduler.Exist(key));

    /* The freed slot re-reserves for the next write: the reservation
     * reset clears whatever the abandoned round left in the word. */
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());
    auto writing = worker.AcquireDump(key);
    ASSERT_TRUE(writing.HasValue());
    EXPECT_EQ(writing->Data(),
              abandoned->Data()); /* the pool is full, so the freed slot is the only one left */
    std::memcpy(writing->Data(), PatternOf(13).data(), kSlotSize);
    writing->Conclude();
    ASSERT_TRUE(scheduler.FinishDump(key, true).Success());

    auto reading = worker.AcquireLoad(key);
    ASSERT_TRUE(reading.HasValue());
    EXPECT_EQ(reading->GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reading->Data(), PatternOf(13).data(), kSlotSize), 0);
}

TEST_F(CacheBufferTest, WindowOverlapsAreRejected)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;

    const BlockId key = KeyOf(1);
    const BlockId other = KeyOf(2);

    /* A write never overlaps a load window. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    EXPECT_EQ(scheduler.PrepareDump(key), Status::DuplicateKey());
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());

    /* A write never overlaps a read window either. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    EXPECT_EQ(scheduler.PrepareDump(key), Status::DuplicateKey());
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());

    /* Neither a load nor a write overlaps an open write window, and the
     * wrong finish is rejected. */
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());
    EXPECT_EQ(scheduler.PrepareLoad(key), Status::InvalidParam());
    EXPECT_EQ(scheduler.PrepareDump(key), Status::DuplicateKey());
    EXPECT_EQ(scheduler.FinishLoad(key, true), Status::InvalidParam());
    ASSERT_TRUE(scheduler.FinishDump(key, true).Success());

    EXPECT_EQ(scheduler.FinishDump(key, true), Status::InvalidParam());

    /* Finishes without any window are caller bugs. */
    ASSERT_TRUE(scheduler.PrepareLoad(other).Success());
    EXPECT_EQ(scheduler.FinishDump(other, true), Status::InvalidParam());
    ASSERT_TRUE(scheduler.FinishLoad(other, true).Success());
    EXPECT_EQ(scheduler.FinishLoad(other, true), Status::InvalidParam());
    EXPECT_EQ(scheduler.FinishLoad(KeyOf(99), true), Status::InvalidParam());
    EXPECT_EQ(scheduler.FinishDump(KeyOf(99), true), Status::InvalidParam());
}

TEST_F(CacheBufferTest, PresentSeesEveryFormThePoolHolds)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId filling = KeyOf(1);
    const BlockId writing = KeyOf(2);
    const BlockId published = KeyOf(3);
    const BlockId absent = KeyOf(4);

    ASSERT_TRUE(scheduler.PrepareLoad(filling).Success());
    ASSERT_TRUE(scheduler.PrepareDump(writing).Success());
    Publish(scheduler, worker, published);

    EXPECT_FALSE(scheduler.Exist(filling));
    EXPECT_TRUE(scheduler.Present(filling));    // inside an open read window
    EXPECT_TRUE(scheduler.Present(writing));    // inside an open write window
    EXPECT_TRUE(scheduler.Present(published));  // visible
    EXPECT_FALSE(scheduler.Present(absent));
}

TEST_F(CacheBufferTest, AnUnpairedSuccessClaimFreesInsteadOfPublishing)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;

    const BlockId key = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    // A success claim with no concluded fill behind it: the notification
    // word, not the caller's word, decides the reservation's fate.
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_FALSE(scheduler.Exist(key));

    // The freed slot serves the next reservation cleanly.
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    Publish(scheduler, *opened, key);
    EXPECT_TRUE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, ALateTrueClaimCannotReviveAFailedFill)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());  // joins the fill
    auto acquired = worker.AcquireLoad(key);
    ASSERT_TRUE(acquired.HasValue());
    acquired.Value().MarkFailed();

    // The fill's own verdict lands first; the late out-of-order success
    // claim closes the last window, and the slot must not publish.
    ASSERT_TRUE(scheduler.FinishLoad(key, false).Success());
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_FALSE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, AnUnconcludedWriteClaimedTrueFreesTheReservation)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;

    const BlockId key = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareDump(key).Success());
    // No writer ever concluded: the claim of success frees the slot
    // instead of publishing the slot's stale bytes.
    ASSERT_TRUE(scheduler.FinishDump(key, true).Success());
    EXPECT_FALSE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, EvictionFollowsRecencyAndTouch)
{
    SetUpPool(4, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* Fill the pool: K1..K4 publish in admission order. */
    for (uint64_t seed = 1; seed <= 4; ++seed) { Publish(scheduler, worker, KeyOf(seed)); }
    /* The first-admitted block is the first victim. */
    Publish(scheduler, worker, KeyOf(5));
    EXPECT_FALSE(scheduler.Exist(KeyOf(1)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));

    /* Touch promotes a block past its peers. */
    scheduler.Touch(KeyOf(2));
    Publish(scheduler, worker, KeyOf(6));
    EXPECT_FALSE(scheduler.Exist(KeyOf(3)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));

    scheduler.Touch(KeyOf(2));
    Publish(scheduler, worker, KeyOf(7));
    EXPECT_FALSE(scheduler.Exist(KeyOf(4)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));
}

TEST_F(CacheBufferTest, PinnedWindowsAreNeverEvicted)
{
    SetUpPool(4, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    for (uint64_t seed = 1; seed <= 4; ++seed) { Publish(scheduler, worker, KeyOf(seed)); }

    /* A read window on K2 shields it while the pool turns over. */
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(2)).Success());
    Publish(scheduler, worker, KeyOf(5));
    EXPECT_FALSE(scheduler.Exist(KeyOf(1)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));

    /* With every visible block pinned there is no victim at all. */
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(3)).Success());
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(4)).Success());
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(5)).Success());
    EXPECT_EQ(scheduler.PrepareLoad(KeyOf(8)), Status::NoSpace());

    /* Closing one window frees exactly its block for eviction. */
    ASSERT_TRUE(scheduler.FinishLoad(KeyOf(4), true).Success());
    Publish(scheduler, worker, KeyOf(8));
    EXPECT_FALSE(scheduler.Exist(KeyOf(4)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));
}

TEST_F(CacheBufferTest, StaleVictimSuggestionsYieldRetry)
{
    SetUpPool(4, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());
    ScriptedVictimPolicy policy;
    auto opened = CacheBuffer::Open(meta_, data_, &policy, 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    for (uint64_t seed = 1; seed <= 4; ++seed) { Publish(scheduler, worker, KeyOf(seed)); }
    /* Publish order fixes the slots: K4 holds slot 3; a read window pins it. */
    ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(4)).Success());

    /* A policy that only ever suggests the pinned slot cannot evict. */
    policy.Script({3, 3, 3, 3, 3, 3, 3, 3, 3});
    EXPECT_EQ(scheduler.PrepareLoad(KeyOf(5)), Status::Retry());

    /* One stale suggestion, then a usable victim. */
    policy.Script({3, 0});
    Publish(scheduler, worker, KeyOf(6));
    EXPECT_FALSE(scheduler.Exist(KeyOf(1))); /* slot 0 was evicted */
    EXPECT_TRUE(scheduler.Exist(KeyOf(4)));  /* the pinned slot survived */
}

TEST_F(CacheBufferTest, PolicylessInstanceCannotEvict)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    for (uint64_t seed = 1; seed <= 4; ++seed) { Publish(scheduler, worker, KeyOf(seed)); }
    EXPECT_EQ(scheduler.PrepareLoad(KeyOf(5)), Status::NoSpace());
    /* The pool is unchanged: an unpinned block stays visible. */
    EXPECT_TRUE(scheduler.Exist(KeyOf(1)));
}

TEST_F(CacheBufferTest, OpenRebuildsTheLocalView)
{
    SetUpPool(4, kSlotSize);
    {
        auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
        ASSERT_TRUE(created.HasValue());
        auto attached = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(attached.HasValue());
        for (uint64_t seed = 1; seed <= 2; ++seed) { Publish(*created, *attached, KeyOf(seed)); }
    } /* the creating instance goes away */

    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto reopened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(reopened.HasValue());
    CacheBuffer& scheduler = *reopened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* Ready blocks survived and are visible again. */
    EXPECT_TRUE(scheduler.Exist(KeyOf(1)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(2)));

    /* Free slots were rebuilt: two more blocks fit without eviction. */
    for (uint64_t seed = 3; seed <= 4; ++seed) { Publish(scheduler, worker, KeyOf(seed)); }

    /* Ready blocks re-entered the policy: the next insert evicts one of
     * the rebuilt blocks -- their original admission order is lost with
     * the dead Scheduler, so either of K1/K2 may go -- while the freshly
     * published ones stay. */
    Publish(scheduler, worker, KeyOf(5));
    EXPECT_TRUE(scheduler.Exist(KeyOf(3)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(4)));
    EXPECT_TRUE(scheduler.Exist(KeyOf(5)));
    EXPECT_NE(scheduler.Exist(KeyOf(1)), scheduler.Exist(KeyOf(2)));
}

TEST_F(CacheBufferTest, ConcurrentRoundsStayConsistent)
{
    constexpr uint32_t kPoolSlots = 8;
    constexpr int kRounds = 24;
    constexpr int kWorkers = 16;

    SetUpPool(kPoolSlots, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, kPoolSlots, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    for (int round = 0; round < kRounds; ++round) {
        const BlockId key = KeyOf(static_cast<uint64_t>(round));
        const auto pattern = PatternOf(static_cast<uint64_t>(round));
        ASSERT_TRUE(scheduler.PrepareLoad(key).Success());

        std::atomic<int> owners{0};
        std::atomic<int> failures{0};
        std::atomic<bool> filled{false};
        std::vector<std::thread> threads;
        for (int i = 0; i < kWorkers; ++i) {
            threads.emplace_back([&] {
                auto acquired = worker.AcquireLoad(key);
                if (!acquired.HasValue()) {
                    ++failures;
                    return;
                }
                LoadHandle handle = *acquired;
                if (handle.Owner()) {
                    ++owners;
                    std::memcpy(handle.Data(), pattern.data(), kSlotSize);
                    handle.MarkReady();
                    /* The fill completion reaches the Scheduler through the
                     * caller's own completion queue, outside the pool. */
                    filled.store(true, std::memory_order_release);
                } else {
                    if (!WaitFor([&] { return handle.GetState() == HandleState::Ready; })) {
                        ++failures;
                        return;
                    }
                    if (std::memcmp(handle.Data(), pattern.data(), kSlotSize) != 0) {
                        ++failures;
                        return;
                    }
                }
            });
        }
        /* The Scheduler concludes only after the fill is known complete;
         * workers of the round finish before the window closes. */
        ASSERT_TRUE(WaitFor([&] { return filled.load(std::memory_order_acquire); }));
        for (auto& thread : threads) { thread.join(); }

        EXPECT_EQ(owners.load(), 1);
        EXPECT_EQ(failures.load(), 0);
        ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
        EXPECT_TRUE(scheduler.Exist(key));
    }
}

TEST_F(CacheBufferTest, RequiredMetaSizeRejectsOutOfRangeSlotCounts)
{
    EXPECT_EQ(CacheBuffer::RequiredMetaSize(0), std::size_t{0});
    EXPECT_EQ(CacheBuffer::RequiredMetaSize((1u << 30) + 1), std::size_t{0});
    EXPECT_GT(CacheBuffer::RequiredMetaSize(1), std::size_t{0});
    EXPECT_GT(CacheBuffer::RequiredMetaSize(1u << 30), std::size_t{0});
}

TEST_F(CacheBufferTest, DeeplyJoinedWindowsConcludeAtTheLastClose)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    const BlockId key = KeyOf(1);
    for (int window = 0; window < 5; ++window) {
        ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    }
    EXPECT_FALSE(scheduler.Exist(key));

    /* The five windows share one fill. */
    auto acquired = worker.AcquireLoad(key);
    ASSERT_TRUE(acquired.HasValue());
    EXPECT_TRUE(acquired.Value().Owner());
    acquired.Value().MarkReady();

    /* Closes arrive in no particular order; only the last one concludes. */
    for (int close = 0; close < 4; ++close) {
        ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
        EXPECT_FALSE(scheduler.Exist(key));
    }
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));
}

TEST_F(CacheBufferTest, TombstoneChurnRebuildsAndStaysConsistent)
{
    constexpr uint32_t kPoolSlots = 32;
    constexpr uint32_t kRounds = 300;

    SetUpPool(kPoolSlots, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, kPoolSlots, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto joined = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(joined.HasValue());
    CacheBuffer& worker = *joined;

    /* Prime every slot with a published block. */
    for (uint32_t k = 0; k < kPoolSlots; ++k) { Publish(scheduler, worker, KeyOf(k)); }
    for (uint32_t k = 0; k < kPoolSlots; ++k) { EXPECT_TRUE(scheduler.Exist(KeyOf(k))); }

    /* Every churn step evicts the least recently admitted block and publishes
     * a fresh one; the tombstone debt crosses the rebuild threshold every few
     * steps, so the index is rebuilt over and over across the churn. */
    const std::atomic<uint64_t>* headerEpoch =
        reinterpret_cast<const std::atomic<uint64_t>*>(meta_ + sizeof(uint64_t));
    const uint64_t epochBefore = headerEpoch->load(std::memory_order_relaxed);
    for (uint32_t round = 0; round < kRounds; ++round) {
        const BlockId key = KeyOf(kPoolSlots + round);
        Publish(scheduler, worker, key);

        if ((round % 50) == 49) {
            /* Exactly the last kPoolSlots admissions stay live. */
            const uint32_t newest = kPoolSlots + round;
            for (uint32_t k = 0; k < kPoolSlots; ++k) {
                EXPECT_TRUE(scheduler.Exist(KeyOf(newest - k)));
            }
            EXPECT_FALSE(scheduler.Exist(KeyOf(newest - kPoolSlots)));
        }
    }
    /* Each rebuild flips the epoch twice, so a churn of hundreds of
     * evictions must have advanced it. */
    EXPECT_GT(headerEpoch->load(std::memory_order_relaxed), epochBefore);

    /* A read-only attach in mid-churn state adopts the rebuilt table without
     * disturbing it: the Scheduler's view stays authoritative. */
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    for (uint32_t k = 0; k < kPoolSlots; ++k) {
        const BlockId key = KeyOf(kPoolSlots + kRounds - 1 - k);
        EXPECT_TRUE(scheduler.Exist(key));
        EXPECT_TRUE(attached->Exist(key));
    }
    EXPECT_FALSE(attached->Exist(KeyOf(0)));
}

TEST_F(CacheBufferTest, RebuildsStayTransparentToConcurrentReaders)
{
    constexpr uint32_t kPoolSlots = 32;
    constexpr int kChurnRounds = 400;
    constexpr int kReaders = 4;

    SetUpPool(kPoolSlots, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, kPoolSlots, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    for (uint32_t k = 0; k < kPoolSlots; ++k) {
        const BlockId key = KeyOf(k);
        ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
        auto acquired = worker.AcquireLoad(key);
        ASSERT_TRUE(acquired.HasValue());
        LoadHandle owner = *acquired;
        ASSERT_TRUE(owner.Owner());
        std::memcpy(owner.Data(), PatternOf(k).data(), kSlotSize);
        owner.MarkReady();
        ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    }
    /* An open read window pins the survivor across the whole churn. */
    const BlockId survivor = KeyOf(7);
    const auto pattern = PatternOf(7);
    ASSERT_TRUE(scheduler.PrepareLoad(survivor).Success());

    std::atomic<bool> stop{false};
    std::atomic<int> misses{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < kReaders; ++i) {
        readers.emplace_back([&] {
            while (!stop.load()) {
                auto acquired = worker.AcquireLoad(survivor);
                if (!acquired.HasValue()) {
                    ++misses; /* FindSlot rides rebuilds out: never legal */
                    continue;
                }
                LoadHandle handle = *acquired;
                EXPECT_EQ(handle.GetState(), HandleState::Ready);
                EXPECT_EQ(std::memcmp(handle.Data(), pattern.data(), kSlotSize), 0);
            }
        });
    }
    for (int round = 0; round < kChurnRounds; ++round) {
        const BlockId key = KeyOf(1000 + round);
        ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
        ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
        std::this_thread::sleep_for(std::chrono::microseconds{100});
    }
    stop.store(true);
    for (auto& reader : readers) { reader.join(); }

    /* The pinned survivor survives every rebuild: no miss is legal. */
    EXPECT_EQ(misses.load(), 0);

    /* With the churn over, the survivor is found with its data intact. */
    auto finalAcquire = worker.AcquireLoad(survivor);
    ASSERT_TRUE(finalAcquire.HasValue());
    EXPECT_EQ(finalAcquire->GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(finalAcquire->Data(), pattern.data(), kSlotSize), 0);
    ASSERT_TRUE(scheduler.FinishLoad(survivor, true).Success());
}

TEST_F(CacheBufferTest, ExistWaitsOutAnInFlightRebuild)
{
    SetUpPool(8, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 8, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* One published key, one absent: absence demands a quiescent table. */
    const BlockId present = KeyOf(3);
    Publish(scheduler, worker, present);
    const BlockId absent = KeyOf(4);

    /* The header epoch word, as the churn test reads it. */
    auto* headerEpoch = reinterpret_cast<std::atomic<uint64_t>*>(meta_ + sizeof(uint64_t));
    ASSERT_EQ(headerEpoch->load(std::memory_order_relaxed), 0);
    headerEpoch->store(1, std::memory_order_release); /* odd: table in flux */

    /* A hit is immediate even mid-rebuild: it never consults the epoch. */
    EXPECT_TRUE(worker.Exist(present));

    std::atomic<bool> flipPending{false};
    std::thread rebuilder([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds{100});
        /* Released before the flip: seeing the quiescent epoch implies
         * seeing the flag. */
        flipPending.store(true, std::memory_order_release);
        headerEpoch->store(2, std::memory_order_release); /* even: quiescent */
    });

    /* The absent verdict waits the window out: it lands with the flip,
     * never before it. */
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(worker.Exist(absent));
    EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count(),
              50);
    EXPECT_TRUE(flipPending.load(std::memory_order_acquire));
    rebuilder.join();

    /* The window is over: both verdicts are immediate again. */
    EXPECT_TRUE(worker.Exist(present));
    EXPECT_FALSE(worker.Exist(absent));
}

TEST_F(CacheBufferTest, StaleOwnerCannotCorruptTheNextRound)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* The single-flight winner of a fill the Scheduler will give up on. */
    const BlockId abandoned = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(abandoned).Success());
    /* Fillers occupy the other slots, so the pool is full. */
    for (uint64_t seed = 3; seed <= 5; ++seed) {
        ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(seed)).Success());
    }
    auto first = worker.AcquireLoad(abandoned);
    ASSERT_TRUE(first.HasValue());
    LoadHandle stale = *first;
    ASSERT_TRUE(stale.Owner());

    /* Timeout: the Scheduler concludes the window and frees the slot. */
    ASSERT_TRUE(scheduler.FinishLoad(abandoned, false).Success());
    EXPECT_FALSE(scheduler.Exist(abandoned));

    /* The pool is full, so the next reservation takes the freed slot back. */
    const BlockId fresh = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(fresh).Success());
    auto taken = worker.AcquireLoad(fresh);
    ASSERT_TRUE(taken.HasValue());
    LoadHandle owner = *taken;
    ASSERT_TRUE(owner.Owner());
    EXPECT_EQ(owner.GetState(), HandleState::Pending);

    /* The stale Owner's late flips must not touch the new round's word. */
    stale.MarkReady();
    stale.MarkFailed();
    EXPECT_EQ(owner.GetState(), HandleState::Pending);

    /* Its own LoadHandle reports the only safe outcome: its round is over. */
    EXPECT_EQ(stale.GetState(), HandleState::Failed);

    /* The new round concludes normally. */
    owner.MarkReady();
    EXPECT_EQ(owner.GetState(), HandleState::Ready);
    ASSERT_TRUE(scheduler.FinishLoad(fresh, true).Success());
    EXPECT_TRUE(scheduler.Exist(fresh));
}

TEST_F(CacheBufferTest, DrainClaimIsASingleFlightReleasedByTheScheduler)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    const BlockId key = KeyOf(1);
    Publish(scheduler, worker, key);

    /* The first claim wins the flight; a later one, from any instance,
     * sees the block as already covered. */
    EXPECT_TRUE(worker.ClaimDrain(key));
    EXPECT_FALSE(worker.ClaimDrain(key));
    EXPECT_FALSE(scheduler.ClaimDrain(key));

    /* The flight ends with the metadata plane's release. */
    scheduler.ReleaseDrain(key);
    EXPECT_TRUE(worker.ClaimDrain(key));

    /* A release of a block nobody holds is a quiet no-op. */
    scheduler.ReleaseDrain(KeyOf(99));
    EXPECT_FALSE(worker.ClaimDrain(KeyOf(99)));
}

TEST_F(CacheBufferTest, DrainClaimAcceptsOnlyAPublishedBlock)
{
    SetUpPool(4, kSlotSize);
    auto created = CacheBuffer::Create(meta_, data_, 4, kSlotSize);
    ASSERT_TRUE(created.HasValue());
    CacheBuffer& scheduler = *created;
    auto opened = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& worker = *opened;

    /* Absent. */
    EXPECT_FALSE(worker.ClaimDrain(KeyOf(1)));

    /* Filling: reserved, not yet concluded. */
    const BlockId filling = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(filling).Success());
    EXPECT_FALSE(worker.ClaimDrain(filling));

    /* Write-reserved. */
    const BlockId writing = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareDump(writing).Success());
    EXPECT_FALSE(worker.ClaimDrain(writing));

    /* Published -- and claimable while pinned by the demotion window's
     * own read window, the exact shape an offload operates in. */
    const BlockId published = KeyOf(4);
    Publish(scheduler, worker, published);
    ASSERT_TRUE(scheduler.PrepareLoad(published).Success());
    EXPECT_TRUE(worker.ClaimDrain(published));
    scheduler.ReleaseDrain(published);
    ASSERT_TRUE(scheduler.FinishLoad(published, true).Success());
}

TEST_F(CacheBufferTest, SlotReuseClearsAStaleDrainClaim)
{
    SetUpPool(4, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 4, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* A claim whose block is then evicted without a release: the pinned
     * fillers occupy the rest of the pool, so the next reservation
     * evicts the block as the only unpinned victim. */
    const BlockId abandoned = KeyOf(1);
    Publish(scheduler, worker, abandoned);
    for (uint64_t seed = 3; seed <= 5; ++seed) {
        ASSERT_TRUE(scheduler.PrepareLoad(KeyOf(seed)).Success());
    }
    EXPECT_TRUE(worker.ClaimDrain(abandoned));

    /* The slot's reuse must not inherit the claim of its previous life. */
    const BlockId fresh = KeyOf(2);
    Publish(scheduler, worker, fresh);
    EXPECT_TRUE(worker.ClaimDrain(fresh));
    EXPECT_FALSE(worker.ClaimDrain(fresh));
}

TEST_F(CacheBufferTest, AFailedFillWithholdsItsSlotUntilTheWindowPasses)
{
    SetUpPool(2, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 2, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    constexpr std::uint64_t kIsolationMs = 400;
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), kIsolationMs);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* The single-flight owner of a fill the Scheduler will give up on. */
    const BlockId failed = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(failed).Success());
    auto inFlight = worker.AcquireLoad(failed);
    ASSERT_TRUE(inFlight.HasValue());
    LoadHandle stale = *inFlight;
    ASSERT_TRUE(stale.Owner());
    void* const staleSlot = stale.Data();

    /* The window concludes with failure: the slot is withheld instead of
     * rejoining the free list. */
    ASSERT_TRUE(scheduler.FinishLoad(failed, false).Success());
    EXPECT_FALSE(scheduler.Exist(failed));
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* The open window on the second slot empties the free list: within
     * the window the withheld slot is unreachable, and nothing is
     * published to evict. */
    const BlockId held = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(held).Success());
    const BlockId fresh = KeyOf(3);
    EXPECT_EQ(scheduler.PrepareLoad(fresh), Status::NoSpace());

    /* The window passes; the empty free list releases the withholding,
     * and the released slot is the only candidate left. */
    std::this_thread::sleep_for(std::chrono::milliseconds(kIsolationMs + 300));
    ASSERT_TRUE(scheduler.PrepareLoad(fresh).Success());
    auto taken = worker.AcquireLoad(fresh);
    ASSERT_TRUE(taken.HasValue());
    LoadHandle owner = *taken;
    ASSERT_TRUE(owner.Owner());
    EXPECT_EQ(owner.Data(), staleSlot);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});

    /* The withheld memory serves a full new round. */
    const auto pattern = PatternOf(3);
    std::memcpy(owner.Data(), pattern.data(), kSlotSize);
    owner.MarkReady();
    ASSERT_TRUE(scheduler.FinishLoad(fresh, true).Success());
    EXPECT_TRUE(scheduler.Exist(fresh));
}

TEST_F(CacheBufferTest, TheFreeListBeatsAnExpiredWithheldSlot)
{
    SetUpPool(3, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 3, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    constexpr std::uint64_t kIsolationMs = 300;
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), kIsolationMs);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* A failed fill withholds slot 0... */
    const BlockId failed = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(failed).Success());
    ASSERT_TRUE(scheduler.FinishLoad(failed, false).Success());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* ...while a successful fill publishes and withholds nothing. */
    const BlockId published = KeyOf(2);
    Publish(scheduler, worker, published);
    EXPECT_TRUE(scheduler.Exist(published));
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* The window passes, yet the free list still owns slot 2: without
     * pressure the withholding stretches past its window. */
    std::this_thread::sleep_for(std::chrono::milliseconds(kIsolationMs + 300));
    const BlockId calm = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareLoad(calm).Success());
    auto calmHandle = worker.AcquireLoad(calm);
    ASSERT_TRUE(calmHandle.HasValue());
    EXPECT_EQ(SlotIndexOf(calmHandle.Value().Data()), 2U);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* Only the empty free list reaches into the withholding. */
    const BlockId needy = KeyOf(4);
    ASSERT_TRUE(scheduler.PrepareLoad(needy).Success());
    auto reused = worker.AcquireLoad(needy);
    ASSERT_TRUE(reused.HasValue());
    EXPECT_EQ(SlotIndexOf(reused.Value().Data()), 0U);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});

    /* Both fresh rounds conclude on their slots. */
    calmHandle.Value().MarkReady();
    ASSERT_TRUE(scheduler.FinishLoad(calm, true).Success());
    const auto pattern = PatternOf(4);
    std::memcpy(reused.Value().Data(), pattern.data(), kSlotSize);
    reused.Value().MarkReady();
    ASSERT_TRUE(scheduler.FinishLoad(needy, true).Success());
    EXPECT_TRUE(scheduler.Exist(calm));
    EXPECT_TRUE(scheduler.Exist(needy));
}

TEST_F(CacheBufferTest, WithheldSlotsLeaveOldestFirstAndCleanReleasesLead)
{
    SetUpPool(3, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 3, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    constexpr std::uint64_t kIsolationMs = 250;
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), kIsolationMs);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* Two failed fills withhold slot 0 first, then slot 1. */
    const BlockId first = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(first).Success());
    ASSERT_TRUE(scheduler.FinishLoad(first, false).Success());
    const BlockId second = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(second).Success());
    ASSERT_TRUE(scheduler.FinishLoad(second, false).Success());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{2});

    /* A write window concluded with failure is not withheld: its slot
     * rejoins the free list at once. */
    const BlockId written = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareDump(written).Success());
    ASSERT_TRUE(scheduler.FinishDump(written, false).Success());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{2});

    /* Both windows have passed by now. The clean release leads the pack:
     * the free list hands it out before any withheld slot. */
    std::this_thread::sleep_for(std::chrono::milliseconds(kIsolationMs + 300));
    const BlockId taker = KeyOf(4);
    ASSERT_TRUE(scheduler.PrepareLoad(taker).Success());
    auto handle = worker.AcquireLoad(taker);
    ASSERT_TRUE(handle.HasValue());
    EXPECT_EQ(SlotIndexOf(handle.Value().Data()), 2U);

    /* With the free list empty, the withheld slots leave oldest first. */
    const BlockId oldest = KeyOf(5);
    ASSERT_TRUE(scheduler.PrepareLoad(oldest).Success());
    auto firstOut = worker.AcquireLoad(oldest);
    ASSERT_TRUE(firstOut.HasValue());
    EXPECT_EQ(SlotIndexOf(firstOut.Value().Data()), 0U);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});
    const BlockId latest = KeyOf(6);
    ASSERT_TRUE(scheduler.PrepareLoad(latest).Success());
    auto secondOut = worker.AcquireLoad(latest);
    ASSERT_TRUE(secondOut.HasValue());
    EXPECT_EQ(SlotIndexOf(secondOut.Value().Data()), 1U);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});
}

TEST_F(CacheBufferTest, AZeroWindowKeepsTheImmediateRecycling)
{
    SetUpPool(2, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 2, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    const BlockId failed = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(failed).Success());
    auto inFlight = worker.AcquireLoad(failed);
    ASSERT_TRUE(inFlight.HasValue());
    void* const staleSlot = inFlight.Value().Data();

    /* A zero window frees at once... */
    ASSERT_TRUE(scheduler.FinishLoad(failed, false).Success());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});

    /* ...so the freed slot is back in circulation without any waiting:
     * one other slot sits ahead of it in the free list, then it is the
     * freed one's turn again. */
    const BlockId filler = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(filler).Success());
    ASSERT_TRUE(scheduler.FinishLoad(filler, false).Success());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});

    const BlockId fresh = KeyOf(3);
    ASSERT_TRUE(scheduler.PrepareLoad(fresh).Success());
    auto taken = worker.AcquireLoad(fresh);
    ASSERT_TRUE(taken.HasValue());
    EXPECT_EQ(taken.Value().Data(), staleSlot);
}

TEST_F(CacheBufferTest, ASuccessfulFillIsNotWithheld)
{
    SetUpPool(2, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 2, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 60000);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    const BlockId key = KeyOf(1);
    Publish(scheduler, worker, key);
    EXPECT_TRUE(scheduler.Exist(key));
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});
}

TEST_F(CacheBufferTest, EvictionNeverClaimsAWithheldSlot)
{
    SetUpPool(3, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 3, kSlotSize).HasValue());
    /* The policy view is scripted stale: it offers slots the pool no
     * longer considers Ready, the way a lagging view would. */
    ScriptedVictimPolicy policy;
    auto opened = CacheBuffer::Open(meta_, data_, &policy, 60000);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* One published block, one withheld slot, and a second publish that
     * consumes the last free slot. */
    const BlockId survivor = KeyOf(1);
    Publish(scheduler, worker, survivor);
    const BlockId failed = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(failed).Success());
    ASSERT_TRUE(scheduler.FinishLoad(failed, false).Success());
    const BlockId latest = KeyOf(3);
    Publish(scheduler, worker, latest);
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* Offering only the withheld slot exhausts the eviction attempts
     * without ever handing it out. */
    policy.Script({1, 1, 1, 1, 1, 1, 1, 1});
    const BlockId needy = KeyOf(4);
    EXPECT_EQ(scheduler.PrepareLoad(needy), Status::Retry());
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});

    /* A Ready slot behind the stale suggestion is the legal victim. */
    policy.Script({1, 0});
    ASSERT_TRUE(scheduler.PrepareLoad(needy).Success());
    auto taken = worker.AcquireLoad(needy);
    ASSERT_TRUE(taken.HasValue());
    EXPECT_EQ(SlotIndexOf(taken.Value().Data()), 0U);
    EXPECT_FALSE(scheduler.Exist(survivor));
    EXPECT_TRUE(scheduler.Exist(latest));
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{1});
}

TEST_F(CacheBufferTest, AReadWindowConcludedWithFailureDropsOnlyThePin)
{
    SetUpPool(2, kSlotSize);
    ASSERT_TRUE(CacheBuffer::Create(meta_, data_, 2, kSlotSize).HasValue());
    auto policy = MakeLru();
    ASSERT_TRUE(policy != nullptr);
    auto opened = CacheBuffer::Open(meta_, data_, policy.get(), 60000);
    ASSERT_TRUE(opened.HasValue());
    CacheBuffer& scheduler = *opened;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheBuffer& worker = *attached;

    /* A published block with known content. */
    const BlockId key = KeyOf(1);
    const auto pattern = PatternOf(1);
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    auto fill = worker.AcquireLoad(key);
    ASSERT_TRUE(fill.HasValue());
    std::memcpy(fill.Value().Data(), pattern.data(), kSlotSize);
    fill.Value().MarkReady();
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());
    EXPECT_TRUE(scheduler.Exist(key));

    /* A joined read window concluded with failure -- the offload shape:
     * only the pin drops, the published block stands. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    ASSERT_TRUE(scheduler.FinishLoad(key, false).Success());
    EXPECT_TRUE(scheduler.Exist(key));
    EXPECT_EQ(scheduler.QuarantineCount(), std::size_t{0});

    /* The block still reads through a fresh window. */
    ASSERT_TRUE(scheduler.PrepareLoad(key).Success());
    auto reader = worker.AcquireLoad(key);
    ASSERT_TRUE(reader.HasValue());
    EXPECT_EQ(reader.Value().GetState(), HandleState::Ready);
    EXPECT_EQ(std::memcmp(reader.Value().Data(), pattern.data(), kSlotSize), 0);
    ASSERT_TRUE(scheduler.FinishLoad(key, true).Success());

    /* And the next reservation still comes from the free list, not from
     * the published slot. */
    const BlockId other = KeyOf(2);
    ASSERT_TRUE(scheduler.PrepareLoad(other).Success());
    auto staged = worker.AcquireLoad(other);
    ASSERT_TRUE(staged.HasValue());
    EXPECT_EQ(SlotIndexOf(staged.Value().Data()), 1U);
}

}  // namespace
}  // namespace UC::Store
