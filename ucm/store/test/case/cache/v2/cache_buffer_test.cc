/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "cache/v2/cache_buffer.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <new>
#include <optional>
#include <set>
#include <thread>
#include <type_traits>
#include <vector>

namespace UC::Cache2 {

struct BufferTestAccess {
    static size_t TotalSize(size_t bucketCount, size_t lockCount, size_t slotCount,
                            bool backendOnly = false)
    {
        return CtrlLayout::TotalSize(bucketCount, lockCount, slotCount, backendOnly);
    }

    static void Init(Buffer& buffer, void* memory, size_t rankCount, size_t slotsPerRank,
                     size_t bucketCount, size_t lockCount, bool backendOnly = false)
    {
        auto& layout = buffer.ctrl_.Layout();
        layout.Bind(memory, rankCount, slotsPerRank, bucketCount, lockCount, backendOnly);
        layout.InitHeader(4096);
        layout.InitSlotRange(0);
        buffer.myRank_ = 0;
        buffer.rankCount_ = rankCount;
        buffer.slotsPerRank_ = slotsPerRank;
        buffer.slotSize_ = 4096;
        buffer.shardsPerBlock_ = 1;
        buffer.bucketCount_ = bucketCount;
        buffer.reservedSlots_ = 0;
    }

    static size_t ReferenceCount(Buffer& buffer, const Detail::BlockId& blockId, size_t offset)
    {
        auto iBucket = buffer.HashKey(blockId, offset);
        auto& layout = buffer.ctrl_.Layout();
        auto iNode = buffer.Lookup(layout, iBucket, blockId, offset);
        return iNode == kInvalid
                   ? kInvalid
                   : layout.SlotMetaArr()[iNode].reference.load(std::memory_order_acquire);
    }

    static void InitRank(Buffer& buffer, size_t rank)
    {
        buffer.ctrl_.Layout().InitSlotRange(rank);
        buffer.myRank_ = rank;
    }

    static void Attach(Buffer& buffer, void* memory, size_t rankCount, size_t slotsPerRank,
                       size_t bucketCount, size_t lockCount, size_t rank, bool backendOnly = false)
    {
        auto& layout = buffer.ctrl_.Layout();
        layout.Bind(memory, rankCount, slotsPerRank, bucketCount, lockCount, backendOnly);
        if (rank != kInvalid) { layout.InitSlotRange(rank); }
        buffer.myRank_ = rank;
        buffer.rankCount_ = rankCount;
        buffer.slotsPerRank_ = slotsPerRank;
        buffer.slotSize_ = 4096;
        buffer.shardsPerBlock_ = 1;
        buffer.bucketCount_ = bucketCount;
        buffer.reservedSlots_ = 0;
    }

    static size_t TryAcquireSlot(Buffer& buffer, const Detail::BlockId& blockId, size_t offset,
                                 size_t attempts, bool& owner, size_t preferredRank = kInvalid)
    {
        return buffer.TryAcquireSlot(blockId, offset, false, attempts, owner, preferredRank);
    }

    static void Release(Buffer& buffer, size_t slot) { buffer.Release(slot); }

    static void MarkReady(Buffer& buffer, size_t slot) { buffer.MarkReady(slot); }

    static CtrlLayout& Layout(Buffer& buffer) { return buffer.ctrl_.Layout(); }

    static size_t BucketOf(Buffer& buffer, const Detail::BlockId& blockId, size_t offset = 0)
    {
        return buffer.HashKey(blockId, offset);
    }

    static void SetShardsPerBlock(Buffer& buffer, size_t count) { buffer.shardsPerBlock_ = count; }

    static size_t FindSlot(Buffer& buffer, const Detail::BlockId& blockId, size_t offset)
    {
        auto iBucket = buffer.HashKey(blockId, offset);
        return buffer.Lookup(buffer.ctrl_.Layout(), iBucket, blockId, offset);
    }
};

namespace {

static_assert(!std::is_default_constructible_v<Buffer::Handle>);
static_assert(!std::is_constructible_v<Buffer::Handle, Buffer*, size_t, bool>);
static_assert(!std::is_constructible_v<bool, Buffer::Handle>);
static_assert(!std::is_copy_constructible_v<Buffer::Handle>);
static_assert(std::is_nothrow_move_constructible_v<Buffer::Handle>);
static_assert(std::is_nothrow_move_assignable_v<Buffer::Handle>);

Detail::BlockId MakeBlockId(uint32_t value)
{
    Detail::BlockId block;
    block.fill(static_cast<std::byte>(0));
    std::memcpy(block.data(), &value, sizeof(value));
    return block;
}

Buffer::Handle AcquireHandle(Buffer& buffer, const Detail::BlockId& blockId, size_t offset,
                             bool allowReserved = false, size_t preferredRank = kInvalid)
{
    auto res = buffer.Get(blockId, offset, allowReserved, preferredRank);
    EXPECT_TRUE(res.HasValue());
    return std::move(res).Value();
}

class Cache2BufferTest : public testing::Test {
protected:
    static constexpr size_t kRanks{1};
    static constexpr size_t kSlotsPerRank{128};
    static constexpr size_t kBuckets{128};
    static constexpr size_t kLocks{64};

    size_t bytes_{BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks* kSlotsPerRank)};
    void* memory_{::operator new(bytes_, std::align_val_t{64})};
    Buffer buffer_;

    void SetUp() override
    {
        BufferTestAccess::Init(buffer_, memory_, kRanks, kSlotsPerRank, kBuckets, kLocks);
    }

    void TearDown() override { ::operator delete(memory_, std::align_val_t{64}); }
};

class Cache2BackendOnlyBufferTest : public testing::Test {
protected:
    static constexpr size_t kRanks{2};
    static constexpr size_t kSlots{8};
    static constexpr size_t kBuckets{16};
    static constexpr size_t kLocks{8};
    using State = CtrlLayout::SlotMeta::State;
    static constexpr auto kNoWait = std::chrono::milliseconds{0};

    size_t bytes_{BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks* kSlots, true)};
    void* memory_{::operator new(bytes_, std::align_val_t{64})};
    Buffer rank0_;
    Buffer rank1_;

    void SetUp() override
    {
        BufferTestAccess::Init(rank0_, memory_, kRanks, kSlots, kBuckets, kLocks, true);
        BufferTestAccess::Attach(rank1_, memory_, kRanks, kSlots, kBuckets, kLocks, 1, true);
    }

    void TearDown() override { ::operator delete(memory_, std::align_val_t{64}); }
};

TEST_F(Cache2BackendOnlyBufferTest, SkipsOldReadyAndSharesResultWithLateRank)
{
    const auto block = MakeBlockId(900);
    const auto load = MakeBlockId(41);
    const auto nextLoad = MakeBlockId(42);
    auto old = AcquireHandle(rank0_, block, 0);
    old.MarkReady();
    const auto early = rank1_.Get(block, 0, true, 0, kNoWait, load);
    ASSERT_FALSE(early);
    EXPECT_EQ(early.Error(), Status::Timeout());

    size_t slot;
    {
        auto fill = rank0_.Get(block, 0, true, 0, kNoWait, load);
        ASSERT_TRUE(fill);
        EXPECT_TRUE(fill.Value().Owner());
        EXPECT_EQ(fill.Value().Segment(), 0);
        slot = fill.Value().SlotIndex();
        EXPECT_NE(slot, old.SlotIndex());
        EXPECT_EQ(fill.Value().GetState(), State::Loading);
        fill.Value().MarkReady();
    }

    auto peer = rank1_.Get(block, 0, true, 0, kNoWait, load);
    ASSERT_TRUE(peer);
    EXPECT_FALSE(peer.Value().Owner());
    EXPECT_EQ(peer.Value().SlotIndex(), slot);
    EXPECT_EQ(peer.Value().GetState(), State::Ready);

    auto next = rank0_.Get(block, 0, true, 0, kNoWait, nextLoad);
    ASSERT_TRUE(next);
    EXPECT_TRUE(next.Value().Owner());
    EXPECT_EQ(next.Value().GetState(), State::Loading);
    EXPECT_NE(next.Value().SlotIndex(), slot);
    EXPECT_EQ(old.GetState(), State::Ready);
}

TEST_F(Cache2BackendOnlyBufferTest, DistinctLoadsGetSeparateSlotsForTheSameShard)
{
    const auto block = MakeBlockId(901);
    const auto loadA = MakeBlockId(41);
    const auto loadB = MakeBlockId(42);
    auto fillA = rank0_.Get(block, 0, true, 0, kNoWait, loadA);
    ASSERT_TRUE(fillA);
    ASSERT_TRUE(fillA.Value().Owner());
    const auto earlyB = rank0_.Get(block, 0, true, 1, kNoWait, loadB);
    ASSERT_FALSE(earlyB);
    EXPECT_EQ(earlyB.Error(), Status::Timeout());

    auto fillB = rank1_.Get(block, 0, true, 1, kNoWait, loadB);
    ASSERT_TRUE(fillB);
    ASSERT_TRUE(fillB.Value().Owner());
    EXPECT_NE(fillA.Value().SlotIndex(), fillB.Value().SlotIndex());
    EXPECT_EQ(fillA.Value().GetState(), State::Loading);
    EXPECT_EQ(fillB.Value().GetState(), State::Loading);

    auto peerA = rank1_.Get(block, 0, true, 0, kNoWait, loadA);
    auto peerB = rank0_.Get(block, 0, true, 1, kNoWait, loadB);
    ASSERT_TRUE(peerA);
    ASSERT_TRUE(peerB);
    EXPECT_FALSE(peerA.Value().Owner());
    EXPECT_FALSE(peerB.Value().Owner());
    EXPECT_EQ(peerA.Value().SlotIndex(), fillA.Value().SlotIndex());
    EXPECT_EQ(peerB.Value().SlotIndex(), fillB.Value().SlotIndex());
    fillA.Value().MarkReady();
    fillB.Value().MarkReady();
}

TEST_F(Cache2BackendOnlyBufferTest, PreallocationRespectsPreferredRankAndLoad)
{
    const auto block = MakeBlockId(902);
    const auto load = MakeBlockId(41);
    rank1_.Prealloc(block, 1, true, 1, load);
    auto early = rank0_.Get(block, 1, true, 1, kNoWait, load);
    ASSERT_FALSE(early);
    EXPECT_EQ(early.Error(), Status::Timeout());

    auto fill = rank1_.Get(block, 1, true, 1, kNoWait, load);
    ASSERT_TRUE(fill);
    EXPECT_TRUE(fill.Value().Owner());
    EXPECT_EQ(fill.Value().Segment(), 1);
    auto peer = rank0_.Get(block, 1, true, 1, kNoWait, load);
    ASSERT_TRUE(peer);
    EXPECT_FALSE(peer.Value().Owner());
    EXPECT_EQ(peer.Value().SlotIndex(), fill.Value().SlotIndex());
}

TEST_F(Cache2BufferTest, LayerOffsetsUseDevelopHashMixAndSeparateBuckets)
{
    constexpr size_t kLayers{78};
    const auto block = MakeBlockId(78);
    const auto h1 = Detail::BlockIdHasher{}(block);
    constexpr auto goldenSection = 0x9e3779b97f4a7c15ULL;
    std::set<size_t> buckets;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        const auto h2 = std::hash<size_t>{}(layer);
        const auto expected = (h1 ^ (h2 + goldenSection + (h1 << 6) + (h1 >> 2))) % kBuckets;
        const auto bucket = BufferTestAccess::BucketOf(buffer_, block, layer);
        EXPECT_EQ(bucket, expected) << "layer " << layer;
        buckets.insert(bucket);
    }
    EXPECT_EQ(buckets.size(), kLayers);
}

TEST_F(Cache2BufferTest, LayerwisePreallocAndHitsRetainDistinctSlots)
{
    constexpr size_t kLayers{78};
    const auto block = MakeBlockId(79);
    std::vector<size_t> slots;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        buffer_.Prealloc(block, layer);
        ASSERT_FALSE(buffer_.Exist(block, layer));
        EXPECT_NE(BufferTestAccess::FindSlot(buffer_, block, layer), kInvalid);
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, layer), 0);
        auto handle = AcquireHandle(buffer_, block, layer);
        EXPECT_TRUE(handle.Owner());
        handle.MarkReady();
        ASSERT_TRUE(buffer_.Exist(block, layer));
        slots.push_back(handle.SlotIndex());
        EXPECT_EQ(BufferTestAccess::Layout(buffer_).SlotMetaArr()[handle.SlotIndex()].hash.load(),
                  BufferTestAccess::BucketOf(buffer_, block, layer));
    }
    const std::set<size_t> distinctSlots(slots.begin(), slots.end());
    EXPECT_EQ(distinctSlots.size(), kLayers);
    EXPECT_FALSE(buffer_.Exist(block, kLayers));
    for (size_t layer = 0; layer < kLayers; ++layer) {
        buffer_.Prealloc(block, layer);
        auto handle = AcquireHandle(buffer_, block, layer);
        EXPECT_FALSE(handle.Owner());
        EXPECT_EQ(handle.GetState(), CtrlLayout::SlotMeta::State::Ready);
        EXPECT_EQ(handle.SlotIndex(), slots[layer]);
    }
}

TEST_F(Cache2BufferTest, TouchMarksAllLayerBucketsWithoutTouchingAnotherBlock)
{
    constexpr size_t kLayers{78};
    BufferTestAccess::SetShardsPerBlock(buffer_, kLayers);
    const auto block = MakeBlockId(80);
    const auto otherBlock = MakeBlockId(81);
    std::vector<size_t> slots;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        auto handle = AcquireHandle(buffer_, block, layer);
        handle.MarkReady();
        slots.push_back(handle.SlotIndex());
    }
    size_t otherSlot;
    {
        auto handle = AcquireHandle(buffer_, otherBlock, 0);
        handle.MarkReady();
        otherSlot = handle.SlotIndex();
    }
    auto* meta = BufferTestAccess::Layout(buffer_).SlotMetaArr();
    for (const auto slot : slots) { meta[slot].accessed.store(0); }
    meta[otherSlot].accessed.store(0);

    buffer_.Touch(&block, 1);
    for (const auto slot : slots) {
        EXPECT_EQ(meta[slot].accessed.load(), 1);
        EXPECT_EQ(meta[slot].reference.load(), 0);
        EXPECT_EQ(meta[slot].state.load(), CtrlLayout::SlotMeta::State::Ready);
    }
    EXPECT_EQ(meta[otherSlot].accessed.load(), 0);
}

TEST_F(Cache2BufferTest, TouchHandlesMissingLayersAndEmptyInputs)
{
    BufferTestAccess::SetShardsPerBlock(buffer_, 78);
    const auto block = MakeBlockId(82);
    const auto missing = MakeBlockId(83);
    size_t slot;
    {
        auto handle = AcquireHandle(buffer_, block, 37);
        handle.MarkReady();
        slot = handle.SlotIndex();
    }
    auto& meta = BufferTestAccess::Layout(buffer_).SlotMetaArr()[slot];
    meta.accessed.store(0);
    buffer_.Touch(nullptr, 1);
    buffer_.Touch(&block, 0);
    buffer_.Touch(&missing, 1);
    EXPECT_EQ(meta.accessed.load(), 0);
    buffer_.Touch(&block, 1);
    EXPECT_EQ(meta.accessed.load(), 1);
}

TEST_F(Cache2BufferTest, PreallocLeavesOwnerElectionForDemandGet)
{
    auto block = MakeBlockId(1);
    buffer_.Prealloc(block, 0);
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);

    auto owner = AcquireHandle(buffer_, block, 0);
    EXPECT_TRUE(owner.Owner());
    EXPECT_EQ(owner.GetState(), CtrlLayout::SlotMeta::State::Loading);

    auto reader = AcquireHandle(buffer_, block, 0);
    EXPECT_FALSE(reader.Owner());
    owner.MarkReady();
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, ConcurrentPreallocAndDemandElectExactlyOneOwner)
{
    constexpr size_t kThreads{16};
    constexpr size_t kRounds{64};

    for (size_t round = 0; round < kRounds; ++round) {
        auto block = MakeBlockId(static_cast<uint32_t>(round + 100));
        std::atomic<bool> start{false};
        std::atomic<size_t> owners{0};
        std::atomic<size_t> acquired{0};
        std::thread prealloc([&] {
            while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            buffer_.Prealloc(block, 0);
        });
        std::vector<std::thread> loads;
        loads.reserve(kThreads);
        for (size_t i = 0; i < kThreads; ++i) {
            loads.emplace_back([&] {
                while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
                auto handle = AcquireHandle(buffer_, block, 0);
                acquired.fetch_add(1, std::memory_order_relaxed);
                if (handle.Owner()) {
                    owners.fetch_add(1, std::memory_order_relaxed);
                    handle.MarkReady();
                }
            });
        }
        start.store(true, std::memory_order_release);
        prealloc.join();
        for (auto& load : loads) { load.join(); }
        EXPECT_EQ(acquired.load(std::memory_order_relaxed), kThreads) << "round " << round;
        EXPECT_EQ(owners.load(std::memory_order_relaxed), 1) << "round " << round;
    }
}

TEST_F(Cache2BufferTest, ExistDoesNotStealPreallocatedOwner)
{
    auto block = MakeBlockId(2);
    buffer_.Prealloc(block, 0);
    ASSERT_FALSE(buffer_.Exist(block, 0));
    EXPECT_NE(BufferTestAccess::FindSlot(buffer_, block, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);

    auto owner = AcquireHandle(buffer_, block, 0);
    EXPECT_TRUE(owner.Owner());
    EXPECT_FALSE(buffer_.Exist(block, 0));
    owner.MarkReady();
    EXPECT_TRUE(buffer_.Exist(block, 0));
}

TEST_F(Cache2BufferTest, ExistMatchesOnlyReadySlots)
{
    auto preallocBlock = MakeBlockId(20);
    auto loadingBlock = MakeBlockId(21);
    auto failedBlock = MakeBlockId(22);
    auto readyBlock = MakeBlockId(23);

    buffer_.Prealloc(preallocBlock, 0);
    auto loading = AcquireHandle(buffer_, loadingBlock, 0);
    {
        auto failed = AcquireHandle(buffer_, failedBlock, 0);
        failed.MarkFailed();
    }
    {
        auto ready = AcquireHandle(buffer_, readyBlock, 0);
        ready.MarkReady();
    }

    auto* meta = BufferTestAccess::Layout(buffer_).SlotMetaArr();
    const auto failedSlot = BufferTestAccess::FindSlot(buffer_, failedBlock, 0);
    ASSERT_NE(failedSlot, kInvalid);
    meta[failedSlot].accessed.store(0, std::memory_order_relaxed);

    EXPECT_FALSE(buffer_.Exist(preallocBlock, 0));
    EXPECT_FALSE(buffer_.Exist(loadingBlock, 0));
    EXPECT_FALSE(buffer_.Exist(failedBlock, 0));
    EXPECT_EQ(meta[failedSlot].accessed.load(std::memory_order_relaxed), 0);
    EXPECT_TRUE(buffer_.Exist(readyBlock, 0));
}

TEST_F(Cache2BufferTest, AbandonedOwnerPublishesFailureAndCanRetry)
{
    auto block = MakeBlockId(3);
    {
        std::optional<Buffer::Handle> reader;
        {
            auto owner = AcquireHandle(buffer_, block, 0);
            reader.emplace(AcquireHandle(buffer_, block, 0));
            EXPECT_TRUE(owner.Owner());
            EXPECT_FALSE(reader->Owner());
        }
        EXPECT_EQ(reader->GetState(), CtrlLayout::SlotMeta::State::Failed);
    }

    auto retry = AcquireHandle(buffer_, block, 0);
    EXPECT_TRUE(retry.Owner());
    EXPECT_EQ(retry.GetState(), CtrlLayout::SlotMeta::State::Loading);
    retry.MarkReady();
    EXPECT_EQ(retry.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, MoveTransfersReferenceWithoutAbandoningOwner)
{
    auto block = MakeBlockId(4);
    {
        auto source = AcquireHandle(buffer_, block, 0);
        {
            auto moved = std::move(source);
            EXPECT_TRUE(moved.Owner());
            EXPECT_EQ(moved.GetState(), CtrlLayout::SlotMeta::State::Loading);
            EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 1);
            moved.MarkReady();
        }
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);
    }
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);
    auto reader = AcquireHandle(buffer_, block, 0);
    EXPECT_FALSE(reader.Owner());
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, MoveAssignmentAbandonsOldOwnerAndTransfersNewReference)
{
    auto oldBlock = MakeBlockId(5);
    auto newBlock = MakeBlockId(6);
    auto reader = [&] {
        auto destination = AcquireHandle(buffer_, oldBlock, 0);
        auto observer = AcquireHandle(buffer_, oldBlock, 0);
        auto source = AcquireHandle(buffer_, newBlock, 0);
        destination = std::move(source);
        EXPECT_EQ(observer.GetState(), CtrlLayout::SlotMeta::State::Failed);
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, oldBlock, 0), 1);
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, newBlock, 0), 1);
        EXPECT_TRUE(destination.Owner());
        destination.MarkReady();
        return observer;
    }();
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, newBlock, 0), 0);
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Failed);
}

TEST_F(Cache2BufferTest, GetWaitsForPinnedSlotAndReturnsAnAcquiredHandle)
{
    std::vector<Buffer::Handle> pinned;
    pinned.reserve(kSlotsPerRank);
    for (uint32_t value = 0; value < kSlotsPerRank; ++value) {
        pinned.push_back(AcquireHandle(buffer_, MakeBlockId(value), 0));
        pinned.back().MarkReady();
    }

    auto releasedSlot = pinned.back().SlotIndex();
    auto block = MakeBlockId(1000);
    std::promise<void> started;
    auto entered = started.get_future();
    auto pending = std::async(std::launch::async, [&] {
        started.set_value();
        return AcquireHandle(buffer_, block, 0);
    });
    entered.wait();
    EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    pinned.pop_back();

    auto handle = pending.get();
    EXPECT_EQ(handle.SlotIndex(), releasedSlot);
    EXPECT_TRUE(handle.Owner());
    EXPECT_EQ(handle.GetState(), CtrlLayout::SlotMeta::State::Loading);
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 1);
    handle.MarkReady();
}

TEST_F(Cache2BufferTest, GetTimesOutWhenAllSlotsArePinned)
{
    std::vector<Buffer::Handle> pinned;
    pinned.reserve(kSlotsPerRank);
    for (uint32_t value = 0; value < kSlotsPerRank; ++value) {
        pinned.push_back(AcquireHandle(buffer_, MakeBlockId(value), 0));
        pinned.back().MarkReady();
    }

    auto res = buffer_.Get(MakeBlockId(2000), 0, false, kInvalid, std::chrono::milliseconds(20));
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::Timeout());
}

TEST(Cache2BufferPartitionTest, ClockEvictsOnlyInsideLocalRankAndHonorsSecondChanceAndPins)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::InitRank(buffer, 1);

    {
        std::optional<Buffer::Handle> pinned;
        for (uint32_t value = 1; value <= kSlotsPerRank; ++value) {
            auto handle = AcquireHandle(buffer, MakeBlockId(value), 0);
            EXPECT_GE(handle.SlotIndex(), kSlotsPerRank);
            EXPECT_LT(handle.SlotIndex(), kRanks * kSlotsPerRank);
            EXPECT_TRUE(handle.Owner());
            handle.MarkReady();
            if (value == 1) { pinned.emplace(std::move(handle)); }
        }

        auto replacement = AcquireHandle(buffer, MakeBlockId(100), 0);
        EXPECT_EQ(replacement.SlotIndex(), kSlotsPerRank + 1);
        EXPECT_TRUE(replacement.Owner());
        replacement.MarkReady();
        EXPECT_FALSE(buffer.Exist(MakeBlockId(2), 0));

        ASSERT_TRUE(pinned.has_value());
        EXPECT_EQ(pinned->SlotIndex(), kSlotsPerRank);
        EXPECT_EQ(pinned->GetState(), CtrlLayout::SlotMeta::State::Ready);
        EXPECT_TRUE(buffer.Exist(MakeBlockId(1), 0));
        for (size_t i = 0; i < kSlotsPerRank; ++i) {
            auto& meta = BufferTestAccess::Layout(buffer).SlotMetaArr()[i];
            EXPECT_EQ(meta.reference.load(std::memory_order_relaxed), 0);
            EXPECT_EQ(meta.hash.load(std::memory_order_relaxed), kInvalid);
        }
    }
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, PreferredRankClaimsPreallocatedKeyInItsOwnSegment)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1000);
    rank1.Prealloc(block, 0, false, 1);

    bool owner = false;
    auto wrongRank = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    EXPECT_EQ(wrongRank, kInvalid);

    auto slot = BufferTestAccess::TryAcquireSlot(rank1, block, 0, 1, owner, 1);
    ASSERT_NE(slot, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_GE(slot, kSlotsPerRank);
    EXPECT_LT(slot, kRanks * kSlotsPerRank);
    BufferTestAccess::MarkReady(rank1, slot);

    auto reader = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    ASSERT_EQ(reader, slot);
    EXPECT_FALSE(owner);
    BufferTestAccess::Release(rank0, reader);
    BufferTestAccess::Release(rank1, slot);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, PreallocRunsOnlyOnPreferredRank)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1001);
    rank0.Prealloc(block, 0, false, 1);
    EXPECT_EQ(BufferTestAccess::FindSlot(rank0, block, 0), kInvalid);
    rank1.Prealloc(block, 0, false, 1);
    const auto slot = BufferTestAccess::FindSlot(rank0, block, 0);
    EXPECT_GE(slot, kSlotsPerRank);
    EXPECT_LT(slot, kRanks * kSlotsPerRank);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, NonPreferredRankCanObserveFailedSlotWithoutTakingOwnership)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1002);
    {
        auto failedOwner = AcquireHandle(rank1, block, 0, false, 1);
        ASSERT_TRUE(failedOwner.Owner());
        failedOwner.MarkFailed();
    }

    EXPECT_FALSE(rank0.Exist(block, 0));
    bool owner = true;
    auto slot = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    ASSERT_NE(slot, kInvalid);
    EXPECT_FALSE(owner);
    EXPECT_EQ(BufferTestAccess::Layout(rank0).SlotMetaArr()[slot].state.load(),
              CtrlLayout::SlotMeta::State::Failed);
    BufferTestAccess::Release(rank0, slot);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, NonPreferredRankGetTimesOutWhenPreferredRankNeverCreatesSlot)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto res = rank0.Get(MakeBlockId(1003), 0, true, 1, std::chrono::milliseconds(20));
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::Timeout());
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferLockTest, CrossStripeMigrationRollsBackAndCanRetry)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{1};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto oldBlock = MakeBlockId(1);
    auto oldBucket = BufferTestAccess::BucketOf(buffer, oldBlock);
    auto& layout = BufferTestAccess::Layout(buffer);
    Detail::BlockId newBlock;
    bool foundDifferentStripe = false;
    for (uint32_t value = 2; value < 4096; ++value) {
        auto candidate = MakeBlockId(value);
        if (layout.LockOf(BufferTestAccess::BucketOf(buffer, candidate)) !=
            layout.LockOf(oldBucket)) {
            newBlock = candidate;
            foundDifferentStripe = true;
            break;
        }
    }
    ASSERT_TRUE(foundDifferentStripe);

    size_t slot;
    {
        auto old = AcquireHandle(buffer, oldBlock, 0);
        old.MarkReady();
        slot = old.SlotIndex();
    }
    layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);

    auto* oldLock = layout.LockOf(oldBucket);
    oldLock->Lock();
    bool owner = false;
    auto failed = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    EXPECT_EQ(failed, kInvalid);
    EXPECT_EQ(layout.SlotMetaArr()[slot].reference.load(std::memory_order_acquire), 0);
    EXPECT_EQ(layout.SlotMetaArr()[slot].hash.load(std::memory_order_acquire), oldBucket);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), slot);
    oldLock->Unlock();

    layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);
    auto replacement = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    ASSERT_NE(replacement, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_EQ(replacement, slot);
    BufferTestAccess::MarkReady(buffer, replacement);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), slot);

    BufferTestAccess::Release(buffer, replacement);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferOptimisticTest, ReadyHitSucceedsWhileBucketStripeIsLocked)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto block = MakeBlockId(200);
    size_t slot;
    {
        auto owner = AcquireHandle(buffer, block, 0);
        owner.MarkReady();
        slot = owner.SlotIndex();
    }

    auto& layout = BufferTestAccess::Layout(buffer);
    auto* lock = layout.LockOf(BufferTestAccess::BucketOf(buffer, block));
    lock->Lock();
    bool owner = true;
    auto hit = BufferTestAccess::TryAcquireSlot(buffer, block, 0, 1, owner);
    lock->Unlock();
    ASSERT_NE(hit, kInvalid);
    EXPECT_FALSE(owner);
    EXPECT_EQ(hit, slot);
    EXPECT_EQ(layout.SlotMetaArr()[hit].state.load(std::memory_order_acquire),
              CtrlLayout::SlotMeta::State::Ready);

    BufferTestAccess::Release(buffer, hit);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferOptimisticTest, PinnedHitPreventsSlotReconfigurationUntilRelease)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{1};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto oldBlock = MakeBlockId(300);
    auto newBlock = MakeBlockId(301);
    {
        auto owner = AcquireHandle(buffer, oldBlock, 0);
        owner.MarkReady();
    }

    bool owner = true;
    auto pinned = BufferTestAccess::TryAcquireSlot(buffer, oldBlock, 0, 1, owner);
    ASSERT_NE(pinned, kInvalid);
    EXPECT_FALSE(owner);
    auto& meta = BufferTestAccess::Layout(buffer).SlotMetaArr()[pinned];
    meta.accessed.store(0, std::memory_order_relaxed);
    auto blocked = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 2, owner);
    EXPECT_EQ(blocked, kInvalid);
    EXPECT_NE(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), kInvalid);

    auto slot = pinned;
    BufferTestAccess::Release(buffer, pinned);
    meta.accessed.store(0, std::memory_order_relaxed);
    auto replacement = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    ASSERT_NE(replacement, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_EQ(replacement, slot);
    BufferTestAccess::MarkReady(buffer, replacement);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), slot);

    BufferTestAccess::Release(buffer, replacement);
    ::operator delete(memory, std::align_val_t{64});
}

TEST_F(Cache2BufferTest, ResetUnlinksReadySlotsUntilTheyAreRefilled)
{
    auto blockId = MakeBlockId(0x51u);
    bool owner = false;
    auto slot = BufferTestAccess::TryAcquireSlot(buffer_, blockId, 0, 8, owner);
    ASSERT_NE(slot, kInvalid);
    ASSERT_TRUE(owner);
    BufferTestAccess::MarkReady(buffer_, slot);
    BufferTestAccess::Release(buffer_, slot);
    ASSERT_TRUE(buffer_.Exist(blockId, 0));
    ASSERT_NE(BufferTestAccess::FindSlot(buffer_, blockId, 0), kInvalid);

    buffer_.Reset();

    ASSERT_FALSE(buffer_.Exist(blockId, 0));
    ASSERT_EQ(BufferTestAccess::FindSlot(buffer_, blockId, 0), kInvalid);
    auto& layout = BufferTestAccess::Layout(buffer_);
    auto& meta = layout.SlotMetaArr()[slot];
    EXPECT_EQ(layout.Buckets()[BufferTestAccess::BucketOf(buffer_, blockId)].load(), kInvalid);
    EXPECT_EQ(meta.hash.load(), kInvalid);
    EXPECT_EQ(meta.prev.load(), kInvalid);
    EXPECT_EQ(meta.next.load(), kInvalid);
    EXPECT_EQ(meta.reference.load(), 0);
    EXPECT_EQ(meta.accessed.load(), 0);

    bool ownerAfterReset = false;
    auto slotAfterReset = BufferTestAccess::TryAcquireSlot(buffer_, blockId, 0, 8, ownerAfterReset);
    ASSERT_NE(slotAfterReset, kInvalid);
    ASSERT_TRUE(ownerAfterReset);
    BufferTestAccess::MarkReady(buffer_, slotAfterReset);
    BufferTestAccess::Release(buffer_, slotAfterReset);
    ASSERT_TRUE(buffer_.Exist(blockId, 0));
}

TEST_F(Cache2BufferTest, ResetPreservesPinnedSlotsAndTheirCompletion)
{
    const auto block = MakeBlockId(0x52u);
    auto owner = AcquireHandle(buffer_, block, 0);
    auto reader = AcquireHandle(buffer_, block, 0);
    const auto slot = owner.SlotIndex();
    auto& meta = BufferTestAccess::Layout(buffer_).SlotMetaArr()[slot];
    ASSERT_EQ(meta.reference.load(), 2);

    buffer_.Reset();

    EXPECT_EQ(meta.reference.load(), 2);
    EXPECT_EQ(owner.GetState(), CtrlLayout::SlotMeta::State::Loading);
    EXPECT_EQ(meta.hash.load(), kInvalid);
    EXPECT_FALSE(buffer_.Exist(block, 0));
    owner.MarkReady();
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Ready);
    EXPECT_FALSE(buffer_.Exist(block, 0));

    auto replacement = AcquireHandle(buffer_, block, 0);
    EXPECT_TRUE(replacement.Owner());
    EXPECT_NE(replacement.SlotIndex(), slot);
    replacement.MarkReady();
    EXPECT_TRUE(buffer_.Exist(block, 0));
    EXPECT_EQ(meta.reference.load(), 2);
}

TEST_F(Cache2BufferTest, RepeatedResetAndRefillLeaveNoStaleBucketLinks)
{
    constexpr size_t kKeys{4};
    std::vector<Detail::BlockId> blocks;
    const auto bucket = BufferTestAccess::BucketOf(buffer_, MakeBlockId(0));
    for (uint32_t value = 0; blocks.size() < kKeys; ++value) {
        auto block = MakeBlockId(value);
        if (BufferTestAccess::BucketOf(buffer_, block) == bucket) { blocks.push_back(block); }
    }
    auto& layout = BufferTestAccess::Layout(buffer_);
    for (size_t round = 0; round < 64; ++round) {
        for (const auto& block : blocks) {
            auto handle = AcquireHandle(buffer_, block, 0);
            ASSERT_TRUE(handle.Owner());
            handle.MarkReady();
        }
        buffer_.Reset();
        for (size_t i = 0; i < layout.BucketCount(); ++i) {
            ASSERT_EQ(layout.Buckets()[i].load(), kInvalid) << "round " << round;
        }
        for (size_t i = 0; i < layout.SlotCount(); ++i) {
            const auto& meta = layout.SlotMetaArr()[i];
            ASSERT_EQ(meta.hash.load(), kInvalid);
            ASSERT_EQ(meta.prev.load(), kInvalid);
            ASSERT_EQ(meta.next.load(), kInvalid);
            ASSERT_EQ(meta.reference.load(), 0);
        }
    }
}

TEST(Cache2BufferResetTest, SchedulerObserverClearsEveryRankPartition)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    const auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    {
        Buffer rank0, rank1, observer;
        BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
        BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);
        BufferTestAccess::Attach(observer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks,
                                 kInvalid);
        const auto block0 = MakeBlockId(0x53u);
        const auto block1 = MakeBlockId(0x54u);
        {
            auto first = AcquireHandle(rank0, block0, 0);
            auto second = AcquireHandle(rank1, block1, 0);
            first.MarkReady();
            second.MarkReady();
            EXPECT_EQ(first.Segment(), 0);
            EXPECT_EQ(second.Segment(), 1);
        }
        ASSERT_TRUE(observer.Exist(block0, 0));
        ASSERT_TRUE(observer.Exist(block1, 0));

        observer.Reset();

        EXPECT_FALSE(rank0.Exist(block0, 0));
        EXPECT_FALSE(rank1.Exist(block1, 0));
        const auto& layout = BufferTestAccess::Layout(observer);
        for (size_t i = 0; i < layout.BucketCount(); ++i) {
            EXPECT_EQ(layout.Buckets()[i].load(), kInvalid);
        }
    }
    ::operator delete(memory, std::align_val_t{64});
}

TEST_F(Cache2BufferTest, ConcurrentResetAndRefillPreserveBucketLinks)
{
    std::atomic<bool> start{false};
    std::thread writer([&] {
        while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        for (uint32_t round = 0; round < 2048; ++round) {
            auto handle = AcquireHandle(buffer_, MakeBlockId(round % 32), 0);
            handle.MarkReady();
        }
    });
    start.store(true, std::memory_order_release);
    for (size_t round = 0; round < 256; ++round) { buffer_.Reset(); }
    writer.join();
    buffer_.Reset();

    auto& layout = BufferTestAccess::Layout(buffer_);
    for (size_t i = 0; i < layout.BucketCount(); ++i) {
        EXPECT_EQ(layout.Buckets()[i].load(), kInvalid);
    }
    for (size_t i = 0; i < layout.SlotCount(); ++i) {
        const auto& meta = layout.SlotMetaArr()[i];
        EXPECT_EQ(meta.hash.load(), kInvalid);
        EXPECT_EQ(meta.prev.load(), kInvalid);
        EXPECT_EQ(meta.next.load(), kInvalid);
        EXPECT_EQ(meta.reference.load(), 0);
    }
}

}  // namespace
}  // namespace UC::Cache2
