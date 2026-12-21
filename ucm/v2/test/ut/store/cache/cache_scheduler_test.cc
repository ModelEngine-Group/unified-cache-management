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
#include "cache/cache_scheduler.h"
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <unordered_set>
#include <vector>
#include "cache/cache_buffer.h"
#include "cache/cache_config.h"
#include "cache/policy/replacement_policy_registry.h"
#include "status/status.h"
#include "store.h"
#include "type/block.h"
#include "type/dict.h"

namespace UC::Store {
namespace {

constexpr std::uint32_t kSlotCount = 64;
constexpr std::size_t kSlotSize = 256;

BlockId KeyOf(std::uint64_t seed)
{
    BlockId key;
    std::memcpy(key.bytes.data(), &seed, sizeof(seed));
    const std::uint64_t mirror = ~seed;
    std::memcpy(key.bytes.data() + sizeof(seed), &mirror, sizeof(mirror));
    return key;
}

/* A programmable lower store: a hit set, call counters, and failure
 * injection. Its own second verdicts are always false -- the scheduler
 * must derive its prefetchable signal from the hit data alone. */
class MockLowerStore final : public Store {
public:
    Status Setup(const Dict& /*config*/) override { return Status::Ok(); }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        ++lookupCalls;
        std::vector<std::uint8_t> hits(blockIds.size(), 0);
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (present.count(blockIds[i]) != 0) { hits[i] = 1; }
        }
        if (malformed && !hits.empty()) { hits.pop_back(); }
        return {std::move(hits), false};
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override
    {
        ++onPrefixCalls;
        std::int64_t first = -1;
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (present.count(blockIds[i]) == 0) { break; }
            first = static_cast<std::int64_t>(i);
        }
        if (malformedPrefix) { first = static_cast<std::int64_t>(blockIds.size()); }
        return {first, false};
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override
    {
        ++onReverseCalls;
        std::int64_t first = -1;
        for (std::size_t i = blockIds.size(); i-- > 0;) {
            if (present.count(blockIds[i]) != 0) {
                first = static_cast<std::int64_t>(i);
                break;
            }
        }
        if (malformedReverse) { first = static_cast<std::int64_t>(blockIds.size()); }
        return {first, false};
    }

    void Touch(const std::vector<BlockId>& blockIds) override
    {
        ++touchCalls;
        touchedIds = blockIds;
    }

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override
    {
        ++prepareLoadCalls;
        preparedBatches.push_back(blockIds);
        if (failPrepareLoad) { return Status::General("mock lower store: PrepareLoad refused"); }
        return Status::Ok();
    }

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override
    {
        ++finishLoadCalls;
        finishedBatches.emplace_back(blockIds, success);
    }

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override
    {
        ++prepareDumpCalls;
        preparedDumpBatches.push_back(blockIds);
        if (failPrepareDump) { return Status::General("mock lower store: PrepareDump refused"); }
        std::vector<std::uint8_t> mask(blockIds.size(), 1);
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (rejectDump.count(blockIds[i]) != 0) { mask[i] = 0; }
        }
        if (malformedDumpMask && !mask.empty()) { mask.pop_back(); }
        return mask;
    }

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override
    {
        ++finishDumpCalls;
        finishedDumpBatches.emplace_back(blockIds, success);
    }

    Status Load(std::size_t /*jobId*/, JobDescriptor /*job*/) override
    {
        return Status::Unsupported("mock lower store: Load");
    }

    Status Dump(std::size_t /*jobId*/, JobDescriptor /*job*/) override
    {
        return Status::Unsupported("mock lower store: Dump");
    }

    std::vector<std::pair<std::size_t, bool>> GetFinished() override { return {}; }

    Status Wait(std::size_t /*jobId*/) override
    {
        return Status::Unsupported("mock lower store: Wait");
    }

    std::unordered_set<BlockId> present;
    std::unordered_set<BlockId> rejectDump;
    bool malformed{false};
    bool malformedPrefix{false};
    bool malformedReverse{false};
    bool malformedDumpMask{false};
    bool failPrepareLoad{false};
    bool failPrepareDump{false};
    int lookupCalls{0};
    int onPrefixCalls{0};
    int onReverseCalls{0};
    int touchCalls{0};
    int prepareLoadCalls{0};
    int finishLoadCalls{0};
    int prepareDumpCalls{0};
    int finishDumpCalls{0};
    std::vector<BlockId> touchedIds;
    std::vector<std::vector<BlockId>> preparedBatches;
    std::vector<std::pair<std::vector<BlockId>, bool>> finishedBatches;
    std::vector<std::vector<BlockId>> preparedDumpBatches;
    std::vector<std::pair<std::vector<BlockId>, bool>> finishedDumpBatches;
};

class CacheSchedulerTest : public testing::Test {
protected:
    void SetUp() override
    {
        const std::size_t metaSize = CacheBuffer::RequiredMetaSize(kSlotCount);
        const std::size_t dataSize = CacheBuffer::RequiredDataSize(kSlotCount, kSlotSize);
        meta_ = static_cast<std::byte*>(::operator new(metaSize, std::align_val_t{64}));
        data_ = static_cast<std::byte*>(::operator new(dataSize, std::align_val_t{64}));
        std::fill_n(meta_, metaSize, std::byte{0xA5});
        std::fill_n(data_, dataSize, std::byte{0xA5});

        auto initialized = CacheBuffer::Create(meta_, data_, kSlotCount, kSlotSize);
        ASSERT_TRUE(initialized.HasValue());

        auto created = ReplacementPolicyRegistry::Instance().Create("clock");
        ASSERT_TRUE(created.HasValue());
        auto policy = std::unique_ptr<ReplacementPolicy>(*created);

        auto attached = CacheBuffer::Open(meta_, data_, policy.get(), 0);
        ASSERT_TRUE(attached.HasValue());

        CacheConfig cfg;
        cfg.uniqueId = "ut.cache-scheduler";
        cfg.llmRole = "scheduler";
        cfg.nWorker = 1;
        cfg.workerIndex = 0;
        cfg.deviceId = 0;
        cfg.blockSize = kSlotSize;
        cfg.blockTotalNumber = kSlotCount;
        cfg.lowerStore = &lower_;
        scheduler_ = std::make_unique<CacheScheduler>(std::move(attached.Value()),
                                                      std::move(policy), std::move(cfg));

        auto opened = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(opened.HasValue());
        worker_ = std::make_unique<CacheBuffer>(std::move(opened.Value()));
    }

    void TearDown() override
    {
        scheduler_.reset();
        worker_.reset();
        ::operator delete(data_, std::align_val_t{64});
        ::operator delete(meta_, std::align_val_t{64});
    }

    /* Wins the fill of a load-reserved block and publishes its data, the
     * way the filling Worker does. */
    void FillAsWorker(const BlockId& key)
    {
        auto acquired = worker_->AcquireLoad(key);
        ASSERT_TRUE(acquired.HasValue());
        EXPECT_TRUE(acquired.Value().Owner());
        acquired.Value().MarkReady();
    }

    /* Concludes the write of a dump-reserved block, the way the writing
     * Worker does. */
    void ConcludeAsWriter(const BlockId& key)
    {
        auto acquired = worker_->AcquireDump(key);
        ASSERT_TRUE(acquired.HasValue());
        acquired.Value().Conclude();
    }

    /* Publishes a block through a complete write window. */
    void Publish(const BlockId& key)
    {
        ASSERT_TRUE(scheduler_->PrepareDump({key}).HasValue());
        ConcludeAsWriter(key);
        scheduler_->FinishDump({key}, true);
    }

    MockLowerStore lower_;
    std::unique_ptr<CacheScheduler> scheduler_;
    std::unique_ptr<CacheBuffer> worker_;
    std::byte* meta_ = nullptr;
    std::byte* data_ = nullptr;
};

TEST_F(CacheSchedulerTest, LookupCombinesTheLowerStore)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    const BlockId c = KeyOf(3);
    Publish(a);
    Publish(b);

    lower_.present.insert(c);
    auto res = scheduler_->Lookup({a, b, c});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 1, 1}));
    EXPECT_TRUE(res.second);

    lower_.present.clear();
    res = scheduler_->Lookup({a, b, c});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 1, 0}));
    EXPECT_FALSE(res.second);

    // A query with no local miss: the lower store is not even asked.
    res = scheduler_->Lookup({a, b});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 1}));
    EXPECT_FALSE(res.second);

    // An empty query misses nothing, so nothing is prefetchable.
    res = scheduler_->Lookup({});
    EXPECT_TRUE(res.first.empty());
    EXPECT_FALSE(res.second);
    EXPECT_EQ(lower_.lookupCalls, 2);  // one per miss-bearing query only
}

TEST_F(CacheSchedulerTest, LookupDegradesToLocalOnAMalformedLowerVerdict)
{
    const BlockId a = KeyOf(1);
    const BlockId x = KeyOf(9);
    Publish(a);

    lower_.malformed = true;
    lower_.present.insert(x);
    auto res = scheduler_->Lookup({a, x});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 0}));
    EXPECT_FALSE(res.second);
}

TEST_F(CacheSchedulerTest, RunQueriesDegradeToLocalOnAMalformedLowerRun)
{
    const BlockId a = KeyOf(1);
    const BlockId x = KeyOf(9);
    Publish(a);

    lower_.malformedPrefix = true;
    auto prefix = scheduler_->LookupOnPrefix({a, x});
    EXPECT_EQ(prefix.first, 0);  // the local run stops at the miss
    EXPECT_FALSE(prefix.second);

    lower_.malformedReverse = true;
    auto reverse = scheduler_->LookupOnReverse({a, x});
    EXPECT_EQ(reverse.first, 0);
    EXPECT_FALSE(reverse.second);
}

TEST_F(CacheSchedulerTest, LookupOnPrefixWalksTheRunOverBridgedGaps)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    const BlockId c = KeyOf(3);
    const BlockId d = KeyOf(4);
    Publish(a);
    Publish(d);
    // Local verdicts: [a hit, b miss, c miss, d hit]

    lower_.present = {b};
    auto res = scheduler_->LookupOnPrefix({a, b, c, d});
    EXPECT_EQ(res.first, 1);
    EXPECT_TRUE(res.second);  // b bridges inside [0..1]

    lower_.present = {b, c};
    res = scheduler_->LookupOnPrefix({a, b, c, d});
    EXPECT_EQ(res.first, 3);
    EXPECT_TRUE(res.second);

    lower_.present.clear();
    res = scheduler_->LookupOnPrefix({a, b, c, d});
    EXPECT_EQ(res.first, 0);
    EXPECT_FALSE(res.second);

    // An all-local run: nothing bridges, so nothing comes from below.
    res = scheduler_->LookupOnPrefix({a, d});
    EXPECT_EQ(res.first, 1);
    EXPECT_FALSE(res.second);

    // A leading miss only the lower store holds keeps the run going.
    const BlockId x = KeyOf(5);
    lower_.present = {x};
    res = scheduler_->LookupOnPrefix({x, a});
    EXPECT_EQ(res.first, 1);
    EXPECT_TRUE(res.second);

    // A leading miss nothing holds stops the run before it starts.
    lower_.present.clear();
    res = scheduler_->LookupOnPrefix({x, a});
    EXPECT_EQ(res.first, -1);
    EXPECT_FALSE(res.second);

    res = scheduler_->LookupOnPrefix({});
    EXPECT_EQ(res.first, -1);
    EXPECT_FALSE(res.second);
}

TEST_F(CacheSchedulerTest, LookupOnReverseProbesOnlyTheTail)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    const BlockId c = KeyOf(3);
    const BlockId d = KeyOf(4);
    const BlockId e = KeyOf(5);
    Publish(b);
    // Local verdicts: [a miss, b hit, c miss, d miss, e miss]; the deepest
    // local hit is b and only the tail {c, d, e} can push the answer.

    lower_.present = {e};
    auto res = scheduler_->LookupOnReverse({a, b, c, d, e});
    EXPECT_EQ(res.first, 4);
    EXPECT_TRUE(res.second);
    EXPECT_EQ(lower_.onReverseCalls, 1);

    // A hit in the middle of the tail: the answer is that block.
    lower_.present = {c};
    res = scheduler_->LookupOnReverse({a, b, c, d, e});
    EXPECT_EQ(res.first, 2);
    EXPECT_TRUE(res.second);

    // Nothing held below: the deepest local hit answers alone.
    lower_.present.clear();
    res = scheduler_->LookupOnReverse({a, b, c, d, e});
    EXPECT_EQ(res.first, 1);
    EXPECT_FALSE(res.second);

    // The last block cached locally: the lower store is never reached.
    lower_.onReverseCalls = 0;
    Publish(e);
    res = scheduler_->LookupOnReverse({a, b, c, d, e});
    EXPECT_EQ(res.first, 4);
    EXPECT_FALSE(res.second);
    EXPECT_EQ(lower_.onReverseCalls, 0);
}

TEST(CacheSchedulerNoLowerTest, QueriesWithoutALowerStoreStayLocal)
{
    constexpr std::uint32_t slots = 16;
    struct LocalPool {
        void* meta = ::operator new(CacheBuffer::RequiredMetaSize(slots), std::align_val_t{64});
        void* data =
            ::operator new(CacheBuffer::RequiredDataSize(slots, kSlotSize), std::align_val_t{64});
        ~LocalPool()
        {
            ::operator delete(data, std::align_val_t{64});
            ::operator delete(meta, std::align_val_t{64});
        }
    } pool;
    const std::size_t metaSize = CacheBuffer::RequiredMetaSize(slots);
    const std::size_t dataSize = CacheBuffer::RequiredDataSize(slots, kSlotSize);
    std::fill_n(static_cast<std::byte*>(pool.meta), metaSize, std::byte{0xA5});
    std::fill_n(static_cast<std::byte*>(pool.data), dataSize, std::byte{0xA5});
    ASSERT_TRUE(CacheBuffer::Create(pool.meta, pool.data, slots, kSlotSize).HasValue());

    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    ASSERT_TRUE(created.HasValue());
    auto policy = std::unique_ptr<ReplacementPolicy>(*created);
    auto attached = CacheBuffer::Open(pool.meta, pool.data, policy.get(), 0);
    ASSERT_TRUE(attached.HasValue());
    auto worker = CacheBuffer::Open(pool.meta, pool.data);
    ASSERT_TRUE(worker.HasValue());

    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-scheduler.local";
    cfg.llmRole = "scheduler";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 0;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = slots;
    cfg.lowerStore = nullptr;
    CacheScheduler scheduler(std::move(attached.Value()), std::move(policy), std::move(cfg));

    const BlockId a = KeyOf(1);
    ASSERT_TRUE(scheduler.PrepareDump({a}).HasValue());
    auto acquired = worker.Value().AcquireDump(a);
    ASSERT_TRUE(acquired.HasValue());
    acquired.Value().Conclude();
    scheduler.FinishDump({a}, true);
    const BlockId b = KeyOf(2);

    auto res = scheduler.Lookup({a, b});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 0}));
    EXPECT_FALSE(res.second);

    auto prefix = scheduler.LookupOnPrefix({a, b});
    EXPECT_EQ(prefix.first, 0);
    EXPECT_FALSE(prefix.second);

    auto reverse = scheduler.LookupOnReverse({a, b});
    EXPECT_EQ(reverse.first, 0);
    EXPECT_FALSE(reverse.second);

    scheduler.Touch({a, b});  // forwards nowhere; unknown blocks are ignored
}

TEST_F(CacheSchedulerTest, TouchRefreshesLocallyAndForwardsTheWholeArray)
{
    const BlockId a = KeyOf(1);
    const BlockId unknown = KeyOf(7);
    Publish(a);

    scheduler_->Touch({a, unknown});

    EXPECT_EQ(lower_.touchCalls, 1);
    EXPECT_EQ(lower_.touchedIds, (std::vector<BlockId>{a, unknown}));
}

TEST_F(CacheSchedulerTest, LoadWindowLifecyclePublishes)
{
    const BlockId x = KeyOf(11);
    // The lower store holds nothing: the window opens unchallenged anyway.
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{{x}}));

    // The reservation is invisible until the window concludes.
    auto during = scheduler_->Lookup({x});
    EXPECT_EQ(during.first, (std::vector<std::uint8_t>{0}));

    FillAsWorker(x);
    scheduler_->FinishLoad({x}, true);
    EXPECT_EQ(lower_.finishedBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                          {{x}, true}
    }));

    auto after = scheduler_->Lookup({x});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, LoadWindowsJoinAndConcludeSeparately)
{
    const BlockId x = KeyOf(12);
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());  // joins the fill
    // Each query vouches below on its own: two forwarded windows.
    EXPECT_EQ(lower_.preparedBatches.size(), 2U);
    FillAsWorker(x);

    // The reservation stays in place while a joined window is still open.
    scheduler_->FinishLoad({x}, true);
    EXPECT_EQ(lower_.finishLoadCalls, 1);
    auto mid = scheduler_->Lookup({x});
    EXPECT_EQ(mid.first, (std::vector<std::uint8_t>{0}));

    scheduler_->FinishLoad({x}, true);  // the last window publishes
    EXPECT_EQ(lower_.finishLoadCalls, 2);
    auto after = scheduler_->Lookup({x});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, PrepareLoadForwardsOnlyTheMisses)
{
    const BlockId a = KeyOf(14);
    const BlockId x = KeyOf(15);
    Publish(a);  // a hit: the tier below is not its business

    ASSERT_TRUE(scheduler_->PrepareLoad({a, x, x}).Success());
    // Only the invisible occurrences went down, duplicates included.
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{
                                          {x, x}
    }));
    EXPECT_EQ(lower_.prepareLoadCalls, 1);

    FillAsWorker(x);
    scheduler_->FinishLoad({a, x, x}, true);
    // One concluded occurrence for each forwarded one, same verdict.
    EXPECT_EQ(lower_.finishedBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                          {{x, x}, true}
    }));
}

TEST_F(CacheSchedulerTest, AnAllHitBatchStaysLocal)
{
    const BlockId a = KeyOf(18);
    const BlockId b = KeyOf(19);
    Publish(a);
    Publish(b);

    // A batch of hits never reaches below.
    ASSERT_TRUE(scheduler_->PrepareLoad({a, b}).Success());
    EXPECT_EQ(lower_.prepareLoadCalls, 0);
    scheduler_->FinishLoad({a, b}, true);
    EXPECT_EQ(lower_.finishLoadCalls, 0);
}

TEST_F(CacheSchedulerTest, ALowerPrepareRefusalRollsBackAndIsRetriable)
{
    const BlockId a = KeyOf(16);
    const BlockId x = KeyOf(17);
    Publish(a);

    lower_.failPrepareLoad = true;
    const Status st = scheduler_->PrepareLoad({a, x});
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::General());
    // The refusal held no window below: nothing was concluded on either side.
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{{x}}));
    EXPECT_EQ(lower_.finishLoadCalls, 0);

    // a's window rolled back onto a published block: the retry reads it
    // as a hit again.
    lower_.failPrepareLoad = false;
    ASSERT_TRUE(scheduler_->PrepareLoad({a, x}).Success());
    EXPECT_EQ(lower_.prepareLoadCalls, 2);
    FillAsWorker(x);
    scheduler_->FinishLoad({a, x}, true);
}

TEST_F(CacheSchedulerTest, FailedLoadWindowReleasesTheReservation)
{
    const BlockId x = KeyOf(13);
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());
    // The worker abandons the fill; the scheduler concludes with failure.
    auto acquired = worker_->AcquireLoad(x);
    ASSERT_TRUE(acquired.HasValue());
    acquired.Value().MarkFailed();
    scheduler_->FinishLoad({x}, false);
    // The failure verdict is forwarded below with the conclusion.
    EXPECT_EQ(lower_.finishedBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                          {{x}, false}
    }));

    auto res = scheduler_->Lookup({x});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{0}));

    // The slot is back in circulation: a write window takes it.
    ASSERT_TRUE(scheduler_->PrepareDump({x}).HasValue());
    ConcludeAsWriter(x);
    scheduler_->FinishDump({x}, true);
    res = scheduler_->Lookup({x});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, PreparePrefetchWindowsOnlyTheUnknown)
{
    const BlockId published = KeyOf(31);
    const BlockId filling = KeyOf(32);
    const BlockId writing = KeyOf(33);
    const BlockId absent = KeyOf(34);
    Publish(published);
    ASSERT_TRUE(scheduler_->PrepareLoad({filling}).Success());
    ASSERT_TRUE(scheduler_->PrepareDump({writing}).HasValue());

    // Every form of presence filters its candidate out, and duplicates
    // collapse in first-seen order.
    auto accepted = scheduler_->PreparePrefetch({published, filling, absent, absent, writing});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{absent}));
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{{filling}, {absent}}));

    FillAsWorker(absent);
    scheduler_->FinishPrefetch(accepted.Value(), true);
    EXPECT_EQ(lower_.finishedBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                          {{absent}, true}
    }));
    auto res = scheduler_->Lookup({absent});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, APrefetchWindowIsAReadWindowForTheDemandPath)
{
    const BlockId x = KeyOf(36);
    auto accepted = scheduler_->PreparePrefetch({x});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{x}));

    // A demand read over the prefetch window joins it: the fill is
    // shared, and each side vouches below on its own.
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{{x}, {x}}));

    // The conclusions arrive independently: the demand window closes
    // first, the prefetch window last, and only the last one publishes.
    FillAsWorker(x);
    scheduler_->FinishLoad({x}, true);
    EXPECT_EQ(lower_.finishLoadCalls, 1);
    auto mid = scheduler_->Lookup({x});
    EXPECT_EQ(mid.first, (std::vector<std::uint8_t>{0}));

    scheduler_->FinishPrefetch({x}, true);
    EXPECT_EQ(lower_.finishLoadCalls, 2);
    auto after = scheduler_->Lookup({x});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, PreparePrefetchWithoutALowerStoreAcceptsNothing)
{
    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-scheduler.headless";
    cfg.llmRole = "scheduler";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 0;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = kSlotCount;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    ASSERT_TRUE(created.HasValue());
    auto policy = std::unique_ptr<ReplacementPolicy>(*created);
    CacheScheduler headless(std::move(attached.Value()), std::move(policy), std::move(cfg));

    // There is nothing to stage from, so nothing is windowed.
    const BlockId a = KeyOf(35);
    auto accepted = headless.PreparePrefetch({a});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_TRUE(accepted.Value().empty());

    // The block stays free for a plain write.
    ASSERT_TRUE(headless.PrepareDump({a}).HasValue());
}

TEST_F(CacheSchedulerTest, ALowerRefusalRollsBackThePrefetchBatch)
{
    const BlockId x = KeyOf(37);
    const BlockId y = KeyOf(38);
    lower_.failPrepareLoad = true;

    auto refused = scheduler_->PreparePrefetch({x, y});
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::General());
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{
                                          {x, y}
    }));
    EXPECT_EQ(lower_.finishLoadCalls, 0);

    // Every local window rolled back: the blocks are writable again.
    ASSERT_TRUE(scheduler_->PrepareDump({x}).HasValue());
    ConcludeAsWriter(x);
    scheduler_->FinishDump({x}, true);

    // The retry stages what is still missing.
    lower_.failPrepareLoad = false;
    auto retry = scheduler_->PreparePrefetch({x, y});
    ASSERT_TRUE(retry.HasValue());
    EXPECT_EQ(retry.Value(), (std::vector<BlockId>{y}));
    FillAsWorker(y);
    scheduler_->FinishPrefetch({y}, true);
}

TEST_F(CacheSchedulerTest, PrefetchMidBatchFailureRollsBackTheOpenedWindows)
{
    /* The reserve off: the exhaustion below is the buffer's own. */
    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    ASSERT_TRUE(created.HasValue());
    auto policy = std::unique_ptr<ReplacementPolicy>(*created);
    auto attached = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(attached.HasValue());
    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-scheduler.unreserved";
    cfg.llmRole = "scheduler";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 0;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = kSlotCount;
    cfg.loadExclusiveNum = 0;
    cfg.lowerStore = &lower_;
    CacheScheduler dut(std::move(attached.Value()), std::move(policy), std::move(cfg));

    // 63 pinned reservations leave exactly one free slot: the first
    // candidate takes it, the second finds no victim.
    for (uint64_t seed = 1; seed <= 63; ++seed) {
        ASSERT_TRUE(dut.PrepareLoad({KeyOf(200 + seed)}).Success());
    }
    const BlockId a = KeyOf(300);
    const BlockId b = KeyOf(301);
    auto refused = dut.PreparePrefetch({a, b});
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::NoSpace());
    // The forward below waits for every local window: nothing from this
    // batch reached it.
    EXPECT_EQ(lower_.prepareLoadCalls, 63);

    // a's window rolled back with b's refusal: a is writable again.
    ASSERT_TRUE(dut.PrepareDump({a}).HasValue());
    ConcludeAsWriter(a);
    dut.FinishDump({a}, true);
}

TEST_F(CacheSchedulerTest, PreparePrefetchStopsAtTheWindowBudget)
{
    std::vector<BlockId> candidates;
    for (std::uint64_t seed = 1; seed <= 17; ++seed) { candidates.push_back(KeyOf(300 + seed)); }
    // The default budget is a quarter of the pool: sixteen windows.
    auto accepted = scheduler_->PreparePrefetch(candidates);
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(),
              (std::vector<BlockId>(candidates.begin(), candidates.begin() + 16)));
    EXPECT_EQ(lower_.preparedBatches, (std::vector<std::vector<BlockId>>{std::vector<BlockId>(
                                          candidates.begin(), candidates.begin() + 16)}));

    // The budget is spent: the seventeenth candidate stays out.
    auto more = scheduler_->PreparePrefetch({candidates[16]});
    ASSERT_TRUE(more.HasValue());
    EXPECT_TRUE(more.Value().empty());
    EXPECT_EQ(lower_.prepareLoadCalls, 1);

    // Concluding the windows releases the budget: the same candidates
    // stage the first-seen run again.
    scheduler_->FinishPrefetch(accepted.Value(), false);
    auto retry = scheduler_->PreparePrefetch(candidates);
    ASSERT_TRUE(retry.HasValue());
    EXPECT_EQ(retry.Value(), (std::vector<BlockId>(candidates.begin(), candidates.begin() + 16)));
}

TEST_F(CacheSchedulerTest, PreparePrefetchStopsAtTheLoadExclusiveReserve)
{
    // Thirty-one demand pins leave one slot of headroom.
    for (std::uint64_t seed = 1; seed <= 31; ++seed) {
        ASSERT_TRUE(scheduler_->PrepareLoad({KeyOf(800 + seed)}).Success());
    }
    std::vector<BlockId> candidates;
    for (std::uint64_t seed = 1; seed <= 3; ++seed) { candidates.push_back(KeyOf(900 + seed)); }
    auto accepted = scheduler_->PreparePrefetch(candidates);
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{candidates[0]}));
    EXPECT_EQ(lower_.preparedBatches.back(), (std::vector<BlockId>{candidates[0]}));

    // The demand path still windows below the reserve.
    ASSERT_TRUE(scheduler_->PrepareLoad({KeyOf(950)}).Success());
    FillAsWorker(KeyOf(950));
    scheduler_->FinishLoad({KeyOf(950)}, true);

    // The refused tail is retriable once the window above concludes.
    scheduler_->FinishPrefetch(accepted.Value(), false);
    auto staged = scheduler_->PreparePrefetch({candidates[1], candidates[2]});
    ASSERT_TRUE(staged.HasValue());
    EXPECT_EQ(staged.Value(), (std::vector<BlockId>{candidates[1]}));
}

TEST_F(CacheSchedulerTest, PrepareDumpStopsAtTheLoadExclusiveReserve)
{
    // Thirty demand pins leave two slots of headroom.
    for (std::uint64_t seed = 1; seed <= 30; ++seed) {
        ASSERT_TRUE(scheduler_->PrepareLoad({KeyOf(1000 + seed)}).Success());
    }
    const BlockId present = KeyOf(1100);
    ASSERT_TRUE(scheduler_->PrepareDump({present}).HasValue());
    ConcludeAsWriter(present);
    scheduler_->FinishDump({present}, true);

    // The published key takes no new slot; two fresh keys window, the
    // third is filtered.
    const BlockId a = KeyOf(1101);
    const BlockId b = KeyOf(1102);
    const BlockId c = KeyOf(1103);
    auto mask = scheduler_->PrepareDump({present, a, b, c});
    ASSERT_TRUE(mask.HasValue());
    EXPECT_EQ(mask.Value(), (std::vector<std::uint8_t>{0, 1, 1, 0}));

    ASSERT_TRUE(scheduler_->PrepareLoad({KeyOf(1200)}).Success());

    // c is retriable once the batch's own windows unwind.
    scheduler_->FinishDump({a, b}, false);
    auto retry = scheduler_->PrepareDump({c});
    ASSERT_TRUE(retry.HasValue());
    EXPECT_EQ(retry.Value(), (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, DemandReadsJoiningAPrefetchWindowDoNotSpendItsBudget)
{
    std::vector<BlockId> held;
    for (std::uint64_t seed = 1; seed <= 15; ++seed) { held.push_back(KeyOf(400 + seed)); }
    auto accepted = scheduler_->PreparePrefetch(held);
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value().size(), std::size_t{15});

    // A demand read joins the first window: the shared fill spends no
    // budget of its own.
    ASSERT_TRUE(scheduler_->PrepareLoad({held[0]}).Success());
    EXPECT_EQ(lower_.preparedBatches.back(), (std::vector<BlockId>{held[0]}));

    // The join leaves one share: a fresh candidate fits.
    const BlockId extra = KeyOf(500);
    auto within = scheduler_->PreparePrefetch({extra});
    ASSERT_TRUE(within.HasValue());
    EXPECT_EQ(within.Value(), (std::vector<BlockId>{extra}));

    // Closing the demand side changes nothing -- the window still
    // holds its share...
    scheduler_->FinishLoad({held[0]}, true);
    auto still = scheduler_->PreparePrefetch({KeyOf(501)});
    ASSERT_TRUE(still.HasValue());
    EXPECT_TRUE(still.Value().empty());

    // ...and the prefetch conclusions give every share back.
    scheduler_->FinishPrefetch(accepted.Value(), false);
    scheduler_->FinishPrefetch({extra}, false);
    auto again = scheduler_->PreparePrefetch({KeyOf(502)});
    ASSERT_TRUE(again.HasValue());
    EXPECT_EQ(again.Value(), (std::vector<BlockId>{KeyOf(502)}));
}

TEST_F(CacheSchedulerTest, FinishPrefetchOutsideTheWindowsLeavesTheBudgetAlone)
{
    std::vector<BlockId> held;
    for (std::uint64_t seed = 1; seed <= 16; ++seed) { held.push_back(KeyOf(600 + seed)); }
    auto accepted = scheduler_->PreparePrefetch(held);
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value().size(), std::size_t{16});  // the whole budget

    // A conclusion for a key that was never windowed is a pairing
    // discipline violation: the budget account ignores it.
    scheduler_->FinishPrefetch({KeyOf(700)}, true);

    auto refused = scheduler_->PreparePrefetch({KeyOf(701)});
    ASSERT_TRUE(refused.HasValue());
    EXPECT_TRUE(refused.Value().empty());

    // The real conclusions give the budget back.
    scheduler_->FinishPrefetch(accepted.Value(), false);
    auto freed = scheduler_->PreparePrefetch({KeyOf(701)});
    ASSERT_TRUE(freed.HasValue());
    EXPECT_EQ(freed.Value(), (std::vector<BlockId>{KeyOf(701)}));
}

TEST_F(CacheSchedulerTest, PrepareOffloadWindowsOnlyTheVisible)
{
    const BlockId published = KeyOf(41);
    const BlockId filling = KeyOf(42);
    const BlockId writing = KeyOf(43);
    const BlockId absent = KeyOf(44);
    Publish(published);
    ASSERT_TRUE(scheduler_->PrepareLoad({filling}).Success());
    ASSERT_TRUE(scheduler_->PrepareDump({writing}).HasValue());

    // Every form of incompleteness filters its candidate out, and
    // duplicates collapse in first-seen order.
    auto accepted = scheduler_->PrepareOffload({published, filling, absent, absent, writing});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{published}));
    EXPECT_EQ(lower_.preparedDumpBatches, (std::vector<std::vector<BlockId>>{{published}}));

    scheduler_->FinishOffload(accepted.Value(), true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{published}, true}
    }));
    // The demoted block stays servable here.
    auto res = scheduler_->Lookup({published});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, ADemotingBlockSkipsTheSecondDemotionAndWallsTheWrites)
{
    const BlockId x = KeyOf(45);
    const BlockId y = KeyOf(46);
    Publish(x);
    Publish(y);

    auto first = scheduler_->PrepareOffload({x});
    ASSERT_TRUE(first.HasValue());
    EXPECT_EQ(first.Value(), (std::vector<BlockId>{x}));

    // A demotion window is a read window: a demand read joins it, and a
    // write on the demoting block is filtered, not failed.
    ASSERT_TRUE(scheduler_->PrepareLoad({x}).Success());
    auto walled = scheduler_->PrepareDump({x});
    ASSERT_TRUE(walled.HasValue());
    EXPECT_EQ(walled.Value(), (std::vector<std::uint8_t>{0}));

    // The second demotion of a demoting block is skipped, not an error.
    auto second = scheduler_->PrepareOffload({x, y});
    ASSERT_TRUE(second.HasValue());
    EXPECT_EQ(second.Value(), (std::vector<BlockId>{y}));
    EXPECT_EQ(lower_.preparedDumpBatches, (std::vector<std::vector<BlockId>>{{x}, {y}}));

    scheduler_->FinishLoad({x}, true);
    scheduler_->FinishOffload({x}, true);
    scheduler_->FinishOffload({y}, true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{x}, true},
                                              {{y}, true}
    }));

    // Both windows concluded: the demotion flight is open to x again.
    auto again = scheduler_->PrepareOffload({x});
    ASSERT_TRUE(again.HasValue());
    EXPECT_EQ(again.Value(), (std::vector<BlockId>{x}));
    EXPECT_EQ(lower_.preparedDumpBatches, (std::vector<std::vector<BlockId>>{{x}, {y}, {x}}));
    scheduler_->FinishOffload({x}, true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{x}, true},
                                              {{y}, true},
                                              {{x}, true}
    }));
}

TEST_F(CacheSchedulerTest, PrepareOffloadWithoutALowerStoreAcceptsNothing)
{
    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-scheduler.headless-dump";
    cfg.llmRole = "scheduler";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 0;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = kSlotCount;
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    ASSERT_TRUE(created.HasValue());
    auto policy = std::unique_ptr<ReplacementPolicy>(*created);
    CacheScheduler headless(std::move(attached.Value()), std::move(policy), std::move(cfg));

    const BlockId a = KeyOf(47);
    ASSERT_TRUE(headless.PrepareDump({a}).HasValue());
    ConcludeAsWriter(a);
    headless.FinishDump({a}, true);

    // There is nothing to drain into, so nothing is windowed.
    auto accepted = headless.PrepareOffload({a});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_TRUE(accepted.Value().empty());

    // No window opened: the block stays published -- a re-dump is
    // filtered, never windowed.
    auto redump = headless.PrepareDump({a});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    auto res = headless.Lookup({a});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, ALowerDumpRefusalRollsBackTheDemotionBatch)
{
    const BlockId x = KeyOf(48);
    const BlockId y = KeyOf(49);
    Publish(x);
    Publish(y);
    lower_.failPrepareDump = true;

    auto refused = scheduler_->PrepareOffload({x, y});
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::General());
    EXPECT_EQ(lower_.preparedDumpBatches, (std::vector<std::vector<BlockId>>{
                                              {x, y}
    }));
    EXPECT_EQ(lower_.finishDumpCalls, 0);

    // The rollback left no window behind: the retry demotes both blocks.
    lower_.failPrepareDump = false;
    auto retry = scheduler_->PrepareOffload({x, y});
    ASSERT_TRUE(retry.HasValue());
    EXPECT_EQ(retry.Value(), (std::vector<BlockId>{x, y}));
    scheduler_->FinishOffload(retry.Value(), true);
}

TEST_F(CacheSchedulerTest, FinishOffloadKeepsTheDemotedBlockServable)
{
    const BlockId x = KeyOf(50);
    const BlockId y = KeyOf(51);
    Publish(x);
    Publish(y);

    // A failed drain concludes below with false and leaves the block
    // exactly as it was.
    auto failed = scheduler_->PrepareOffload({x});
    ASSERT_TRUE(failed.HasValue());
    scheduler_->FinishOffload({x}, false);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{x}, false}
    }));
    auto missed = scheduler_->Lookup({x});
    EXPECT_EQ(missed.first, (std::vector<std::uint8_t>{1}));

    // A successful drain does the same locally: servable until eviction.
    auto drained = scheduler_->PrepareOffload({y});
    ASSERT_TRUE(drained.HasValue());
    scheduler_->FinishOffload({y}, true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{x}, false},
                                              {{y}, true }
    }));
    auto served = scheduler_->Lookup({y});
    EXPECT_EQ(served.first, (std::vector<std::uint8_t>{1}));

    // Both windows are closed: the blocks stay servable, their re-dumps
    // filtered.
    auto redump = scheduler_->PrepareDump({x, y});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0, 0}));
}

TEST_F(CacheSchedulerTest, ADemotingBlockSurvivesPoolPressure)
{
    // Fill the pool: K1..K64 publish in admission order; K1 is the
    // coldest.
    for (std::uint32_t i = 1; i <= kSlotCount; ++i) { Publish(KeyOf(i)); }
    auto accepted = scheduler_->PrepareOffload({KeyOf(1)});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{KeyOf(1)}));

    // The demotion window pins the slot against eviction while another
    // block gives way.
    const BlockId fresh = KeyOf(100);
    ASSERT_TRUE(scheduler_->PrepareLoad({fresh}).Success());
    auto survived = scheduler_->Lookup({KeyOf(1)});
    EXPECT_EQ(survived.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, FinishOffloadConcludesOnlyTheDemotionWindows)
{
    const BlockId x = KeyOf(52);
    const BlockId y = KeyOf(53);
    Publish(x);
    Publish(y);

    auto accepted = scheduler_->PrepareOffload({x});
    ASSERT_TRUE(accepted.HasValue());
    ASSERT_TRUE(accepted.Value() == (std::vector<BlockId>{x}));

    // y holds an ordinary demand read window; x holds the demotion one.
    ASSERT_TRUE(scheduler_->PrepareLoad({y}).Success());

    // A stray conclusion names y and x twice: only the demotion window
    // ends, below sees it once, and the demand window survives.
    scheduler_->FinishOffload({y, x, x}, true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{x}, true}
    }));
    // y's demand window is a read window: its write is filtered, not failed.
    auto walled = scheduler_->PrepareDump({y});
    ASSERT_TRUE(walled.HasValue());
    EXPECT_EQ(walled.Value(), (std::vector<std::uint8_t>{0}));

    scheduler_->FinishLoad({y}, true);
    // y's read window closed on its own: the block stays readable, its
    // re-dump filtered.
    auto redump = scheduler_->PrepareDump({y});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    auto res = scheduler_->Lookup({y});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, FinishOffloadReleasesTheDrainFlight)
{
    const BlockId x = KeyOf(54);
    const BlockId y = KeyOf(55);
    Publish(x);
    Publish(y);

    auto accepted = scheduler_->PrepareOffload({x});
    ASSERT_TRUE(accepted.HasValue());
    ASSERT_TRUE(accepted.Value() == (std::vector<BlockId>{x}));

    // The drain's claim outlives its job: only the window's conclusion
    // releases it.
    ASSERT_TRUE(worker_->ClaimDrain(x));
    EXPECT_FALSE(worker_->ClaimDrain(x));

    // A stray conclusion names y: x's flight must survive it.
    scheduler_->FinishOffload({y}, true);
    EXPECT_FALSE(worker_->ClaimDrain(x));

    scheduler_->FinishOffload({x}, true);
    EXPECT_TRUE(worker_->ClaimDrain(x));
    worker_->ReleaseDrain(x);
}

TEST_F(CacheSchedulerTest, PrepareLoadMidBatchFailureRollsBack)
{
    const BlockId a = KeyOf(21);
    const BlockId b = KeyOf(22);
    Publish(a);
    // b sits inside a write window.
    ASSERT_TRUE(scheduler_->PrepareDump({b}).HasValue());

    const Status st = scheduler_->PrepareLoad({a, b});
    ASSERT_FALSE(st.Success());
    EXPECT_EQ(st, Status::InvalidParam());
    // Nothing reached below: the forward waits for every local window.
    EXPECT_EQ(lower_.prepareLoadCalls, 0);

    // a's window was rolled back: the published block stays readable,
    // its content untouched by the failed batch.
    auto redump = scheduler_->PrepareDump({a});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    auto res = scheduler_->Lookup({a});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));

    // b's write window survived the failed read batch.
    ConcludeAsWriter(b);
    scheduler_->FinishDump({b}, true);
    res = scheduler_->Lookup({b});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, DumpWindowLifecycleConcludesBothWays)
{
    const BlockId p = KeyOf(31);
    const BlockId q = KeyOf(32);

    // A new block: reserved, invisible for the window, then published.
    ASSERT_TRUE(scheduler_->PrepareDump({p}).HasValue());
    auto during = scheduler_->Lookup({p});
    EXPECT_EQ(during.first, (std::vector<std::uint8_t>{0}));
    ConcludeAsWriter(p);
    scheduler_->FinishDump({p}, true);
    auto after = scheduler_->Lookup({p});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));

    // A re-dump of the published p: filtered, never re-windowed -- the
    // block stays visible the whole time.
    auto redump = scheduler_->PrepareDump({p});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    after = scheduler_->Lookup({p});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));

    // A failed write leaves its block as never requested.
    ASSERT_TRUE(scheduler_->PrepareDump({q}).HasValue());
    auto acquired = worker_->AcquireDump(q);
    ASSERT_TRUE(acquired.HasValue());
    // A failed write never concludes: the window is released by its own
    // false conclusion alone.
    scheduler_->FinishDump({q}, false);
    auto released = scheduler_->Lookup({q});
    EXPECT_EQ(released.first, (std::vector<std::uint8_t>{0}));
}

TEST_F(CacheSchedulerTest, PrepareDumpBatchFailureConcludesOpenedAsFailed)
{
    /* The reserve off: the exhaustion below is the buffer's own. */
    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    ASSERT_TRUE(created.HasValue());
    auto policy = std::unique_ptr<ReplacementPolicy>(*created);
    auto attached = CacheBuffer::Open(meta_, data_, policy.get(), 0);
    ASSERT_TRUE(attached.HasValue());
    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-scheduler.unreserved-dump";
    cfg.llmRole = "scheduler";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 0;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = kSlotCount;
    cfg.loadExclusiveNum = 0;
    cfg.lowerStore = &lower_;
    CacheScheduler dut(std::move(attached.Value()), std::move(policy), std::move(cfg));
    auto publish = [&dut, this](const BlockId& key) {
        ASSERT_TRUE(dut.PrepareDump({key}).HasValue());
        ConcludeAsWriter(key);
        dut.FinishDump({key}, true);
    };

    // The pool is full and one slot short of fully pinned: the batch's
    // first fresh key takes the last unpinned block as its victim, and
    // the second finds none.
    for (std::uint32_t i = 1; i <= kSlotCount; ++i) { publish(KeyOf(i)); }
    for (std::uint32_t i = 1; i < kSlotCount; ++i) {
        ASSERT_TRUE(dut.PrepareLoad({KeyOf(i)}).Success());
    }
    const BlockId taken = KeyOf(300);
    const BlockId refused = KeyOf(301);

    auto res = dut.PrepareDump({taken, refused});
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::NoSpace());

    // taken's window was concluded as a failed write: it leaves as
    // never requested, even though the batch never wrote it.
    auto missed = dut.Lookup({taken});
    EXPECT_EQ(missed.first, (std::vector<std::uint8_t>{0}));

    // The read windows survived the failed write batch untouched.
    auto kept = dut.Lookup({KeyOf(1)});
    EXPECT_EQ(kept.first, (std::vector<std::uint8_t>{1}));
    for (std::uint32_t i = 1; i < kSlotCount; ++i) { dut.FinishLoad({KeyOf(i)}, true); }
}

TEST_F(CacheSchedulerTest, PrepareDumpFiltersWindowsAndDuplicates)
{
    const BlockId a = KeyOf(61);
    const BlockId b = KeyOf(62);
    const BlockId dup = KeyOf(63);
    Publish(a);
    Publish(b);
    // b sits inside a read window.
    ASSERT_TRUE(scheduler_->PrepareLoad({b}).Success());

    // The first occurrence of dup opens the window; the second runs
    // into it. a is published and b is inside a read window: both
    // writes are dropped.
    auto mask = scheduler_->PrepareDump({a, b, dup, dup});
    ASSERT_TRUE(mask.HasValue());
    EXPECT_EQ(mask.Value(), (std::vector<std::uint8_t>{0, 0, 1, 0}));

    // b's read window survived the filtered write untouched.
    auto res = scheduler_->Lookup({b});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
    scheduler_->FinishLoad({b}, true);

    // The batch concludes its accepted blocks alone; a never left.
    ConcludeAsWriter(dup);
    scheduler_->FinishDump({dup}, true);
    res = scheduler_->Lookup({a, dup});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 1}));
}

TEST_F(CacheSchedulerTest, RedumpPlansKeepPublishedBlocksReadable)
{
    const BlockId a = KeyOf(72);
    const BlockId b = KeyOf(73);
    Publish(a);

    // The re-dump of a is filtered; the fresh b opens its window.
    auto mask = scheduler_->PrepareDump({a, b});
    ASSERT_TRUE(mask.HasValue());
    EXPECT_EQ(mask.Value(), (std::vector<std::uint8_t>{0, 1}));

    // The read path of a flows right through the write plan: lookup,
    // window, fill-free read and conclusion, all while b is in flight.
    auto res = scheduler_->Lookup({a});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
    ASSERT_TRUE(scheduler_->PrepareLoad({a}).Success());
    auto read = worker_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read->GetState(), CacheBuffer::HandleState::Ready);
    scheduler_->FinishLoad({a}, true);
    res = scheduler_->Lookup({a});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));

    // The accepted block concludes alone.
    ConcludeAsWriter(b);
    scheduler_->FinishDump({b}, true);
    res = scheduler_->Lookup({b});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, PrepareDumpDeduplicatesAcrossBatches)
{
    const BlockId x = KeyOf(64);
    const BlockId y = KeyOf(65);

    // The first batch windows x; the second batch's x is a drop: the
    // write already in flight owns the block.
    auto first = scheduler_->PrepareDump({x});
    ASSERT_TRUE(first.HasValue());
    EXPECT_EQ(first.Value(), (std::vector<std::uint8_t>{1}));
    auto second = scheduler_->PrepareDump({x, y});
    ASSERT_TRUE(second.HasValue());
    EXPECT_EQ(second.Value(), (std::vector<std::uint8_t>{0, 1}));

    // The second batch concludes y alone; x's window is untouched by a
    // conclusion that never owned it.
    ConcludeAsWriter(y);
    scheduler_->FinishDump({y}, true);
    auto mid = scheduler_->Lookup({x});
    EXPECT_EQ(mid.first, (std::vector<std::uint8_t>{0}));

    // A stray conclusion on a key without a window is a no-op.
    scheduler_->FinishDump({KeyOf(66)}, true);

    // The first batch's own conclusion publishes x.
    ConcludeAsWriter(x);
    scheduler_->FinishDump({x}, true);
    auto after = scheduler_->Lookup({x});
    EXPECT_EQ(after.first, (std::vector<std::uint8_t>{1}));
}

TEST_F(CacheSchedulerTest, ALowerDumpFilterNarrowsTheDemotionFlight)
{
    const BlockId x = KeyOf(67);
    const BlockId y = KeyOf(68);
    Publish(x);
    Publish(y);
    lower_.rejectDump.insert(x);

    auto accepted = scheduler_->PrepareOffload({x, y});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{y}));
    EXPECT_EQ(lower_.preparedDumpBatches, (std::vector<std::vector<BlockId>>{
                                              {x, y}
    }));

    // x's local pin went with the refusal: the block stays a published
    // hit, its re-dump filtered.
    auto redump = scheduler_->PrepareDump({x});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    auto res = scheduler_->Lookup({x});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));

    // The drain flight carries y alone.
    scheduler_->FinishOffload({y}, true);
    EXPECT_EQ(lower_.finishedDumpBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                              {{y}, true}
    }));
}

TEST_F(CacheSchedulerTest, AMalformedLowerDumpMaskRefusesTheDemotionBatch)
{
    const BlockId x = KeyOf(69);
    Publish(x);
    lower_.malformedDumpMask = true;

    auto refused = scheduler_->PrepareOffload({x});
    ASSERT_FALSE(refused.HasValue());
    EXPECT_EQ(refused.Error(), Status::Unhealthy());

    // The local pin unwound with the refusal: the block stays a
    // published hit, its re-dump filtered.
    auto redump = scheduler_->PrepareDump({x});
    ASSERT_TRUE(redump.HasValue());
    EXPECT_EQ(redump.Value(), (std::vector<std::uint8_t>{0}));
    auto res = scheduler_->Lookup({x});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1}));
}

TEST(CacheSchedulerIsolationTest, AFailedFillWithholdsItsSlotFromTheNextMiss)
{
    struct LocalPool {
        void* meta;
        void* data;
        explicit LocalPool(std::uint32_t slots)
            : meta(::operator new(CacheBuffer::RequiredMetaSize(slots), std::align_val_t{64})),
              data(::operator new(CacheBuffer::RequiredDataSize(slots, kSlotSize),
                                  std::align_val_t{64}))
        {
        }
        ~LocalPool()
        {
            ::operator delete(data, std::align_val_t{64});
            ::operator delete(meta, std::align_val_t{64});
        }
    };
    constexpr std::uint32_t slots = 4;

    /* With the withholding on, a failed fill parks its slot out of reach:
     * the fresh miss has to evict the oldest published block instead of
     * recycling it. */
    {
        LocalPool pool(slots);
        const std::size_t metaSize = CacheBuffer::RequiredMetaSize(slots);
        const std::size_t dataSize = CacheBuffer::RequiredDataSize(slots, kSlotSize);
        std::fill_n(static_cast<std::byte*>(pool.meta), metaSize, std::byte{0xA5});
        std::fill_n(static_cast<std::byte*>(pool.data), dataSize, std::byte{0xA5});
        ASSERT_TRUE(CacheBuffer::Create(pool.meta, pool.data, slots, kSlotSize).HasValue());

        auto created = ReplacementPolicyRegistry::Instance().Create("lru");
        ASSERT_TRUE(created.HasValue());
        auto policy = std::unique_ptr<ReplacementPolicy>(*created);
        auto attached = CacheBuffer::Open(pool.meta, pool.data, policy.get(), 60000);
        ASSERT_TRUE(attached.HasValue());
        auto worker = CacheBuffer::Open(pool.meta, pool.data);
        ASSERT_TRUE(worker.HasValue());

        MockLowerStore lower;
        CacheConfig cfg;
        cfg.uniqueId = "ut.cache-scheduler.isolation-on";
        cfg.llmRole = "scheduler";
        cfg.nWorker = 1;
        cfg.workerIndex = 0;
        cfg.deviceId = 0;
        cfg.blockSize = kSlotSize;
        cfg.blockTotalNumber = slots;
        cfg.lowerStore = &lower;
        CacheScheduler scheduler(std::move(attached.Value()), std::move(policy), std::move(cfg));

        const BlockId a = KeyOf(1);
        const BlockId b = KeyOf(2);
        const BlockId c = KeyOf(3);
        const BlockId failed = KeyOf(4);
        const BlockId fresh = KeyOf(5);

        /* Three published blocks leave exactly one slot free. */
        for (const BlockId& key : {a, b, c}) {
            ASSERT_TRUE(scheduler.PrepareDump({key}).HasValue());
            auto acquired = worker.Value().AcquireDump(key);
            ASSERT_TRUE(acquired.HasValue());
            acquired.Value().Conclude();
            scheduler.FinishDump({key}, true);
        }

        /* The fill fails: the failure is concluded below, and the slot
         * sits out the window. */
        ASSERT_TRUE(scheduler.PrepareLoad({failed}).Success());
        scheduler.FinishLoad({failed}, false);
        EXPECT_EQ(lower.finishedBatches, (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                             {{failed}, false}
        }));

        /* The fresh miss cannot reach the withheld slot: it evicts the
         * oldest published block instead. */
        ASSERT_TRUE(scheduler.PrepareLoad({fresh}).Success());
        auto gone = scheduler.Lookup({a});
        EXPECT_EQ(gone.first, (std::vector<std::uint8_t>{0}));
        auto stays = scheduler.Lookup({b, c});
        EXPECT_EQ(stays.first, (std::vector<std::uint8_t>{1, 1}));
    }

    /* Without the withholding the same steps recycle the failed fill's
     * slot at once: nothing gets evicted. */
    {
        LocalPool pool(slots);
        const std::size_t metaSize = CacheBuffer::RequiredMetaSize(slots);
        const std::size_t dataSize = CacheBuffer::RequiredDataSize(slots, kSlotSize);
        std::fill_n(static_cast<std::byte*>(pool.meta), metaSize, std::byte{0xA5});
        std::fill_n(static_cast<std::byte*>(pool.data), dataSize, std::byte{0xA5});
        ASSERT_TRUE(CacheBuffer::Create(pool.meta, pool.data, slots, kSlotSize).HasValue());

        auto created = ReplacementPolicyRegistry::Instance().Create("lru");
        ASSERT_TRUE(created.HasValue());
        auto policy = std::unique_ptr<ReplacementPolicy>(*created);
        auto attached = CacheBuffer::Open(pool.meta, pool.data, policy.get(), 0);
        ASSERT_TRUE(attached.HasValue());
        auto worker = CacheBuffer::Open(pool.meta, pool.data);
        ASSERT_TRUE(worker.HasValue());

        MockLowerStore lower;
        CacheConfig cfg;
        cfg.uniqueId = "ut.cache-scheduler.isolation-off";
        cfg.llmRole = "scheduler";
        cfg.nWorker = 1;
        cfg.workerIndex = 0;
        cfg.deviceId = 0;
        cfg.blockSize = kSlotSize;
        cfg.blockTotalNumber = slots;
        cfg.lowerStore = &lower;
        CacheScheduler scheduler(std::move(attached.Value()), std::move(policy), std::move(cfg));

        const BlockId a = KeyOf(1);
        const BlockId b = KeyOf(2);
        const BlockId c = KeyOf(3);
        const BlockId failed = KeyOf(4);
        const BlockId fresh = KeyOf(5);

        for (const BlockId& key : {a, b, c}) {
            ASSERT_TRUE(scheduler.PrepareDump({key}).HasValue());
            auto acquired = worker.Value().AcquireDump(key);
            ASSERT_TRUE(acquired.HasValue());
            acquired.Value().Conclude();
            scheduler.FinishDump({key}, true);
        }

        ASSERT_TRUE(scheduler.PrepareLoad({failed}).Success());
        scheduler.FinishLoad({failed}, false);

        /* The fresh miss takes the freed slot back: every published
         * block survives. */
        ASSERT_TRUE(scheduler.PrepareLoad({fresh}).Success());
        auto kept = scheduler.Lookup({a, b, c});
        EXPECT_EQ(kept.first, (std::vector<std::uint8_t>{1, 1, 1}));
    }
}

}  // namespace
}  // namespace UC::Store
