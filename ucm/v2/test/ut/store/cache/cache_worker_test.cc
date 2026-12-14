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
#include "cache/cache_worker.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>
#include "cache/cache_buffer.h"
#include "cache/cache_config.h"
#include "memory/dma/dma_engine.h"
#include "status/status.h"
#include "store.h"
#include "type/block.h"

namespace UC::Store {
namespace {

constexpr std::uint32_t kSlotCount = 8;
constexpr std::size_t kSlotSize = 256;

BlockId KeyOf(std::uint64_t seed)
{
    BlockId key;
    std::memcpy(key.bytes.data(), &seed, sizeof(seed));
    const std::uint64_t mirror = ~seed;
    std::memcpy(key.bytes.data() + sizeof(seed), &mirror, sizeof(mirror));
    return key;
}

CacheConfig WorkerConfig()
{
    CacheConfig cfg;
    cfg.uniqueId = "ut.cache-worker";
    cfg.llmRole = "worker";
    cfg.nWorker = 1;
    cfg.workerIndex = 0;
    cfg.deviceId = 7;
    cfg.blockSize = kSlotSize;
    cfg.blockTotalNumber = kSlotCount;
    cfg.nDmaStream = 2;
    cfg.tierBatchSize = 2;
    return cfg;
}

/* A payload of one segment covering the whole block. */
BlockPayload FullPayload(void* source) { return BlockPayload{{source}, {kSlotSize}, {0}}; }

/* A payload of two halves: the K/V split shape. */
BlockPayload SplitPayload(void* first, void* second)
{
    return BlockPayload{
        {first,         second       },
        {kSlotSize / 2, kSlotSize / 2},
        {0,             kSlotSize / 2}
    };
}

std::vector<std::uint8_t> Pattern(std::uint8_t seed)
{
    std::vector<std::uint8_t> bytes(kSlotSize);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(seed + i);
    }
    return bytes;
}

JobDescriptor Job(const std::vector<BlockId>& ids, std::vector<BlockPayload> payloads)
{
    JobDescriptor job;
    job.blockIds = ids;
    job.payloads = std::move(payloads);
    return job;
}

/* A DmaEngine double for both directions: records every accepted
 * submission with its full shape, executes the copies with std::memcpy,
 * and settles either immediately or on demand -- the failure knobs
 * decide how a settlement ends. The h2d knob picks the direction this
 * instance serves, the mirror of the production engines' scoping. The
 * bookkeeping is internally synchronized: the reactor drives an
 * instance while the test thread pokes it. */
class MockDmaEngine final : public Transfer::DmaEngine {
public:
    struct Submission {
        std::size_t jobId;
        DmaJob job;
    };

    Status Setup(const InitParam& param) override
    {
        initParam = param;
        return Status::Ok();
    }

    Status SubmitH2DBatch(std::size_t jobId, const DmaJob& job) override
    {
        if (!h2d) { return Status::Unsupported("mock dma engine: h2d is out of scope"); }
        return Submit(jobId, job);
    }

    Status SubmitD2HBatch(std::size_t jobId, const DmaJob& job) override
    {
        if (h2d) { return Status::Unsupported("mock dma engine: d2h is out of scope"); }
        return Submit(jobId, job);
    }

    Expected<std::vector<std::pair<std::size_t, bool>>> GetFinished() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::pair<std::size_t, bool>> drained(done.begin(), done.end());
        done.clear();
        return drained;
    }

    Status Wait(std::size_t jobId) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        Settle(jobId);
        for (auto it = done.begin(); it != done.end(); ++it) {
            if (it->first != jobId) { continue; }
            const bool ok = it->second;
            done.erase(it);
            return ok ? Status::Ok() : Status::Unhealthy("mock dma engine: the copy failed");
        }
        return Status::InvalidParam("mock dma engine: job {} is not in flight", jobId);
    }

    Status Synchronize() override
    {
        Poke();
        return Status::Ok();
    }

    /* Settles every deferred submission, executing the copies. */
    void Poke()
    {
        std::lock_guard<std::mutex> lock(mutex);
        while (!inFlight.empty()) { Settle(inFlight.front().jobId); }
    }

    InitParam initParam{};
    std::vector<Submission> submissions;  // every accepted submission, in order
    std::atomic<int> accepted{0};         // accepted count so far, any thread
    bool h2d{false};
    bool failSubmit{false};
    bool failComplete{false};
    bool defer{false};

private:
    Status Submit(std::size_t jobId, const DmaJob& job)
    {
        if (failSubmit) { return Status::General("mock dma engine: submission refused"); }
        std::lock_guard<std::mutex> lock(mutex);
        submissions.push_back(Submission{jobId, job});
        inFlight.push_back(Submission{jobId, job});
        accepted.fetch_add(1, std::memory_order_relaxed);
        if (!defer) { Settle(jobId); }
        return Status::Ok();
    }
    void Settle(std::size_t jobId)  // the caller holds the mutex
    {
        for (auto it = inFlight.begin(); it != inFlight.end(); ++it) {
            if (it->jobId != jobId) { continue; }
            if (!failComplete) {
                const DmaJob& job = it->job;
                for (std::size_t k = 0; k < job.sizes.size(); ++k) {
                    std::memcpy(job.destinations[k], job.sources[k], job.sizes[k]);
                }
            }
            done.emplace_back(jobId, !failComplete);
            inFlight.erase(it);
            return;
        }
    }

    std::mutex mutex;
    std::vector<Submission> inFlight;
    std::vector<std::pair<std::size_t, bool>> done;
};

/* A Store double for the tier below: records the calls it is driven
 * with, fills the submitted slot views with content derived from each
 * key, and settles either immediately or on demand -- the failure knobs
 * pick how a settlement ends. */
class MockLowerStore final : public Store {
public:
    struct Call {
        enum Kind { kPrepare, kLoad, kFinish, kDump };
        Kind kind;
        std::vector<BlockId> keys;
        bool success{false};            /* kFinish only */
        std::size_t jobId{0};           /* kLoad and kDump */
        std::uintptr_t prerequisite{0}; /* kLoad only */
    };

    Status Setup(const Dict& /*config*/) override { return Status::Ok(); }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        return std::make_pair(std::vector<std::uint8_t>(blockIds.size(), 0), false);
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& /*blockIds*/) override
    {
        return std::make_pair(std::int64_t{-1}, false);
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& /*blockIds*/) override
    {
        return std::make_pair(std::int64_t{-1}, false);
    }

    void Touch(const std::vector<BlockId>& /*blockIds*/) override {}

    Status PrepareLoad(const std::vector<BlockId>& keys) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        calls.push_back(Call{Call::kPrepare, keys});
        return Status::Ok();
    }

    void FinishLoad(const std::vector<BlockId>& keys, bool success) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        calls.push_back(Call{Call::kFinish, keys, success});
    }

    Status PrepareDump(const std::vector<BlockId>& /*blockIds*/) override
    {
        return Status::Unsupported("mock lower store: PrepareDump");
    }

    void FinishDump(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

    Status Load(std::size_t jobId, JobDescriptor job) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        calls.push_back(Call{Call::kLoad, job.blockIds, false, jobId, job.prerequisiteHandle});
        if (failSubmit) { return Status::General("mock lower store: Load refused"); }
        inFlight.push_back(Entry{jobId, std::move(job)});
        if (!defer) { Settle(inFlight.size() - 1); }
        return Status::Ok();
    }

    Status Dump(std::size_t jobId, JobDescriptor job) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        calls.push_back(Call{Call::kDump, job.blockIds, false, jobId});
        if (failSubmit) { return Status::General("mock lower store: Dump refused"); }
        inFlight.push_back(Entry{jobId, std::move(job), true});
        if (!defer) { Settle(inFlight.size() - 1); }
        return Status::Ok();
    }

    std::vector<std::pair<std::size_t, bool>> GetFinished() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::pair<std::size_t, bool>> drained;
        drained.swap(done);
        return drained;
    }

    Status Wait(std::size_t /*jobId*/) override
    {
        return Status::Unsupported("mock lower store: Wait");
    }

    /* Settles every deferred batch, filling the slot views. */
    void Poke()
    {
        std::lock_guard<std::mutex> lock(mutex);
        while (!inFlight.empty()) { Settle(0); }
    }

    /* Whether a deferred batch is submitted and awaits its Poke. */
    bool HasPendingBatch()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return !inFlight.empty();
    }

    std::vector<Call> Calls()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return calls;
    }

    /* The content each drained block left in the store below. */
    std::unordered_map<BlockId, std::vector<std::uint8_t>> Drained()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return drained;
    }

    static std::vector<std::uint8_t> ContentOf(const BlockId& key)
    {
        return Pattern(static_cast<std::uint8_t>(key.bytes[0]));
    }

    bool failSubmit{false};
    bool failComplete{false};
    std::unordered_set<BlockId> failingKeys;  // settle these batches false
    bool defer{false};

private:
    struct Entry {
        std::size_t jobId;
        JobDescriptor job;
        bool drain{false};
    };

    void Settle(std::size_t index)  // the caller holds the mutex
    {
        const Entry entry = std::move(inFlight[index]);
        inFlight.erase(inFlight.begin() + static_cast<std::ptrdiff_t>(index));
        bool ok = !failComplete;
        for (const BlockId& key : entry.job.blockIds) {
            if (failingKeys.count(key) != 0) { ok = false; }
        }
        if (ok) {
            for (std::size_t i = 0; i < entry.job.blockIds.size(); ++i) {
                const BlockPayload& payload = entry.job.payloads[i];
                if (entry.drain) {
                    std::vector<std::uint8_t> content;
                    for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
                        const std::uint8_t* begin =
                            static_cast<const std::uint8_t*>(payload.pointers[k]);
                        begin += payload.offsets[k];
                        content.insert(content.end(), begin, begin + payload.sizes[k]);
                    }
                    drained[entry.job.blockIds[i]] = std::move(content);
                } else {
                    const std::vector<std::uint8_t> content = ContentOf(entry.job.blockIds[i]);
                    for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
                        std::memcpy(payload.pointers[k], content.data() + payload.offsets[k],
                                    payload.sizes[k]);
                    }
                }
            }
        }
        done.emplace_back(entry.jobId, ok);
    }

    std::mutex mutex;
    std::vector<Call> calls;
    std::vector<Entry> inFlight;
    std::vector<std::pair<std::size_t, bool>> done;
    std::unordered_map<BlockId, std::vector<std::uint8_t>> drained;
};

class CacheWorkerTest : public testing::Test {
protected:
    void SetUp() override
    {
        const std::size_t metaSize = CacheBuffer::RequiredMetaSize(kSlotCount);
        const std::size_t dataSize = CacheBuffer::RequiredDataSize(kSlotCount, kSlotSize);
        dataSize_ = dataSize;
        meta_ = static_cast<std::byte*>(::operator new(metaSize, std::align_val_t{64}));
        data_ = static_cast<std::byte*>(::operator new(dataSize, std::align_val_t{64}));
        std::fill_n(meta_, metaSize, std::byte{0xA5});
        std::fill_n(data_, dataSize, std::byte{0xA5});

        // The scheduler-side driver: the metadata windows and the semantic
        // checks, the way the engine's own process drives them.
        auto initialized = CacheBuffer::Create(meta_, data_, kSlotCount, kSlotSize);
        ASSERT_TRUE(initialized.HasValue());
        driver_ = std::make_unique<CacheBuffer>(std::move(initialized.Value()));

        auto attached = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(attached.HasValue());
        CacheConfig cfg = WorkerConfig();
        lower_ = std::make_unique<MockLowerStore>();
        cfg.lowerStore = lower_.get();
        worker_ = std::make_unique<CacheWorker>(std::move(attached.Value()), std::move(cfg));

        auto engine = std::make_unique<MockDmaEngine>();
        engine_ = engine.get();
        auto relayFactory = [this]() -> Expected<std::unique_ptr<Transfer::DmaEngine>> {
            auto relay = std::make_unique<MockDmaEngine>();
            relay->h2d = true;
            relay_ = relay.get();
            return std::unique_ptr<Transfer::DmaEngine>{std::move(relay)};
        };
        ASSERT_TRUE(
            worker_->Setup(std::move(engine), std::move(relayFactory), data_, dataSize).Success());
    }

    void TearDown() override
    {
        worker_.reset();  // destroys the engine with it
        driver_.reset();
        ::operator delete(data_, std::align_val_t{64});
        ::operator delete(meta_, std::align_val_t{64});
    }

    /* Publishes a block with the given content by winning its fill, the
     * way the filling Worker does. */
    void Publish(const BlockId& key, const std::vector<std::uint8_t>& content)
    {
        ASSERT_TRUE(driver_->PrepareLoad(key).Success());
        auto owner = driver_->AcquireLoad(key);
        ASSERT_TRUE(owner.HasValue());
        std::memcpy(owner.Value().Data(), content.data(), kSlotSize);
        owner.Value().MarkReady();
        driver_->FinishLoad(key, true);
    }

    MockDmaEngine* engine_ = nullptr;
    MockDmaEngine* relay_ = nullptr;
    std::unique_ptr<MockLowerStore> lower_;
    std::unique_ptr<CacheBuffer> driver_;
    std::unique_ptr<CacheWorker> worker_;
    std::byte* meta_ = nullptr;
    std::byte* data_ = nullptr;
    std::size_t dataSize_ = 0;
};

TEST_F(CacheWorkerTest, DumpStagesWaitsAndPublishes)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    EXPECT_FALSE(driver_->Exist(a));  // the window hides the block

    std::vector<std::uint8_t> content = Pattern(0x5A);
    engine_->defer = true;
    ASSERT_TRUE(worker_->Dump(1, Job({a}, {FullPayload(content.data())})).Success());
    EXPECT_TRUE(worker_->GetFinished().empty());  // deferred: nothing settled

    engine_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());

    driver_->FinishDump(a, true);
    EXPECT_TRUE(driver_->Exist(a));
    auto read = driver_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read.Value().GetState(), CacheBuffer::HandleState::Ready);
    EXPECT_EQ(std::memcmp(read.Value().Data(), content.data(), kSlotSize), 0);
}

TEST_F(CacheWorkerTest, TwoWritersShareAWriteWindow)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    engine_->defer = true;

    // Two jobs on one window, each writing its own half: the window
    // admits both writers, and neither submission blocks the other.
    std::vector<std::uint8_t> first = Pattern(0x1D);
    std::vector<std::uint8_t> second = Pattern(0xD2);
    ASSERT_TRUE(worker_
                    ->Dump(1, Job(
                                  {
                                      a
    },
                                  {BlockPayload{{first.data()}, {kSlotSize / 2}, {0}}}))
                    .Success());
    ASSERT_TRUE(
        worker_
            ->Dump(2, Job(
                          {
                              a
    },
                          {BlockPayload{{second.data()}, {kSlotSize / 2}, {kSlotSize / 2}}}))
            .Success());
    ASSERT_EQ(engine_->submissions.size(), 2U);

    engine_->Poke();  // both copies settle inside the engine
    // Each job concludes its own bytes as its completion is taken; the
    // window stays open until every job of it has reported.
    const auto finished = worker_->GetFinished();
    ASSERT_EQ(finished.size(), 2U);
    EXPECT_EQ(finished[0], (std::pair<std::size_t, bool>{1U, true}));
    EXPECT_EQ(finished[1], (std::pair<std::size_t, bool>{2U, true}));

    driver_->FinishDump(a, true);  // the engine concludes the shared window
    auto read = driver_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read.Value().GetState(), CacheBuffer::HandleState::Ready);
    const std::uint8_t* slot = static_cast<const std::uint8_t*>(read.Value().Data());
    EXPECT_EQ(std::memcmp(slot, first.data(), kSlotSize / 2), 0);
    EXPECT_EQ(std::memcmp(slot + kSlotSize / 2, second.data(), kSlotSize / 2), 0);
}

TEST_F(CacheWorkerTest, AFailedCopyReportsFalseWithoutConcluding)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    engine_->failComplete = true;
    ASSERT_TRUE(worker_->Dump(1, Job({a}, {FullPayload(Pattern(0x7C).data())})).Success());

    const auto finished = worker_->GetFinished();
    ASSERT_EQ(finished.size(), 1U);
    EXPECT_EQ(finished[0].first, 1U);
    EXPECT_FALSE(finished[0].second);

    // The failure leg concludes nothing: the window is concluded by the
    // metadata plane alone, and its false conclusion releases the slot.
    driver_->FinishDump(a, false);
    EXPECT_FALSE(driver_->Exist(a));

    // The freed slot re-reserves and serves the next write cleanly.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    engine_->failComplete = false;
    std::vector<std::uint8_t> content = Pattern(0x53);
    ASSERT_TRUE(worker_->Dump(2, Job({a}, {FullPayload(content.data())})).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());
    driver_->FinishDump(a, true);
    auto read = driver_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read.Value().GetState(), CacheBuffer::HandleState::Ready);
    EXPECT_EQ(std::memcmp(read.Value().Data(), content.data(), kSlotSize), 0);
}

TEST_F(CacheWorkerTest, WaitCarriesTheEngineFailureStatus)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    engine_->defer = true;
    engine_->failComplete = true;
    std::vector<std::uint8_t> content = Pattern(0x41);
    ASSERT_TRUE(worker_->Dump(1, Job({a}, {FullPayload(content.data())})).Success());
    engine_->Poke();

    const Status st = worker_->Wait(1);
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::Unhealthy());
    driver_->FinishDump(a, false);
}

TEST_F(CacheWorkerTest, ASubmitRejectionFreesTheReservations)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    engine_->failSubmit = true;
    const Status st = worker_->Dump(1, Job({a}, {FullPayload(Pattern(0x8D).data())}));
    EXPECT_EQ(st, Status::General());
    EXPECT_TRUE(worker_->GetFinished().empty());  // no completion event follows

    // The window is concluded and reopened: a retried write goes through.
    driver_->FinishDump(a, false);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    std::vector<std::uint8_t> content = Pattern(0x9E);
    engine_->failSubmit = false;
    ASSERT_TRUE(worker_->Dump(2, Job({a}, {FullPayload(content.data())})).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());
    driver_->FinishDump(a, true);
    EXPECT_TRUE(driver_->Exist(a));
}

TEST_F(CacheWorkerTest, DumpWithoutAWriteWindowIsRejected)
{
    const BlockId a = KeyOf(1);
    const Status st = worker_->Dump(1, Job({a}, {FullPayload(Pattern(0x55).data())}));
    EXPECT_EQ(st, Status::InvalidParam());
    EXPECT_TRUE(engine_->submissions.empty());
    EXPECT_TRUE(worker_->GetFinished().empty());
}

TEST_F(CacheWorkerTest, AnOverwriteHidesTheBlockUntilConcluded)
{
    const BlockId a = KeyOf(1);

    // The first content, published through a full write window.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    auto first = driver_->AcquireDump(a);
    ASSERT_TRUE(first.HasValue());
    first.Value().Conclude();
    driver_->FinishDump(a, true);
    EXPECT_TRUE(driver_->Exist(a));

    // The overwrite: invisible for the window's duration, the new content
    // after its conclusion.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    EXPECT_FALSE(driver_->Exist(a));
    std::vector<std::uint8_t> content = Pattern(0xC2);
    ASSERT_TRUE(worker_->Dump(1, Job({a}, {FullPayload(content.data())})).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    driver_->FinishDump(a, true);
    EXPECT_TRUE(driver_->Exist(a));

    auto read = driver_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read.Value().GetState(), CacheBuffer::HandleState::Ready);
    EXPECT_EQ(std::memcmp(read.Value().Data(), content.data(), kSlotSize), 0);
}

TEST_F(CacheWorkerTest, MalformedJobsAreRejectedBeforeAnySideEffect)
{
    const BlockId a = KeyOf(1);
    std::vector<std::uint8_t> content = Pattern(0x31);
    void* const source = content.data();

    // The window stands open, so a rejection below can only come from the
    // validation itself: nothing may reach the engine or the job table.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());

    // Fewer payloads than blocks.
    EXPECT_EQ(worker_->Dump(1, Job({a}, {})), Status::InvalidParam());
    // An empty payload.
    EXPECT_EQ(worker_->Dump(1, Job({a}, {BlockPayload{}})), Status::InvalidParam());
    // Column lengths disagree.
    EXPECT_EQ(worker_->Dump(1, Job(
                                   {
                                       a
    },
                                   {BlockPayload{{source, source}, {kSlotSize}, {0}}})),
              Status::InvalidParam());
    // A segment longer than the block.
    EXPECT_EQ(worker_->Dump(1, Job(
                                   {
                                       a
    },
                                   {BlockPayload{{source}, {kSlotSize + 1}, {0}}})),
              Status::InvalidParam());
    // A segment past the block's end.
    EXPECT_EQ(worker_->Dump(1, Job(
                                   {
                                       a
    },
                                   {BlockPayload{{source}, {kSlotSize}, {1}}})),
              Status::InvalidParam());
    // The same block twice: two payloads would race one slot.
    EXPECT_EQ(worker_->Dump(1, Job({a, a}, {FullPayload(source), FullPayload(source)})),
              Status::InvalidParam());
    // None of it reached the engine or the job table.
    EXPECT_TRUE(engine_->submissions.empty());
    EXPECT_TRUE(worker_->GetFinished().empty());

    // An in-flight id is refused.
    ASSERT_TRUE(worker_->Dump(1, Job({a}, {FullPayload(source)})).Success());
    EXPECT_EQ(worker_->Dump(1, Job({a}, {FullPayload(source)})), Status::DuplicateKey());
    EXPECT_TRUE(worker_->Wait(1).Success());
    driver_->FinishDump(a, true);
}

TEST_F(CacheWorkerTest, AnEmptyJobCompletesByConstruction)
{
    ASSERT_TRUE(worker_->Dump(1, Job({}, {})).Success());

    // Consumed through Wait, exactly once.
    EXPECT_EQ(worker_->Wait(1), Status::Ok());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());

    // Consumed through GetFinished, exactly once.
    ASSERT_TRUE(worker_->Dump(2, Job({}, {})).Success());
    const auto finished = worker_->GetFinished();
    ASSERT_EQ(finished.size(), 1U);
    EXPECT_EQ(finished[0].first, 2U);
    EXPECT_TRUE(finished[0].second);
    EXPECT_TRUE(worker_->GetFinished().empty());
}

TEST_F(CacheWorkerTest, CompletionIsReportedExactlyOnceAndIdsAreReusable)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);

    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    ASSERT_TRUE(worker_->Dump(5, Job({a}, {FullPayload(Pattern(0xD3).data())})).Success());

    const auto finished = worker_->GetFinished();
    ASSERT_EQ(finished.size(), 1U);
    EXPECT_EQ(finished[0].first, 5U);
    EXPECT_TRUE(finished[0].second);
    EXPECT_EQ(worker_->Wait(5), Status::InvalidParam());  // already consumed
    EXPECT_TRUE(worker_->GetFinished().empty());
    driver_->FinishDump(a, true);

    // The consumed id is free again.
    ASSERT_TRUE(driver_->PrepareDump(b).Success());
    ASSERT_TRUE(worker_->Dump(5, Job({b}, {FullPayload(Pattern(0xE4).data())})).Success());
    EXPECT_TRUE(worker_->Wait(5).Success());
    driver_->FinishDump(b, true);
}

TEST_F(CacheWorkerTest, TheSubmissionCarriesTheJobShape)
{
    EXPECT_EQ(engine_->initParam.scope, Transfer::DmaEngine::Scope::D2H);
    EXPECT_EQ(engine_->initParam.maxLength, kSlotSize);
    EXPECT_EQ(engine_->initParam.hostBase, static_cast<void*>(data_));
    EXPECT_EQ(engine_->initParam.nStream, 2U);

    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    // The buffer's window API is per block: one window per key.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    ASSERT_TRUE(driver_->PrepareDump(b).Success());
    engine_->defer = true;

    std::vector<std::uint8_t> first = Pattern(0x0F);
    std::vector<std::uint8_t> second = Pattern(0xF0);
    JobDescriptor job =
        Job({a, b}, {SplitPayload(first.data(), second.data()), FullPayload(second.data())});
    job.prerequisiteHandle = 0x1234;
    ASSERT_TRUE(worker_->Dump(3, std::move(job)).Success());

    ASSERT_EQ(engine_->submissions.size(), 1U);
    const auto& submission = engine_->submissions[0];
    EXPECT_EQ(submission.jobId, 3U);
    EXPECT_EQ(submission.job.prerequisite, 0x1234U);
    // One group per block, with the block's own segment count.
    EXPECT_EQ(submission.job.nSegmentPerGroup, (std::vector<std::size_t>{2, 1}));
    EXPECT_EQ(submission.job.sizes,
              (std::vector<std::size_t>{kSlotSize / 2, kSlotSize / 2, kSlotSize}));

    // Destinations: the reserved slots, at each payload's own offsets.
    auto joinedA = driver_->AcquireDump(a);
    auto joinedB = driver_->AcquireDump(b);
    ASSERT_TRUE(joinedA.HasValue());
    ASSERT_TRUE(joinedB.HasValue());
    auto* const slotA = static_cast<std::uint8_t*>(joinedA.Value().Data());
    auto* const slotB = static_cast<std::uint8_t*>(joinedB.Value().Data());
    const std::vector<void*> destinations{slotA, slotA + kSlotSize / 2, slotB};
    EXPECT_EQ(submission.job.destinations, destinations);
    const std::vector<const void*> sources{first.data(), second.data(), second.data()};
    EXPECT_EQ(submission.job.sources, sources);

    engine_->Poke();
    EXPECT_TRUE(worker_->Wait(3).Success());
    // The staged halves: segments one and two of block a, then block b.
    EXPECT_EQ(std::memcmp(slotA, first.data(), kSlotSize / 2), 0);
    EXPECT_EQ(std::memcmp(slotA + kSlotSize / 2, second.data(), kSlotSize / 2), 0);
    EXPECT_EQ(std::memcmp(slotB, second.data(), kSlotSize), 0);
    driver_->FinishDump(a, true);
    driver_->FinishDump(b, true);
}

TEST_F(CacheWorkerTest, AHitIsRelayedStraightFromTheSlot)
{
    const BlockId a = KeyOf(1);
    // Publish first: a full write window driven by the metadata side.
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    auto staged = driver_->AcquireDump(a);
    ASSERT_TRUE(staged.HasValue());
    const std::vector<std::uint8_t> content = Pattern(0x5A);
    std::memcpy(staged.Value().Data(), content.data(), kSlotSize);
    staged.Value().Conclude();
    driver_->FinishDump(a, true);
    EXPECT_TRUE(driver_->Exist(a));

    // The read window pins the hit; the delivery comes off the slot
    // without a single call below.
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_EQ(std::memcmp(device.data(), content.data(), kSlotSize), 0);
    EXPECT_TRUE(lower_->Calls().empty());
    ASSERT_EQ(relay_->submissions.size(), 1U);
    EXPECT_EQ(relay_->submissions[0].job.destinations, (std::vector<void*>{device.data()}));
    driver_->FinishLoad(a, true);
}

TEST_F(CacheWorkerTest, AnOwnedMissIsFilledBelowAndRelayedPerBlock)
{
    EXPECT_EQ(relay_->initParam.scope, Transfer::DmaEngine::Scope::H2D);
    EXPECT_EQ(relay_->initParam.maxLength, kSlotSize);
    EXPECT_EQ(relay_->initParam.hostBase, static_cast<void*>(data_));

    const BlockId keys[3] = {KeyOf(1), KeyOf(2), KeyOf(3)};
    for (const BlockId& key : keys) { ASSERT_TRUE(driver_->PrepareLoad(key).Success()); }

    std::vector<std::vector<std::uint8_t>> device(3, std::vector<std::uint8_t>(kSlotSize, 0x11));
    std::vector<BlockPayload> payloads;
    for (int i = 0; i < 3; ++i) { payloads.push_back(FullPayload(device[i].data())); }
    ASSERT_TRUE(worker_->Load(1, Job({keys[0], keys[1], keys[2]}, std::move(payloads))).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(
            std::memcmp(device[i].data(), MockLowerStore::ContentOf(keys[i]).data(), kSlotSize), 0);
    }

    // tierBatchSize 2: the misses went down in two batches, both
    // submitted before the first completion was taken.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{keys[0], keys[1]}));
    EXPECT_EQ(calls[1].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[1].keys, (std::vector<BlockId>{keys[2]}));

    // One relay submission per block.
    ASSERT_EQ(relay_->submissions.size(), 3U);
    for (const BlockId& key : keys) { driver_->FinishLoad(key, true); }
}

TEST_F(CacheWorkerTest, TheFillNotificationPrecedesTheJobCompletion)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    lower_->defer = true;
    relay_->defer = true;
    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());

    auto joined = driver_->AcquireLoad(a);  // a waiter on the fill this worker drives
    ASSERT_TRUE(joined.HasValue());
    EXPECT_FALSE(joined.Value().Owner());

    // The deferred fill must sit in the mock before Poke can release it.
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    lower_->Poke();  // the fill lands; the reactor takes it, marks, relays
    // The notification flips while the relay is still in flight: the
    // content is consumable before the job is complete.
    for (int spin = 0; joined.Value().GetState() != CacheBuffer::HandleState::Ready; ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(worker_->GetFinished().empty());  // the relay is still in flight

    // The deferred relay must sit in the mock before Poke can release it.
    for (int spin = 0; relay_->accepted.load() < 1; ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    relay_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_EQ(std::memcmp(device.data(), MockLowerStore::ContentOf(a).data(), kSlotSize), 0);
    driver_->FinishLoad(a, true);
}

TEST_F(CacheWorkerTest, AWaiterJoinsAForeignFillAndDelivers)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    auto owner = driver_->AcquireLoad(a);
    ASSERT_TRUE(owner.HasValue());
    EXPECT_TRUE(owner.Value().Owner());  // the fill obligation belongs to the driver

    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());

    const std::vector<std::uint8_t> content = Pattern(0x3C);
    std::memcpy(owner.Value().Data(), content.data(), kSlotSize);
    owner.Value().MarkReady();  // the joined fill concludes

    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_EQ(std::memcmp(device.data(), content.data(), kSlotSize), 0);
    EXPECT_TRUE(lower_->Calls().empty());  // the fill was never this worker's to drive
    driver_->FinishLoad(a, true);
}

TEST_F(CacheWorkerTest, AWaiterSeeingAnAbandonedFillFailsItsJob)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    auto owner = driver_->AcquireLoad(a);
    ASSERT_TRUE(owner.HasValue());
    std::vector<std::uint8_t> device(kSlotSize, 0x11);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());
    owner.Value().MarkFailed();

    EXPECT_EQ(worker_->Wait(1), Status::Unhealthy());
    EXPECT_EQ(device[0], 0x11);  // the delivery never landed
    EXPECT_TRUE(relay_->submissions.empty());
    driver_->FinishLoad(a, false);
}

TEST_F(CacheWorkerTest, AnOwnedFillWithoutALowerStoreIsRejected)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);

    // A worker with no store below: a miss it owns has no source.
    auto attached = CacheBuffer::Open(meta_, data_);
    ASSERT_TRUE(attached.HasValue());
    CacheWorker noLower(std::move(attached.Value()), WorkerConfig());
    auto dump = std::make_unique<MockDmaEngine>();
    auto relayFactory = []() -> Expected<std::unique_ptr<Transfer::DmaEngine>> {
        auto relay = std::make_unique<MockDmaEngine>();
        relay->h2d = true;
        return std::unique_ptr<Transfer::DmaEngine>{std::move(relay)};
    };
    ASSERT_TRUE(
        noLower.Setup(std::move(dump), std::move(relayFactory), data_, dataSize_).Success());

    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    std::vector<std::uint8_t> device(kSlotSize, 0);
    EXPECT_EQ(noLower.Load(1, Job({a}, {FullPayload(device.data())})), Status::Unsupported());
    auto abandoned = driver_->AcquireLoad(a);  // the owned fill was flipped
    ASSERT_TRUE(abandoned.HasValue());
    EXPECT_EQ(abandoned.Value().GetState(), CacheBuffer::HandleState::Failed);
    driver_->FinishLoad(a, false);

    // A hit needs no store below: the reader half works unconfigured.
    ASSERT_TRUE(driver_->PrepareDump(b).Success());
    auto staged = driver_->AcquireDump(b);
    ASSERT_TRUE(staged.HasValue());
    const std::vector<std::uint8_t> content = Pattern(0x6D);
    std::memcpy(staged.Value().Data(), content.data(), kSlotSize);
    staged.Value().Conclude();
    driver_->FinishDump(b, true);
    ASSERT_TRUE(driver_->PrepareLoad(b).Success());
    ASSERT_TRUE(noLower.Load(2, Job({b}, {FullPayload(device.data())})).Success());
    EXPECT_TRUE(noLower.Wait(2).Success());
    EXPECT_EQ(std::memcmp(device.data(), content.data(), kSlotSize), 0);
    driver_->FinishLoad(b, true);
}  // noLower goes down with its jobs consumed

TEST_F(CacheWorkerTest, ALoadRejectionBelowAbandonsTheFill)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    lower_->failSubmit = true;
    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Unhealthy());

    // The refused submission left the lower leg at exactly one call: the
    // window below is not this half's to close.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    auto abandoned = driver_->AcquireLoad(a);
    ASSERT_TRUE(abandoned.HasValue());
    EXPECT_EQ(abandoned.Value().GetState(), CacheBuffer::HandleState::Failed);
    driver_->FinishLoad(a, false);
}

TEST_F(CacheWorkerTest, AFalseLowerCompletionAbandonsTheFill)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    lower_->failComplete = true;
    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Unhealthy());

    // The fill failed as its completion was taken: the lower leg stays a
    // single load call.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    auto abandoned = driver_->AcquireLoad(a);
    ASSERT_TRUE(abandoned.HasValue());
    EXPECT_EQ(abandoned.Value().GetState(), CacheBuffer::HandleState::Failed);
    driver_->FinishLoad(a, false);
}

TEST_F(CacheWorkerTest, ARelayFailureKeepsTheSlotReadyAndFailsTheJob)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    relay_->failComplete = true;
    std::vector<std::uint8_t> device(kSlotSize, 0x77);
    ASSERT_TRUE(worker_->Load(1, Job({a}, {FullPayload(device.data())})).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Unhealthy());
    EXPECT_EQ(device[0], 0x77);  // the delivery never landed

    // The fill itself is valid: the slot stands ready for anyone else.
    auto joined = driver_->AcquireLoad(a);
    ASSERT_TRUE(joined.HasValue());
    EXPECT_EQ(joined.Value().GetState(), CacheBuffer::HandleState::Ready);
    EXPECT_EQ(std::memcmp(joined.Value().Data(), MockLowerStore::ContentOf(a).data(), kSlotSize),
              0);
    driver_->FinishLoad(a, true);
}

TEST_F(CacheWorkerTest, AFailingBatchDoesNotStopTheLaterBatches)
{
    const BlockId keys[3] = {KeyOf(1), KeyOf(2), KeyOf(3)};
    for (const BlockId& key : keys) { ASSERT_TRUE(driver_->PrepareLoad(key).Success()); }
    lower_->failingKeys = {keys[0]};

    std::vector<std::vector<std::uint8_t>> device(3, std::vector<std::uint8_t>(kSlotSize, 0x22));
    std::vector<BlockPayload> payloads;
    for (int i = 0; i < 3; ++i) { payloads.push_back(FullPayload(device[i].data())); }
    ASSERT_TRUE(worker_->Load(1, Job({keys[0], keys[1], keys[2]}, std::move(payloads))).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Unhealthy());

    // The first batch failed with both of its blocks; the second
    // delivered its own.
    EXPECT_EQ(device[0][0], 0x22);
    EXPECT_EQ(device[1][0], 0x22);
    EXPECT_EQ(std::memcmp(device[2].data(), MockLowerStore::ContentOf(keys[2]).data(), kSlotSize),
              0);
    ASSERT_EQ(relay_->submissions.size(), 1U);  // only the surviving block was relayed

    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{keys[0], keys[1]}));
    EXPECT_EQ(calls[1].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[1].keys, (std::vector<BlockId>{keys[2]}));

    driver_->FinishLoad(keys[0], false);
    driver_->FinishLoad(keys[1], false);
    driver_->FinishLoad(keys[2], true);
}

TEST_F(CacheWorkerTest, IdsAreArbitratedAcrossTheTwoHalves)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    ASSERT_TRUE(driver_->PrepareLoad(b).Success());
    engine_->defer = true;
    lower_->defer = true;

    std::vector<std::uint8_t> content = Pattern(0x21);
    std::vector<std::uint8_t> device(kSlotSize, 0);
    ASSERT_TRUE(worker_->Dump(7, Job({a}, {FullPayload(content.data())})).Success());
    EXPECT_EQ(worker_->Load(7, Job({b}, {FullPayload(content.data())})), Status::DuplicateKey());

    ASSERT_TRUE(worker_->Load(8, Job({b}, {FullPayload(device.data())})).Success());
    EXPECT_EQ(worker_->Dump(8, Job({a}, {FullPayload(content.data())})), Status::DuplicateKey());

    engine_->Poke();
    EXPECT_TRUE(worker_->Wait(7).Success());
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    lower_->Poke();
    EXPECT_TRUE(worker_->Wait(8).Success());
    driver_->FinishDump(a, true);
    driver_->FinishLoad(b, true);
}

TEST_F(CacheWorkerTest, ARollbackFlipsOnlyTheOwnedHandles)
{
    const BlockId windowed = KeyOf(1);
    const BlockId absent = KeyOf(2);
    std::vector<std::uint8_t> device(kSlotSize, 0);

    // The windowed block is claimed first; the absent one aborts the
    // job and the claimed fill is abandoned.
    ASSERT_TRUE(driver_->PrepareLoad(windowed).Success());
    EXPECT_EQ(worker_->Load(1, Job({windowed, absent},
                                   {FullPayload(device.data()), FullPayload(device.data())})),
              Status::InvalidParam());
    auto abandoned = driver_->AcquireLoad(windowed);
    ASSERT_TRUE(abandoned.HasValue());
    EXPECT_EQ(abandoned.Value().GetState(), CacheBuffer::HandleState::Failed);
    driver_->FinishLoad(windowed, false);

    // Nothing was claimed when the absent block came first: the
    // windowed block's fill obligation is untouched.
    ASSERT_TRUE(driver_->PrepareLoad(windowed).Success());
    EXPECT_EQ(worker_->Load(2, Job({absent, windowed},
                                   {FullPayload(device.data()), FullPayload(device.data())})),
              Status::InvalidParam());
    auto owner = driver_->AcquireLoad(windowed);
    ASSERT_TRUE(owner.HasValue());
    EXPECT_TRUE(owner.Value().Owner());
    owner.Value().MarkFailed();
    driver_->FinishLoad(windowed, false);
}

TEST_F(CacheWorkerTest, TheRelayCarriesThePrerequisiteAndTheLowerDoesNot)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    ASSERT_TRUE(driver_->PrepareLoad(b).Success());

    std::vector<std::uint8_t> toA(kSlotSize, 0);
    std::vector<std::uint8_t> toB(kSlotSize, 0);
    JobDescriptor job = Job({a, b}, {FullPayload(toA.data()), FullPayload(toB.data())});
    job.prerequisiteHandle = 0x1234;
    ASSERT_TRUE(worker_->Load(1, std::move(job)).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());

    ASSERT_EQ(relay_->submissions.size(), 2U);
    EXPECT_EQ(relay_->submissions[0].job.prerequisite, 0x1234U);
    EXPECT_EQ(relay_->submissions[1].job.prerequisite, 0x1234U);
    // The lower leg never touches the device: no stream to order.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 1U);  // one load batch, nothing else
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[0].prerequisite, 0U);
    driver_->FinishLoad(a, true);
    driver_->FinishLoad(b, true);
}

TEST_F(CacheWorkerTest, EmptyLoadJobsCompleteAndLoadsAreHarvestedFirst)
{
    EXPECT_EQ(worker_->Wait(99), Status::InvalidParam());  // unknown id

    // Consumed through Wait, exactly once.
    ASSERT_TRUE(worker_->Load(1, Job({}, {})).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Ok());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());

    // Consumed through GetFinished, exactly once, ahead of the dump
    // completions of the same call.
    ASSERT_TRUE(worker_->Load(2, Job({}, {})).Success());
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareDump(a).Success());
    ASSERT_TRUE(worker_->Dump(3, Job({a}, {FullPayload(Pattern(0x42).data())})).Success());
    const auto finished = worker_->GetFinished();
    ASSERT_EQ(finished.size(), 2U);
    EXPECT_EQ(finished[0], (std::pair<std::size_t, bool>{2U, true}));
    EXPECT_EQ(finished[1], (std::pair<std::size_t, bool>{3U, true}));
    EXPECT_EQ(worker_->Wait(2), Status::InvalidParam());  // already consumed
    EXPECT_TRUE(worker_->GetFinished().empty());
    driver_->FinishDump(a, true);
}

TEST_F(CacheWorkerTest, PrefetchFetchesOwnedFillsIntoTheirSlots)
{
    const BlockId keys[3] = {KeyOf(1), KeyOf(2), KeyOf(3)};
    for (const BlockId& key : keys) { ASSERT_TRUE(driver_->PrepareLoad(key).Success()); }

    ASSERT_TRUE(worker_->Prefetch(1, {keys[0], keys[1], keys[2]}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());

    // tierBatchSize 2: the owned fills went down in two batches.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{keys[0], keys[1]}));
    EXPECT_EQ(calls[1].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[1].keys, (std::vector<BlockId>{keys[2]}));

    // The stage is the whole delivery: the relay engine never turns.
    EXPECT_TRUE(relay_->submissions.empty());

    // The fills landed in the slots and are readable through the window.
    for (const BlockId& key : keys) {
        auto read = driver_->AcquireLoad(key);
        ASSERT_TRUE(read.HasValue());
        EXPECT_EQ(read.Value().GetState(), CacheBuffer::HandleState::Ready);
        EXPECT_EQ(
            std::memcmp(read.Value().Data(), MockLowerStore::ContentOf(key).data(), kSlotSize), 0);
        driver_->FinishLoad(key, true);
    }
    for (const BlockId& key : keys) { EXPECT_TRUE(driver_->Exist(key)); }
}

TEST_F(CacheWorkerTest, APrefetchHintWaitsOnNobody)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    lower_->defer = true;

    // This worker owns the fill: the job sits on the deferred batch.
    ASSERT_TRUE(worker_->Prefetch(1, {a}).Success());
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // A second prefetch over the same window is a waiter: the shared
    // fill already vouches for its hint, so it settles on the spot.
    ASSERT_TRUE(worker_->Prefetch(2, {a}).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());

    // The single flight held exactly one lower batch.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kLoad);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{a}));

    lower_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());
    driver_->FinishLoad(a, true);
}

TEST_F(CacheWorkerTest, APrefetchOverAPublishedBlockStagesNothing)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    auto owner = driver_->AcquireLoad(a);
    ASSERT_TRUE(owner.HasValue());
    const std::vector<std::uint8_t> content = Pattern(0x66);
    std::memcpy(owner.Value().Data(), content.data(), kSlotSize);
    owner.Value().MarkReady();
    driver_->FinishLoad(a, true);

    // The slot already holds the content: the hint is a reader, settles
    // on the spot, and nothing moves anywhere.
    ASSERT_TRUE(worker_->Prefetch(1, {a}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_TRUE(lower_->Calls().empty());
    EXPECT_TRUE(relay_->submissions.empty());
}

TEST_F(CacheWorkerTest, PrefetchWithoutAReadWindowIsRejected)
{
    const BlockId a = KeyOf(1);
    EXPECT_EQ(worker_->Prefetch(1, {a}), Status::InvalidParam());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());  // never accepted
}

TEST_F(CacheWorkerTest, PrefetchJobsShareTheLoadAndDumpIdSpace)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    ASSERT_TRUE(driver_->PrepareDump(b).Success());

    // A block appearing twice would race into one slot.
    EXPECT_EQ(worker_->Prefetch(1, {a, a}), Status::InvalidParam());

    // The id space is shared with Load and Dump.
    std::vector<std::uint8_t> content = Pattern(0x31);
    ASSERT_TRUE(worker_->Dump(1, Job({b}, {FullPayload(content.data())})).Success());
    EXPECT_EQ(worker_->Prefetch(1, {a}), Status::DuplicateKey());
    EXPECT_EQ(worker_->Load(1, Job({a}, {FullPayload(content.data())})), Status::DuplicateKey());
    EXPECT_TRUE(worker_->Wait(1).Success());

    // With the dump reported, the id is free again.
    ASSERT_TRUE(worker_->Prefetch(1, {a}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    driver_->FinishLoad(a, true);
    driver_->FinishDump(b, true);
}

TEST_F(CacheWorkerTest, AFailedLowerFillFailsThePrefetchJob)
{
    const BlockId a = KeyOf(1);
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());
    lower_->failingKeys.insert(a);
    ASSERT_TRUE(worker_->Prefetch(1, {a}).Success());

    EXPECT_FALSE(worker_->Wait(1).Success());

    // The abandoned fill leaves the window to the metadata plane's own
    // false conclusion, which releases the slot.
    driver_->FinishLoad(a, false);
    EXPECT_FALSE(driver_->Exist(a));
}

TEST_F(CacheWorkerTest, AnEmptyPrefetchJobIsCompleteOnSubmission)
{
    ASSERT_TRUE(worker_->Prefetch(1, {}).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Ok());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());  // already consumed
}

TEST_F(CacheWorkerTest, OffloadDrainsPublishedBlocksInLowerBatches)
{
    const BlockId keys[3] = {KeyOf(1), KeyOf(2), KeyOf(3)};
    const std::vector<std::uint8_t> contents[3] = {Pattern(0x51), Pattern(0x52), Pattern(0x53)};
    for (int i = 0; i < 3; ++i) { Publish(keys[i], contents[i]); }

    ASSERT_TRUE(worker_->Offload(1, {keys[0], keys[1], keys[2]}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());

    // tierBatchSize 2: the drains went down in two batches, both reading
    // the slots themselves.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kDump);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{keys[0], keys[1]}));
    EXPECT_EQ(calls[1].kind, MockLowerStore::Call::kDump);
    EXPECT_EQ(calls[1].keys, (std::vector<BlockId>{keys[2]}));

    // The relay engine never turns: a drain has no device leg.
    EXPECT_TRUE(relay_->submissions.empty());

    // The store below holds the slots' content, and the slots still do.
    const auto drained = lower_->Drained();
    for (int i = 0; i < 3; ++i) {
        const auto it = drained.find(keys[i]);
        ASSERT_TRUE(it != drained.end());
        EXPECT_EQ(it->second, contents[i]);
        EXPECT_TRUE(driver_->Exist(keys[i]));
        auto read = driver_->AcquireLoad(keys[i]);
        ASSERT_TRUE(read.HasValue());
        EXPECT_EQ(std::memcmp(read.Value().Data(), contents[i].data(), kSlotSize), 0);
    }
}

TEST_F(CacheWorkerTest, AnOffloadJobWaitsForItsLowerDrain)
{
    const BlockId a = KeyOf(1);
    const std::vector<std::uint8_t> content = Pattern(0x61);
    Publish(a, content);
    lower_->defer = true;

    ASSERT_TRUE(worker_->Offload(1, {a}).Success());
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // The job sits on the deferred batch: nothing is reported yet.
    EXPECT_TRUE(worker_->GetFinished().empty());

    lower_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_EQ(lower_->Drained().count(a), 1U);
}

TEST_F(CacheWorkerTest, AnOffloadBlockMustBePublished)
{
    const BlockId absent = KeyOf(1);
    const BlockId filling = KeyOf(2);
    ASSERT_TRUE(driver_->PrepareLoad(filling).Success());  // reserves the fill

    // An absent block has no window at all.
    EXPECT_EQ(worker_->Offload(1, {absent}), Status::InvalidParam());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());  // never accepted

    // A block still filling is not published: the job is refused whole.
    EXPECT_EQ(worker_->Offload(2, {filling}), Status::InvalidParam());
    EXPECT_EQ(worker_->Wait(2), Status::InvalidParam());  // never accepted

    // The refused acquisition abandoned the fill it claimed.
    auto joined = driver_->AcquireLoad(filling);
    ASSERT_TRUE(joined.HasValue());
    EXPECT_EQ(joined.Value().GetState(), CacheBuffer::HandleState::Failed);
    driver_->FinishLoad(filling, false);
}

TEST_F(CacheWorkerTest, OffloadJobsShareTheLoadAndDumpIdSpace)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    Publish(a, Pattern(0x71));

    // A block appearing twice would drain one slot into two legs.
    EXPECT_EQ(worker_->Offload(1, {a, a}), Status::InvalidParam());

    // The id space is shared with Load and Dump.
    ASSERT_TRUE(driver_->PrepareDump(b).Success());
    std::vector<std::uint8_t> content = Pattern(0x31);
    ASSERT_TRUE(worker_->Dump(1, Job({b}, {FullPayload(content.data())})).Success());
    EXPECT_EQ(worker_->Offload(1, {a}), Status::DuplicateKey());
    EXPECT_EQ(worker_->Load(1, Job({a}, {FullPayload(content.data())})), Status::DuplicateKey());
    EXPECT_TRUE(worker_->Wait(1).Success());

    // With the dump reported, the id is free again.
    ASSERT_TRUE(worker_->Offload(1, {a}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    driver_->FinishDump(b, true);
}

TEST_F(CacheWorkerTest, AFailedLowerDrainFailsTheOffloadJob)
{
    const BlockId a = KeyOf(1);
    const std::vector<std::uint8_t> content = Pattern(0x81);
    Publish(a, content);
    lower_->failingKeys.insert(a);
    ASSERT_TRUE(worker_->Offload(1, {a}).Success());

    EXPECT_FALSE(worker_->Wait(1).Success());

    // The block is untouched: a drain never modifies its slot.
    EXPECT_TRUE(driver_->Exist(a));
    auto read = driver_->AcquireLoad(a);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(std::memcmp(read.Value().Data(), content.data(), kSlotSize), 0);
}

TEST_F(CacheWorkerTest, ALowerDrainSubmissionRefusalFailsTheOffloadJob)
{
    const BlockId a = KeyOf(1);
    Publish(a, Pattern(0x91));
    lower_->failSubmit = true;

    ASSERT_TRUE(worker_->Offload(1, {a}).Success());
    EXPECT_FALSE(worker_->Wait(1).Success());
}

TEST_F(CacheWorkerTest, AnEmptyOffloadJobIsCompleteOnSubmission)
{
    ASSERT_TRUE(worker_->Offload(1, {}).Success());
    EXPECT_EQ(worker_->Wait(1), Status::Ok());
    EXPECT_EQ(worker_->Wait(1), Status::InvalidParam());  // already consumed
}

TEST_F(CacheWorkerTest, ADuplicateOffloadJobDrainsTheBlockOnce)
{
    const BlockId a = KeyOf(1);
    const std::vector<std::uint8_t> content = Pattern(0xA1);
    Publish(a, content);

    // Two jobs over the same block: the first claims the drain, the
    // second skips it as already covered.
    ASSERT_TRUE(worker_->Offload(1, {a}).Success());
    ASSERT_TRUE(worker_->Offload(2, {a}).Success());
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());

    // The store below saw exactly one drain of the block.
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 1U);
    EXPECT_EQ(calls[0].kind, MockLowerStore::Call::kDump);
    EXPECT_EQ(calls[0].keys, (std::vector<BlockId>{a}));
    const auto drained = lower_->Drained();
    ASSERT_EQ(drained.count(a), 1U);
    EXPECT_EQ(drained.at(a), content);
}

TEST_F(CacheWorkerTest, AnAllLoserOffloadJobCompletesAheadOfItsCoveringDrain)
{
    const BlockId a = KeyOf(1);
    Publish(a, Pattern(0xB1));
    lower_->defer = true;

    ASSERT_TRUE(worker_->Offload(1, {a}).Success());
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // The job whose every block is covered settles on the spot, ahead
    // of the drain still holding the deferred batch below.
    ASSERT_TRUE(worker_->Offload(2, {a}).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());
    EXPECT_TRUE(worker_->GetFinished().empty());  // job 1 still hangs below

    lower_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_EQ(lower_->Drained().count(a), 1U);
}

TEST_F(CacheWorkerTest, OffloadLegsOfOverlappingJobsSplitDisjointly)
{
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    const BlockId c = KeyOf(3);
    Publish(a, Pattern(0xC1));
    Publish(b, Pattern(0xC2));
    Publish(c, Pattern(0xC3));
    lower_->defer = true;

    ASSERT_TRUE(worker_->Offload(1, {a, b}).Success());
    for (int spin = 0; !lower_->HasPendingBatch(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // The overlap on b stays with its first claimer: job 2 takes only
    // the uncovered leg.
    ASSERT_TRUE(worker_->Offload(2, {b, c}).Success());
    for (int spin = 0; lower_->Calls().size() < 2; ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto calls = lower_->Calls();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[1].keys, (std::vector<BlockId>{c}));

    lower_->Poke();
    EXPECT_TRUE(worker_->Wait(1).Success());
    EXPECT_TRUE(worker_->Wait(2).Success());

    // Every block left below exactly once.
    const auto drained = lower_->Drained();
    EXPECT_EQ(drained.count(a), 1U);
    EXPECT_EQ(drained.count(b), 1U);
    EXPECT_EQ(drained.count(c), 1U);
}

TEST_F(CacheWorkerTest, RelayEngineFullLifecycleStaysOnReactorThread)
{
    struct ThreadTrace {
        std::thread::id createdOn;
        std::thread::id setupOn;
        std::thread::id submitOn;
        std::thread::id pollOn;
        std::thread::id destroyedOn;
    };

    class TracingRelayEngine final : public Transfer::DmaEngine {
    public:
        explicit TracingRelayEngine(ThreadTrace* trace) : trace_(trace)
        {
            trace_->createdOn = std::this_thread::get_id();
            inner_.h2d = true;
        }
        ~TracingRelayEngine() override { trace_->destroyedOn = std::this_thread::get_id(); }

        Status Setup(const InitParam& param) override
        {
            trace_->setupOn = std::this_thread::get_id();
            return inner_.Setup(param);
        }
        Status SubmitH2DBatch(std::size_t jobId, const DmaJob& job) override
        {
            trace_->submitOn = std::this_thread::get_id();
            return inner_.SubmitH2DBatch(jobId, job);
        }
        Status SubmitD2HBatch(std::size_t jobId, const DmaJob& job) override
        {
            return inner_.SubmitD2HBatch(jobId, job);
        }
        Expected<std::vector<std::pair<std::size_t, bool>>> GetFinished() override
        {
            trace_->pollOn = std::this_thread::get_id();
            return inner_.GetFinished();
        }
        Status Wait(std::size_t jobId) override { return inner_.Wait(jobId); }
        Status Synchronize() override { return inner_.Synchronize(); }

    private:
        ThreadTrace* trace_;
        MockDmaEngine inner_;
    };

    const BlockId a = KeyOf(1);
    Publish(a, Pattern(0xD1));
    ASSERT_TRUE(driver_->PrepareLoad(a).Success());

    const std::thread::id mainThread = std::this_thread::get_id();
    ThreadTrace trace;
    {
        auto attached = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(attached.HasValue());
        CacheWorker isolated(std::move(attached.Value()), WorkerConfig());
        auto dump = std::make_unique<MockDmaEngine>();
        auto relayFactory = [&trace]() -> Expected<std::unique_ptr<Transfer::DmaEngine>> {
            return std::unique_ptr<Transfer::DmaEngine>{
                std::make_unique<TracingRelayEngine>(&trace)};
        };
        ASSERT_TRUE(
            isolated.Setup(std::move(dump), std::move(relayFactory), data_, dataSize_).Success());

        std::vector<std::uint8_t> device(kSlotSize, 0);
        ASSERT_TRUE(isolated.Load(1, Job({a}, {FullPayload(device.data())})).Success());
        ASSERT_TRUE(isolated.Wait(1).Success());
    }
    driver_->FinishLoad(a, true);

    EXPECT_NE(trace.createdOn, mainThread);
    EXPECT_EQ(trace.setupOn, trace.createdOn);
    EXPECT_EQ(trace.submitOn, trace.createdOn);
    EXPECT_EQ(trace.pollOn, trace.createdOn);
    EXPECT_EQ(trace.destroyedOn, trace.createdOn);
}

TEST_F(CacheWorkerTest, RelayEngineFactoryOrSetupFailureFailsWorkerSetup)
{
    {
        auto attached = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(attached.HasValue());
        CacheWorker worker(std::move(attached.Value()), WorkerConfig());
        auto dump = std::make_unique<MockDmaEngine>();
        auto failingFactory = []() -> Expected<std::unique_ptr<Transfer::DmaEngine>> {
            return Status::NotFound("relay factory failed");
        };
        EXPECT_EQ(worker.Setup(std::move(dump), std::move(failingFactory), data_, dataSize_),
                  Status::NotFound());
    }
    {
        class FailingSetupEngine final : public Transfer::DmaEngine {
        public:
            explicit FailingSetupEngine(std::thread::id* destroyedOn) : destroyedOn_(destroyedOn) {}
            ~FailingSetupEngine() override { *destroyedOn_ = std::this_thread::get_id(); }
            Status Setup(const InitParam&) override
            {
                return Status::OsApiError("relay setup failed");
            }
            Status SubmitH2DBatch(std::size_t, const DmaJob&) override { return Status::Ok(); }
            Status SubmitD2HBatch(std::size_t, const DmaJob&) override { return Status::Ok(); }
            Expected<std::vector<std::pair<std::size_t, bool>>> GetFinished() override
            {
                return std::vector<std::pair<std::size_t, bool>>{};
            }
            Status Wait(std::size_t) override { return Status::Ok(); }
            Status Synchronize() override { return Status::Ok(); }

        private:
            std::thread::id* destroyedOn_;
        };

        auto attached = CacheBuffer::Open(meta_, data_);
        ASSERT_TRUE(attached.HasValue());
        CacheWorker worker(std::move(attached.Value()), WorkerConfig());
        auto dump = std::make_unique<MockDmaEngine>();
        std::thread::id createdOn;
        std::thread::id destroyedOn;
        auto failingSetupFactory =
            [&createdOn, &destroyedOn]() -> Expected<std::unique_ptr<Transfer::DmaEngine>> {
            createdOn = std::this_thread::get_id();
            return std::unique_ptr<Transfer::DmaEngine>{
                std::make_unique<FailingSetupEngine>(&destroyedOn)};
        };
        EXPECT_EQ(worker.Setup(std::move(dump), std::move(failingSetupFactory), data_, dataSize_),
                  Status::OsApiError());
        EXPECT_NE(createdOn, std::this_thread::get_id());
        EXPECT_EQ(destroyedOn, createdOn);
    }
}

}  // namespace
}  // namespace UC::Store
