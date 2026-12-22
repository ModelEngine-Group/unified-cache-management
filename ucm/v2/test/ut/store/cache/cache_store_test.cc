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
#include "cache/cache_store.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include "status/status.h"
#include "testing_cache.h"
#include "type/block.h"
#include "type/dict.h"

namespace UC::Store {
namespace {

constexpr std::int64_t kMb = 1048576;

/* A one-gigabyte domain of one-megabyte blocks: 1024 slots, a small meta
 * region, a data region the winning worker first-touches once. */
Dict MakeDomainDict(const std::string& uniqueId, const std::string& role,
                    std::int64_t capacityGb = 1, const std::string& policy = "clock",
                    std::int64_t nWorker = 1, std::int64_t blockSize = kMb)
{
    Dict dict;
    dict.Set("unique_id", uniqueId);
    dict.Set("llm_role", role);
    dict.Set("worker_number", nWorker);
    dict.Set("worker_index", std::int64_t{0});
    dict.Set("device_id", std::int64_t{0});
    dict.Set("block_size", blockSize);
    dict.Set("cache_buffer_capacity_gb", capacityGb);
    dict.Set("cache_replacement_policy", policy);
    return dict;
}

TEST(CacheStoreTest, ThreeInstanceDomainBootsAndTearsDownSchedulerFirst)
{
    const std::string id = UniqueTestName("ut.cache-store.three-a");
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());
}  // destruction: the scheduler, then the losing worker, then the winner

TEST(CacheStoreTest, ThreeInstanceDomainBootsAndTearsDownWorkersFirst)
{
    const std::string id = UniqueTestName("ut.cache-store.three-b");
    CacheStore scheduler;  // declared first: destroyed last
    CacheStore workerA;
    CacheStore workerB;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());
}  // destruction: the workers, then the scheduler

TEST(CacheStoreTest, SchedulerEarlyAttachWaitsForWorker)
{
    const std::string id = UniqueTestName("ut.cache-store.early");
    CacheStore scheduler;
    CacheStore worker;
    Status schedulerStatus = Status::General();  // joined before any assertion reads it
    Status workerStatus = Status::General();

    std::thread schedulerThread(
        [&] { schedulerStatus = scheduler.Setup(MakeDomainDict(id, "scheduler")); });
    std::thread workerThread([&] { workerStatus = worker.Setup(MakeDomainDict(id, "worker")); });
    schedulerThread.join();
    workerThread.join();
    EXPECT_TRUE(schedulerStatus.Success());
    EXPECT_TRUE(workerStatus.Success());
}

TEST(CacheStoreTest, BadSlotCountRejected)
{
    /* Two billion one-byte blocks leave no pool layout: the rejection
     * lands before any syscall. */
    CacheStore store;
    const Status st = store.Setup(
        MakeDomainDict(UniqueTestName("ut.cache-store.badcount"), "worker", 2, "clock", 1, 1));
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::InvalidParam());
}

TEST(CacheStoreTest, UnknownPolicyRejected)
{
    CacheStore store;
    const Status st = store.Setup(
        MakeDomainDict(UniqueTestName("ut.cache-store.bogus"), "scheduler", 1, "bogus"));
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::NotFound());
}

TEST(CacheStoreTest, SetupAfterAFastFailureIsRetriable)
{
    const std::string id = UniqueTestName("ut.cache-store.fastretry");
    CacheStore store;
    const Status bad = store.Setup(MakeDomainDict(id, "worker", 2, "clock", 1, 1));
    ASSERT_FALSE(bad.Success());
    const Status again = store.Setup(MakeDomainDict(id, "worker"));
    EXPECT_TRUE(again.Success());
}

TEST(CacheStoreTest, SetupAfterARegionFailureIsRetriable)
{
    /* The wrong capacity survives the handshake and dies in the region
     * validation -- after the peer quota it consumed. The retry joins the
     * same domain with the right shape: nSharer = 3 leaves the second
     * handshake for it. */
    const std::string id = UniqueTestName("ut.cache-store.midretry");
    CacheStore workerA;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    CacheStore workerB;
    const Status mismatch = workerB.Setup(MakeDomainDict(id, "worker", 2, "clock", 2));
    ASSERT_FALSE(mismatch.Success());
    EXPECT_EQ(mismatch, Status::Unhealthy());
    const Status retry = workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2));
    EXPECT_TRUE(retry.Success());
}

TEST(CacheStoreTest, SecondSetupRejected)
{
    const std::string id = UniqueTestName("ut.cache-store.second");
    CacheStore store;
    ASSERT_TRUE(store.Setup(MakeDomainDict(id, "worker")).Success());
    const Status st = store.Setup(MakeDomainDict(id, "worker"));
    EXPECT_EQ(st, Status::InvalidParam());
}

/* The lower store of the shell E2E: a plain hit set. */
class ShellMockLowerStore final : public Store {
public:
    Status Setup(const Dict& /*config*/) override { return Status::Ok(); }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        std::vector<std::uint8_t> hits(blockIds.size(), 0);
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (present.count(blockIds[i]) != 0) { hits[i] = 1; }
        }
        return std::make_pair(std::move(hits), false);
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override
    {
        std::int64_t first = -1;
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (present.count(blockIds[i]) == 0) { break; }
            first = static_cast<std::int64_t>(i);
        }
        return std::make_pair(first, false);
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override
    {
        std::int64_t first = -1;
        for (std::size_t i = blockIds.size(); i-- > 0;) {
            if (present.count(blockIds[i]) != 0) {
                first = static_cast<std::int64_t>(i);
                break;
            }
        }
        return std::make_pair(first, false);
    }

    void Touch(const std::vector<BlockId>& /*blockIds*/) override { ++touchCalls; }

    Status PrepareLoad(const std::vector<BlockId>& /*blockIds*/) override
    {
        return Status::Unsupported("mock lower store: PrepareLoad");
    }

    void FinishLoad(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

    Expected<std::vector<std::uint8_t>> PrepareDump(
        const std::vector<BlockId>& /*blockIds*/) override
    {
        return Status::Unsupported("mock lower store: PrepareDump");
    }

    void FinishDump(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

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
    int touchCalls{0};
};

BlockId KeyOf(std::uint64_t seed)
{
    BlockId key;
    std::memcpy(key.bytes.data(), &seed, sizeof(seed));
    const std::uint64_t mirror = ~seed;
    std::memcpy(key.bytes.data() + sizeof(seed), &mirror, sizeof(mirror));
    return key;
}

/* The lower store of the load E2E: fills the submitted slot views with
 * content derived from each key, on demand when deferred. Each worker
 * instance gets its own -- one reactor drives one lower store. */
class FillingLowerStore final : public Store {
public:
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

    Status PrepareLoad(const std::vector<BlockId>& /*blockIds*/) override { return Status::Ok(); }

    void FinishLoad(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

    Expected<std::vector<std::uint8_t>> PrepareDump(
        const std::vector<BlockId>& /*blockIds*/) override
    {
        return Status::Unsupported("filling lower store: PrepareDump");
    }

    void FinishDump(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

    Status Load(std::size_t jobId, JobDescriptor job) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (fail) { return Status::General("filling lower store: Load refused"); }
        inFlight.push_back(Entry{jobId, std::move(job)});
        if (!defer) { Settle(0); }
        return Status::Ok();
    }

    Status Dump(std::size_t /*jobId*/, JobDescriptor /*job*/) override
    {
        return Status::Unsupported("filling lower store: Dump");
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
        return Status::Unsupported("filling lower store: Wait");
    }

    /* Whether a deferred batch is submitted and awaits its Poke. */
    bool HasPendingFill()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return !inFlight.empty();
    }

    void Poke()
    {
        std::lock_guard<std::mutex> lock(mutex);
        while (!inFlight.empty()) { Settle(0); }
    }

    static std::vector<std::uint8_t> ContentOf(const BlockId& key)
    {
        std::vector<std::uint8_t> bytes(kMb);
        const std::uint8_t seed = static_cast<std::uint8_t>(key.bytes[0]);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::uint8_t>(seed + i);
        }
        return bytes;
    }

    bool fail{false};        /* refuse Load submissions outright */
    bool defer{false};       /* hold accepted batches until Poke */
    bool failPending{false}; /* an accepted batch settles failed on release */

private:
    struct Entry {
        std::size_t jobId;
        JobDescriptor job;
    };

    void Settle(std::size_t index)  // the caller holds the mutex
    {
        const Entry entry = std::move(inFlight[index]);
        inFlight.erase(inFlight.begin() + static_cast<std::ptrdiff_t>(index));
        if (failPending) {
            /* The accepted batch completes failed: the payloads are left untouched. */
            done.emplace_back(entry.jobId, false);
            return;
        }
        for (std::size_t i = 0; i < entry.job.blockIds.size(); ++i) {
            const std::vector<std::uint8_t> content = ContentOf(entry.job.blockIds[i]);
            const BlockPayload& payload = entry.job.payloads[i];
            for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
                std::memcpy(payload.pointers[k], content.data() + payload.offsets[k],
                            payload.sizes[k]);
            }
        }
        done.emplace_back(entry.jobId, true);
    }

    std::mutex mutex;
    std::vector<Entry> inFlight;
    std::vector<std::pair<std::size_t, bool>> done;
};

/* The lower-tier facade of the tiered E2E: one Store handle routing the
 * window and query protocol to the lower domain's scheduler instance and
 * the job protocol to its worker instance -- the shape a cross-process
 * proxy would take between two cache domains. */
class TieredLowerFacade final : public Store {
public:
    TieredLowerFacade(Store& scheduler, Store& worker) : scheduler_(scheduler), worker_(worker) {}

    Status Setup(const Dict& /*config*/) override { return Status::Ok(); }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        return scheduler_.Lookup(blockIds);
    }

    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>& blockIds) override
    {
        return scheduler_.LookupOnPrefix(blockIds);
    }

    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>& blockIds) override
    {
        return scheduler_.LookupOnReverse(blockIds);
    }

    void Touch(const std::vector<BlockId>& blockIds) override { scheduler_.Touch(blockIds); }

    Status PrepareLoad(const std::vector<BlockId>& blockIds) override
    {
        return scheduler_.PrepareLoad(blockIds);
    }

    void FinishLoad(const std::vector<BlockId>& blockIds, bool success) override
    {
        scheduler_.FinishLoad(blockIds, success);
    }

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override
    {
        return scheduler_.PrepareDump(blockIds);
    }

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override
    {
        scheduler_.FinishDump(blockIds, success);
    }

    Status Load(std::size_t jobId, JobDescriptor job) override
    {
        return worker_.Load(jobId, std::move(job));
    }

    Status Dump(std::size_t jobId, JobDescriptor job) override
    {
        return worker_.Dump(jobId, std::move(job));
    }

    std::vector<std::pair<std::size_t, bool>> GetFinished() override
    {
        return worker_.GetFinished();
    }

    Status Wait(std::size_t jobId) override { return worker_.Wait(jobId); }

private:
    Store& scheduler_;
    Store& worker_;
};

/* The lower store of the offload E2E: receives the drained batches and
 * keeps their content, then serves it back on demand. */
class WriteBackLowerStore final : public Store {
public:
    Status Setup(const Dict& /*config*/) override { return Status::Ok(); }

    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>& blockIds) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::uint8_t> hits(blockIds.size(), 0);
        for (std::size_t i = 0; i < blockIds.size(); ++i) {
            if (contents.count(blockIds[i]) != 0) { hits[i] = 1; }
        }
        return std::make_pair(std::move(hits), false);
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

    Status PrepareLoad(const std::vector<BlockId>& /*blockIds*/) override { return Status::Ok(); }

    void FinishLoad(const std::vector<BlockId>& /*blockIds*/, bool /*success*/) override {}

    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>& blockIds) override
    {
        return std::vector<std::uint8_t>(blockIds.size(), 1);
    }

    void FinishDump(const std::vector<BlockId>& blockIds, bool success) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        finishedDumps.emplace_back(blockIds, success);
    }

    Status Load(std::size_t jobId, JobDescriptor job) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        inFlight.push_back(Entry{jobId, std::move(job), false});
        Settle(inFlight.size() - 1);
        return Status::Ok();
    }

    Status Dump(std::size_t jobId, JobDescriptor job) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        dumpCalls.push_back(job.blockIds);
        inFlight.push_back(Entry{jobId, std::move(job), true});
        Settle(inFlight.size() - 1);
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
        return Status::Unsupported("write-back lower store: Wait");
    }

    /* The window conclusions the drain forwarded down. */
    std::vector<std::pair<std::vector<BlockId>, bool>> FinishedDumps()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return finishedDumps;
    }

    /* The drain batches the store below received. */
    std::vector<std::vector<BlockId>> DumpCalls()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return dumpCalls;
    }

    /* The content a drain left below, if it left any. */
    std::vector<std::uint8_t> DrainedContent(const BlockId& key)
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = contents.find(key);
        return it == contents.end() ? std::vector<std::uint8_t>{} : it->second;
    }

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
        bool ok = true;
        for (std::size_t i = 0; i < entry.job.blockIds.size(); ++i) {
            const BlockId& key = entry.job.blockIds[i];
            const BlockPayload& payload = entry.job.payloads[i];
            if (entry.drain) {
                std::vector<std::uint8_t> content;
                for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
                    const std::uint8_t* begin =
                        static_cast<const std::uint8_t*>(payload.pointers[k]);
                    begin += payload.offsets[k];
                    content.insert(content.end(), begin, begin + payload.sizes[k]);
                }
                contents[key] = std::move(content);
            } else {
                const auto it = contents.find(key);
                if (it == contents.end()) {
                    ok = false;
                    continue;
                }
                for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
                    std::memcpy(payload.pointers[k], it->second.data() + payload.offsets[k],
                                payload.sizes[k]);
                }
            }
        }
        done.emplace_back(entry.jobId, ok);
    }

    std::mutex mutex;
    std::vector<Entry> inFlight;
    std::vector<std::pair<std::size_t, bool>> done;
    std::unordered_map<BlockId, std::vector<std::uint8_t>> contents;
    std::vector<std::pair<std::vector<BlockId>, bool>> finishedDumps;
    std::vector<std::vector<BlockId>> dumpCalls;
};

TEST(CacheStoreTest, SchedulerServesQueriesThroughTheShell)
{
    const std::string id = UniqueTestName("ut.cache-store.shell-e2e");
    ShellMockLowerStore lower;  // declared first: outlives the stores
    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);
    const BlockId c = KeyOf(3);
    const BlockId d = KeyOf(4);

    const Dict workerDict = MakeDomainDict(id, "worker", 1, "clock", 2);
    Dict schedulerDict = MakeDomainDict(id, "scheduler", 1, "clock", 2);
    schedulerDict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));

    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(workerDict).Success());
    ASSERT_TRUE(workerB.Setup(workerDict).Success());
    ASSERT_TRUE(scheduler.Setup(schedulerDict).Success());

    // A published block: the window opens on the metadata plane, the
    // write is staged on the data plane, and the window concludes back
    // on the metadata plane.
    ASSERT_TRUE(scheduler.PrepareDump({a}).HasValue());
    std::vector<std::uint8_t> content(kMb, 0x11);
    JobDescriptor job;
    job.blockIds = {a};
    job.payloads.push_back(BlockPayload{{content.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(job)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({a}, true);

    lower.present = {b, c};
    auto res = scheduler.Lookup({a, b, c, d});
    EXPECT_EQ(res.first, (std::vector<std::uint8_t>{1, 1, 1, 0}));
    EXPECT_TRUE(res.second);

    // [a local, b below, d nowhere, c below]: the run stops at d.
    auto prefix = scheduler.LookupOnPrefix({a, b, d, c});
    EXPECT_EQ(prefix.first, 1);
    EXPECT_TRUE(prefix.second);

    // The deepest local hit is a; the tail's deepest lower hit is c.
    auto reverse = scheduler.LookupOnReverse({a, b, d, c});
    EXPECT_EQ(reverse.first, 3);
    EXPECT_TRUE(reverse.second);

    scheduler.Touch({a});
    EXPECT_EQ(lower.touchCalls, 1);
}

TEST(CacheStoreTest, DumpStagesThroughTheWorkerAndPublishes)
{
    const std::string id = UniqueTestName("ut.cache-store.dump");
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId a = KeyOf(1);
    const BlockId b = KeyOf(2);

    // The engine's protocol: the window opens on the metadata plane, the
    // write is staged on the data plane, the window concludes back on the
    // metadata plane.
    ASSERT_TRUE(scheduler.PrepareDump({a, b}).HasValue());
    auto invisible = scheduler.Lookup({a, b});
    EXPECT_EQ(invisible.first, (std::vector<std::uint8_t>{0, 0}));

    std::vector<std::uint8_t> contentA(kMb, 0x11);
    std::vector<std::uint8_t> contentB(kMb, 0x22);
    JobDescriptor job;
    job.blockIds = {a, b};
    job.payloads.push_back(BlockPayload{{contentA.data()}, {kMb}, {0}});
    job.payloads.push_back(BlockPayload{{contentB.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(job)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());

    scheduler.FinishDump({a, b}, true);
    auto visible = scheduler.Lookup({a, b});
    EXPECT_EQ(visible.first, (std::vector<std::uint8_t>{1, 1}));
}

TEST(CacheStoreTest, ADumpedBlockConcludedFalseNeverSurfaces)
{
    const std::string id = UniqueTestName("ut.cache-store.dump-false");
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId a = KeyOf(1);

    ASSERT_TRUE(scheduler.PrepareDump({a}).HasValue());
    std::vector<std::uint8_t> content(kMb, 0x33);
    JobDescriptor job;
    job.blockIds = {a};
    job.payloads.push_back(BlockPayload{{content.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(job)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());  // the staging itself succeeded

    // The engine concludes the window false: the staged content is
    // discarded, the block never surfaces.
    scheduler.FinishDump({a}, false);
    auto lookup = scheduler.Lookup({a});
    EXPECT_EQ(lookup.first, (std::vector<std::uint8_t>{0}));
}

TEST(CacheStoreTest, AHitIsDeliveredFromThePoolThroughTheShell)
{
    const std::string id = UniqueTestName("ut.cache-store.load-hit");
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId a = KeyOf(1);
    // Publish the block through a full write window first.
    ASSERT_TRUE(scheduler.PrepareDump({a}).HasValue());
    std::vector<std::uint8_t> content(kMb, 0x5A);
    JobDescriptor dump;
    dump.blockIds = {a};
    dump.payloads.push_back(BlockPayload{{content.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(dump)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({a}, true);
    auto visible = scheduler.Lookup({a});
    EXPECT_EQ(visible.first, (std::vector<std::uint8_t>{1}));

    // The read window pins the hit; the worker delivers it with no
    // store below at all.
    ASSERT_TRUE(scheduler.PrepareLoad({a}).Success());
    std::vector<std::uint8_t> device(kMb, 0);
    JobDescriptor load;
    load.blockIds = {a};
    load.payloads.push_back(BlockPayload{{device.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Load(2, std::move(load)).Success());
    EXPECT_TRUE(workerA.Wait(2).Success());
    scheduler.FinishLoad({a}, true);
    EXPECT_EQ(device, content);
}

TEST(CacheStoreTest, AnOwnedFillIsJoinedByASecondWorker)
{
    const std::string id = UniqueTestName("ut.cache-store.load-join");
    FillingLowerStore lowerA;  // each worker drives its own lower instance
    FillingLowerStore lowerB;
    Dict dictA = MakeDomainDict(id, "worker", 1, "clock", 2);
    dictA.Set("__ucm_lower_store__", static_cast<Store*>(&lowerA));
    Dict dictB = MakeDomainDict(id, "worker", 1, "clock", 2);
    dictB.Set("__ucm_lower_store__", static_cast<Store*>(&lowerB));

    // The scheduler holds its own instance of the store below.
    Dict schedulerDict = MakeDomainDict(id, "scheduler", 1, "clock", 2);
    schedulerDict.Set("__ucm_lower_store__", static_cast<Store*>(&lowerA));
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(dictA).Success());
    ASSERT_TRUE(workerB.Setup(dictB).Success());
    ASSERT_TRUE(scheduler.Setup(schedulerDict).Success());

    const BlockId x = KeyOf(9);
    ASSERT_TRUE(scheduler.PrepareLoad({x}).Success());
    lowerA.defer = true;  // A owns the fill and holds it; B joins as a waiter
    std::vector<std::uint8_t> toA(kMb, 0);
    std::vector<std::uint8_t> toB(kMb, 0);
    JobDescriptor jobA;
    jobA.blockIds = {x};
    jobA.payloads.push_back(BlockPayload{{toA.data()}, {kMb}, {0}});
    JobDescriptor jobB;
    jobB.blockIds = {x};
    jobB.payloads.push_back(BlockPayload{{toB.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Load(1, std::move(jobA)).Success());
    ASSERT_TRUE(workerB.Load(2, std::move(jobB)).Success());

    // The deferred fill must sit in the mock before Poke can release it.
    for (int spin = 0; !lowerA.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    lowerA.Poke();  // the shared fill lands; both deliveries follow it
    EXPECT_TRUE(workerA.Wait(1).Success());
    EXPECT_TRUE(workerB.Wait(2).Success());
    const auto content = FillingLowerStore::ContentOf(x);
    EXPECT_EQ(toA, content);
    EXPECT_EQ(toB, content);
    scheduler.FinishLoad({x}, true);
}

TEST(CacheStoreTest, TwoTierCacheFillsFromBelow)
{
    const std::string id = UniqueTestName("ut.cache-store.tier-fill");
    /* Declaration order is the destruction order: the terminal outlives
     * the lower domain, whose instances outlive the facade routing to
     * them, which outlives the upper domain whose reactor drives it. */
    FillingLowerStore terminal;
    CacheStore workerB;
    CacheStore schedulerB;
    Dict workerBDict = MakeDomainDict(id + ".b", "worker");
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerBDict = MakeDomainDict(id + ".b", "scheduler");
    schedulerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(schedulerB.Setup(schedulerBDict).Success());
    TieredLowerFacade facade(schedulerB, workerB);
    CacheStore workerA;
    CacheStore schedulerA;
    Dict workerADict = MakeDomainDict(id + ".a", "worker");
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    Dict schedulerADict = MakeDomainDict(id + ".a", "scheduler");
    schedulerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(schedulerA.Setup(schedulerADict).Success());

    const BlockId x = KeyOf(61);
    auto before = schedulerA.Lookup({x});
    EXPECT_EQ(before.first, (std::vector<std::uint8_t>{0}));  // nowhere in the stack

    terminal.defer = true;  // hold the recursive fill at the bottom of the stack
    ASSERT_TRUE(schedulerA.PrepareLoad({x}).Success());
    std::vector<std::uint8_t> device(kMb, 0);
    JobDescriptor job;
    job.blockIds = {x};
    job.payloads.push_back(BlockPayload{{device.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Load(1, std::move(job)).Success());
    /* The deferred fill must sit in the terminal before the pipeline can
     * be probed or released. */
    for (int spin = 0; !terminal.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    auto during = schedulerA.Lookup({x});
    EXPECT_EQ(during.first, (std::vector<std::uint8_t>{0}));  // neither tier leaks a
    EXPECT_FALSE(during.second);                              // staging fill

    terminal.Poke();  // the terminal fills B's slot, B relays into A's slot, A relays to the device
    EXPECT_TRUE(workerA.Wait(1).Success());
    const auto content = FillingLowerStore::ContentOf(x);
    EXPECT_EQ(device, content);

    /* Neither tier publishes until the query concludes. */
    auto unwound = schedulerA.Lookup({x});
    EXPECT_EQ(unwound.first, (std::vector<std::uint8_t>{0}));
    EXPECT_FALSE(unwound.second);
    auto inB = schedulerB.Lookup({x});
    EXPECT_EQ(inB.first, (std::vector<std::uint8_t>{0}));

    schedulerA.FinishLoad({x}, true);
    /* B's window concluded with A's own: the fill surfaces in B. */
    auto published = schedulerB.Lookup({x});
    EXPECT_EQ(published.first, (std::vector<std::uint8_t>{1}));
    auto visible = schedulerA.Lookup({x});
    EXPECT_EQ(visible.first, (std::vector<std::uint8_t>{1}));
    EXPECT_FALSE(visible.second);  // a local hit of A itself now
}

TEST(CacheStoreTest, TwoTierPrefetchStagesFromBelowThroughTheCapability)
{
    const std::string id = UniqueTestName("ut.cache-store.tier-prefetch");
    /* Declaration order is the destruction order: the terminal outlives
     * the lower domain, whose instances outlive the facade routing to
     * them, which outlives the upper domain whose reactor drives it. */
    FillingLowerStore terminal;
    CacheStore workerB;
    CacheStore schedulerB;
    Dict workerBDict = MakeDomainDict(id + ".b", "worker");
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerBDict = MakeDomainDict(id + ".b", "scheduler");
    schedulerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(schedulerB.Setup(schedulerBDict).Success());
    TieredLowerFacade facade(schedulerB, workerB);
    CacheStore workerA;
    CacheStore schedulerA;
    Dict workerADict = MakeDomainDict(id + ".a", "worker");
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    Dict schedulerADict = MakeDomainDict(id + ".a", "scheduler");
    schedulerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(schedulerA.Setup(schedulerADict).Success());

    const BlockId x = KeyOf(61);
    Prefetchable* head = schedulerA.AsPrefetchable();
    ASSERT_TRUE(head != nullptr);
    Prefetchable* legs = workerA.AsPrefetchable();
    ASSERT_TRUE(legs != nullptr);

    // The candidates come from a lookup that just missed: the head
    // windows what it lacks, the legs fetch it up the stack.
    terminal.defer = true;  // hold the recursive fill at the bottom
    auto accepted = head->PreparePrefetch({x});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{x}));
    ASSERT_TRUE(legs->Prefetch(1, accepted.Value()).Success());
    /* The deferred fill must sit in the terminal before the pipeline can
     * be probed or released. */
    for (int spin = 0; !terminal.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Staging stays invisible in both tiers.
    auto during = schedulerA.Lookup({x});
    EXPECT_EQ(during.first, (std::vector<std::uint8_t>{0}));
    auto inB = schedulerB.Lookup({x});
    EXPECT_EQ(inB.first, (std::vector<std::uint8_t>{0}));

    terminal.Poke();  // the terminal fills B's slot, B relays into A's slot
    EXPECT_TRUE(workerA.Wait(1).Success());

    // Staged is not published: the window holds until the conclusion.
    auto staged = schedulerA.Lookup({x});
    EXPECT_EQ(staged.first, (std::vector<std::uint8_t>{0}));

    head->FinishPrefetch(accepted.Value(), true);
    auto visible = schedulerA.Lookup({x});
    EXPECT_EQ(visible.first, (std::vector<std::uint8_t>{1}));
    auto published = schedulerB.Lookup({x});
    EXPECT_EQ(published.first, (std::vector<std::uint8_t>{1}));

    // A second prefetch over the published block has nothing to ask for.
    auto again = head->PreparePrefetch({x});
    ASSERT_TRUE(again.HasValue());
    EXPECT_TRUE(again.Value().empty());
}

TEST(CacheStoreTest, TwoTierPrefetchStopsAtTheWindowBudget)
{
    const std::string id = UniqueTestName("ut.cache-store.tier-prefetch-budget");
    /* Declaration order is the destruction order: the terminal outlives
     * the lower domain, whose instances outlive the facade routing to
     * them, which outlives the upper domain whose reactor drives it. */
    FillingLowerStore terminal;
    CacheStore workerB;
    CacheStore schedulerB;
    Dict workerBDict = MakeDomainDict(id + ".b", "worker");
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerBDict = MakeDomainDict(id + ".b", "scheduler");
    schedulerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(schedulerB.Setup(schedulerBDict).Success());
    TieredLowerFacade facade(schedulerB, workerB);
    CacheStore workerA;
    CacheStore schedulerA;
    Dict workerADict = MakeDomainDict(id + ".a", "worker");
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    workerADict.Set("cache_prefetch_window_ratio", 1.0 / 1024);
    Dict schedulerADict = MakeDomainDict(id + ".a", "scheduler");
    schedulerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    schedulerADict.Set("cache_prefetch_window_ratio", 1.0 / 1024);
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(schedulerA.Setup(schedulerADict).Success());

    const BlockId x = KeyOf(61);
    const BlockId y = KeyOf(62);
    Prefetchable* head = schedulerA.AsPrefetchable();
    ASSERT_TRUE(head != nullptr);
    Prefetchable* legs = workerA.AsPrefetchable();
    ASSERT_TRUE(legs != nullptr);

    // The one-window budget windows the first candidate only; the tail
    // is left for a later call.
    terminal.defer = true;  // hold the recursive fill at the bottom
    auto accepted = head->PreparePrefetch({x, y});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{x}));
    ASSERT_TRUE(legs->Prefetch(1, accepted.Value()).Success());
    /* The deferred fill must sit in the terminal before the pipeline can
     * be probed or released. */
    for (int spin = 0; !terminal.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    terminal.Poke();  // the terminal fills B's slot, B relays into A's slot
    EXPECT_TRUE(workerA.Wait(1).Success());
    head->FinishPrefetch(accepted.Value(), true);
    auto visible = schedulerA.Lookup({x});
    EXPECT_EQ(visible.first, (std::vector<std::uint8_t>{1}));

    // The refused tail never staged; the demand path stays free to
    // window it -- the budget bounds prefetch alone.
    auto missed = schedulerA.Lookup({y});
    EXPECT_EQ(missed.first, (std::vector<std::uint8_t>{0}));
    ASSERT_TRUE(schedulerA.PrepareLoad({y}).Success());
    schedulerA.FinishLoad({y}, false);
}

TEST(CacheStoreTest, LoadExclusiveReserveBoundsPrefetchAndDumpAlone)
{
    const std::string id = UniqueTestName("ut.cache-store.load-exclusive");
    /* Sixty-four-megabyte blocks give sixteen slots: the default reserve
     * clamps to eight, small enough to pin past by hand. */
    FillingLowerStore terminal;
    CacheStore worker;
    CacheStore scheduler;  // declared last: destroyed first
    Dict workerDict = MakeDomainDict(id, "worker", 1, "clock", 1, 64 * kMb);
    workerDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerDict = MakeDomainDict(id, "scheduler", 1, "clock", 1, 64 * kMb);
    schedulerDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(worker.Setup(workerDict).Success());
    ASSERT_TRUE(scheduler.Setup(schedulerDict).Success());

    /* Nine demand windows leave seven claimable slots, one below the reserve. */
    std::vector<BlockId> held;
    for (int i = 0; i < 9; ++i) { held.push_back(KeyOf(500 + i)); }
    ASSERT_TRUE(scheduler.PrepareLoad(held).Success());

    Prefetchable* head = scheduler.AsPrefetchable();
    ASSERT_TRUE(head != nullptr);
    auto refused = head->PreparePrefetch({KeyOf(600)});
    ASSERT_TRUE(refused.HasValue());
    EXPECT_TRUE(refused.Value().empty());

    auto filtered = scheduler.PrepareDump({KeyOf(602)});
    ASSERT_TRUE(filtered.HasValue());
    EXPECT_EQ(filtered.Value(), (std::vector<std::uint8_t>{0}));

    // The tenth window still opens.
    ASSERT_TRUE(scheduler.PrepareLoad({KeyOf(601)}).Success());

    scheduler.FinishLoad(held, false);
    scheduler.FinishLoad({KeyOf(601)}, false);
}

TEST(CacheStoreTest, OffloadFlushesBelowAndTheEvictedBlockReadsBack)
{
    const std::string id = UniqueTestName("ut.cache-store.offload-e2e");
    /* Sixty-four slots of sixteen megabytes: the pressure leg is
     * sixty-four fresh writes. FIFO picks the oldest block as the
     * victim, whatever the windows did to it in between. */
    WriteBackLowerStore lower;  // declared first: outlives the stores
    CacheStore workerA;
    CacheStore scheduler;
    Dict workerDict = MakeDomainDict(id, "worker", 1, "fifo", 1, 16 * kMb);
    workerDict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));
    Dict schedulerDict = MakeDomainDict(id, "scheduler", 1, "fifo", 1, 16 * kMb);
    schedulerDict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));
    ASSERT_TRUE(workerA.Setup(workerDict).Success());
    ASSERT_TRUE(scheduler.Setup(schedulerDict).Success());

    const BlockId p = KeyOf(71);
    std::vector<std::uint8_t> content(16 * kMb, 0x6F);
    ASSERT_TRUE(scheduler.PrepareDump({p}).HasValue());
    JobDescriptor dumpJob;
    dumpJob.blockIds = {p};
    dumpJob.payloads.push_back(BlockPayload{{content.data()}, {16 * kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(dumpJob)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({p}, true);

    Offloadable* head = scheduler.AsOffloadable();
    ASSERT_TRUE(head != nullptr);
    Offloadable* legs = workerA.AsOffloadable();
    ASSERT_TRUE(legs != nullptr);
    auto accepted = head->PrepareOffload({p});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{p}));
    ASSERT_TRUE(legs->Offload(2, accepted.Value()).Success());
    EXPECT_TRUE(workerA.Wait(2).Success());
    EXPECT_EQ(lower.DrainedContent(p), content);

    // The drain never touched the slot: the demoted block stays servable.
    ASSERT_TRUE(scheduler.PrepareLoad({p}).Success());
    std::vector<std::uint8_t> during(16 * kMb, 0);
    JobDescriptor relayJob;
    relayJob.blockIds = {p};
    relayJob.payloads.push_back(BlockPayload{{during.data()}, {16 * kMb}, {0}});
    ASSERT_TRUE(workerA.Load(3, std::move(relayJob)).Success());
    EXPECT_TRUE(workerA.Wait(3).Success());
    EXPECT_EQ(during, content);
    scheduler.FinishLoad({p}, true);

    head->FinishOffload(accepted.Value(), true);
    EXPECT_EQ(lower.FinishedDumps(), (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                         {{p}, true}
    }));

    auto local = scheduler.Lookup({p});
    EXPECT_EQ(local.first, (std::vector<std::uint8_t>{1}));
    EXPECT_FALSE(local.second);  // a hit of the pool itself: nothing came from below

    // Pressure: sixty-four fresh writes; the oldest block gives way.
    std::size_t jobId = 4;
    for (std::uint64_t seed = 101; seed <= 164; ++seed) {
        const BlockId fresh = KeyOf(seed);
        ASSERT_TRUE(scheduler.PrepareDump({fresh}).HasValue());
        JobDescriptor job;
        job.blockIds = {fresh};
        job.payloads.push_back(BlockPayload{{content.data()}, {16 * kMb}, {0}});
        ASSERT_TRUE(workerA.Dump(jobId, std::move(job)).Success());
        EXPECT_TRUE(workerA.Wait(jobId).Success());
        scheduler.FinishDump({fresh}, true);
        ++jobId;
    }

    auto evicted = scheduler.Lookup({p});
    EXPECT_EQ(evicted.first, (std::vector<std::uint8_t>{1}));  // below holds it
    EXPECT_TRUE(evicted.second);  // the pool missed: the hit came from below

    // The read-back: the miss pulls the drained content up from below.
    ASSERT_TRUE(scheduler.PrepareLoad({p}).Success());
    std::vector<std::uint8_t> back(16 * kMb, 0);
    JobDescriptor backJob;
    backJob.blockIds = {p};
    backJob.payloads.push_back(BlockPayload{{back.data()}, {16 * kMb}, {0}});
    ASSERT_TRUE(workerA.Load(jobId, std::move(backJob)).Success());
    EXPECT_TRUE(workerA.Wait(jobId).Success());
    EXPECT_EQ(back, content);
    scheduler.FinishLoad({p}, true);
}

TEST(CacheStoreTest, TwoWorkersOffloadTheSameSetIntoOneDrain)
{
    const std::string id = UniqueTestName("ut.cache-store.offload-race-e2e");
    WriteBackLowerStore lower;  // declared first: outlives the stores
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    Dict workerADict = MakeDomainDict(id, "worker", 1, "fifo", 2, 16 * kMb);
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));
    Dict workerBDict = MakeDomainDict(id, "worker", 1, "fifo", 2, 16 * kMb);
    workerBDict.Set("worker_index", std::int64_t{1});
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));
    Dict schedulerDict = MakeDomainDict(id, "scheduler", 1, "fifo", 2, 16 * kMb);
    schedulerDict.Set("__ucm_lower_store__", static_cast<Store*>(&lower));
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(scheduler.Setup(schedulerDict).Success());

    const BlockId p = KeyOf(81);
    std::vector<std::uint8_t> content(16 * kMb, 0x7E);
    ASSERT_TRUE(scheduler.PrepareDump({p}).HasValue());
    JobDescriptor dumpJob;
    dumpJob.blockIds = {p};
    dumpJob.payloads.push_back(BlockPayload{{content.data()}, {16 * kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(dumpJob)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({p}, true);

    Offloadable* head = scheduler.AsOffloadable();
    ASSERT_TRUE(head != nullptr);
    Offloadable* legsA = workerA.AsOffloadable();
    ASSERT_TRUE(legsA != nullptr);
    Offloadable* legsB = workerB.AsOffloadable();
    ASSERT_TRUE(legsB != nullptr);

    // One demotion window over the block; both workers are handed the
    // same accepted set, the broadcast shape a driver may produce.
    auto accepted = head->PrepareOffload({p});
    ASSERT_TRUE(accepted.HasValue());
    EXPECT_EQ(accepted.Value(), (std::vector<BlockId>{p}));

    std::atomic<bool> go{false};
    std::atomic<int> parked{0};
    Status outcomeA = Status::General();
    Status outcomeB = Status::General();
    std::thread threadA([&] {
        parked.fetch_add(1);
        while (!go.load()) { std::this_thread::yield(); }
        outcomeA = legsA->Offload(2, accepted.Value());
        if (outcomeA.Success()) { outcomeA = workerA.Wait(2); }
    });
    std::thread threadB([&] {
        parked.fetch_add(1);
        while (!go.load()) { std::this_thread::yield(); }
        outcomeB = legsB->Offload(2, accepted.Value());
        if (outcomeB.Success()) { outcomeB = workerB.Wait(2); }
    });
    while (parked.load() < 2) { std::this_thread::yield(); }
    go.store(true);
    threadA.join();
    threadB.join();

    // Both jobs conclude fine: the loser's is a covered, quiet success.
    EXPECT_TRUE(outcomeA.Success());
    EXPECT_TRUE(outcomeB.Success());

    // The store below saw the block drained exactly once, with the
    // slot's own content.
    std::size_t drains = 0;
    for (const auto& keys : lower.DumpCalls()) {
        for (const BlockId& key : keys) { drains += (key == p ? 1 : 0); }
    }
    EXPECT_EQ(drains, 1U);
    EXPECT_EQ(lower.DrainedContent(p), content);

    head->FinishOffload(accepted.Value(), true);
    EXPECT_EQ(lower.FinishedDumps(), (std::vector<std::pair<std::vector<BlockId>, bool>>{
                                         {{p}, true}
    }));

    // The demoted block never left the pool.
    auto local = scheduler.Lookup({p});
    EXPECT_EQ(local.first, (std::vector<std::uint8_t>{1}));
}

TEST(CacheStoreTest, TwoTierMissPropagatesFailure)
{
    const std::string id = UniqueTestName("ut.cache-store.tier-fail");
    FillingLowerStore terminal;
    CacheStore workerB;
    CacheStore schedulerB;
    Dict workerBDict = MakeDomainDict(id + ".b", "worker");
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerBDict = MakeDomainDict(id + ".b", "scheduler");
    schedulerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(schedulerB.Setup(schedulerBDict).Success());
    TieredLowerFacade facade(schedulerB, workerB);
    CacheStore workerA;
    CacheStore schedulerA;
    Dict workerADict = MakeDomainDict(id + ".a", "worker");
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    Dict schedulerADict = MakeDomainDict(id + ".a", "scheduler");
    schedulerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(schedulerA.Setup(schedulerADict).Success());

    const BlockId x = KeyOf(31);
    terminal.failPending = true;  // the terminal accepts the batch and settles it failed

    ASSERT_TRUE(schedulerA.PrepareLoad({x}).Success());
    std::vector<std::uint8_t> device(kMb, 0x42);  // a sentinel: the failure leaves it untouched
    JobDescriptor job;
    job.blockIds = {x};
    job.payloads.push_back(BlockPayload{{device.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Load(1, std::move(job)).Success());
    const Status st = workerA.Wait(1);
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::Unhealthy());
    EXPECT_EQ(device, std::vector<std::uint8_t>(kMb, 0x42));  // the relay never ran

    /* Both tiers conclude their windows false: the block is nowhere, and
     * either tier can window it again. */
    schedulerA.FinishLoad({x}, false);
    auto missA = schedulerA.Lookup({x});
    EXPECT_EQ(missA.first, (std::vector<std::uint8_t>{0}));
    auto missB = schedulerB.Lookup({x});
    EXPECT_EQ(missB.first, (std::vector<std::uint8_t>{0}));
    ASSERT_TRUE(schedulerB.PrepareLoad({x}).Success());
    schedulerB.FinishLoad({x}, false);
    ASSERT_TRUE(schedulerA.PrepareLoad({x}).Success());
    schedulerA.FinishLoad({x}, false);
}

TEST(CacheStoreTest, CrossInstanceWaiterSeesAbandonment)
{
    const std::string id = UniqueTestName("ut.cache-store.waiter-abandon");
    FillingLowerStore lowerC;  // C's terminal: holds the fill, then settles it failed
    CacheStore workerA;        // no store below: a pure waiter needs none
    CacheStore workerC;
    CacheStore scheduler;
    Dict dictC = MakeDomainDict(id, "worker", 1, "clock", 2);
    dictC.Set("__ucm_lower_store__", static_cast<Store*>(&lowerC));
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerC.Setup(dictC).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId x = KeyOf(41);
    ASSERT_TRUE(scheduler.PrepareLoad({x}).Success());
    lowerC.defer = true;
    lowerC.failPending = true;

    std::vector<std::uint8_t> toC(kMb, 0);
    std::vector<std::uint8_t> toA(kMb, 0x42);  // a sentinel: the relay never runs
    JobDescriptor jobC;
    jobC.blockIds = {x};
    jobC.payloads.push_back(BlockPayload{{toC.data()}, {kMb}, {0}});
    JobDescriptor jobA;
    jobA.blockIds = {x};
    jobA.payloads.push_back(BlockPayload{{toA.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerC.Load(1, std::move(jobC)).Success());
    for (int spin = 0; !lowerC.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    /* The fill is held mid-flight, so A's submission deterministically
     * joins it as a waiter. */
    ASSERT_TRUE(workerA.Load(2, std::move(jobA)).Success());

    lowerC.Poke();  // the held fill fails: the owner and the waiter both learn
    const Status ownerStatus = workerC.Wait(1);
    EXPECT_FALSE(ownerStatus.Success());
    EXPECT_EQ(ownerStatus, Status::Unhealthy());
    const Status waiterStatus = workerA.Wait(2);
    EXPECT_FALSE(waiterStatus.Success());
    EXPECT_EQ(waiterStatus, Status::Unhealthy());
    EXPECT_EQ(toC, std::vector<std::uint8_t>(kMb, 0));     // the fill never landed
    EXPECT_EQ(toA, std::vector<std::uint8_t>(kMb, 0x42));  // no relay ever ran
    scheduler.FinishLoad({x}, false);
}

TEST(CacheStoreTest, IdSpacesAreIndependentAcrossWorkers)
{
    const std::string id = UniqueTestName("ut.cache-store.id-space");
    FillingLowerStore lowerB;
    CacheStore workerA;  // publishes the hit; its job 7 reads it
    CacheStore workerB;  // its job 7 is the miss whose terminal fill is held
    CacheStore scheduler;
    Dict dictB = MakeDomainDict(id, "worker", 1, "clock", 2);
    dictB.Set("__ucm_lower_store__", static_cast<Store*>(&lowerB));
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(dictB).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId p = KeyOf(51);
    const BlockId q = KeyOf(52);
    ASSERT_TRUE(scheduler.PrepareDump({p}).HasValue());
    std::vector<std::uint8_t> content(kMb, 0x5C);
    JobDescriptor dumpJob;
    dumpJob.blockIds = {p};
    dumpJob.payloads.push_back(BlockPayload{{content.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(dumpJob)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({p}, true);

    ASSERT_TRUE(scheduler.PrepareLoad({p}).Success());
    ASSERT_TRUE(scheduler.PrepareLoad({q}).Success());
    lowerB.defer = true;
    lowerB.failPending = true;

    std::vector<std::uint8_t> toB(kMb, 0x42);  // a sentinel: the relay never runs
    JobDescriptor jobB;
    jobB.blockIds = {q};
    jobB.payloads.push_back(BlockPayload{{toB.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerB.Load(7, std::move(jobB)).Success());  // the miss, held in the terminal
    for (int spin = 0; !lowerB.HasPendingFill(); ++spin) {
        ASSERT_LT(spin, 2000);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    std::vector<std::uint8_t> toA(kMb, 0);
    JobDescriptor jobA;
    jobA.blockIds = {p};
    jobA.payloads.push_back(BlockPayload{{toA.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Load(7, std::move(jobA)).Success());  // the same id, another worker
    EXPECT_TRUE(workerA.Wait(7).Success());  // settles while B's job 7 is still in flight
    EXPECT_EQ(toA, content);
    EXPECT_TRUE(lowerB.HasPendingFill());  // B's job 7 never saw A's

    lowerB.Poke();  // the held fill settles failed
    const Status st = workerB.Wait(7);
    EXPECT_FALSE(st.Success());
    EXPECT_EQ(st, Status::Unhealthy());
    EXPECT_EQ(toB, std::vector<std::uint8_t>(kMb, 0x42));
    scheduler.FinishLoad({p}, true);
    scheduler.FinishLoad({q}, false);
}

TEST(CacheStoreTest, ConcurrentWorkersDriveTheDomain)
{
    const std::string id = UniqueTestName("ut.cache-store.concurrent");
    CacheStore workerA;
    CacheStore workerB;
    CacheStore scheduler;
    ASSERT_TRUE(workerA.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(workerB.Setup(MakeDomainDict(id, "worker", 1, "clock", 2)).Success());
    ASSERT_TRUE(scheduler.Setup(MakeDomainDict(id, "scheduler", 1, "clock", 2)).Success());

    const BlockId p = KeyOf(21);
    const BlockId q = KeyOf(22);

    /* Everything on the metadata plane happens on this thread, before the
     * barrier and after the joins; the worker threads stay on their own
     * data planes. */
    ASSERT_TRUE(scheduler.PrepareDump({p}).HasValue());
    std::vector<std::uint8_t> contentP(kMb, 0x66);
    JobDescriptor dumpJob;
    dumpJob.blockIds = {p};
    dumpJob.payloads.push_back(BlockPayload{{contentP.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerA.Dump(1, std::move(dumpJob)).Success());
    EXPECT_TRUE(workerA.Wait(1).Success());
    scheduler.FinishDump({p}, true);
    ASSERT_TRUE(scheduler.PrepareDump({q}).HasValue());
    ASSERT_TRUE(scheduler.PrepareLoad({p}).Success());

    std::atomic<bool> go{false};
    std::atomic<bool> stop{false};
    std::atomic<int> started{0};
    std::vector<std::uint8_t> contentQ(kMb, 0x77);
    std::vector<std::uint8_t> delivered(kMb, 0);
    Status dumpStatus = Status::General();
    Status loadStatus = Status::General();
    bool lookupBroke = false;
    std::size_t observations = 0;

    std::thread dumpThread([&] {
        started.fetch_add(1);
        while (!go.load()) { std::this_thread::yield(); }
        JobDescriptor job;
        job.blockIds = {q};
        job.payloads.push_back(BlockPayload{{contentQ.data()}, {kMb}, {0}});
        if (!workerA.Dump(2, std::move(job)).Success()) { return; }
        dumpStatus = workerA.Wait(2);
    });
    std::thread loadThread([&] {
        started.fetch_add(1);
        while (!go.load()) { std::this_thread::yield(); }
        JobDescriptor job;
        job.blockIds = {p};
        job.payloads.push_back(BlockPayload{{delivered.data()}, {kMb}, {0}});
        if (!workerB.Load(2, std::move(job)).Success()) { return; }
        loadStatus = workerB.Wait(2);
    });
    std::thread lookupThread([&] {
        started.fetch_add(1);
        while (!go.load()) { std::this_thread::yield(); }
        /* The invariants under traffic: the published p stays visible and
         * the in-flight dump of q stays invisible. */
        while (!stop.load()) {
            auto res = scheduler.Lookup({p, q});
            if (res.first != std::vector<std::uint8_t>{1, 0}) {
                lookupBroke = true;
                return;
            }
            ++observations;
        }
    });
    while (started.load() < 3) { std::this_thread::yield(); }
    go.store(true);
    dumpThread.join();
    loadThread.join();
    stop.store(true);
    lookupThread.join();

    EXPECT_TRUE(dumpStatus.Success());
    EXPECT_TRUE(loadStatus.Success());
    EXPECT_FALSE(lookupBroke);
    EXPECT_GT(observations, std::size_t{0});
    EXPECT_EQ(delivered, contentP);

    scheduler.FinishDump({q}, true);
    scheduler.FinishLoad({p}, true);
    auto all = scheduler.Lookup({p, q});
    EXPECT_EQ(all.first, (std::vector<std::uint8_t>{1, 1}));

    /* Read the concurrently dumped content back through the other worker. */
    ASSERT_TRUE(scheduler.PrepareLoad({q}).Success());
    std::vector<std::uint8_t> readBack(kMb, 0);
    JobDescriptor verify;
    verify.blockIds = {q};
    verify.payloads.push_back(BlockPayload{{readBack.data()}, {kMb}, {0}});
    ASSERT_TRUE(workerB.Load(3, std::move(verify)).Success());
    EXPECT_TRUE(workerB.Wait(3).Success());
    EXPECT_EQ(readBack, contentQ);
    scheduler.FinishLoad({q}, true);
}

TEST(CacheStoreTest, MixedTrafficSoak)
{
    const std::string id = UniqueTestName("ut.cache-store.soak");
    FillingLowerStore terminal;
    CacheStore workerB;
    CacheStore schedulerB;
    Dict workerBDict = MakeDomainDict(id + ".b", "worker");
    workerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    Dict schedulerBDict = MakeDomainDict(id + ".b", "scheduler");
    schedulerBDict.Set("__ucm_lower_store__", static_cast<Store*>(&terminal));
    ASSERT_TRUE(workerB.Setup(workerBDict).Success());
    ASSERT_TRUE(schedulerB.Setup(schedulerBDict).Success());
    TieredLowerFacade facade(schedulerB, workerB);
    CacheStore workerA;
    CacheStore schedulerA;
    Dict workerADict = MakeDomainDict(id + ".a", "worker");
    workerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    Dict schedulerADict = MakeDomainDict(id + ".a", "scheduler");
    schedulerADict.Set("__ucm_lower_store__", static_cast<Store*>(&facade));
    ASSERT_TRUE(workerA.Setup(workerADict).Success());
    ASSERT_TRUE(schedulerA.Setup(schedulerADict).Success());

    BlockId lastFill;  // filled last round, read back this round
    bool haveLastFill = false;
    for (int round = 0; round < 50; ++round) {
        /* 1. Dump this round's own block and publish it. */
        const BlockId kA = KeyOf(7000 + round);
        std::vector<std::uint8_t> content(kMb, static_cast<std::uint8_t>(round));
        ASSERT_TRUE(schedulerA.PrepareDump({kA}).HasValue());
        JobDescriptor dumpJob;
        dumpJob.blockIds = {kA};
        dumpJob.payloads.push_back(BlockPayload{{content.data()}, {kMb}, {0}});
        ASSERT_TRUE(workerA.Dump(1, std::move(dumpJob)).Success());
        EXPECT_TRUE(workerA.Wait(1).Success());
        schedulerA.FinishDump({kA}, true);

        /* 2. Read it -- and last round's fill -- back in one multi-block
         * hit job. */
        const std::vector<BlockId> readKeys =
            haveLastFill ? std::vector<BlockId>{kA, lastFill} : std::vector<BlockId>{kA};
        ASSERT_TRUE(schedulerA.PrepareLoad(readKeys).Success());
        std::vector<std::uint8_t> readBack0(kMb, 0);
        std::vector<std::uint8_t> readBack1(kMb, 0);
        JobDescriptor hitJob;
        hitJob.blockIds = readKeys;
        hitJob.payloads.push_back(BlockPayload{{readBack0.data()}, {kMb}, {0}});
        if (haveLastFill) {
            hitJob.payloads.push_back(BlockPayload{{readBack1.data()}, {kMb}, {0}});
        }
        ASSERT_TRUE(workerA.Load(2, std::move(hitJob)).Success());
        EXPECT_TRUE(workerA.Wait(2).Success());
        EXPECT_EQ(readBack0, content);
        if (haveLastFill) { EXPECT_EQ(readBack1, FillingLowerStore::ContentOf(lastFill)); }
        schedulerA.FinishLoad(readKeys, true);

        /* 3. Fill a fresh key through both tiers. */
        const BlockId fresh = KeyOf(8000 + round);
        ASSERT_TRUE(schedulerA.PrepareLoad({fresh}).Success());
        std::vector<std::uint8_t> filled(kMb, 0);
        JobDescriptor fillJob;
        fillJob.blockIds = {fresh};
        fillJob.payloads.push_back(BlockPayload{{filled.data()}, {kMb}, {0}});
        ASSERT_TRUE(workerA.Load(3, std::move(fillJob)).Success());
        EXPECT_TRUE(workerA.Wait(3).Success());
        EXPECT_EQ(filled, FillingLowerStore::ContentOf(fresh));
        schedulerA.FinishLoad({fresh}, true);
        lastFill = fresh;
        haveLastFill = true;

        /* 4. Every third round, a fill whose terminal completion fails. */
        if (round % 3 == 2) {
            const BlockId doomed = KeyOf(9000 + round);
            ASSERT_TRUE(schedulerA.PrepareLoad({doomed}).Success());
            std::vector<std::uint8_t> untouched(kMb, 0x42);
            JobDescriptor failJob;
            failJob.blockIds = {doomed};
            failJob.payloads.push_back(BlockPayload{{untouched.data()}, {kMb}, {0}});
            terminal.failPending = true;
            ASSERT_TRUE(workerA.Load(4, std::move(failJob)).Success());
            const Status st = workerA.Wait(4);
            EXPECT_FALSE(st.Success());
            EXPECT_EQ(st, Status::Unhealthy());
            terminal.failPending = false;
            EXPECT_EQ(untouched, std::vector<std::uint8_t>(kMb, 0x42));
            schedulerA.FinishLoad({doomed}, false);
        }
    }

    /* The leak catcher: every job was consumed through Wait, so both
     * workers' data planes and the nested domain hold nothing. */
    EXPECT_TRUE(workerA.GetFinished().empty());
    EXPECT_TRUE(facade.GetFinished().empty());
}

}  // namespace
}  // namespace UC::Store
