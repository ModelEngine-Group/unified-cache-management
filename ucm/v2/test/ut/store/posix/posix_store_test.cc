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
#include "posix_store.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "posix_config.h"
#include "status/status.h"
#include "testing_posix.h"
#include "type/block.h"
#include "type/dict.h"

namespace UC::Store {
namespace {

constexpr std::size_t kBlock = 4096;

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

Dict ConfigOf(const std::string& root, const char* role, const char* engine = "psync")
{
    Dict dict;
    dict.Set("unique_id", "posix-store-test");
    dict.Set("llm_role", role);
    dict.Set("worker_number", static_cast<std::int64_t>(1));
    dict.Set("device_id", static_cast<std::int64_t>(0));
    dict.Set("worker_index", static_cast<std::int64_t>(0));
    dict.Set("block_size", static_cast<std::int64_t>(kBlock));
    dict.Set("storage_backends", std::vector<std::string>{root});
    dict.Set("data_dir_shard_bytes", static_cast<std::int64_t>(1));
    if (engine != nullptr) { dict.Set("posix_io_engine", engine); }
    dict.Set("posix_io_depth", static_cast<std::int64_t>(4));
    dict.Set("io_direct", false);
    return dict;
}

void FillPattern(std::byte* data, std::size_t size, std::uint8_t seed)
{
    for (std::size_t i = 0; i < size; ++i) { data[i] = static_cast<std::byte>(seed + i * 7); }
}

/* Pins a stable file's modification time to the epoch, so a refresh that
 * lands is observable without sleeping out a clock tick. */
void PinMtimeToEpoch(const std::string& path)
{
    const struct ::timespec past[2]{
        {1, 0},
        {1, 0}
    };
    ASSERT_EQ(::utimensat(AT_FDCWD, path.c_str(), past, 0), 0);
}

/* Polls until every path's modification time has left the pinned epoch,
 * or a deadline passes; the caller asserts on the outcome. */
bool AllMtimesPastEpoch(const std::vector<std::string>& paths)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
        bool refreshed = true;
        for (const std::string& path : paths) {
            struct ::stat info{};
            if (::stat(path.c_str(), &info) != 0 || info.st_mtim.tv_sec <= 1) {
                refreshed = false;
                break;
            }
        }
        if (refreshed || std::chrono::steady_clock::now() > deadline) { return refreshed; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

/* The dump conclusion drains in the background: polls until the store's
 * Lookup answers the expected verdict for the block, or a deadline passes;
 * the caller asserts on the outcome. */
bool LookupSettlesTo(PosixStore& store, const BlockId& key, std::uint8_t verdict)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
        auto hit = store.Lookup({key});
        if (hit.first == std::vector<std::uint8_t>{verdict}) { return true; }
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

/* The flat topology under test: one scheduler instance carrying the metadata
 * plane and one worker instance carrying the data plane, both over the same
 * storage. */
class PosixStoreTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        RequireDirectRoot();
        ASSERT_EQ(worker_.Setup(ConfigOf(root_.Path(), "worker")), Status::Ok());
        ASSERT_EQ(scheduler_.Setup(ConfigOf(root_.Path(), "scheduler")), Status::Ok());
        nextJobId_ = 1;
    }

    /* One full write through both planes: prepare on the scheduler, dump on
     * the worker, conclude on the scheduler. */
    Status DumpBlock(const BlockId& key, void* data)
    {
        auto prepared = scheduler_.PrepareDump({key});
        if (!prepared) { return prepared.Error(); }
        JobDescriptor job;
        job.blockIds = {key};
        job.payloads.push_back(BlockPayload{{data}, {kBlock}, {0}});
        const std::size_t jobId = nextJobId_++;
        if (Status st = worker_.Dump(jobId, std::move(job)); st.Failure()) { return st; }
        const Status settled = worker_.Wait(jobId);
        if (settled.Failure()) { return settled; }
        scheduler_.FinishDump({key}, true);
        // The conclusion drains in the background; a helper that reports a
        // settled dump owes the caller the visibility it implies.
        if (!LookupSettlesTo(scheduler_, key, 1)) {
            return Status::NotFound("posix store test: the conclusion of the dump never drained");
        }
        return Status::Ok();
    }

    /* One full read through both planes: prepare and finish on the worker
     * (the cache above it lives in the same process), load on the worker. */
    Status LoadBlock(const BlockId& key, void* data)
    {
        if (Status st = worker_.PrepareLoad({key}); st.Failure()) { return st; }
        JobDescriptor job;
        job.blockIds = {key};
        job.payloads.push_back(BlockPayload{{data}, {kBlock}, {0}});
        const std::size_t jobId = nextJobId_++;
        if (Status st = worker_.Load(jobId, std::move(job)); st.Failure()) { return st; }
        const Status settled = worker_.Wait(jobId);
        worker_.FinishLoad({key}, settled.Success());
        return settled;
    }

    TempRoot root_;
    PosixStore worker_;
    PosixStore scheduler_;
    std::size_t nextJobId_{1};
};

TEST_F(PosixStoreTest, RoundTripThroughBothInstances)
{
    const BlockId key = MakeBlock(1);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x66);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());

    auto hit = scheduler_.Lookup({key});
    EXPECT_EQ(hit.first, std::vector<std::uint8_t>{1});
    EXPECT_FALSE(hit.second);

    std::vector<std::byte> back(kBlock, std::byte{0});
    ASSERT_EQ(LoadBlock(key, back.data()), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixStoreTest, LookupSeesOnlyTheStableForm)
{
    const BlockId key = MakeBlock(2);
    std::vector<std::byte> payload(kBlock);
    ASSERT_TRUE(scheduler_.PrepareDump({key}).HasValue());
    JobDescriptor job;
    job.blockIds = {key};
    job.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(worker_.Dump(1, std::move(job)), Status::Ok());
    ASSERT_EQ(worker_.Wait(1), Status::Ok());

    // Written but not concluded: the content stays invisible.
    auto before = scheduler_.Lookup({key});
    EXPECT_EQ(before.first, std::vector<std::uint8_t>{0});

    scheduler_.FinishDump({key}, true);
    // The conclusion drains in the background; the visibility arrives with
    // it, not with the call.
    ASSERT_TRUE(LookupSettlesTo(scheduler_, key, 1));
    auto after = scheduler_.Lookup({key});
    EXPECT_EQ(after.first, std::vector<std::uint8_t>{1});
}

TEST_F(PosixStoreTest, PrefixAndReverseLookups)
{
    const std::vector<BlockId> keys = {MakeBlock(3), MakeBlock(4), MakeBlock(5), MakeBlock(6)};
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(keys[0], payload.data()), Status::Ok());
    ASSERT_EQ(DumpBlock(keys[1], payload.data()), Status::Ok());
    ASSERT_EQ(DumpBlock(keys[3], payload.data()), Status::Ok());

    auto prefix = scheduler_.LookupOnPrefix(keys);
    EXPECT_EQ(prefix.first, 1);  // the run stops at the third block
    EXPECT_FALSE(prefix.second);

    auto reverse = scheduler_.LookupOnReverse(keys);
    EXPECT_EQ(reverse.first, 3);  // no consecutiveness required
    EXPECT_FALSE(reverse.second);
}

TEST_F(PosixStoreTest, EmptyLookupInput)
{
    auto empty = scheduler_.Lookup({});
    EXPECT_TRUE(empty.first.empty());
    EXPECT_FALSE(empty.second);
    auto prefix = scheduler_.LookupOnPrefix({});
    EXPECT_EQ(prefix.first, -1);
}

TEST_F(PosixStoreTest, LookupMixedHitsAndMissesInParallel)
{
    // Wide enough to force several waves over the default sixteen lanes.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 30; seed < 58; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);
    std::vector<std::uint8_t> expected(keys.size(), 0);
    for (std::size_t index = 0; index * 2 < keys.size(); ++index) {
        ASSERT_EQ(DumpBlock(keys[index * 2], payload.data()), Status::Ok());
        expected[index * 2] = 1;  // every even index hits, every odd one misses
    }
    auto hits = scheduler_.Lookup(keys);
    EXPECT_EQ(hits.first, expected);
    EXPECT_FALSE(hits.second);
}

TEST_F(PosixStoreTest, PrefixRunUnderTheParallelWalk)
{
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 60; seed < 88; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);

    // Nothing dumped yet: the run ends before it starts, and the walk
    // abandons the rest of the batch at the first miss.
    auto cold = scheduler_.LookupOnPrefix(keys);
    EXPECT_EQ(cold.first, -1);

    // The first ten only: the run stops at the first miss.
    for (std::size_t index = 0; index < 10; ++index) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
    }
    auto partial = scheduler_.LookupOnPrefix(keys);
    EXPECT_EQ(partial.first, 9);

    // Everything present: the run spans the whole batch.
    for (std::size_t index = 10; index < keys.size(); ++index) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
    }
    auto full = scheduler_.LookupOnPrefix(keys);
    EXPECT_EQ(full.first, static_cast<std::int64_t>(keys.size()) - 1);
}

TEST_F(PosixStoreTest, ReverseFindsTheDeepestHit)
{
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 90; seed < 118; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);
    for (const std::size_t index : {std::size_t{3}, std::size_t{11}, std::size_t{19}}) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
    }
    auto deepest = scheduler_.LookupOnReverse(keys);
    EXPECT_EQ(deepest.first, 19);
}

TEST_F(PosixStoreTest, WideLoadDiscoversTheMissingBlock)
{
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 120; seed < 140; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);
    for (std::size_t index = 0; index < 12; ++index) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
    }
    // The gate is the load's own open now: the prepare accepts the wide
    // batch whatever it holds, and the first missing block's open fails
    // the job with the NotFound the gate would have returned.
    std::vector<std::vector<std::byte>> slots(keys.size(), std::vector<std::byte>(kBlock));
    JobDescriptor job;
    job.blockIds = keys;
    for (std::vector<std::byte>& slot : slots) {
        job.payloads.push_back(BlockPayload{{static_cast<void*>(slot.data())}, {kBlock}, {0}});
    }
    EXPECT_EQ(worker_.PrepareLoad(keys), Status::Ok());
    const std::size_t jobId = nextJobId_++;
    ASSERT_EQ(worker_.Load(jobId, std::move(job)), Status::Ok());
    EXPECT_EQ(worker_.Wait(jobId), Status::NotFound());
    worker_.FinishLoad(keys, false);

    for (std::size_t index = 12; index < keys.size(); ++index) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
    }
    // The same wide batch once every block landed: the job carries it to
    // the end.
    JobDescriptor retry;
    retry.blockIds = keys;
    for (std::vector<std::byte>& slot : slots) {
        retry.payloads.push_back(BlockPayload{{static_cast<void*>(slot.data())}, {kBlock}, {0}});
    }
    const std::size_t retryId = nextJobId_++;
    ASSERT_EQ(worker_.Load(retryId, std::move(retry)), Status::Ok());
    EXPECT_EQ(worker_.Wait(retryId), Status::Ok());
    worker_.FinishLoad(keys, true);
}

TEST_F(PosixStoreTest, SerialProbeWidthStaysCorrect)
{
    // posix_lookup_concurrency=1 assembles no probe workers: the caller
    // alone walks, and the verdicts are the same as the parallel ones.
    PosixStore store;
    Dict config = ConfigOf(root_.Path(), "scheduler");
    config.Set("posix_lookup_concurrency", static_cast<std::int64_t>(1));
    ASSERT_EQ(store.Setup(config), Status::Ok());

    const BlockId hit = MakeBlock(160);
    const BlockId miss = MakeBlock(161);
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(hit, payload.data()), Status::Ok());
    auto hits = store.Lookup({hit, miss});
    EXPECT_EQ(hits.first, (std::vector<std::uint8_t>{1, 0}));
}

TEST_F(PosixStoreTest, IsolatedProbeAndRefreshWidths)
{
    // Two knobs, two workforces: a one-lane probe walk hands out the same
    // verdicts, and a wide refresh workforce carries every refresh out.
    PosixStore store;
    Dict config = ConfigOf(root_.Path(), "scheduler");
    config.Set("posix_lookup_concurrency", static_cast<std::int64_t>(1));
    config.Set("posix_refresh_concurrency", static_cast<std::int64_t>(8));
    ASSERT_EQ(store.Setup(config), Status::Ok());

    std::vector<BlockId> keys;
    for (std::uint64_t seed = 200; seed < 212; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);
    std::vector<std::uint8_t> expected(keys.size(), 0);
    for (std::size_t index = 0; index < keys.size(); index += 2) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
        expected[index] = 1;  // every even index hits, every odd one misses
    }
    auto hits = store.Lookup(keys);
    EXPECT_EQ(hits.first, expected);

    // The second knob wires into the toucher's own workforce: through the
    // store's Touch, every pinned mtime moves.
    std::vector<std::string> stablePaths;
    for (std::size_t index = 0; index < keys.size(); index += 2) {
        const std::string path = LayoutPathOf(root_.Path(), keys[index], false);
        ASSERT_NO_FATAL_FAILURE(PinMtimeToEpoch(path));
        stablePaths.push_back(path);
    }
    store.Touch(keys);
    EXPECT_TRUE(AllMtimesPastEpoch(stablePaths));
}

TEST_F(PosixStoreTest, RepeatedAndConcurrentLookups)
{
    // Round after round re-wakes the resident lanes, and two callers at
    // once interleave without stealing each other's verdicts.
    std::vector<BlockId> keys;
    for (std::uint64_t seed = 170; seed < 190; ++seed) { keys.push_back(MakeBlock(seed)); }
    std::vector<std::byte> payload(kBlock);
    std::vector<std::uint8_t> expected(keys.size(), 0);
    for (std::size_t index = 0; index < keys.size(); index += 3) {
        ASSERT_EQ(DumpBlock(keys[index], payload.data()), Status::Ok());
        expected[index] = 1;
    }
    for (int round = 0; round < 50; ++round) {
        auto hits = scheduler_.Lookup(keys);
        ASSERT_EQ(hits.first, expected);
    }
    std::vector<std::uint8_t> probeHits;
    std::thread probe([&] { probeHits = scheduler_.Lookup(keys).first; });
    auto direct = scheduler_.Lookup(keys);
    probe.join();
    ASSERT_EQ(probeHits, expected);
    ASSERT_EQ(direct.first, expected);
}

TEST_F(PosixStoreTest, PrepareLoadAcceptsAnything)
{
    // The gate is open by design: the read's own open is the existence
    // check -- a missing block fails the load with the same NotFound the
    // gate would have returned, one open later -- so this is Ok whatever
    // the blocks are.
    const BlockId present = MakeBlock(7);
    const BlockId missing = MakeBlock(8);
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(present, payload.data()), Status::Ok());
    EXPECT_EQ(scheduler_.PrepareLoad({present}), Status::Ok());
    EXPECT_EQ(scheduler_.PrepareLoad({missing}), Status::Ok());
    EXPECT_EQ(scheduler_.PrepareLoad({present, missing}), Status::Ok());
    EXPECT_EQ(scheduler_.PrepareLoad({}), Status::Ok());
    // The discovery lives in the load: the missing block's open is what
    // fails.
    std::vector<std::byte> buffer(kBlock);
    EXPECT_EQ(LoadBlock(missing, buffer.data()), Status::NotFound());
}

TEST_F(PosixStoreTest, PrepareDumpAcceptsAnything)
{
    // The window is closed by design: the write goes to the active form, and
    // the content-addressed rename is what publishes it -- so every block
    // is accepted whatever it is. Only an in-batch duplicate is folded out,
    // so a job never carries one key twice.
    auto single = scheduler_.PrepareDump({MakeBlock(9)});
    ASSERT_TRUE(single.HasValue());
    EXPECT_EQ(single.Value(), (std::vector<std::uint8_t>{1}));
    auto repeated = scheduler_.PrepareDump({MakeBlock(9), MakeBlock(9)});
    ASSERT_TRUE(repeated.HasValue());
    EXPECT_EQ(repeated.Value(), (std::vector<std::uint8_t>{1, 0}));
    auto empty = scheduler_.PrepareDump({});
    ASSERT_TRUE(empty.HasValue());
    EXPECT_TRUE(empty.Value().empty());
}

TEST_F(PosixStoreTest, FailedDumpHidesBothStates)
{
    const BlockId stabilized = MakeBlock(10);
    const BlockId activeOnly = MakeBlock(11);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x77);

    // A stable block re-dumped and then failed: both forms go.
    ASSERT_EQ(DumpBlock(stabilized, payload.data()), Status::Ok());
    ASSERT_TRUE(scheduler_.PrepareDump({stabilized}).HasValue());
    JobDescriptor rewrite;
    rewrite.blockIds = {stabilized};
    rewrite.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(worker_.Dump(1, std::move(rewrite)), Status::Ok());
    ASSERT_EQ(worker_.Wait(1), Status::Ok());
    scheduler_.FinishDump({stabilized}, false);
    // The invalidation drains in the background; the visible-to-invisible
    // transition is what the wait proves.
    ASSERT_TRUE(LookupSettlesTo(scheduler_, stabilized, 0));
    auto wiped = scheduler_.Lookup({stabilized});
    EXPECT_EQ(wiped.first, std::vector<std::uint8_t>{0});

    // An active-only block failed: the residue goes too.
    ASSERT_TRUE(scheduler_.PrepareDump({activeOnly}).HasValue());
    JobDescriptor fresh;
    fresh.blockIds = {activeOnly};
    fresh.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(worker_.Dump(2, std::move(fresh)), Status::Ok());
    ASSERT_EQ(worker_.Wait(2), Status::Ok());
    scheduler_.FinishDump({activeOnly}, false);
    ASSERT_TRUE(LookupSettlesTo(scheduler_, activeOnly, 0));
    auto residue = scheduler_.Lookup({activeOnly});
    EXPECT_EQ(residue.first, std::vector<std::uint8_t>{0});

    // A failed load of the wiped block stays a miss, and the data plane
    // settles it NotFound.
    std::vector<std::byte> buffer(kBlock);
    EXPECT_EQ(LoadBlock(stabilized, buffer.data()), Status::NotFound());
}

TEST_F(PosixStoreTest, StabilizeIsIdempotent)
{
    const BlockId key = MakeBlock(12);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x88);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());
    // A second conclude of the same content, then a conclude of an already
    // concluded block: every one leaves the block visible and readable.
    scheduler_.FinishDump({key}, true);
    scheduler_.FinishDump({key}, true);
    ASSERT_TRUE(LookupSettlesTo(scheduler_, key, 1));

    auto hit = scheduler_.Lookup({key});
    EXPECT_EQ(hit.first, std::vector<std::uint8_t>{1});
    std::vector<std::byte> back(kBlock, std::byte{0});
    ASSERT_EQ(LoadBlock(key, back.data()), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixStoreTest, SchedulerRoleHasNoDataPlane)
{
    const BlockId key = MakeBlock(13);
    JobDescriptor job;
    job.blockIds = {key};
    std::vector<std::byte> buffer(kBlock);
    job.payloads.push_back(BlockPayload{{buffer.data()}, {kBlock}, {0}});
    EXPECT_EQ(scheduler_.Load(1, std::move(job)), Status::Unsupported());
    EXPECT_EQ(scheduler_.Dump(2, JobDescriptor{}), Status::Unsupported());
    EXPECT_EQ(scheduler_.Wait(2), Status::Unsupported());
    EXPECT_TRUE(scheduler_.GetFinished().empty());
    // The metadata plane of the same instance answers normally.
    auto miss = scheduler_.Lookup({key});
    EXPECT_EQ(miss.first, std::vector<std::uint8_t>{0});
}

TEST_F(PosixStoreTest, WorkerRoleHasNoMetadataMachinery)
{
    const BlockId key = MakeBlock(19);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0xbb);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());
    // Wrong role: the physically present block still answers miss.
    auto miss = worker_.Lookup({key});
    EXPECT_EQ(miss.first, std::vector<std::uint8_t>{0});
    EXPECT_FALSE(miss.second);
    EXPECT_EQ(worker_.LookupOnPrefix({key}).first, -1);
    EXPECT_EQ(worker_.LookupOnReverse({key}).first, -1);
    // The rest of the metadata plane is inert, not hostile: the windows
    // accept, the fire-and-forget conclusions stay silent, and none of
    // it touches a machine.
    EXPECT_EQ(worker_.PrepareLoad({key}), Status::Ok());
    ASSERT_TRUE(worker_.PrepareDump({key}).HasValue());
    worker_.Touch({key});
    worker_.FinishLoad({key}, true);
    worker_.FinishDump({key}, true);
    // The data plane of the same instance answers normally: a load reads
    // what the scheduler published.
    std::vector<std::byte> back(kBlock, std::byte{0});
    ASSERT_EQ(LoadBlock(key, back.data()), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixStoreTest, SetupRejectsInvalidArguments)
{
    // Geometry and roots are validated at configuration parse: the store
    // never reaches the storage with a malformed dictionary.
    {
        PosixStore store;
        Dict noRoots = ConfigOf(root_.Path(), "scheduler");
        noRoots.Set("storage_backends", std::vector<std::string>{});
        EXPECT_EQ(store.Setup(noRoots), Status::InvalidParam());
    }
    {
        PosixStore store;
        Dict blankRoot = ConfigOf(root_.Path(), "scheduler");
        blankRoot.Set("storage_backends", std::vector<std::string>{root_.Path(), ""});
        EXPECT_EQ(store.Setup(blankRoot), Status::InvalidParam());
    }
    for (const std::int64_t badShardBytes :
         {std::int64_t{0}, std::int64_t{5}, std::int64_t{17}, std::int64_t{4294967296LL}}) {
        PosixStore store;
        Dict badShards = ConfigOf(root_.Path(), "scheduler");
        badShards.Set("data_dir_shard_bytes", badShardBytes);
        EXPECT_EQ(store.Setup(badShards), Status::InvalidParam()) << badShardBytes;
    }
}

TEST_F(PosixStoreTest, CapacityConfigurationOnlyWarns)
{
    PosixStore store;
    Dict config = ConfigOf(root_.Path(), "scheduler");
    config.Set("posix_capacity_gb", static_cast<std::int64_t>(1));
    EXPECT_EQ(store.Setup(config), Status::Ok());
}

TEST_F(PosixStoreTest, ChunkConfigurationParsesThroughSetup)
{
    // The chunk budget keys in megabytes and the store carries it in
    // bytes. Zero -- the default posture -- keeps every payload whole:
    // the cut is opt-in, the absent key must parse to zero, sixty-four
    // is the family's ceiling, and the range gate answers a step past
    // it.
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        auto parsed = PosixConfig::From(config);
        ASSERT_TRUE(parsed.HasValue());
        EXPECT_EQ(parsed.Value().ioChunkBytes, std::size_t{0});
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("posix_io_chunk_mb", static_cast<std::int64_t>(0));
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("posix_io_chunk_mb", static_cast<std::int64_t>(64));
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("posix_io_chunk_mb", static_cast<std::int64_t>(65));
        EXPECT_EQ(store.Setup(config), Status::InvalidParam());
    }
}

TEST_F(PosixStoreTest, IoTimeoutConfigurationParsesThroughSetup)
{
    // The timeout keys in milliseconds: thirty seconds bounds every
    // data-plane io by default, zero opts out, a day is the family's
    // ceiling, and the range gate answers a step past it.
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        auto parsed = PosixConfig::From(config);
        ASSERT_TRUE(parsed.HasValue());
        EXPECT_EQ(parsed.Value().ioTimeoutMs, std::uint64_t{30000});
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("timeout_ms", static_cast<std::int64_t>(0));
        auto parsed = PosixConfig::From(config);
        ASSERT_TRUE(parsed.HasValue());
        EXPECT_EQ(parsed.Value().ioTimeoutMs, std::uint64_t{0});
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("timeout_ms", static_cast<std::int64_t>(60000));
        auto parsed = PosixConfig::From(config);
        ASSERT_TRUE(parsed.HasValue());
        EXPECT_EQ(parsed.Value().ioTimeoutMs, std::uint64_t{60000});
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("timeout_ms", static_cast<std::int64_t>(86400000));
        EXPECT_EQ(store.Setup(config), Status::Ok());
    }
    {
        PosixStore store;
        Dict config = ConfigOf(root_.Path(), "scheduler");
        config.Set("timeout_ms", static_cast<std::int64_t>(86400001));
        EXPECT_EQ(store.Setup(config), Status::InvalidParam());
    }
}

TEST_F(PosixStoreTest, TouchKeepsVisibility)
{
    const BlockId key = MakeBlock(14);
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());
    scheduler_.Touch({key});
    auto hit = scheduler_.Lookup({key});
    EXPECT_EQ(hit.first, std::vector<std::uint8_t>{1});
}

TEST_F(PosixStoreTest, TouchRefreshesMtimeAsynchronously)
{
    const BlockId key = MakeBlock(17);
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());
    const std::string path = LayoutPathOf(root_.Path(), key, false);

    const struct ::timespec past[2]{
        {1, 0},
        {1, 0}
    };
    ASSERT_EQ(::utimensat(AT_FDCWD, path.c_str(), past, 0), 0);
    // Fire-and-forget: the call returns without storage work on the
    // caller's thread, and the refresh lands on the drain thread.
    scheduler_.Touch({key});
    for (int spin = 0; spin < 5000; ++spin) {
        struct ::stat st{};
        ASSERT_EQ(::stat(path.c_str(), &st), 0);
        if (st.st_mtim.tv_sec > 1) { return; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    FAIL() << "the hotness refresh never reached " << path;
}

TEST_F(PosixStoreTest, HotnessRefreshDisabledByConfig)
{
    PosixStore store;
    Dict config = ConfigOf(root_.Path(), "scheduler");
    config.Set("posix_hotness_enable", false);
    ASSERT_EQ(store.Setup(config), Status::Ok());

    const BlockId key = MakeBlock(18);
    std::vector<std::byte> payload(kBlock);
    ASSERT_EQ(DumpBlock(key, payload.data()), Status::Ok());
    const std::string path = LayoutPathOf(root_.Path(), key, false);
    const struct ::timespec past[2]{
        {1, 0},
        {1, 0}
    };
    ASSERT_EQ(::utimensat(AT_FDCWD, path.c_str(), past, 0), 0);

    // The disabled refresh drops the blocks outright: no thread, no
    // storage call, and the mtime stays pinned for a bounded watch.
    store.Touch({key});
    for (int spin = 0; spin < 300; ++spin) {
        struct ::stat st{};
        ASSERT_EQ(::stat(path.c_str(), &st), 0);
        ASSERT_EQ(st.st_mtim.tv_sec, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

TEST_F(PosixStoreTest, ConcurrentWritersOfOneBlockConverge)
{
    // Two worker-side dump jobs of the same content-addressed block, one
    // concluded by each: the storage ends with one stable file holding that
    // content, and a third instance reads it back.
    const BlockId key = MakeBlock(15);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0x99);

    JobDescriptor first;
    first.blockIds = {key};
    first.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(worker_.Dump(1, std::move(first)), Status::Ok());
    JobDescriptor second;
    second.blockIds = {key};
    second.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(worker_.Dump(2, std::move(second)), Status::Ok());
    EXPECT_EQ(worker_.Wait(1), Status::Ok());
    EXPECT_EQ(worker_.Wait(2), Status::Ok());
    scheduler_.FinishDump({key}, true);
    ASSERT_TRUE(LookupSettlesTo(scheduler_, key, 1));

    std::vector<std::byte> back(kBlock, std::byte{0});
    ASSERT_EQ(LoadBlock(key, back.data()), Status::Ok());
    EXPECT_EQ(back, payload);
}

TEST_F(PosixStoreTest, DefaultEngineRoundTrip)
{
    // No posix_io_engine: the build's default engine -- aio where this
    // build carries it, psync otherwise -- must carry the same round trip.
    PosixStore store;
    Dict config = ConfigOf(root_.Path(), "worker", nullptr);  // the default engine
    ASSERT_EQ(store.Setup(config), Status::Ok());

    const BlockId key = MakeBlock(16);
    std::vector<std::byte> payload(kBlock);
    FillPattern(payload.data(), payload.size(), 0xaa);
    auto prepared = store.PrepareDump({key});
    if (!prepared) { FAIL() << prepared.Error().ToString(); }
    JobDescriptor job;
    job.blockIds = {key};
    job.payloads.push_back(BlockPayload{{payload.data()}, {kBlock}, {0}});
    ASSERT_EQ(store.Dump(1, std::move(job)), Status::Ok());
    ASSERT_EQ(store.Wait(1), Status::Ok());
    // The conclusion belongs to the scheduler's instance -- a worker
    // drops it -- and the poll on that instance proves the visibility.
    scheduler_.FinishDump({key}, true);
    ASSERT_TRUE(LookupSettlesTo(scheduler_, key, 1));

    std::vector<std::byte> back(kBlock, std::byte{0});
    if (Status st = store.PrepareLoad({key}); st.Failure()) { FAIL() << st.ToString(); }
    JobDescriptor load;
    load.blockIds = {key};
    load.payloads.push_back(BlockPayload{{back.data()}, {kBlock}, {0}});
    ASSERT_EQ(store.Load(2, std::move(load)), Status::Ok());
    ASSERT_EQ(store.Wait(2), Status::Ok());
    store.FinishLoad({key}, true);
    EXPECT_EQ(back, payload);
}

}  // namespace
}  // namespace UC::Store
