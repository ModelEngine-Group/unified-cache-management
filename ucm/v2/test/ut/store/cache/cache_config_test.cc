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
#include "cache/cache_config.h"
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include "status/status.h"
#include "store.h"
#include "type/dict.h"

namespace UC::Store {
namespace {

constexpr std::int64_t kMb = 1048576;

Dict MakeDict(const std::string& omitted = {})
{
    Dict dict;
    if (omitted != "unique_id") {
        dict.Set("unique_id", std::string("0123456789abcdef0123456789abcdef"));
    }
    if (omitted != "llm_role") { dict.Set("llm_role", std::string("worker")); }
    if (omitted != "worker_number") { dict.Set("worker_number", std::int64_t{8}); }
    if (omitted != "worker_index") { dict.Set("worker_index", std::int64_t{0}); }
    if (omitted != "device_id") { dict.Set("device_id", std::int64_t{3}); }
    if (omitted != "block_size") { dict.Set("block_size", kMb); }
    if (omitted != "cache_buffer_capacity_gb") {
        dict.Set("cache_buffer_capacity_gb", std::int64_t{2});
    }
    if (omitted != "cache_replacement_policy") {
        dict.Set("cache_replacement_policy", std::string("lru"));
    }
    if (omitted != "cache_force_huge_page") { dict.Set("cache_force_huge_page", true); }
    if (omitted != "cache_stream_number") { dict.Set("cache_stream_number", std::int64_t{8}); }
    if (omitted != "cache_tier_batch_size") {
        dict.Set("cache_tier_batch_size", std::int64_t{512});
    }
    if (omitted != "cache_isolation_ms") { dict.Set("cache_isolation_ms", std::int64_t{120000}); }
    if (omitted != "cache_prefetch_window_ratio") { dict.Set("cache_prefetch_window_ratio", 0.5); }
    if (omitted != "cache_load_exclusive_buffer_number") {
        dict.Set("cache_load_exclusive_buffer_number", std::int64_t{512});
    }
    return dict;
}

Dict MakeRequiredOnlyDict()
{
    Dict dict;
    dict.Set("unique_id", std::string("0123456789abcdef0123456789abcdef"));
    dict.Set("llm_role", std::string("worker"));
    dict.Set("worker_number", std::int64_t{1});
    dict.Set("worker_index", std::int64_t{0});
    dict.Set("device_id", std::int64_t{0});
    dict.Set("block_size", kMb);
    return dict;
}

TEST(CacheConfigTest, FromAcceptsFullConfig)
{
    auto res = CacheConfig::From(MakeDict());
    ASSERT_TRUE(res.HasValue());
    const auto& cfg = res.Value();
    EXPECT_EQ(cfg.uniqueId, "0123456789abcdef0123456789abcdef");
    EXPECT_EQ(cfg.llmRole, "worker");
    EXPECT_EQ(cfg.nWorker, std::size_t{8});
    EXPECT_EQ(cfg.deviceId, 3);
    EXPECT_EQ(cfg.capacityGb, std::int64_t{2});
    EXPECT_EQ(cfg.blockSize, std::size_t{kMb});
    EXPECT_EQ(cfg.blockTotalNumber, std::size_t{2048});
    EXPECT_EQ(cfg.replacementPolicy, "lru");
    EXPECT_TRUE(cfg.forceHugePage);
    EXPECT_EQ(cfg.nDmaStream, std::size_t{8});
    EXPECT_EQ(cfg.tierBatchSize, std::size_t{512});
    EXPECT_EQ(cfg.isolationMs, std::int64_t{120000});
    EXPECT_DOUBLE_EQ(cfg.prefetchWindowRatio, 0.5);
    EXPECT_EQ(cfg.loadExclusiveNum, std::size_t{512});
}

TEST(CacheConfigTest, FromAcceptsAllRoles)
{
    for (const auto* role : {"scheduler", "worker"}) {
        Dict dict = MakeDict();
        dict.Set("llm_role", std::string(role));
        auto res = CacheConfig::From(dict);
        ASSERT_TRUE(res.HasValue()) << role;
        EXPECT_EQ(res.Value().llmRole, role);
    }
}

TEST(CacheConfigTest, FromDerivesBlockTotalNumberWithFloor)
{
    Dict dict = MakeDict();
    dict.Set("cache_buffer_capacity_gb", std::int64_t{1});
    dict.Set("block_size", 3 * kMb);
    auto res = CacheConfig::From(dict);
    ASSERT_TRUE(res.HasValue());
    EXPECT_EQ(res.Value().blockTotalNumber, std::size_t{341});
}

TEST(CacheConfigTest, FromAppliesDefaultsWhenOptionalKeysAbsent)
{
    auto res = CacheConfig::From(MakeRequiredOnlyDict());
    ASSERT_TRUE(res.HasValue());
    const auto& cfg = res.Value();
    EXPECT_EQ(cfg.capacityGb, std::int64_t{128});
    EXPECT_EQ(cfg.replacementPolicy, "clock");
    EXPECT_FALSE(cfg.forceHugePage);
    EXPECT_EQ(cfg.nDmaStream, std::size_t{16});
    EXPECT_EQ(cfg.tierBatchSize, std::size_t{1024});
    EXPECT_EQ(cfg.isolationMs, std::int64_t{60000});
    EXPECT_DOUBLE_EQ(cfg.prefetchWindowRatio, 0.25);
    EXPECT_EQ(cfg.loadExclusiveNum, std::size_t{1024});
    EXPECT_EQ(cfg.blockTotalNumber, (std::size_t{128} << 30) / std::size_t{kMb});
}

TEST(CacheConfigTest, FromRejectsMissingRequiredKeys)
{
    for (const auto* key :
         {"unique_id", "llm_role", "worker_number", "worker_index", "device_id", "block_size"}) {
        auto res = CacheConfig::From(MakeDict(key));
        ASSERT_FALSE(res.HasValue()) << key;
        EXPECT_EQ(res.Error(), Status::NotFound()) << key;
    }
}

TEST(CacheConfigTest, FromRejectsEmptyUniqueId)
{
    Dict dict = MakeDict();
    dict.Set("unique_id", std::string(""));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsInvalidRole)
{
    Dict dict = MakeDict();
    dict.Set("llm_role", std::string("master"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsNonPositiveWorkerNumber)
{
    Dict dict = MakeDict();
    dict.Set("worker_number", std::int64_t{0});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("worker_number", std::int64_t{-1});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromReadsTheWorkerIndex)
{
    /* Zero is a legal index; any other non-negative value reads as is. */
    Dict dict = MakeDict();
    dict.Set("worker_index", std::int64_t{0});
    auto zero = CacheConfig::From(dict);
    ASSERT_TRUE(zero.HasValue());
    EXPECT_EQ(zero.Value().workerIndex, std::size_t{0});

    dict.Set("worker_index", std::int64_t{3});
    auto read = CacheConfig::From(dict);
    ASSERT_TRUE(read.HasValue());
    EXPECT_EQ(read.Value().workerIndex, std::size_t{3});

    /* Negative is refused. */
    dict.Set("worker_index", std::int64_t{-1});
    EXPECT_FALSE(CacheConfig::From(dict).HasValue());

    /* A value of the wrong type is refused. */
    dict.Set("worker_index", std::string("1"));
    EXPECT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsDeviceIdOutOfInt32Range)
{
    Dict dict = MakeDict();
    dict.Set("device_id", std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("device_id", std::int64_t{std::numeric_limits<std::int32_t>::min()} - 1);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsNonPositiveBlockSize)
{
    Dict dict = MakeDict();
    dict.Set("block_size", std::int64_t{0});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("block_size", -kMb);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsZeroCapacity)
{
    Dict dict = MakeDict();
    dict.Set("cache_buffer_capacity_gb", std::int64_t{0});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsCapacitySmallerThanOneBlock)
{
    Dict dict = MakeDict();
    dict.Set("cache_buffer_capacity_gb", std::int64_t{1});
    dict.Set("block_size", std::int64_t{8} << 30);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsCapacityOfWrongType)
{
    Dict dict = MakeDict();
    dict.Set("cache_buffer_capacity_gb", std::string("256"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsPolicyOfWrongType)
{
    Dict dict = MakeDict();
    dict.Set("cache_replacement_policy", std::int64_t{1});
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsEmptyPolicy)
{
    Dict dict = MakeDict();
    dict.Set("cache_replacement_policy", std::string(""));
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsHugePageFlagOfWrongType)
{
    Dict dict = MakeDict();
    dict.Set("cache_force_huge_page", std::int64_t{1});
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsNonPositiveDmaStreamNumber)
{
    Dict dict = MakeDict();
    dict.Set("cache_stream_number", std::int64_t{0});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("cache_stream_number", std::int64_t{-4});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
}

TEST(CacheConfigTest, FromRejectsDmaStreamNumberOfWrongType)
{
    Dict dict = MakeDict();
    dict.Set("cache_stream_number", std::string("16"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsBadTierBatchSize)
{
    Dict dict = MakeDict();
    dict.Set("cache_tier_batch_size", std::int64_t{0});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("cache_tier_batch_size", std::int64_t{-4});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("cache_tier_batch_size", std::string("1024"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromRejectsBadIsolationWindow)
{
    /* Negative is refused. */
    Dict dict = MakeDict();
    dict.Set("cache_isolation_ms", std::int64_t{-1});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    /* Past the day ceiling is refused. */
    dict.Set("cache_isolation_ms", std::int64_t{86400001});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    /* A value of the wrong type is refused. */
    dict.Set("cache_isolation_ms", std::string("60000"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromReadsZeroIsolationWindow)
{
    /* Zero is legal: it keeps the immediate recycling. */
    Dict dict = MakeDict();
    dict.Set("cache_isolation_ms", std::int64_t{0});
    auto res = CacheConfig::From(dict);
    ASSERT_TRUE(res.HasValue());
    EXPECT_EQ(res.Value().isolationMs, std::int64_t{0});
}

TEST(CacheConfigTest, FromRejectsBadPrefetchWindowRatio)
{
    /* Below zero and past one are refused. */
    Dict dict = MakeDict();
    dict.Set("cache_prefetch_window_ratio", -0.1);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("cache_prefetch_window_ratio", 1.5);
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    /* A value of the wrong type is refused. */
    dict.Set("cache_prefetch_window_ratio", std::string("0.25"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

TEST(CacheConfigTest, FromReadsThePrefetchWindowRatioEndpoints)
{
    /* Both endpoints are legal: zero disables prefetch, one leaves the
     * pool itself as the only ceiling. */
    Dict dict = MakeDict();
    dict.Set("cache_prefetch_window_ratio", 0.0);
    auto off = CacheConfig::From(dict);
    ASSERT_TRUE(off.HasValue());
    EXPECT_DOUBLE_EQ(off.Value().prefetchWindowRatio, 0.0);
    dict.Set("cache_prefetch_window_ratio", 1.0);
    auto full = CacheConfig::From(dict);
    ASSERT_TRUE(full.HasValue());
    EXPECT_DOUBLE_EQ(full.Value().prefetchWindowRatio, 1.0);
}

TEST(CacheConfigTest, FromReadsZeroLoadExclusiveBufferNumber)
{
    /* Zero is legal: it keeps every claimable slot open to every path. */
    Dict dict = MakeDict();
    dict.Set("cache_load_exclusive_buffer_number", std::int64_t{0});
    auto res = CacheConfig::From(dict);
    ASSERT_TRUE(res.HasValue());
    EXPECT_EQ(res.Value().loadExclusiveNum, std::size_t{0});
}

TEST(CacheConfigTest, FromRejectsBadLoadExclusiveBufferNumber)
{
    /* A negative or mistyped value is refused. */
    Dict dict = MakeDict();
    dict.Set("cache_load_exclusive_buffer_number", std::int64_t{-1});
    ASSERT_FALSE(CacheConfig::From(dict).HasValue());
    dict.Set("cache_load_exclusive_buffer_number", std::string("1024"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

/*== Assembler-injected lower-tier wiring ==*/

/** A minimal live Store: the lower-tier extraction needs a real Store
 *  pointer to carry, not just the type name. */
class NullStore final : public Store {
public:
public:
    Status Setup(const Dict&) override { return Status::Unsupported(); }
    std::pair<std::vector<std::uint8_t>, bool> Lookup(const std::vector<BlockId>&) override
    {
        return {};
    }
    std::pair<std::int64_t, bool> LookupOnPrefix(const std::vector<BlockId>&) override
    {
        return {-1, false};
    }
    std::pair<std::int64_t, bool> LookupOnReverse(const std::vector<BlockId>&) override
    {
        return {-1, false};
    }
    Status PrepareLoad(const std::vector<BlockId>&) override { return Status::Unsupported(); }
    void FinishLoad(const std::vector<BlockId>&, bool) override {}
    Expected<std::vector<std::uint8_t>> PrepareDump(const std::vector<BlockId>&) override
    {
        return Status::Unsupported();
    }
    void FinishDump(const std::vector<BlockId>&, bool) override {}
    Status Load(std::size_t, JobDescriptor) override { return Status::Unsupported(); }
    Status Dump(std::size_t, JobDescriptor) override { return Status::Unsupported(); }
    std::vector<std::pair<std::size_t, bool>> GetFinished() override { return {}; }
    Status Wait(std::size_t) override { return Status::Unsupported(); }
};

TEST(CacheConfigTest, FromCarriesTheWiredLowerStore)
{
    NullStore store;
    Dict dict = MakeDict();
    Store* wired = &store; /* The assembler stores a Store*, never the derived pointer. */
    dict.Set("__ucm_lower_store__", wired);
    auto res = CacheConfig::From(dict);
    ASSERT_TRUE(res.HasValue());
    EXPECT_EQ(res.Value().lowerStore, wired);
}

TEST(CacheConfigTest, FromLeavesLowerStoreNullWhenNotWired)
{
    /* Absent wiring: nothing carried. */
    auto res = CacheConfig::From(MakeDict());
    ASSERT_TRUE(res.HasValue());
    EXPECT_EQ(res.Value().lowerStore, nullptr);
}

TEST(CacheConfigTest, FromRejectsAnIllTypedLowerStore)
{
    Dict dict = MakeDict();
    dict.Set("__ucm_lower_store__", std::string("not a store"));
    auto res = CacheConfig::From(dict);
    ASSERT_FALSE(res.HasValue());
    EXPECT_EQ(res.Error(), Status::InvalidParam());
}

}  // namespace
}  // namespace UC::Store
