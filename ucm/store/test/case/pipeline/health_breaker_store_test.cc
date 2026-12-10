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
 */
#include "health_breaker_store.h"
#include <array>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "detail/mock_store.h"
#include "logger/logger.h"
#include "metrics_api.h"

namespace UC::Test {

using PipelineStore::HealthBreakerStore;
using testing::Invoke;
using testing::Return;
using testing::StrictMock;
using UC::Detail::StoreHealthConfig;

TEST(UCHealthBreakerStoreTest, StoreV1ProvidesHealthyDefault)
{
    Detail::MockStore store;
    auto& base = static_cast<StoreV1&>(store);
    EXPECT_TRUE(base.StoreV1::CheckHealth().Success());
}

namespace {

StoreHealthConfig TestConfig()
{
    StoreHealthConfig config;
    config.enabled = true;
    config.healthWindowSize = 5;
    config.failureThreshold = 3;
    config.healthCheckInterval = std::chrono::hours(1);
    config.initialCooldown = std::chrono::milliseconds(0);
    return config;
}

Status SetupBreaker(HealthBreakerStore& breaker, StoreV1* store, const std::string& storeId,
                    const StoreHealthConfig& config)
{
    return breaker.Setup(store, storeId, config);
}

void Trip(HealthBreakerStore& breaker, Detail::MockStore& store)
{
    EXPECT_CALL(store, CheckHealth()).Times(3).WillRepeatedly(Return(Status::Error()));
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    EXPECT_FALSE(breaker.Enabled());
}

size_t CountSubstring(const std::string& value, const std::string& needle)
{
    size_t count = 0;
    for (size_t pos = value.find(needle); pos != std::string::npos;
         pos = value.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

size_t CountThreadsNamed(const std::string& expected)
{
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        std::ifstream comm(entry.path() / "comm");
        std::string name;
        std::getline(comm, name);
        if (name == expected) { ++count; }
    }
    return count;
}

}  // namespace

TEST(UCHealthBreakerStoreTest, RequiresSetupBeforeUse)
{
    HealthBreakerStore breaker;

    EXPECT_EQ(breaker.Start(), Status::InvalidParam());
    EXPECT_EQ(breaker.CheckHealth(), Status::InvalidParam());
}

TEST(UCHealthBreakerStoreTest, SetupValidatesConfig)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    auto config = TestConfig();
    config.healthCheckTimeout = config.healthCheckInterval;

    EXPECT_EQ(SetupBreaker(breaker, &store, "cache-0", config), Status::InvalidParam());
}

TEST(UCHealthBreakerStoreTest, ProbeLoopUsesUcmThreadName)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", TestConfig()).Success());
    const auto before = CountThreadsNamed("ucm_health_mon");

    ASSERT_TRUE(breaker.Start().Success());
    auto count = before;
    for (size_t i = 0; i < 100 && count == before; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        count = CountThreadsNamed("ucm_health_mon");
    }
    breaker.Stop();

    EXPECT_EQ(count, before + 1);
}

TEST(UCHealthBreakerStoreTest, LogsFailedProbeStatus)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "posix-0", TestConfig()).Success());

    testing::internal::CaptureStdout();
    EXPECT_CALL(store, CheckHealth())
        .Times(4)
        .WillRepeatedly(Return(Status::OsApiError("health probe write failed")));
    for (size_t i = 0; i < 4; ++i) { EXPECT_TRUE(breaker.CheckHealth().Failure()); }
    UC::Logger::Flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_EQ(CountSubstring(output, "[PipelineStore] Active store health check(posix-0) failed"),
              3);
    EXPECT_THAT(output, testing::HasSubstr("health probe write failed"));
}

TEST(UCHealthBreakerStoreTest, TripsEarlyAndRecoversAfterFullSuccessWindow)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", TestConfig()).Success());

    Trip(breaker, store);
    EXPECT_EQ(breaker.FailureCount(), 0);
    EXPECT_EQ(breaker.SampleCount(), 0);

    EXPECT_CALL(store, CheckHealth()).Times(5).WillRepeatedly(Return(Status::OK()));
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(breaker.CheckHealth().Success());
        EXPECT_FALSE(breaker.Enabled());
    }
    EXPECT_TRUE(breaker.CheckHealth().Success());
    EXPECT_TRUE(breaker.Enabled());
    EXPECT_EQ(breaker.FailureCount(), 0);
    EXPECT_EQ(breaker.SampleCount(), 5);
}

TEST(UCHealthBreakerStoreTest, LogsCauseAndCooldownOnEveryStateTransition)
{
    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.healthWindowSize = 3;
    config.failureThreshold = 2;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", config).Success());

    testing::internal::CaptureStdout();
    EXPECT_CALL(store, CheckHealth())
        .WillOnce(Return(Status::Error()))
        .WillOnce(Return(Status::Error()))
        .WillRepeatedly(Return(Status::OK()));
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    EXPECT_TRUE(breaker.CheckHealth().Success());
    EXPECT_TRUE(breaker.CheckHealth().Success());
    EXPECT_TRUE(breaker.CheckHealth().Success());
    UC::Logger::Flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_THAT(output, testing::HasSubstr("transitioned to UNHEALTHY"));
    EXPECT_THAT(output, testing::HasSubstr("source=active_probe"));
    EXPECT_THAT(output, testing::HasSubstr("window_size=3, failures=2, failure_threshold=2, "
                                           "results=[fail,fail]"));
    EXPECT_THAT(output, testing::HasSubstr("transitioned to HEALTHY"));
    EXPECT_THAT(output, testing::HasSubstr("cooldown_ms=0"));
}

TEST(UCHealthBreakerStoreTest, SlidingWindowEvictsOldFailure)
{
    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.failureThreshold = 5;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", config).Success());

    EXPECT_CALL(store, CheckHealth())
        .WillOnce(Return(Status::Error()))
        .WillRepeatedly(Return(Status::OK()));
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    for (size_t i = 0; i < 5; ++i) { EXPECT_TRUE(breaker.CheckHealth().Success()); }

    EXPECT_EQ(breaker.FailureCount(), 0);
    EXPECT_EQ(breaker.SampleCount(), 5);
    EXPECT_TRUE(breaker.Enabled());
}

TEST(UCHealthBreakerStoreTest, RecordsMooncakeProbeResultsAndEffectiveBreakerState)
{
    UC::Metrics::SetUp();
    UC::Metrics::CreateStats("mooncake_healthy_count_total", "counter");
    UC::Metrics::CreateStats("mooncake_unhealthy_count_total", "counter");
    UC::Metrics::CreateStats("mooncake_store_health", "gauge");
    UC::Metrics::GetAllStatsAndClear();

    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.healthWindowSize = 1;
    config.failureThreshold = 1;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "pipeline/0:MooncakeStore", config).Success());

    EXPECT_CALL(store, CheckHealth())
        .WillOnce(Return(Status::Error()))
        .WillOnce(Return(Status::OK()));
    EXPECT_TRUE(breaker.CheckHealth().Failure());
    auto failedStats = UC::Metrics::GetAllStatsAndClear();
    auto& failedCounters = std::get<0>(failedStats);
    auto& failedGauges = std::get<1>(failedStats);
    EXPECT_EQ(failedCounters.at("mooncake_unhealthy_count_total"), 1);
    EXPECT_EQ(failedCounters.count("mooncake_healthy_count_total"), 0);
    ASSERT_EQ(failedGauges.count("mooncake_store_health"), 1);
    EXPECT_EQ(failedGauges.at("mooncake_store_health"), 0);

    EXPECT_TRUE(breaker.CheckHealth().Success());
    auto healthyStats = UC::Metrics::GetAllStatsAndClear();
    auto& healthyCounters = std::get<0>(healthyStats);
    auto& healthyGauges = std::get<1>(healthyStats);
    EXPECT_EQ(healthyCounters.at("mooncake_healthy_count_total"), 1);
    EXPECT_EQ(healthyCounters.count("mooncake_unhealthy_count_total"), 0);
    EXPECT_EQ(healthyGauges.at("mooncake_store_health"), 1);
}

TEST(UCHealthBreakerStoreTest, AppliesTimeoutBeforeStart)
{
    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.healthCheckTimeout = std::chrono::milliseconds(10);
    config.healthWindowSize = 1;
    config.failureThreshold = 1;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", config).Success());

    EXPECT_CALL(store, CheckHealth()).Times(4).WillRepeatedly(Invoke([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return Status::OK();
    }));

    for (size_t i = 0; i < 4; ++i) { EXPECT_EQ(breaker.CheckHealth(), Status::Timeout()); }
    EXPECT_FALSE(breaker.Enabled());
}

TEST(UCHealthBreakerStoreTest, TimesOutSlowStoreCheck)
{
    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.healthCheckTimeout = std::chrono::milliseconds(10);
    config.healthWindowSize = 1;
    config.failureThreshold = 1;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", config).Success());

    EXPECT_CALL(store, CheckHealth()).WillOnce(Invoke([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return Status::OK();
    }));
    ASSERT_TRUE(breaker.Start().Success());

    EXPECT_EQ(breaker.CheckHealth(), Status::Timeout());
    EXPECT_FALSE(breaker.Enabled());
    breaker.Stop();
}

TEST(UCHealthBreakerStoreTest, ProbeIntervalIncludesHealthCheckTime)
{
    StrictMock<Detail::MockStore> store;
    auto config = TestConfig();
    config.healthCheckInterval = std::chrono::milliseconds(100);
    config.healthCheckTimeout = std::chrono::milliseconds(90);
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", config).Success());
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::chrono::steady_clock::time_point> starts;

    EXPECT_CALL(store, CheckHealth()).WillRepeatedly(Invoke([&] {
        {
            std::lock_guard<std::mutex> lock{mutex};
            starts.push_back(std::chrono::steady_clock::now());
        }
        cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        return Status::OK();
    }));
    ASSERT_TRUE(breaker.Start().Success());
    {
        std::unique_lock<std::mutex> lock{mutex};
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(1), [&] { return starts.size() >= 3; }));
    }
    breaker.Stop();

    ASSERT_GE(starts.size(), 3);
    EXPECT_LT(starts[2] - starts[0], std::chrono::milliseconds(300));
}

TEST(UCHealthBreakerStoreTest, UnhealthyOperationMatrix)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "posix-0", TestConfig()).Success());
    Trip(breaker, store);

    std::array<UC::Detail::BlockId, 2> blocks{};
    auto lookup = breaker.Lookup(blocks.data(), blocks.size());
    ASSERT_TRUE(lookup);
    EXPECT_EQ(lookup.Value(), (std::vector<uint8_t>{0, 0}));

    auto prefix = breaker.LookupOnPrefix(blocks.data(), blocks.size());
    ASSERT_TRUE(prefix);
    EXPECT_EQ(prefix.Value(), -1);

    auto Reverse = breaker.LookupOnReverse(blocks.data(), blocks.size());
    ASSERT_TRUE(Reverse);
    EXPECT_EQ(Reverse.Value(), -1);

    breaker.Prefetch(blocks.data(), blocks.size());

    EXPECT_EQ(breaker.Load({}).Error(), Status::StoreUnhealthy());
    EXPECT_EQ(breaker.LoadOnToken({}, {}).Error(), Status::StoreUnhealthy());
    EXPECT_EQ(breaker.Dump({}).Error(), Status::StoreUnhealthy());

    EXPECT_CALL(store, Check(17)).WillOnce(Return(true));
    EXPECT_TRUE(breaker.Check(17).Value());
    EXPECT_CALL(store, Wait(18)).WillOnce(Return(Status::OK()));
    EXPECT_TRUE(breaker.Wait(18).Success());
}

TEST(UCHealthBreakerStoreTest, HealthyOperationsPassThroughWithoutChangingWindow)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "cache-0", TestConfig()).Success());
    std::array<UC::Detail::BlockId, 1> blocks{};

    EXPECT_CALL(store, Lookup(blocks.data(), blocks.size()))
        .WillOnce(Return(std::vector<uint8_t>{1}));
    EXPECT_EQ(breaker.Lookup(blocks.data(), blocks.size()).Value(), std::vector<uint8_t>{1});
    EXPECT_CALL(store, LookupOnPrefix(blocks.data(), blocks.size())).WillOnce(Return(0));
    EXPECT_EQ(breaker.LookupOnPrefix(blocks.data(), blocks.size()).Value(), 0);
    EXPECT_CALL(store, LookupOnReverse(blocks.data(), blocks.size())).WillOnce(Return(0));
    EXPECT_EQ(breaker.LookupOnReverse(blocks.data(), blocks.size()).Value(), 0);
    EXPECT_CALL(store, Prefetch(blocks.data(), blocks.size()));
    breaker.Prefetch(blocks.data(), blocks.size());
    EXPECT_CALL(store, Load(testing::_)).WillOnce(Return(21));
    EXPECT_EQ(breaker.Load({}).Value(), 21);
    EXPECT_CALL(store, LoadOnToken(testing::_, testing::_)).WillOnce(Return(23));
    EXPECT_EQ(breaker.LoadOnToken({}, {}).Value(), 23);
    EXPECT_CALL(store, Dump(testing::_)).WillOnce(Return(22));
    EXPECT_EQ(breaker.Dump({}).Value(), 22);
    EXPECT_TRUE(breaker.Enabled());
    EXPECT_EQ(breaker.SampleCount(), 0);
    EXPECT_EQ(breaker.FailureCount(), 0);
}

TEST(UCHealthBreakerStoreTest, LookupFailuresTripPassively)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "posix-0", TestConfig()).Success());
    std::array<UC::Detail::BlockId, 1> blocks{};

    EXPECT_CALL(store, Lookup(blocks.data(), blocks.size())).WillOnce(Return(Status::NotFound()));
    EXPECT_EQ(breaker.Lookup(blocks.data(), blocks.size()).Error(), Status::NotFound());
    EXPECT_CALL(store, LookupOnPrefix(blocks.data(), blocks.size()))
        .WillOnce(Return(Status::Timeout()));
    EXPECT_EQ(breaker.LookupOnPrefix(blocks.data(), blocks.size()).Error(), Status::Timeout());
    EXPECT_TRUE(breaker.Enabled());

    EXPECT_CALL(store, LookupOnReverse(blocks.data(), blocks.size()))
        .WillOnce(Return(Status::OsApiError()));
    EXPECT_EQ(breaker.LookupOnReverse(blocks.data(), blocks.size()).Error(), Status::OsApiError());
    EXPECT_FALSE(breaker.Enabled());
}

TEST(UCHealthBreakerStoreTest, ExternalUnhealthyBlocksOperationsWithoutMutatingLocalHealth)
{
    StrictMock<Detail::MockStore> store;
    HealthBreakerStore breaker;
    ASSERT_TRUE(SetupBreaker(breaker, &store, "pipeline/1:MooncakeStore", TestConfig()).Success());
    std::array<UC::Detail::BlockId, 2> blocks{};

    breaker.SetExternallyUnhealthy(true);
    EXPECT_TRUE(breaker.IsLocallyHealthy());
    EXPECT_FALSE(breaker.Enabled());

    auto lookup = breaker.Lookup(blocks.data(), blocks.size());
    ASSERT_TRUE(lookup);
    EXPECT_EQ(lookup.Value(), (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(breaker.LookupOnPrefix(blocks.data(), blocks.size()).Value(), -1);
    EXPECT_EQ(breaker.LookupOnReverse(blocks.data(), blocks.size()).Value(), -1);
    breaker.Prefetch(blocks.data(), blocks.size());
    EXPECT_EQ(breaker.Load({}).Error(), Status::StoreUnhealthy());
    EXPECT_EQ(breaker.Dump({}).Error(), Status::StoreUnhealthy());

    EXPECT_CALL(store, Check(17)).WillOnce(Return(true));
    EXPECT_TRUE(breaker.Check(17).Value());
    EXPECT_CALL(store, Wait(18)).WillOnce(Return(Status::OK()));
    EXPECT_TRUE(breaker.Wait(18).Success());

    breaker.SetExternallyUnhealthy(false);
    EXPECT_TRUE(breaker.IsLocallyHealthy());
    EXPECT_TRUE(breaker.Enabled());
    EXPECT_CALL(store, LookupOnPrefix(blocks.data(), blocks.size())).WillOnce(Return(1));
    EXPECT_EQ(breaker.LookupOnPrefix(blocks.data(), blocks.size()).Value(), 1);

    // Clearing external override must not re-enable a locally tripped breaker.
    Trip(breaker, store);
    breaker.SetExternallyUnhealthy(true);
    breaker.SetExternallyUnhealthy(false);
    EXPECT_FALSE(breaker.IsLocallyHealthy());
    EXPECT_FALSE(breaker.Enabled());
}

TEST(UCHealthBreakerStoreTest, StoreHealthConfigDefaults)
{
    StoreHealthConfig config;
    EXPECT_TRUE(config.enabled);
    EXPECT_EQ(config.healthCheckInterval, std::chrono::seconds(10));
    EXPECT_EQ(config.healthCheckTimeout, std::chrono::seconds(3));
}

}  // namespace UC::Test
