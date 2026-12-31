// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <map>
#include "kv_metrics/metrics.h"
#include "runtime_test.h"

namespace {

class Counts final : public kv::metrics::KvMetricsBackend {
public:
    void UpdateStats(kv::metrics::CachedMetric& metric, double value) noexcept override
    {
        std::lock_guard<std::mutex> lock(guard);
        values[metric.Name()] += value;
    }
    void UpdateStats(const kv::metrics::MetricUpdate* updates, std::size_t n) noexcept override
    {
        for (std::size_t i = 0; i < n; ++i) { UpdateStats(*updates[i].metric, updates[i].value); }
    }
    std::mutex guard;
    std::map<std::string, double> values;
};

}  // namespace

int main()
{
    auto backend = std::make_shared<Counts>();
    REQUIRE(kv::metrics::InstallBackend(backend));
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(test::Config()).ok());
    kv::TaskId id{};
    REQUIRE(sdk->QueryAsync("ns", {kv::CacheKey{}, kv::CacheKey{}}, id).ok());
    test::Wait(*sdk, id);
    kv::TaskResult result;
    REQUIRE(sdk->Wait(id, 1000, result).code == kv::StatusCode::TASK_NOT_FOUND);
    REQUIRE(sdk->QueryAsync("ns", {}, id).code == kv::StatusCode::INVALID_ARGUMENT);
    REQUIRE(sdk->Shutdown().ok());
    kv::metrics::Shutdown();
    const auto& v = backend->values;
    REQUIRE(v.at("kv_client_query_requests_total") == 2);
    REQUIRE(v.at("kv_client_query_entries_total") == 2);
    REQUIRE(v.at("kv_client_query_errors_total") == 1);
    REQUIRE(v.at("kv_client_wait_requests_total") == 2);
    REQUIRE(v.at("kv_client_wait_errors_total") == 1);
    REQUIRE(v.at("kv_client_task_enqueue_duration_seconds") >= 0);
}
