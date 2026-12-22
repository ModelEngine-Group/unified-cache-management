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
#pragma once

#include <atomic>
#include <cstddef>
#include "cache_buffer.h"
#include "dump_queue.h"
#include "global_config.h"
#include "load_queue.h"
#include "metrics_api.h"
#include "template/task_wrapper.h"
#include "time/now_time.h"
#include "trans_task.h"

namespace UC::Cache2 {

// Tracks the combined worker-partition capacity of all active Cache2 stores in
// this process (e.g. FA + WA) so the process-scoped gauge stays additive and
// matches cache_dump_bytes_total.
class RankCapacityRegistration {
    size_t bytes_{0};

    static std::atomic<size_t>& ActiveTotalBytes() noexcept
    {
        static std::atomic<size_t> total{0};
        return total;
    }

public:
    RankCapacityRegistration() = default;
    ~RankCapacityRegistration() { Reset(); }
    RankCapacityRegistration(const RankCapacityRegistration&) = delete;
    RankCapacityRegistration& operator=(const RankCapacityRegistration&) = delete;

    size_t Register(size_t bytes) noexcept
    {
        auto& total = ActiveTotalBytes();
        if (bytes == bytes_) { return total.load(std::memory_order_relaxed); }
        if (bytes_ > 0) { total.fetch_sub(bytes_, std::memory_order_relaxed); }
        bytes_ = bytes;
        if (bytes_ > 0) { return total.fetch_add(bytes_, std::memory_order_relaxed) + bytes_; }
        return total.load(std::memory_order_relaxed);
    }

    void Reset() noexcept
    {
        if (bytes_ == 0) { return; }
        ActiveTotalBytes().fetch_sub(bytes_, std::memory_order_relaxed);
        bytes_ = 0;
    }

    size_t Bytes() const noexcept { return bytes_; }
    static size_t ProcessTotalBytes() noexcept
    {
        return ActiveTotalBytes().load(std::memory_order_relaxed);
    }
};

template <typename LoadQT = LoadQ<>, typename DumpQT = DumpQ<>, typename BufferT = Buffer>
class TransManager : public Detail::TaskWrapper<Task, Detail::TaskHandle> {
    size_t shardSize_{0};
    // Declared before queues so worker threads join before capacity is released.
    RankCapacityRegistration rankCapacity_;
    LoadQT loadQ_;
    DumpQT dumpQ_;

public:
    Status Setup(const Config& config, BufferT* buffer)
    {
        timeoutMs_ = config.timeoutMs;
        shardSize_ = config.shardSize;
        auto s = loadQ_.Setup(config, &failureSet_, buffer);
        if (s.Failure()) [[unlikely]] { return s; }
        s = dumpQ_.Setup(config, &failureSet_, buffer);
        if (s.Failure()) [[unlikely]] { return s; }
        const auto rankCapacityBytes = buffer != nullptr ? buffer->RankCapacityBytes() : size_t{0};
        if (rankCapacityBytes > 0) {
            const auto totalCapacityBytes = rankCapacity_.Register(rankCapacityBytes);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_store_capacity_bytes"),
                                 static_cast<double>(totalCapacityBytes));
        } else {
            rankCapacity_.Reset();
        }
        return Status::OK();
    }

protected:
    Status FailureStatus(const TaskPtr& task) const override { return task->FailureStatus(); }
    void Dispatch(TaskPtr t, WaiterPtr w) override
    {
        const auto isLoad =
            t->type == Task::Type::LOAD || t->type == Task::Type::LOAD_ON_TOKEN;
        const auto shards = t->desc.size();
        const auto bytes = shardSize_ * shards;
        const auto hasRankCapacity = rankCapacity_.Bytes() > 0;
        w->SetEpilog([t, isLoad, shards, bytes, hasRankCapacity, tp = w->startTp] {
            auto cost = NowTime::Now() - tp;
            auto costMs = cost * 1e3;
            auto bwGbps = cost > 0 ? static_cast<double>(bytes) / cost / 1e9 : 0.0;
            if (isLoad) {
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_duration_ms"), costMs);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_bandwidth_gbps"), bwGbps);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_bytes_total"),
                                     static_cast<double>(bytes));
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_task_total_backend_wait_ms"),
                                     t->totalBackendWaitMs);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_task_total_ready_wait_ms"),
                                     t->totalReadyWaitMs);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_task_total_h2d_submit_ms"),
                                     t->totalH2dSubmitMs);
            } else {
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_duration_ms"), costMs);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_bandwidth_gbps"), bwGbps);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_shards_total"),
                                     static_cast<double>(shards));
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_bytes_total"),
                                     static_cast<double>(bytes));
            }
            if (hasRankCapacity) {
                // Refresh on completion because GetAllStatsAndClear() clears gauges.
                const auto totalCapacityBytes = RankCapacityRegistration::ProcessTotalBytes();
                if (totalCapacityBytes > 0) {
                    Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_store_capacity_bytes"),
                                         static_cast<double>(totalCapacityBytes));
                }
            }
        });
        if (isLoad) {
            loadQ_.Submit(t, w);
        } else {
            dumpQ_.Submit(t, w);
        }
    }
};

}  // namespace UC::Cache2
