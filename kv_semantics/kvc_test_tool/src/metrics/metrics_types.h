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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

/** 执行操作类型；枚举值即指标分桶下标（kOpNames 与各 ByOp 数组的下标） */
enum class OpType { QUERY, STORE, LOAD, DELETE };

constexpr std::size_t kOpTypeCount = 4;

const char *const kOpNames[kOpTypeCount] = {"exist", "put", "get", "delete"};

enum class LatencyStage { E2E, SUBMIT, WAIT };
constexpr std::size_t kLatencyStageCount = 3;
const char *const kLatencyStageNames[kLatencyStageCount] = {"e2e", "submit", "wait"};
constexpr std::int64_t kSnapshotWindowNs = 1000000000;

// 日志与 exporter 共用的分位点集
constexpr double kLatencyQuantiles[] = {0.5, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999, 1.0};
constexpr std::size_t kLatencyQuantileCount =
    sizeof(kLatencyQuantiles) / sizeof(kLatencyQuantiles[0]);
const char *const kLatencyQuantileLabels[kLatencyQuantileCount] = {
    "P50", "P90", "P95", "P99", "P99.9", "P99.99", "P99.999", "max"};

inline std::uint64_t LatencyQuantileRank(std::uint64_t count, double quantile)
{
    // 固定分位点最多五位小数，整数计算避免临界排名的浮点舍入误差。
    constexpr std::uint64_t scale = 100000;
    const auto numerator = static_cast<std::uint64_t>(std::llround(quantile * scale));
    return count / scale * numerator + (count % scale * numerator + scale - 1) / scale;
}

// 纳秒对数分桶。保留原 128 个微秒以上边界，向下扩展 40 桶并单独统计溢出样本。
constexpr std::size_t kLatencyBucketsPerOctave = 4;
constexpr std::size_t kLatencySubUsBuckets = 40;
constexpr std::size_t kLatencyFiniteBucketCount = 128 + kLatencySubUsBuckets;
constexpr std::size_t kLatencyBucketCount = kLatencyFiniteBucketCount + 1;

inline const std::array<double, kLatencyFiniteBucketCount> &LatencyBucketBoundsNs()
{
    static const auto bounds = [] {
        std::array<double, kLatencyFiniteBucketCount> result{};
        for (std::size_t b = 0; b < result.size(); ++b) {
            result[b] = 1000.0 * std::exp2((static_cast<double>(b + 1) - kLatencySubUsBuckets) /
                                           kLatencyBucketsPerOctave);
        }
        return result;
    }();
    return bounds;
}

inline std::size_t LatencyBucketIndex(std::uint64_t ns)
{
    const auto &bounds = LatencyBucketBoundsNs();
    return static_cast<std::size_t>(
        std::lower_bound(bounds.begin(), bounds.end(), static_cast<double>(ns)) - bounds.begin());
}

/** 全程时延直方图快照（每桶累计样本权重，最后一桶为 +Inf） */
struct LatencyHistogram {
    std::uint64_t byOp[kOpTypeCount][kLatencyBucketCount] = {};

    std::uint64_t SampleCount(std::size_t op) const
    {
        std::uint64_t count = 0;
        for (std::size_t b = 0; b < kLatencyBucketCount; ++b) { count += byOp[op][b]; }
        return count;
    }

    LatencyHistogram &operator+=(const LatencyHistogram &other)
    {
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
                byOp[i][b] += other.byOp[i][b];
            }
        }
        return *this;
    }

    /** nearest-rank 分位估计（桶内线性插值），返回 ns；空直方图返回 0 */
    double QuantileNs(std::size_t op, double quantile) const
    {
        const std::uint64_t count = SampleCount(op);
        if (count == 0) { return 0.0; }
        std::uint64_t rank = LatencyQuantileRank(count, quantile);
        if (rank == 0) { rank = 1; }
        std::uint64_t seen = 0;
        const auto &bounds = LatencyBucketBoundsNs();
        for (std::size_t b = 0; b < kLatencyFiniteBucketCount; ++b) {
            const std::uint64_t cnt = byOp[op][b];
            if (cnt == 0) { continue; }
            if (seen + cnt >= rank) {
                const double lo = b == 0 ? 0.0 : bounds[b - 1];
                const double hi = bounds[b];
                const double inBucket = static_cast<double>(rank - seen);
                return lo + (inBucket / static_cast<double>(cnt)) * (hi - lo);
            }
            seen += cnt;
        }
        return bounds.back();  // +Inf 桶只能估计有限桶的最高边界
    }
};

struct LatencySample {
    std::uint64_t ns;
    std::uint64_t ioCount;
};

struct LatencySnapshot {
    std::uint64_t batchCountByOp[kOpTypeCount] = {};
    std::uint64_t ioCountByOp[kOpTypeCount] = {};
    double weightedSumNsByOp[kOpTypeCount] = {};
    double batchSumNsByOp[kOpTypeCount] = {};
    std::uint64_t maxNsByOp[kOpTypeCount] = {};
    std::vector<LatencySample> samples[kOpTypeCount];
    LatencyHistogram histogram;
    LatencyHistogram batchHistogram;
};

/** 累计指标（自创建起单调递增）：全局标量 + 分接口桶 */
struct MetricsTotals {
    std::uint64_t ops = 0;             // key 级操作总数，全量口径（含未命中与失败）
    std::uint64_t errors = 0;          // 提交/等待失败与 entry 级非 NOT_FOUND 错误
    std::uint64_t notFound = 0;        // NOT_FOUND 观察（流量注入的正常观察结果，非工具失败）
    std::uint64_t bytes = 0;           // 写入+读取 value 流量（成功 entry 口径；查询/删除无载荷）
    std::uint64_t tasks = 0;           // 完成等待的 batch 数
    std::uint64_t latencyIoCount = 0;  // 已取得任务结果的延迟样本 key 数
    double weightedLatencyNs = 0;      // sum(batch 时延 × key 数)
    std::uint64_t opsByOp[kOpTypeCount] = {};
    std::uint64_t bytesByOp[kOpTypeCount] = {};
    double weightedLatencyNsByOp[kOpTypeCount] = {};
    std::uint64_t latencyIoCountByOp[kOpTypeCount] = {};
    std::uint64_t tasksByOp[kOpTypeCount] = {};

    MetricsTotals &operator+=(const MetricsTotals &other)
    {
        ops += other.ops;
        errors += other.errors;
        notFound += other.notFound;
        bytes += other.bytes;
        tasks += other.tasks;
        latencyIoCount += other.latencyIoCount;
        weightedLatencyNs += other.weightedLatencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] += other.opsByOp[i];
            bytesByOp[i] += other.bytesByOp[i];
            weightedLatencyNsByOp[i] += other.weightedLatencyNsByOp[i];
            latencyIoCountByOp[i] += other.latencyIoCountByOp[i];
            tasksByOp[i] += other.tasksByOp[i];
        }
        return *this;
    }

    /** 逐字段差（两次快照的窗口增量）；计数单调保证无符号差不回绕 */
    MetricsTotals &operator-=(const MetricsTotals &other)
    {
        ops -= other.ops;
        errors -= other.errors;
        notFound -= other.notFound;
        bytes -= other.bytes;
        tasks -= other.tasks;
        latencyIoCount -= other.latencyIoCount;
        weightedLatencyNs -= other.weightedLatencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] -= other.opsByOp[i];
            bytesByOp[i] -= other.bytesByOp[i];
            weightedLatencyNsByOp[i] -= other.weightedLatencyNsByOp[i];
            latencyIoCountByOp[i] -= other.latencyIoCountByOp[i];
            tasksByOp[i] -= other.tasksByOp[i];
        }
        return *this;
    }
};

struct WindowMetrics {
    MetricsTotals totals;
    LatencySnapshot latencies[kLatencyStageCount];
};
