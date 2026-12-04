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

#include <cmath>
#include <cstddef>
#include <cstdint>

/** 执行操作类型；枚举值即指标分桶下标（kOpNames 与各 ByOp 数组的下标） */
enum class OpType { QUERY, STORE, LOAD, DELETE };

constexpr std::size_t kOpTypeCount = 4;

const char *const kOpNames[kOpTypeCount] = {"exist", "put", "get", "delete"};

// 日志与 exporter 共用的分位点集（任务级 submit→completion 口径）
constexpr double kLatencyQuantiles[] = {0.5, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999};
constexpr std::size_t kLatencyQuantileCount =
    sizeof(kLatencyQuantiles) / sizeof(kLatencyQuantiles[0]);
const char *const kLatencyQuantileLabels[kLatencyQuantileCount] = {
    "P50", "P90", "P95", "P99", "P99.9", "P99.99", "P99.999"};

// 全程时延直方图（对数分桶，µs 样本）：桶 b 覆盖 [2^(b/4), 2^((b+1)/4)) µs，128 桶覆盖
// [1µs, 2^32µs)，粒度约 1.19x。供全程精确分位与 Prometheus histogram（多实例 sum 后仍可估分位）
constexpr std::size_t kLatencyBucketsPerOctave = 4;
constexpr std::size_t kLatencyBucketCount = 128;

inline std::size_t LatencyBucketIndex(std::uint32_t us)
{
    if (us <= 1) { return 0; }
    const std::size_t idx = static_cast<std::size_t>(static_cast<double>(kLatencyBucketsPerOctave) *
                                                     std::log2(static_cast<double>(us)));
    return idx < kLatencyBucketCount ? idx : kLatencyBucketCount - 1;
}

/** 桶 b 上界（µs） */
inline double LatencyBucketUpperBoundUs(std::size_t b)
{
    return std::exp2(static_cast<double>(b + 1) / static_cast<double>(kLatencyBucketsPerOctave));
}

/** 全程时延直方图（自创建起单调累计；写侧在采集器锁内，读侧锁内拷贝聚合） */
struct LatencyHistogram {
    std::uint64_t byOp[kOpTypeCount][kLatencyBucketCount] = {};

    void Add(std::size_t op, std::uint32_t us) { ++byOp[op][LatencyBucketIndex(us)]; }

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

    /** nearest-rank 分位估计（桶内线性插值），返回 µs；空直方图返回 0 */
    double QuantileUs(std::size_t op, double quantile) const
    {
        const std::uint64_t count = SampleCount(op);
        if (count == 0) { return 0.0; }
        std::uint64_t rank =
            static_cast<std::uint64_t>(std::ceil(quantile * static_cast<double>(count)));
        if (rank == 0) { rank = 1; }
        std::uint64_t seen = 0;
        for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
            const std::uint64_t cnt = byOp[op][b];
            if (cnt == 0) { continue; }
            if (seen + cnt >= rank) {
                const double lo = std::exp2(static_cast<double>(b) /
                                            static_cast<double>(kLatencyBucketsPerOctave));
                const double hi = LatencyBucketUpperBoundUs(b);
                const double inBucket = static_cast<double>(rank - seen);
                return lo + (inBucket / static_cast<double>(cnt)) * (hi - lo);
            }
            seen += cnt;
        }
        return LatencyBucketUpperBoundUs(kLatencyBucketCount - 1);  // 不可达兜底
    }
};

/** 累计指标（自创建起单调递增）：全局标量 + 分接口桶 */
struct MetricsTotals {
    std::uint64_t ops = 0;        // key 级操作总数，全量口径（含未命中与失败）
    std::uint64_t errors = 0;     // 提交/等待失败与 entry 级非 NOT_FOUND 错误
    std::uint64_t notFound = 0;   // NOT_FOUND 观察（流量注入的正常观察结果，非工具失败）
    std::uint64_t bytes = 0;      // 写入+读取 value 流量（成功 entry 口径；查询/删除无载荷）
    std::uint64_t tasks = 0;      // 完成等待的任务数（TTFT 样本数）
    std::uint64_t latencyNs = 0;  // 任务提交→完成时延累计
    std::uint64_t opsByOp[kOpTypeCount] = {};
    std::uint64_t bytesByOp[kOpTypeCount] = {};
    std::uint64_t latencyNsByOp[kOpTypeCount] = {};
    std::uint64_t tasksByOp[kOpTypeCount] = {};

    MetricsTotals &operator+=(const MetricsTotals &other)
    {
        ops += other.ops;
        errors += other.errors;
        notFound += other.notFound;
        bytes += other.bytes;
        tasks += other.tasks;
        latencyNs += other.latencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] += other.opsByOp[i];
            bytesByOp[i] += other.bytesByOp[i];
            latencyNsByOp[i] += other.latencyNsByOp[i];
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
        latencyNs -= other.latencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] -= other.opsByOp[i];
            bytesByOp[i] -= other.bytesByOp[i];
            latencyNsByOp[i] -= other.latencyNsByOp[i];
            tasksByOp[i] -= other.tasksByOp[i];
        }
        return *this;
    }
};
