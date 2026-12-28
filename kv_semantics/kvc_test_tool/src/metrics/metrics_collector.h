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
#include <cstdint>
#include <mutex>
#include <vector>
#include "metrics/metrics_types.h"

/** 单执行器的指标采集器：任务埋点与快照导出；计数为原子量，采集与采样线程并发安全 */
class MetricsCollector {
public:
    MetricsCollector();
    void StartWindows(std::int64_t startNs, std::int64_t periodNs);
    void BeginApiReturn();
    void SelectWindow(std::int64_t completedNs);
    void EndApiReturn();
    std::uint64_t ReturnSequence() const;
    bool AppendWindow(std::uint64_t window, WindowMetrics &out);
    void RecordStageLatency(OpType op, LatencyStage stage, std::int64_t latencyNs,
                            std::size_t entryCount);

    /** entryCount 为全量口径（含未命中与失败）；bytes 仅成功 entry；taskCompleted=true 时 latencyNs
     * 计入样本 */
    void RecordTask(OpType op, std::size_t entryCount, std::uint64_t bytes, bool taskCompleted,
                    std::int64_t latencyNs);

    void RecordOutcome(std::size_t errors, std::size_t notFound);
    MetricsTotals GetTotals() const;
    void AppendLatencySnapshot(LatencyStage stage, LatencySnapshot &out, bool includeSamples) const;

private:
    // 单 worker 写入、后台线程原子读取；运行中快照近似，结束后累计数据完整。
    class LatencyRecorder {
    public:
        LatencyRecorder();
        void Record(std::size_t op, std::uint64_t ns, std::uint64_t ioCount, std::size_t bucket);
        std::uint64_t BatchCount(std::size_t op) const;
        std::uint64_t IoCount(std::size_t op) const;
        double WeightedSumNs(std::size_t op) const;
        void AppendSnapshot(LatencySnapshot &out, bool includeSamples) const;

    private:
        struct AtomicSample {
            std::atomic<std::uint64_t> ns{0};
            std::atomic<std::uint64_t> ioCount{0};
        };
        std::vector<AtomicSample> samples_[kOpTypeCount];
        std::atomic<std::uint64_t> started_[kOpTypeCount];
        std::atomic<std::uint64_t> count_[kOpTypeCount];
        std::atomic<std::uint64_t> ioCount_[kOpTypeCount];
        std::atomic<double> weightedSumNs_[kOpTypeCount];
        std::atomic<double> batchSumNs_[kOpTypeCount];
        std::atomic<std::uint64_t> maxNs_[kOpTypeCount];
        std::atomic<std::uint64_t> buckets_[kOpTypeCount][kLatencyBucketCount];
        std::atomic<std::uint64_t> batchBuckets_[kOpTypeCount][kLatencyBucketCount];
    };

    struct WindowSlot {
        std::mutex reuseMutex;
        std::uint64_t number{0};
        WindowMetrics data;
    };

    std::int64_t windowPeriodNs_{0};
    std::int64_t nextWindowEndNs_{0};
    std::uint64_t windowNumber_{1};
    WindowSlot windows_[2];
    WindowMetrics *activeWindow_{nullptr};
    std::uint64_t localReturnSequence_{0};
    std::atomic<std::uint64_t> returnSequence_{0};

    std::atomic<std::uint64_t> ops_{0};
    std::atomic<std::uint64_t> errors_{0};
    std::atomic<std::uint64_t> notFound_{0};
    std::atomic<std::uint64_t> bytes_{0};
    // 分接口桶；数组 of atomic 不可拷贝，故用逐成员数组
    std::atomic<std::uint64_t> opsByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> bytesByOp_[kOpTypeCount];
    LatencyRecorder latencies_[kLatencyStageCount];
};
