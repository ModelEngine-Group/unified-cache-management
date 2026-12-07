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
    MetricsCollector();  // 分接口 atomic 数组不能就地默认初始化，构造内清零

    /** entryCount 为全量口径（含未命中与失败）；bytes 仅成功 entry；taskCompleted=true 时 latencyNs
     * 计入样本 */
    void RecordTask(OpType op, std::size_t entryCount, std::uint64_t bytes, bool taskCompleted,
                    std::int64_t latencyNs);

    void RecordOutcome(std::size_t errors, std::size_t notFound);
    MetricsTotals GetTotals() const;
    void AppendLatencySamplesUs(
        std::vector<std::uint32_t> (&out)[kOpTypeCount]) const;  // 滚动最近样本
    void AppendHistogram(LatencyHistogram &out) const;           // 全程直方图（自创建累计）

private:
    std::atomic<std::uint64_t> ops_{0};
    std::atomic<std::uint64_t> errors_{0};
    std::atomic<std::uint64_t> notFound_{0};
    std::atomic<std::uint64_t> bytes_{0};
    std::atomic<std::uint64_t> tasks_{0};
    std::atomic<std::uint64_t> latencyNs_{0};
    // 分接口桶；数组 of atomic 不可拷贝，故用逐成员数组
    std::atomic<std::uint64_t> opsByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> bytesByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> latencyNsByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> tasksByOp_[kOpTypeCount];
    // 分接口时延样本环形（微秒，只保留最近样本）；写侧 worker 线程，读侧经 samplesMutex_
    std::vector<std::uint32_t> latencySamples_[kOpTypeCount];
    std::size_t latencySamplePos_[kOpTypeCount] = {0};
    std::size_t latencySampleCount_[kOpTypeCount] = {0};
    // 全程直方图与环形样本同锁同临界区（写侧零新增同步；快照读侧锁内拷贝）
    LatencyHistogram histogram_;
    mutable std::mutex samplesMutex_;
};
