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

#include "metrics/metrics_collector.h"

namespace {

constexpr std::size_t kLatencySampleCapacityPerOp = 8192;

}  // namespace

MetricsCollector::MetricsCollector()
{
    for (std::size_t i = 0; i < kOpTypeCount; ++i) {
        opsByOp_[i].store(0, std::memory_order_relaxed);
        bytesByOp_[i].store(0, std::memory_order_relaxed);
        latencyNsByOp_[i].store(0, std::memory_order_relaxed);
        tasksByOp_[i].store(0, std::memory_order_relaxed);
        latencySamples_[i].resize(kLatencySampleCapacityPerOp);
    }
}

void MetricsCollector::RecordTask(OpType op, std::size_t entryCount, std::uint64_t bytes,
                                  bool taskCompleted, std::int64_t latencyNs)
{
    const std::size_t bucket = static_cast<std::size_t>(op);
    ops_.fetch_add(entryCount, std::memory_order_relaxed);
    bytes_.fetch_add(bytes, std::memory_order_relaxed);
    opsByOp_[bucket].fetch_add(entryCount, std::memory_order_relaxed);
    bytesByOp_[bucket].fetch_add(bytes, std::memory_order_relaxed);
    if (taskCompleted) {
        tasks_.fetch_add(1, std::memory_order_relaxed);
        latencyNs_.fetch_add(static_cast<std::uint64_t>(latencyNs), std::memory_order_relaxed);
        latencyNsByOp_[bucket].fetch_add(static_cast<std::uint64_t>(latencyNs),
                                         std::memory_order_relaxed);
        tasksByOp_[bucket].fetch_add(1, std::memory_order_relaxed);
        // 零时延样本不入环形
        if (latencyNs > 0) {
            const std::lock_guard<std::mutex> lock(samplesMutex_);
            std::vector<std::uint32_t> &buf = latencySamples_[bucket];
            buf[latencySamplePos_[bucket]] = static_cast<std::uint32_t>(latencyNs / 1000);
            latencySamplePos_[bucket] = (latencySamplePos_[bucket] + 1) % buf.size();
            if (latencySampleCount_[bucket] < buf.size()) { ++latencySampleCount_[bucket]; }
            histogram_.Add(bucket, static_cast<std::uint32_t>(latencyNs / 1000));
        }
    }
}

void MetricsCollector::RecordOutcome(std::size_t errors, std::size_t notFound)
{
    errors_.fetch_add(errors, std::memory_order_relaxed);
    notFound_.fetch_add(notFound, std::memory_order_relaxed);
}

MetricsTotals MetricsCollector::GetTotals() const
{
    MetricsTotals totals;
    totals.ops = ops_.load(std::memory_order_relaxed);
    totals.errors = errors_.load(std::memory_order_relaxed);
    totals.notFound = notFound_.load(std::memory_order_relaxed);
    totals.bytes = bytes_.load(std::memory_order_relaxed);
    totals.tasks = tasks_.load(std::memory_order_relaxed);
    totals.latencyNs = latencyNs_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < kOpTypeCount; ++i) {
        totals.opsByOp[i] = opsByOp_[i].load(std::memory_order_relaxed);
        totals.bytesByOp[i] = bytesByOp_[i].load(std::memory_order_relaxed);
        totals.latencyNsByOp[i] = latencyNsByOp_[i].load(std::memory_order_relaxed);
        totals.tasksByOp[i] = tasksByOp_[i].load(std::memory_order_relaxed);
    }
    return totals;
}

void MetricsCollector::AppendLatencySamplesUs(std::vector<std::uint32_t> (&out)[kOpTypeCount]) const
{
    const std::lock_guard<std::mutex> lock(samplesMutex_);
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        const std::vector<std::uint32_t> &buf = latencySamples_[op];
        const std::size_t count = latencySampleCount_[op];
        if (count == 0) { continue; }
        // 未回绕：有效段 [0, count)（写游标恰在 count）；回绕后：[pos, cap) + [0, pos)，pos
        // 为最老样本
        if (count < buf.size()) {
            out[op].insert(out[op].end(), buf.begin(),
                           buf.begin() + static_cast<std::ptrdiff_t>(count));
        } else {
            const std::size_t pos = latencySamplePos_[op];
            out[op].insert(out[op].end(), buf.begin() + static_cast<std::ptrdiff_t>(pos),
                           buf.end());
            out[op].insert(out[op].end(), buf.begin(),
                           buf.begin() + static_cast<std::ptrdiff_t>(pos));
        }
    }
}

void MetricsCollector::AppendHistogram(LatencyHistogram &out) const
{
    const std::lock_guard<std::mutex> lock(samplesMutex_);
    out += histogram_;
}
