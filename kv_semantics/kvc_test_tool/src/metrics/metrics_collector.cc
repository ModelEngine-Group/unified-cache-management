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

void AddCounter(std::atomic<std::uint64_t> &counter, std::uint64_t value)
{
    // 每个采集器只有所属 worker 写入，读者只有 load。
    counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

}  // namespace

MetricsCollector::LatencyRecorder::LatencyRecorder()
{
    (void)LatencyBucketBoundsNs();
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        started_[op].store(0, std::memory_order_relaxed);
        count_[op].store(0, std::memory_order_relaxed);
        ioCount_[op].store(0, std::memory_order_relaxed);
        weightedSumNs_[op].store(0.0, std::memory_order_relaxed);
        batchSumNs_[op].store(0.0, std::memory_order_relaxed);
        maxNs_[op].store(0, std::memory_order_relaxed);
        for (auto &bucket : buckets_[op]) { bucket.store(0, std::memory_order_relaxed); }
        for (auto &bucket : batchBuckets_[op]) { bucket.store(0, std::memory_order_relaxed); }
        samples_[op] = std::vector<AtomicSample>(kLatencySampleCapacityPerOp);
    }
}

void MetricsCollector::LatencyRecorder::Record(std::size_t op, std::uint64_t ns,
                                               std::uint64_t ioCount, std::size_t bucket)
{
    const std::uint64_t count = count_[op].load(std::memory_order_relaxed);
    started_[op].store(count + 1, std::memory_order_relaxed);
    auto &slot = samples_[op][count % kLatencySampleCapacityPerOp];
    slot.ns.store(ns, std::memory_order_release);
    slot.ioCount.store(ioCount, std::memory_order_release);
    AddCounter(buckets_[op][bucket], ioCount);
    AddCounter(batchBuckets_[op][bucket], 1);
    AddCounter(ioCount_[op], ioCount);
    weightedSumNs_[op].store(weightedSumNs_[op].load(std::memory_order_relaxed) +
                                 static_cast<double>(ns) * static_cast<double>(ioCount),
                             std::memory_order_relaxed);
    batchSumNs_[op].store(batchSumNs_[op].load(std::memory_order_relaxed) + static_cast<double>(ns),
                          std::memory_order_relaxed);
    if (ns > maxNs_[op].load(std::memory_order_relaxed)) {
        maxNs_[op].store(ns, std::memory_order_relaxed);
    }
    count_[op].store(count + 1, std::memory_order_release);
}

std::uint64_t MetricsCollector::LatencyRecorder::BatchCount(std::size_t op) const
{
    return count_[op].load(std::memory_order_acquire);
}

std::uint64_t MetricsCollector::LatencyRecorder::IoCount(std::size_t op) const
{
    return ioCount_[op].load(std::memory_order_relaxed);
}

double MetricsCollector::LatencyRecorder::WeightedSumNs(std::size_t op) const
{
    return weightedSumNs_[op].load(std::memory_order_relaxed);
}

void MetricsCollector::LatencyRecorder::AppendSnapshot(LatencySnapshot &out,
                                                       bool includeSamples) const
{
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        const std::uint64_t count = BatchCount(op);
        out.batchCountByOp[op] += count;
        out.ioCountByOp[op] += IoCount(op);
        out.weightedSumNsByOp[op] += WeightedSumNs(op);
        out.batchSumNsByOp[op] += batchSumNs_[op].load(std::memory_order_relaxed);
        out.maxNsByOp[op] = std::max(out.maxNsByOp[op], maxNs_[op].load(std::memory_order_relaxed));
        for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
            out.histogram.byOp[op][b] += buckets_[op][b].load(std::memory_order_relaxed);
            out.batchHistogram.byOp[op][b] += batchBuckets_[op][b].load(std::memory_order_relaxed);
        }
        if (!includeSamples || count == 0) { continue; }
        const auto size = std::min<std::uint64_t>(count, kLatencySampleCapacityPerOp);
        auto &samples = out.samples[op];
        // 每个字段发布前已标记 started；读取到新字段时随后必能观察到覆盖，丢弃该槽位。
        for (std::uint64_t i = count - size; i < count; ++i) {
            const auto &slot = samples_[op][i % kLatencySampleCapacityPerOp];
            const LatencySample sample{slot.ns.load(std::memory_order_acquire),
                                       slot.ioCount.load(std::memory_order_acquire)};
            if (started_[op].load(std::memory_order_acquire) - i <= kLatencySampleCapacityPerOp) {
                samples.push_back(sample);
            }
        }
    }
}

MetricsCollector::MetricsCollector()
{
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        opsByOp_[op].store(0, std::memory_order_relaxed);
        bytesByOp_[op].store(0, std::memory_order_relaxed);
    }
}

void MetricsCollector::StartWindows(std::int64_t startNs, std::int64_t periodNs)
{
    windowPeriodNs_ = periodNs;
    nextWindowEndNs_ = startNs + periodNs;
    windowNumber_ = 1;
    for (auto &slot : windows_) { slot.number = 0; }
}

void MetricsCollector::BeginApiReturn()
{
    if (windowPeriodNs_ != 0) {
        // 在读取返回时刻前发布写入状态，窗口关闭后后台只需等当时尚未记账的返回。
        returnSequence_.store(++localReturnSequence_, std::memory_order_seq_cst);
    }
}

void MetricsCollector::SelectWindow(std::int64_t completedNs)
{
    if (windowPeriodNs_ == 0) { return; }
    if (completedNs >= nextWindowEndNs_) {
        const auto advance = (completedNs - nextWindowEndNs_) / windowPeriodNs_ + 1;
        nextWindowEndNs_ += advance * windowPeriodNs_;
        windowNumber_ += static_cast<std::uint64_t>(advance);
    }
    if (completedNs < nextWindowEndNs_ - kSnapshotWindowNs) { return; }
    auto &slot = windows_[windowNumber_ % 2];
    if (slot.number != windowNumber_) {
        std::lock_guard<std::mutex> lock(slot.reuseMutex);
        slot.data = {};
        slot.number = windowNumber_;
    }
    activeWindow_ = &slot.data;
}

void MetricsCollector::EndApiReturn()
{
    activeWindow_ = nullptr;
    if (windowPeriodNs_ != 0) {
        returnSequence_.store(++localReturnSequence_, std::memory_order_release);
    }
}

std::uint64_t MetricsCollector::ReturnSequence() const
{
    return returnSequence_.load(std::memory_order_seq_cst);
}

bool MetricsCollector::AppendWindow(std::uint64_t window, WindowMetrics &out)
{
    // 调用方已等待窗口边界处尚未记账的返回。锁仅防止该槽位在聚合时被下一轮复用。
    auto &slot = windows_[window % 2];
    std::lock_guard<std::mutex> lock(slot.reuseMutex);
    if (slot.number != window) { return slot.number < window; }
    out.totals += slot.data.totals;
    for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
        const auto &in = slot.data.latencies[stage];
        auto &latency = out.latencies[stage];
        latency.histogram += in.histogram;
        latency.batchHistogram += in.batchHistogram;
        for (std::size_t op = 0; op < kOpTypeCount; ++op) {
            latency.batchCountByOp[op] += in.batchCountByOp[op];
            latency.ioCountByOp[op] += in.ioCountByOp[op];
            latency.weightedSumNsByOp[op] += in.weightedSumNsByOp[op];
            latency.batchSumNsByOp[op] += in.batchSumNsByOp[op];
            latency.maxNsByOp[op] = std::max(latency.maxNsByOp[op], in.maxNsByOp[op]);
        }
    }
    return true;
}

void MetricsCollector::RecordStageLatency(OpType op, LatencyStage stage, std::int64_t latencyNs,
                                          std::size_t entryCount)
{
    if (entryCount == 0) { return; }
    const auto index = static_cast<std::size_t>(op);
    const auto stageIndex = static_cast<std::size_t>(stage);
    const auto ns = static_cast<std::uint64_t>(latencyNs);
    const auto bucket = LatencyBucketIndex(ns);
    latencies_[stageIndex].Record(index, ns, entryCount, bucket);
    if (activeWindow_ != nullptr) {
        auto &latency = activeWindow_->latencies[stageIndex];
        ++latency.batchCountByOp[index];
        latency.ioCountByOp[index] += entryCount;
        latency.weightedSumNsByOp[index] += static_cast<double>(ns) * entryCount;
        latency.batchSumNsByOp[index] += static_cast<double>(ns);
        latency.maxNsByOp[index] = std::max(latency.maxNsByOp[index], ns);
        latency.histogram.byOp[index][bucket] += entryCount;
        ++latency.batchHistogram.byOp[index][bucket];
    }
}

void MetricsCollector::RecordTask(OpType op, std::size_t entryCount, std::uint64_t bytes,
                                  bool taskCompleted, std::int64_t latencyNs)
{
    const std::size_t bucket = static_cast<std::size_t>(op);
    AddCounter(ops_, entryCount);
    AddCounter(bytes_, bytes);
    AddCounter(opsByOp_[bucket], entryCount);
    AddCounter(bytesByOp_[bucket], bytes);
    if (activeWindow_ != nullptr) {
        auto &totals = activeWindow_->totals;
        totals.ops += entryCount;
        totals.bytes += bytes;
        totals.opsByOp[bucket] += entryCount;
        totals.bytesByOp[bucket] += bytes;
    }
    if (taskCompleted) { RecordStageLatency(op, LatencyStage::E2E, latencyNs, entryCount); }
}

void MetricsCollector::RecordOutcome(std::size_t errors, std::size_t notFound)
{
    AddCounter(errors_, errors);
    AddCounter(notFound_, notFound);
    if (activeWindow_ != nullptr) {
        activeWindow_->totals.errors += errors;
        activeWindow_->totals.notFound += notFound;
    }
}

MetricsTotals MetricsCollector::GetTotals() const
{
    MetricsTotals totals;
    totals.ops = ops_.load(std::memory_order_relaxed);
    totals.errors = errors_.load(std::memory_order_relaxed);
    totals.notFound = notFound_.load(std::memory_order_relaxed);
    totals.bytes = bytes_.load(std::memory_order_relaxed);
    const auto &e2e = latencies_[static_cast<std::size_t>(LatencyStage::E2E)];
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        totals.opsByOp[op] = opsByOp_[op].load(std::memory_order_relaxed);
        totals.bytesByOp[op] = bytesByOp_[op].load(std::memory_order_relaxed);
        totals.tasksByOp[op] = e2e.BatchCount(op);
        totals.latencyIoCountByOp[op] = e2e.IoCount(op);
        totals.weightedLatencyNsByOp[op] = e2e.WeightedSumNs(op);
        totals.tasks += totals.tasksByOp[op];
        totals.latencyIoCount += totals.latencyIoCountByOp[op];
        totals.weightedLatencyNs += totals.weightedLatencyNsByOp[op];
    }
    return totals;
}

void MetricsCollector::AppendLatencySnapshot(LatencyStage stage, LatencySnapshot &out,
                                             bool includeSamples) const
{
    const auto &recorder = latencies_[static_cast<std::size_t>(stage)];
    recorder.AppendSnapshot(out, includeSamples);
}
