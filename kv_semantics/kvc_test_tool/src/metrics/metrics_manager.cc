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

#include "metrics/metrics_manager.h"
#include <algorithm>
#include <fmt/format.h>
#include <pthread.h>
#include "log/logger_manager.h"

namespace {

constexpr int kMetricsIntervalMs = 1000;
constexpr int kMetricsSleepSliceMs = 50;  // 睡眠分片：停止请求在分片时间内响应

using SteadyClock = std::chrono::steady_clock;

std::int64_t ToNs(SteadyClock::time_point time)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

std::string FormatBytes(double bytes)
{
    static const char *kUnits[] = {"B", "KB", "MB", "GB"};
    double value = bytes;
    int unit = 0;
    while (value >= 1024.0 && unit < 3) {
        value /= 1024.0;
        ++unit;
    }
    return fmt::format("{:.1f}{}", value, kUnits[unit]);
}

std::string FormatLatency(double ns)
{
    if (ns < 1000.0) { return fmt::format("{:.3f}ns", ns); }
    if (ns < 1000000.0) { return fmt::format("{:.3f}us", ns / 1000.0); }
    if (ns < 1000000000.0) { return fmt::format("{:.3f}ms", ns / 1000000.0); }
    return fmt::format("{:.3f}s", ns / 1000000000.0);
}

// 直方图分位片段串（全程累计、桶内估计）
std::string FormatHistogramQuantileParts(const LatencyHistogram &hist, std::size_t op,
                                         std::uint64_t maxNs)
{
    std::string s;
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        if (i > 0) { s += " "; }
        const double ns =
            kLatencyQuantiles[i] == 1.0
                ? static_cast<double>(maxNs)
                : std::min(static_cast<double>(maxNs), hist.QuantileNs(op, kLatencyQuantiles[i]));
        s += fmt::format("{}={}", kLatencyQuantileLabels[i], FormatLatency(ns));
    }
    return s;
}

}  // namespace

void MetricsManager::AddCollector(MetricsCollector *collector) { collectors_.push_back(collector); }

void MetricsManager::SetClientId(const std::string &clientId) { clientId_ = clientId; }

void MetricsManager::Start(int p99IntervalSecs, SteadyClock::time_point startTime)
{
    p99IntervalSecs_ = p99IntervalSecs;
    startTime_ = startTime;
    startTimeNs_.store(ToNs(startTime_), std::memory_order_relaxed);
    startUnixMs_ =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch() - (SteadyClock::now() - startTime_))
            .count();
    for (auto *collector : collectors_) {
        collector->StartWindows(ToNs(startTime_), p99IntervalSecs_ * kSnapshotWindowNs);
    }
    {
        std::lock_guard<std::mutex> lock(publishedMutex_);
        publishedWindow_.clear();
    }
    running_.store(true);
    loopThread_ = std::thread(&MetricsManager::Loop, this);
}

void MetricsManager::Stop()
{
    stopTimeNs_.store(ToNs(SteadyClock::now()), std::memory_order_relaxed);
    running_.store(false);
    if (loopThread_.joinable()) { loopThread_.join(); }
}

bool MetricsManager::StartExporter(int port, std::string &err)
{
    return exporter_.Start(
        [this](bool snapshotOnly) {
            if (!snapshotOnly) { return RenderPrometheusText(CollectSnapshot()); }
            std::lock_guard<std::mutex> lock(publishedMutex_);
            return publishedWindow_;
        },
        port, err);
}

void MetricsManager::StopExporter() { exporter_.Stop(); }

void MetricsManager::Loop()
{
    pthread_setname_np(pthread_self(), "test_metrics");

    MetricsTotals last = AggregateTotals();
    const auto logPeriod = std::chrono::milliseconds(kMetricsIntervalMs);
    const auto snapshotPeriod = std::chrono::seconds(p99IntervalSecs_);
    auto nextLog = startTime_ + logPeriod;
    auto nextWindow = startTime_ + snapshotPeriod;
    std::uint64_t window = 1;
    std::vector<std::uint64_t> pending(collectors_.size());
    bool closing = false;
    while (true) {
        const bool running = running_.load(std::memory_order_acquire);
        const auto now = SteadyClock::now();
        const auto observedTimeNs =
            running ? ToNs(now) : stopTimeNs_.load(std::memory_order_relaxed);
        if (p99IntervalSecs_ > 0 && observedTimeNs >= ToNs(nextWindow)) {
            if (!closing) {
                for (std::size_t i = 0; i < collectors_.size(); ++i) {
                    pending[i] = collectors_[i]->ReturnSequence();
                }
                closing = true;
            }
            bool ready = true;
            for (std::size_t i = 0; i < collectors_.size(); ++i) {
                if ((pending[i] & 1U) != 0 && collectors_[i]->ReturnSequence() == pending[i]) {
                    ready = false;
                    break;
                }
            }
            if (ready) {
                const auto endMs =
                    startUnixMs_ +
                    std::chrono::duration_cast<std::chrono::milliseconds>(nextWindow - startTime_)
                        .count();
                PublishWindow(window, endMs);
                ++window;
                nextWindow += snapshotPeriod;
                closing = false;
            }
        }
        if (!running) { return; }
        if (now >= nextLog) {
            const MetricsTotals current = AggregateTotals();
            peakWindowOps_ = std::max(peakWindowOps_, current.ops - last.ops);
            OutputWindow(last, current);
            last = current;
            nextLog = now + logPeriod;
        }
        auto wake = std::min(nextLog, now + std::chrono::milliseconds(kMetricsSleepSliceMs));
        if (p99IntervalSecs_ > 0) {
            wake = std::min(wake, closing ? now + std::chrono::milliseconds(1) : nextWindow);
        }
        std::this_thread::sleep_until(wake);
    }
}

MetricsTotals MetricsManager::AggregateTotals() const
{
    MetricsTotals totals;
    for (const MetricsCollector *collector : collectors_) { totals += collector->GetTotals(); }
    return totals;
}

MetricsSnapshot MetricsManager::CollectSnapshot(bool includeSamples) const
{
    MetricsSnapshot snapshot;
    snapshot.clientId = clientId_;
    for (const MetricsCollector *collector : collectors_) {
        snapshot.totals += collector->GetTotals();
        for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
            collector->AppendLatencySnapshot(static_cast<LatencyStage>(stage),
                                             snapshot.latencies[stage], includeSamples);
        }
    }
    const auto startNs = startTimeNs_.load(std::memory_order_relaxed);
    if (startNs != 0) { snapshot.uptimeSecs = (ToNs(SteadyClock::now()) - startNs) / 1e9; }
    return snapshot;
}

void MetricsManager::OutputWindow(const MetricsTotals &last, const MetricsTotals &current) const
{
    MetricsTotals window = current;
    window -= last;

    // IOPS/流量按名义周期秒折算；TTFT 与错误率按窗口内样本计算，无样本时占位 "-"
    const double seconds = static_cast<double>(kMetricsIntervalMs) / 1000.0;
    const std::string ttft = window.latencyIoCount > 0
                                 ? FormatLatency(window.weightedLatencyNs / window.latencyIoCount)
                                 : std::string("-");
    const std::string errorRate =
        (window.ops > 0)
            ? fmt::format("{:.2f}%", static_cast<double>(window.errors) / window.ops * 100.0)
            : std::string("-");
    LOG_INFO(
        "Scheduler metrics [{}s]: IOPS={:.0f} traffic={}/s TTFT={} error rate={} notfound={} "
        "latency_ios={}",
        kMetricsIntervalMs / 1000, static_cast<double>(window.ops) / seconds,
        FormatBytes(static_cast<double>(window.bytes) / seconds), ttft, errorRate, window.notFound,
        window.latencyIoCount);
    // 分接口行：窗口内有增量的接口才输出（exist/delete 无载荷，流量恒 0）
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (window.opsByOp[op] == 0) { continue; }
        LOG_INFO("Scheduler metrics [{}s]: {} IOPS={:.0f} traffic={}/s", kMetricsIntervalMs / 1000,
                 kOpNames[op], static_cast<double>(window.opsByOp[op]) / seconds,
                 FormatBytes(static_cast<double>(window.bytesByOp[op]) / seconds));
    }
}

void MetricsManager::PublishWindow(std::uint64_t window, std::int64_t endMs)
{
    WindowMetrics snapshot;
    for (auto *collector : collectors_) {
        if (!collector->AppendWindow(window, snapshot)) {
            LOG_WARN("Metrics snapshot ending at {} ms expired before aggregation", endMs);
            return;
        }
    }
    auto text = RenderWindowPrometheusText(snapshot, endMs, clientId_);
    {
        std::lock_guard<std::mutex> lock(publishedMutex_);
        publishedWindow_ = std::move(text);
    }
    LOG_INFO("Metrics snapshot ending at {} ms (1s): IOPS={} traffic={}/s errors={} notfound={}",
             endMs, snapshot.totals.ops, FormatBytes(static_cast<double>(snapshot.totals.bytes)),
             snapshot.totals.errors, snapshot.totals.notFound);
    for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
        const auto &latency = snapshot.latencies[stage];
        for (bool batch : {false, true}) {
            const auto &hist = batch ? latency.batchHistogram : latency.histogram;
            const auto &counts = batch ? latency.batchCountByOp : latency.ioCountByOp;
            const auto &sums = batch ? latency.batchSumNsByOp : latency.weightedSumNsByOp;
            const char *basis = batch ? "batch latency" : "IO-weighted batch latency";
            LatencyHistogram total;
            std::uint64_t count = 0;
            std::uint64_t maxNs = 0;
            double sum = 0;
            for (std::size_t op = 0; op < kOpTypeCount; ++op) {
                if (counts[op] == 0) { continue; }
                count += counts[op];
                sum += sums[op];
                maxNs = std::max(maxNs, latency.maxNsByOp[op]);
                for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
                    total.byOp[0][b] += hist.byOp[op][b];
                }
                LOG_INFO("Latency [1s snapshot] {} {}: samples={} avg={} {} ({})",
                         kLatencyStageNames[stage], kOpNames[op], counts[op],
                         FormatLatency(sums[op] / counts[op]),
                         FormatHistogramQuantileParts(hist, op, latency.maxNsByOp[op]), basis);
            }
            if (count != 0) {
                LOG_INFO("Latency [1s snapshot] {} total: samples={} avg={} {} ({})",
                         kLatencyStageNames[stage], count, FormatLatency(sum / count),
                         FormatHistogramQuantileParts(total, 0, maxNs), basis);
            }
        }
    }
}

void MetricsManager::OutputTotal() const
{
    const MetricsSnapshot snapshot = CollectSnapshot(false);
    const MetricsTotals &totals = snapshot.totals;
    const double durationSecs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime_).count();
    const double avgSeconds = durationSecs > 0.0 ? durationSecs : 1.0;
    const std::string ttft = totals.latencyIoCount > 0
                                 ? FormatLatency(totals.weightedLatencyNs / totals.latencyIoCount)
                                 : std::string("-");
    const std::string errorRate =
        (totals.ops > 0)
            ? fmt::format("{:.2f}%", static_cast<double>(totals.errors) / totals.ops * 100.0)
            : std::string("-");

    LOG_INFO("===== Run summary =====");
    LOG_INFO(
        "Scheduler metrics total: ops={} traffic={} tasks={} avg TTFT={} error rate={} "
        "notfound={} latency_ios={}",
        totals.ops, FormatBytes(static_cast<double>(totals.bytes)), totals.tasks, ttft, errorRate,
        totals.notFound, totals.latencyIoCount);
    LOG_INFO("Scheduler metrics total: duration={:.1f}s avg IOPS={:.0f} peak window IOPS={} (1s)",
             durationSecs, static_cast<double>(totals.ops) / avgSeconds, peakWindowOps_);
    for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
        const auto &latency = snapshot.latencies[stage];
        const std::string prefix = stage == 0 ? "" : std::string(kLatencyStageNames[stage]) + " ";
        for (bool batch : {false, true}) {
            const auto &counts = batch ? latency.batchCountByOp : latency.ioCountByOp;
            const auto &sums = batch ? latency.batchSumNsByOp : latency.weightedSumNsByOp;
            const auto &hist = batch ? latency.batchHistogram : latency.histogram;
            const char *basis = batch ? "batch latency" : "IO-weighted batch latency";
            LatencyHistogram totalHist;
            std::uint64_t totalCount = 0;
            double totalNs = 0;
            std::uint64_t maxNs = 0;
            for (std::size_t op = 0; op < kOpTypeCount; ++op) {
                totalCount += counts[op];
                totalNs += sums[op];
                maxNs = std::max(maxNs, latency.maxNsByOp[op]);
                for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
                    totalHist.byOp[0][b] += hist.byOp[op][b];
                }
            }
            if (totalCount > 0) {
                LOG_INFO("Latency {}total (full-run): avg={} {} (histogram estimate, {})", prefix,
                         FormatLatency(totalNs / totalCount),
                         FormatHistogramQuantileParts(totalHist, 0, maxNs), basis);
            } else if (stage == 0) {
                LOG_INFO("Latency total (full-run): avg=- (no samples, {})", basis);
            }
            for (std::size_t op = 0; op < kOpTypeCount; ++op) {
                if (counts[op] == 0) { continue; }
                const auto avg = FormatLatency(sums[op] / counts[op]);
                LOG_INFO("Latency {}{} (full-run): avg={} {} (histogram estimate, {})", prefix,
                         kOpNames[op], avg,
                         FormatHistogramQuantileParts(hist, op, latency.maxNsByOp[op]), basis);
            }
        }
    }
    // 分接口行：全程有操作的接口才输出
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (totals.opsByOp[op] == 0) { continue; }
        LOG_INFO("Scheduler metrics total: {} ops={} traffic={}", kOpNames[op], totals.opsByOp[op],
                 FormatBytes(static_cast<double>(totals.bytesByOp[op])));
    }
}
