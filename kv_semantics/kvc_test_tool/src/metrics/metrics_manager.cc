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

std::string FormatQuantileParts(const std::uint64_t (&quantilesNs)[kLatencyQuantileCount])
{
    std::string s;
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        if (i > 0) { s += " "; }
        s += fmt::format("{}={}", kLatencyQuantileLabels[i],
                         FormatLatency(static_cast<double>(quantilesNs[i])));
    }
    return s;
}

std::string FormatRollingStats(const RollingLatencyStats &stats)
{
    return fmt::format("avg={} {}", FormatLatency(stats.avgNs),
                       FormatQuantileParts(stats.quantilesNs));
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

void MetricsManager::Start(int p99IntervalSecs)
{
    p99IntervalSecs_ = p99IntervalSecs;
    startTime_ = std::chrono::steady_clock::now();
    running_.store(true);
    loopThread_ = std::thread(&MetricsManager::Loop, this);
}

void MetricsManager::Stop()
{
    running_.store(false);
    if (loopThread_.joinable()) { loopThread_.join(); }
}

bool MetricsManager::StartExporter(int port, std::string &err)
{
    return exporter_.Start([this]() { return RenderPrometheusText(CollectSnapshot()); }, port, err);
}

void MetricsManager::StopExporter() { exporter_.Stop(); }

void MetricsManager::Loop()
{
    pthread_setname_np(pthread_self(), "test_metrics");

    // 基线取启动时刻累计值：首个窗口覆盖启动以来的全部增量
    MetricsTotals last = AggregateTotals();
    int p99ElapsedSecs = 0;
    while (running_.load(std::memory_order_relaxed)) {
        for (int slept = 0; slept < kMetricsIntervalMs; slept += kMetricsSleepSliceMs) {
            if (!running_.load(std::memory_order_relaxed)) { return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(kMetricsSleepSliceMs));
        }
        const MetricsTotals current = AggregateTotals();
        const std::uint64_t windowOps = current.ops - last.ops;
        if (windowOps > peakWindowOps_) { peakWindowOps_ = windowOps; }
        OutputWindow(last, current);
        last = current;
        // 分位行按独立周期打印（0 禁用；与 1s 窗口行互不影响）
        if (p99IntervalSecs_ > 0) {
            ++p99ElapsedSecs;
            if (p99ElapsedSecs >= p99IntervalSecs_) {
                p99ElapsedSecs = 0;
                OutputLatencyPercentiles();
            }
        }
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
        snapshot.latencyBreakdown = snapshot.latencyBreakdown || collector->HasLatencyBreakdown();
        for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
            collector->AppendLatencySnapshot(static_cast<LatencyStage>(stage),
                                             snapshot.latencies[stage], includeSamples);
        }
    }
    snapshot.uptimeSecs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime_).count();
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

void MetricsManager::OutputLatencyPercentiles() const
{
    MetricsSnapshot snapshot = CollectSnapshot();
    const std::size_t stageCount = snapshot.latencyBreakdown ? kLatencyStageCount : 1;
    for (std::size_t stage = 0; stage < stageCount; ++stage) {
        RollingLatencyPair stats[kOpTypeCount];
        bool hasSamples[kOpTypeCount] = {};
        std::vector<LatencySample> all;
        for (std::size_t op = 0; op < kOpTypeCount; ++op) {
            auto &samples = snapshot.latencies[stage].samples[op];
            hasSamples[op] = ComputeRollingLatencyStats(samples, stats[op]);
            if (!hasSamples[op]) { continue; }
            all.insert(all.end(), samples.begin(), samples.end());
        }
        RollingLatencyPair total;
        const bool hasTotal = ComputeRollingLatencyStats(all, total);
        const std::string prefix = stage == 0 ? "" : std::string(kLatencyStageNames[stage]) + " ";
        for (bool batch : {false, true}) {
            const char *basis = batch ? "batch latency" : "IO-weighted batch latency";
            if (stage == 0 || hasTotal) {
                LOG_INFO("Latency [{}s] {}total: {} (rolling, {})", p99IntervalSecs_, prefix,
                         hasTotal ? FormatRollingStats(batch ? total.batch : total.io) : "-",
                         basis);
            }
            for (std::size_t op = 0; op < kOpTypeCount; ++op) {
                if (!hasSamples[op]) { continue; }
                LOG_INFO("Latency [{}s] {}{}: {} (rolling, {})", p99IntervalSecs_, prefix,
                         kOpNames[op], FormatRollingStats(batch ? stats[op].batch : stats[op].io),
                         basis);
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
    const std::size_t stageCount = snapshot.latencyBreakdown ? kLatencyStageCount : 1;
    for (std::size_t stage = 0; stage < stageCount; ++stage) {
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
