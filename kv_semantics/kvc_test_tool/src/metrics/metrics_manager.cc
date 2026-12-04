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

// 分位片段串："P50=..us P90=..us ..."（quantilesUs 单位 µs）
std::string FormatQuantileParts(const std::uint64_t (&quantilesUs)[kLatencyQuantileCount])
{
    std::string s;
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        if (i > 0) { s += " "; }
        s += fmt::format("{}={}", kLatencyQuantileLabels[i],
                         FormatLatency(static_cast<double>(quantilesUs[i]) * 1000.0));
    }
    return s;
}

// 滚动样本的均值与全分位（LatencyQuantileUs 原地排序；samples 须为副本）
bool ComputeRollingStats(std::vector<std::uint32_t> &samples, double &avgUs,
                         std::uint64_t (&quantilesUs)[kLatencyQuantileCount])
{
    if (samples.empty()) { return false; }
    double sum = 0.0;
    for (const std::uint32_t us : samples) { sum += static_cast<double>(us); }
    avgUs = sum / static_cast<double>(samples.size());
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        quantilesUs[i] = LatencyQuantileUs(samples, kLatencyQuantiles[i]);
    }
    return true;
}

// 直方图分位片段串（全程精确口径）
std::string FormatHistogramQuantileParts(const LatencyHistogram &hist, std::size_t op)
{
    std::string s;
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        if (i > 0) { s += " "; }
        s += fmt::format("{}={}", kLatencyQuantileLabels[i],
                         FormatLatency(hist.QuantileUs(op, kLatencyQuantiles[i]) * 1000.0));
    }
    return s;
}

}  // namespace

void MetricsManager::AddCollector(MetricsCollector *collector) { collectors_.push_back(collector); }

void MetricsManager::SetClientId(const std::string &clientId) { clientId_ = clientId; }

void MetricsManager::Start(int p99IntervalSecs, const std::string &rdmaDevice, int rdmaDevicePort)
{
    p99IntervalSecs_ = p99IntervalSecs;
    startTime_ = std::chrono::steady_clock::now();
    if (rdmaDevicePort >= 1) {
        std::string err;
        rdmaSource_ = RdmaTrafficSource(rdmaDevice, rdmaDevicePort, &err);
        if (rdmaSource_.Valid()) {
            (void)rdmaSource_.ReadCounters(rdmaBaselineXmit_, rdmaBaselineRcv_);
            rdmaLastXmit_ = rdmaBaselineXmit_;
            rdmaLastRcv_ = rdmaBaselineRcv_;
            LOG_INFO("Metrics: RDMA traffic source device={} port={}", rdmaSource_.Device(),
                     rdmaDevicePort);
        } else {
            // 观察面降级：RDMA 相关输出整体跳过，不阻塞压测
            LOG_INFO("Metrics: RDMA traffic unavailable ({})", err);
        }
    }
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
        CollectWindowRdma();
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

void MetricsManager::CollectWindowRdma()
{
    rdmaWindowPresent_ = false;
    if (!rdmaSource_.Valid()) { return; }
    std::uint64_t xmit = 0;
    std::uint64_t rcv = 0;
    if (!rdmaSource_.ReadCounters(xmit, rcv)) { return; }  // 瞬时读失败：跳过本窗口
    rdmaXmitBytes_.store(xmit - rdmaBaselineXmit_, std::memory_order_relaxed);
    rdmaRcvBytes_.store(rcv - rdmaBaselineRcv_, std::memory_order_relaxed);
    rdmaWindowXmitBps_ = xmit - rdmaLastXmit_;  // 1s 窗口增量即 B/s
    rdmaWindowRcvBps_ = rcv - rdmaLastRcv_;
    rdmaLastXmit_ = xmit;
    rdmaLastRcv_ = rcv;
    rdmaWindowPresent_ = true;
    if (rdmaWindowXmitBps_ > rdmaPeakWindowXmitBps_) {
        rdmaPeakWindowXmitBps_ = rdmaWindowXmitBps_;
    }
    if (rdmaWindowRcvBps_ > rdmaPeakWindowRcvBps_) { rdmaPeakWindowRcvBps_ = rdmaWindowRcvBps_; }
}

MetricsTotals MetricsManager::AggregateTotals() const
{
    MetricsTotals totals;
    for (const MetricsCollector *collector : collectors_) { totals += collector->GetTotals(); }
    return totals;
}

LatencyHistogram MetricsManager::AggregateHistogram() const
{
    LatencyHistogram hist;
    for (const MetricsCollector *collector : collectors_) { collector->AppendHistogram(hist); }
    return hist;
}

MetricsSnapshot MetricsManager::CollectSnapshot() const
{
    MetricsSnapshot snapshot;
    snapshot.clientId = clientId_;
    for (const MetricsCollector *collector : collectors_) {
        snapshot.totals += collector->GetTotals();
        collector->AppendLatencySamplesUs(snapshot.latencySamplesUs);
        collector->AppendHistogram(snapshot.histogram);
    }
    snapshot.rdmaValid = rdmaSource_.Valid();
    snapshot.rdmaDevice = rdmaSource_.Device();
    snapshot.rdmaXmitBytes = rdmaXmitBytes_.load(std::memory_order_relaxed);
    snapshot.rdmaRcvBytes = rdmaRcvBytes_.load(std::memory_order_relaxed);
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
    const std::string ttft =
        (window.tasks > 0) ? FormatLatency(static_cast<double>(window.latencyNs) / window.tasks)
                           : std::string("-");
    const std::string errorRate =
        (window.ops > 0)
            ? fmt::format("{:.2f}%", static_cast<double>(window.errors) / window.ops * 100.0)
            : std::string("-");
    LOG_INFO("Scheduler metrics [{}s]: IOPS={:.0f} traffic={}/s TTFT={} error rate={} notfound={}",
             kMetricsIntervalMs / 1000, static_cast<double>(window.ops) / seconds,
             FormatBytes(static_cast<double>(window.bytes) / seconds), ttft, errorRate,
             window.notFound);
    if (rdmaWindowPresent_) {
        LOG_INFO("Scheduler metrics [{}s]: RDMA xmit={}/s rcv={}/s", kMetricsIntervalMs / 1000,
                 FormatBytes(static_cast<double>(rdmaWindowXmitBps_)),
                 FormatBytes(static_cast<double>(rdmaWindowRcvBps_)));
    }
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
    const MetricsSnapshot snapshot = CollectSnapshot();
    std::string parts[kOpTypeCount];
    std::vector<std::uint32_t> all;
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        // 样本副本参与排序（快照只读）
        std::vector<std::uint32_t> samples = snapshot.latencySamplesUs[op];
        double avgUs = 0.0;
        std::uint64_t quantilesUs[kLatencyQuantileCount] = {};
        const bool has = ComputeRollingStats(samples, avgUs, quantilesUs);
        parts[op] = has ? fmt::format("avg={} {}", FormatLatency(avgUs * 1000.0),
                                      FormatQuantileParts(quantilesUs))
                        : std::string("-");
        all.insert(all.end(), samples.begin(), samples.end());
    }
    double totalAvgUs = 0.0;
    std::uint64_t totalQuantilesUs[kLatencyQuantileCount] = {};
    const bool hasTotal = ComputeRollingStats(all, totalAvgUs, totalQuantilesUs);
    // 滚动最近样本口径（每执行器每接口 8192 个），非全程精确值
    LOG_INFO("Latency [{}s] total: {} (rolling, task-level)", p99IntervalSecs_,
             hasTotal ? fmt::format("avg={} {}", FormatLatency(totalAvgUs * 1000.0),
                                    FormatQuantileParts(totalQuantilesUs))
                      : std::string("-"));
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (parts[op] == "-") { continue; }
        LOG_INFO("Latency [{}s] {}: {} (rolling, task-level)", p99IntervalSecs_, kOpNames[op],
                 parts[op]);
    }
}

void MetricsManager::OutputTotal() const
{
    const MetricsTotals totals = AggregateTotals();
    const LatencyHistogram hist = AggregateHistogram();
    const double durationSecs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime_).count();
    const double avgSeconds = durationSecs > 0.0 ? durationSecs : 1.0;
    const std::string ttft =
        (totals.tasks > 0) ? FormatLatency(static_cast<double>(totals.latencyNs) / totals.tasks)
                           : std::string("-");
    const std::string errorRate =
        (totals.ops > 0)
            ? fmt::format("{:.2f}%", static_cast<double>(totals.errors) / totals.ops * 100.0)
            : std::string("-");

    LOG_INFO("===== Run summary =====");
    LOG_INFO(
        "Scheduler metrics total: ops={} traffic={} tasks={} avg TTFT={} error rate={} "
        "notfound={}",
        totals.ops, FormatBytes(static_cast<double>(totals.bytes)), totals.tasks, ttft, errorRate,
        totals.notFound);
    LOG_INFO("Scheduler metrics total: duration={:.1f}s avg IOPS={:.0f} peak window IOPS={} (1s)",
             durationSecs, static_cast<double>(totals.ops) / avgSeconds, peakWindowOps_);
    // 跨接口合并直方图（并入 byOp[0]）供 total 分位
    LatencyHistogram totalHist;
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
            totalHist.byOp[0][b] += hist.byOp[op][b];
        }
    }
    LOG_INFO("Latency total (full-run): avg={} {} (exact, task-level)", ttft,
             FormatHistogramQuantileParts(totalHist, 0));
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (totals.tasksByOp[op] == 0) { continue; }
        const std::string opAvg =
            FormatLatency(static_cast<double>(totals.latencyNsByOp[op]) / totals.tasksByOp[op]);
        LOG_INFO("Latency {} (full-run): avg={} {} (exact, task-level)", kOpNames[op], opAvg,
                 FormatHistogramQuantileParts(hist, op));
    }
    // 分接口行：全程有操作的接口才输出
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (totals.opsByOp[op] == 0) { continue; }
        LOG_INFO("Scheduler metrics total: {} ops={} traffic={}", kOpNames[op], totals.opsByOp[op],
                 FormatBytes(static_cast<double>(totals.bytesByOp[op])));
    }
    if (rdmaSource_.Valid()) {
        std::uint64_t xmitTotal = rdmaXmitBytes_.load(std::memory_order_relaxed);
        std::uint64_t rcvTotal = rdmaRcvBytes_.load(std::memory_order_relaxed);
        std::uint64_t xmit = 0;
        std::uint64_t rcv = 0;
        if (rdmaSource_.ReadCounters(xmit, rcv)) {  // 停测后补读一次终值
            xmitTotal = xmit - rdmaBaselineXmit_;
            rcvTotal = rcv - rdmaBaselineRcv_;
        }
        LOG_INFO(
            "Scheduler metrics total: RDMA {} xmit={} rcv={} avg xmit={}/s avg rcv={}/s peak "
            "xmit={}/s peak rcv={}/s (machine-level, since process start)",
            rdmaSource_.Device(), FormatBytes(static_cast<double>(xmitTotal)),
            FormatBytes(static_cast<double>(rcvTotal)),
            FormatBytes(static_cast<double>(xmitTotal) / avgSeconds),
            FormatBytes(static_cast<double>(rcvTotal) / avgSeconds),
            FormatBytes(static_cast<double>(rdmaPeakWindowXmitBps_)),
            FormatBytes(static_cast<double>(rdmaPeakWindowRcvBps_)));
    }
}
