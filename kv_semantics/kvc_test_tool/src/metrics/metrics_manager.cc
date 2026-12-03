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

/** 指标汇总周期（毫秒） */
constexpr int kMetricsIntervalMs = 1000;
/** 指标线程睡眠分片（毫秒），保证停止请求在分片时间内响应 */
constexpr int kMetricsSleepSliceMs = 50;

/** 字节数转人类可读单位（B/KB/MB/GB，保留 1 位小数） */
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

/** 纳秒时延转人类可读单位（自动选 ns/us/ms/s，保留 3 位小数） */
std::string FormatLatency(double ns)
{
    if (ns < 1000.0) { return fmt::format("{:.3f}ns", ns); }
    if (ns < 1000000.0) { return fmt::format("{:.3f}us", ns / 1000.0); }
    if (ns < 1000000000.0) { return fmt::format("{:.3f}ms", ns / 1000000.0); }
    return fmt::format("{:.3f}s", ns / 1000000000.0);
}

}  // namespace

void MetricsManager::AddCollector(MetricsCollector *collector) { collectors_.push_back(collector); }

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
    // 指标线程命名（上限 15 字符）
    pthread_setname_np(pthread_self(), "test_metrics");

    // 基线取启动时刻累计值，首个窗口覆盖启动以来的全部增量
    MetricsTotals last = AggregateTotals();
    int p99ElapsedSecs = 0;
    while (running_.load(std::memory_order_relaxed)) {
        // 分片睡眠到下一个汇总点，停止请求在分片时间内响应
        for (int slept = 0; slept < kMetricsIntervalMs; slept += kMetricsSleepSliceMs) {
            if (!running_.load(std::memory_order_relaxed)) { return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(kMetricsSleepSliceMs));
        }
        const MetricsTotals current = AggregateTotals();
        OutputWindow(last, current);
        last = current;
        // P99 分位行按独立周期打印（p99_interval_s，0 禁用；与 1s 窗口行互不影响）
        if (p99IntervalSecs_ > 0) {
            ++p99ElapsedSecs;
            if (p99ElapsedSecs >= p99IntervalSecs_) {
                p99ElapsedSecs = 0;
                OutputP99();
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

MetricsSnapshot MetricsManager::CollectSnapshot() const
{
    MetricsSnapshot snapshot;
    for (const MetricsCollector *collector : collectors_) {
        snapshot.totals += collector->GetTotals();
        collector->AppendLatencySamplesUs(snapshot.latencySamplesUs);
    }
    snapshot.uptimeSecs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime_).count();
    return snapshot;
}

void MetricsManager::OutputWindow(const MetricsTotals &last, const MetricsTotals &current) const
{
    // 窗口增量（先聚合后差分，与逐执行器差分再聚合等价）
    MetricsTotals window = current;
    window -= last;

    // 窗口速率：IOPS 与流量按名义周期秒折算；TTFT 与错误率按窗口内样本计算，无样本时占位 "-"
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
    // 分接口行（窗口内有增量的接口才输出；exist/delete 无载荷仅 IOPS 有意义，流量恒 0）
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (window.opsByOp[op] == 0) { continue; }
        LOG_INFO("Scheduler metrics [{}s]: {} IOPS={:.0f} traffic={}/s", kMetricsIntervalMs / 1000,
                 kOpNames[op], static_cast<double>(window.opsByOp[op]) / seconds,
                 FormatBytes(static_cast<double>(window.bytesByOp[op]) / seconds));
    }
}

void MetricsManager::OutputP99() const
{
    const MetricsSnapshot snapshot = CollectSnapshot();
    std::vector<std::uint32_t> all;
    std::string parts[kOpTypeCount];
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        // 样本副本参与排序（快照只读），总口径合并用副本内容
        std::vector<std::uint32_t> samples = snapshot.latencySamplesUs[op];
        std::uint64_t p99 = 0;
        if (!samples.empty()) { p99 = LatencyQuantileUs(samples, 0.99); }
        parts[op] =
            samples.empty() ? std::string("-") : FormatLatency(static_cast<double>(p99) * 1000.0);
        all.insert(all.end(), samples.begin(), samples.end());
    }
    std::uint64_t totalP99 = 0;
    if (!all.empty()) { totalP99 = LatencyQuantileUs(all, 0.99); }
    LOG_INFO("Scheduler latency P99 [{}s]: total={} exist={} put={} get={} delete={}",
             p99IntervalSecs_,
             all.empty() ? std::string("-") : FormatLatency(static_cast<double>(totalP99) * 1000.0),
             parts[static_cast<std::size_t>(OpType::QUERY)],
             parts[static_cast<std::size_t>(OpType::STORE)],
             parts[static_cast<std::size_t>(OpType::LOAD)],
             parts[static_cast<std::size_t>(OpType::DELETE)]);
}

void MetricsManager::OutputTotal() const
{
    const MetricsTotals totals = AggregateTotals();
    const std::string ttft =
        (totals.tasks > 0) ? FormatLatency(static_cast<double>(totals.latencyNs) / totals.tasks)
                           : std::string("-");
    const std::string errorRate =
        (totals.ops > 0)
            ? fmt::format("{:.2f}%", static_cast<double>(totals.errors) / totals.ops * 100.0)
            : std::string("-");
    LOG_INFO(
        "Scheduler metrics total: ops={} traffic={} tasks={} avg TTFT={} error rate={} "
        "notfound={}",
        totals.ops, FormatBytes(static_cast<double>(totals.bytes)), totals.tasks, ttft, errorRate,
        totals.notFound);
    // 分接口行（全程有操作的接口才输出；exist/delete 无载荷，流量恒 0）
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (totals.opsByOp[op] == 0) { continue; }
        LOG_INFO("Scheduler metrics total: {} ops={} traffic={}", kOpNames[op], totals.opsByOp[op],
                 FormatBytes(static_cast<double>(totals.bytesByOp[op])));
    }
}
