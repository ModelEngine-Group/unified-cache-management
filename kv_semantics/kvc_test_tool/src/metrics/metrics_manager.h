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
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>
#include "metrics/metrics_collector.h"
#include "metrics/metrics_exporter.h"
#include "metrics/metrics_types.h"
#include "metrics/rdma_traffic.h"

/** 指标管理器：聚合已注册采集器，周期输出窗口速率 / 时延分位 / 运行汇总，并提供
 * Prometheus 快照与抓取端点 */
class MetricsManager {
public:
    void AddCollector(MetricsCollector *collector);  // 不拥有；须先于 Start/StartExporter 完成
    /** p99IntervalSecs 秒打一次分位行，0 禁用；rdmaDevice 空串自动探测，RDMA 不可用降级 */
    void Start(int p99IntervalSecs, const std::string &rdmaDevice, int rdmaDevicePort);
    void SetClientId(
        const std::string &clientId);  // exporter 全部指标追加 client_id 标签；空串不输出
    void Stop();                       // 幂等
    void OutputTotal() const;
    bool StartExporter(int port, std::string &err);
    void StopExporter();  // 幂等

private:
    void Loop();
    MetricsTotals AggregateTotals() const;
    LatencyHistogram AggregateHistogram() const;
    MetricsSnapshot CollectSnapshot() const;  // 线程安全
    void OutputWindow(const MetricsTotals &last, const MetricsTotals &current) const;
    void OutputLatencyPercentiles() const;
    void CollectWindowRdma();  // 指标线程独占：更新 RDMA 累计/峰值与最近窗口带宽

    std::vector<MetricsCollector *> collectors_;  // 不拥有
    std::string clientId_;                        // StartExporter 前设置；空串时输出不带标签
    std::chrono::steady_clock::time_point startTime_{std::chrono::steady_clock::now()};
    int p99IntervalSecs_{0};  // 0 禁用
    // RDMA：计数器由指标线程独占读，累计值原子发布给 exporter 线程；窗口值仅指标线程访问
    RdmaTrafficSource rdmaSource_;
    std::uint64_t rdmaBaselineXmit_{0};
    std::uint64_t rdmaBaselineRcv_{0};
    std::uint64_t rdmaLastXmit_{0};
    std::uint64_t rdmaLastRcv_{0};
    std::uint64_t rdmaPeakWindowXmitBps_{0};
    std::uint64_t rdmaPeakWindowRcvBps_{0};
    std::uint64_t peakWindowOps_{0};  // 1s 窗口最大 key 级操作数
    std::uint64_t rdmaWindowXmitBps_{0};
    std::uint64_t rdmaWindowRcvBps_{0};
    bool rdmaWindowPresent_{false};
    std::atomic<std::uint64_t> rdmaXmitBytes_{0};  // 启动基线起的累计
    std::atomic<std::uint64_t> rdmaRcvBytes_{0};
    std::thread loopThread_;
    std::atomic<bool> running_{false};
    MetricsExporter exporter_;
};
