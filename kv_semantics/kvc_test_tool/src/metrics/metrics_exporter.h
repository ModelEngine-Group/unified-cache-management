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
 * SOFTWARE. */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#include "metrics/metrics_types.h"

struct RollingLatencyStats {
    double avgNs = 0.0;
    std::uint64_t quantilesNs[kLatencyQuantileCount] = {};
};

struct RollingLatencyPair {
    RollingLatencyStats io;
    RollingLatencyStats batch;
};

/** 一次排序计算 IO 加权及 batch 粒度的均值和分位 */
bool ComputeRollingLatencyStats(std::vector<LatencySample> &samples, RollingLatencyPair &stats);

/** 聚合指标快照（调度器启动以来的累计口径，Prometheus 文本渲染输入） */
struct MetricsSnapshot {
    MetricsTotals totals;
    LatencySnapshot latencies[kLatencyStageCount];
    std::string clientId;  // kv client 实例标识（conf 键 client.clientId），空串不输出标签
    double uptimeSecs = 0.0;
};

std::string RenderPrometheusText(MetricsSnapshot snapshot);
std::string RenderWindowPrometheusText(const WindowMetrics &window, std::int64_t endMs,
                                       const std::string &clientId);

/**
 * 极简 Prometheus 抓取端点（HTTP/1.1 GET /metrics，pull 模式）：单线程 accept 循环、
 * 每连接读取请求行后回响应并关闭，render 回调按路径返回累计指标或缓存快照。
 * 非 POSIX 平台（_WIN32）编译为空回退（Start 返回失败并说明不支持）
 */
class MetricsExporter {
public:
    bool Start(std::function<std::string(bool)> render, int port,
               std::string &err);  // false=端口占用/创建失败/平台不支持
    void Stop();                   // 幂等

    MetricsExporter() = default;
    ~MetricsExporter();
    MetricsExporter(const MetricsExporter &) = delete;
    MetricsExporter &operator=(const MetricsExporter &) = delete;

private:
    void AcceptLoop();

    std::function<std::string(bool)> render_;
    int listenFd_{-1};
    std::thread acceptThread_;
    std::atomic<bool> running_{false};
};
