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
#include <string>
#include <thread>
#include <vector>
#include "metrics/metrics_collector.h"
#include "metrics/metrics_exporter.h"
#include "metrics/metrics_types.h"

/**
 * 指标管理器：聚合已注册采集器的累计口径，周期输出窗口速率 / P99 分位 / 运行总计，
 * 并提供 Prometheus 聚合快照与抓取端点的启停。
 */
class MetricsManager {
public:
    /** 注册执行器的采集器（不拥有；须先于 Start/StartExporter 完成，生命周期由执行器保证） */
    void AddCollector(MetricsCollector *collector);

    /**
     * 启动指标汇总线程（秒级周期输出窗口指标）
     * @param p99IntervalSecs P99 分位行打印间隔（秒；0 禁用）
     */
    void Start(int p99IntervalSecs);

    /** 停止并回收指标线程（幂等） */
    void Stop();

    /** 输出全部采集器的累计指标总计（运行结束时调用） */
    void OutputTotal() const;

    /**
     * 启动 Prometheus 抓取端点（渲染回调现拉聚合快照，线程安全）
     * @param port 监听端口
     * @param err 失败时的错误描述
     * @return false 端口占用 / 创建失败 / 平台不支持
     */
    bool StartExporter(int port, std::string &err);

    /** 停止抓取端点并回收线程（幂等） */
    void StopExporter();

private:
    /** 指标汇总线程主循环：每秒采样全部采集器累计口径，输出窗口速率 */
    void Loop();

    /** 聚合全部采集器的累计口径 */
    MetricsTotals AggregateTotals() const;

    /** 采集聚合快照（累计口径 + 时延样本合并；Prometheus 渲染输入，线程安全） */
    MetricsSnapshot CollectSnapshot() const;

    /** 输出一个汇总窗口的指标（窗口增量速率：IOPS / 流量 / TTFT / 错误率 / 未命中） */
    void OutputWindow(const MetricsTotals &last, const MetricsTotals &current) const;

    /** 输出时延分位行：总 P99 与分接口 P99（滚动最近样本口径，p99IntervalSecs 秒打印一次） */
    void OutputP99() const;

    /** 已注册的采集器（不拥有） */
    std::vector<MetricsCollector *> collectors_;
    /** 运行起点（uptime 锚点，构造时初始化、Start 重锚） */
    std::chrono::steady_clock::time_point startTime_{std::chrono::steady_clock::now()};
    /** P99 分位行打印间隔（秒；0 禁用） */
    int p99IntervalSecs_{0};
    /** 指标汇总线程与运行标志（false 时线程退出） */
    std::thread loopThread_;
    std::atomic<bool> running_{false};
    /** Prometheus 抓取端点 */
    MetricsExporter exporter_;
};
