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

/**
 * 单执行器的指标采集器：任务埋点（RecordTask / RecordOutcome）与快照导出
 * （GetTotals / AppendLatencySamplesUs）；计数为原子量，采集与采样线程并发安全。
 */
class MetricsCollector {
public:
    /** 构造：分接口原子桶清零（atomic 数组不能就地默认初始化），样本环形按容量展开 */
    MetricsCollector();

    /**
     * 埋点一次任务的操作数与流量
     * @param op 操作类型（分接口桶下标）
     * @param entryCount key 级操作数（全量口径，含未命中与失败）
     * @param bytes value 流量字节数（成功 entry 口径，失败/未命中计 0）
     * @param taskCompleted 任务是否完成等待（true 时 latencyNs 计入 TTFT 样本）
     * @param latencyNs 任务提交→完成时延（纳秒）
     */
    void RecordTask(OpType op, std::size_t entryCount, std::uint64_t bytes, bool taskCompleted,
                    std::int64_t latencyNs);

    /** 埋点结果分类计数（失败与未命中观察；与任务埋点独立累加） */
    void RecordOutcome(std::size_t errors, std::size_t notFound);

    /** 获取当前累计指标快照（线程安全，供周期采样与聚合） */
    MetricsTotals GetTotals() const;

    /** 聚集任务级时延样本（微秒）追加到 out 对应 op 桶（多次调用累计，跨执行器聚合用）；
     * 滚动环形只含最近样本，线程安全 */
    void AppendLatencySamplesUs(std::vector<std::uint32_t> (&out)[kOpTypeCount]) const;

private:
    // ---- 埋点计数器（原子变量：执行与采样线程并发安全） ----
    std::atomic<std::uint64_t> ops_{0};
    std::atomic<std::uint64_t> errors_{0};
    std::atomic<std::uint64_t> notFound_{0};
    std::atomic<std::uint64_t> bytes_{0};
    std::atomic<std::uint64_t> tasks_{0};
    std::atomic<std::uint64_t> latencyNs_{0};
    // 分接口桶（下标为 OpType 枚举值；数组 of atomic 不可拷贝，用逐成员数组）
    std::atomic<std::uint64_t> opsByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> bytesByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> latencyNsByOp_[kOpTypeCount];
    std::atomic<std::uint64_t> tasksByOp_[kOpTypeCount];
    // 分接口任务时延样本环形（微秒；写侧为绑定 worker 线程，读侧快照经 samplesMutex_）
    std::vector<std::uint32_t> latencySamples_[kOpTypeCount];
    /** 各接口环形写游标与有效样本数 */
    std::size_t latencySamplePos_[kOpTypeCount] = {0};
    std::size_t latencySampleCount_[kOpTypeCount] = {0};
    /** 样本读写保护（写侧 worker 线程与读侧指标/抓取线程互斥） */
    mutable std::mutex samplesMutex_;
};
