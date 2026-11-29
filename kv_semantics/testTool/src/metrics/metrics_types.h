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

#include <cstddef>
#include <cstdint>

/** 执行操作类型（执行侧词汇；input 侧 OrcOp 到此的映射由 Scheduler 完成）；枚举值即指标分桶下标 */
enum class OpType {
    QUERY,  // 存在性查询（只查记录，不断言）
    STORE,  // 异步写入
    LOAD,   // 异步读取（读回内容经明细日志人工核对）
    DELETE  // 异步删除
};

/** 分桶的操作类型总数（OpType 枚举值范围） */
constexpr std::size_t kOpTypeCount = 4;

/** OpType 枚举值对应的接口名（指标分接口输出与 Prometheus 标签用；下标即枚举值） */
const char *const kOpNames[kOpTypeCount] = {"exist", "put", "get", "delete"};

/** 累计指标（自创建起单调递增）：全局标量 + 分接口桶（下标为 OpType 枚举值） */
struct MetricsTotals {
    /** key 级操作总数（查询/写入/读取/删除的每个 entry 计 1；全量口径，含未命中与失败） */
    std::uint64_t ops = 0;
    /** 失败的操作数（提交/等待失败与 entry 级非 NOT_FOUND 错误） */
    std::uint64_t errors = 0;
    /** NOT_FOUND 观察计数（get/delete 打不存在的 key；流量注入的正常观察结果，非工具失败） */
    std::uint64_t notFound = 0;
    /** 写入 + 读取的 value 流量字节数（成功 entry 口径；查询/删除无载荷不计） */
    std::uint64_t bytes = 0;
    /** 完成等待的任务数（TTFT 样本数，每任务一个样本） */
    std::uint64_t tasks = 0;
    /** 任务提交→完成时延累计（纳秒） */
    std::uint64_t latencyNs = 0;
    /** 分接口操作数（全量口径） */
    std::uint64_t opsByOp[kOpTypeCount] = {};
    /** 分接口流量字节数（成功 entry 口径） */
    std::uint64_t bytesByOp[kOpTypeCount] = {};
    /** 分接口任务时延累计（纳秒） */
    std::uint64_t latencyNsByOp[kOpTypeCount] = {};
    /** 分接口完成任务数（时延样本数） */
    std::uint64_t tasksByOp[kOpTypeCount] = {};

    /** 逐字段累加（聚合多执行器口径用） */
    MetricsTotals &operator+=(const MetricsTotals &other)
    {
        ops += other.ops;
        errors += other.errors;
        notFound += other.notFound;
        bytes += other.bytes;
        tasks += other.tasks;
        latencyNs += other.latencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] += other.opsByOp[i];
            bytesByOp[i] += other.bytesByOp[i];
            latencyNsByOp[i] += other.latencyNsByOp[i];
            tasksByOp[i] += other.tasksByOp[i];
        }
        return *this;
    }

    /** 逐字段差（单调度器两次快照的窗口增量用；单调计数保证无符号差不回绕） */
    MetricsTotals &operator-=(const MetricsTotals &other)
    {
        ops -= other.ops;
        errors -= other.errors;
        notFound -= other.notFound;
        bytes -= other.bytes;
        tasks -= other.tasks;
        latencyNs -= other.latencyNs;
        for (std::size_t i = 0; i < kOpTypeCount; ++i) {
            opsByOp[i] -= other.opsByOp[i];
            bytesByOp[i] -= other.bytesByOp[i];
            latencyNsByOp[i] -= other.latencyNsByOp[i];
            tasksByOp[i] -= other.tasksByOp[i];
        }
        return *this;
    }
};
