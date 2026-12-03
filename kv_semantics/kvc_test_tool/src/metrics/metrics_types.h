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

/** 执行操作类型；枚举值即指标分桶下标（kOpNames 与各 ByOp 数组的下标） */
enum class OpType { QUERY, STORE, LOAD, DELETE };

constexpr std::size_t kOpTypeCount = 4;

const char *const kOpNames[kOpTypeCount] = {"exist", "put", "get", "delete"};

/** 累计指标（自创建起单调递增）：全局标量 + 分接口桶 */
struct MetricsTotals {
    std::uint64_t ops = 0;        // key 级操作总数，全量口径（含未命中与失败）
    std::uint64_t errors = 0;     // 提交/等待失败与 entry 级非 NOT_FOUND 错误
    std::uint64_t notFound = 0;   // NOT_FOUND 观察（流量注入的正常观察结果，非工具失败）
    std::uint64_t bytes = 0;      // 写入+读取 value 流量（成功 entry 口径；查询/删除无载荷）
    std::uint64_t tasks = 0;      // 完成等待的任务数（TTFT 样本数）
    std::uint64_t latencyNs = 0;  // 任务提交→完成时延累计
    std::uint64_t opsByOp[kOpTypeCount] = {};
    std::uint64_t bytesByOp[kOpTypeCount] = {};
    std::uint64_t latencyNsByOp[kOpTypeCount] = {};
    std::uint64_t tasksByOp[kOpTypeCount] = {};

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

    /** 逐字段差（两次快照的窗口增量）；计数单调保证无符号差不回绕 */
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
