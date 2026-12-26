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
#include <string>
#include <vector>
#include "kv_client.h"
#include "metrics/metrics_collector.h"
#include "utils/config_util.h"

class KvClientUtil;
class DeviceAllocator;
struct Request;
struct ApiCallTiming;

/** 客户端测试执行器：观察结果（NOT_FOUND、回读不一致等）只计数不构成失败，false 仅表示工具链失败 */
class Executor {
public:
    void SetClient(KvClientUtil *client);           // 不拥有，生命周期由调用方保证
    void SetAllocator(DeviceAllocator *allocator);  // 不拥有；读回缓冲经其 D2H 拷回
    void SetPerfMode(PerfMode mode);
    void SetStrongConsistency(bool on);           // on：本进程 load 走 LoadAsyncWithConsistence
    void SetDetailValueLimit(std::size_t bytes);  // 0 不截断

    /**
     * 提交阶段：异步提交并带出 taskId。提交失败已按任务失败记录（RecordTask）。
     * 调用方须保证 request（含其引用的 value 缓冲块）存活到 Complete 返回。
     */
    bool Submit(OpType op, const Request &request, kv::TaskId &taskId, std::int64_t &startNs,
                std::string &err);
    /**
     * 完成阶段：按 taskId 等待结果并做分类记录与明细日志；startNs 取提交前时刻
     * （任务时延含在飞排队时间）。等待失败已按任务失败记录。reqIdx 为请求在 input
     * 中的顺序编号（0 起、不含 sleep），随明细日志 id 字段输出，与主日志 task N 失败
     * 记录同源。
     */
    bool Complete(OpType op, const Request &request, kv::TaskId taskId, std::size_t reqIdx,
                  std::int64_t startNs, std::string &err);
    MetricsCollector &GetMetricsCollector() { return metrics_; }

private:
    bool FinishQuery(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                     std::int64_t latencyNs, ApiCallTiming &timing, std::string &err);
    bool FinishStore(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                     std::int64_t latencyNs, ApiCallTiming &timing, std::string &err);
    bool FinishLoad(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                    std::int64_t latencyNs, ApiCallTiming &timing, std::string &err);

    /**
     * put/get 明细日志（每 entry 一行，id(请求序号) + 字段名(值) 形式）：get 无论 entry 状态
     * 读回缓冲（预填哨兵串即"没读到数据"标记），put 仅成功 entry 读回；on_high 时 value/tail 为 "-"
     */
    bool WritePutGetLog(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                        const char *opcode, std::string &err);

    void WriteExistLog(const Request &request, std::size_t reqIdx,
                       const kv::TaskResult &result);  // 调用侧保证尺寸匹配
    void WriteDeleteLog(const Request &request, std::size_t reqIdx, std::uint64_t notFound,
                        std::uint64_t failed, std::uint64_t deleted,
                        const std::string &deleteResult);
    bool FinishDelete(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                      std::int64_t latencyNs, ApiCallTiming &timing, std::string &err);

    static bool IsNotFound(const kv::Status &status);  // "目标 key 无数据"观察，非工具失败
    // 任务级失败按全部 entry 计，entryStatus 缺失的差额也按失败计
    static std::size_t CountFailed(const kv::TaskResult &result, std::size_t entryCount);
    static std::uint64_t SumBytes(const std::vector<kv::KVBuffer> &entries);
    static std::uint64_t SumOkBytes(const kv::TaskResult &result,  // entryStatus 缺失按任务级归类
                                    const std::vector<kv::KVBuffer> &entries);

    KvClientUtil *client_{nullptr};        // 不拥有
    DeviceAllocator *allocator_{nullptr};  // 不拥有
    PerfMode perfMode_{PerfMode::OFF};
    bool strongConsistency_{false};
    std::size_t detailValueLimit_{1024};
    MetricsCollector metrics_;
};
