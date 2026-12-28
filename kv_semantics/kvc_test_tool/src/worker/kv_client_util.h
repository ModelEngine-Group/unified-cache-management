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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "kv_client.h"

class MetricsCollector;

struct ApiCallTiming {
    explicit ApiCallTiming(MetricsCollector &collector) : collector_(collector) {}
    ~ApiCallTiming() { FinishRecording(); }
    ApiCallTiming(const ApiCallTiming &) = delete;
    ApiCallTiming &operator=(const ApiCallTiming &) = delete;

    void MarkReturn();
    void FinishRecording();

    std::int64_t startNs{0};
    std::int64_t endNs{0};

private:
    MetricsCollector &collector_;
    bool recording_{false};
};

/** kv client 工具封装：配置加载、客户端生命周期、内存区域注册与异步 IO 提交/等待 */
class KvClientUtil {
public:
    bool Init(const std::string &confPath, std::string &err);
    void Shutdown();

    bool RegisterRegions(const std::vector<kv::MemoryRegion> &regions,
                         std::vector<kv::RegisteredMemory> &registered,
                         std::string &err);  // 成功后逐项对应
    bool UnregisterRegions(const std::vector<kv::RegisteredMemory> &regions,
                           std::string &err);  // 在途任务引用的区域须先等任务完成

    bool StoreAsync(const std::string &kvns, const std::vector<kv::KVBuffer> &entries,
                    kv::TaskId &taskId, const kv::IoContext &options, ApiCallTiming &timing,
                    std::string &err);
    bool LoadAsync(const std::string &kvns, const std::vector<kv::KVBuffer> &entries,
                   kv::TaskId &taskId, const kv::IoContext &options, ApiCallTiming &timing,
                   std::string &err);
    bool LoadAsyncWithConsistence(const std::string &kvns, const std::vector<kv::KVBuffer> &entries,
                                  kv::TaskId &taskId, const kv::IoContext &options,
                                  ApiCallTiming &timing, std::string &err);
    bool QueryAsync(const std::string &kvns, const std::vector<kv::CacheKey> &keys,
                    kv::TaskId &taskId, const kv::IoContext &options, kv::QueryMode queryMode,
                    ApiCallTiming &timing, std::string &err);
    bool DeleteAsync(const std::string &kvns, const std::vector<kv::CacheKey> &keys,
                     kv::TaskId &taskId, const kv::IoContext &options, ApiCallTiming &timing,
                     std::string &err);

    /**
     * 阻塞等待任务完成（全链路唯一阻塞点），超时也会消费任务
     * @return false 仅当等待本身失败（超时/任务不存在）；PARTIAL_FAILED 等数据结果随
     *         result 带出且返回 true，由调用方分类观察
     */
    bool Wait(kv::TaskId taskId, std::uint64_t timeoutMs, kv::TaskResult &result,
              ApiCallTiming &timing, std::string &err);

    kv::KvClient *Get() const { return client_.get(); }  // 未初始化时为 nullptr

private:
    std::unique_ptr<kv::KvClient> client_;
    bool initialized_{false};  // Init 置位、Shutdown 复位
};
