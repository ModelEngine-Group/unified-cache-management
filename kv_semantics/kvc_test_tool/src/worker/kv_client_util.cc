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

#include "worker/kv_client_util.h"
#include <chrono>
#include "log/logger_manager.h"
#include "metrics/metrics_collector.h"

namespace {
std::int64_t CurrentNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void ApiCallTiming::MarkReturn()
{
    collector_.BeginApiReturn();
    endNs = CurrentNs();
    collector_.SelectWindow(endNs);
    recording_ = true;
}

void ApiCallTiming::FinishRecording()
{
    if (!recording_) { return; }
    collector_.EndApiReturn();
    recording_ = false;
}

bool KvClientUtil::Init(const std::string &confPath, std::string &err)
{
    kv::KvClientConfig config;
    kv::Status status = kv::KvClientConfig::LoadFromFile(confPath, config);
    if (!status.ok()) {
        err = "kv client config load failed: " + status.message;
        return false;
    }

    // 工厂按 config.backend 分派实现（不写即缺省 ASU 传输路径，与无参版行为一致）；
    // 选 NIDS 须在 conf 文件里显式写 client.backend=nids——LoadFromFile 整体替换 config
    client_ = kv::CreateKvClient(config);
    status = client_->Init(config);
    if (!status.ok()) {
        err = "kv client init failed: " + status.message;
        client_.reset();
        return false;
    }
    initialized_ = true;
    return true;
}

void KvClientUtil::Shutdown()
{
    if (client_ == nullptr) { return; }
    kv::Status status = client_->Shutdown();
    if (!status.ok()) { LOG_WARN("kv client shutdown error: {}", status.message); }
    client_.reset();
    initialized_ = false;
}

bool KvClientUtil::RegisterRegions(const std::vector<kv::MemoryRegion> &regions,
                                   std::vector<kv::RegisteredMemory> &registered, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    if (regions.empty()) { return true; }
    kv::Status status = client_->RegisterRegions(regions, registered);
    if (!status.ok()) {
        err = "register memory regions failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::UnregisterRegions(const std::vector<kv::RegisteredMemory> &regions,
                                     std::string &err)
{
    if (regions.empty()) { return true; }
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    kv::Status status = client_->UnregisterRegions(regions);
    if (!status.ok()) {
        err = "unregister memory regions failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::StoreAsync(const std::string &kvns, const std::vector<kv::KVBuffer> &entries,
                              kv::TaskId &taskId, const kv::IoContext &options,
                              ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->StoreAsync(kvns, entries, taskId, options);
    timing.MarkReturn();
    if (!status.ok()) {
        err = "store task submit failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::LoadAsync(const std::string &kvns, const std::vector<kv::KVBuffer> &entries,
                             kv::TaskId &taskId, const kv::IoContext &options,
                             ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->LoadAsync(kvns, entries, taskId, options);
    timing.MarkReturn();
    if (!status.ok()) {
        err = "load task submit failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::LoadAsyncWithConsistence(const std::string &kvns,
                                            const std::vector<kv::KVBuffer> &entries,
                                            kv::TaskId &taskId, const kv::IoContext &options,
                                            ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->LoadAsyncWithConsistence(kvns, entries, taskId, options);
    timing.MarkReturn();
    if (!status.ok()) {
        err = "consistence load task submit failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::QueryAsync(const std::string &kvns, const std::vector<kv::CacheKey> &keys,
                              kv::TaskId &taskId, const kv::IoContext &options,
                              kv::QueryMode queryMode, ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->QueryAsync(kvns, keys, taskId, options, queryMode);
    timing.MarkReturn();
    if (!status.ok()) {
        err = "query task submit failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::DeleteAsync(const std::string &kvns, const std::vector<kv::CacheKey> &keys,
                               kv::TaskId &taskId, const kv::IoContext &options,
                               ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->DeleteAsync(kvns, keys, taskId, options);
    timing.MarkReturn();
    if (!status.ok()) {
        err = "delete task submit failed: " + status.message;
        return false;
    }
    return true;
}

bool KvClientUtil::Wait(kv::TaskId taskId, std::uint64_t timeoutMs, kv::TaskResult &result,
                        ApiCallTiming &timing, std::string &err)
{
    if (!initialized_) {
        err = "kv client not initialized";
        return false;
    }
    timing.startNs = CurrentNs();
    kv::Status status = client_->Wait(taskId, timeoutMs, result);
    timing.MarkReturn();
    // 底层 Wait 的返回值即任务级结果状态：等待本身失败仅限超时与任务不存在，
    // 其余非 OK（如 PARTIAL_FAILED）是任务数据结果，交由调用方在 result 中分类观察
    if (status.code == kv::StatusCode::TIMEOUT || status.code == kv::StatusCode::TASK_NOT_FOUND) {
        err = "wait task completion failed: " + status.message;
        return false;
    }
    return true;
}
