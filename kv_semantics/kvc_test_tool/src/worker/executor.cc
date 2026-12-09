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

#include "worker/executor.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fmt/format.h>
#include <string>
#include <vector>
#include "log/logger_manager.h"
#include "request/request.h"
#include "worker/device_allocator.h"
#include "worker/kv_client_util.h"

namespace {

std::int64_t CurrentNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/** input 的 ns 直接填 IoOptions.kvns：协议帧 namespace id 由 kv client 哈希派生（与对端 view
 * 同口径） */
kv::IoOptions MakeIoOptions(const Request &request)
{
    kv::IoOptions options;
    options.kvns = request.ns;
    return options;
}

void LogTaskResult(const kv::TaskResult &result, const char *opName)
{
    if (!result.status.ok()) {
        LOG_WARN("Executor: {} task status error: code={} message={}", opName,
                 static_cast<int>(result.status.code), result.status.message);
    }
    for (std::size_t i = 0; i < result.entryStatus.size(); ++i) {
        if (!result.entryStatus[i].ok()) {
            LOG_WARN("Executor: {} entry {} status error: code={} message={}", opName, i,
                     static_cast<int>(result.entryStatus[i].code), result.entryStatus[i].message);
        }
    }
}

/** 组装 exist/delete 聚合明细行的两个 key 字段 */
void BuildAggKeyFields(const Request &request, std::string &rawKeys, std::string &highs)
{
    for (std::size_t i = 0; i < request.keys.size(); ++i) {
        const std::uint16_t keyHigh = (i < request.keyHighs.size()) ? request.keyHighs[i] : 0;
        const std::string rawKey =
            (i < request.rawKeys.size()) ? request.rawKeys[i] : std::string("-");
        if (i != 0) {
            rawKeys += ',';
            highs += ',';
        }
        rawKeys += rawKey;
        highs += rawKey + " " + std::to_string(keyHigh);
    }
}

}  // namespace

void Executor::SetClient(KvClientUtil *client) { client_ = client; }

void Executor::SetAllocator(DeviceAllocator *allocator) { allocator_ = allocator; }

void Executor::SetPerfMode(bool perf) { perf_ = perf; }

void Executor::SetDetailValueLimit(std::size_t bytes) { detailValueLimit_ = bytes; }

bool Executor::Execute(OpType op, const Request &request, std::string &err)
{
    if (client_ == nullptr) {
        err = "executor has no kv client bound";
        return false;
    }
    switch (op) {
        case OpType::QUERY: return QueryAndRecord(request, err);
        case OpType::STORE: return StoreAndRecord(request, err);
        case OpType::LOAD: return LoadAndRecord(request, err);
        case OpType::DELETE: return DeleteAndRecord(request, err);
    }
    err = "unknown op type";
    return false;
}

bool Executor::QueryAndRecord(const Request &request, std::string &err)
{
    const std::vector<kv::CacheKey> &keys = request.keys;
    kv::TaskId taskId = kv::kInvalidTaskId;
    const std::int64_t startNs = CurrentNs();
    if (!client_->QueryAsync(keys, taskId, MakeIoOptions(request), err)) {
        LOG_ERROR("Executor: query submit failed: {}", err);
        metrics_.RecordTask(OpType::QUERY, keys.size(), 0, false, 0);
        return false;
    }
    kv::TaskResult result;
    if (!client_->Wait(taskId, 0, result, err)) {
        LOG_ERROR("Executor: query wait failed: {}", err);
        metrics_.RecordTask(OpType::QUERY, keys.size(), 0, false, 0);
        return false;
    }
    metrics_.RecordTask(OpType::QUERY, keys.size(), 0, true, CurrentNs() - startNs);

    // 任务级失败或结果缺失：观察记录，不算工具链失败（无可信逐 key 数据，不写明细）
    if (!result.status.ok() || !result.queryResult.has_value() ||
        result.queryResult->exists.size() != keys.size()) {
        LOG_ERROR("Executor: query result invalid, task status code={}",
                  static_cast<int>(result.status.code));
        metrics_.RecordOutcome(keys.size(), 0);
        return true;
    }

    std::uint64_t found = 0;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (result.queryResult->exists[i] != 0) { ++found; }
    }
    metrics_.RecordOutcome(0, keys.size() - found);

    WriteExistLog(request, result);
    const std::uint64_t notFound = keys.size() - found;
    // notfound 是观察指标：ERROR 仅为醒目；perf 模式全命中批次不打 INFO
    if (notFound != 0) {
        LOG_ERROR("Executor: query {} keys, {} found, {} not found", keys.size(), found, notFound);
    } else if (!perf_) {
        LOG_INFO("Executor: query {} keys, {} found, {} not found", keys.size(), found, notFound);
    }
    return true;
}

bool Executor::StoreAndRecord(const Request &request, std::string &err)
{
    const std::vector<kv::KVBuffer> &entries = request.entries;
    kv::TaskId taskId = kv::kInvalidTaskId;
    const std::int64_t startNs = CurrentNs();
    if (!client_->StoreAsync(entries, taskId, MakeIoOptions(request), err)) {
        LOG_ERROR("Executor: store submit failed: {}", err);
        metrics_.RecordTask(OpType::STORE, entries.size(), 0, false, 0);
        return false;
    }
    kv::TaskResult result;
    if (!client_->Wait(taskId, 0, result, err)) {
        LOG_ERROR("Executor: store wait failed: {}", err);
        metrics_.RecordTask(OpType::STORE, entries.size(), 0, false, 0);
        return false;
    }

    // entry 级失败计数为观察口径；流量只计成功 entry 字节
    const std::size_t failed = CountFailed(result, entries.size());
    const std::uint64_t successBytes = SumOkBytes(result, entries);
    metrics_.RecordTask(OpType::STORE, entries.size(), successBytes, true, CurrentNs() - startNs);
    if (failed != 0) { LogTaskResult(result, "store"); }
    metrics_.RecordOutcome(failed, 0);

    if (!WritePutGetLog(request, result, "put", err)) { return false; }  // 读回失败=工具链失败
    if (!perf_ || failed != 0) {
        LOG_INFO("Executor: stored {} entries, {} failed", entries.size(), failed);
    }
    return true;
}

bool Executor::LoadAndRecord(const Request &request, std::string &err)
{
    const std::vector<kv::KVBuffer> &entries = request.entries;
    kv::TaskId taskId = kv::kInvalidTaskId;
    const std::int64_t startNs = CurrentNs();
    if (!client_->LoadAsync(entries, taskId, MakeIoOptions(request), err)) {
        LOG_ERROR("Executor: load submit failed: {}", err);
        metrics_.RecordTask(OpType::LOAD, entries.size(), 0, false, 0);
        return false;
    }
    kv::TaskResult result;
    if (!client_->Wait(taskId, 0, result, err)) {
        LOG_ERROR("Executor: load wait failed: {}", err);
        metrics_.RecordTask(OpType::LOAD, entries.size(), 0, false, 0);
        return false;
    }

    // entry 级分类优先（任务级 PARTIAL_FAILED 时 entryStatus 仍带逐项详情）：
    // 未命中计 notFound、其他计 error；读回内容不做自动比对，由明细日志人工核对
    std::uint64_t notFound = 0;
    std::uint64_t failed = 0;
    std::uint64_t successBytes = 0;
    if (!result.entryStatus.empty()) {
        const std::size_t count = std::min(result.entryStatus.size(), entries.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (result.entryStatus[i].ok()) {
                successBytes += entries[i].buffer.region.size;
                continue;
            }
            if (IsNotFound(result.entryStatus[i])) {
                ++notFound;
            } else {
                ++failed;
            }
        }
        if (result.entryStatus.size() < entries.size()) {  // 缺失差额按失败计
            failed += entries.size() - result.entryStatus.size();
        }
    } else if (!result.status.ok()) {
        // entryStatus 为空（任务未到 entry 层）：按任务级状态整体归类
        if (IsNotFound(result.status)) {
            notFound = entries.size();
        } else {
            failed = entries.size();
            LogTaskResult(result, "load");
        }
    } else {
        successBytes = SumBytes(entries);
    }
    metrics_.RecordTask(OpType::LOAD, entries.size(), successBytes, true, CurrentNs() - startNs);
    metrics_.RecordOutcome(failed, notFound);
    if (failed != 0) { LogTaskResult(result, "load"); }

    if (!WritePutGetLog(request, result, "get", err)) { return false; }

    // notfound 是观察指标：ERROR 仅为醒目；perf 模式无未命中无失败的批次不打 INFO
    if (notFound != 0) {
        LOG_ERROR("Executor: load {} entries, {} not found, {} failed", entries.size(), notFound,
                  failed);
    } else if (!perf_ || failed != 0) {
        LOG_INFO("Executor: load {} entries, {} not found, {} failed", entries.size(), notFound,
                 failed);
    }
    return true;
}

bool Executor::WritePutGetLog(const Request &request, const kv::TaskResult &result,
                              const char *opcode, std::string &err)
{
    const bool isGet = std::string(opcode) == "get";
    const int batchCode = static_cast<int>(result.status.code);  // entryStatus 缺失时代表整批

    const std::vector<kv::KVBuffer> &entries = request.entries;

    // 全部 entry 状态码逗号拼接（任务内逐行重复，保持行自包含）
    std::string batchCodes;
    if (result.entryStatus.empty()) {
        batchCodes = std::to_string(batchCode);
    } else {
        batchCodes.reserve(result.entryStatus.size() * 4);
        for (std::size_t i = 0; i < result.entryStatus.size(); ++i) {
            if (i != 0) { batchCodes += ','; }
            batchCodes += std::to_string(static_cast<int>(result.entryStatus[i].code));
        }
    }

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const int entryCode = (i < result.entryStatus.size())
                                  ? static_cast<int>(result.entryStatus[i].code)
                                  : batchCode;

        // perf 模式仅打印失败请求（含未命中），成功跳过
        if (perf_ && batchCode == 0 && entryCode == 0) { continue; }

        const std::uint16_t keyHigh = (i < request.keyHighs.size()) ? request.keyHighs[i] : 0;
        const std::string rawKey =
            (i < request.rawKeys.size()) ? request.rawKeys[i] : std::string("-");
        const std::string keyHighStr = std::to_string(keyHigh);
        const std::string offsetStr = std::to_string(entries[i].offset);
        const std::size_t len = rawKey.size() + offsetStr.size();  // 两十进制串位数和，纯显示用途

        const bool entryOk =
            (i < result.entryStatus.size()) ? result.entryStatus[i].ok() : result.status.ok();

        // get 总是读回缓冲（哨兵串即"没读到数据"），put 仅成功 entry 读回；均经分配器 D2H
        std::string value = "-";
        std::string tail = "-";
        const kv::MemoryRegion &region = entries[i].buffer.region;
        const std::size_t blockLen = static_cast<std::size_t>(region.size);
        const std::size_t valueBytes = blockLen;
        std::size_t headLen = valueBytes;
        if (detailValueLimit_ != 0) { headLen = std::min(headLen, detailValueLimit_); }
        const std::size_t tailLen = std::min<std::size_t>(8, blockLen);
        if ((isGet || entryOk) && (headLen != 0 || tailLen != 0)) {
            if (allocator_ == nullptr) {
                err = "req log readback requires a device allocator bound";
                return false;
            }
            std::string readErr;
            std::vector<std::uint8_t> head(headLen);
            if (headLen != 0 && !allocator_->Read(head.data(), region.addr, headLen, readErr)) {
                err = "req log entry " + std::to_string(i) + " head read failed: " + readErr;
                return false;
            }
            std::vector<std::uint8_t> tailBuf(tailLen);
            if (tailLen != 0 && !allocator_->Read(tailBuf.data(), region.addr + blockLen - tailLen,
                                                  tailLen, readErr)) {
                err = "req log entry " + std::to_string(i) + " tail read failed: " + readErr;
                return false;
            }
            if (headLen != 0) {
                value.assign(head.begin(), head.end());
                if (valueBytes > headLen) {
                    value += fmt::format("...+{}", valueBytes - headLen);
                }  // 截断标记
            }
            if (tailLen != 0) { tail.assign(tailBuf.begin(), tailBuf.end()); }
        }

        // value/tail 为二进制转字符串，可能含 '{' '}' 字节，必须作参数而非格式串
        const std::string line = "(" + std::string(opcode) + "), ns (" + request.ns +
                                 "), return batch code (" + batchCodes + "), key code (" +
                                 std::to_string(entryCode) + "), inputkey (" + rawKey +
                                 "), key+offset (" + rawKey + " " + keyHighStr + " " + offsetStr +
                                 "), offset (" + offsetStr + "), len (" + std::to_string(len) +
                                 "), tail (" + tail + "), value (" + value + ")";
        if (isGet) {
            LOG_INFO_GET("{}", line);
        } else {
            LOG_INFO_OTHER("{}", line);
        }
    }
    return true;
}

void Executor::WriteExistLog(const Request &request, const kv::TaskResult &result)
{
    // perf 模式仅打印失败请求（任一 key 未存在）
    if (perf_) {
        bool allHit = true;
        for (const auto hit : result.queryResult->exists) {
            if (hit == 0) {
                allHit = false;
                break;
            }
        }
        if (allHit) { return; }
    }

    std::string rawKeys;
    std::string highs;
    BuildAggKeyFields(request, rawKeys, highs);
    const std::string line = "(exist), ns (" + request.ns + "), all_block_ids[" + rawKeys +
                             "] key_high[" + highs + "] prefix_hit_len (" +
                             std::to_string(result.queryResult->prefixHitKeys) + ")";
    LOG_INFO_OTHER("{}", line);
}

void Executor::WriteDeleteLog(const Request &request, std::uint64_t notFound, std::uint64_t failed)
{
    // perf 模式仅打印失败请求
    if (perf_ && notFound == 0 && failed == 0) { return; }

    std::string rawKeys;
    std::string highs;
    BuildAggKeyFields(request, rawKeys, highs);
    const std::string line = "(delete), ns (" + request.ns + "), all_block_ids[" + rawKeys +
                             "] key_high[" + highs + "] prefix_hit_len (-)";
    LOG_INFO_OTHER("{}", line);
}

bool Executor::DeleteAndRecord(const Request &request, std::string &err)
{
    const std::vector<kv::CacheKey> &keys = request.keys;
    kv::TaskId taskId = kv::kInvalidTaskId;
    const std::int64_t startNs = CurrentNs();
    if (!client_->DeleteAsync(keys, taskId, MakeIoOptions(request), err)) {
        LOG_ERROR("Executor: delete submit failed: {}", err);
        metrics_.RecordTask(OpType::DELETE, keys.size(), 0, false, 0);
        return false;
    }
    kv::TaskResult result;
    if (!client_->Wait(taskId, 0, result, err)) {
        LOG_ERROR("Executor: delete wait failed: {}", err);
        metrics_.RecordTask(OpType::DELETE, keys.size(), 0, false, 0);
        return false;
    }
    metrics_.RecordTask(OpType::DELETE, keys.size(), 0, true, CurrentNs() - startNs);

    // entry 级分类优先；entryStatus 为空（任务未到 entry 层）时按任务级整体归类
    std::uint64_t notFound = 0;
    std::uint64_t failed = 0;
    if (!result.entryStatus.empty()) {
        const std::size_t count = std::min(result.entryStatus.size(), keys.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (IsNotFound(result.entryStatus[i])) {
                ++notFound;
            } else if (!result.entryStatus[i].ok()) {
                ++failed;
            }
        }
        if (result.entryStatus.size() < keys.size()) {
            failed += keys.size() - result.entryStatus.size();
        }
    } else if (!result.status.ok()) {
        if (IsNotFound(result.status)) {
            notFound = keys.size();
        } else {
            failed = keys.size();
        }
    }
    metrics_.RecordOutcome(failed, notFound);
    if (failed != 0) { LogTaskResult(result, "delete"); }

    WriteDeleteLog(request, notFound, failed);
    if (!perf_ || notFound != 0 || failed != 0) {
        LOG_INFO("Executor: delete {} keys, {} not found, {} failed", keys.size(), notFound,
                 failed);
    }
    return true;
}

bool Executor::IsNotFound(const kv::Status &status)
{
    // 全部"目标 key 无数据"语义的状态码统一归未命中观察
    switch (status.code) {
        case kv::StatusCode::NOT_FOUND:
        case kv::StatusCode::ENTRY_KEY_NOT_FOUND:
        case kv::StatusCode::ENTRY_DATA_NOT_EXIST:
        case kv::StatusCode::ENTRY_KEY_NOT_EXIST:
        case kv::StatusCode::CQE_KEY_NOT_EXIST: return true;
        default: return false;
    }
}

std::size_t Executor::CountFailed(const kv::TaskResult &result, std::size_t entryCount)
{
    // entry 级优先；entryStatus 为空时按任务级状态整体归类
    if (!result.entryStatus.empty()) {
        std::size_t failed = 0;
        const std::size_t count = std::min(result.entryStatus.size(), entryCount);
        for (std::size_t i = 0; i < count; ++i) {
            if (!result.entryStatus[i].ok()) { ++failed; }
        }
        // entryStatus 数量不足的异常场景，缺失部分按失败计
        if (result.entryStatus.size() < entryCount) {
            failed += entryCount - result.entryStatus.size();
        }
        return std::min(failed, entryCount);
    }
    if (!result.status.ok()) { return entryCount; }
    return 0;
}

std::uint64_t Executor::SumBytes(const std::vector<kv::KVBuffer> &entries)
{
    std::uint64_t bytes = 0;
    for (const auto &entry : entries) { bytes += entry.buffer.region.size; }
    return bytes;
}

std::uint64_t Executor::SumOkBytes(const kv::TaskResult &result,
                                   const std::vector<kv::KVBuffer> &entries)
{
    // entryStatus 缺失：任务级成功视为全部成功，失败视为全部失败
    if (result.entryStatus.empty()) { return result.status.ok() ? SumBytes(entries) : 0; }
    std::uint64_t bytes = 0;
    const std::size_t count = std::min(result.entryStatus.size(), entries.size());
    for (std::size_t i = 0; i < count; ++i) {
        if (result.entryStatus[i].ok()) { bytes += entries[i].buffer.region.size; }
    }
    return bytes;
}
