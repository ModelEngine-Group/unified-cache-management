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

/** 逐行日志的 ns 回显：数字 nsid 来源时附原始 id，便于与对端/映射表对账 */
std::string NsDisplay(const Request &request)
{
    return request.nsId.empty() ? request.ns : request.ns + ", nsid=" + request.nsId;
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

void BuildAggKeyFields(const Request &request, std::string &rawKeys, std::string &highs,
                       std::string &highLows)
{
    for (std::size_t i = 0; i < request.keys.size(); ++i) {
        const KeyParts parts = (i < request.keyParts.size()) ? request.keyParts[i] : KeyParts{};
        const std::string high = std::to_string(parts.high);
        const std::string rawKey =
            (i < request.rawKeys.size()) ? request.rawKeys[i] : std::string("-");
        if (i != 0) {
            rawKeys += ',';
            highs += ',';
            highLows += ',';
        }
        rawKeys += rawKey;
        highs += rawKey + " " + high;
        highLows += high + " " + std::to_string(parts.low);
    }
}

}  // namespace

void Executor::SetClient(KvClientUtil *client) { client_ = client; }

void Executor::SetAllocator(DeviceAllocator *allocator) { allocator_ = allocator; }

void Executor::SetPerfMode(PerfMode mode) { perfMode_ = mode; }

void Executor::SetStrongConsistency(bool on) { strongConsistency_ = on; }

void Executor::SetDetailValueLimit(std::size_t bytes) { detailValueLimit_ = bytes; }

bool Executor::Submit(OpType op, const Request &request, kv::TaskId &taskId, std::int64_t &startNs,
                      std::string &err)
{
    if (client_ == nullptr) {
        err = "executor has no kv client bound";
        return false;
    }
    bool submitted = false;
    ApiCallTiming timing(metrics_);
    const kv::IoContext options;
    switch (op) {
        case OpType::QUERY:
            submitted = client_->QueryAsync(
                request.ns, request.keys, taskId, options,
                request.prefix ? kv::QueryMode::PREFIX : kv::QueryMode::EXACT, timing, err);
            break;
        case OpType::STORE:
            submitted =
                client_->StoreAsync(request.ns, request.entries, taskId, options, timing, err);
            break;
        case OpType::LOAD:
            if (strongConsistency_) {
                submitted = client_->LoadAsyncWithConsistence(request.ns, request.entries, taskId,
                                                              options, timing, err);
            } else {
                submitted =
                    client_->LoadAsync(request.ns, request.entries, taskId, options, timing, err);
            }
            break;
        case OpType::DELETE:
            submitted =
                client_->DeleteAsync(request.ns, request.keys, taskId, options, timing, err);
            break;
    }
    startNs = timing.startNs;
    const std::size_t entryCount = (op == OpType::QUERY || op == OpType::DELETE)
                                       ? request.keys.size()
                                       : request.entries.size();
    if (timing.endNs != 0) {
        metrics_.RecordStageLatency(op, LatencyStage::SUBMIT, timing.endNs - startNs, entryCount);
    }
    if (!submitted) {
        metrics_.RecordTask(op, entryCount, 0, false, 0);
        metrics_.RecordOutcome(entryCount, 0);
        timing.FinishRecording();
        LOG_ERROR("Executor: task submit failed: {}", err);
        return false;
    }
    return true;
}

bool Executor::Complete(OpType op, const Request &request, kv::TaskId taskId, std::size_t reqIdx,
                        std::int64_t startNs, std::string &err)
{
    kv::TaskResult result;
    ApiCallTiming timing(metrics_);
    const bool waited = client_->Wait(taskId, 0, result, timing, err);
    const std::size_t entryCount = (op == OpType::QUERY || op == OpType::DELETE)
                                       ? request.keys.size()
                                       : request.entries.size();
    if (timing.endNs != 0) {
        metrics_.RecordStageLatency(op, LatencyStage::WAIT, timing.endNs - timing.startNs,
                                    entryCount);
    }
    if (!waited) {
        metrics_.RecordTask(op, entryCount, 0, false, 0);
        metrics_.RecordOutcome(entryCount, 0);
        timing.FinishRecording();
        LOG_ERROR("Executor: task wait failed: {}", err);
        return false;
    }
    const std::int64_t latencyNs = timing.endNs - startNs;
    switch (op) {
        case OpType::QUERY: return FinishQuery(request, reqIdx, result, latencyNs, timing, err);
        case OpType::STORE: return FinishStore(request, reqIdx, result, latencyNs, timing, err);
        case OpType::LOAD: return FinishLoad(request, reqIdx, result, latencyNs, timing, err);
        case OpType::DELETE: return FinishDelete(request, reqIdx, result, latencyNs, timing, err);
    }
    err = "unknown op type";
    return false;
}

bool Executor::FinishQuery(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                           std::int64_t latencyNs, ApiCallTiming &timing, std::string &err)
{
    (void)err;  // 签名与其余 Finish 统一；query 完成路径无工具链失败场景
    const std::vector<kv::CacheKey> &keys = request.keys;
    metrics_.RecordTask(OpType::QUERY, keys.size(), 0, true, latencyNs);

    // 任务级失败或结果缺失：观察记录，不算工具链失败（无可信逐 key 数据，不写明细）。
    // 精确模式校验位图完整性；前缀模式校验长度值域（超范围判 invalid，防 found 下溢，
    // 后端异常值显式暴露而非静默截断）
    if (!result.status.ok() || !result.queryResult.has_value() ||
        (request.prefix ? result.queryResult->matchedKeyCount > keys.size()
                        : result.queryResult->exists.size() != keys.size())) {
        metrics_.RecordOutcome(keys.size(), 0);
        timing.FinishRecording();
        LOG_ERROR("Executor: query result invalid, task status code={}",
                  static_cast<int>(result.status.code));
        return true;
    }

    // found 口径两模式等值：前缀取接口返回的前缀命中数（无位图可数）
    std::uint64_t found = 0;
    if (request.prefix) {
        found = result.queryResult->matchedKeyCount;
    } else {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (result.queryResult->exists[i] != 0) { ++found; }
        }
    }
    metrics_.RecordOutcome(0, keys.size() - found);
    timing.FinishRecording();

    WriteExistLog(request, reqIdx, result);
    const std::uint64_t notFound = keys.size() - found;
    // notfound 是观察指标：ERROR 仅为醒目；常规汇总走 DEBUG（默认 info 级不刷屏）
    if (notFound != 0) {
        LOG_ERROR("Executor: query {} keys, {} found, {} not found", keys.size(), found, notFound);
    } else {
        LOG_DEBUG("Executor: query {} keys, {} found, {} not found", keys.size(), found, notFound);
    }
    return true;
}

bool Executor::FinishStore(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                           std::int64_t latencyNs, ApiCallTiming &timing, std::string &err)
{
    const std::vector<kv::KVBuffer> &entries = request.entries;

    // entry 级失败计数为观察口径；流量只计成功 entry 字节
    const std::size_t failed = CountFailed(result, entries.size());
    const std::uint64_t successBytes = SumOkBytes(result, entries);
    metrics_.RecordTask(OpType::STORE, entries.size(), successBytes, true, latencyNs);
    metrics_.RecordOutcome(failed, 0);
    timing.FinishRecording();
    if (failed != 0) { LogTaskResult(result, "store"); }

    if (!WritePutGetLog(request, reqIdx, result, "put", err)) {
        return false;
    }  // 读回失败=工具链失败
    LOG_DEBUG("Executor: stored {} entries, {} failed", entries.size(), failed);
    return true;
}

bool Executor::FinishLoad(const Request &request, std::size_t reqIdx, const kv::TaskResult &result,
                          std::int64_t latencyNs, ApiCallTiming &timing, std::string &err)
{
    const std::vector<kv::KVBuffer> &entries = request.entries;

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
        }
    } else {
        successBytes = SumBytes(entries);
    }
    metrics_.RecordTask(OpType::LOAD, entries.size(), successBytes, true, latencyNs);
    metrics_.RecordOutcome(failed, notFound);
    timing.FinishRecording();
    if (failed != 0) { LogTaskResult(result, "load"); }

    if (!WritePutGetLog(request, reqIdx, result, "get", err)) { return false; }

    // notfound 是观察指标：ERROR 仅为醒目；常规汇总走 DEBUG（默认 info 级不刷屏）
    if (notFound != 0) {
        LOG_ERROR("Executor: load {} entries, {} not found, {} failed", entries.size(), notFound,
                  failed);
    } else {
        LOG_DEBUG("Executor: load {} entries, {} not found, {} failed", entries.size(), notFound,
                  failed);
    }
    return true;
}

bool Executor::WritePutGetLog(const Request &request, std::size_t reqIdx,
                              const kv::TaskResult &result, const char *opcode, std::string &err)
{
    const bool isGet = std::string(opcode) == "get";
    // 任务级状态码（单值）：entry 级状态走行内 key code 字段；entryStatus 缺失时兼作逐 entry 回退码
    const int batchCode = static_cast<int>(result.status.code);
    const std::string batchCodeStr = std::to_string(batchCode);

    const std::vector<kv::KVBuffer> &entries = request.entries;

    // 行首请求编号：input 中的顺序编号（与主日志 task N 失败记录同源），任务内每行重复保持行自包含
    const std::string idPrefix = "id(" + std::to_string(reqIdx) + "), ";

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const int entryCode = (i < result.entryStatus.size())
                                  ? static_cast<int>(result.entryStatus[i].code)
                                  : batchCode;

        // perf 模式仅打印失败请求（含未命中），成功跳过
        if (perfMode_ != PerfMode::OFF && batchCode == 0 && entryCode == 0) { continue; }

        const KeyParts parts = (i < request.keyParts.size()) ? request.keyParts[i] : KeyParts{};
        const std::string rawKey =
            (i < request.rawKeys.size()) ? request.rawKeys[i] : std::string("-");
        const std::string keyHighStr = std::to_string(parts.high);
        const std::string offsetStr = std::to_string(entries[i].offset);
        const std::size_t len = rawKey.size() + offsetStr.size();  // 两十进制串位数和，纯显示用途

        const bool entryOk =
            (i < result.entryStatus.size()) ? result.entryStatus[i].ok() : result.status.ok();

        // on_high 跳过数据读回；其余模式的已打印明细沿用缓冲读回逻辑。
        std::string value = "-";
        std::string tail = "-";
        const kv::MemoryRegion &region = entries[i].buffer.region;
        const std::size_t blockLen = static_cast<std::size_t>(region.size);
        const std::size_t valueBytes = blockLen;
        std::size_t headLen = valueBytes;
        if (detailValueLimit_ != 0) { headLen = std::min(headLen, detailValueLimit_); }
        const std::size_t tailLen = std::min<std::size_t>(8, blockLen);
        if (perfMode_ != PerfMode::ON_HIGH && (isGet || entryOk) &&
            (headLen != 0 || tailLen != 0)) {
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
        const std::string line = idPrefix + "(" + std::string(opcode) + "), ns (" +
                                 NsDisplay(request) + "), return batch code (" + batchCodeStr +
                                 "), key code (" + std::to_string(entryCode) + "), inputkey (" +
                                 rawKey + "), key+offset (" + rawKey + " " + offsetStr +
                                 "), offset (" + offsetStr + "), len (" + std::to_string(len) +
                                 "), tail (" + tail + "), value (" + value + "), key_high2_low8 (" +
                                 keyHighStr + " " + std::to_string(parts.low) + ")";
        if (isGet) {
            LOG_INFO_GET("{}", line);
        } else {
            LOG_INFO_OTHER("{}", line);
        }
    }
    return true;
}

void Executor::WriteExistLog(const Request &request, std::size_t reqIdx,
                             const kv::TaskResult &result)
{
    // perf 模式仅打印失败请求（精确模式：任一 key 未存在；前缀模式：前缀断点）
    if (perfMode_ != PerfMode::OFF) {
        const bool allHit =
            request.prefix
                ? result.queryResult->matchedKeyCount >= request.keys.size()
                : std::all_of(result.queryResult->exists.begin(), result.queryResult->exists.end(),
                              [](std::uint8_t hit) { return hit != 0; });
        if (allHit) { return; }
    }

    std::string rawKeys;
    std::string highs;
    std::string highLows;
    BuildAggKeyFields(request, rawKeys, highs, highLows);
    // 精确模式才有逐 key 位图：exist_result 与 all_block_ids 逗号分隔位置一一对应
    // （FinishQuery 已校验 size 相等）；前缀模式接口只返回前缀长度，无该字段
    std::string tail;
    if (!request.prefix) {
        std::string exists;
        std::uint64_t hitCount = 0;
        for (std::size_t i = 0; i < request.keys.size(); ++i) {
            if (i != 0) { exists += ','; }
            const bool hit = result.queryResult->exists[i] != 0;
            exists += hit ? '1' : '0';
            if (hit) { ++hitCount; }
        }
        // exist_count_from_tool 为工具侧派生值（接口无总数出参、kvclient 未透传），
        // _from_tool 标记来源；数数在 RecordTask 延迟采样之后，不计入延迟统计
        tail = " exist_result [" + exists + "] exist_count_from_tool (" + std::to_string(hitCount) +
               ")";
    }
    const std::string line =
        "id(" + std::to_string(reqIdx) + "), (exist), ns (" + NsDisplay(request) + "), prefix (" +
        (request.prefix ? "true" : "false") + "), all_block_ids[" + rawKeys + "] key_high[" +
        highs + "] prefix_hit_len (" + std::to_string(result.queryResult->matchedKeyCount) + ")" +
        tail + " key_high2_low8[" + highLows + "]";
    LOG_INFO_OTHER("{}", line);
}

void Executor::WriteDeleteLog(const Request &request, std::size_t reqIdx, std::uint64_t notFound,
                              std::uint64_t failed, std::uint64_t deleted,
                              const std::string &deleteResult)
{
    // perf 模式仅打印失败请求
    if (perfMode_ != PerfMode::OFF && notFound == 0 && failed == 0) { return; }

    std::string rawKeys;
    std::string highs;
    std::string highLows;
    BuildAggKeyFields(request, rawKeys, highs, highLows);
    const std::string line = "id(" + std::to_string(reqIdx) + "), (delete), ns (" +
                             NsDisplay(request) + "), all_block_ids[" + rawKeys + "] key_high[" +
                             highs + "] delete_result [" + deleteResult +
                             "] delete_count_from_tool (" + std::to_string(deleted) +
                             ") key_high2_low8[" + highLows + "]";
    LOG_INFO_OTHER("{}", line);
}

bool Executor::FinishDelete(const Request &request, std::size_t reqIdx,
                            const kv::TaskResult &result, std::int64_t latencyNs,
                            ApiCallTiming &timing, std::string &err)
{
    (void)err;  // 签名与其余 Finish 统一；delete 完成路径无工具链失败场景
    const std::vector<kv::CacheKey> &keys = request.keys;
    metrics_.RecordTask(OpType::DELETE, keys.size(), 0, true, latencyNs);

    // entry 级分类优先；entryStatus 为空（任务未到 entry 层）时按任务级整体归类
    std::uint64_t notFound = 0;
    std::uint64_t failed = 0;
    std::uint64_t deleted = 0;
    // delete_result 与 all_block_ids 一一对应：1=删除成功，不存在与失败均为 0（两者区分见
    // DEBUG 汇总行与 metrics，位图只表达"是否删掉"，与 exist_result 的 1/0 形态对齐）
    std::string deleteResult;
    const auto appendResult = [&deleteResult](bool ok) {
        if (!deleteResult.empty()) { deleteResult += ','; }
        deleteResult += ok ? '1' : '0';
    };
    if (!result.entryStatus.empty()) {
        const std::size_t count = std::min(result.entryStatus.size(), keys.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (result.entryStatus[i].ok()) {
                ++deleted;
            } else if (IsNotFound(result.entryStatus[i])) {
                ++notFound;
            } else {
                ++failed;
            }
            appendResult(result.entryStatus[i].ok());
        }
        if (result.entryStatus.size() < keys.size()) {
            failed += keys.size() - result.entryStatus.size();
        }
        for (std::size_t i = count; i < keys.size(); ++i) { appendResult(false); }
    } else if (!result.status.ok()) {
        if (IsNotFound(result.status)) {
            notFound = keys.size();
        } else {
            failed = keys.size();
        }
        for (std::size_t i = 0; i < keys.size(); ++i) { appendResult(false); }
    } else {
        // entryStatus 为空且任务级成功：理论不可达的防御分支，计数与位图按全量成功对齐
        deleted = keys.size();
        for (std::size_t i = 0; i < keys.size(); ++i) { appendResult(true); }
    }
    metrics_.RecordOutcome(failed, notFound);
    timing.FinishRecording();
    if (failed != 0) { LogTaskResult(result, "delete"); }

    WriteDeleteLog(request, reqIdx, notFound, failed, deleted, deleteResult);
    LOG_DEBUG("Executor: delete {} keys, {} not found, {} failed", keys.size(), notFound, failed);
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
