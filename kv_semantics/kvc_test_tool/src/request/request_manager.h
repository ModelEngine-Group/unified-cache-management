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
#include <unordered_map>
#include <variant>
#include <vector>
#include "request/request_orc.h"

/** 一个 kv 执行任务：单 key 行（1 条）或一个 batch（多行聚合为一次 kv 任务） */
struct OrcTask {
    OrcOp op{OrcOp::GET};
    std::string ns;      // 经 IoContext.kvns 传给 kv client
    std::string nsId;    // input 原始数字 nsid（置换来源时非空），传递至 Request 供逐行日志回显
    bool prefix{false};  // exist 批头前缀开关：true 前缀匹配，false 精确匹配（缺省）
    std::vector<RequestOrc> entries;
};

/** sleep 暂停步骤：非 kv 操作，不参与 OrcTask / Request 组装 */
struct SleepStep {
    std::uint32_t seconds{0};
};

using FlowStep = std::variant<OrcTask, SleepStep>;

/** 解析 input.txt 全部指令并缓存为步骤序列。解析规则见 input/README.md；非法输入
 *  fail-fast 不跳过不静默；entry 协议约束违规启动即报错（length 不校验 512 对齐，
 *  支持非 512 整数倍下发）；生成式 batch 头（num=N key_random_id=seed）以 seed 初始化
 *  mt19937_64 连续生成 N 条随机 key（同 seed 可复现），批内不允许再出现手工 entry 行 */
class RequestManager {
public:
    bool Load(const std::string &inputPath, std::string &err);
    std::size_t StepCount() const;
    const FlowStep &GetStep(std::size_t index) const;  // index 合法性由调用方保证

    /** 注入 test conf 的 ns_id_to_name 置换表（数字 nsid → ns_name）；Load 前调用 */
    void SetNsIdToName(const std::unordered_map<std::uint64_t, std::string> &map)
    {
        nsIdToName_ = map;
    }

private:
    bool ProcessLine(std::size_t lineNo, const std::string &line, std::string &err);
    bool HandleBatchBody(std::size_t lineNo, const std::string &line,
                         const std::vector<std::string> &tokens, std::string &err);
    bool HandleTopLevel(std::size_t lineNo, const std::string &line,
                        const std::vector<std::string> &tokens, std::string &err);
    void CloseBatch(std::size_t lineNo);  // 空批告警忽略，非空批作为一个任务入序列
    bool BeginBatch(OrcOp op, const std::vector<std::string> &fields, std::size_t lineNo,
                    const std::string &line, std::string &err);
    bool BeginGeneratedBatch(OrcOp op, const std::vector<std::string> &fields, std::size_t lineNo,
                             const std::string &line, std::string &err);
    bool AppendSingleTask(OrcOp op, const std::vector<std::string> &fields, const std::string &line,
                          std::size_t lineNo, std::string &err);
    bool CheckEntry(const RequestOrc &entry, std::size_t lineNo, const std::string &line,
                    std::string &err);  // 协议约束前置校验，不等到运行期任务失败
    bool ResolveNsField(std::string &ns, std::string &nsId, std::size_t lineNo,
                        const std::string &line, std::string &err);
    // 纯数字 ns 视为 nsid，查表置换为 ns_name；nsId 出参回写原始数字串（非数字来源置空）

    std::vector<FlowStep> steps_;
    bool inBatch_{false};         // 批聚合中（batch 头置位，/batch 复位）
    bool batchGenerated_{false};  // 生成式批：批内手工 entry 行报错
    OrcTask batchTask_;
    std::unordered_map<std::uint64_t, std::string> nsIdToName_;  // 数字 nsid → ns_name 置换表
};
