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

#include "request/request_manager.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "kv_types.h"
#include "log/logger_manager.h"
#include "utils/file_util.h"

namespace {

// ---- token 级原子解析 ----

/** 十进制字符串解析为无符号 64 位整数；含非数字字符或溢出时返回 false */
bool ParseUint64(const std::string &text, std::uint64_t &value)
{
    if (text.empty() || text.size() > 20) { return false; }
    for (char c : text) {
        if (c < '0' || c > '9') { return false; }
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end != text.c_str() + text.size()) { return false; }
    value = static_cast<std::uint64_t>(parsed);
    return true;
}

/** 十进制字符串解析为无符号 32 位整数（0 合法，offset 等字段可为 0）；含非数字字符或越界时返回
 * false */
bool ParseUint32(const std::string &text, std::uint32_t &value)
{
    std::uint64_t parsed = 0;
    if (!ParseUint64(text, parsed) || parsed > 0xFFFFFFFFULL) { return false; }
    value = static_cast<std::uint32_t>(parsed);
    return true;
}

/**
 * key 十进制字符串解析为 128 位无符号整数（GCC 内建类型，OS 层 Linux 编译豁免范围内）；
 * 含非数字字符、超过 39 位十进制或溢出时返回 false
 */
bool ParseKey128(const std::string &text, unsigned __int128 &value)
{
    if (text.empty() || text.size() > 39) { return false; }
    unsigned __int128 result = 0;
    for (char c : text) {
        if (c < '0' || c > '9') { return false; }
        const unsigned digit = static_cast<unsigned>(c - '0');
        // 溢出判定：result * 10 + digit 会超出 128 位上限
        if (result > (~static_cast<unsigned __int128>(0) - digit) / 10) { return false; }
        result = result * 10 + digit;
    }
    value = result;
    return true;
}

/** optype 文本到枚举（大小写敏感，get/put/exist/delete）；不识别返回 false */
bool ParseOrcOp(const std::string &text, OrcOp &op)
{
    if (text == "get") {
        op = OrcOp::GET;
    } else if (text == "put") {
        op = OrcOp::PUT;
    } else if (text == "exist") {
        op = OrcOp::EXIST;
    } else if (text == "delete") {
        op = OrcOp::DELETE;
    } else {
        return false;
    }
    return true;
}

// ---- 行工具 ----

/** 行首尾 trim（字符集为空格与 \t，readme 规则） */
std::string TrimLine(const std::string &line)
{
    const std::size_t begin = line.find_first_not_of(" \t");
    if (begin == std::string::npos) { return std::string(); }
    const std::size_t end = line.find_last_not_of(" \t");
    return line.substr(begin, end - begin + 1);
}

/** 空白分词（空格与 \t） */
std::vector<std::string> Tokenize(const std::string &line)
{
    std::vector<std::string> tokens;
    std::size_t pos = 0;
    while (pos < line.size()) {
        const std::size_t start = line.find_first_not_of(" \t", pos);
        if (start == std::string::npos) { break; }
        const std::size_t stop = line.find_first_of(" \t", start);
        if (stop == std::string::npos) {
            tokens.emplace_back(line.substr(start));
            break;
        }
        tokens.emplace_back(line.substr(start, stop - start));
        pos = stop + 1;
    }
    return tokens;
}

/**
 * 跳过 text 行首 tokenCount 个空白分隔 token，返回剩余原文（左侧空白已去）；
 * token 不足时返回空串。用于取"固定字段后的全部剩余内容"型字段（value 允许含空格）
 */
std::string TextAfterTokens(const std::string &text, std::size_t tokenCount)
{
    std::size_t pos = 0;
    for (std::size_t i = 0; i < tokenCount; ++i) {
        const std::size_t start = text.find_first_not_of(" \t", pos);
        if (start == std::string::npos) { return std::string(); }
        const std::size_t stop = text.find_first_of(" \t", start);
        if (stop == std::string::npos) { return std::string(); }
        pos = stop;
    }
    const std::size_t rest = text.find_first_not_of(" \t", pos);
    return (rest == std::string::npos) ? std::string() : text.substr(rest);
}

/** key 128 位整数的低 64 位分量 */
std::uint64_t KeyLow(const unsigned __int128 key) { return static_cast<std::uint64_t>(key); }

/** key 128 位整数右移 64 位后的低 16 位分量（bit64-79；testmode=1 的 value 生成规则使用） */
std::uint16_t KeyHigh16(const unsigned __int128 key)
{
    return static_cast<std::uint16_t>(key >> 64);
}

/** 组装行级错误信息：input line <N> <what>: <line> */
std::string LineErr(std::size_t lineNo, const std::string &what, const std::string &line)
{
    return "input line " + std::to_string(lineNo) + " " + what + ": " + line;
}

// ---- entry 组装与校验 ----

/** 解析 key token 并填充 entry 的 key 分量与 rawKey；失败返回 false */
bool FillKey(const std::string &keyToken, RequestOrc &out)
{
    unsigned __int128 key = 0;
    if (!ParseKey128(keyToken, key)) { return false; }
    out.keyLow64 = KeyLow(key);
    out.keyHigh16 = KeyHigh16(key);
    out.rawKey = keyToken;
    return true;
}

/**
 * 解析 key offset length 三 token 并填充 entry 的 key 分量 / offset / length 与
 * value：value 取 textAfter 跳过 fixedCount 个 token 后的剩余原文（允许含空格，不足时置空）；
 * 失败返回 false
 */
bool FillEntry(const std::string &keyToken, const std::string &offsetToken,
               const std::string &lengthToken, const std::string &textAfter, std::size_t fixedCount,
               RequestOrc &out)
{
    std::uint32_t offset = 0;
    std::uint32_t length = 0;
    if (!FillKey(keyToken, out) || !ParseUint32(offsetToken, offset) ||
        !ParseUint32(lengthToken, length)) {
        return false;
    }
    out.offset = offset;
    out.length = length;
    out.value = TextAfterTokens(textAfter, fixedCount);
    return true;
}

/**
 * 解析单 key 行（fields 为 op 之后 token，textAfterOp 为 op 之后原文）：
 * get/put 四字段格式 ns key offset length [value...]，exist/delete 只到 key（两字段
 * ns key）；ns 为必填非空的 namespace 名字符串（可为数字形式的名字），字段不足即
 * 非法（无三字段回退）
 */
bool ParseSingleEntry(OrcOp op, const std::vector<std::string> &fields,
                      const std::string &textAfterOp, RequestOrc &out)
{
    if (IsKeyOnlyOp(op)) {
        if (fields.size() != 2) { return false; }
        if (!FillKey(fields[1], out)) { return false; }
    } else {
        if (fields.size() < 4) { return false; }
        if (!FillEntry(fields[1], fields[2], fields[3], textAfterOp, 4, out)) { return false; }
    }
    out.ns = fields[0];
    return true;
}

/** 解析 batch 头字段（fields[0] 为 "batch"）：batch ns=x 或 batch ns x 两种形态，ns 为
 * 必填非空的 namespace 名字符串（裸 batch 即非法） */
bool ParseBatchHeader(const std::vector<std::string> &fields, std::string &ns)
{
    if (fields.size() == 2 && fields[1].rfind("ns=", 0) == 0 && fields[1].size() > 3) {
        ns = fields[1].substr(3);
        return true;
    }
    if (fields.size() == 3 && fields[1] == "ns" && !fields[2].empty()) {
        ns = fields[2];
        return true;
    }
    return false;
}

/** 解析 batch 内行（fields 为行 token，line 为行原文）：get/put 为 key offset length
 * [value...]，exist/delete 只到 key（单 token；ns 与 op 由批头继承） */
bool ParseBatchEntry(OrcOp op, const std::vector<std::string> &fields, const std::string &line,
                     RequestOrc &out)
{
    if (IsKeyOnlyOp(op)) { return fields.size() == 1 && FillKey(fields[0], out); }
    if (fields.size() < 3) { return false; }
    return FillEntry(fields[0], fields[1], fields[2], line, 3, out);
}

/**
 * entry 级 kv 协议约束前置校验（对齐协议层 BatchStore/BatchRetrieve 的 INVALID_ARGUMENT
 * 校验，让非法输入在启动期报错而非运行期以任务失败暴露）：key 低 64 位非全 0（CacheKey
 * 全 0 协议拒绝）；offset 与 length 512 字节对齐、length 非 0 且不超 24 位上限仅对
 * get/put 校验（exist/delete 无数据面字段）；违规返回 false 并经 reason 带回具体原因
 */
bool ValidateEntry(OrcOp op, const RequestOrc &entry, std::string &reason)
{
    if (entry.keyLow64 == 0) {
        reason = "key low 64 bits are all zero (protocol rejects all-zero cache key)";
        return false;
    }
    if (IsKeyOnlyOp(op)) { return true; }
    if (entry.offset % kv::kAlignmentBytes != 0) {
        reason = "offset " + std::to_string(entry.offset) + " not 512B aligned";
        return false;
    }
    if (entry.length == 0) {
        reason = "length is zero";
        return false;
    }
    if (entry.length % kv::kAlignmentBytes != 0) {
        reason = "length " + std::to_string(entry.length) + " not 512B aligned";
        return false;
    }
    if (entry.length > 0xFFFFFF) {
        reason = "length " + std::to_string(entry.length) + " exceeds 24-bit limit 0xFFFFFF";
        return false;
    }
    return true;
}

}  // namespace

bool RequestManager::Load(const std::string &inputPath, std::string &err)
{
    std::vector<std::string> lines;
    if (!FileUtil::ReadLines(inputPath, lines, err)) {
        err = "input file read failed: " + err;
        return false;
    }

    steps_.clear();
    inBatch_ = false;
    batchGenerated_ = false;
    batchTask_ = OrcTask{};

    for (std::size_t lineNo = 1; lineNo <= lines.size(); ++lineNo) {
        const std::string line = TrimLine(lines[lineNo - 1]);
        if (line.empty()) { continue; }
        if (!ProcessLine(lineNo, line, err)) { return false; }
    }

    // 文件结束批未闭合（缺 /batch）：批结构不完整属非法输入，报错退出提示管理员补全
    if (inBatch_) {
        err = "input batch not closed: missing /batch before end of file, " +
              std::to_string(batchTask_.entries.size()) + " entries pending";
        return false;
    }
    if (steps_.empty()) {
        err = "no valid step in input file: " + inputPath;
        return false;
    }
    LOG_INFO("RequestManager: {} steps parsed from {}", steps_.size(), inputPath);
    return true;
}

bool RequestManager::ProcessLine(std::size_t lineNo, const std::string &line, std::string &err)
{
    const std::vector<std::string> tokens = Tokenize(line);
    if (inBatch_) { return HandleBatchBody(lineNo, line, tokens, err); }
    return HandleTopLevel(lineNo, line, tokens, err);
}

bool RequestManager::HandleBatchBody(std::size_t lineNo, const std::string &line,
                                     const std::vector<std::string> &tokens, std::string &err)
{
    if (line == "/batch") {
        CloseBatch(lineNo);
        return true;
    }
    // 生成式批的 key 已由头行参数生成，批内不允许手工 entry 行
    if (batchGenerated_) {
        err = LineErr(lineNo, "generated batch takes no entry lines (keys come from the header)",
                      line);
        return false;
    }
    RequestOrc entry;
    if (!ParseBatchEntry(batchTask_.op, tokens, line, entry)) {
        err = LineErr(lineNo, "invalid batch entry", line);
        return false;
    }
    // op/ns 先继承再校验：exist/delete 的豁免校验依赖 op 已就位
    entry.op = batchTask_.op;
    entry.ns = batchTask_.ns;
    if (!CheckEntry(entry, lineNo, line, err)) { return false; }
    batchTask_.entries.emplace_back(entry);
    return true;
}

void RequestManager::CloseBatch(std::size_t lineNo)
{
    if (batchTask_.entries.empty()) {
        LOG_WARN("RequestManager: empty batch closed at line {} ignored", lineNo);
    } else {
        steps_.emplace_back(std::move(batchTask_));
    }
    batchTask_ = OrcTask{};
    batchGenerated_ = false;
    inBatch_ = false;
}

bool RequestManager::HandleTopLevel(std::size_t lineNo, const std::string &line,
                                    const std::vector<std::string> &tokens, std::string &err)
{
    // sleep 行：独立暂停步骤（非 kv 任务）
    if (tokens[0] == "sleep") {
        std::uint32_t seconds = 0;
        if (tokens.size() != 2 || !ParseUint32(tokens[1], seconds)) {
            err = LineErr(lineNo, "invalid sleep", line);
            return false;
        }
        steps_.emplace_back(SleepStep{seconds});
        return true;
    }

    OrcOp op;
    if (!ParseOrcOp(tokens[0], op)) {
        err = LineErr(lineNo, "unknown op", line);
        return false;
    }

    // op 之后 token（batch 头判断与单 key 行解析共用）
    std::vector<std::string> fields(tokens.begin() + 1, tokens.end());
    if (!fields.empty() && fields[0] == "batch") {
        return BeginBatch(op, fields, lineNo, line, err);
    }
    return AppendSingleTask(op, fields, line, lineNo, err);
}

bool RequestManager::BeginBatch(OrcOp op, const std::vector<std::string> &fields,
                                std::size_t lineNo, const std::string &line, std::string &err)
{
    // 生成式批特征：字段含 num= 或 key_random_id= 键（手工批头仅 ns 形态，二者无交集）
    const bool generated = std::any_of(fields.begin() + 1, fields.end(), [](const std::string &f) {
        return f.rfind("num=", 0) == 0 || f.rfind("key_random_id=", 0) == 0;
    });
    if (generated) { return BeginGeneratedBatch(op, fields, lineNo, line, err); }

    std::string ns;
    if (!ParseBatchHeader(fields, ns)) {
        err = LineErr(lineNo,
                      "invalid batch header (expect: op batch ns=<name> or op batch ns <name>, "
                      "ns required and non-empty)",
                      line);
        return false;
    }
    batchTask_ = OrcTask{};
    batchTask_.op = op;
    batchTask_.ns = ns;
    batchGenerated_ = false;
    inBatch_ = true;
    return true;
}

bool RequestManager::BeginGeneratedBatch(OrcOp op, const std::vector<std::string> &fields,
                                         std::size_t lineNo, const std::string &line,
                                         std::string &err)
{
    std::string ns;
    std::uint64_t num = 0;
    std::uint32_t offset = 0;
    std::uint32_t length = 0;
    std::uint64_t randomId = 0;
    bool hasNs = false;
    bool hasNum = false;
    bool hasOffset = false;
    bool hasLength = false;
    bool hasRandomId = false;
    for (const std::string &field : fields) {
        if (field == "batch") { continue; }
        const auto reportKey = [&](const char *what) {
            err = LineErr(lineNo, std::string(what) + " (field: " + field + ")", line);
        };
        if (field.rfind("ns=", 0) == 0) {
            ns = field.substr(3);
            if (ns.empty() || hasNs) {
                reportKey("invalid or duplicate ns in generated batch");
                return false;
            }
            hasNs = true;
        } else if (field.rfind("num=", 0) == 0) {
            if (hasNum || !ParseUint64(field.substr(4), num) || num == 0) {
                reportKey("invalid or duplicate num in generated batch (expect >= 1)");
                return false;
            }
            hasNum = true;
        } else if (field.rfind("offset=", 0) == 0) {
            if (hasOffset || !ParseUint32(field.substr(7), offset)) {
                reportKey("invalid or duplicate offset in generated batch");
                return false;
            }
            hasOffset = true;
        } else if (field.rfind("length=", 0) == 0) {
            if (hasLength || !ParseUint32(field.substr(7), length)) {
                reportKey("invalid or duplicate length in generated batch");
                return false;
            }
            hasLength = true;
        } else if (field.rfind("key_random_id=", 0) == 0) {
            if (hasRandomId || !ParseUint64(field.substr(14), randomId)) {
                reportKey("invalid or duplicate key_random_id in generated batch");
                return false;
            }
            hasRandomId = true;
        } else {
            reportKey("unknown key in generated batch");
            return false;
        }
    }

    // 必填与禁填检查：ns/num/key_random_id 全操作必填；offset/length 仅 get/put
    const bool dataOp = !IsKeyOnlyOp(op);
    const bool formatOk = hasNs && hasNum && hasRandomId &&
                          (dataOp ? (hasOffset && hasLength) : (!hasOffset && !hasLength));
    if (!formatOk) {
        err = LineErr(lineNo,
                      dataOp ? "invalid generated batch header (expect: op batch ns=<name> num=<N> "
                               "offset=<o> length=<l> key_random_id=<seed>, all keys required)"
                             : "invalid generated batch header (expect: op batch ns=<name> num=<N> "
                               "key_random_id=<seed>, exist/delete takes no offset/length)",
                      line);
        return false;
    }

    // offset/length 过协议约束前置校验（与单条 entry 同规则；key 由生成保证非 0）
    RequestOrc probe;
    probe.op = op;
    probe.offset = offset;
    probe.length = length;
    probe.keyLow64 = 1;
    std::string reason;
    if (!ValidateEntry(op, probe, reason)) {
        err = LineErr(lineNo, "violates kv protocol constraint (" + reason + ")", line);
        return false;
    }

    // key 生成：seed 初始化 mt19937_64 连续取值（同 seed 同序列、跨平台结果一致、天然非连续）
    batchTask_ = OrcTask{};
    batchTask_.op = op;
    batchTask_.ns = ns;
    batchTask_.entries.reserve(static_cast<std::size_t>(num));
    std::mt19937_64 gen(randomId);
    for (std::uint64_t i = 0; i < num; ++i) {
        RequestOrc entry;
        entry.op = op;
        entry.ns = ns;
        entry.offset = offset;
        entry.length = length;
        std::uint64_t key = gen();
        while (key == 0) { key = gen(); }  // 低 64 位非全 0（协议约束）
        entry.keyLow64 = key;
        entry.keyHigh16 = 0;
        entry.rawKey = std::to_string(key);
        batchTask_.entries.emplace_back(entry);
    }
    batchGenerated_ = true;
    inBatch_ = true;
    return true;
}

bool RequestManager::AppendSingleTask(OrcOp op, const std::vector<std::string> &fields,
                                      const std::string &line, std::size_t lineNo, std::string &err)
{
    // value 取 op 之后固定字段外的剩余原文（传入原文供含空格 value 解析）
    RequestOrc entry;
    entry.op = op;
    if (!ParseSingleEntry(op, fields, TextAfterTokens(line, 1), entry)) {
        err = LineErr(lineNo,
                      IsKeyOnlyOp(op)
                          ? "invalid single entry (expect: op ns key, exist/delete takes no "
                            "offset/length/value)"
                          : "invalid single entry (expect: op ns key offset length [value...], "
                            "ns required and non-empty)",
                      line);
        return false;
    }
    if (!CheckEntry(entry, lineNo, line, err)) { return false; }
    OrcTask task;
    task.op = op;
    task.ns = entry.ns;
    task.entries.emplace_back(entry);
    steps_.emplace_back(task);
    return true;
}

bool RequestManager::CheckEntry(const RequestOrc &entry, std::size_t lineNo,
                                const std::string &line, std::string &err)
{
    std::string reason;
    if (ValidateEntry(entry.op, entry, reason)) { return true; }
    err = LineErr(lineNo, "violates kv protocol constraint (" + reason + ")", line);
    return false;
}

std::size_t RequestManager::StepCount() const { return steps_.size(); }

const FlowStep &RequestManager::GetStep(std::size_t index) const { return steps_[index]; }
