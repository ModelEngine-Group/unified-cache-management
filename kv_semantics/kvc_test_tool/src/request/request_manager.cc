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
#include <fmt/format.h>
#include <random>
#include <string>
#include <vector>
#include "kv_types.h"
#include "log/logger_manager.h"
#include "utils/file_util.h"

namespace {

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

bool ParseUint32(const std::string &text, std::uint32_t &value)  // 0 合法（offset 等字段可为 0）
{
    std::uint64_t parsed = 0;
    if (!ParseUint64(text, parsed) || parsed > 0xFFFFFFFFULL) { return false; }
    value = static_cast<std::uint32_t>(parsed);
    return true;
}

/** key 解析为 unsigned __int128，有效宽 80 位：低 64 位（keyLow64）与 bit64-79（keyHigh16） */
bool ParseKey128(const std::string &text, unsigned __int128 &value)
{
    if (text.empty() || text.size() > 25) { return false; }  // >25 位十进制必超 2^80
    unsigned __int128 result = 0;
    for (char c : text) {
        if (c < '0' || c > '9') { return false; }
        const unsigned digit = static_cast<unsigned>(c - '0');
        if (result > (~static_cast<unsigned __int128>(0) - digit) / 10) { return false; }
        result = result * 10 + digit;
    }
    if (result >= (static_cast<unsigned __int128>(1) << 80)) { return false; }
    value = result;
    return true;
}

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

std::string TrimLine(const std::string &line)
{
    const std::size_t begin = line.find_first_not_of(" \t");
    if (begin == std::string::npos) { return std::string(); }
    const std::size_t end = line.find_last_not_of(" \t");
    return line.substr(begin, end - begin + 1);
}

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

/** 跳过 tokenCount 个空白分隔 token 后返回剩余原文：用于 value 等允许含空格的字段 */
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

std::uint64_t KeyLow(const unsigned __int128 key) { return static_cast<std::uint64_t>(key); }

std::uint16_t KeyHigh16(const unsigned __int128 key)  // bit64-79，testmode=1 的 value 生成用
{
    return static_cast<std::uint16_t>(key >> 64);
}

std::string LineErr(std::size_t lineNo, const std::string &what, const std::string &line)
{
    return "input line " + std::to_string(lineNo) + " " + what + ": " + line;
}

bool FillKey(const std::string &keyToken, RequestOrc &out)
{
    unsigned __int128 key = 0;
    if (!ParseKey128(keyToken, key)) { return false; }
    out.keyLow64 = KeyLow(key);
    out.keyHigh16 = KeyHigh16(key);
    out.rawKey = keyToken;
    return true;
}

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

/** 纯数字判定：nsid 关键字的值语义强制（ns 关键字则名字/数字皆可） */
bool IsAllDigits(const std::string &text)
{
    if (text.empty()) { return false; }
    return std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

/** 手工批头解析：跳过 fields[0]（batch 关键字）逐 token 识别。ns/nsid 同槽位必填且
 * 唯一（nsid 值必须纯数字，避免名字被静默当 nsid 查表失败）；prefix 可选至多一次，
 * 值为 true/false，仅 exist 批合法与否由调用方校验（本函数不感知 op） */
bool ParseBatchHeader(const std::vector<std::string> &fields, std::string &ns, bool &prefix,
                      bool &hasPrefix)
{
    prefix = false;
    hasPrefix = false;
    bool hasNs = false;
    const auto fillNs = [&ns, &hasNs](std::string value) {
        if (hasNs || value.empty()) { return false; }
        ns = std::move(value);
        hasNs = true;
        return true;
    };
    for (std::size_t i = 1; i < fields.size(); ++i) {
        const std::string &field = fields[i];
        if (field.rfind("ns=", 0) == 0) {
            if (!fillNs(field.substr(3))) { return false; }
        } else if (field.rfind("nsid=", 0) == 0) {
            auto value = field.substr(5);
            if (!IsAllDigits(value) || !fillNs(std::move(value))) { return false; }
        } else if (field == "ns" && i + 1 < fields.size()) {
            if (!fillNs(fields[i + 1])) { return false; }
            ++i;
        } else if (field == "nsid" && i + 1 < fields.size()) {
            if (!IsAllDigits(fields[i + 1]) || !fillNs(fields[i + 1])) { return false; }
            ++i;
        } else if (field == "prefix=true" || field == "prefix=false") {
            if (hasPrefix) { return false; }
            prefix = field == "prefix=true";
            hasPrefix = true;
        } else if (field == "prefix" && i + 1 < fields.size() &&
                   (fields[i + 1] == "true" || fields[i + 1] == "false")) {
            if (hasPrefix) { return false; }
            prefix = fields[i + 1] == "true";
            hasPrefix = true;
            ++i;
        } else {
            return false;
        }
    }
    return hasNs;
}

bool ParseBatchEntry(OrcOp op, const std::vector<std::string> &fields, const std::string &line,
                     RequestOrc &out)
{
    if (IsKeyOnlyOp(op)) { return fields.size() == 1 && FillKey(fields[0], out); }
    if (fields.size() < 3) { return false; }
    return FillEntry(fields[0], fields[1], fields[2], line, 3, out);
}

/**
 * kv 协议约束前置校验：key 低 64 位非全 0（协议拒绝全 0 CacheKey）；offset 512 对齐、
 * length 非 0 且不超 24 位仅对 get/put 校验。length 有意不校验 512 对齐——支持
 * 非 512 整数倍下发，是否接受由对端协议层按其版本裁决
 */
bool ValidateEntry(OrcOp op, const RequestOrc &entry, std::string &reason)
{
    if (entry.keyLow64 == 0 && entry.keyHigh16 == 0) {
        reason = "key is all zero (protocol rejects all-zero cache key)";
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

    // 文件结束批未闭合属非法输入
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
    if (batchGenerated_) {
        err = LineErr(lineNo, "generated batch takes no entry lines (keys come from the header)",
                      line);
        return false;
    }
    RequestOrc entry;
    if (!ParseBatchEntry(batchTask_.op, tokens, line, entry)) {
        err = LineErr(lineNo,
                      "invalid batch entry (expect: key [offset length [value...]], key is a "
                      "decimal integer within 80 bits)",
                      line);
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
    std::string nsId;
    bool prefix = false;
    bool hasPrefix = false;
    if (!ParseBatchHeader(fields, ns, prefix, hasPrefix)) {
        err = LineErr(lineNo,
                      "invalid batch header (expect: op batch ns=<name|nsid> / ns <name|nsid> / "
                      "nsid=<id> / nsid <id>, nsid keyword takes numeric value only, exist-only "
                      "optional: prefix=<true|false> / prefix <true|false>)",
                      line);
        return false;
    }
    if (hasPrefix && op != OrcOp::EXIST) {
        err = LineErr(lineNo, "prefix is valid on exist batches only", line);
        return false;
    }
    if (!ResolveNsField(ns, nsId, lineNo, line, err)) { return false; }
    batchTask_ = OrcTask{};
    batchTask_.op = op;
    batchTask_.ns = ns;
    batchTask_.nsId = nsId;
    batchTask_.prefix = prefix;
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
    bool prefix = false;
    bool hasPrefix = false;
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
        } else if (field.rfind("nsid=", 0) == 0) {
            // 显式数字 nsid：与 ns=<数字> 同走置换链路，仅值必须纯数字
            ns = field.substr(5);
            if (!IsAllDigits(ns) || hasNs) {
                reportKey("invalid or duplicate nsid in generated batch (numeric value required)");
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
        } else if (field.rfind("prefix=", 0) == 0) {
            const auto value = field.substr(7);
            if (hasPrefix || (value != "true" && value != "false")) {
                reportKey(
                    "invalid or duplicate prefix in generated batch (expect "
                    "prefix=true|false, exist only)");
                return false;
            }
            prefix = value == "true";
            hasPrefix = true;
        } else {
            reportKey("unknown key in generated batch");
            return false;
        }
    }

    // 必填与禁填：ns/num/key_random_id 全操作必填；offset/length 仅 get/put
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
    if (hasPrefix && op != OrcOp::EXIST) {
        err = LineErr(lineNo, "prefix is valid on exist batches only", line);
        return false;
    }
    std::string nsId;
    if (!ResolveNsField(ns, nsId, lineNo, line, err)) { return false; }

    // offset/length 过与单条 entry 同规则的前置校验（key 由生成保证非 0，此处置 1 占位）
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

    // seed 初始化 mt19937_64 连续取值：同 seed 同序列、跨平台结果一致、天然非连续
    batchTask_ = OrcTask{};
    batchTask_.op = op;
    batchTask_.ns = ns;
    batchTask_.nsId = nsId;
    batchTask_.prefix = prefix;
    batchTask_.entries.reserve(static_cast<std::size_t>(num));
    std::mt19937_64 gen(randomId);
    for (std::uint64_t i = 0; i < num; ++i) {
        RequestOrc entry;
        entry.op = op;
        entry.ns = ns;
        entry.offset = offset;
        entry.length = length;
        // 两次取值顺序固定（先高位后低位，逐条语句避免二元运算符操作数求值顺序未指定导致
        // 跨平台序列漂移）；bit64-79 与低 64 位全宽随机，全 0 整体重取（协议约束）
        std::uint64_t keyHigh = 0;
        std::uint64_t keyLow = 0;
        do {
            keyHigh = gen() & 0xFFFF;
            keyLow = gen();
        } while (keyLow == 0 && keyHigh == 0);
        entry.keyLow64 = keyLow;
        entry.keyHigh16 = static_cast<std::uint16_t>(keyHigh);
        const unsigned __int128 key = (static_cast<unsigned __int128>(keyHigh) << 64) | keyLow;
        entry.rawKey = fmt::format("{}", key);
        batchTask_.entries.emplace_back(entry);
    }
    batchGenerated_ = true;
    inBatch_ = true;
    return true;
}

bool RequestManager::AppendSingleTask(OrcOp op, const std::vector<std::string> &fields,
                                      const std::string &line, std::size_t lineNo, std::string &err)
{
    RequestOrc entry;
    entry.op = op;
    if (!ParseSingleEntry(op, fields, TextAfterTokens(line, 1), entry)) {
        err = LineErr(lineNo,
                      IsKeyOnlyOp(op)
                          ? "invalid single entry (expect: op ns key, exist/delete takes no "
                            "offset/length/value, key is a decimal integer within 80 bits)"
                          : "invalid single entry (expect: op ns key offset length [value...], "
                            "ns required and non-empty, key is a decimal integer within 80 bits)",
                      line);
        return false;
    }
    std::string nsId;
    if (!ResolveNsField(entry.ns, nsId, lineNo, line, err)) { return false; }
    if (!CheckEntry(entry, lineNo, line, err)) { return false; }
    OrcTask task;
    task.op = op;
    task.ns = entry.ns;
    task.nsId = nsId;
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

bool RequestManager::ResolveNsField(std::string &ns, std::string &nsId, std::size_t lineNo,
                                    const std::string &line, std::string &err)
{
    std::uint64_t id = 0;
    if (!ParseUint64(ns, id)) {  // 非纯数字：ns_name 直通用，无原始 nsid 可回显
        nsId.clear();
        return true;
    }
    const auto iter = nsIdToName_.find(id);
    if (iter == nsIdToName_.end()) {
        err = LineErr(lineNo,
                      "ns field '" + ns +
                          "' is a numeric nsid but not in ns_id_to_name mapping "
                          "(test conf ns_id_to_name unset or entry missing)",
                      line);
        return false;
    }
    nsId = ns;  // 原始数字串回显留存（此位置换尚未发生，ns 仍为原文）
    ns = iter->second;
    return true;
}

std::size_t RequestManager::StepCount() const { return steps_.size(); }

const FlowStep &RequestManager::GetStep(std::size_t index) const { return steps_[index]; }
