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

#include "utils/config_util.h"
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "log/logger_manager.h"
#include "utils/config_parse.h"
#include "utils/file_util.h"

namespace {

std::string Trim(const std::string &s)
{
    const char *kWhitespace = " \t\r\n\v\f";
    size_t begin = s.find_first_not_of(kWhitespace);
    if (begin == std::string::npos) { return std::string(); }
    size_t end = s.find_last_not_of(kWhitespace);
    return s.substr(begin, end - begin + 1);
}

// ns_id_to_name 值格式：[{1542551,ns_1},{18544135,ns_2}]；'[]' 为显式空表；
// 对间逗号可有可无；id 纯数字，name 非空且不含结构字符。坏格式抛 runtime_error。
std::unordered_map<std::uint64_t, std::string> ParseNsIdToName(const std::string &raw)
{
    const std::string value = Trim(raw);
    const auto invalid = [&raw](const std::string &detail) {
        return std::runtime_error("invalid ns_id_to_name='" + raw + "' (" + detail + ")");
    };
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw invalid("expect [{id,name},...]");
    }
    std::unordered_map<std::uint64_t, std::string> map;
    const std::string body = value.substr(1, value.size() - 2);
    std::size_t pos = 0;
    while (true) {
        const std::size_t open = body.find('{', pos);
        if (open == std::string::npos) { break; }
        const std::size_t close = body.find('}', open);
        if (close == std::string::npos) { throw invalid("unclosed '{'"); }
        const std::string pair = body.substr(open + 1, close - open - 1);
        const std::size_t comma = pair.find(',');
        if (comma == std::string::npos) { throw invalid("pair '" + pair + "' expect {id,name}"); }
        const std::string idText = Trim(pair.substr(0, comma));
        const std::string name = Trim(pair.substr(comma + 1));
        if (idText.empty() || name.empty() ||
            idText.find_first_not_of("0123456789") != std::string::npos ||
            name.find_first_of("{}[],") != std::string::npos) {
            throw invalid("pair '" + pair + "' expect numeric id and plain name");
        }
        std::uint64_t id = 0;
        for (const char c : idText) { id = id * 10 + static_cast<std::uint64_t>(c - '0'); }
        if (!map.emplace(id, name).second) { throw invalid("duplicate id " + idText); }
        pos = close + 1;
    }
    return map;
}

}  // namespace

ConfigUtil &ConfigUtil::GetInstance()
{
    static ConfigUtil instance;
    return instance;
}

bool ConfigUtil::Load(const std::string &path, std::string &err)
{
    std::vector<std::string> lines;
    if (!FileUtil::ReadLines(path, lines, err)) { return false; }

    // '#' 起整行或行内注释；log.* 前缀键分流给日志配置模块
    std::unordered_map<std::string, std::string> values;
    std::unordered_map<std::string, std::string> logItems;
    for (size_t lineNo = 1; lineNo <= lines.size(); ++lineNo) {
        const std::string trimmed = Trim(lines[lineNo - 1]);
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        size_t sep = trimmed.find('=');
        if (sep == std::string::npos) {
            err = "config line " + std::to_string(lineNo) + " missing '=': " + trimmed;
            return false;
        }
        std::string key = Trim(trimmed.substr(0, sep));
        std::string value = Trim(trimmed.substr(sep + 1));
        // 行内注释：仅 '#' 前为空白时视为注释起点（值本身可含 '#'，如 log.pattern 的 %s:%#）
        size_t hash = std::string::npos;
        for (size_t i = 0; i < value.size(); ++i) {
            if (value[i] == '#' && (i == 0 || value[i - 1] == ' ' || value[i - 1] == '\t')) {
                hash = i;
                break;
            }
        }
        if (hash != std::string::npos) { value = Trim(value.substr(0, hash)); }
        if (key.empty()) {
            err = "config line " + std::to_string(lineNo) + " has empty key";
            return false;
        }
        auto &dst = (key.rfind("log.", 0) == 0) ? logItems : values;
        if (!dst.emplace(key, value).second) {
            err = "config line " + std::to_string(lineNo) + " has duplicate key: " + key;
            return false;
        }
    }
    values_ = std::move(values);

    if (!logConfig_.Parse(logItems, err)) { return false; }

    // Check 抛出的异常转为 err，保持 bool 契约
    try {
        if (!Check(err)) { return false; }
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
    return true;
}

bool ConfigUtil::Check(std::string &err)
{
    const auto perf = config_parse::RequireValue(values_, "perf");
    if (perf != "off" && perf != "on" && perf != "on_high") {
        err = "invalid perf: " + perf + " (expected off, on or on_high)";
        return false;
    }
    const int rt = config_parse::RequireInt(values_, "runtime");
    const int lp = config_parse::RequireInt(values_, "loop");
    if (rt == 0 && lp == 0) {
        err = "loop must be > 0 when runtime=0 (loop mode)";
        return false;
    }

    const int numJobs = config_parse::RequireInt(values_, "numjobs");
    const int startCoreId = config_parse::RequireInt(values_, "startcoreid");
    if (numJobs <= 0 || startCoreId < 0) {
        err = "invalid worker config: numjobs=" + std::to_string(numJobs) +
              " startcoreid=" + std::to_string(startCoreId);
        return false;
    }

    const std::size_t bufferSize = config_parse::RequireSize(values_, "buffersize");
    const std::size_t bufferCount = config_parse::RequireSize(values_, "buffercount");
    if (bufferSize == 0 || bufferCount == 0) {
        err = "invalid value buffer pool config: buffersize=" + std::to_string(bufferSize) +
              " buffercount=" + std::to_string(bufferCount);
        return false;
    }

    const int autoDisconnect = GetAutoDisconnect();
    if (autoDisconnect < 0) {
        err = "invalid autodisconnect: " + std::to_string(autoDisconnect) +
              " (expected seconds >= 0, 0 means disabled)";
        return false;
    }

    const int rateLimitMb = GetRateLimitMb();
    if (rateLimitMb < 0) {
        err = "invalid ratelimit_mb: " + std::to_string(rateLimitMb) +
              " (expected MB/s >= 0, 0 means unlimited)";
        return false;
    }

    const int p99Interval = GetP99IntervalSecs();
    if (p99Interval < 0) {
        err = "invalid p99_interval_s: " + std::to_string(p99Interval) +
              " (expected seconds >= 0, 0 means disabled)";
        return false;
    }

    const int exporterPort = GetMetricsExporterPort();
    if (exporterPort <= 0 || exporterPort > 65535) {
        err = "invalid metrics_exporter_port: " + std::to_string(exporterPort) +
              " (expected 1-65535)";
        return false;
    }

    const auto latencyBreakdown =
        config_parse::OptionalValue(values_, "metrics_latency_breakdown", "on");
    if (latencyBreakdown != "on" && latencyBreakdown != "off") {
        err = "invalid metrics_latency_breakdown: " + latencyBreakdown + " (expected on or off)";
        return false;
    }

    const int inflightCount = GetInflightCount();
    if (inflightCount < 1) {
        err = "invalid inflightcount: " + std::to_string(inflightCount) +
              " (expected >= 1, 1 means one task in flight per worker)";
        return false;
    }
    return true;
}

const std::unordered_map<std::uint64_t, std::string> &ConfigUtil::GetNsIdToName() const
{
    if (!nsIdToNameParsed_) {
        const auto iter = values_.find("ns_id_to_name");
        if (iter == values_.end()) {
            nsIdToName_.clear();
        } else {
            nsIdToName_ = ParseNsIdToName(iter->second);
        }
        nsIdToNameParsed_ = true;
    }
    return nsIdToName_;
}

void ConfigUtil::Print() const
{
    LOG_INFO("testmode={}", GetTestMode());
    LOG_INFO("runtime={}", GetRuntime());
    LOG_INFO("loop={}", GetLoop());
    LOG_INFO("perf={}", config_parse::RequireValue(values_, "perf"));
    LOG_INFO("detail_value_bytes={}", GetDetailValueBytes());
    LOG_INFO("onlyconnect={}", GetOnlyConnect());
    LOG_INFO("autodisconnect={}", GetAutoDisconnect());
    LOG_INFO("ratelimit_mb={}", GetRateLimitMb());
    LOG_INFO("p99_interval_s={}", GetP99IntervalSecs());
    LOG_INFO("inflightcount={}", GetInflightCount());
    LOG_INFO("metrics_exporter={}", GetMetricsExporter() ? "on" : "off");
    LOG_INFO("metrics_latency_breakdown={}", GetLatencyBreakdown() ? "on" : "off");
    LOG_INFO("metrics_exporter_port={}", GetMetricsExporterPort());
    LOG_INFO("startcoreid={}", GetStartCoreId());
    LOG_INFO("numjobs={}", GetNumJobs());
    LOG_INFO("buffersize={}", GetBufferSize());
    LOG_INFO("buffercount={}", GetBufferCount());
    LOG_INFO("buffertype={}", GetBufferType());
    LOG_INFO("deviceid={}", GetDeviceId());
    logConfig_.Print();
}

std::string ReadKvClientId(const std::string &confPath)
{
    std::ifstream file(confPath);
    if (!file.is_open()) { return std::string(); }
    std::string line;
    while (std::getline(file, line)) {
        // 与 kv client 库 config_utils 同键语义：client.clientId / client.client_id
        line = Trim(line);
        if (line.empty() || line[0] == '#') { continue; }
        const std::size_t pos = line.find('=');
        if (pos == std::string::npos) { continue; }
        const std::string key = Trim(line.substr(0, pos));
        if (key == "client.clientId" || key == "client.client_id") {
            return Trim(line.substr(pos + 1));
        }
    }
    return std::string();
}
