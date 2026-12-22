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
#include "telemetry_stub.h"

namespace UC::Test {

TelemetryStub& TelemetryStub::Instance()
{
    static TelemetryStub instance;
    return instance;
}

void TelemetryStub::Reset()
{
    const std::lock_guard<std::mutex> lock(mutex_);
    recording_ = false;
    logs_.clear();
    metrics_.clear();
}

void TelemetryStub::SetRecording(bool enabled)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    recording_ = enabled;
}

std::vector<LogRecord> TelemetryStub::Logs() const
{
    const std::lock_guard<std::mutex> lock(mutex_);
    return logs_;
}

std::vector<MetricRecord> TelemetryStub::Metrics() const
{
    const std::lock_guard<std::mutex> lock(mutex_);
    return metrics_;
}

std::size_t TelemetryStub::CountLog(Logger::Level level) const
{
    const std::lock_guard<std::mutex> lock(mutex_);
    std::size_t count = 0;
    for (const auto& log : logs_) {
        if (log.level == level) { ++count; }
    }
    return count;
}

std::size_t TelemetryStub::CountMetric(std::string_view name) const
{
    const std::lock_guard<std::mutex> lock(mutex_);
    std::size_t count = 0;
    for (const auto& metric : metrics_) {
        if (metric.name == name) { ++count; }
    }
    return count;
}

double TelemetryStub::SumMetric(std::string_view name) const
{
    const std::lock_guard<std::mutex> lock(mutex_);
    double sum = 0.0;
    for (const auto& metric : metrics_) {
        if (metric.name == name) { sum += metric.value; }
    }
    return sum;
}

void TelemetryStub::RecordLog(Logger::Level level, const Logger::SourceLocation& loc,
                              std::string&& message)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!recording_) { return; }
    LogRecord record;
    record.level = level;
    record.message = std::move(message);
    record.file = loc.file;
    record.func = loc.func;
    record.line = loc.line;
    logs_.push_back(std::move(record));
}

void TelemetryStub::RecordMetric(std::string_view name, double value)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!recording_) { return; }
    metrics_.push_back(MetricRecord{std::string(name), value});
}

}  // namespace UC::Test

namespace UC::Logger {

void Log(Level lv, std::string file, std::string func, int line, std::string msg)
{
    Test::TelemetryStub::Instance().RecordLog(lv, {file.c_str(), func.c_str(), line},
                                              std::move(msg));
}

void LogFileOnly(Level lv, std::string file, std::string func, int line, std::string msg)
{
    Test::TelemetryStub::Instance().RecordLog(lv, {file.c_str(), func.c_str(), line},
                                              std::move(msg));
}

/* Every UC_WARN/UC_INFO/UC_DEBUG/UC_ERROR lands here; the stub keeps each
 * occurrence, rate limiting is a production-only concern. */
void LogRateLimit(Level lv, std::string file, std::string func, int line, std::string msg)
{
    Test::TelemetryStub::Instance().RecordLog(lv, {file.c_str(), func.c_str(), line},
                                              std::move(msg));
}

void Setup(const std::string&, int, int) {}

void Flush() {}

bool isEnabledFor(Level) { return true; }

}  // namespace UC::Logger

namespace UC::Metrics {

void SetUp(std::size_t) {}

void CreateStats(const std::string&, const std::string&, const std::vector<double>&) {}

void UpdateStats(const std::string& name, double value)
{
    Test::TelemetryStub::Instance().RecordMetric(name, value);
}

void UpdateStats(CachedMetric& metric, double value)
{
    Test::TelemetryStub::Instance().RecordMetric(metric.name, value);
}

void UpdateStats(const std::unordered_map<std::string, double>& values)
{
    for (const auto& entry : values) {
        Test::TelemetryStub::Instance().RecordMetric(entry.first, entry.second);
    }
}

void MergeHistogramStats(const HistogramStatsMap&) {}

std::tuple<std::unordered_map<std::string, double>, std::unordered_map<std::string, double>,
           HistogramStatsMap>
GetAllStatsAndClear()
{
    return {};
}

}  // namespace UC::Metrics
