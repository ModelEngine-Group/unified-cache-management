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
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
#include "logger.h"
#include "metrics_api.h"

namespace UC::Test {

struct LogRecord {
    Logger::Level level = Logger::Level::INFO;
    std::string message;
    std::string file;
    std::string func;
    std::int32_t line = 0;
};

struct MetricRecord {
    std::string name;
    double value = 0.0;
};

class TelemetryStub {
public:
    static TelemetryStub& Instance();

    void Reset();

    void SetRecording(bool enabled);

    std::vector<LogRecord> Logs() const;
    std::vector<MetricRecord> Metrics() const;

    std::size_t CountLog(Logger::Level level) const;
    std::size_t CountMetric(std::string_view name) const;
    double SumMetric(std::string_view name) const;

    void RecordLog(Logger::Level level, const Logger::SourceLocation& loc, std::string&& message);
    void RecordMetric(std::string_view name, double value);

private:
    TelemetryStub() = default;

    mutable std::mutex mutex_;
    bool recording_ = false;
    std::vector<LogRecord> logs_;
    std::vector<MetricRecord> metrics_;
};

class ScopedRecording {
public:
    ScopedRecording() { TelemetryStub::Instance().SetRecording(true); }
    ~ScopedRecording() { TelemetryStub::Instance().Reset(); }

    ScopedRecording(const ScopedRecording&) = delete;
    ScopedRecording& operator=(const ScopedRecording&) = delete;
};

}  // namespace UC::Test
