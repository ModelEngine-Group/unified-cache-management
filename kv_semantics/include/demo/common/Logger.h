#pragma once

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace kvclient {

enum class LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

class Logger {
public:
    static Logger& instance()
    {
        static Logger logger;
        return logger;
    }

    void setLevel(LogLevel level) { level_ = level; }

    void log(LogLevel level, const char* file, int line, const char* fmt, ...)
    {
        if (level < level_) { return; }
        char buffer[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buffer, sizeof(buffer), fmt, args);
        va_end(args);

        static const char* kLevelNames[] = {"DEBUG", "INFO", "WARN", "ERROR"};
        std::lock_guard<std::mutex> lock(mutex_);
        std::fprintf(stderr, "[%s][%s:%d] %s\n", kLevelNames[static_cast<int>(level)], file, line,
                     buffer);
    }

private:
    Logger() = default;

    LogLevel level_ = LogLevel::Info;
    std::mutex mutex_;
};

}  // namespace kvclient

#define LOG_DEBUG(...) \
    kvclient::Logger::instance().log(kvclient::LogLevel::Debug, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_INFO(...) \
    kvclient::Logger::instance().log(kvclient::LogLevel::Info, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_WARN(...) \
    kvclient::Logger::instance().log(kvclient::LogLevel::Warn, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_ERROR(...) \
    kvclient::Logger::instance().log(kvclient::LogLevel::Error, __FILE__, __LINE__, __VA_ARGS__)
