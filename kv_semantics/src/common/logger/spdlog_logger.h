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
#ifndef KV_SEMANTICS_LOGGER_SPDLOG_LOGGER_H
#define KV_SEMANTICS_LOGGER_SPDLOG_LOGGER_H
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <spdlog/spdlog.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include "kv_types.h"
namespace kv::logger {

constexpr size_t HASH_SLOT_NUM = 512;
constexpr size_t HASH_CHAIN_LEN = 4;
constexpr uint64_t kDefaultRateLimitWindowMs = 60000;
enum class Level { DEBUG, INFO, WARN, ERROR, CRITICAL };
struct SourceLocation {
    const char* file = "";
    const char* func = "";
    const int32_t line = 0;
};

const char* InternSourceString(std::string&& s);

// Parsed log.* config; every field defaults to the pre-refactor behavior.
struct Config {
    std::string dir{"kv_log"};
    std::string fileName;
    std::string level{"info"};
    // Off by default: an embedded library must not claim the host's stdout.
    bool console{false};
    std::uint64_t maxFiles{3};
    std::uint64_t maxFileSizeMb{5};
    bool rateLimitEnabled{true};
    std::uint64_t rateLimitWindowMs{kDefaultRateLimitWindowMs};
    std::uint32_t rateLimitMaxLogs{3};
    std::string instanceId;
};

// Parses the nine log.* keys. Missing keys keep defaults; a
// configured-but-invalid value returns INVALID_ARGUMENT (fail-fast).
Status ParseLogConfig(const std::unordered_map<std::string, std::string>& attrs,
                      const std::string& clientId, Config& cfg);

class Logger {
    std::mutex mutex_;
    // C++17 has no atomic<shared_ptr>: access must go through
    // std::atomic_load/atomic_store, never raw reads/writes.
    std::shared_ptr<spdlog::logger> logger_;
    std::atomic<bool> rate_limit_enabled_{true};
    std::atomic<uint64_t> rate_limit_window_ms_{kDefaultRateLimitWindowMs};
    std::atomic<uint32_t> rate_limit_max_logs_{3};

public:
    Logger()
    {
        logger_ = nullptr;
        register_crash_flush();
    }

    // SIGINT is deliberately not hooked: it would override the host's Ctrl+C.
    void register_crash_flush()
    {
        std::signal(SIGSEGV, &_signal_handler);
        std::signal(SIGABRT, &_signal_handler);
        std::signal(SIGFPE, &_signal_handler);
        std::signal(SIGILL, &_signal_handler);
    }
    static void _signal_handler(int signum) { Logger::GetInstance().Flush(); }

    void Log(Level&& lv, SourceLocation&& loc, std::string&& msg);
    void Flush();

    static Logger& GetInstance()
    {
        static Logger inst;
        return inst;
    }

    bool IsEnabledFor(Level lv);

    bool FilterCallSite(const char* file, int line);

    // Invalid values return INVALID_ARGUMENT, a failed rebuild
    // INTERNAL_ERROR -- callers propagate (fail-fast). An identical full
    // config is a no-op; first-writer-wins across instances.
    static Status ApplyConfig(const std::unordered_map<std::string, std::string>& attrs,
                              const std::string& clientId);

private:
    struct ChainEntryData {
        std::atomic<uint64_t> key_hash{0};
        std::atomic<uint64_t> rate_limit_state{0};
    };

    struct SlotData {
        std::array<ChainEntryData, HASH_CHAIN_LEN> chain_entries;
    };

    std::array<SlotData, HASH_SLOT_NUM> hash_slots_;

    // first-writer-wins ownership signature ("dir|fileName|instanceId").
    std::string activeSignature_;
    std::string activeOwnerId_;

    // Full-config dedup signature: equal -> ApplyConfig is a no-op; a real
    // change (runtime level switch) differs and still rebuilds.
    std::string lastAppliedFull_;

    void StoreRateLimitParams(const Config& cfg);

    // Pre-init placeholder: null sink, level off -- silent until ApplyConfig.
    std::shared_ptr<spdlog::logger> MakePlaceholder();

    // No KV_ macros here: Log re-enters mutex_ -> deadlock.
    Status Rebuild(const Config& cfg);
};

}  // namespace kv::logger

#endif
