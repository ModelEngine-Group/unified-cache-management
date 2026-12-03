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

// Parsed log.* config. Every field defaults to the pre-refactor behavior:
// configuring nothing changes nothing. One file carries all passing levels
// (the name keeps the _info segment; levels are not split across files).
struct Config {
    std::string dir{"kv_log"};  // created if missing; relative to host CWD
    std::string fileName;       // empty = auto kvc_{instanceId}_info.log
    std::string level{"info"};  // validated spdlog level name
    bool console{false};        // off by default: an embedded library must
                                // not claim the host's stdout; file sink is
                                // always on. log.console=on opts in.
    std::uint64_t maxFiles{3};
    std::uint64_t maxFileSizeMb{5};
    bool rateLimitEnabled{true};  // KV_*_UNLIMITED macros bypass rate limiting
    std::uint64_t rateLimitWindowMs{kDefaultRateLimitWindowMs};
    std::uint32_t rateLimitMaxLogs{3};  // hard cap 3: the state slot packs count
                                        // into 2 bits
    std::string instanceId;             // file-name segment: clientId, or pid
                                        // fallback (sanitized)
};

// Parses the nine log.* keys. Missing keys keep defaults (zero behavior
// change); a configured-but-invalid value returns INVALID_ARGUMENT with a
// self-contained message (key name, actual value, expected domain) so the
// host fails fast at Load/Init instead of silently running degraded. The
// parser emits no logs itself -- errors ride the Status channel, independent
// of logger readiness.
// @param cfg out param, reset to defaults on entry; on failure it holds
//            defaults/partial values and must not be used
Status ParseLogConfig(const std::unordered_map<std::string, std::string>& attrs,
                      const std::string& clientId, Config& cfg);

class Logger {
    std::mutex mutex_;
    // Concurrency contract: Log() reads lock-free on the fast path while
    // Rebuild() swaps under the mutex. C++17 has no atomic<shared_ptr>, so all
    // access must go through the std::atomic_load/atomic_store free functions;
    // raw reads/writes are forbidden.
    std::shared_ptr<spdlog::logger> logger_;
    // Rate-limit knobs: FilterCallSite reads relaxed on the hot path, and
    // ApplyConfig writes relaxed at runtime -- the values carry no cross-field
    // ordering dependencies, so relaxed suffices.
    std::atomic<bool> rate_limit_enabled_{true};
    std::atomic<uint64_t> rate_limit_window_ms_{kDefaultRateLimitWindowMs};
    std::atomic<uint32_t> rate_limit_max_logs_{3};

public:
    Logger()
    {
        logger_ = nullptr;
        register_crash_flush();
    }

    // Crash flush: handlers for SIGSEGV/SIGABRT/SIGFPE/SIGILL only Flush and
    // return. SIGINT is deliberately NOT hooked -- overriding the host's
    // Ctrl+C default termination (a custom handler returning resumes the
    // process) would intrude on dlopen hosts.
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

    // Entry point for log persistence config (wired from LoadFromFile and
    // KvClientImpl::Init). Invalid values return INVALID_ARGUMENT and a failed
    // rebuild returns INTERNAL_ERROR -- callers propagate (fail fast: bad log
    // config must not run silently). An already-initialized logger with an
    // identical full config is a no-op. first-writer-wins: a later instance
    // whose ownership signature (dir|fileName|instanceId) differs only gets a
    // KV_WARN and the current config stays (returns OK).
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

    // first-writer-wins state (guarded by mutex_, written only after a
    // successful Rebuild): activeSignature_ = "dir|fileName|instanceId";
    // non-empty means some instance owns the process-level logger.
    // activeOwnerId_ feeds the warning text. The MakePlaceholder placeholder
    // does not claim ownership, so a later ApplyConfig can still take over.
    std::string activeSignature_;
    std::string activeOwnerId_;

    // Dedup signature (guarded by mutex_, written only after a successful
    // Rebuild) = BuildFullSignature(cfg), covering every field. Equal to the
    // current one -> already initialized with the same config: skip the
    // rebuild and the rate-limit param rewrite. A real change (e.g. a runtime
    // level switch) differs and still rebuilds.
    std::string lastAppliedFull_;

    // Called by ApplyConfig only on the successful Rebuild path: a failed
    // rebuild keeps the whole config -- old rate-limit params included --
    // consistently inactive.
    void StoreRateLimitParams(const Config& cfg);

    // Pre-init placeholder: null sink + level off -- nothing is logged and no
    // file/directory is created before LOG initialization; Rebuild swaps in
    // the real logger.
    std::shared_ptr<spdlog::logger> MakePlaceholder();

    // Rebuilds from a parsed config (under the mutex): swaps in the new
    // logger only after the new sinks build, keeping the old one on failure.
    // KV_ macros are forbidden here (Log re-enters mutex_ -> deadlock);
    // failure alerts go to stderr.
    Status Rebuild(const Config& cfg);
};

}  // namespace kv::logger

#endif
