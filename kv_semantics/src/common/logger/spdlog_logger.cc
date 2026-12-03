/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files ("the Software"), to deal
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

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <spdlog/async.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <unistd.h>
#include <vector>
// compress_rotate_file_sink.h is a TU-local specialization of spdlog's
// rotating_file_sink_mt: it must be included before any rotating_file_sink_mt
// use below, and it must stay TU-local (this TU is the repo's only user --
// do not pull it in through another header).
#include "compress_rotate_file_sink.h"
#include "logger.h"
namespace kv::logger {
namespace {

constexpr const char* kLoggerName = "client";

constexpr uint32_t kRateLimitCountBits = 2;
constexpr uint64_t kRateLimitCountMask = (1u << kRateLimitCountBits) - 1u;
constexpr size_t kHashMixMagic = 0x9e3779b97f4a7c15ULL;
constexpr size_t kHashShiftLeft = 12;
constexpr size_t kHashShiftRight = 4;

// Valid domain of the compress-rotating sink: max_files > 200000 throws in
// its constructor and max_files == 0 spins forever in rotate_; enforced at
// parse time so Rebuild never feeds the sink an invalid value.
constexpr std::uint64_t kMaxFilesUpperBound = 200000;
// 1 TB is enough for any log file and keeps the MB-to-byte shift overflow-free.
constexpr std::uint64_t kMaxFileSizeMbUpperBound = 1000000;

spdlog::level::level_enum SpdLevels[] = {spdlog::level::debug, spdlog::level::info,
                                         spdlog::level::warn, spdlog::level::err,
                                         spdlog::level::critical};

bool IsSafeInstanceChar(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' || c == '_' || c == '-';
}

// clientId is arbitrary host config: replace path separators and other
// unsafe characters so it cannot inject into the file path.
std::string SanitizeInstanceId(const std::string& raw)
{
    std::string out = raw;
    for (char& c : out) {
        if (!IsSafeInstanceChar(c)) { c = '_'; }
    }
    return out;
}

std::string FallbackInstanceId() { return "p" + std::to_string(getpid()); }

// Strict unsigned parsing: std::stoull silently wraps "-1" to UINT64_MAX,
// which would pass the unbounded [1, inf) check of log.rate_limit_window_ms
// and turn the window into ~584k years. std::from_chars rejects a leading
// '-', trailing garbage, leading whitespace, and overflow, with no exception
// path; the whole string must be consumed.
// @return true on success; false on any invalid form
template <typename T>
bool ParseStrictUnsigned(const std::string& text, T& out)
{
    if (text.empty() || text.front() == '-') { return false; }
    const char* first = text.data();
    const char* last = first + text.size();
    T value{};
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc{} || result.ptr != last) { return false; }
    out = value;
    return true;
}

std::string ToLowerValue(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

// Lenient bool parsing: on/off/true/false/1/0 (case-insensitive).
// @return 1=true 0=false -1=unrecognized
int ParseBoolValue(const std::string& value)
{
    const std::string lower = ToLowerValue(value);
    if (lower == "on" || lower == "true" || lower == "1") { return 1; }
    if (lower == "off" || lower == "false" || lower == "0") { return 0; }
    return -1;
}

// Ownership signature for first-writer-wins (dir|fileName|instanceId only).
std::string BuildSignature(const Config& cfg)
{
    return cfg.dir + "|" + cfg.fileName + "|" + cfg.instanceId;
}

// Full-config dedup signature -- deliberately wider than the ownership
// signature above: equal to the last applied one, ApplyConfig is a no-op
// (the LoadFromFile -> Init repeat with the same conf initializes once);
// a real change (e.g. a runtime level switch) differs and still rebuilds.
std::string BuildFullSignature(const Config& cfg)
{
    return BuildSignature(cfg) + "|" + cfg.level + "|" + (cfg.console ? "1" : "0") + "|" +
           std::to_string(cfg.maxFiles) + "|" + std::to_string(cfg.maxFileSizeMb) + "|" +
           (cfg.rateLimitEnabled ? "1" : "0") + "|" + std::to_string(cfg.rateLimitWindowMs) + "|" +
           std::to_string(cfg.rateLimitMaxLogs);
}

// Pure construction: assembles the async_logger from cfg without registering
// it or touching Logger state -- the caller runs this under the mutex and
// catches the exceptions (dir creation / sink constructors).
std::shared_ptr<spdlog::logger> BuildSpdLogger(const Config& cfg)
{
    const std::string fileName =
        cfg.fileName.empty() ? "kvc_" + cfg.instanceId + "_info.log" : cfg.fileName;
    const std::string logPath = (std::filesystem::path(cfg.dir) / fileName).string();
    std::filesystem::create_directories(cfg.dir);

    if (!spdlog::thread_pool()) { spdlog::init_thread_pool(8192, 1); }
    std::vector<spdlog::sink_ptr> sinks;
    // The file sink is always on; the compress specialization opens the file
    // on first write, so a process that logs nothing leaves no empty file.
    sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
        logPath, cfg.maxFileSizeMb * 1024 * 1024, cfg.maxFiles));
    if (cfg.console) { sinks.push_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>()); }

    auto logger = std::make_shared<spdlog::async_logger>(
        kLoggerName, sinks.begin(), sinks.end(), spdlog::thread_pool(),
        spdlog::async_overflow_policy::overrun_oldest);
    logger->set_pattern("%Y-%m-%d %H:%M:%S.%f KV_%n [%^%L%$] %P,%t [%s:%#,%!]  %v");
    logger->set_level(spdlog::level::from_str(cfg.level));
    logger->flush_on(spdlog::level::warn);
    return logger;
}

}  // namespace

Status ParseLogConfig(const std::unordered_map<std::string, std::string>& attrs,
                      const std::string& clientId, Config& cfg)
{
    cfg = Config{};
    cfg.instanceId = clientId.empty() ? FallbackInstanceId() : SanitizeInstanceId(clientId);

    auto find = [&attrs](const char* key) -> const std::string* {
        const auto it = attrs.find(key);
        return it == attrs.end() ? nullptr : &it->second;
    };
    auto invalid = [](const std::string& message) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, message);
    };

    const auto* dirValue = find("log.dir");
    if (dirValue != nullptr && !dirValue->empty()) { cfg.dir = *dirValue; }

    // Unlike the keys above, no empty check: an empty file_name means
    // auto-generate, and an explicit name is used verbatim (instance
    // isolation is then the configurer's responsibility).
    const auto* fileNameValue = find("log.file_name");
    if (fileNameValue != nullptr) { cfg.fileName = *fileNameValue; }

    const auto* levelValue = find("log.level");
    if (levelValue != nullptr && !levelValue->empty()) {
        const std::string level = ToLowerValue(*levelValue);
        // from_str returns off for unknown names (it never fails), so an
        // explicit off must be told apart from an invalid value.
        const auto parsed = spdlog::level::from_str(level);
        if (parsed == spdlog::level::off && level != "off") {
            return invalid(
                fmt::format("invalid log.level '{}' (expected debug/info/warn/error/critical/off)",
                            *levelValue));
        }
        cfg.level = level;
    }

    const auto* consoleValue = find("log.console");
    if (consoleValue != nullptr && !consoleValue->empty()) {
        const int parsed = ParseBoolValue(*consoleValue);
        if (parsed < 0) {
            return invalid(fmt::format("invalid log.console '{}' (expected on/off/true/false/1/0)",
                                       *consoleValue));
        }
        cfg.console = (parsed == 1);
    }

    const auto* maxFilesValue = find("log.max_files");
    if (maxFilesValue != nullptr && !maxFilesValue->empty()) {
        std::uint64_t parsed{0};
        if (!ParseStrictUnsigned(*maxFilesValue, parsed)) {
            return invalid(fmt::format("invalid log.max_files '{}' (expected non-negative integer)",
                                       *maxFilesValue));
        }
        if (parsed < 1 || parsed > kMaxFilesUpperBound) {
            return invalid(fmt::format("log.max_files '{}' out of range [1, {}]", *maxFilesValue,
                                       kMaxFilesUpperBound));
        }
        cfg.maxFiles = parsed;
    }

    const auto* maxFileSizeValue = find("log.max_file_size_mb");
    if (maxFileSizeValue != nullptr && !maxFileSizeValue->empty()) {
        std::uint64_t parsed{0};
        if (!ParseStrictUnsigned(*maxFileSizeValue, parsed)) {
            return invalid(
                fmt::format("invalid log.max_file_size_mb '{}' (expected non-negative "
                            "integer)",
                            *maxFileSizeValue));
        }
        if (parsed < 1 || parsed > kMaxFileSizeMbUpperBound) {
            return invalid(fmt::format("log.max_file_size_mb '{}' out of range [1, {}]",
                                       *maxFileSizeValue, kMaxFileSizeMbUpperBound));
        }
        cfg.maxFileSizeMb = parsed;
    }

    // Rate-limit keys (the env-var channel is retired; log.* is the only
    // surface). window_ms = 0 is rejected -- every entry opening a new window
    // is rate limiting disabled under another name. max_logs is capped at 3
    // by the 2-bit count field of the state slot; invalid values are rejected
    // outright instead of the old env-var clamping.
    const auto* rateLimitEnabledValue = find("log.rate_limit_enabled");
    if (rateLimitEnabledValue != nullptr && !rateLimitEnabledValue->empty()) {
        const int parsed = ParseBoolValue(*rateLimitEnabledValue);
        if (parsed < 0) {
            return invalid(
                fmt::format("invalid log.rate_limit_enabled '{}' (expected on/off/true/false/1/0)",
                            *rateLimitEnabledValue));
        }
        cfg.rateLimitEnabled = (parsed == 1);
    }

    const auto* rateLimitWindowValue = find("log.rate_limit_window_ms");
    if (rateLimitWindowValue != nullptr && !rateLimitWindowValue->empty()) {
        std::uint64_t parsed{0};
        if (!ParseStrictUnsigned(*rateLimitWindowValue, parsed)) {
            return invalid(
                fmt::format("invalid log.rate_limit_window_ms '{}' (expected "
                            "non-negative integer)",
                            *rateLimitWindowValue));
        }
        if (parsed < 1) {
            return invalid(fmt::format("log.rate_limit_window_ms '{}' out of range [1, inf)",
                                       *rateLimitWindowValue));
        }
        cfg.rateLimitWindowMs = parsed;
    }

    const auto* rateLimitMaxLogsValue = find("log.rate_limit_max_logs");
    if (rateLimitMaxLogsValue != nullptr && !rateLimitMaxLogsValue->empty()) {
        std::uint64_t parsed{0};
        if (!ParseStrictUnsigned(*rateLimitMaxLogsValue, parsed)) {
            return invalid(
                fmt::format("invalid log.rate_limit_max_logs '{}' (expected "
                            "non-negative integer)",
                            *rateLimitMaxLogsValue));
        }
        if (parsed < 1 || parsed > kRateLimitCountMask) {
            return invalid(fmt::format("log.rate_limit_max_logs '{}' out of range [1, {}]",
                                       *rateLimitMaxLogsValue, kRateLimitCountMask));
        }
        cfg.rateLimitMaxLogs = static_cast<std::uint32_t>(parsed);
    }
    return Status::OK();
}

const char* InternSourceString(std::string&& s)
{
    // async_logger formats on its worker thread, while source_loc contains
    // raw pointers. Keep file/function strings alive for the process lifetime.
    static std::mutex mtx;
    static std::unordered_set<std::string> pool;
    std::lock_guard<std::mutex> lg(mtx);
    return pool.insert(std::move(s)).first->c_str();
}

void Logger::Log(Level&& lv, SourceLocation&& loc, std::string&& msg)
{
    auto level = SpdLevels[fmt::underlying(lv)];
    auto logger = this->MakePlaceholder();
    logger->log(spdlog::source_loc{loc.file, loc.line, loc.func}, level, std::move(msg));
}

inline uint64_t GetCurrentTimeMs()
{
    auto now = std::chrono::steady_clock::now();
    auto ms = std::chrono::time_point_cast<std::chrono::milliseconds>(now);
    return ms.time_since_epoch().count();
}

bool Logger::FilterCallSite(const char* file, int line)
{
    if (!rate_limit_enabled_.load(std::memory_order_relaxed)) { return true; }

    uint64_t now = GetCurrentTimeMs();
    const std::string_view fv(file);
    std::hash<std::string_view> h;
    size_t x = h(fv);
    x ^= static_cast<size_t>(line) + kHashMixMagic + (x << kHashShiftLeft) + (x >> kHashShiftRight);
    const uint64_t full_hash = static_cast<uint64_t>(x);
    const size_t slot_idx = static_cast<size_t>(full_hash % HASH_SLOT_NUM);
    // key_tag=0 is reserved for empty; so shift by +1.
    const uint64_t key_tag = full_hash + 1u;

    auto& slot = hash_slots_[slot_idx];
    std::atomic<uint64_t>* rate_state = nullptr;

    // 1) Lookup: find an existing chain entry with the same key.
    for (size_t i = 0; i < HASH_CHAIN_LEN; ++i) {
        uint64_t stored = slot.chain_entries[i].key_hash.load(std::memory_order_relaxed);
        if (stored == key_tag) {
            rate_state = &slot.chain_entries[i].rate_limit_state;
            break;
        }
    }

    // 2) Insert: if key not found, try to claim an empty entry.
    if (rate_state == nullptr) {
        for (size_t i = 0; i < HASH_CHAIN_LEN; ++i) {
            uint64_t expected_empty = 0;
            if (slot.chain_entries[i].key_hash.compare_exchange_strong(expected_empty, key_tag,
                                                                       std::memory_order_relaxed,
                                                                       std::memory_order_relaxed)) {
                rate_state = &slot.chain_entries[i].rate_limit_state;
                break;
            }
        }
    }

    // 3) Evict: if the chain is full, overwrite a deterministic entry.
    if (rate_state == nullptr) {
        const size_t evict_idx = static_cast<size_t>(key_tag % HASH_CHAIN_LEN);
        rate_state = &slot.chain_entries[evict_idx].rate_limit_state;
        slot.chain_entries[evict_idx].key_hash.store(key_tag, std::memory_order_relaxed);
        slot.chain_entries[evict_idx].rate_limit_state.store(0, std::memory_order_relaxed);
    }

    uint64_t s = rate_state->load(std::memory_order_relaxed);
    const uint64_t window_start = s >> kRateLimitCountBits;
    const uint32_t count = static_cast<uint32_t>(s & kRateLimitCountMask);

    if (s == 0 || now - window_start > rate_limit_window_ms_.load(std::memory_order_relaxed)) {
        const uint64_t desired = (now << kRateLimitCountBits) | 1u;
        if (rate_state->compare_exchange_strong(s, desired, std::memory_order_relaxed,
                                                std::memory_order_relaxed)) {
            return true;
        }
        return false;
    }

    if (count >= rate_limit_max_logs_.load(std::memory_order_relaxed)) { return false; }
    const uint64_t desired =
        (window_start << kRateLimitCountBits) | static_cast<uint64_t>(count + 1u);
    if (rate_state->compare_exchange_strong(s, desired, std::memory_order_relaxed,
                                            std::memory_order_relaxed)) {
        return true;
    }
    return false;
}

std::shared_ptr<spdlog::logger> Logger::MakePlaceholder()
{
    if (auto cur = std::atomic_load(&this->logger_)) { return cur; }
    std::lock_guard<std::mutex> lg(this->mutex_);
    if (auto cur = std::atomic_load(&this->logger_)) { return cur; }

    auto placeholder = spdlog::null_logger_mt(kLoggerName);
    placeholder->set_level(spdlog::level::off);
    std::atomic_store(&this->logger_, placeholder);
    return placeholder;
}

Status Logger::Rebuild(const Config& cfg)
{
    std::lock_guard<std::mutex> lg(this->mutex_);
    std::shared_ptr<spdlog::logger> logger;
    try {
        logger = BuildSpdLogger(cfg);
    } catch (const std::exception& e) {
        // No KV_ macros here: the Log path re-enters mutex_ (deadlock);
        // stderr only.
        std::fprintf(stderr, "kv client logger rebuild failed: %s (keeping the previous logger)\n",
                     e.what());
        return Status::Error(StatusCode::INTERNAL_ERROR,
                             std::string("logger rebuild failed: ") + e.what());
    } catch (...) {
        std::fprintf(
            stderr,
            "kv client logger rebuild failed: unknown error (keeping the previous logger)\n");
        return Status::Error(StatusCode::INTERNAL_ERROR, "logger rebuild failed: unknown error");
    }

    if (auto old = std::atomic_load(&this->logger_)) { old->flush(); }
    spdlog::drop(kLoggerName);
    spdlog::register_logger(logger);
    spdlog::flush_every(std::chrono::seconds(1));
    std::atomic_store(&this->logger_, logger);
    activeSignature_ = BuildSignature(cfg);
    activeOwnerId_ = cfg.instanceId;
    lastAppliedFull_ = BuildFullSignature(cfg);
    return Status::OK();
}

Status Logger::ApplyConfig(const std::unordered_map<std::string, std::string>& attrs,
                           const std::string& clientId)
{
    Config cfg;
    if (const auto status = ParseLogConfig(attrs, clientId, cfg); !status.ok()) { return status; }
    auto& inst = GetInstance();

    // first-writer-wins: a later instance whose ownership signature differs
    // only gets a warning and the current config stays. Degrades to
    // last-writer-wins under concurrent Init (rare; the warning is
    // best-effort).
    std::string oldSignature;
    std::string oldOwner;
    std::string lastAppliedFull;
    {
        std::lock_guard<std::mutex> lg(inst.mutex_);
        oldSignature = inst.activeSignature_;
        oldOwner = inst.activeOwnerId_;
        lastAppliedFull = inst.lastAppliedFull_;
    }
    const auto newSignature = BuildSignature(cfg);
    if (!oldSignature.empty() && oldSignature != newSignature) {
        KV_WARN_UNLIMITED(
            "kv client log config differs from instance '{}' which already owns the "
            "process-level logger; the first writer wins and the new log.* settings are ignored",
            oldOwner);
        return Status::OK();
    }
    // Already initialized with an identical full config: a no-op (skips the
    // rebuild and the rate-limit rewrite).
    if (!lastAppliedFull.empty() && lastAppliedFull == BuildFullSignature(cfg)) {
        return Status::OK();
    }
    const auto status = inst.Rebuild(cfg);
    if (!status.ok()) { return status; }
    inst.StoreRateLimitParams(cfg);
    return status;
}

void Logger::Flush()
{
    std::lock_guard<std::mutex> lg(this->mutex_);
    if (auto cur = std::atomic_load(&this->logger_)) { cur->flush(); }
}

bool Logger::IsEnabledFor(Level lv)
{
    auto level = SpdLevels[fmt::underlying(lv)];
    auto cur = std::atomic_load(&this->logger_);
    return cur != nullptr && cur->should_log(level);
}

void Logger::StoreRateLimitParams(const Config& cfg)
{
    rate_limit_enabled_.store(cfg.rateLimitEnabled, std::memory_order_relaxed);
    rate_limit_window_ms_.store(cfg.rateLimitWindowMs, std::memory_order_relaxed);
    rate_limit_max_logs_.store(cfg.rateLimitMaxLogs, std::memory_order_relaxed);
}

}  // namespace kv::logger
