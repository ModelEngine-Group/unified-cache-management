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
// 压缩轮转 sink 是 spdlog rotating_file_sink<std::mutex>（即 rotating_file_sink_mt）
// 的模板特化：必须先于本翻译单元内任何 rotating_file_sink_mt 的使用包含，
// 且特化仅在本翻译单元可见（全仓唯一使用点，勿改为经由其他头间接引入）。
#include "compress_rotate_file_sink.h"
#include "logger.h"
namespace kv::logger {
namespace {

// spdlog 注册名（pattern 中 %n 引用；drop/register 按此名操作）
constexpr const char* kLoggerName = "client";

constexpr uint32_t kRateLimitCountBits = 2;
constexpr uint64_t kRateLimitCountMask = (1u << kRateLimitCountBits) - 1u;
constexpr size_t kHashMixMagic = 0x9e3779b97f4a7c15ULL;
constexpr size_t kHashShiftLeft = 12;
constexpr size_t kHashShiftRight = 4;

// compress 特化 sink 的合法参数域：max_files 超过 200000 构造抛异常，为 0
// 会触发其 rotate_ 死循环；max_size 为 0 构造抛异常。解析层前置校验。
constexpr std::uint64_t kMaxFilesUpperBound = 200000;
// maxFileSizeMb 上限：防 MB 到字节的换算溢出（1000000 MB = 1TB，足够任何日志文件）。
constexpr std::uint64_t kMaxFileSizeMbUpperBound = 1000000;

spdlog::level::level_enum SpdLevels[] = {spdlog::level::debug, spdlog::level::info,
                                         spdlog::level::warn, spdlog::level::err,
                                         spdlog::level::critical};

// instanceId 段字符白名单：字母/数字/点/下划线/连字符。
bool IsSafeInstanceChar(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' || c == '_' || c == '-';
}

// instanceId 段 sanitize：clientId 可能来自宿主任意配置，替换路径分隔符等
// 文件名非法字符，防止其注入文件路径。
std::string SanitizeInstanceId(const std::string& raw)
{
    std::string out = raw;
    for (char& c : out) {
        if (!IsSafeInstanceChar(c)) { c = '_'; }
    }
    return out;
}

// pid 回退段："p" 前缀防与配置 clientId 混淆。
std::string FallbackInstanceId() { return "p" + std::to_string(getpid()); }

// 严格无符号整数解析（PR review：stoull 对 "-1" 不报错而是回绕为
// UINT64_MAX——无上界域 [1, inf) 的 log.rate_limit_window_ms 会漏进合法
// 范围，窗口回绕成 ~58 万年 = 事实关闭限流）。from_chars 天然拒绝负号
// （无符号类型不接受 '-'）、末尾残留字符（"100abc"）、前导空白与溢出，
// 且无异常路径。全串消费成功才置 out。
// @return true=解析成功；false=任何非法形态（负号/残留/溢出/空串）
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

// 宽容 bool 解析：on/off/true/false/1/0（大小写不敏感）。
// @return 1=true 0=false -1=无法识别
int ParseBoolValue(const std::string& value)
{
    const std::string lower = ToLowerValue(value);
    if (lower == "on" || lower == "true" || lower == "1") { return 1; }
    if (lower == "off" || lower == "false" || lower == "0") { return 0; }
    return -1;
}

// first-writer-wins 比对指纹：dir|fileName|instanceId 三元组。
std::string BuildSignature(const Config& cfg)
{
    return cfg.dir + "|" + cfg.fileName + "|" + cfg.instanceId;
}

// 重复初始化去重指纹：全部配置字段（含 level/限流——比 ownership 指纹宽）。
// 已初始化且此指纹相同 → ApplyConfig 不再重建（Load→Init 同 conf 的第二遍
// 为纯 no-op）；字段真实变更（如运行期切 level）时指纹随之变化，照常重建。
std::string BuildFullSignature(const Config& cfg)
{
    return BuildSignature(cfg) + "|" + cfg.level + "|" + (cfg.console ? "1" : "0") + "|" +
           std::to_string(cfg.maxFiles) + "|" + std::to_string(cfg.maxFileSizeMb) + "|" +
           (cfg.rateLimitEnabled ? "1" : "0") + "|" + std::to_string(cfg.rateLimitWindowMs) + "|" +
           std::to_string(cfg.rateLimitMaxLogs);
}

// 纯构造：按 cfg 组装 async_logger（不注册、不碰 Logger 状态，由调用方在
// 锁内调用并 catch 异常）。失败途径：目录创建/sink 构造抛异常。
std::shared_ptr<spdlog::logger> BuildSpdLogger(const Config& cfg)
{
    const std::string fileName =
        cfg.fileName.empty() ? "kvc_" + cfg.instanceId + "_info.log" : cfg.fileName;
    const std::string logPath = (std::filesystem::path(cfg.dir) / fileName).string();
    std::filesystem::create_directories(cfg.dir);  // 幂等；失败抛 filesystem_error

    if (!spdlog::thread_pool()) { spdlog::init_thread_pool(8192, 1); }
    std::vector<spdlog::sink_ptr> sinks;
    // 文件 sink 恒开（compress 特化：首写才打开，无日志进程不留空文件）。
    sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
        logPath, cfg.maxFileSizeMb * 1024 * 1024, cfg.maxFiles));
    if (cfg.console) { sinks.push_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>()); }

    auto logger = std::make_shared<spdlog::async_logger>(
        kLoggerName, sinks.begin(), sinks.end(), spdlog::thread_pool(),
        spdlog::async_overflow_policy::overrun_oldest);
    logger->set_pattern("%Y-%m-%d %H:%M:%S.%f KV_%n [%^%L%$] %P,%t [%s:%#,%!]  %v");
    // 级别同时作用于文件与控制台；from_str 认可 "warn" 别名。
    logger->set_level(spdlog::level::from_str(cfg.level));
    logger->flush_on(spdlog::level::warn);
    return logger;
}

}  // namespace

// log.* 九键解析：契约见 spdlog_logger.h 的函数注释。
Status ParseLogConfig(const std::unordered_map<std::string, std::string>& attrs,
                      const std::string& clientId, Config& cfg)
{
    cfg = Config{};
    // instanceId：clientId 非空用之（sanitize 防路径注入），空回退 pid 段。
    cfg.instanceId = clientId.empty() ? FallbackInstanceId() : SanitizeInstanceId(clientId);

    auto find = [&attrs](const char* key) -> const std::string* {
        const auto it = attrs.find(key);
        return it == attrs.end() ? nullptr : &it->second;
    };
    // 非法配置的错误返回：INVALID_ARGUMENT + 自包含消息（键名/实际值/期望域），
    // 随 Status 上抛给宿主——不依赖日志系统自身就绪与否。
    auto invalid = [](const std::string& message) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, message);
    };

    // 空 value 视同未配置（保持默认）。
    const auto* dirValue = find("log.dir");
    if (dirValue != nullptr && !dirValue->empty()) { cfg.dir = *dirValue; }

    // 空 file_name = 自动生成；显式配置则原样使用（实例隔离责任随之转移给配置者）。
    const auto* fileNameValue = find("log.file_name");
    if (fileNameValue != nullptr) { cfg.fileName = *fileNameValue; }

    const auto* levelValue = find("log.level");
    if (levelValue != nullptr && !levelValue->empty()) {
        const std::string level = ToLowerValue(*levelValue);
        // from_str 对未知名返回 off；显式 off 合法（全静默）。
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

    // 限流三键（环境变量通道已退役，log.* 是唯一配置面）。开关与落盘键同款
    // 宽容 bool 解析；窗口 0 拒绝（每条都开新窗口 = 事实关闭限流，语义歧义）；
    // 条数域 [1, 3]——限流状态槽 count 字段 2 bits，超出即拒绝（取代旧
    // 环境变量的 clamp 行为，非法显式化）。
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
        // 严格解析（PR review 修复点）："-1" 经 stoull 回绕 UINT64_MAX 会
        // 混过 [1, inf) 域检查——from_chars 直接拒绝负号，不再有回绕路径。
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
    // 无锁快路径（每条日志必经）：与 Rebuild 的置换并发，须原子读。
    if (auto cur = std::atomic_load(&this->logger_)) { return cur; }
    std::lock_guard<std::mutex> lg(this->mutex_);
    if (auto cur = std::atomic_load(&this->logger_)) { return cur; }

    // LOG 初始化前不打印日志：null sink 丢弃一切、级别 off（IsEnabledFor
    // 为 false，上游可跳过昂贵格式化），不建文件与目录、不占
    // first-writer-wins 指纹。ApplyConfig 的 Rebuild 成功后置换为真实
    // logger；此处建的占位随后 Flush（no-op）与 drop 置换，无残留。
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
        // 锁内禁用 KV_ 宏：Log 路径会再次获取 mutex_ 造成死锁；失败告警走 stderr。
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

    // 构造全部成功才退役旧 logger：Flush 排空旧异步队列（占位 logger 为
    // null sink，no-op）、drop 撤注册后再注册新者。
    if (auto old = std::atomic_load(&this->logger_)) { old->flush(); }
    spdlog::drop(kLoggerName);  // 未注册时为 no-op
    spdlog::register_logger(logger);
    spdlog::flush_every(std::chrono::seconds(1));
    std::atomic_store(&this->logger_, logger);
    activeSignature_ = BuildSignature(cfg);
    activeOwnerId_ = cfg.instanceId;
    lastAppliedFull_ = BuildFullSignature(cfg);  // 去重指纹：成功生效后记录
    return Status::OK();
}

Status Logger::ApplyConfig(const std::unordered_map<std::string, std::string>& attrs,
                           const std::string& clientId)
{
    // 解析在锁外进行；非法配置以 INVALID_ARGUMENT 上抛（消息自包含，
    // 不依赖日志系统是否就绪），由调用方（LoadFromFile/Init）决定阻断。
    Config cfg;
    if (const auto status = ParseLogConfig(attrs, clientId, cfg); !status.ok()) { return status; }
    auto& inst = GetInstance();

    // first-writer-wins（进程级单例的如实边界）：后续实例的配置指纹与首个
    // 生效实例不同时警告并维持现状。并发 Init 下退化为后写者胜（低频路
    // 径，警告尽力而为）。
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
    // 重复初始化校验：已初始化且完整配置指纹相同（Load→Init 同 conf 的
    // 第二遍）→ 不再初始化，跳过 Rebuild 与限流参数重存（零重建开销）。
    // 指纹含全部字段，配置真实变更（运行期切 level/调限流）时不同、
    // 照常走重建生效路径。
    if (!lastAppliedFull.empty() && lastAppliedFull == BuildFullSignature(cfg)) {
        return Status::OK();
    }
    // 指纹通过且重建成功才生效限流参数（重建失败时整份配置一致不生效）；
    // 同指纹配置变更走 Rebuild 路径，限流参数随之更新。限流三键不参与
    // ownership 指纹比对（指纹管文件归属冲突），被拒时随整份配置一并忽略。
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
