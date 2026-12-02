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
// 限流窗口默认（log.rate_limit_window_ms 缺省值；Config 与 Logger 共用）。
constexpr uint64_t kDefaultRateLimitWindowMs = 60000;
enum class Level { DEBUG, INFO, WARN, ERROR, CRITICAL };
struct SourceLocation {
    const char* file = "";
    const char* func = "";
    const int32_t line = 0;
};

const char* InternSourceString(std::string&& s);

// Logger 落盘配置：log.* 键族（KvClientConfig::attrs 承载）的解析结果。
// 全部字段带默认值，默认行为与历史现状一致——不配置即零行为变更。
// 单文件承载全部达标级别日志（文件名固定带 _info 段，不按级别分文件）。
struct Config {
    std::string dir{"kv_log"};       // 日志目录（不存在则创建；相对路径相对宿主 CWD）
    std::string fileName;            // 空 = 自动生成 kvc_{instanceId}_info.log
    std::string level{"info"};       // debug/info/warn/error/critical/off（已校验）
    bool console{false};             // 控制台 sink 开关（默认关：嵌入推理框架的库不占宿主
                                     // stdout，需要时 log.console=on 打开；文件侧恒开）
    std::uint64_t maxFiles{3};       // 单实例保留的轮转文件个数（含压缩件）
    std::uint64_t maxFileSizeMb{5};  // 单文件大小上限（MB），超出轮转
    bool rateLimitEnabled{true};     // 调用点限流开关（KV_*_UNLIMITED 宏不受限流）
    std::uint64_t rateLimitWindowMs{kDefaultRateLimitWindowMs};  // 限流窗口（毫秒）
    std::uint32_t rateLimitMaxLogs{3};  // 窗口内单调用点条数上限（状态槽 count 2bits 硬上限 3）
    std::string instanceId;             // 文件名实例段：clientId 或 pid 回退（已 sanitize）
};

// log.* 九键解析（logger 落盘与限流配置的独立解析器，ApplyConfig 的第一步；
// 单测可直接调用）：缺 key 用默认值（不配置=零行为变更）；**配了但非法**
// （未知名/越界/非数字）返回 INVALID_ARGUMENT——错误消息含键名、实际值
// 与期望域，随 Status 上抛给宿主（fail-fast：日志配置写错在 Load/Init
// 阶段即暴露，不静默回落运行）。解析期不打日志（错误走 Status 通道，
// 与日志系统自身是否就绪无关）。
// @param attrs 配置键值（仅消费 log.* 前缀键，其余忽略）
// @param clientId 实例标识（instanceId 段来源；空则回退 pid 段）
// @param cfg 解析结果出参：函数入口即复位为默认值；成功时填全部字段，
//            失败时内容为默认或部分填充（不可使用）
// @return Status::OK 或 INVALID_ARGUMENT（消息自包含）
Status ParseLogConfig(const std::unordered_map<std::string, std::string>& attrs,
                      const std::string& clientId, Config& cfg);

class Logger {
    std::mutex mutex_;
    // 并发契约：Log() 的快路径无锁读、Rebuild() 锁内置换，两者可能并发；
    // C++17 无 atomic<shared_ptr>，全部访问必须经 std::atomic_load/atomic_store
    // 自由函数（libstdc++ 提供），禁止裸读写。
    std::shared_ptr<spdlog::logger> logger_;
    // 限流参数（log.rate_limit_*）：FilterCallSite 热路径 relaxed 读、
    // ApplyConfig 运行期 relaxed 写——参数值自身无跨字段顺序依赖，relaxed 足够。
    std::atomic<bool> rate_limit_enabled_{true};
    std::atomic<uint64_t> rate_limit_window_ms_{kDefaultRateLimitWindowMs};
    std::atomic<uint32_t> rate_limit_max_logs_{3};

public:
    Logger()
    {
        logger_ = nullptr;
        register_crash_flush();
    }

    // 崩溃 flush 信号注册：SIGSEGV/SIGABRT/SIGFPE/SIGILL 的 handler 仅
    // Flush 后返回。刻意不注册 SIGINT——替换宿主 Ctrl+C 的默认终止行为
    // （自定义 handler 返回后进程继续运行）对 dlopen 宿主是行为侵入。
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

    // 显式落盘配置入口（KvClientImpl::Init 接线）：解析 log.* 键族并强制
    // 重建 logger。键值非法时 KV_WARN 并回落默认值，不报错不抛异常（库
    // 语义：不能要求宿主必配日志键）；重建彻底失败（文件系统异常等）返回
    // 非 OK 且保留旧 logger。first-writer-wins（同进程多实例的如实边界）：
    // 首个生效配置的 dir/file_name/instanceId 指纹不同时，后续实例仅
    // KV_WARN 提示并维持现状（返回 OK，不阻断 Init）。
    // @param attrs 配置键值（log.* 前缀键被消费，其余忽略）
    // @param clientId 实例标识（文件名实例段来源；空则回退 pid）
    // @return 重建结果；调用方不应对失败阻断初始化（日志属可降级附属设施）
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

    // first-writer-wins 状态（mutex_ 保护；仅 Rebuild 成功后写入）：
    // activeSignature_ = "dir|fileName|instanceId" 指纹，非空即已有实例
    // 占用进程级日志；activeOwnerId_ 供警告文本引用。MakePlaceholder 的
    // 占位不占用（Init 前/无配置场景不设指纹，ApplyConfig 可正常接管）。
    std::string activeSignature_;
    std::string activeOwnerId_;

    // 重复初始化去重指纹（mutex_ 保护；仅 Rebuild 成功后写入）＝
    // BuildFullSignature(cfg) 全字段指纹。非空且与本次相同 → 已初始化
    // 不再初始化（跳过 Rebuild/限流参数重存）；配置真实变更时不同、
    // 照常重建（level 运行期切换等语义依赖此路径）。
    std::string lastAppliedFull_;

    // 限流参数写入（ApplyConfig 在 Rebuild 成功路径调用：重建失败时整份
    // 配置一致不生效，旧限流参数一并保留）。
    void StoreRateLimitParams(const Config& cfg);

    // Init 前占位 logger：null sink + 级别 off——LOG 初始化前不打印日志、
    // 不建文件与目录（ApplyConfig 的 Rebuild 成功后置换为真实 logger）。
    std::shared_ptr<spdlog::logger> MakePlaceholder();

    // 按解析后的配置重建（锁内：构造新 sinks 成功后才 Flush+drop 旧的并
    // 置换，失败保留现状）。锁内禁止 KV_ 宏（Log 路径会再取 mutex_ 死锁），
    // 失败告警走 stderr。
    Status Rebuild(const Config& cfg);
};

}  // namespace kv::logger

#endif
