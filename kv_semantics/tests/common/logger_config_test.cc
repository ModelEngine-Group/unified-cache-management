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

// logger 落盘与限流配置（log.* 键族）单测。
//
// 测试因子分解：
//   F1 九键解析     {默认值 / 全键覆盖 / 非法值 INVALID_ARGUMENT / 合法边界 / 限流三键域校验}
//   F2 实例段       {clientId 直用 / 空回退 pid 段 / 路径非法字符 sanitize}
//   F3 落盘行为     {自动文件名 / 显式文件名 / 级别过滤随重建生效}
//   F4 共享语义     {first-writer-wins / Init 前占位静默（无文件无目录）}
// 断言面：ParseLogConfig 纯解析（出参 + Status）+ ApplyConfig 落盘产物
// （filesystem）。非法配置走 Status 通道断言（错误消息自包含），不依赖
// 日志系统就绪。
//
// 执行前提：gtest_discover_tests 按用例独立进程运行（tests/CMakeLists.txt
// 现状），进程级 Logger 单例在每个用例中全新——用例间无状态依赖。若将来
// 切换为同进程批跑，F4 的占位静默用例需重排（首个 ApplyConfig 前置）。
// console 条件 sink 仅覆盖配置解析断言（stdout 捕获不值当，如实声明）。

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "logger/logger.h"
#include "logger/spdlog_logger.h"

namespace kv::test {
namespace {

using kv::logger::ApplyConfig;
using kv::logger::Level;
using kv::logger::ParseLogConfig;

// async logger 的 Flush() 仅向写线程队列投递 flush 消息后立即返回，主线程
// 无法同步等待落盘——落盘类断言的时序收敛只能靠带 deadline 的轮询。
bool WaitForFile(const std::filesystem::path& file,
                 std::chrono::milliseconds limit = std::chrono::milliseconds(2000))
{
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::filesystem::exists(file)) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return std::filesystem::exists(file);
}

// 轮询等待文件内容出现指定串（写线程已处理完该条消息的确凿信号，随后
// 的「另一个文件不出现」断言才有时序依据）。
bool WaitForFileContent(const std::filesystem::path& file, const std::string& needle,
                        std::chrono::milliseconds limit = std::chrono::milliseconds(2000))
{
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::filesystem::exists(file)) {
            std::ifstream in{file, std::ios::binary};
            std::string content{std::istreambuf_iterator<char>{in},
                                std::istreambuf_iterator<char>{}};
            if (content.find(needle) != std::string::npos) { return true; }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

// 唯一临时日志目录（RAII：构造创建、析构递归清理；pid + 进程内计数保证
// 同进程多实例不冲突，跨用例进程靠 pid 区分）。
class TempLogDir {
public:
    TempLogDir()
        : path_(
              std::filesystem::temp_directory_path() /
              ("kv_log_cfg_test_" + std::to_string(getpid()) + "_" + std::to_string(NextCounter())))
    {
        std::filesystem::create_directories(path_);
    }
    ~TempLogDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempLogDir(const TempLogDir&) = delete;
    TempLogDir& operator=(const TempLogDir&) = delete;

    const std::string& str() const { return pathStr_; }
    std::filesystem::path path() const { return path_; }

private:
    static int NextCounter()
    {
        static std::atomic<int> counter{0};
        return counter.fetch_add(1) + 1;
    }

    std::filesystem::path path_;
    std::string pathStr_{path_.string()};
};

}  // namespace

// F1：空 attrs 全默认（与历史现状一致——不配置即零行为变更）+ F2 pid 回退段。
TEST(LoggerConfigTest, ParseLogConfigDefaults)
{
    kv::logger::Config cfg;
    const auto status = ParseLogConfig({}, "", cfg);
    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.dir, "kv_log");
    EXPECT_TRUE(cfg.fileName.empty());
    EXPECT_EQ(cfg.level, "info");
    EXPECT_FALSE(cfg.console);  // 默认关：库不占宿主 stdout
    EXPECT_EQ(cfg.maxFiles, 3u);
    EXPECT_EQ(cfg.maxFileSizeMb, 5u);
    // 限流默认与退役前环境变量缺省一致（开/60s/3 条）。
    EXPECT_TRUE(cfg.rateLimitEnabled);
    EXPECT_EQ(cfg.rateLimitWindowMs, 60000u);
    EXPECT_EQ(cfg.rateLimitMaxLogs, 3u);
    EXPECT_EQ(cfg.instanceId, "p" + std::to_string(getpid()));
}

// F1：九键全量覆盖 + 大小写不敏感 + 合法边界值（max_files/max_size 下界）。
TEST(LoggerConfigTest, ParseLogConfigOverridesAllKeys)
{
    const std::unordered_map<std::string, std::string> attrs{
        {"log.dir",                  "/var/tmp/kvc"},
        {"log.file_name",            "my.log"      },
        {"log.level",                "WARN"        },
        {"log.console",              "on"          },
        {"log.max_files",            "10"          },
        {"log.max_file_size_mb",     "42"          },
        {"log.rate_limit_enabled",   "false"       },
        {"log.rate_limit_window_ms", "120000"      },
        {"log.rate_limit_max_logs",  "1"           },
    };
    kv::logger::Config cfg;
    ASSERT_TRUE(ParseLogConfig(attrs, "inst42", cfg).ok());
    EXPECT_EQ(cfg.dir, "/var/tmp/kvc");
    EXPECT_EQ(cfg.fileName, "my.log");
    EXPECT_EQ(cfg.level, "warn");  // 大小写不敏感，统一小写存储
    EXPECT_TRUE(cfg.console);      // 显式配置打开（默认关，覆盖路径测开）
    EXPECT_EQ(cfg.maxFiles, 10u);
    EXPECT_EQ(cfg.maxFileSizeMb, 42u);
    EXPECT_FALSE(cfg.rateLimitEnabled);
    EXPECT_EQ(cfg.rateLimitWindowMs, 120000u);
    EXPECT_EQ(cfg.rateLimitMaxLogs, 1u);
    EXPECT_EQ(cfg.instanceId, "inst42");

    kv::logger::Config minCfg;
    ASSERT_TRUE(ParseLogConfig(
                    {
                        {"log.max_files",        "1"  },
                        {"log.max_file_size_mb", "1"  },
                        {"log.level",            "off"}, // 显式 off 合法（全静默）
                        // 空 value 视同未配置（保持默认，合法）。
                        {"log.dir",              ""   },
    },
                    "m", minCfg)
                    .ok());
    EXPECT_EQ(minCfg.maxFiles, 1u);
    EXPECT_EQ(minCfg.maxFileSizeMb, 1u);
    EXPECT_EQ(minCfg.level, "off");
    EXPECT_EQ(minCfg.dir, "kv_log");
}

// F1：非法值返回 INVALID_ARGUMENT（fail-fast：配了但写错在 Load/Init 阶段
// 即暴露，消息自包含含键名；错误走 Status 通道，与日志系统就绪与否无关）。
TEST(LoggerConfigTest, ParseLogConfigInvalidValuesRejected)
{
    const std::vector<std::unordered_map<std::string, std::string>> badCases{
        {{"log.level", "verbose"}},
        {{"log.console", "maybe"}},
        {{"log.max_files", "0"}},       // 0 会触发 sink rotate_ 死循环
        {{"log.max_files", "200001"}},  // 超出 sink 构造上限
        {{"log.max_files", "nan"}},
        {{"log.max_file_size_mb", "0"}},  // 0 令 sink 构造抛异常
        {{"log.max_file_size_mb", "big"}},
        {{"log.max_files", "10abc"}},       // 末尾残留字符（stoull 静默取 10）
        {{"log.max_file_size_mb", " 42"}},  // 前导空白（stoull 跳过，from_chars 拒绝）
    };
    for (const auto& attrs : badCases) {
        kv::logger::Config cfg;
        const auto status = ParseLogConfig(attrs, "fb", cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT) << "case: " << status.message;
        EXPECT_NE(status.message.find("log."), std::string::npos)
            << "case: message must name the offending key";
    }
}

// F1：限流三键（v1.2 迁入 log.*）：域拒绝语义——窗口 0（事实关闭限流）与
// 条数超状态槽 2bits 硬上限均返回 INVALID_ARGUMENT，取代旧环境变量的
// clamp 静默截断。
TEST(LoggerConfigTest, ParseLogConfigRateLimitDomainChecks)
{
    const std::vector<std::unordered_map<std::string, std::string>> badCases{
        {{"log.rate_limit_enabled", "maybe"}},
        {{"log.rate_limit_window_ms", "0"}},  // 0 = 每条开新窗口，语义歧义拒绝
        {{"log.rate_limit_window_ms", "nan"}},
        {{"log.rate_limit_window_ms", "-1"}},  // PR review 修复：stoull 回绕 UINT64_MAX
                                               // 混过 [1, inf) 域检查（~58 万年窗口=关闭限流）
        {{"log.rate_limit_max_logs", "0"}},
        {{"log.rate_limit_max_logs", "4"}},  // 状态槽 count 2bits 硬上限 3
        {{"log.rate_limit_max_logs", "big"}},
        {{"log.rate_limit_max_logs", "-1"}},  // stoul 回绕 ULONG_MAX（严格解析直接拒绝）
    };
    for (const auto& attrs : badCases) {
        kv::logger::Config cfg;
        const auto status = ParseLogConfig(attrs, "rl", cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT) << "case: " << status.message;
        EXPECT_NE(status.message.find("log.rate_limit"), std::string::npos)
            << "case: message must name the offending key";
    }

    // 合法边界：窗口下界 1、条数上下界 [1,3]。
    kv::logger::Config edgeCfg;
    ASSERT_TRUE(ParseLogConfig(
                    {
                        {"log.rate_limit_window_ms", "1"},
                        {"log.rate_limit_max_logs",  "3"},
    },
                    "rl", edgeCfg)
                    .ok());
    EXPECT_EQ(edgeCfg.rateLimitWindowMs, 1u);
    EXPECT_EQ(edgeCfg.rateLimitMaxLogs, 3u);
}

// F2：clientId 携带路径分隔符等文件名非法字符时 sanitize 为白名单字符。
TEST(LoggerConfigTest, ParseLogConfigSanitizesInstanceId)
{
    kv::logger::Config cfg;
    ASSERT_TRUE(ParseLogConfig({}, "a/b:c d*e?", cfg).ok());
    EXPECT_EQ(cfg.instanceId, "a_b_c_d_e_");
}

// F3：自动文件名 kvc_{instanceId}_info.log 落盘（compress 特化首写才开
// 文件——断言前必须实际写一条日志并轮询等待写线程落盘）。
TEST(LoggerConfigTest, ApplyConfigCreatesInstanceFile)
{
    TempLogDir dir;
    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir", dir.str()}
    },
                    "id1")
                    .ok());
    KV_INFO_UNLIMITED("logger config test marker for id1");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFile(dir.path() / "kvc_id1_info.log"));
}

// F3：显式 log.file_name 原样使用（不再拼实例段）。
TEST(LoggerConfigTest, ApplyConfigExplicitFileName)
{
    TempLogDir dir;
    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir",       dir.str()            },
                        {"log.file_name", "custom_instance.log"}
    },
                    "ignored")
                    .ok());
    KV_INFO_UNLIMITED("logger config test marker for explicit file name");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFile(dir.path() / "custom_instance.log"));
}

// F3：同签名重配（level 不进 first-writer-wins 指纹）强制重建，级别过滤
// 随重建即时生效。
TEST(LoggerConfigTest, ApplyConfigLevelRebuildTakesEffect)
{
    TempLogDir dir;
    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir",   dir.str()},
                        {"log.level", "debug"  }
    },
                    "idL")
                    .ok());
    EXPECT_TRUE(kv::logger::isEnabledFor(Level::DEBUG));

    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir",   dir.str()},
                        {"log.level", "error"  }
    },
                    "idL")
                    .ok());
    EXPECT_FALSE(kv::logger::isEnabledFor(Level::DEBUG));
    EXPECT_FALSE(kv::logger::isEnabledFor(Level::WARN));
    EXPECT_TRUE(kv::logger::isEnabledFor(Level::ERROR));
}

// F4：first-writer-wins——后续实例的不同配置指纹（dir/instanceId）仅警告
// 并维持现状（返回 OK 不阻断 Init，B 配置完全不落盘）。B 文件只在 B 配置
// 被接受后的首条日志才出现，故「B 不存在」断言以 second marker 已写盘为
// 时序依据。
TEST(LoggerConfigTest, FirstWriterWinsKeepsFirstConfig)
{
    TempLogDir dirA;
    TempLogDir dirB;
    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir", dirA.str()}
    },
                    "idA")
                    .ok());
    KV_INFO_UNLIMITED("first writer marker");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFile(dirA.path() / "kvc_idA_info.log"));

    EXPECT_TRUE(ApplyConfig(
                    {
                        {"log.dir", dirB.str()}
    },
                    "idB")
                    .ok());
    KV_INFO_UNLIMITED("second writer marker");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFileContent(dirA.path() / "kvc_idA_info.log", "second writer marker"));
    EXPECT_FALSE(std::filesystem::exists(dirB.path() / "kvc_idB_info.log"));
}

// F4：重复同配置 Apply = 已初始化不再初始化（完整配置指纹去重，跳过
// Rebuild）。去重本身外部不可观测（跳过与重建的可观测行为等价），本用例
// 锁定跳过路径的功能不回归：第二遍后日志照常写入；同 ownership 指纹但
// level 变化的真实重建语义（ApplyConfigLevelRebuildTakesEffect 覆盖）
// 与去重共存。
TEST(LoggerConfigTest, RepeatApplySameConfigKeepsLogging)
{
    TempLogDir dir;
    ASSERT_TRUE(ApplyConfig(
                    {
                        {"log.dir", dir.str()}
    },
                    "idR")
                    .ok());
    KV_INFO_UNLIMITED("first marker for idR");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFileContent(dir.path() / "kvc_idR_info.log", "first marker"));

    // 第二遍同配置（Load→Init 同 conf 场景）：应被去重跳过且日志功能不变。
    EXPECT_TRUE(ApplyConfig(
                    {
                        {"log.dir", dir.str()}
    },
                    "idR")
                    .ok());
    KV_INFO_UNLIMITED("second marker after dedup repeat apply");
    kv::logger::Flush();
    EXPECT_TRUE(WaitForFileContent(dir.path() / "kvc_idR_info.log", "second marker after dedup"));
}

// F4：LOG 初始化（ApplyConfig）之前不打印日志——占位 logger 为 null sink
// （级别 off），打日志既不建文件也不建目录。执行前提见文件头注释：本用例
// 必须是进程内首次日志。
TEST(LoggerConfigTest, PlaceholderSilentBeforeApplyConfig)
{
    // 防御：清掉 CWD 可能的历史残留，保证「不存在」断言归因于占位静默。
    std::error_code ec;
    std::filesystem::remove_all("kv_log", ec);
    KV_INFO_UNLIMITED("placeholder silence marker before any ApplyConfig");
    kv::logger::Flush();
    EXPECT_FALSE(std::filesystem::exists("kv_log"));
}

}  // namespace kv::test
