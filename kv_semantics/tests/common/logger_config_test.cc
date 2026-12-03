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

// gtest_discover_tests runs each case in its own process, so the Logger
// singleton is fresh per case. If cases ever batch in one process, the
// placeholder-silence case must run before the first ApplyConfig.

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

// Flush() is async: file-based assertions converge via deadline polling.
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

TEST(LoggerConfigTest, ParseLogConfigDefaults)
{
    kv::logger::Config cfg;
    const auto status = ParseLogConfig({}, "", cfg);
    EXPECT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(cfg.dir, "kv_log");
    EXPECT_TRUE(cfg.fileName.empty());
    EXPECT_EQ(cfg.level, "info");
    EXPECT_FALSE(cfg.console);
    EXPECT_EQ(cfg.maxFiles, 3u);
    EXPECT_EQ(cfg.maxFileSizeMb, 5u);
    EXPECT_TRUE(cfg.rateLimitEnabled);
    EXPECT_EQ(cfg.rateLimitWindowMs, 60000u);
    EXPECT_EQ(cfg.rateLimitMaxLogs, 3u);
    EXPECT_EQ(cfg.instanceId, "p" + std::to_string(getpid()));
}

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
    EXPECT_EQ(cfg.level, "warn");
    EXPECT_TRUE(cfg.console);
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
                        {"log.level",            "off"},
                        {"log.dir",              ""   },
    },
                    "m", minCfg)
                    .ok());
    EXPECT_EQ(minCfg.maxFiles, 1u);
    EXPECT_EQ(minCfg.maxFileSizeMb, 1u);
    EXPECT_EQ(minCfg.level, "off");
    EXPECT_EQ(minCfg.dir, "kv_log");
}

TEST(LoggerConfigTest, ParseLogConfigInvalidValuesRejected)
{
    const std::vector<std::unordered_map<std::string, std::string>> badCases{
        {{"log.level", "verbose"}},      {{"log.console", "maybe"}},
        {{"log.max_files", "0"}},  // 0 spins rotate_ forever
        {{"log.max_files", "200001"}},   {{"log.max_files", "nan"}},
        {{"log.max_file_size_mb", "0"}}, {{"log.max_file_size_mb", "big"}},
        {{"log.max_files", "10abc"}},    {{"log.max_file_size_mb", " 42"}},
    };
    for (const auto& attrs : badCases) {
        kv::logger::Config cfg;
        const auto status = ParseLogConfig(attrs, "fb", cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT) << "case: " << status.message;
        EXPECT_NE(status.message.find("log."), std::string::npos)
            << "case: message must name the offending key";
    }
}

TEST(LoggerConfigTest, ParseLogConfigRateLimitDomainChecks)
{
    const std::vector<std::unordered_map<std::string, std::string>> badCases{
        {{"log.rate_limit_enabled", "maybe"}},
        {{"log.rate_limit_window_ms", "0"}},
        {{"log.rate_limit_window_ms", "nan"}},
        {{"log.rate_limit_window_ms", "-1"}},  // stoull would wrap this to UINT64_MAX
        {{"log.rate_limit_max_logs", "0"}},
        {{"log.rate_limit_max_logs", "4"}},  // 2-bit count field caps at 3
        {{"log.rate_limit_max_logs", "big"}},
        {{"log.rate_limit_max_logs", "-1"}},
    };
    for (const auto& attrs : badCases) {
        kv::logger::Config cfg;
        const auto status = ParseLogConfig(attrs, "rl", cfg);
        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT) << "case: " << status.message;
        EXPECT_NE(status.message.find("log.rate_limit"), std::string::npos)
            << "case: message must name the offending key";
    }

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

TEST(LoggerConfigTest, ParseLogConfigSanitizesInstanceId)
{
    kv::logger::Config cfg;
    ASSERT_TRUE(ParseLogConfig({}, "a/b:c d*e?", cfg).ok());
    EXPECT_EQ(cfg.instanceId, "a_b_c_d_e_");
}

// The compress sink opens on first write: log before asserting the file.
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

// level stays out of the ownership signature: same-signature reconfig rebuilds.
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

// "B never appears" is only sound once the second marker is on disk.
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

// Dedup itself is unobservable; this locks that logging still works after it.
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

// Must be the first log use in the process (fresh singleton per case).
TEST(LoggerConfigTest, PlaceholderSilentBeforeApplyConfig)
{
    std::error_code ec;
    std::filesystem::remove_all("kv_log", ec);
    KV_INFO_UNLIMITED("placeholder silence marker before any ApplyConfig");
    kv::logger::Flush();
    EXPECT_FALSE(std::filesystem::exists("kv_log"));
}

}  // namespace kv::test
