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
#include <string>
#include <unordered_map>
#include "utils/config_parse.h"
#include "utils/log_config_util.h"

enum class PerfMode { OFF, ON, ON_HIGH };

/**
 * 全局配置中心（单例）：原始键值以 string 缓存，getter 按需解析；缺 key / 坏值抛
 * std::runtime_error（由 main 统一 catch）；Load/Check 为 bool + err 契约。
 * 需要读配置的组件在初始化入口显式传入实例引用，不在内部直接访问单例
 */
class ConfigUtil {
public:
    static ConfigUtil &GetInstance();

    bool Load(const std::string &path, std::string &err);  // 解析+剥离行内注释+日志项+Check

    // ---- 测试通用参数 ----
    int GetTestMode() const { return config_parse::RequireInt(values_, "testmode"); }
    int GetRuntime() const { return config_parse::RequireInt(values_, "runtime"); }
    int GetLoop() const { return config_parse::RequireInt(values_, "loop"); }
    PerfMode GetPerfMode() const
    {
        const auto value = config_parse::RequireValue(values_, "perf");
        if (value == "on_high") { return PerfMode::ON_HIGH; }
        return value == "on" ? PerfMode::ON : PerfMode::OFF;
    }
    std::size_t GetDetailValueBytes() const  // 0 不截断
    {
        const int bytes = config_parse::OptionalInt(values_, "detail_value_bytes", 1024);
        return bytes > 0 ? static_cast<std::size_t>(bytes) : 0;
    }
    bool GetOnlyConnect() const
    {
        return config_parse::RequireValue(values_, "onlyconnect") == "on";
    }
    int GetAutoDisconnect() const { return config_parse::RequireInt(values_, "autodisconnect"); }
    int GetRateLimitMb() const  // 0 不限速
    {
        return config_parse::OptionalInt(values_, "ratelimit_mb", 0);
    }
    int GetP99IntervalSecs() const  // 0 禁用
    {
        return config_parse::OptionalInt(values_, "p99_interval_s", 10);
    }
    int GetInflightCount() const  // 单 worker 同时在飞任务数；1 即同步执行形态
    {
        return config_parse::OptionalInt(values_, "inflightcount", 1);
    }
    bool GetMetricsExporter() const  // on 启动 /metrics HTTP 端点
    {
        return config_parse::OptionalValue(values_, "metrics_exporter", "off") == "on";
    }
    bool GetStrongConsistency() const  // on：本进程 load 走 LoadAsyncWithConsistence
    {
        return config_parse::OptionalValue(values_, "strongconsistency", "off") == "on";
    }
    int GetMetricsExporterPort() const
    {
        return config_parse::OptionalInt(values_, "metrics_exporter_port", 9450);
    }
    int GetStartCoreId() const { return config_parse::RequireInt(values_, "startcoreid"); }
    int GetNumJobs() const { return config_parse::RequireInt(values_, "numjobs"); }
    std::size_t GetBufferSize() const { return config_parse::RequireSize(values_, "buffersize"); }
    std::size_t GetBufferCount() const { return config_parse::RequireSize(values_, "buffercount"); }
    std::string GetBufferType() const { return config_parse::RequireValue(values_, "buffertype"); }
    int GetDeviceId() const { return config_parse::RequireInt(values_, "deviceid"); }

    /** input ns 字段为纯数字（nsid）时的置换表，值格式 [{id,name},{id,name}]；
     *  键未配置返回空表（空表时 input 出现数字 ns 由 RequestManager 解析报错）；
     *  坏格式首次访问时抛 runtime_error（main 统一 catch） */
    const std::unordered_map<std::uint64_t, std::string> &GetNsIdToName() const;

    const LogConfigUtil &GetLogConfig() const { return logConfig_; }

    void Print() const;

    ConfigUtil(const ConfigUtil &) = delete;
    ConfigUtil &operator=(const ConfigUtil &) = delete;

private:
    ConfigUtil() = default;

    bool Check(std::string &err);

    std::unordered_map<std::string, std::string> values_;  // 原始键值（全 string，不含日志键）
    LogConfigUtil logConfig_;                              // log.* 键解析结果
    mutable std::unordered_map<std::uint64_t, std::string> nsIdToName_;  // 惰性解析缓存
    mutable bool nsIdToNameParsed_{false};
};

/** 从 kv client conf 提取 client.clientId（兼容 client.client_id 写法）；文件缺失或未配置返回空串
 */
std::string ReadKvClientId(const std::string &confPath);
