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

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <pthread.h>
#include <string>
#include <thread>
#include "log/logger_manager.h"
#include "request/request_manager.h"
#include "scheduler.h"
#include "utils/config_util.h"

/** 仅置调度器中断标志（async-signal-safe 原子 store），任务边界感知退出 */
static void OnSigint(int) { Scheduler::RequestInterrupt(); }

/** 统一收尾：日志 flush 后 _Exit 终止——库线程有退出期不终止缺陷，spdlog::shutdown 会永久阻塞 */
static void CloseAll(Scheduler &scheduler, int exitCode)
{
    scheduler.Shutdown();
    LoggerManager::ShutdownForExit();
    std::fflush(stdout);  // _Exit 不执行 C 流 flush，先刷净缓冲
    std::fflush(stderr);
    std::_Exit(exitCode);
}

int main(int argc, char *argv[])
{
    pthread_setname_np(pthread_self(), "test_main");

    if (argc < 3) {
        std::cerr
            << "usage: " << argv[0]
            << " <test config path> <kv client config path> [input file path, default input.txt]"
            << std::endl;
        return 1;
    }
    const std::string configPath = argv[1];
    const std::string kvClientConfPath = argv[2];
    const std::string inputPath = argc >= 4 ? argv[3] : "input.txt";

    // 声明在 try 外：异常兜底分支也要能对已初始化的调度器统一收尾
    Scheduler scheduler;
    std::string err;
    try {
        // LoggerManager::Init 失败时内部已自清理
        ConfigUtil &config = ConfigUtil::GetInstance();
        if (!config.Load(configPath, err)) {
            std::cerr << "[FAIL] config load failed: " << err << std::endl;
            return 1;
        }
        if (!LoggerManager::Init(config.GetLogConfig(), err)) {
            std::cerr << "[FAIL] logger init failed: " << err << std::endl;
            return 1;
        }
        LOG_WARN("======Test Starting=======");
        LOG_INFO("kvcTestTool v{} starting, test config: {}, kv client config: {}, input: {}",
                 "0.1.0", configPath, kvClientConfPath, inputPath);
        config.Print();

        if (!scheduler.initializeAndRegister(kvClientConfPath, config, err)) {
            LOG_ERROR("scheduler init failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        // 注册须晚于建链：库 Logger 建链期会给 SIGINT 注册吞信号 handler，此处覆盖之
        std::signal(SIGINT, OnSigint);
        std::signal(SIGTERM, OnSigint);

        if (config.GetOnlyConnect()) {
            const int autoDisconnectS = config.GetAutoDisconnect();
            if (autoDisconnectS > 0) {
                LOG_INFO(
                    "onlyconnect=on: connection established, waiting for Ctrl+C or auto "
                    "disconnect after {}s...",
                    autoDisconnectS);
            } else {
                LOG_INFO("onlyconnect=on: connection established, waiting for Ctrl+C to exit...");
            }
            int waitedMs = 0;
            while (!Scheduler::IsInterrupted()) {
                if (autoDisconnectS > 0 && waitedMs >= autoDisconnectS * 1000) { break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                waitedMs += 100;
            }
            bool disconnected = false;
            if (!Scheduler::IsInterrupted() && autoDisconnectS > 0) {
                // 计时到仅断链不退出，供观察断链后状态
                LOG_INFO(
                    "onlyconnect=on: auto disconnect after {}s, disconnected (waiting for "
                    "Ctrl+C to observe post-disconnect state...)",
                    autoDisconnectS);
                scheduler.Shutdown();
                disconnected = true;
            } else {
                LOG_INFO("onlyconnect=on: Ctrl+C received, exiting");
            }
            while (!Scheduler::IsInterrupted()) {  // Shutdown 幂等，断链后重复调用安全
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (disconnected) { LOG_INFO("onlyconnect=on: Ctrl+C received, exiting"); }
            CloseAll(scheduler, 0);
            return 0;
        }

        const int testmode = config.GetTestMode();
        if (testmode != 1 && testmode != 2) {
            std::cerr << "[FAIL] invalid testmode " << testmode << ", expect 1 or 2" << std::endl;
            CloseAll(scheduler, 1);
            return 1;
        }

        RequestManager requestManager;
        requestManager.SetNsIdToName(config.GetNsIdToName());
        if (!requestManager.Load(inputPath, err)) {
            LOG_ERROR("input load failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        if (!scheduler.PrepareExecutors(config, err)) {
            LOG_ERROR("executor prepare failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        if (config.GetMetricsExporter() &&
            !scheduler.StartMetricsExporter(config.GetMetricsExporterPort(), err)) {
            LOG_ERROR("metrics exporter start failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        const bool runOk = scheduler.Run(requestManager, testmode, config.GetRuntime(),
                                         config.GetLoop(), config.GetRateLimitMb(), err);
        if (!runOk) { LOG_ERROR("test flow failed: {}", err); }

        // 中断非失败：退出码 0 但不打完成标记
        if (runOk && Scheduler::IsInterrupted()) {
            LOG_WARN("======Test Interrupted (signal)=======");
        } else if (runOk) {
            LOG_WARN("======Test Completed Successfully=======");
        }

        CloseAll(scheduler, runOk ? 0 : 1);
        return runOk ? 0 : 1;
    } catch (const std::exception &e) {
        // 配置 getter 抛出的异常统一兜底：退出前对已初始化组件收尾
        std::cerr << "[FAIL] " << e.what() << std::endl;
        CloseAll(scheduler, 1);
        return 1;
    }
}
