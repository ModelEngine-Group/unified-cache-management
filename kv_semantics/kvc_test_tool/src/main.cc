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

/** SIGINT/SIGTERM 处理器：仅置调度器中断标志（async-signal-safe 原子 store），任务边界感知退出 */
static void OnSigint(int) { Scheduler::RequestInterrupt(); }

/**
 * 统一收尾：初始化逆序回收组件（Shutdown 幂等可重入），日志 flush 落盘后 _Exit
 * 终止——库线程存在退出期不终止缺陷，spdlog::shutdown 会永久阻塞（跳过静态析构）。
 * @param scheduler 调度器（生命周期由 main 栈保证）
 * @param exitCode 进程退出码（正常 0，失败分支 1）
 */
static void CloseAll(Scheduler &scheduler, int exitCode)
{
    scheduler.Shutdown();
    LoggerManager::ShutdownForExit();
    // _Exit 不执行 C 流 flush，先把 stdout/stderr 缓冲刷净
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(exitCode);
}

/**
 * 程序入口：初始化日志与调度器（kv client 建链 + 值缓冲池注册）后按 onlyconnect 分流
 * ——on 建链后挂起等 Ctrl+C（autodisconnect>0 计满 n 秒自动断链但不退出）；off 解析
 * input 流量文件驱动测试（runtime/loop 控制）、输出指标与结束标记；配置 getter 抛出
 * 的异常统一 catch 报错退出，全部路径经 CloseAll 统一收尾。
 * @param argv[1] 测试配置文件路径
 * @param argv[2] kv client 配置文件路径
 * @param argv[3] 流量模型输入文件路径（可缺省，缺省取启动目录下 input.txt）
 */
int main(int argc, char *argv[])
{
    // 主线程命名（调试可见；上限 15 字符）
    pthread_setname_np(pthread_self(), "test_main");

    // ---- 参数解析 ----
    if (argc < 3) {
        std::cerr
            << "usage: " << argv[0]
            << " <test config path> <kv client config path> [input file path, default input.txt]"
            << std::endl;
        return 1;
    }
    const std::string configPath = argv[1];
    const std::string kvClientConfPath = argv[2];
    // input 可缺省：缺省取启动目录下 input.txt
    const std::string inputPath = argc >= 4 ? argv[3] : "input.txt";

    // 调度器生命周期归 main 栈；异常兜底分支同样要能对它统一收尾，声明在 try 之外
    Scheduler scheduler;
    std::string err;
    try {
        // ---- 配置与日志初始化（此时无组件资源；LoggerManager::Init 失败时内部已自清理）----
        ConfigUtil &config = ConfigUtil::GetInstance();
        if (!config.Load(configPath, err)) {
            std::cerr << "[FAIL] config load failed: " << err << std::endl;
            return 1;
        }
        if (!LoggerManager::Init(config.GetLogConfig(), err)) {
            std::cerr << "[FAIL] logger init failed: " << err << std::endl;
            return 1;
        }
        // 启动标记行（与完成标记对称）
        LOG_WARN("======Test Starting=======");
        LOG_INFO("kvcTestTool v{} starting, test config: {}, kv client config: {}, input: {}",
                 "0.1.0", configPath, kvClientConfPath, inputPath);
        config.Print();

        // ---- 调度器初始化：建链 + 值缓冲池分配注册（两模式共用）----
        if (!scheduler.initializeAndRegister(kvClientConfPath, config, err)) {
            LOG_ERROR("scheduler init failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        // 信号注册须晚于建链：库 Logger 在建链期给 SIGINT 注册吞信号 handler（只刷日志
        // 不退出），此处覆盖之；SIGTERM 一并接入中断路径（外部 kill 同 Ctrl+C 优雅退出）
        std::signal(SIGINT, OnSigint);
        std::signal(SIGTERM, OnSigint);

        // ---- 只建链模式：建链完成后挂起；autodisconnect>0 时计时 n 秒自动断链，
        //      断链后不退出，继续挂起等 Ctrl+C ----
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
            // 100ms 轮询等待 SIGINT / 计满 n 秒
            int waitedMs = 0;
            while (!Scheduler::IsInterrupted()) {
                if (autoDisconnectS > 0 && waitedMs >= autoDisconnectS * 1000) { break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                waitedMs += 100;
            }
            bool disconnected = false;
            if (!Scheduler::IsInterrupted() && autoDisconnectS > 0) {
                // 计时到：仅断链（发送断链协议帧、销毁 QP），不退出
                LOG_INFO(
                    "onlyconnect=on: auto disconnect after {}s, disconnected (waiting for "
                    "Ctrl+C to observe post-disconnect state...)",
                    autoDisconnectS);
                scheduler.Shutdown();
                disconnected = true;
            } else {
                LOG_INFO("onlyconnect=on: Ctrl+C received, exiting");
            }
            // 断链后观察期等待 SIGINT 再退出（Scheduler::Shutdown 幂等，重复调用安全）
            while (!Scheduler::IsInterrupted()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (disconnected) { LOG_INFO("onlyconnect=on: Ctrl+C received, exiting"); }
            CloseAll(scheduler, 0);
            return 0;
        }

        // ---- 执行模式（onlyconnect=off）：input 为唯一驱动源 ----

        // testmode 校验：值生成规则只定义了 1 与 2，其他值直接报错
        const int testmode = config.GetTestMode();
        if (testmode != 1 && testmode != 2) {
            std::cerr << "[FAIL] invalid testmode " << testmode << ", expect 1 or 2" << std::endl;
            CloseAll(scheduler, 1);
            return 1;
        }

        // 解析 input 流量文件为任务序列
        RequestManager requestManager;
        if (!requestManager.Load(inputPath, err)) {
            LOG_ERROR("input load failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        // IO 执行准备：创建执行器并绑定 client 与分配器
        if (!scheduler.PrepareExecutors(config, err)) {
            LOG_ERROR("executor prepare failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        // Prometheus 抓取端点（metrics_exporter=on）：渲染回调现拉调度器聚合快照（线程安全）
        if (config.GetMetricsExporter() &&
            !scheduler.StartMetricsExporter(config.GetMetricsExporterPort(), err)) {
            LOG_ERROR("metrics exporter start failed: {}", err);
            CloseAll(scheduler, 1);
            return 1;
        }

        // 按任务流执行（false 仅当工具链失败）
        const bool runOk = scheduler.Run(requestManager, testmode, config.GetRuntime(),
                                         config.GetLoop(), config.GetRateLimitMb(), err);
        if (!runOk) { LOG_ERROR("test flow failed: {}", err); }

        // 结束标记：正常完成与中断区分（中断非失败，退出码 0 但不打完成标记）
        if (runOk && Scheduler::IsInterrupted()) {
            LOG_WARN("======Test Interrupted (signal)=======");
        } else if (runOk) {
            LOG_WARN("======Test Completed Successfully=======");
        }

        // ---- 统一收尾 ----
        CloseAll(scheduler, runOk ? 0 : 1);
        return runOk ? 0 : 1;
    } catch (const std::exception &e) {
        // 配置 getter 抛出的异常统一在此兜底：报错退出前对已初始化组件收尾
        std::cerr << "[FAIL] " << e.what() << std::endl;
        CloseAll(scheduler, 1);
        return 1;
    }
}
