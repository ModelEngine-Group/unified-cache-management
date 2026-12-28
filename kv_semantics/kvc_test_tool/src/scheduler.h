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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "metrics/metrics_manager.h"
#include "request/request.h"
#include "request/request_manager.h"
#include "request/request_orc.h"
#include "utils/config_util.h"
#include "worker/device_allocator.h"
#include "worker/executor.h"
#include "worker/kv_client_util.h"

/** 两次 sleep 步骤之间的任务区间；段末全员停顿（脉冲）后进下一段 */
struct FlowSegment {
    std::size_t start{0};
    std::size_t end{0};  // 不含；指向段边界 sleep 步骤或任务流末尾
    std::uint32_t pauseSec{0};
};

/** 调度器：多 worker 按原子游标共享任务流（每任务仅执行一次），段末脉冲停顿 */
class Scheduler {
public:
    Scheduler();
    ~Scheduler();  // 兜底：未显式 Shutdown 时也停止指标线程并释放资源

    /** IO 执行器不在此创建：执行模式须另经 PrepareExecutors 准备 */
    bool initializeAndRegister(const std::string &confPath, const ConfigUtil &config,
                               std::string &err);

    /** 须在 initializeAndRegister 成功后调用；只建链模式不调用 */
    bool PrepareExecutors(const ConfigUtil &config, std::string &err);

    /** runtime>0 限时跑满即停，=0 走 loop 圈数；rateLimitMb>0 秒级窗口限速；false 仅当工具链失败 */
    bool Run(const RequestManager &requestManager, int testmode, int runtime, int loop,
             int rateLimitMb, std::string &err);

    void Shutdown();  // 幂等可重复调用
    bool StartMetricsExporter(int port, std::string &err);

    // ---- 进程级中断（SIGINT）：任务边界感知优雅退出 ----
    static void RequestInterrupt();  // 信号处理器调用：仅原子置标志（async-signal-safe）
    static bool IsInterrupted();

private:
    bool buildTaskRequest(const OrcTask &task, int testmode, const std::vector<std::size_t> &owned,
                          Request &request, std::string &err);

    /** 单任务字节量超整秒预算时直接放行（否则永远凑不齐）；false=停止请求，调用方退出 */
    bool WaitForRateLimit(std::uint64_t bytes);

    void WorkerLoop(int workerId, int testmode);  // 绑核失败广播全员退出（fail-fast）
    void EnterBarrier();

    /** false=停止请求（块未领走），调用方应退出 */
    bool AcquireBuffers(std::size_t count, std::vector<std::size_t> &owned);
    /** 非阻塞版：池内空闲块不足 count 时立即返回 false，不等待 */
    bool TryAcquireBuffers(std::size_t count, std::vector<std::size_t> &owned);
    void ReleaseBuffers(const std::vector<std::size_t> &owned);
    bool StopRequested() const;
    void SignalExitLocked();
    void BroadcastExit();
    void BindThreadToCore(int core);  // Linux 平台；失败抛异常
    void RecordFail(const std::string &message);

    static std::atomic<bool> sInterrupted_;  // 信号处理器在实例外置位
    static OpType MapOp(OrcOp op);

    std::unique_ptr<KvClientUtil> client_;
    std::vector<std::unique_ptr<Executor>> executors_;
    std::unique_ptr<DeviceAllocator> allocator_;
    std::vector<std::uint64_t> bufferAddrs_;  // 注册后地址不得再变
    PerfMode perfMode_{PerfMode::OFF};
    std::size_t bufferSize_{0};
    std::vector<kv::RegisteredMemory> registered_;

    // ---- 多 worker 并发执行状态（Run 期间有效，worker 全部 join 后失效） ----
    int numJobs_{1};
    int startCoreId_{0};                   // worker i 绑 startcoreid+i
    const RequestManager *flow_{nullptr};  // 执行期只读
    std::vector<FlowSegment> segments_;
    // 步号→请求序号（只数 IO 请求，sleep 不占号）；明细日志 id 与失败记录 task N 共用此编号
    std::vector<std::size_t> reqSeqByStep_;
    std::atomic<std::size_t> cursor_{0};  // 段推进时在 barrierMutex_ 内重置
    // segIndex_ / barrierArrived_ / barrierGen_ / rounds_ 由 barrierMutex_ 保护
    std::mutex barrierMutex_;
    std::condition_variable barrierCv_;
    std::condition_variable stopCv_;
    std::size_t segIndex_{0};
    int barrierArrived_{0};
    int barrierGen_{0};
    std::atomic<bool> exiting_{false};
    int rounds_{0};
    int runtimeSecs_{0};
    int loopLimit_{0};
    std::chrono::steady_clock::time_point startTime_{};
    int p99IntervalSecs_{0};                 // 0 禁用
    int inflightCount_{1};                   // 单 worker 同时在飞任务数（conf 键 inflightcount）
    std::uint64_t rateLimitBytesPerSec_{0};  // rateMutex_ 保护本组窗口状态
    std::mutex rateMutex_;
    std::chrono::steady_clock::time_point rateWindowStart_{};
    std::uint64_t rateWindowUsed_{0};
    std::vector<std::size_t> freeBuffers_;  // bufferMutex_ 保护；不足时 bufferCv_ 等待
    std::mutex bufferMutex_;
    std::condition_variable bufferCv_;
    std::mutex failMutex_;  // anyFail_ / firstErr_ 由本锁保护；firstErr_ 保留首次失败
    bool anyFail_{false};
    std::string firstErr_;
    MetricsManager metricsManager_;
};
