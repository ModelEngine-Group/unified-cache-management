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

#include "scheduler.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <fmt/format.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>
#include "log/logger_manager.h"
#include "request/request_orc.h"

Scheduler::Scheduler() = default;

Scheduler::~Scheduler()
{
    // 兜底清理：未显式 Shutdown 时回收指标线程并释放资源
    Shutdown();
}

std::atomic<bool> Scheduler::sInterrupted_{false};

void Scheduler::RequestInterrupt() { sInterrupted_.store(true); }

bool Scheduler::IsInterrupted() { return sInterrupted_.load(); }

bool Scheduler::initializeAndRegister(const std::string &confPath, const ConfigUtil &config,
                                      std::string &err)
{
    const std::size_t bufferCount = config.GetBufferCount();
    const int deviceId = config.GetDeviceId();
    bufferSize_ = config.GetBufferSize();  // 池参数已由 ConfigUtil::Check 前置校验

    // 分配器先于 client 创建：本线程（init/register_regions/destroy 等库调用都在
    // main 线程执行）的设备绑定由分配器提供
    allocator_ = CreateDeviceAllocator(config.GetBufferType(), deviceId, err);
    if (allocator_ == nullptr) {
        LOG_ERROR("Scheduler: create value buffer allocator failed: {}", err);
        bufferSize_ = 0;
        return false;
    }
    if (!allocator_->EnsureThreadDevice(err)) {
        LOG_ERROR("Scheduler: main thread bind device {} failed: {}", deviceId, err);
        allocator_.reset();
        bufferSize_ = 0;
        return false;
    }

    client_ = std::make_unique<KvClientUtil>();
    if (!client_->Init(confPath, err)) {
        allocator_.reset();  // 尚未分配任何缓冲，析构安全
        bufferSize_ = 0;
        return false;
    }
    const std::string kvClientId = ReadKvClientId(confPath);
    metricsManager_.SetClientId(kvClientId);
    LOG_INFO("Scheduler: metrics client_id=\"{}\"", kvClientId.empty() ? "(unset)" : kvClientId);

    perfMode_ = config.GetPerfMode();
    // 每块整块写 'A' 底色（value 只写前缀不补齐）后组装 MR 注册
    std::vector<kv::MemoryRegion> regions;
    regions.reserve(bufferCount);
    bool ok = true;
    std::vector<std::uint8_t> initBlock(bufferSize_, 0x41);  // 循环外构造一次
    for (std::size_t i = 0; i < bufferCount; ++i) {
        std::uint64_t addr = 0;
        if (!allocator_->Allocate(bufferSize_, addr, err)) {
            err = "value buffer " + std::to_string(i) + " allocate failed: " + err;
            ok = false;
            break;
        }
        bufferAddrs_.emplace_back(addr);
        if (!allocator_->Write(addr, initBlock.data(), initBlock.size(), err)) {
            err = "value buffer " + std::to_string(i) + " init 'A' failed: " + err;
            ok = false;
            break;
        }
        kv::MemoryRegion region;
        region.memoryType =
            allocator_->IsDeviceMemory() ? kv::MemoryType::DEVICE : kv::MemoryType::HOST;
        region.addr = addr;
        region.size = bufferSize_;
        region.deviceId = allocator_->IsDeviceMemory() ? deviceId : -1;
        regions.emplace_back(region);
    }
    if (ok && !client_->RegisterRegions(regions, registered_, err)) { ok = false; }
    if (!ok) {
        LOG_ERROR("Scheduler: value buffer pool setup failed: {}", err);
        for (std::uint64_t addr : bufferAddrs_) { allocator_->Deallocate(addr); }
        bufferAddrs_.clear();
        allocator_.reset();
        client_->Shutdown();
        client_.reset();
        bufferSize_ = 0;
        return false;
    }
    LOG_INFO("Scheduler: {} value buffers registered ({} bytes each, type={})", registered_.size(),
             bufferSize_, allocator_->IsDeviceMemory() ? "device" : "host");

    return true;
}

bool Scheduler::PrepareExecutors(const ConfigUtil &config, std::string &err)
{
    // 调用序防御：执行器依赖 initializeAndRegister 建立的 client 与分配器
    if (client_ == nullptr || allocator_ == nullptr) {
        err = "executors require a successful initializeAndRegister first";
        return false;
    }

    numJobs_ = config.GetNumJobs();
    startCoreId_ = config.GetStartCoreId();
    executors_.clear();
    for (int i = 0; i < numJobs_; ++i) {
        executors_.push_back(std::make_unique<Executor>());
        executors_.back()->SetClient(client_.get());
        executors_.back()->SetAllocator(allocator_.get());
        executors_.back()->SetPerfMode(perfMode_);
        executors_.back()->SetLatencyBreakdown(config.GetLatencyBreakdown());
        executors_.back()->SetDetailValueLimit(config.GetDetailValueBytes());
    }
    LOG_INFO("Scheduler: {} executors prepared (startcoreid={})", executors_.size(), startCoreId_);
    p99IntervalSecs_ = config.GetP99IntervalSecs();
    inflightCount_ = config.GetInflightCount();
    LOG_INFO("Scheduler: inflight tasks per worker = {}", inflightCount_);
    // 采集器注册须先于 StartExporter/Start：两线程均无锁遍历 collectors_
    for (const auto &executor : executors_) {
        metricsManager_.AddCollector(&executor->GetMetricsCollector());
    }
    return true;
}

bool Scheduler::Run(const RequestManager &requestManager, int testmode, int runtime, int loop,
                    int rateLimitMb, std::string &err)
{
    if (client_ == nullptr) {
        err = "scheduler not initialized";
        return false;
    }
    if (executors_.empty()) {
        err = "scheduler has no executor";
        return false;
    }

    metricsManager_.Start(p99IntervalSecs_);

    // 任务流按 sleep 步骤切段；不以 sleep 结尾时补收尾段，全 sleep 流形成多个空段（仍逐段停顿）
    segments_.clear();
    const std::size_t stepCount = requestManager.StepCount();
    reqSeqByStep_.assign(stepCount, 0);
    std::size_t segStart = 0;
    std::size_t reqSeq = 0;
    for (std::size_t i = 0; i < stepCount; ++i) {
        if (const auto *sleepStep = std::get_if<SleepStep>(&requestManager.GetStep(i))) {
            segments_.push_back(FlowSegment{segStart, i, sleepStep->seconds});
            segStart = i + 1;
        } else {
            reqSeqByStep_[i] = reqSeq++;
        }
    }
    if (segStart < stepCount) { segments_.push_back(FlowSegment{segStart, stepCount, 0}); }

    flow_ = &requestManager;
    segIndex_ = 0;
    cursor_.store(segments_.front().start);
    barrierArrived_ = 0;
    barrierGen_ = 0;
    exiting_ = false;
    rounds_ = 0;
    runtimeSecs_ = runtime;
    loopLimit_ = loop;
    startTime_ = std::chrono::steady_clock::now();
    rateLimitBytesPerSec_ = static_cast<std::uint64_t>(rateLimitMb) * 1024ULL * 1024ULL;
    rateWindowStart_ = startTime_;
    rateWindowUsed_ = 0;
    if (rateLimitMb > 0) {
        LOG_INFO("Scheduler: rate limit {} MB/s ({} bytes/s per 1s window)", rateLimitMb,
                 rateLimitBytesPerSec_);
    }
    anyFail_ = false;
    firstErr_.clear();
    freeBuffers_.clear();
    for (std::size_t i = 0; i < bufferAddrs_.size(); ++i) { freeBuffers_.push_back(i); }

    LOG_INFO("Scheduler: starting {} workers", numJobs_);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(numJobs_));
    for (int i = 0; i < numJobs_; ++i) {
        workers.emplace_back(&Scheduler::WorkerLoop, this, i, testmode);
    }
    if (runtimeSecs_ > 0) {
        std::unique_lock<std::mutex> lock(barrierMutex_);
        const auto deadline = startTime_ + std::chrono::seconds(runtimeSecs_);
        if (!stopCv_.wait_until(lock, deadline, [&] { return exiting_.load(); })) {
            SignalExitLocked();
            lock.unlock();
            LOG_INFO("Scheduler: runtime {}s reached, stop submitting and drain inflight tasks",
                     runtimeSecs_);
        }
    }
    for (std::thread &worker : workers) { worker.join(); }
    if (sInterrupted_.load()) {  // 中断非失败路径：在飞任务已收口，总计指标照常输出
        LOG_WARN("Scheduler: interrupted by signal, {} rounds executed", rounds_);
    }
    LOG_INFO("Scheduler: {} rounds executed", rounds_);

    metricsManager_.Stop();
    metricsManager_.OutputTotal();
    if (anyFail_) {
        err = firstErr_;
        return false;
    }
    return true;
}

void Scheduler::WorkerLoop(int workerId, int testmode)
{
    try {
        BindThreadToCore(startCoreId_ + workerId);
    } catch (const std::exception &e) {
        RecordFail("worker " + std::to_string(workerId) + ": " +
                   e.what());  // fail-fast 并唤醒全员退出
        BroadcastExit();
        return;
    }
    pthread_setname_np(pthread_self(),
                       ("test_worker-" + std::to_string(workerId)).c_str());  // 名上限 15 字符

    // NIDS 后端的 nids_kv_wait 在本线程执行（executor Complete），设备上下文为线程级：
    // 入口绑一次即可（kv client 的 NIDS 实现不改当前线程设备，绑定粘住）
    std::string bindErr;
    if (!allocator_->EnsureThreadDevice(bindErr)) {
        RecordFail("worker " + std::to_string(workerId) + " bind device failed: " + bindErr);
        BroadcastExit();
        return;
    }

    Executor *executor = executors_[workerId].get();
    const std::size_t maxInflight = static_cast<std::size_t>(inflightCount_);  // ≥1；1 即同步形态

    // 在飞槽：任务已提交未收割，request 引用的 value 缓冲块由 owned 持有到 Complete 返回
    struct InflightSlot {
        kv::TaskId taskId;
        OpType op;
        std::int64_t startNs;
        std::size_t reqSeq;  // 请求在 input 中的顺序编号（不含 sleep）
        Request request;
        std::vector<std::size_t> owned;
    };
    std::deque<InflightSlot> inflight;

    // FIFO 队头收割（kv client 无 WaitAny，队头为最早提交、稳态下最早完成）
    const auto reapFront = [&]() {
        InflightSlot slot = std::move(inflight.front());
        inflight.pop_front();
        std::string execErr;
        if (!executor->Complete(slot.op, slot.request, slot.taskId, slot.reqSeq, slot.startNs,
                                execErr)) {
            RecordFail("task " + std::to_string(slot.reqSeq) + " execute failed: " + execErr);
        }
        ReleaseBuffers(slot.owned);
    };

    while (true) {
        bool shouldExit = false;
        std::size_t segEnd = 0;
        {
            std::lock_guard<std::mutex> lock(barrierMutex_);
            if (StopRequested()) {
                SignalExitLocked();
                shouldExit = true;
            } else {
                segEnd = segments_[segIndex_].end;
            }
        }
        if (shouldExit) {
            while (!inflight.empty()) { reapFront(); }  // 在飞结果计入总计、缓冲归还后再退出
            return;
        }
        if (inflight.size() >= maxInflight) {
            reapFront();  // 在飞已满：收割队头腾槽
            continue;
        }
        const std::size_t idx = cursor_.fetch_add(1);
        if (idx >= segEnd) {
            // 段耗尽：先收割本 worker 全部在飞再进 barrier（段完成=段内任务全部完成）
            while (!inflight.empty()) { reapFront(); }
            EnterBarrier();
            continue;
        }

        const OrcTask &task = std::get<OrcTask>(flow_->GetStep(idx));
        const std::size_t reqSeq = reqSeqByStep_[idx];
        // exist/delete 只按 key 提交，不占 value 缓冲块
        const std::size_t bufferNeed = IsKeyOnlyOp(task.op) ? 0 : task.entries.size();
        // 条数超池：永远凑不齐独占块，直接失败
        if (bufferNeed > bufferAddrs_.size()) {
            RecordFail("task " + std::to_string(reqSeq) + " entry count " +
                       std::to_string(task.entries.size()) + " exceeds value buffer count " +
                       std::to_string(bufferAddrs_.size()));
            continue;
        }
        // 限速等待不占缓冲块；到达 runtime 或收到停止请求时放弃未提交任务。
        std::uint64_t taskBytes = 0;
        for (const auto &orc : task.entries) { taskBytes += orc.length; }
        if (!WaitForRateLimit(taskBytes)) {
            BroadcastExit();
            continue;
        }
        // 池不足时不能干等：持有块的 worker 若在飞未满同样在等块，将无人收割、无人释放（死锁）。
        // 故先非阻塞试探，不足且自己在飞非空则收割队头腾块后重试；自己无在飞时才阻塞等他方释放
        // （持有方此时必然也走本路径收割释放，或段耗尽 drain 释放，均有界）。
        std::vector<std::size_t> owned;
        bool acquired = false;
        while (!StopRequested()) {
            if (TryAcquireBuffers(bufferNeed, owned)) {
                acquired = true;
                break;
            }
            if (inflight.empty()) {
                acquired = AcquireBuffers(bufferNeed, owned);
                break;
            }
            reapFront();
        }
        if (!acquired) {
            BroadcastExit();
            continue;
        }

        Request request;
        std::string buildErr;
        if (!buildTaskRequest(task, testmode, owned, request, buildErr)) {
            RecordFail("task " + std::to_string(reqSeq) + " build failed: " + buildErr);
            ReleaseBuffers(owned);
            continue;
        }
        const OpType op = MapOp(task.op);
        std::int64_t startNs = 0;
        std::string submitErr;
        kv::TaskId taskId = kv::kInvalidTaskId;
        if (StopRequested()) {
            ReleaseBuffers(owned);
            BroadcastExit();
            continue;
        }
        if (!executor->Submit(op, request, taskId, startNs, submitErr)) {
            RecordFail("task " + std::to_string(reqSeq) + " submit failed: " + submitErr);
            ReleaseBuffers(owned);
            continue;
        }
        InflightSlot slot{taskId, op, startNs, reqSeq, std::move(request), std::move(owned)};
        inflight.push_back(std::move(slot));
    }
}

void Scheduler::EnterBarrier()
{
    std::unique_lock<std::mutex> lock(barrierMutex_);
    if (StopRequested()) {
        SignalExitLocked();
        return;
    }
    const int gen = barrierGen_;
    if (++barrierArrived_ < numJobs_) {
        barrierCv_.wait(lock, [&] { return barrierGen_ != gen; });
        return;
    }

    // 最后到者：统一停顿（脉冲）后推进段并开闸
    const FlowSegment &segment = segments_[segIndex_];
    if (segment.pauseSec > 0) {
        LOG_INFO("Scheduler: all workers pause {}s (pulse)", segment.pauseSec);
        const auto wakeAt =
            std::chrono::steady_clock::now() + std::chrono::seconds(segment.pauseSec);
        while (!StopRequested()) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= wakeAt) { break; }
            barrierCv_.wait_until(lock, std::min(wakeAt, now + std::chrono::milliseconds(100)));
        }
    }
    if (StopRequested()) {
        SignalExitLocked();
        return;
    }
    ++segIndex_;
    if (segIndex_ >= segments_.size()) {
        ++rounds_;
        if (runtimeSecs_ <= 0 && rounds_ >= loopLimit_) {
            SignalExitLocked();
            return;
        }
        segIndex_ = 0;
    }
    cursor_.store(segments_[segIndex_].start);
    barrierArrived_ = 0;
    ++barrierGen_;
    barrierCv_.notify_all();
}

bool Scheduler::WaitForRateLimit(std::uint64_t bytes)
{
    if (StopRequested()) { return false; }
    if (rateLimitBytesPerSec_ == 0 || bytes == 0) { return true; }
    // 单任务超整秒预算直接放行，否则本任务永远凑不齐配额
    if (bytes >= rateLimitBytesPerSec_) { return true; }
    while (!StopRequested()) {
        std::chrono::steady_clock::time_point wakeAt{};
        {
            std::lock_guard<std::mutex> lock(rateMutex_);
            const auto now = std::chrono::steady_clock::now();
            if (now >= rateWindowStart_ + std::chrono::seconds(1)) {
                rateWindowStart_ = now;
                rateWindowUsed_ = 0;
            }
            if (rateWindowUsed_ + bytes <= rateLimitBytesPerSec_) {
                rateWindowUsed_ += bytes;
                return true;
            }
            wakeAt = rateWindowStart_ + std::chrono::seconds(1);
        }
        while (std::chrono::steady_clock::now() < wakeAt) {
            if (StopRequested()) { return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    return false;
}

bool Scheduler::AcquireBuffers(std::size_t count, std::vector<std::size_t> &owned)
{
    // 调用方已保证 count 不超池总量；从表尾取走凑齐的空闲块
    std::unique_lock<std::mutex> lock(bufferMutex_);
    while (freeBuffers_.size() < count && !StopRequested()) {
        bufferCv_.wait_for(lock, std::chrono::milliseconds(100));
    }
    if (StopRequested()) { return false; }
    owned.assign(freeBuffers_.end() - static_cast<std::ptrdiff_t>(count), freeBuffers_.end());
    freeBuffers_.resize(freeBuffers_.size() - count);
    return true;
}

bool Scheduler::TryAcquireBuffers(std::size_t count, std::vector<std::size_t> &owned)
{
    std::lock_guard<std::mutex> lock(bufferMutex_);
    if (freeBuffers_.size() < count) { return false; }
    owned.assign(freeBuffers_.end() - static_cast<std::ptrdiff_t>(count), freeBuffers_.end());
    freeBuffers_.resize(freeBuffers_.size() - count);
    return true;
}

bool Scheduler::StopRequested() const
{
    return exiting_.load(std::memory_order_relaxed) || sInterrupted_.load();
}

void Scheduler::SignalExitLocked()
{
    if (exiting_.load(std::memory_order_relaxed)) { return; }
    exiting_ = true;
    ++barrierGen_;
    barrierCv_.notify_all();
    stopCv_.notify_one();
    bufferCv_.notify_all();
}

void Scheduler::BroadcastExit()
{
    std::lock_guard<std::mutex> lock(barrierMutex_);
    SignalExitLocked();
}

void Scheduler::ReleaseBuffers(const std::vector<std::size_t> &owned)
{
    {
        std::lock_guard<std::mutex> lock(bufferMutex_);
        freeBuffers_.insert(freeBuffers_.end(), owned.begin(), owned.end());
    }
    bufferCv_.notify_all();  // 等待者各等不同块数，统一唤醒由各自重查谓词
}

void Scheduler::BindThreadToCore(int core)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    const int bindErr =
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);  // 返回值即错误码
    if (bindErr != 0) {
        throw std::runtime_error("bind worker to core " + std::to_string(core) +
                                 " failed: " + std::strerror(bindErr));
    }
}

void Scheduler::RecordFail(const std::string &message)
{
    LOG_ERROR("Scheduler: {}", message);
    std::lock_guard<std::mutex> lock(failMutex_);
    if (!anyFail_) {
        anyFail_ = true;
        firstErr_ = message;
    }
}

void Scheduler::Shutdown()
{
    // 先停抓取端点再停指标线程
    metricsManager_.StopExporter();
    metricsManager_.Stop();

    // 全部任务已等待完成，先注销请求内存再关闭 kv client
    if (client_ != nullptr) {
        std::string err;
        std::vector<kv::MRHandle> handles;
        handles.reserve(registered_.size());
        for (const auto &item : registered_) { handles.emplace_back(item.handle); }
        if (!client_->UnregisterRegions(handles, err)) {
            LOG_WARN("Scheduler: request memory unregister failed: {}", err);
        } else {
            registered_.clear();  // 凭证已失效，清空防误用
        }
        client_->Shutdown();
        client_.reset();
    }

    // 已注销，地址不再被设备侧引用，方可释放
    if (allocator_ != nullptr) {
        for (std::uint64_t addr : bufferAddrs_) { allocator_->Deallocate(addr); }
        bufferAddrs_.clear();
        bufferSize_ = 0;
        allocator_.reset();
    }

    executors_.clear();
}

bool Scheduler::buildTaskRequest(const OrcTask &task, int testmode,
                                 const std::vector<std::size_t> &owned, Request &request,
                                 std::string &err)
{
    request.ns = task.ns;
    request.nsId = task.nsId;
    request.prefix = task.prefix;
    request.keys.reserve(task.entries.size());
    request.keyParts.reserve(task.entries.size());
    request.rawKeys.reserve(task.entries.size());
    request.entries.reserve(task.entries.size());

    // mode1 种子串时间戳（毫秒）batch 内共用，for 外生成一次
    const std::int64_t seedTimeMs =
        task.op == OrcOp::PUT && testmode == 1 && perfMode_ != PerfMode::ON_HIGH
            ? std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count()
            : 0;

    for (std::size_t index = 0; index < task.entries.size(); ++index) {
        const RequestOrc &orc = task.entries[index];

        // 完整 key 以字符串形式提交，使请求级 namespace 参与 KeyResolver 解析。
        const unsigned __int128 fullKey =
            (static_cast<unsigned __int128>(orc.keyHigh16) << 64) | orc.keyLow64;
        kv::CacheKey key = kv::CacheKey::FromString(fmt::format("{}", fullKey));

        // exist/delete 走 keys-only 接口：不占数据缓冲块、无基准与读回
        if (IsKeyOnlyOp(task.op)) {
            request.keys.emplace_back(key);
            request.keyParts.push_back({orc.keyHigh16, orc.keyLow64});
            request.rawKeys.emplace_back(orc.rawKey);
            continue;
        }

        if (orc.length > bufferSize_) {
            err = "entry length " + std::to_string(orc.length) + " exceeds value buffer size " +
                  std::to_string(bufferSize_);
            return false;
        }
        if (task.op == OrcOp::GET && perfMode_ != PerfMode::ON_HIGH) {
            // 块起始预填哨兵串：命中被读回数据覆盖，未命中时显示哨兵串即"没读到数据"
            constexpr char kGetSentinel[] = "unknownvaluebeforegetrequest,,,";
            const std::size_t sentinelLen = std::min(bufferSize_, sizeof(kGetSentinel) - 1);
            if (!allocator_->Write(bufferAddrs_[owned[index]], kGetSentinel, sentinelLen, err)) {
                err = "get sentinel prefill failed: " + err;
                return false;
            }
        } else if (task.op == OrcOp::PUT && perfMode_ != PerfMode::ON_HIGH) {
            // 直接引用输入或种子串，避免为每个 value 另分配和拷贝临时数组。
            std::string seed;
            if (testmode == 1) { seed = BuildValueSeed(orc, seedTimeMs); }
            const auto &value = testmode == 1 ? seed : orc.value;
            const auto size = std::min(value.size(), static_cast<std::size_t>(orc.length));
            if (size != 0 &&
                !allocator_->Write(bufferAddrs_[owned[index]], value.data(), size, err)) {
                err = "value block write failed: " + err;
                return false;
            }
        }

        // region.size 改写为本次 IO 长度（orc.length）；offset 为存储侧块内偏移，须 512 对齐
        kv::KVBuffer entry;
        entry.key = key;
        entry.buffer.region = registered_[owned[index]].region;
        entry.buffer.region.size = orc.length;
        entry.buffer.handle = registered_[owned[index]].handle;
        entry.offset = orc.offset;

        request.keys.emplace_back(key);
        request.keyParts.push_back({orc.keyHigh16, orc.keyLow64});
        request.rawKeys.emplace_back(orc.rawKey);
        request.entries.emplace_back(entry);
    }
    return true;
}

OpType Scheduler::MapOp(OrcOp op)
{
    switch (op) {
        case OrcOp::GET: return OpType::LOAD;
        case OrcOp::PUT: return OpType::STORE;
        case OrcOp::EXIST: return OpType::QUERY;
        case OrcOp::DELETE: return OpType::DELETE;
    }
    // 枚举已穷尽，此行为不可达占位（-Wreturn-type 要求函数末尾有 return）
    return OpType::LOAD;
}

bool Scheduler::StartMetricsExporter(int port, std::string &err)
{
    return metricsManager_.StartExporter(port, err);
}
