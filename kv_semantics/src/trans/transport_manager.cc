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
#include "transport_manager.h"
#include <algorithm>
#include <utility>
#include "logger.h"

namespace kv {

namespace {

// 连接恢复驱动节奏：与 RecoveryConfig.recoverCheckIntervalMs 默认值一致
//（外部驱动模式下该配置项退化为本全局常量，设计 4.7；写死不加配置键——
// 配置面即契约）。
constexpr std::chrono::milliseconds kRecoverTickInterval{100};

}  // namespace

// 构造无线程；驱动线程由首个 slot 注册驱动启动。
TransportManager::TransportManager() = default;

TransportManager& TransportManager::Instance()
{
    // leaky 单例：函数局部静态指针指向堆对象，进程生命周期内不析构，
    // 彻底回避 dlclose/静态析构顺序问题（设计 4.3）。
    static TransportManager* instance = new TransportManager();
    return *instance;
}

std::shared_ptr<TransportSlot> TransportManager::AcquireSlot(
    TransportSlot::RecoverTickFn recoverTickFn)
{
    auto slot = std::make_shared<TransportSlot>();
    slot->recoverTickFn = std::move(recoverTickFn);
    {
        std::lock_guard<std::mutex> lock(groupMu_);
        slots_.push_back(slot);
        if (driverState_ == DriverState::kIdle) { SpawnDriverLocked(); }
        // kStopping：驱动线程正在 join 退出，StopThread 完成段会发现
        // slots_ 非空并重启线程，本 slot 由新线程接管（等待时长上限为
        // 停止时长，与现状「等上一个 transport 析构」可比）。
        KV_DEBUG("TransportManager::AcquireSlot registered slots={}", slots_.size());
    }
    return slot;
}

void TransportManager::ReleaseSlot(const std::shared_ptr<TransportSlot>& slot)
{
    if (!slot) { return; }
    {
        std::unique_lock<std::mutex> lock(slot->mu);
        slot->stopping = true;
        // 等价现状「join 自身 recover 线程」：等待全部在途
        // RunRecoverTick 返回。无超时上限——与现状 join 语义一致
        //（CreateConnection 阻塞时两者同样挂住 Shutdown/Retire）。
        slot->cv.wait(lock, [&slot] { return slot->active == 0; });
    }
    bool stopThread = false;
    {
        std::lock_guard<std::mutex> lock(groupMu_);
        const auto iter = std::find(slots_.begin(), slots_.end(), slot);
        if (iter != slots_.end()) { slots_.erase(iter); }
        // 仅在「注册表已空且线程在跑」时停：kIdle 无线程可停；kStopping
        // 已有并发 Release 在停（本函数幂等，不重复 StopThread）。
        stopThread = slots_.empty() && driverState_ == DriverState::kRunning;
        if (stopThread) { driverState_ = DriverState::kStopping; }
        KV_DEBUG("TransportManager::ReleaseSlot released slots={}", slots_.size());
    }
    if (stopThread) { StopThread(); }
}

void TransportManager::SpawnDriverLocked()
{
    // 调用前提：持 groupMu_ 且 driverState_ == kIdle。
    driverState_ = DriverState::kRunning;
    driverStop_.store(false, std::memory_order_release);
    driverThread_ = std::thread(&TransportManager::RecoverDriverLoop, this);
}

void TransportManager::StopThread()
{
    // 调用前提：决策段已置 kStopping。join 必须在 groupMu_ 锁外执行：
    // RecoverDriverLoop 的注册表快照需要 groupMu_，持锁 join 会死锁。
    driverStop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(driverMu_);
        driverCv_.notify_all();
    }
    if (driverThread_.joinable()) { driverThread_.join(); }
    driverThread_ = std::thread{};

    {
        std::lock_guard<std::mutex> lock(groupMu_);
        driverState_ = DriverState::kIdle;
        // join 期间新注册的 slot（AcquireSlot 的 kStopping 分支）：
        // 此刻重启驱动线程接管。
        if (!slots_.empty()) { SpawnDriverLocked(); }
    }
}

void TransportManager::RecoverDriverLoop()
{
    KV_DEBUG("TransportManager::RecoverDriverLoop started");
    while (!driverStop_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> lock(driverMu_);
            // 固定节奏 tick（patch 的 cv 即时唤醒是 standalone 模式独有
            // 语义，设计 4.4；外部驱动模式下 patch 消费延迟至多一个
            // tick）。wait_for 替代 sleep_for：stop 请求可提前唤醒，
            // 缩短最后一个 slot 释放后的关停等待。
            driverCv_.wait_for(lock, kRecoverTickInterval, [this] {
                return driverStop_.load(std::memory_order_acquire);
            });
        }
        if (driverStop_.load(std::memory_order_acquire)) { break; }

        std::vector<std::shared_ptr<TransportSlot>> snapshot;
        {
            std::lock_guard<std::mutex> lock(groupMu_);
            snapshot = slots_;
        }
        for (const auto& slot : snapshot) {
            {
                std::lock_guard<std::mutex> lock(slot->mu);
                if (slot->stopping) { continue; }
                ++slot->active;
            }
            // RunRecoverTick 内部自有退避/窗口判定（被 tick 只产生空检
            // 查，无副作用）；CreateConnection 可能阻塞数秒——锁外执
            // 行。单线程串行 tick 保证同一 ConnectionManager 的恢复动
            // 作天然串行（与现状单 recover 线程的并发结构一致）。
            slot->recoverTickFn();
            {
                std::lock_guard<std::mutex> lock(slot->mu);
                if (--slot->active == 0) { slot->cv.notify_all(); }
            }
        }
    }
    KV_DEBUG("TransportManager::RecoverDriverLoop stopped");
}

}  // namespace kv
