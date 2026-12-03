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
#ifndef UNIFIEDCACHE_TRANS_TRANSPORT_MANAGER_H
#define UNIFIEDCACHE_TRANS_TRANSPORT_MANAGER_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace kv {

// 单个 transport 在全局 TransportManager 的注册凭证，同时承载关停排空握手：
// ReleaseSlot() 置位 stopping 并等待 active（该 transport 在途的 recover
// tick 数）归零后才返回——调用方此后才可触碰或销毁 connManager。这是对
// 现状「join 自身 per-transport recover 线程」的等价替代（全局线程不可被
// 单个 transport join）。
//
// 三个不变式（正确性根基，设计 4.1）：
// 1. active++ 与 stopping 检查在同一临界区完成（driver 侧），ReleaseSlot
//    在锁内置 stopping 后等 active==0：tick 执行期间（active >= 1）
//    ReleaseSlot 必未返回，回调捕获的 connManager 裸指针安全；
// 2. recoverTickFn 在 AcquireSlot 之后不可变，读取无需加锁；
// 3. stopping 置位后 driver 跳过本 slot；recover 路径无队列无投递残留，
//    active 归零即排空彻底。
struct TransportSlot {
    using RecoverTickFn = std::function<void()>;

    // ---- 排空握手（mu 保护）----
    std::mutex mu;
    std::condition_variable cv;
    bool stopping{false};     // 置位后：recover tick 跳过本 slot（不再重连）
    std::uint32_t active{0};  // 在途 recover tick 计数（仅 !stopping 时于锁内自增）

    // ---- 注册回调（AcquireSlot 后不可变）----
    RecoverTickFn recoverTickFn;  // -> connManager_->RunRecoverTick()
};

// 进程级 trans 层全局管理容器：第一个功能 = 全局连接恢复驱动（所有
// AsuTransportImpl 的 recover tick 收敛到唯一驱动线程，每 ASU 4 线程收敛
// 为 3 线程 + 全局 1 线程）；未来可挂载更多全局功能（如 retry 线程剥离，
// 见全量版设计 Phase 2）。
//
// 注册表即「所有仍需维护恢复的 transport 集合」（transport 粒度的可用
// 链接宿主）：在册 = 仍需重连维护；Retire/Shutdown 注销即出局不再重连；
// 链接级明细（组/channel/健康度/退避）由各 ConnectionManager 自持
//（搬线程不搬状态）。
//
// 拥有者为进程级惰性单例（设计 4.3）：client 层零感知；线程启停由 slot
// 引用计数驱动（注册数 0→1 起、1→0 停）。刻意 leak（new 后永不 delete）
// 以规避静态析构顺序与 dlclose 卸载顺序问题——最后一个 slot Release 后
// 线程 join 退出，此后 dlclose 卸载映像安全。
class TransportManager {
public:
    // 进程级惰性单例（C++11 magic static 线程安全创建）。
    static TransportManager& Instance();

    // 注册一个 transport 的 recover tick 回调。注册数 0→1 时启动驱动
    // 线程。回调闭包必须存活到对应 ReleaseSlot 返回（排空握手保证）。
    std::shared_ptr<TransportSlot> AcquireSlot(TransportSlot::RecoverTickFn recoverTickFn);

    // 排空该 slot 的在途 recover tick（等价现状 per-transport recover
    // 线程 join）、从注册表移除；注册数 1→0 时停止驱动线程。null 入参
    // 为空操作，幂等可重入。调用方：AsuTransportImpl::Retire（视图退役）
    // 与 AsuTransportImpl::Shutdown（终局销毁）——两处均幂等安全。
    void ReleaseSlot(const std::shared_ptr<TransportSlot>& slot);

private:
    TransportManager();
    ~TransportManager() = default;  // leaky 单例，析构实际不会执行
    TransportManager(const TransportManager&) = delete;
    TransportManager& operator=(const TransportManager&) = delete;

    // 线程状态机：kIdle（未启动）→ kRunning → kStopping（join 中）→
    // kIdle。全部状态迁移在 groupMu_ 内决策；join 一律在锁外执行
    //（避免与 RecoverDriverLoop 的注册表快照互锁死锁）。kStopping 期间
    // 新注册的 slot 由 StopThread 完成段发现并重启线程接管（tests 多
    // client 先后创建/销毁走 0→1→0→1 循环，设计 R5）。
    enum class DriverState { kIdle, kRunning, kStopping };

    // 持 groupMu_ 调用：kIdle 态下创建驱动线程。
    void SpawnDriverLocked();

    // 锁外 join 驱动线程；完成段在锁内置回 kIdle 并处理 join 期间的新
    // 注册（重启线程）。调用前提：决策段已置 kStopping。
    void StopThread();

    // recover 驱动线程主体（×1）：固定节奏 tick 全部注册 slot。
    void RecoverDriverLoop();

    std::mutex groupMu_;  // 保护 slots_ 与 driverState_（低频管理锁）
    std::vector<std::shared_ptr<TransportSlot>> slots_;
    DriverState driverState_{DriverState::kIdle};

    std::atomic<bool> driverStop_{true};
    std::mutex driverMu_;            // 仅供 driverCv_ 的等待载体使用
    std::condition_variable driverCv_;
    std::thread driverThread_;
};

}  // namespace kv

#endif
