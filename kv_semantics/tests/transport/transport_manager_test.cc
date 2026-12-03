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

// TransportManager 单测：全局连接恢复驱动的核心契约。
//
// 测试因子分解：
//   F1 drain 握手    {慢回调在途时 Release 阻塞至回调返回}
//   F2 tick 节奏     {注册后 100ms 级被调；Release 后不再被调}
//   F3 启停循环      {Acquire/Release 多轮 0→1→0→1，重启后 tick 恢复}
//   F4 幂等          {二次 Release / null Release / Retire-then-Release 语义}
// 断言面：排空语义、停止语义、重启语义、幂等安全。

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <thread>
#include <utility>
#include "transport_manager.h"

namespace kv::test {
namespace {

using kv::TransportSlot;
using kv::TransportManager;

constexpr auto kTickGrace = std::chrono::milliseconds(600);   // tick 间隔的等待余量
constexpr auto kStopGrace = std::chrono::milliseconds(250);   // 停止判定的静默窗口
constexpr auto kSlowCallbackMs = std::chrono::milliseconds(150);

// 轮询等待谓词成立（总时限 limit），避免对调度时序的硬编码假设。
bool WaitFor(std::chrono::milliseconds limit, const std::function<bool()>& predicate)
{
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return predicate();
}

}  // namespace

// F2/F4：注册后驱动线程以 100ms 节奏 tick；Release 后停止；幂等重入安全。
TEST(TransportManagerTest, TicksThenStopsAndReleaseIsIdempotent)
{
    std::atomic<int> ticks{0};
    auto slot = TransportManager::Instance().AcquireSlot([&ticks] { ++ticks; });

    EXPECT_TRUE(WaitFor(kTickGrace, [&ticks] { return ticks.load() >= 1; }))
        << "driver thread must tick a registered slot within the grace window";

    TransportManager::Instance().ReleaseSlot(slot);
    TransportManager::Instance().ReleaseSlot(slot);  // 二次注销：幂等，不得崩溃
    TransportManager::Instance().ReleaseSlot(nullptr);

    const int ticksAtStop = ticks.load();
    std::this_thread::sleep_for(kStopGrace);
    EXPECT_EQ(ticks.load(), ticksAtStop) << "released slot must not be ticked anymore";
}

// F1：在途慢回调期间 ReleaseSlot 阻塞，直至回调返回（drain 握手）——
// 释放方此后才可安全触碰回调捕获的资源。
TEST(TransportManagerTest, ReleaseSlotDrainsInFlightCallback)
{
    std::atomic<bool> entered{false};
    std::atomic<int> finished{0};
    auto slot = TransportManager::Instance().AcquireSlot([&] {
        entered.store(true);
        std::this_thread::sleep_for(kSlowCallbackMs);
        finished.fetch_add(1);
    });

    ASSERT_TRUE(WaitFor(kTickGrace, [&entered] { return entered.load(); }));

    // Release 在慢回调在途时发起：必须阻塞至回调返回（active 归零）。
    auto releaseFuture = std::async(std::launch::async, [&slot] {
        TransportManager::Instance().ReleaseSlot(slot);
    });
    ASSERT_EQ(releaseFuture.wait_for(std::chrono::seconds(5)), std::future_status::ready)
        << "ReleaseSlot must not hang, but must not return before the in-flight tick";
    EXPECT_EQ(finished.load(), 1) << "callback must have finished before ReleaseSlot returned";
}

// F3：多轮 Acquire/Release 走 0→1→0→1 循环，线程重启后 tick 恢复
//（tests 中多 client 先后创建/销毁场景，设计 R5）。
TEST(TransportManagerTest, DriverRestartsAcrossAcquireReleaseCycles)
{
    for (int round = 0; round < 3; ++round) {
        std::atomic<int> ticks{0};
        auto slot = TransportManager::Instance().AcquireSlot([&ticks] { ++ticks; });
        EXPECT_TRUE(WaitFor(kTickGrace, [&ticks] { return ticks.load() >= 1; }))
            << "round " << round << ": restarted driver must tick a newly registered slot";
        TransportManager::Instance().ReleaseSlot(slot);
    }
}

// F4（Retire 语义的 slot 层等价）：Release 后再注册同语义新 slot，
// 单例状态未被破坏，新 slot 正常被 tick。
TEST(TransportManagerTest, SlotUsableAfterPriorRelease)
{
    std::atomic<int> firstTicks{0};
    auto first = TransportManager::Instance().AcquireSlot([&firstTicks] { ++firstTicks; });
    EXPECT_TRUE(WaitFor(kTickGrace, [&firstTicks] { return firstTicks.load() >= 1; }));
    TransportManager::Instance().ReleaseSlot(first);

    std::atomic<int> secondTicks{0};
    auto second = TransportManager::Instance().AcquireSlot([&secondTicks] { ++secondTicks; });
    EXPECT_TRUE(WaitFor(kTickGrace, [&secondTicks] { return secondTicks.load() >= 1; }))
        << "a fresh slot must be ticked after a previous slot was released";
    TransportManager::Instance().ReleaseSlot(second);
}

}  // namespace kv::test
