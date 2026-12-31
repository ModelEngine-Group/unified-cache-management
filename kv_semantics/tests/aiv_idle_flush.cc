// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstdio>
#include <cstdlib>
#include "kvclient/aiv_roce_provider.h"
#include "runtime_test.h"
#include "stubs/aiv_appliance.h"

namespace kvclient::aiv_roce::test {
uint64_t CompletedKernels() noexcept;
}

int main()
{
    using kvclient::aiv_roce::test::CompletedKernels;
    kvclient::aiv_roce::AivAppliance fixture;
    auto& peer = fixture.peer;
    kvclient::KvClientInstance sdk(std::make_unique<kvclient::AivRoceProvider>(), nullptr);
    REQUIRE(sdk.Init(fixture.Config()).ok());
    test::Until([&] { return peer.handshakes == 1; });

    // Delay visibility of the only CQE until the sender has consumed the group and exited.
    const auto before = CompletedKernels();
    fixture.holdFlush = true;
    peer.next = kvclient::cpu_roce::CpuRoceAppliance::Fault::FlushCompletion;
    kv::TaskId id{};
    REQUIRE(sdk.QueryAsync("demo", {kv::CacheKey::FromString("idle")}, id).ok());
    test::Until([&] {
        return peer.commands == 1 && peer.errorCompletions == 1 && CompletedKernels() > before;
    });
    REQUIRE(fixture.flushes == 0 && peer.replies == 0 && !sdk.Check(id));

    fixture.holdFlush = false;
    test::Until([&] { return fixture.flushes == 1 && fixture.drains > 0; });
    // No subsequent SQ insertion is attempted. Observe past one reconnect interval.
    kv::TaskResult result;
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(sdk.Wait(id, 1500, result).code == kv::StatusCode::TIMEOUT);
    REQUIRE(std::chrono::steady_clock::now() - start >= std::chrono::seconds(1));
    REQUIRE(result.status.code == kv::StatusCode::TIMEOUT);
    REQUIRE(fixture.acknowledgments == 0 && peer.handshakes == 1 && peer.liveQueues == 1);
    REQUIRE(peer.commands == 1 && peer.replies == 0 && peer.failedQueues == 1);
    std::printf(
        "Idle QP after sender exit: flush CQEs=%u, drain requests=%u, CQ consumer=%u, "
        "handshakes=%u, wait=TIMEOUT\n",
        fixture.flushes.load(), fixture.drains.load(), fixture.acknowledgments.load(),
        peer.handshakes.load());
    std::fflush(stdout);

    // This process deliberately leaves an outstanding operation. Shutdown waits for
    // settlement, so terminate the isolated reproducer without destroying the live QP.
    std::_Exit(EXIT_SUCCESS);
}
