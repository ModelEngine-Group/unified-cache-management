// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "kvclient/aiv_roce_provider.h"
#include "runtime_test.h"
#include "stubs/aiv_appliance.h"

namespace {

struct Observation {
    uint32_t firstCid;
    uint32_t latestCid;
    bool samePayload;
};

uint32_t Cid(const kvclient::cpu_roce::Packet& packet)
{
    uint32_t word{};
    std::memcpy(&word, packet.bytes, sizeof(word));
    return word >> 16;
}

}  // namespace

int main()
{
    kvclient::aiv_roce::AivAppliance fixture;
    std::array<Observation, 4> seen{};
    std::atomic<unsigned> published{0};
    fixture.observeHeld = [&](const kvclient::cpu_roce::Packet* packets, unsigned count) {
        REQUIRE(count == published + 1 && count <= seen.size());
        const auto& first = packets[0];
        const auto& last = packets[count - 1];
        seen[count - 1] = {Cid(first), Cid(last), first.bytes == last.bytes};
        published = count;
    };

    // Two Workers have three groups each. A single node keeps all requests on one ring.
    auto config = fixture.Config();
    config.attrs["max.inflight.wqe"] = "128";
    config.attrs["sge.group.capacity"] = "32";
    config.attrs["io.prepare.cores.per.send.core"] = "2";
    kvclient::KvClientInstance sdk(std::make_unique<kvclient::AivRoceProvider>(), nullptr);
    REQUIRE(sdk.Init(config).ok());
    test::Until([&] { return fixture.peer.handshakes == 1; });

    // Let each request reach its own SQ doorbell before submitting the next.
    // Keep the first DMA pending through the return and reuse of the first group.
    std::array<kv::TaskId, 4> ids{};
    for (unsigned i = 0; i < ids.size(); ++i) {
        const auto key = kv::CacheKey::FromString("payload-" + std::to_string(i));
        REQUIRE(sdk.QueryAsync("demo", {key}, ids[i]).ok());
        test::Until([&] { return published == i + 1; });
        const auto& snapshot = seen[i];
        std::printf("PI=%u first_CID=%u latest_CID=%u same_payload=%d\n", i + 1, snapshot.firstCid,
                    snapshot.latestCid, int(snapshot.samePayload));
        REQUIRE(snapshot.latestCid == i + 1);
    }
    REQUIRE(seen[0].firstCid == 1 && seen[1].firstCid == 1 && seen[2].firstCid == 1);
    REQUIRE(!seen[1].samePayload && !seen[2].samePayload);
    REQUIRE(seen[3].samePayload && seen[3].firstCid == 4);
    REQUIRE(!fixture.peer.commands && !fixture.peer.replies && !fixture.acknowledgments);
    for (auto id : ids) { REQUIRE(!sdk.Check(id)); }
    std::fflush(stdout);

    // Outstanding requests deliberately have no DMA or CQ completion. A process
    // boundary keeps this reproducer independent of shutdown's drain requirement.
    std::_Exit(EXIT_SUCCESS);
}
