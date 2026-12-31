// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <initializer_list>
#include <type_traits>
#include "provider/aiv_roce/device/in_die.h"
#include "test_check.h"

namespace {

using namespace kvclient::aiv_roce;

static_assert(std::is_trivially_copyable_v<InDieQueue> && sizeof(InDieQueue) == 64);
static_assert(std::is_trivially_copyable_v<InDieCompletion>);

struct Queues {
    alignas(64) uint32_t sq[128][16]{};
    alignas(64) uint32_t cq[256][8]{};
    alignas(64) uint64_t sqDb[2]{0, 0x12345678U};
    alignas(64) uint64_t cqDb[2]{0, 0xabcdefU};
    InDieQueue queue{reinterpret_cast<uint64_t>(sq),
                     reinterpret_cast<uint64_t>(cq),
                     reinterpret_cast<uint64_t>(sqDb),
                     reinterpret_cast<uint64_t>(cqDb),
                     128,
                     256,
                     64,
                     32,
                     0x12345,
                     0x6789,
                     5,
                     0};
};

void CheckLayout()
{
    Queues memory;
    const auto& q = memory.queue;
    REQUIRE(ValidQueue(q));
    for (auto depth : {0U, 3U, 127U, 129U, 131072U}) {
        auto other = q;
        other.sqDepth = depth;
        REQUIRE(!ValidQueue(other));
    }
    for (auto field :
         {&InDieQueue::sqBase, &InDieQueue::cqBase, &InDieQueue::sqDb, &InDieQueue::cqDb}) {
        auto other = q;
        other.*field += 1;
        REQUIRE(!ValidQueue(other));
        other.*field = 0;
        REQUIRE(!ValidQueue(other));
    }
    auto other = q;
    other.cqDepth = 255;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.sqStride = 32;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.cqStride = 16;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.qpn = 1U << 24;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.cqn = 1U << 24;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.sl = 8;
    REQUIRE(!ValidQueue(other));
    other = q;
    other.cqRecord = 2;
    REQUIRE(!ValidQueue(other));
}

void CheckSendBatch()
{
    Queues memory;
    const auto& q = memory.queue;
    InDieIo io{};
    InDieCompletion cqe{};
    for (auto& row : memory.sq) {
        for (auto& word : row) { word = 0xdeadbeef; }
    }
    constexpr uint64_t payload = 0xabcd567812345600ULL;
    for (uint32_t i = 0; i < q.sqDepth; ++i) {
        const bool signaled = i == 127;
        WriteSend(q, i, payload + 4096 * i, 132, 0xcafef00d, signaled);
        const auto* wqe = memory.sq[i];
        REQUIRE(wqe[0] == (signaled ? 0x180U : 0x80U));
        REQUIRE(wqe[1] == 132 && wqe[2] == 0 && wqe[3] == 0x01000000U);
        for (auto j : {4, 5, 6, 7}) { REQUIRE(wqe[j] == 0); }
        REQUIRE(wqe[8] == 132 && wqe[9] == 0xcafef00dU);
        REQUIRE(wqe[10] == 0x12345600U + 4096 * i && wqe[11] == 0xabcd5678U);
        REQUIRE(wqe[12] == 0xdeadbeefU);
        REQUIRE(memory.sqDb[0] == 0);
    }
    RingSend(q, 128, io);
    REQUIRE(memory.sqDb[0] == 0x0005008000012345ULL);
    REQUIRE(memory.sqDb[1] == 0x12345678U);
    REQUIRE(!PollSend(q, 0, cqe));
    REQUIRE(memory.cqDb[0] == 0);

    // Reuse the first physical WQE in the next owner phase, then wrap the PI field.
    WriteSend(q, 128, payload, 72, 7, true);
    REQUIRE(memory.sq[0][0] == 0x100 && memory.sq[0][1] == 72);
    WriteSend(q, 256, payload, 64, 8, false);
    REQUIRE(memory.sq[0][0] == 0x80 && memory.sq[0][1] == 64);
    RingSend(q, 0x10002, io);
    REQUIRE(memory.sqDb[0] == 0x0005000200012345ULL);
}

void CheckCompletions()
{
    Queues memory;
    auto& q = memory.queue;
    InDieIo io{};
    InDieCompletion cqe{};
    REQUIRE(!PollSend(q, 0, cqe));

    // Explicit device input. A signaled SEND covers the preceding 127 unsignaled WQEs.
    memory.cq[0][0] = 0x007f0080;
    memory.cq[0][3] = 0xaa012345;
    REQUIRE(PollSend(q, 0, cqe));
    REQUIRE(cqe.index == 127 && cqe.status == 0 && cqe.qpn == q.qpn);
    REQUIRE(cqe.receive == 0 && cqe.opcode == 0);
    uint32_t count{};
    REQUIRE(CompletionCount(0, 128, q.sqDepth, cqe.index, count) && count == 128);

    memory.cq[1][0] = 0x00800580;  // WR_FLUSH_ERR
    memory.cq[1][3] = q.qpn;
    REQUIRE(PollSend(q, 1, cqe) && cqe.status == 5 && cqe.index == 128);
    REQUIRE(CompletionCount(128, 129, q.sqDepth, cqe.index, count) && count == 1);
    REQUIRE(!PollSend(q, 2, cqe) && cqe.status == 5);
    REQUIRE(memory.cqDb[0] == 0);
    AckSend(q, 2, io);
    REQUIRE(memory.cqDb[0] == 0x0100000203006789ULL && memory.cqDb[1] == 0xabcdef);

    // The phase bit of the first entry is stale after one CQ wrap.
    REQUIRE(!PollSend(q, 256, cqe));
    memory.cq[0][0] = 0xffff1541;
    memory.cq[0][3] = 0x123;
    REQUIRE(PollSend(q, 256, cqe));
    REQUIRE(cqe.qpn == 0x123 && cqe.index == 0xffff && cqe.status == 0x15);
    REQUIRE(cqe.opcode == 1 && cqe.receive == 1);
    REQUIRE(!PollSend(q, 512, cqe));
    AckSend(q, 0x01234567, io);
    REQUIRE(memory.cqDb[0] == 0x0123456703006789ULL);

    alignas(8) uint32_t record[2]{0xdecafbad, 0};
    q.cqRecord = 1;
    q.cqDb = reinterpret_cast<uint64_t>(&record[1]);
    REQUIRE(ValidQueue(q));
    AckSend(q, 0x12345678, io);
    REQUIRE(record[0] == 0xdecafbad && record[1] == 0x345678);
}

void CheckWrapping()
{
    uint32_t count{};
    REQUIRE(CompletionCount(125, 131, 128, 2, count) && count == 6);
    REQUIRE(CompletionCount(65530, 65539, 128, 2, count) && count == 9);
    REQUIRE(CompletionCount(UINT32_MAX - 2, 1, 128, 0, count) && count == 4);
    REQUIRE(CompletionCount(0, 65536, 65536, 65535, count) && count == 65536);
    REQUIRE(!CompletionCount(130, 130, 128, 130, count));
    REQUIRE(!CompletionCount(130, 133, 128, 129, count));
    REQUIRE(!CompletionCount(130, 133, 128, 133, count));
    REQUIRE(!CompletionCount(0, 129, 128, 0, count));
    REQUIRE(!CompletionCount(0, 1, 128, 65536, count));
    REQUIRE(!CompletionCount(0, 1, 127, 0, count));

    Queues memory;
    auto& q = memory.queue;
    q.sqDepth = 64;
    q.sqStride = 128;
    q.cqDepth = 128;
    q.cqStride = 64;
    REQUIRE(ValidQueue(q));
    WriteSend(q, 127, 0x1000, 24, 19, true);
    REQUIRE(memory.sq[126][0] == 0x100 && memory.sq[127][0] == 0);
    memory.cq[254][0] = 0x007f0080;
    memory.cq[254][3] = q.qpn;
    InDieCompletion out{};
    REQUIRE(PollSend(q, 127, out) && out.index == 127 && out.qpn == q.qpn);
}

}  // namespace

int main()
{
    CheckLayout();
    CheckSendBatch();
    CheckCompletions();
    CheckWrapping();
}
