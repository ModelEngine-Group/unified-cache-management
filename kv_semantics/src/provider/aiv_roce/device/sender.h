// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "../device.h"
#include "buffer/slot_layout.h"
#include "in_die.h"

#ifdef KVCLIENT_AIV_DEVICE
#define AIV_FN __aicore__ inline
#define AIV_GM __gm__
#else
#define AIV_FN inline
#define AIV_GM
#endif

namespace kvclient::aiv_roce {
using StatePtr = AIV_GM QueueState*;

AIV_FN void Refresh(uint64_t address)
{
#ifdef KVCLIENT_AIV_DEVICE
    in_die_detail::SyncLine(address);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
#else
    (void)address;
#endif
}

template <typename T>
AIV_FN T Read(uint64_t address)
{
#ifdef KVCLIENT_AIV_DEVICE
    return *reinterpret_cast<AIV_GM volatile T*>(address);
#else
    return __atomic_load_n(reinterpret_cast<const T*>(address), __ATOMIC_ACQUIRE);
#endif
}

AIV_FN InDieQueue LoadQueue(StatePtr state)
{
    const auto& q = state->queue;
    return {q.sqBase,   q.cqBase,   q.sqDb, q.cqDb, q.sqDepth, q.cqDepth,
            q.sqStride, q.cqStride, q.qpn,  q.cqn,  q.sl,      q.cqRecord};
}

AIV_FN void Fail(uint64_t address, InDieIo& io)
{
    // Publish only the local failure byte. The host owns settlement and checks
    // for a matching device reply before converting this to a failed WriteRsp.
#ifdef KVCLIENT_AIV_DEVICE
    auto bytes = io.record.ReinterpretCast<uint8_t>();
    in_die_detail::StoreDb<uint8_t>(address + kFailureByte, 1, bytes, io.eventId);
#else
    (void)io;
    __atomic_store_n(reinterpret_cast<uint8_t*>(address + kFailureByte), 1, __ATOMIC_RELEASE);
#endif
}

AIV_FN void PollCQE(StatePtr path, InDieIo& io)
{
    const auto q = LoadQueue(path);
    const auto before = path->consumer;
    while (path->retired != path->doorbelled) {
        InDieCompletion completion{};
        if (!PollSend(q, path->consumer, completion)) { break; }
        uint32_t count{};
        if (completion.receive || completion.qpn != q.qpn ||
            !CompletionCount(path->retired, path->doorbelled, q.sqDepth, completion.index, count)) {
            // Never attribute an unknown completion to a reused slot.
            in_die_detail::Publish(path->notice, uint32_t{0x100}, io);
            break;
        }
        path->retired += count;
        ++path->consumer;
        if (completion.status != 0) {
            Fail(path->response[(path->retired - 1) % kWindow], io);
            in_die_detail::Publish(path->notice, completion.status, io);
        }
    }
    if (before != path->consumer) { AckSend(q, path->consumer, io); }
    const auto pending = path->doorbelled - path->retired;
    in_die_detail::Publish(path->notice + offsetof(Notice, outstandingSignals),
                           static_cast<uint32_t>(pending > path->unsignaled), io);
}

AIV_FN void Flush(uint64_t& dirty, InDieIo& io)
{
    // The list has at most one entry per QP, even for interleaved SGEs.
    while (dirty) {
        auto* path = reinterpret_cast<StatePtr>(dirty);
        dirty = path->nextDirty;
        RingSend(LoadQueue(path), path->posted, io);
        path->doorbelled = path->posted;
        // Even a full SQ is polled only on the next unsuccessful insertion.
        if (path->doorbelled - path->retired > path->unsignaled) {
            in_die_detail::Publish(path->notice + offsetof(Notice, outstandingSignals), uint32_t{1},
                                   io);
        }
    }
}

AIV_FN void ReturnHead(AIV_GM AivRing* ring, uint64_t id, InDieIo& io)
{
    ring->progress.head.groupId = id;
#ifdef KVCLIENT_AIV_DEVICE
    for (int i = 0; i < 8; ++i) { io.doorbell.SetValue(i, i == 0 ? id : 0); }
    AscendC::GlobalTensor<uint64_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<AIV_GM uint64_t*>(ring->mappedHostHead));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(io.eventId);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(io.eventId);
    AscendC::DataCopy(dst, io.doorbell, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(io.eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(io.eventId);
#else
    (void)io;
    __atomic_store_n(reinterpret_cast<uint64_t*>(ring->mappedHostHead), id, __ATOMIC_RELEASE);
#endif
}

AIV_FN bool Step(AIV_GM AivRing* ring, uint64_t table, InDieIo& io)
{
    const uint64_t head = ring->progress.head.groupId;
    const uint64_t tail = reinterpret_cast<uint64_t>(&ring->progress.tail);
    if (Read<uint64_t>(tail) == head) {
        if (++ring->consecutiveEmptyPolls < 10) { return false; }
        ring->consecutiveEmptyPolls = 0;
        Refresh(tail);
        if (Read<uint64_t>(tail) == head) { return false; }
    }
    ring->consecutiveEmptyPolls = 0;
    const uint64_t group = head == ring->last ? ring->first : head + ring->stride;
    const uint64_t image =
        ring->sendBuffer +
        group * (kSgeGroupHeaderBytes + uint64_t{ring->sgesPerGroup} * kSgeBufferBytes);
    Refresh(image);
    const auto n = Read<uint16_t>(image + hostwire::kSlots);
    const auto wr = Read<uint32_t>(image + hostwire::kWrGroup);
    if (n > ring->sgesPerGroup || n == 0) { return false; }
    const uint64_t responses =
        ring->mappedResponses +
        uint64_t{wr} * (kWriteRspGroupHeaderBytes + uint64_t{ring->sgesPerGroup} * kWriteRspBytes) +
        kWriteRspGroupHeaderBytes;
    uint64_t dirty = 0;
    const uint32_t start = ring->nextSlot;
    for (; ring->nextSlot < n; ++ring->nextSlot) {
        const uint64_t sge =
            image + kSgeGroupHeaderBytes + uint64_t{ring->nextSlot} * kSgeBufferBytes;
        Refresh(sge);
        if (Read<uint8_t>(sge + hostwire::kEncoded) == hostwire::kRejectedValue) {
            continue;
        }  // Local encoding error.
        const uint64_t address = responses + uint64_t{ring->nextSlot} * kWriteRspBytes;
        const auto entry =
            table + uint64_t{Read<uint16_t>(sge + hostwire::kConnection)} * sizeof(ConnectionEntry);
        Refresh(entry);
        const auto queues = Read<uint64_t>(entry);
        const auto qp = Read<uint8_t>(sge + hostwire::kQp);
        const auto bytes = Read<uint16_t>(sge + hostwire::kSendBytes);
        if (!queues || qp >= Read<uint32_t>(entry + offsetof(ConnectionEntry, count)) || !bytes ||
            bytes > kSgeBufferPayloadBytes) {
            Fail(address, io);
            continue;
        }
        auto* path = reinterpret_cast<StatePtr>(queues) + qp;
        if (path->posted - path->retired >= kWindow) {
            // A group may itself exceed the SQ. Submit its prefix before polling.
            Flush(dirty, io);
            PollCQE(path, io);
            if (path->posted - path->retired >= kWindow) { return start != ring->nextSlot; }
        }
        if (path->posted == path->doorbelled) {
            path->nextDirty = dirty;
            dirty = reinterpret_cast<uint64_t>(path);
        }
        const bool signal =
            ++path->unsignaled == kWindow || Read<uint8_t>(sge + hostwire::kSignal) != 0;
        if (signal) { path->unsignaled = 0; }
        path->response[path->posted % kWindow] = address;
        WriteSend(LoadQueue(path), path->posted, sge + kSgeBufferPayloadOffset, bytes, path->lkey,
                  signal);
        ++path->posted;
    }
    Flush(dirty, io);
    ring->nextSlot = 0;
    // This is send-ring consumption, not a business completion or a DMA fence.
    ReturnHead(ring, group, io);
    return true;
}

AIV_FN void RunCore(AIV_GM AivRing* rings, uint32_t count, uint64_t table, InDieIo& io)
{
    if (!count) { return; }
#ifdef KVCLIENT_AIV_DEVICE
    uint64_t idle = AscendC::GetSystemCycle();
#else
    uint32_t idle = 0;
#endif
    for (;;) {
        bool progress = false;
        for (uint32_t i = 0; i < count; ++i) { progress |= Step(rings + i, table, io); }
#ifdef KVCLIENT_AIV_DEVICE
        const uint64_t now = AscendC::GetSystemCycle();
        if (progress) { idle = now; }
        if (now - idle >= 50000) { break; }
#else
        if (progress) { idle = 0; }
        if (++idle >= kRingIdlePolls) { break; }
#endif
    }
}
}  // namespace kvclient::aiv_roce
#undef AIV_GM
#undef AIV_FN
