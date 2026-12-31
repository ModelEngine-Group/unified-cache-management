// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "in_die_types.h"

#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
#include "kernel_operator.h"
#define KVCLIENT_IN_DIE_FN __aicore__ inline
#define KVCLIENT_IN_DIE_GM __gm__
#else
#define KVCLIENT_IN_DIE_FN inline
#define KVCLIENT_IN_DIE_GM
#endif

namespace kvclient::aiv_roce {

// One scratch area per AIV core. Both views can alias because each doorbell
// write completes before returning. The event ID is reserved by the caller.
struct InDieIo {
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
    AscendC::LocalTensor<uint64_t>& doorbell;
    AscendC::LocalTensor<uint32_t>& record;
    uint32_t eventId;
#endif
};

namespace in_die_detail {

KVCLIENT_IN_DIE_FN bool RingSize(uint32_t depth, uint32_t limit)
{
    return depth && depth <= limit && !(depth & (depth - 1));
}

#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
KVCLIENT_IN_DIE_FN void SyncLine(uint64_t address)
{
    AscendC::GlobalTensor<uint8_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address & ~uint64_t{63}));
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(line);
    __asm__ __volatile__("");
}

template <typename T>
KVCLIENT_IN_DIE_FN void StoreDb(uint64_t address, T value, AscendC::LocalTensor<T>& scratch,
                                uint32_t eventId)
{
    AscendC::GlobalTensor<T> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    // A padded block write to an adjacent MMIO register would ring a second DB.
    AscendC::DataCopyExtParams span{1, sizeof(T), 0, 0, 0};
    scratch.SetValue(0, value);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    AscendC::DataCopyPad(target, scratch, span);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
}
#endif

template <typename T>
KVCLIENT_IN_DIE_FN void Publish(uint64_t address, T value, InDieIo& io)
{
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    if constexpr (sizeof(T) == sizeof(uint64_t)) {
        StoreDb(address, value, io.doorbell, io.eventId);
    } else {
        StoreDb(address, value, io.record, io.eventId);
    }
#else
    // Host tests supply memory-backed DBs and fill CQ entries independently.
    (void)io;
    __atomic_store_n(reinterpret_cast<T*>(address), value, __ATOMIC_RELEASE);
#endif
}

}  // namespace in_die_detail

// Validate once before publishing this QP. The single-SGE RC layout fits one
// cache line. Keep SQ and CQ dimensions independent of the client credit limit.
KVCLIENT_IN_DIE_FN bool ValidQueue(const InDieQueue& q)
{
    return in_die_detail::RingSize(q.sqDepth, 1U << 16) &&
           in_die_detail::RingSize(q.cqDepth, 1U << 24) && q.sqStride >= 64 &&
           !(q.sqStride & 63U) && q.cqStride >= 32 && !(q.cqStride & 31U) && q.sqBase &&
           !(q.sqBase & 63U) && q.cqBase && !(q.cqBase & 31U) && q.sqDb && !(q.sqDb & 7U) &&
           q.cqDb && !(q.cqDb & (q.cqRecord ? 3U : 7U)) && q.cqRecord <= 1 && q.sl <= 7 &&
           q.qpn <= 0xffffffU && (q.cqRecord || q.cqn <= 0xffffffU);
}

// HNS RoCE v2 RC SEND (HNS_ROCE_WQE_OP_SEND = 0), with one local data segment.
// The caller reserves the SQ slot and keeps its payload registered until safe to reuse.
KVCLIENT_IN_DIE_FN void WriteSend(const InDieQueue& q, uint32_t producer, uint64_t payload,
                                  uint32_t length, uint32_t lkey, bool signaled)
{
    const auto address = q.sqBase + uint64_t{producer & (q.sqDepth - 1)} * q.sqStride;
    auto* wqe = reinterpret_cast<KVCLIENT_IN_DIE_GM volatile uint32_t*>(address);
    wqe[1] = length;
    wqe[2] = 0;  // No immediate data.
    wqe[3] = 1U << 24;
    wqe[4] = 0;
    wqe[5] = 0;  // SEND carries no remote key or address.
    wqe[6] = 0;
    wqe[7] = 0;
    wqe[8] = length;
    wqe[9] = lkey;
    wqe[10] = static_cast<uint32_t>(payload);
    wqe[11] = static_cast<uint32_t>(payload >> 32);
    constexpr uint32_t sendOpcode = 0;
    const uint32_t owner = (producer & q.sqDepth) == 0;
    wqe[0] = sendOpcode | (owner << 7) | (static_cast<uint32_t>(signaled) << 8);
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
    in_die_detail::SyncLine(address);
#endif
}

// Ring once per nonempty batch on this QP. The PI names the next free WQE.
KVCLIENT_IN_DIE_FN void RingSend(const InDieQueue& q, uint32_t nextProducer, InDieIo& io)
{
    const uint64_t db = q.qpn | (uint64_t{nextProducer & 0xffffU} << 32) | (uint64_t{q.sl} << 48);
    in_die_detail::Publish(q.sqDb, db, io);
}

// A successful poll returns one raw CQE, including flush and error completions.
// Check qpn, receive and status before associating it with an outstanding SEND.
// The caller advances the CQ consumer once per CQE, independent of SQ progress.
KVCLIENT_IN_DIE_FN bool PollSend(const InDieQueue& q, uint32_t consumer, InDieCompletion& out)
{
    const auto address = q.cqBase + uint64_t{consumer & (q.cqDepth - 1)} * q.cqStride;
    auto* cqe = reinterpret_cast<KVCLIENT_IN_DIE_GM const volatile uint32_t*>(address);
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
    in_die_detail::SyncLine(address);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    const auto control = cqe[0];
#else
    const auto control = __atomic_load_n(cqe, __ATOMIC_ACQUIRE);
#endif
    if (((control & 0x80U) != 0) == ((consumer & q.cqDepth) != 0)) { return false; }
    out.index = control >> 16;
    out.status = (control >> 8) & 0xffU;
    out.qpn = cqe[3] & 0xffffffU;
    out.opcode = control & 0x1fU;
    out.receive = (control >> 6) & 1U;
    return true;
}

// A signaled CQE covers the earlier unsignaled WQEs on this SQ. Only the final WQE
// carries this CQE's status. Reject indices outside the outstanding window.
KVCLIENT_IN_DIE_FN bool CompletionCount(uint32_t retired, uint32_t posted, uint32_t depth,
                                        uint32_t index, uint32_t& count)
{
    const auto outstanding = posted - retired;
    if (!in_die_detail::RingSize(depth, 1U << 16) || outstanding > depth || index > 0xffffU) {
        return false;
    }
    const auto offset = (index - retired) & (depth - 1);
    if (offset >= outstanding) { return false; }
    count = offset + 1;
    return true;
}

// The IN_DIE CQ consumer is a 24-bit index. A hardware CQ pointer update uses
// command 3 and sets bit 56. A software record stores only CI.
KVCLIENT_IN_DIE_FN void AckSend(const InDieQueue& q, uint32_t nextConsumer, InDieIo& io)
{
    const uint32_t ci = nextConsumer & 0xffffffU;
    if (q.cqRecord) {
        in_die_detail::Publish(q.cqDb, ci, io);
    } else {
        const uint64_t db = q.cqn | (3U << 24) | (uint64_t{ci} << 32) | (uint64_t{1} << 56);
        in_die_detail::Publish(q.cqDb, db, io);
    }
}

}  // namespace kvclient::aiv_roce

#undef KVCLIENT_IN_DIE_GM
#undef KVCLIENT_IN_DIE_FN
