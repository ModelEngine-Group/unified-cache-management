// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include "device/in_die_types.h"
#if !defined(KVCLIENT_AIV_DEVICE) && !defined(__CCE_AICORE__)
#include "kvclient/wire.h"
#endif
namespace kvclient {
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
struct alignas(64) RingPosition {
    std::uint64_t groupId;
};
struct RingProgress {
    RingPosition head;
    RingPosition tail;
};
#endif
struct alignas(64) AivRing {
    RingProgress progress;
    std::uint64_t mappedHostHead;
    std::uint64_t sendBuffer;
    std::uint64_t mappedResponses;
    std::uint64_t first;
    std::uint64_t last;
    std::uint64_t stride;
    std::uint32_t sgesPerGroup;
    std::uint32_t consecutiveEmptyPolls;
    std::uint32_t nextSlot;
};
namespace aiv_roce {
constexpr std::uint32_t kWindow = 128;
constexpr std::uint32_t kSgeGroupHeaderBytes = 256;
constexpr std::uint32_t kSgeBufferBytes = 4168;
constexpr std::uint32_t kSgeBufferPayloadOffset = 8;
constexpr std::uint32_t kSgeBufferPayloadBytes = 4160;
constexpr std::uint32_t kWriteRspGroupHeaderBytes = 256;
constexpr std::uint32_t kWriteRspBytes = 80;
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
constexpr std::uint32_t kFailureByte = kWriteRspBytes - 1;
#else
constexpr std::uint32_t kFailureByte = sizeof(WriteRsp) - 1;
#endif
constexpr std::uint32_t kRingIdlePolls = 10000;
struct alignas(64) QueueState {
    InDieQueue queue;
    std::uint64_t notice;
    std::uint64_t nextDirty;
    std::uint32_t lkey;
    std::uint32_t posted;
    std::uint32_t doorbelled;
    std::uint32_t retired;
    std::uint32_t consumer;
    std::uint32_t unsignaled;
    std::uint64_t response[kWindow];
};
struct alignas(64) Notice {
    std::uint32_t fault;
    std::uint32_t outstandingSignals;
};
struct alignas(64) ConnectionEntry {
    std::uint64_t queues;
    std::uint32_t count;
};
constexpr std::uint32_t kMaxConnections = 1U << 16;
}  // namespace aiv_roce
struct DeviceResources {
    std::uint64_t qpTable;
    std::uint32_t workersPerCore;
    std::uint32_t cores;
};
class AivSender {
public:
#if defined(KVCLIENT_AIV_DEVICE) || defined(__CCE_AICORE__)
    __aicore__ inline void Run(__gm__ AivRing*, std::size_t count, const DeviceResources&);
#else
    void Run(AivRing*, std::size_t count, const DeviceResources&);
#endif
};
namespace aiv_roce {
bool Launch(void* stream, AivRing* rings, const DeviceResources& resources) noexcept;
}  // namespace aiv_roce
}  // namespace kvclient
