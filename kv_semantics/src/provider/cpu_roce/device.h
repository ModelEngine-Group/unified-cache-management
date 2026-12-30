// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <memory>
#include "kvclient/transport_provider.h"
#include "kvclient/wire.h"
#include "roce_wire.h"

namespace kvclient::cpu_roce {

// A registered SQ slot stays owned by the device until a send completion retires it.
inline constexpr std::size_t kSqDepth = 128;
inline constexpr std::size_t kMaxRequest = sizeof(SGEBuffer::payload);
inline constexpr std::size_t kMaxReply = sizeof(WriteRsp);
// Zero is a valid verbs event (CQ error). Local faults may have no device event.
inline constexpr std::uint32_t kNoDeviceEvent = UINT32_MAX;

struct Packet {
    std::uint64_t sequence{};
    std::size_t size{};
    bool signaled{};
    const std::byte* bytes{};  // Borrowed from the sealed slot only for Post().
};
struct Completion {
    enum class Type { Sent, Error, Flush, Drained };
    Type type{};
    std::uint64_t sequence{};
};

struct Queue {
    virtual ~Queue() = default;
    virtual std::uint32_t Number() const noexcept = 0;
    virtual Status Connect(const roce::QpInfo& local, const roce::QpInfo& peer,
                           std::size_t index) = 0;
    // Return the accepted prefix length. A negative result means the device
    // did not identify the first rejected WR and the queue must be fenced.
    virtual int Post(const Packet* packets, std::size_t count) noexcept = 0;
    virtual std::uint32_t DeviceEvent() const noexcept { return kNoDeviceEvent; }
    // Stop submission and enter ERR. Poll reports Drained after all preceding CQEs,
    // including flushes. A failed drain must be fenced by Close before releasing memory.
    virtual bool BeginDrain() noexcept = 0;
    // A negative result signals a failed queue. No blocking in the polling path.
    virtual int Poll(Completion* out, std::size_t capacity) noexcept = 0;
    // Stop all NIC access for this QP before returning.
    virtual bool Close() noexcept = 0;
};

struct Region {
    virtual ~Region() = default;
    virtual bool Deregister() noexcept { return true; }
    std::uint32_t rkey{};
};

struct Device {
    virtual ~Device() = default;
    virtual void Describe(roce::QpInfo& local) const noexcept = 0;
    virtual Status Register(const MemoryRegion&, std::unique_ptr<Region>&) = 0;
    virtual Status CreateQueue(std::unique_ptr<Queue>&) = 0;
    // Called after closing the port's queues. Failed deregistration is retryable.
    virtual bool ReleaseSendBuffers() noexcept { return true; }
};

Status OpenDevice(const SourceEndpoint&, const ConnectionOptions&, std::shared_ptr<Device>&);
}  // namespace kvclient::cpu_roce
