// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "device/in_die_types.h"
#include "kvclient/connection_manager.h"
#include "provider/cpu_roce/roce_wire.h"

namespace kvclient::aiv_roce {
inline constexpr std::uint32_t kNoEvent = UINT32_MAX;
struct Queue {
    virtual ~Queue() = default;
    virtual std::uint32_t Number() const noexcept = 0;
    virtual Status Connect(const roce::QpInfo& local, const roce::QpInfo& peer,
                           std::size_t index) = 0;
    virtual const InDieQueue& Resources() const noexcept = 0;
    virtual std::uint32_t DeviceEvent() const noexcept = 0;
    // Return false when ERR is unavailable. A stop request never acknowledges completions.
    virtual bool BeginDrain() noexcept = 0;
    // Release the QP after settlement and after AIV stops touching its SQ/CQ.
    // Destruction is never a substitute for a completion.
    virtual bool Close() noexcept = 0;
};
struct Region {
    virtual ~Region() = default;
    virtual bool Deregister() noexcept = 0;
    std::uint32_t lkey{};
    std::uint32_t rkey{};
};
struct Device {
    virtual ~Device() = default;
    virtual void Describe(roce::QpInfo& local) const noexcept = 0;
    virtual Status Register(const MemoryRegion&, std::unique_ptr<Region>&) = 0;
    virtual Status CreateQueue(std::unique_ptr<Queue>&) = 0;
};
Status OpenDevice(const SourceEndpoint&, const ConnectionOptions&, int deviceId,
                  std::shared_ptr<Device>&);
}  // namespace kvclient::aiv_roce
