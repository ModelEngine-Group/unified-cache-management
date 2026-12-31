// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <functional>
#include "cpu_roce_appliance.h"
#include "kv_types.h"
#include "provider/cpu_roce/device.h"

namespace kvclient::aiv_roce {

// The test NIC consumes IN_DIE queues in host memory. The existing peer provides
// the TCP handshake, registered-memory checks and storage operations.
struct AivAppliance {
    AivAppliance();
    ~AivAppliance();
    kv::KvClientConfig Config() const;

    cpu_roce::CpuRoceAppliance peer{128};
    // Set before Init to delay all NIC reads. Each doorbell exposes the outstanding WQEs.
    std::function<void(const cpu_roce::Packet*, unsigned)> observeHeld;
    std::atomic<bool> holdFlush{false};
    std::atomic<unsigned> sqWraps{0};
    std::atomic<unsigned> acknowledgments{0};
    std::atomic<unsigned> flushes{0};
    std::atomic<unsigned> drains{0};
};

}  // namespace kvclient::aiv_roce
