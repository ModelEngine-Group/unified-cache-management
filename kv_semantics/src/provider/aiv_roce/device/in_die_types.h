// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdint.h>

namespace kvclient::aiv_roce {

// Device addresses and dimensions supplied by the IN_DIE QP owner. Strides are bytes.
// Copy this descriptor by value. The producer and consumer counters belong to the QP.
struct InDieQueue {
    uint64_t sqBase;
    uint64_t cqBase;
    uint64_t sqDb;
    uint64_t cqDb;
    uint32_t sqDepth;
    uint32_t cqDepth;
    uint32_t sqStride;
    uint32_t cqStride;
    uint32_t qpn;
    uint32_t cqn;
    uint32_t sl;
    uint32_t cqRecord;  // 1 for a 32-bit CQ record, 0 for a 64-bit hardware doorbell.
};

// Preserve the hardware status and WQE index even on error completions.
struct InDieCompletion {
    uint32_t index;
    uint32_t status;
    uint32_t qpn;
    uint32_t opcode;
    uint32_t receive;
};

}  // namespace kvclient::aiv_roce
