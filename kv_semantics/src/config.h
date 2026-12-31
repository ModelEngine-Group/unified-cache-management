// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/view.h"

namespace kvclient {

inline const char* ProviderName(kv::TransProviderType type) noexcept
{
    switch (type) {
        case kv::TransProviderType::FAKE: return "FAKE";
        case kv::TransProviderType::CPU_ROCE: return "cpu_roce";
        case kv::TransProviderType::AIV_ROCE: return "aiv_roce";
        case kv::TransProviderType::AIV: return "aiv_ub";
        case kv::TransProviderType::AICPU: return "aicpu_ub";
        default: return "unsupported";
    }
}

// Parsed once at startup, before any backend resource is allocated.
struct RuntimeConfig {
    kv::TransProviderType providerType{kv::TransProviderType::FAKE};
    int deviceId{-1};
    IoLimits io{};
    ConnectionOptions connection{};
    ViewConfig view{};
};

Status ParseConfig(const kv::KvClientConfig&, RuntimeConfig&);
}  // namespace kvclient
