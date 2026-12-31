// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/unsupported_provider.h"

namespace kvclient {

// Reserved interface for the AICPU UB provider. UB remains bypassed by the new
// KVClient flow, so this shell reports UNSUPPORTED in the current build.
class AiCPUUBProvider final : public UnsupportedProvider {
public:
    AiCPUUBProvider() : UnsupportedProvider("aicpu_ub") {}
};

}  // namespace kvclient
