// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/unsupported_provider.h"

namespace kvclient {

// Reserved interface for the AIV UB provider. UB remains bypassed by the new
// KVClient flow, so this shell reports UNSUPPORTED in the current build.
class AivUBProvider final : public UnsupportedProvider {
public:
    AivUBProvider() : UnsupportedProvider("aiv_ub") {}
};

}  // namespace kvclient
