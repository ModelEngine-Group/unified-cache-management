// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/unsupported_provider.h"

namespace kvclient {

// Reserved interface for a future CUDA-memory RoCE sender. The current build
// intentionally reports UNSUPPORTED and does not provide a CUDA sender.
class CudaRoceProvider final : public UnsupportedProvider {
public:
    CudaRoceProvider() : UnsupportedProvider("cuda_roce") {}
};

}  // namespace kvclient
