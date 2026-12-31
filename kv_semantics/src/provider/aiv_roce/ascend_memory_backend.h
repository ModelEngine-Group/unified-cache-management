// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "kvclient/memory_backend.h"

namespace kvclient {

struct AivRoceProviderImpl;

// Ascend memory backend used by AivRoceProvider. The backend keeps the
// allocation and registration operations behind the provider boundary while
// the AIV sender and QP lifecycle remain in the provider implementation.
std::unique_ptr<AscendMemoryBackend> MakeAivRoceAscendMemoryBackend(AivRoceProviderImpl&);

}  // namespace kvclient
