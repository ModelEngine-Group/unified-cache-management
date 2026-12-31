// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "kvclient/memory_backend.h"

namespace kvclient {

struct CpuRoceProviderImpl;

// Host backend used by CpuRoceProvider. The provider keeps the transport-specific
// state and lifetime lock, while this adapter owns the host memory operations.
std::unique_ptr<HostMemoryBackend> MakeCpuRoceHostMemoryBackend(CpuRoceProviderImpl&);
std::unique_ptr<CudaMemoryBackend> MakeCpuRoceCudaMemoryBackend(CpuRoceProviderImpl&);
std::unique_ptr<AscendMemoryBackend> MakeCpuRoceAscendMemoryBackend(CpuRoceProviderImpl&);

}  // namespace kvclient
