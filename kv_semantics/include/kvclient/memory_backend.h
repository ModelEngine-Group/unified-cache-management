// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/transport_provider.h"

namespace kvclient {

enum class MemoryBackendType { HOST, CUDA, ASCEND };
enum class AscendDeviceType { AUTO, A2, A3, A5 };

struct MemoryBackendConfig {
    MemoryBackendType type{MemoryBackendType::HOST};
    AscendDeviceType ascendDevice{AscendDeviceType::AUTO};
    std::int32_t deviceId{-1};
};

// MemoryBackend owns allocation and application-memory registration for a
// provider. The sender remains responsible for transport queues and CQEs.
class MemoryBackend {
public:
    virtual ~MemoryBackend() = default;

    virtual Status Init(const MemoryBackendConfig&) = 0;
    virtual Status Shutdown() = 0;
    virtual Status Malloc(std::size_t bytes, MemType, MemAddr&) = 0;
    virtual Status Free(MemType, MemAddr&) = 0;
    virtual Status RegisterRegions(Range<const MemoryRegion>,
                                   std::vector<RegisteredMemory>&) = 0;
    virtual Status UnregisterRegions(Range<const RegisteredMemory>) = 0;
};

// Host memory backend used by the current CPU-RoCE implementation.
class HostMemoryBackend : public MemoryBackend {
public:
    ~HostMemoryBackend() override = default;
};

// Reserved CUDA memory backend. The current build provides only this interface.
class CudaMemoryBackend : public MemoryBackend {
public:
    ~CudaMemoryBackend() override = default;
};

// Reserved Ascend memory backend. The current build provides only this interface.
class AscendMemoryBackend : public MemoryBackend {
public:
    ~AscendMemoryBackend() override = default;
};

}  // namespace kvclient
