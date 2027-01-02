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
    virtual Status RegisterRegions(Range<const MemoryRegion>, std::vector<RegisteredMemory>&) = 0;
    virtual Status UnregisterRegions(Range<const RegisteredMemory>) = 0;
};

// Host application-memory backend used by CPU-RoCE. Its communication rings
// remain host-accessible because the sender runs on the CPU.
class HostMemoryBackend : public MemoryBackend {
public:
    ~HostMemoryBackend() override = default;
};

// CUDA application-memory backend used by CPU-RoCE. Communication rings use
// CUDA pinned host allocation when the runtime is available. Device
// registration is delegated to the selected RoCE device and requires
// peer-memory support. Device payloads remain caller-owned. A successful
// ibv_reg_mr on the supplied device pointer is the direct-DMA capability check.
class CudaMemoryBackend : public MemoryBackend {
public:
    ~CudaMemoryBackend() override = default;
};

// Ascend application-memory backend used by CPU-RoCE. Communication rings use
// ACL pinned host allocation when the runtime is available. Device
// registration is delegated to the selected RoCE device and requires
// peer-memory support. Device payloads remain caller-owned. A successful
// ibv_reg_mr on the supplied device pointer is the direct-DMA capability check.
class AscendMemoryBackend : public MemoryBackend {
public:
    ~AscendMemoryBackend() override = default;
};

}  // namespace kvclient
