// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <atomic>
#include "aiv_runtime.h"
#include "provider/aiv_roce/device/sender.h"

namespace kvclient {
namespace aiv_roce::test {
static std::atomic<uint64_t> kernels{};
uint64_t CompletedKernels() noexcept { return kernels.load(); }
}  // namespace aiv_roce::test

void AivSender::Run(AivRing* rings, std::size_t count, const DeviceResources& resources)
{
    aiv_roce::InDieIo io{};
    aiv_roce::RunCore(rings, static_cast<uint32_t>(count), resources.qpTable, io);
}

bool aiv_roce::Launch(void* stream, AivRing* rings, const DeviceResources& resources) noexcept
{
    try {
        test::Enqueue(stream, [rings, resources] {
            for (uint32_t core = 0; core < resources.cores; ++core) {
                AivSender sender;
                sender.Run(rings + core * resources.workersPerCore, resources.workersPerCore,
                           resources);
            }
            ++test::kernels;
        });
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace kvclient
