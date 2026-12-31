// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "stubs/provider.h"

using namespace kvclient;

namespace {

// Inject failure after the first allocation to exercise BufferManager's own cleanup path.
struct FailShare : test::Provider {
    std::unique_ptr<std::byte[]> mirror;
    unsigned allocations{};
    unsigned frees{};

    Status Malloc(std::size_t bytes, MemType type, MemAddr& out) override
    {
        ++allocations;
        if (type == MemType::Share) { return {StatusCode::RESOURCE_BUSY, {}}; }
        mirror.reset(new std::byte[bytes]);
        out = {mirror.get(), mirror.get()};
        return Status::OK();
    }

    Status Free(MemType type, MemAddr& addr) override
    {
        ++frees;
        if (type != MemType::Mirror || !mirror || addr.hostAddr != mirror.get() ||
            addr.deviceAddr != mirror.get()) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        mirror.reset();
        addr = {};
        return Status::OK();
    }
};

}  // namespace

int main()
{
    FailShare provider;
    BufferManager buffers;
    IoLimits limits;
    limits.workersPerCore = 1;
    limits.maxInflightWqe = 1;
    limits.sgesPerGroup = 31;
    if (buffers.Init(limits, provider).code != StatusCode::INVALID_ARGUMENT ||
        provider.allocations) {
        return 1;
    }
    limits.sgesPerGroup = 32;
    if (buffers.Init(limits, provider).code != StatusCode::RESOURCE_BUSY) { return 2; }
    if (provider.allocations != 2 || provider.frees != 1 || provider.mirror) { return 3; }
    const auto& layout = buffers.Layout();
    if (layout.mirrorAddr.hostAddr || layout.shareAddr.hostAddr || !layout.rings.empty()) {
        return 4;
    }
    if (!buffers.Shutdown().ok() || provider.frees != 1) { return 5; }
    return 0;
}
