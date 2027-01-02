// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/cpu_roce_provider.h"
#include "stubs/provider.h"

namespace kvclient {

struct CpuRoceProviderImpl : test::Provider {};
CpuRoceProvider::CpuRoceProvider() : impl_(std::make_unique<CpuRoceProviderImpl>()) {}
CpuRoceProvider::CpuRoceProvider(MemoryBackendConfig)
    : impl_(std::make_unique<CpuRoceProviderImpl>())
{
}
CpuRoceProvider::~CpuRoceProvider() = default;
StatusCode CpuRoceProvider::AcquireCommandResources(PathId path, const SlotKey& key,
                                                    const SubBatch& batch, CommandResources& keys)
{
    return impl_->AcquireCommandResources(path, key, batch, keys);
}
bool CpuRoceProvider::TryConfirm(WRGroupId, SlotId, PathId) noexcept { return true; }
std::shared_ptr<const std::atomic<bool>> CpuRoceProvider::DrainFlag(PathId) { return {}; }
Status CpuRoceProvider::Init(const IoLimits& limits, const ConnectionOptions& options,
                             const BufferLayout& layout)
{
    return impl_->Init(limits, options, layout);
}
Status CpuRoceProvider::Shutdown() { return impl_->Shutdown(); }
Status CpuRoceProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& path)
{
    return impl_->CreateConnection(spec, path);
}
Status CpuRoceProvider::DeleteConnection(ConnectionId id) { return impl_->DeleteConnection(id); }
Status CpuRoceProvider::WaitQPEvent(QpEvent& event) { return impl_->WaitQPEvent(event); }
Status CpuRoceProvider::RequestQPError(PathId path) { return impl_->RequestQPError(path); }
Status CpuRoceProvider::Malloc(std::size_t bytes, MemType type, MemAddr& address)
{
    return impl_->Malloc(bytes, type, address);
}
Status CpuRoceProvider::Free(MemType type, MemAddr& address) { return impl_->Free(type, address); }
Status CpuRoceProvider::RegisterRegions(Range<const MemoryRegion> regions,
                                        std::vector<RegisteredMemory>& out)
{
    return impl_->RegisterRegions(regions, out);
}
Status CpuRoceProvider::UnregisterRegions(Range<const RegisteredMemory> regions)
{
    return impl_->UnregisterRegions(regions);
}
Status CpuRoceProvider::AsyncSend(const SealedGroup& group, const MemAddr& mirror,
                                  const MemAddr& share) noexcept
{
    return impl_->AsyncSend(group, mirror, share);
}

}  // namespace kvclient
