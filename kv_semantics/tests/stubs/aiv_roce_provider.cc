// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/aiv_roce_provider.h"
#include "provider/aiv_roce/device.h"
#include "stubs/provider.h"

namespace kvclient {

struct AivRoceProviderImpl : test::Provider {};
AivRoceProvider::AivRoceProvider() : impl_(std::make_unique<AivRoceProviderImpl>()) {}
AivRoceProvider::AivRoceProvider(int) : AivRoceProvider() {}
bool AivRoceProvider::TryConfirm(WRGroupId, SlotId, PathId) noexcept { return true; }
std::shared_ptr<const std::atomic<bool>> AivRoceProvider::DrainFlag(PathId) { return {}; }
AivRoceProvider::~AivRoceProvider() = default;
StatusCode AivRoceProvider::AcquireCommandResources(PathId path, const SlotKey& key,
                                                    const SubBatch& batch, CommandResources& keys)
{
    return impl_->AcquireCommandResources(path, key, batch, keys);
}
Status AivRoceProvider::Init(const IoLimits& limits, const ConnectionOptions& options,
                             const BufferLayout& layout)
{
    return impl_->Init(limits, options, layout);
}
Status AivRoceProvider::Shutdown() { return impl_->Shutdown(); }
Status AivRoceProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& path)
{
    return impl_->CreateConnection(spec, path);
}
Status AivRoceProvider::DeleteConnection(ConnectionId id) { return impl_->DeleteConnection(id); }
Status AivRoceProvider::WaitQPEvent(QpEvent& event) { return impl_->WaitQPEvent(event); }
Status AivRoceProvider::RequestQPError(PathId path) { return impl_->RequestQPError(path); }
Status AivRoceProvider::Malloc(std::size_t bytes, MemType type, MemAddr& address)
{
    return impl_->Malloc(bytes, type, address);
}
Status AivRoceProvider::Free(MemType type, MemAddr& address) { return impl_->Free(type, address); }
Status AivRoceProvider::RegisterRegions(Range<const MemoryRegion> regions,
                                        std::vector<RegisteredMemory>& out)
{
    return impl_->RegisterRegions(regions, out);
}
Status AivRoceProvider::UnregisterRegions(Range<const RegisteredMemory> regions)
{
    return impl_->UnregisterRegions(regions);
}
Status AivRoceProvider::AsyncSend(const SealedGroup& group, const MemAddr& mirror,
                                  const MemAddr& share) noexcept
{
    return impl_->AsyncSend(group, mirror, share);
}

void AivSender::Run(AivRing*, std::size_t, const DeviceResources&) {}

}  // namespace kvclient
