// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/fake_provider.h"
#include "stubs/provider.h"

namespace kvclient {

struct FakeProviderImpl : test::Provider {};
FakeProvider::FakeProvider() : impl_(std::make_unique<FakeProviderImpl>()) {}
FakeProvider::~FakeProvider() = default;
StatusCode FakeProvider::AcquireCommandResources(PathId path, const SlotKey& key,
                                                 const SubBatch& batch, CommandResources& keys)
{
    return impl_->AcquireCommandResources(path, key, batch, keys);
}
Status FakeProvider::Init(const IoLimits& limits, const ConnectionOptions& options,
                          const BufferLayout& layout)
{
    return impl_->Init(limits, options, layout);
}
Status FakeProvider::Shutdown() { return impl_->Shutdown(); }
Status FakeProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& path)
{
    return impl_->CreateConnection(spec, path);
}
Status FakeProvider::DeleteConnection(ConnectionId id) { return impl_->DeleteConnection(id); }
Status FakeProvider::WaitQPEvent(QpEvent& event) { return impl_->WaitQPEvent(event); }
Status FakeProvider::RequestQPError(PathId path) { return impl_->RequestQPError(path); }
Status FakeProvider::Malloc(std::size_t bytes, MemType type, MemAddr& address)
{
    return impl_->Malloc(bytes, type, address);
}
Status FakeProvider::Free(MemType type, MemAddr& address) { return impl_->Free(type, address); }
Status FakeProvider::RegisterRegions(Range<const MemoryRegion> regions,
                                     std::vector<RegisteredMemory>& out)
{
    return impl_->RegisterRegions(regions, out);
}
Status FakeProvider::UnregisterRegions(Range<const RegisteredMemory> regions)
{
    return impl_->UnregisterRegions(regions);
}
Status FakeProvider::AsyncSend(const SealedGroup& group, const MemAddr& mirror,
                               const MemAddr& share) noexcept
{
    return impl_->AsyncSend(group, mirror, share);
}

void FakeProvider::FailNextConnections(std::size_t) {}
void FakeProvider::StallNextCommand() {}
void FakeProvider::FailNextCommand() {}
void FakeProvider::BusyNextCommands(std::size_t) {}
void FakeProvider::SetLatency(std::chrono::milliseconds) {}
Status FakeProvider::InjectQPError(PathId) { return {StatusCode::UNSUPPORTED, {}}; }
FakeStats FakeProvider::Stats() const { return {}; }

}  // namespace kvclient
