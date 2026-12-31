// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <limits>
#include <new>
#include "buffer/host_wire.h"
#include "cpu_roce_provider_impl.h"
#include "host_memory_backend.h"

namespace kvclient {
namespace {

std::atomic<kv::MRHandle> nextHandle{1};

bool Deregister(std::vector<std::unique_ptr<cpu_roce::Region>>& regions)
{
    for (auto& region : regions) {
        if (region && !region->Deregister()) { return false; }
        region.reset();
    }
    return true;
}

class CpuRoceHostMemoryBackend final : public HostMemoryBackend {
public:
    explicit CpuRoceHostMemoryBackend(CpuRoceProviderImpl& state) : state_(state) {}

    Status Init(const MemoryBackendConfig& config) override
    {
        if (config.type != MemoryBackendType::HOST) {
            return {StatusCode::UNSUPPORTED, {}};
        }
        return Status::OK();
    }

    // QP and port shutdown remain ordered by CpuRoceProviderImpl::Stop. The
    // provider calls this after responses are released, so no pinned registration
    // can outlive the deregistration attempt. A failed deregistration is retained
    // for the next Shutdown retry.
    Status Shutdown() override
    {
        std::lock_guard lock(state_.memory);
        for (auto& entry : state_.registrations) {
            if (!Deregister(entry.second->regions)) {
                return {StatusCode::IO_ERROR, {}};
            }
        }
        return Status::OK();
    }

    Status Malloc(std::size_t bytes, MemType type, MemAddr& out) override
    {
        if (!bytes || (type != MemType::Mirror && type != MemType::Share)) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        std::unique_lock guard(state_.lifetime);
        constexpr auto alignment = std::align_val_t{alignof(RingProgress)};
        auto* ptr = ::operator new(bytes, alignment, std::nothrow);
        if (!ptr) { return {StatusCode::RESOURCE_BUSY, {}}; }
        try {
            state_.allocations.emplace(ptr, CpuRoceProviderImpl::Allocation{bytes, type});
        } catch (const std::bad_alloc&) {
            ::operator delete(ptr, alignment);
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        out = {ptr, ptr};
        return Status::OK();
    }

    Status Free(MemType type, MemAddr& address) override
    {
        std::unique_lock guard(state_.lifetime);
        auto it = state_.allocations.find(address.hostAddr);
        if (it == state_.allocations.end() || it->second.type != type ||
            address.hostAddr != address.deviceAddr) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        if (state_.layout.mirrorAddr.hostAddr == address.hostAddr ||
            state_.layout.shareAddr.hostAddr == address.hostAddr) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        ::operator delete(address.hostAddr, std::align_val_t{alignof(RingProgress)});
        state_.allocations.erase(it);
        address = {};
        return Status::OK();
    }

    Status RegisterRegions(Range<const MemoryRegion> input,
                           std::vector<RegisteredMemory>& out) override
    {
        std::shared_lock life(state_.lifetime);
        if (!state_.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
        if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        std::lock_guard lock(state_.memory);
        std::vector<RegisteredMemory> records;
        try {
            decltype(state_.registrations) additions;
            records.reserve(input.size);
            for (std::size_t i = 0; i < input.size; ++i) {
                const auto& region = input.data[i];
                if (region.memoryType != kv::MemoryType::HOST &&
                    region.memoryType != kv::MemoryType::HOST_PINNED) {
                    return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
                }
                if (!region.addr || !region.size ||
                    region.size - 1 > std::numeric_limits<std::uintptr_t>::max() - region.addr) {
                    return {StatusCode::INVALID_ARGUMENT, {}};
                }
                auto mr = std::make_shared<CpuRoceProviderImpl::Registration>();
                for (auto& port : state_.ports) {
                    std::unique_ptr<cpu_roce::Region> registration;
                    auto status = port.device->Register(region, registration);
                    if (!status.ok()) { return status; }
                    mr->regions.push_back(std::move(registration));
                }
                const auto handle = nextHandle.fetch_add(1, std::memory_order_relaxed);
                if (!handle || state_.registrations.count(handle)) {
                    return {StatusCode::RESOURCE_BUSY, {}};
                }
                mr->record = {region, handle, mr->regions.front()->rkey};
                records.push_back(mr->record);
                additions.emplace(handle, std::move(mr));
            }
            state_.registrations.reserve(state_.registrations.size() + input.size);
            state_.registrations.merge(additions);
        } catch (const std::bad_alloc&) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        out = std::move(records);
        return Status::OK();
    }

    Status UnregisterRegions(Range<const RegisteredMemory> input) override
    {
        std::shared_lock life(state_.lifetime);
        if (!state_.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
        if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        std::lock_guard lock(state_.memory);
        for (std::size_t i = 0; i < input.size; ++i) {
            const auto& record = input.data[i];
            auto it = state_.registrations.find(record.handle);
            if (it == state_.registrations.end() || it->second->record.tokenId != record.tokenId) {
                return {StatusCode::BUFFER_NOT_REGISTERED, {}};
            }
            if (it->second.use_count() != 1) { return {StatusCode::RESOURCE_BUSY, {}}; }
        }
        for (std::size_t i = 0; i < input.size; ++i) {
            state_.registrations.at(input.data[i].handle)->retiring = true;
        }
        for (std::size_t i = 0; i < input.size; ++i) {
            auto& mr = *state_.registrations.at(input.data[i].handle);
            if (!Deregister(mr.regions)) { return {StatusCode::IO_ERROR, {}}; }
        }
        for (std::size_t i = 0; i < input.size; ++i) {
            state_.registrations.erase(input.data[i].handle);
        }
        return Status::OK();
    }

private:
    CpuRoceProviderImpl& state_;
};

}  // namespace

std::unique_ptr<HostMemoryBackend> MakeCpuRoceHostMemoryBackend(CpuRoceProviderImpl& state)
{
    return std::make_unique<CpuRoceHostMemoryBackend>(state);
}

}  // namespace kvclient
