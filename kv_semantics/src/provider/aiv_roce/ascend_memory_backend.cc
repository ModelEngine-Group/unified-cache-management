// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <limits>
#include <new>
#include "aiv_roce_provider_impl.h"
#include "ascend_memory_backend.h"

namespace kvclient {
using namespace aiv_roce;
namespace {

std::atomic<kv::MRHandle> nextHandle{1};

class AivRoceAscendMemoryBackend final : public AscendMemoryBackend {
public:
    explicit AivRoceAscendMemoryBackend(AivRoceProviderImpl& state) : state_(state) {}

    Status Init(const MemoryBackendConfig& config) override
    {
        if (config.type != MemoryBackendType::ASCEND) {
            return {StatusCode::UNSUPPORTED, {}};
        }
        if (config.deviceId != -1 && state_.deviceId != -1 &&
            config.deviceId != state_.deviceId) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        return Status::OK();
    }

    // Device and stream teardown is ordered by AivRoceProviderImpl::Stop.
    // The provider calls this while its ACL context is current. A failed
    // deregistration remains in the registry for the next retry.
    Status Shutdown() override
    {
        std::lock_guard lock(state_.memory);
        for (auto& entry : state_.registrations) {
            if (!entry.second->Deregister()) {
                return {StatusCode::IO_ERROR, {}};
            }
        }
        state_.registrations.clear();
        return Status::OK();
    }

    Status Malloc(std::size_t size, MemType type, MemAddr& out) override
    {
        std::unique_lock lock(state_.lifetime);
        if (!state_.context.handle) {
            auto status = OpenContext(state_.deviceId, state_.context);
            if (!status.ok()) { return status; }
        }
        ScopedContext scope(state_.context);
        if (!scope) { return {StatusCode::NOT_INITIALIZED, {}}; }
        auto status = Allocate(size, type, out);
        if (out.hostAddr) {
            try {
                state_.allocations.emplace(out.hostAddr,
                                           AivRoceProviderImpl::Allocation{size, type,
                                                                          out.deviceAddr});
            } catch (const std::bad_alloc&) {
                Release(type, out);
                return {StatusCode::RESOURCE_BUSY, {}};
            }
        }
        return status;
    }

    Status Free(MemType type, MemAddr& addr) override
    {
        std::unique_lock lock(state_.lifetime);
        auto it = state_.allocations.find(addr.hostAddr);
        if (it == state_.allocations.end() || it->second.type != type ||
            it->second.device != addr.deviceAddr) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        if (addr.hostAddr == state_.layout.mirrorAddr.hostAddr ||
            addr.hostAddr == state_.layout.shareAddr.hostAddr) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        ScopedContext scope(state_.context);
        if (!scope || !Release(type, addr)) {
            it->second.device = addr.deviceAddr;
            return {StatusCode::IO_ERROR, {}};
        }
        state_.allocations.erase(it);
        return Status::OK();
    }

    Status RegisterRegions(Range<const MemoryRegion> input,
                           std::vector<RegisteredMemory>& out) override
    {
        std::shared_lock life(state_.lifetime);
        if (!state_.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
        if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        ScopedContext scope(state_.context);
        if (!scope) { return {StatusCode::IO_ERROR, {}}; }
        std::lock_guard lock(state_.memory);
        std::vector<RegisteredMemory> result;
        decltype(state_.registrations) additions;
        try {
            result.reserve(input.size);
            for (std::size_t i = 0; i < input.size; ++i) {
                const auto& region = input.data[i];
                if (region.memoryType != kv::MemoryType::DEVICE ||
                    (region.deviceId != -1 && region.deviceId != state_.context.device)) {
                    return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
                }
                if (!region.addr || !region.size ||
                    region.size - 1 > std::numeric_limits<std::uint64_t>::max() - region.addr) {
                    return {StatusCode::INVALID_ARGUMENT, {}};
                }
                auto mr = std::make_shared<AivRoceProviderImpl::Registration>();
                for (auto& port : state_.ports) {
                    auto& reg = mr->regions.emplace_back();
                    auto status = port.device->Register(region, reg);
                    if (!status.ok()) { return status; }
                }
                const auto handle = nextHandle.fetch_add(1);
                mr->record = {region, handle, mr->regions.front()->rkey};
                result.push_back(mr->record);
                additions.emplace(handle, std::move(mr));
            }
            state_.registrations.reserve(state_.registrations.size() + input.size);
            state_.registrations.merge(additions);
            out = std::move(result);
            return Status::OK();
        } catch (const std::bad_alloc&) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
    }

    Status UnregisterRegions(Range<const RegisteredMemory> input) override
    {
        std::shared_lock life(state_.lifetime);
        if (!state_.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
        if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        ScopedContext scope(state_.context);
        if (!scope) { return {StatusCode::IO_ERROR, {}}; }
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
            auto& mr = *state_.registrations.at(input.data[i].handle);
            mr.retiring = true;
            if (!mr.Deregister()) { return {StatusCode::IO_ERROR, {}}; }
        }
        for (std::size_t i = 0; i < input.size; ++i) {
            state_.registrations.erase(input.data[i].handle);
        }
        return Status::OK();
    }

private:
    AivRoceProviderImpl& state_;
};

}  // namespace

std::unique_ptr<AscendMemoryBackend> MakeAivRoceAscendMemoryBackend(AivRoceProviderImpl& state)
{
    return std::make_unique<AivRoceAscendMemoryBackend>(state);
}

}  // namespace kvclient
