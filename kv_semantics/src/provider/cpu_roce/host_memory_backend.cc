// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "host_memory_backend.h"
#include <array>
#include <cstddef>
#include <cstdint>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <limits>
#include <new>
#include "buffer/host_wire.h"
#include "cpu_roce_provider_impl.h"

namespace kvclient {
namespace {

std::atomic<kv::MRHandle> nextHandle{1};

class OptionalPinnedHostRuntime {
public:
    enum class AllocationResult { Unavailable, Allocated, Failed };

    explicit OptionalPinnedHostRuntime(MemoryBackendType type) : type_(type) { Probe(); }
    ~OptionalPinnedHostRuntime()
    {
#if defined(__linux__)
        if (library_) { dlclose(library_); }
#endif
    }

    AllocationResult Allocate(std::size_t bytes, void*& out) const noexcept
    {
        out = nullptr;
        if (!allocate_) { return AllocationResult::Unavailable; }
        const auto rc = allocate_(&out, bytes);
        return rc == 0 && out ? AllocationResult::Allocated : AllocationResult::Failed;
    }

    Status Free(void* address) const noexcept
    {
        if (!address || !release_) { return Status::OK(); }
        const auto rc = release_(address);
        return rc == 0
                   ? Status::OK()
                   : Status::Error(StatusCode::IO_ERROR, "accelerator host memory release failed");
    }

private:
    using AllocateFn = int (*)(void**, std::size_t);
    using ReleaseFn = int (*)(void*);

    void Probe() noexcept
    {
#if defined(__linux__)
        if (type_ == MemoryBackendType::HOST) { return; }
        const std::array<const char*, 4> cudaLibraries{"libcudart.so", "libcudart.so.12",
                                                       "libcudart.so.11.0", "libcudart.so.10.2"};
        const std::array<const char*, 2> ascendLibraries{"libascendcl.so", "libascendcl.so.1"};
        const char* allocateName =
            type_ == MemoryBackendType::CUDA ? "cudaMallocHost" : "aclrtMallocHost";
        const char* releaseName =
            type_ == MemoryBackendType::CUDA ? "cudaFreeHost" : "aclrtFreeHost";
        if (type_ == MemoryBackendType::CUDA) {
            for (const auto* name : cudaLibraries) {
                if (Open(name, allocateName, releaseName)) { return; }
            }
        } else {
            for (const auto* name : ascendLibraries) {
                if (Open(name, allocateName, releaseName)) { return; }
            }
        }
#endif
    }

    bool Open(const char* name, const char* allocateName, const char* releaseName) noexcept
    {
#if defined(__linux__)
        library_ = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (!library_) { return false; }
        allocate_ = reinterpret_cast<AllocateFn>(dlsym(library_, allocateName));
        release_ = reinterpret_cast<ReleaseFn>(dlsym(library_, releaseName));
        if (allocate_ && release_) { return true; }
        dlclose(library_);
        library_ = nullptr;
        allocate_ = nullptr;
        release_ = nullptr;
#else
        (void)name;
        (void)allocateName;
        (void)releaseName;
#endif
        return false;
    }

    MemoryBackendType type_;
#if defined(__linux__)
    void* library_{};
#endif
    AllocateFn allocate_{};
    ReleaseFn release_{};
};

bool Deregister(std::vector<std::unique_ptr<cpu_roce::Region>>& regions)
{
    for (auto& region : regions) {
        if (region && !region->Deregister()) { return false; }
        region.reset();
    }
    return true;
}

template <typename BackendBase, MemoryBackendType kBackendType>
class CpuRoceMemoryBackend final : public BackendBase {
public:
    explicit CpuRoceMemoryBackend(CpuRoceProviderImpl& state)
        : state_(state), runtime_(kBackendType)
    {
    }

    Status Init(const MemoryBackendConfig& config) override
    {
        if (config.type != kBackendType || config.deviceId < -1) {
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
            if (!Deregister(entry.second->regions)) { return {StatusCode::IO_ERROR, {}}; }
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
        void* ptr{};
        const auto runtimeResult = runtime_.Allocate(bytes, ptr);
        if (runtimeResult == OptionalPinnedHostRuntime::AllocationResult::Failed) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        const bool runtimeAllocation =
            runtimeResult == OptionalPinnedHostRuntime::AllocationResult::Allocated;
        if (!runtimeAllocation) { ptr = ::operator new(bytes, alignment, std::nothrow); }
        if (!ptr) { return {StatusCode::RESOURCE_BUSY, {}}; }
        CpuRoceProviderImpl::Allocation allocation{};
        allocation.bytes = bytes;
        allocation.type = type;
        allocation.address = {ptr, ptr};
        if (runtimeAllocation) {
            allocation.release = [this, ptr] { return runtime_.Free(ptr); };
        } else {
            allocation.release = [ptr] {
                ::operator delete(ptr, std::align_val_t{alignof(RingProgress)});
                return Status::OK();
            };
        }
        try {
            state_.allocations.emplace(ptr, std::move(allocation));
        } catch (const std::bad_alloc&) {
            if (runtimeAllocation) {
                (void)runtime_.Free(ptr);
            } else {
                ::operator delete(ptr, alignment);
            }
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
            address.hostAddr != address.deviceAddr ||
            address.hostAddr != it->second.address.hostAddr ||
            address.deviceAddr != it->second.address.deviceAddr) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        if (state_.layout.mirrorAddr.hostAddr == address.hostAddr ||
            state_.layout.shareAddr.hostAddr == address.hostAddr) {
            return {StatusCode::RESOURCE_BUSY, {}};
        }
        if (it->second.release) {
            auto status = it->second.release();
            if (!status.ok()) { return status; }
        }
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
                const bool hostMemory = region.memoryType == kv::MemoryType::HOST ||
                                        region.memoryType == kv::MemoryType::HOST_PINNED;
                if ((kBackendType == MemoryBackendType::HOST && !hostMemory) ||
                    (kBackendType != MemoryBackendType::HOST && !hostMemory &&
                     region.memoryType != kv::MemoryType::DEVICE)) {
                    return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
                }
                if (!region.addr || !region.size ||
                    region.size - 1 > std::numeric_limits<std::uintptr_t>::max() - region.addr) {
                    return {StatusCode::INVALID_ARGUMENT, {}};
                }
                if (region.deviceId < -1) { return {StatusCode::INVALID_ARGUMENT, {}}; }
                if (kBackendType != MemoryBackendType::HOST && state_.memoryConfig.deviceId != -1 &&
                    region.deviceId != -1 && region.deviceId != state_.memoryConfig.deviceId) {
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
    OptionalPinnedHostRuntime runtime_;
};

}  // namespace

std::unique_ptr<HostMemoryBackend> MakeCpuRoceHostMemoryBackend(CpuRoceProviderImpl& state)
{
    return std::make_unique<CpuRoceMemoryBackend<HostMemoryBackend, MemoryBackendType::HOST>>(
        state);
}

std::unique_ptr<CudaMemoryBackend> MakeCpuRoceCudaMemoryBackend(CpuRoceProviderImpl& state)
{
    return std::make_unique<CpuRoceMemoryBackend<CudaMemoryBackend, MemoryBackendType::CUDA>>(
        state);
}

std::unique_ptr<AscendMemoryBackend> MakeCpuRoceAscendMemoryBackend(CpuRoceProviderImpl& state)
{
    return std::make_unique<CpuRoceMemoryBackend<AscendMemoryBackend, MemoryBackendType::ASCEND>>(
        state);
}

}  // namespace kvclient
