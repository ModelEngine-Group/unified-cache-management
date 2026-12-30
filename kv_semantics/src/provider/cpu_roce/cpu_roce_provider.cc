// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <arpa/inet.h>
#include <limits>
#include <new>
#include <system_error>
#include "buffer/host_wire.h"
#include "cpu_roce_provider_impl.h"

namespace kvclient {
namespace {

std::atomic<kv::MRHandle> nextHandle{1};

bool ValidLayout(const IoLimits& io, const ConnectionOptions& config, const BufferLayout& layout)
{
    if (!io.sendCores || !io.workersPerCore || !io.maxInflightWqe || !config.dataQps ||
        config.dataQps > roce::kMaxQpPerLink - config.adminQp || !config.maxInflightIo ||
        config.rdmaTimeout.count() <= 0 ||
        config.rdmaTimeout.count() > std::numeric_limits<std::int32_t>::max() ||
        config.rdmaRetryTime > 7 || config.tos > 255 || config.priority > 7 ||
        config.sources.empty() || !layout.replyReady ||
        layout.responseOffset != hostwire::kSharePrefix || layout.sgesPerGroup != io.sgesPerGroup ||
        layout.sgesPerGroup < kMinSlotsPerGroup || layout.sgesPerGroup > kSlotsPerGroup ||
        layout.mirrorAddr.hostAddr != layout.mirrorAddr.deviceAddr ||
        layout.shareAddr.hostAddr != layout.shareAddr.deviceAddr) {
        return false;
    }
    const auto count = layout.rings.size();
    if (!count || count / io.sendCores != io.workersPerCore || count % io.sendCores ||
        count > layout.responseOffset / sizeof(RingProgress) || layout.groupCount / 2 < count ||
        layout.groupCount > std::numeric_limits<WRGroupId>::max() / kResponseRatio ||
        layout.wrGroupCount != layout.groupCount * kResponseRatio) {
        return false;
    }
    const auto* rings = static_cast<const RingProgress*>(layout.shareAddr.hostAddr);
    for (WorkerId w = 0; w < count; ++w) {
        const auto& ring = layout.rings[w];
        if (ring.worker != w || ring.host != rings + w || ring.device != ring.host ||
            ring.firstSGEGroupId != w || ring.stride != count ||
            ring.lastSGEGroupId != w + (layout.groupCount - 1 - w) / count * count) {
            return false;
        }
    }
    return true;
}

bool Deregister(std::vector<std::unique_ptr<cpu_roce::Region>>& regions)
{
    for (auto& region : regions) {
        if (region && !region->Deregister()) { return false; }
        region.reset();
    }
    return true;
}

}  // namespace

CpuRoceProvider::CpuRoceProvider() : impl_(std::make_unique<CpuRoceProviderImpl>()) {}
CpuRoceProvider::~CpuRoceProvider() = default;

CpuRoceProviderImpl::~CpuRoceProviderImpl()
{
    // Destruction has no caller to retry. Keep the pinned storage alive until
    // the device has actually stopped using it.
    while (!Stop()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    for (const auto& item : allocations) {
        ::operator delete(item.first, std::align_val_t{alignof(RingProgress)});
    }
}

Status CpuRoceProvider::Malloc(std::size_t bytes, MemType type, MemAddr& out)
{
    if (!bytes || (type != MemType::Mirror && type != MemType::Share)) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    std::unique_lock guard(impl_->lifetime);
    constexpr auto alignment = std::align_val_t{alignof(RingProgress)};
    auto* ptr = ::operator new(bytes, alignment, std::nothrow);
    if (!ptr) { return {StatusCode::RESOURCE_BUSY, {}}; }
    try {
        impl_->allocations.emplace(ptr, CpuRoceProviderImpl::Allocation{bytes, type});
    } catch (const std::bad_alloc&) {
        ::operator delete(ptr, alignment);
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    out = {ptr, ptr};
    return Status::OK();
}

Status CpuRoceProvider::Free(MemType type, MemAddr& address)
{
    auto& state = *impl_;
    std::unique_lock guard(state.lifetime);
    auto it = state.allocations.find(address.hostAddr);
    if (it == state.allocations.end() || it->second.type != type ||
        address.hostAddr != address.deviceAddr) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (state.layout.mirrorAddr.hostAddr == address.hostAddr ||
        state.layout.shareAddr.hostAddr == address.hostAddr) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    ::operator delete(address.hostAddr, std::align_val_t{alignof(RingProgress)});
    state.allocations.erase(it);
    address = {};
    return Status::OK();
}

Status CpuRoceProvider::Init(const IoLimits& io, const ConnectionOptions& config,
                             const BufferLayout& layout)
{
    std::unique_lock guard(impl_->lifetime);
    if (impl_->running || impl_->layout.shareAddr.hostAddr) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    Status result;
    try {
        result = impl_->Start(io, config, layout);
    } catch (const std::bad_alloc&) {
        result = {StatusCode::RESOURCE_BUSY, {}};
    } catch (const std::system_error&) {
        result = {StatusCode::INTERNAL_ERROR, {}};
    }
    if (!result.ok() && !impl_->Stop()) { return {StatusCode::IO_ERROR, {}}; }
    return result;
}

Status CpuRoceProviderImpl::Start(const IoLimits& io, const ConnectionOptions& config,
                                  const BufferLayout& storage)
{
    auto mirror = allocations.find(storage.mirrorAddr.hostAddr);
    auto share = allocations.find(storage.shareAddr.hostAddr);
    if (mirror == allocations.end() || share == allocations.end() ||
        mirror->second.type != MemType::Mirror || share->second.type != MemType::Share ||
        !ValidLayout(io, config, storage) ||
        storage.groupCount > mirror->second.bytes / SGEGroup::Bytes(storage.sgesPerGroup) ||
        share->second.bytes < storage.responseOffset ||
        storage.wrGroupCount >
            (share->second.bytes - storage.responseOffset) / WRGroup::Bytes(storage.sgesPerGroup)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid CPU rings or source options");
    }
    layout = storage;
    limits = io;
    options = config;
    MemoryRegion replies{};
    replies.addr =
        reinterpret_cast<std::uintptr_t>(layout.shareAddr.hostAddr) + layout.responseOffset;
    replies.size = layout.wrGroupCount * WRGroup::Bytes(layout.sgesPerGroup);
    for (const auto& source : config.sources) {
        in_addr address{};
        if (inet_pton(AF_INET, source.endpoint.ip.c_str(), &address) != 1) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "RoCE control requires an IPv4 source");
        }
        Port port{};
        port.source = source;
        auto status = cpu_roce::OpenDevice(source, config, port.device);
        if (!status.ok()) { return status; }
        status = port.device->Register(replies, port.replies);
        if (!status.ok()) { return status; }
        if (!port.replies || !port.replies->rkey) {
            return Status::Error(StatusCode::IO_ERROR, "unusable RoCE response registration");
        }
        ports.push_back(std::move(port));
    }
    responses = std::make_unique<Response[]>(layout.wrGroupCount * layout.sgesPerGroup);
    const auto count = layout.rings.size();
    workers.resize(count);
    for (WorkerId w = 0; w < count; ++w) { workerToSender.push_back(w / io.workersPerCore); }
    // Each descriptor holds an actual ring entry until the sender advances head.
    // Preallocate enough entries so AsyncSend never allocates after the WQE charge.
    sendTaskQueue.resize(io.sendCores);
    senders.resize(io.sendCores);
    for (std::size_t s = 0; s < io.sendCores; ++s) {
        std::size_t capacity = 0;
        for (WorkerId w = s * io.workersPerCore; w < (s + 1) * io.workersPerCore; ++w) {
            capacity += 1 + (layout.groupCount - 1 - w) / count;
        }
        sendTaskQueue[s].resize(capacity);
        senders[s].invalid.resize(capacity);
        senders[s].packets = std::make_unique<cpu_roce::Packet[]>(layout.sgesPerGroup);
        senders[s].chains.reserve(layout.sgesPerGroup);
    }
    running = true;
    for (std::size_t s = 0; s < io.sendCores; ++s) {
        senders[s].thread = std::thread(&CpuRoceProviderImpl::SenderLooper, this, s);
    }
    {
        std::unique_lock lock(control);
        changed.wait(lock, [&] { return ready == io.sendCores; });
        for (const auto& sender : senders) {
            if (!sender.affinity.ok()) { return sender.affinity; }
        }
    }
    for (WorkerId w = 0; w < count; ++w) {
        pollers.emplace_back(&CpuRoceProviderImpl::CQELooper, this, w);
    }
    return Status::OK();
}

bool CpuRoceProviderImpl::Stop() noexcept
{
    running = false;
    for (auto& sender : senders) {
        if (sender.thread.joinable()) { sender.thread.join(); }
    }
    for (auto& thread : pollers) {
        if (thread.joinable()) { thread.join(); }
    }
    // A failed destroy/deregister leaves its resources owned. An explicit
    // Shutdown reports the error and may be retried without losing the MR.
    bool closed = true;
    for (auto& entry : conns) {
        for (auto& path : entry.second->paths) { closed &= Close(path); }
    }
    if (!closed) { return false; }
    responses.reset();
    for (auto& item : registrations) {
        if (!Deregister(item.second->regions)) { return false; }
    }
    for (auto& port : ports) {
        if (!port.device->ReleaseSendBuffers()) { return false; }
        if (port.replies && !port.replies->Deregister()) { return false; }
        port.replies.reset();
    }
    workers.clear();
    conns.clear();
    registrations.clear();
    ports.clear();
    pollers.clear();
    senders.clear();
    workerToSender.clear();
    sendTaskQueue.clear();
    ready = 0;
    alarm = false;
    layout = {};
    return true;
}

Status CpuRoceProvider::Shutdown()
{
    std::unique_lock guard(impl_->lifetime);
    return impl_->Stop() ? Status::OK() : Status{StatusCode::IO_ERROR, {}};
}

Status CpuRoceProvider::RegisterRegions(Range<const MemoryRegion> input,
                                        std::vector<RegisteredMemory>& out)
{
    auto& state = *impl_;
    std::shared_lock life(state.lifetime);
    if (!state.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard lock(state.memory);
    std::vector<RegisteredMemory> records;
    // Publish no handles until the entire batch is pinned on every configured port.
    try {
        records.reserve(input.size);
        decltype(state.registrations) additions;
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
            for (auto& port : state.ports) {
                std::unique_ptr<cpu_roce::Region> registration;
                auto status = port.device->Register(region, registration);
                if (!status.ok()) { return status; }
                mr->regions.push_back(std::move(registration));
            }
            const auto handle = nextHandle.fetch_add(1, std::memory_order_relaxed);
            if (!handle || state.registrations.count(handle)) {
                return {StatusCode::RESOURCE_BUSY, {}};
            }
            mr->record = {region, handle, mr->regions.front()->rkey};
            records.push_back(mr->record);
            additions.emplace(handle, std::move(mr));
        }
        state.registrations.reserve(state.registrations.size() + input.size);
        state.registrations.merge(additions);
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    out = std::move(records);
    return Status::OK();
}

Status CpuRoceProvider::UnregisterRegions(Range<const RegisteredMemory> input)
{
    auto& state = *impl_;
    std::shared_lock life(state.lifetime);
    if (!state.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard lock(state.memory);
    for (std::size_t i = 0; i < input.size; ++i) {
        const auto& record = input.data[i];
        auto it = state.registrations.find(record.handle);
        if (it == state.registrations.end() || it->second->record.tokenId != record.tokenId) {
            return {StatusCode::BUFFER_NOT_REGISTERED, {}};
        }
        if (it->second.use_count() != 1) { return {StatusCode::RESOURCE_BUSY, {}}; }
    }
    for (std::size_t i = 0; i < input.size; ++i) {
        state.registrations.at(input.data[i].handle)->retiring = true;
    }
    for (std::size_t i = 0; i < input.size; ++i) {
        auto& mr = *state.registrations.at(input.data[i].handle);
        if (!Deregister(mr.regions)) { return {StatusCode::IO_ERROR, {}}; }
    }
    for (std::size_t i = 0; i < input.size; ++i) {
        state.registrations.erase(input.data[i].handle);
    }
    return Status::OK();
}

}  // namespace kvclient
