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

}  // namespace

CpuRoceProvider::CpuRoceProvider() : CpuRoceProvider(MemoryBackendConfig{}) {}

CpuRoceProvider::CpuRoceProvider(MemoryBackendConfig config)
    : impl_(std::make_unique<CpuRoceProviderImpl>())
{
    impl_->memoryConfig = config;
    switch (config.type) {
        case MemoryBackendType::HOST:
            impl_->memoryBackend = MakeCpuRoceHostMemoryBackend(*impl_);
            break;
        case MemoryBackendType::CUDA:
            impl_->memoryBackend = MakeCpuRoceCudaMemoryBackend(*impl_);
            break;
        case MemoryBackendType::ASCEND:
            impl_->memoryBackend = MakeCpuRoceAscendMemoryBackend(*impl_);
            break;
    }
}
CpuRoceProvider::~CpuRoceProvider() = default;

CpuRoceProviderImpl::~CpuRoceProviderImpl()
{
    // Destruction has no caller to retry. Keep the pinned storage alive until
    // the device has actually stopped using it.
    while (!Stop()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    for (auto& item : allocations) {
        if (!item.second.release) { continue; }
        while (!item.second.release().ok()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    allocations.clear();
}

Status CpuRoceProvider::Malloc(std::size_t bytes, MemType type, MemAddr& out)
{
    return impl_->memoryBackend->Malloc(bytes, type, out);
}

Status CpuRoceProvider::Free(MemType type, MemAddr& address)
{
    return impl_->memoryBackend->Free(type, address);
}

Status CpuRoceProvider::Init(const IoLimits& io, const ConnectionOptions& config,
                             const BufferLayout& layout)
{
    std::unique_lock guard(impl_->lifetime);
    if (impl_->running || impl_->layout.shareAddr.hostAddr) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    if (!impl_->memoryBackend) { return {StatusCode::UNSUPPORTED, {}}; }
    Status result = impl_->memoryBackend->Init(impl_->memoryConfig);
    if (!result.ok()) { return result; }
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
    if (memoryBackend && !memoryBackend->Shutdown().ok()) { return false; }
    for (auto& port : ports) {
        if (!port.device->ReleaseSendBuffers()) { return false; }
        if (port.replies && !port.replies->Deregister()) { return false; }
        port.replies.reset();
    }
    registrations.clear();
    workers.clear();
    conns.clear();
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
    return impl_->memoryBackend->RegisterRegions(input, out);
}

Status CpuRoceProvider::UnregisterRegions(Range<const RegisteredMemory> input)
{
    return impl_->memoryBackend->UnregisterRegions(input);
}

}  // namespace kvclient
