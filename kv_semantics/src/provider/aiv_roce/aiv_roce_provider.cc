// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstring>
#include <limits>
#include "aiv_roce_provider_impl.h"
#include "buffer/host_wire.h"

namespace kvclient {
using namespace aiv_roce;
namespace {
std::atomic<kv::MRHandle> nextHandle{1};

bool ValidLayout(const IoLimits& io, const ConnectionOptions& options, const BufferLayout& layout)
{
    const auto count = layout.rings.size();
    if (!io.sendCores || !io.workersPerCore || !count || count > 4096 / sizeof(RingProgress) ||
        count / io.sendCores != io.workersPerCore || count % io.sendCores || !options.dataQps ||
        options.dataQps > roce::kMaxQpPerLink - options.adminQp || options.sources.empty() ||
        !options.maxInflightIo || options.rdmaTimeout.count() <= 0 ||
        options.rdmaTimeout.count() > INT32_MAX || options.rdmaRetryTime > 7 ||
        options.priority > 7 || options.tos > 255 || !layout.replyReady ||
        layout.responseOffset != hostwire::kSharePrefix || layout.groupCount / 2 < count ||
        layout.groupCount > UINT32_MAX / kResponseRatio ||
        layout.wrGroupCount != kResponseRatio * layout.groupCount ||
        layout.sgesPerGroup != io.sgesPerGroup || io.sgesPerGroup < kMinSlotsPerGroup ||
        io.sgesPerGroup > kSlotsPerGroup) {
        return false;
    }
    auto* ring = static_cast<const RingProgress*>(layout.shareAddr.hostAddr);
    for (WorkerId w = 0; w < count; ++w) {
        const auto& r = layout.rings[w];
        if (r.worker != w || r.firstSGEGroupId != w || r.stride != count || r.host != ring + w ||
            r.lastSGEGroupId != w + (layout.groupCount - 1 - w) / count * count) {
            return false;
        }
    }
    return true;
}
}  // namespace

AivRoceProvider::AivRoceProvider() : AivRoceProvider(-1) {}
AivRoceProvider::AivRoceProvider(int id) : impl_(std::make_unique<AivRoceProviderImpl>())
{
    impl_->deviceId = id;
}

AivRoceProvider::~AivRoceProvider()
{
    // Never implicitly free mapped storage while an unquiesced stream can access it.
    if (!Shutdown().ok()) {
        (void)impl_.release();
        return;
    }
    auto& s = *impl_;
    {
        ScopedContext scope(s.context);
        if (scope) {
            for (auto& pair : s.allocations) {
                MemAddr addr{pair.first, pair.second.device};
                Release(pair.second.type, addr);
            }
        }
    }
    CloseContext(s.context);
}

Status AivRoceProvider::Malloc(std::size_t size, MemType type, MemAddr& out)
{
    auto& s = *impl_;
    std::unique_lock lock(s.lifetime);
    if (!s.context.handle) {
        auto status = OpenContext(s.deviceId, s.context);
        if (!status.ok()) { return status; }
    }
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::NOT_INITIALIZED, {}}; }
    auto status = Allocate(size, type, out);
    if (out.hostAddr) {
        try {
            s.allocations.emplace(out.hostAddr,
                                  AivRoceProviderImpl::Allocation{size, type, out.deviceAddr});
        } catch (const std::bad_alloc&) {
            Release(type, out);
            return {StatusCode::RESOURCE_BUSY, {}};
        }
    }
    return status;
}

Status AivRoceProvider::Free(MemType type, MemAddr& addr)
{
    auto& s = *impl_;
    std::unique_lock lock(s.lifetime);
    auto it = s.allocations.find(addr.hostAddr);
    if (it == s.allocations.end() || it->second.type != type ||
        it->second.device != addr.deviceAddr) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (addr.hostAddr == s.layout.mirrorAddr.hostAddr ||
        addr.hostAddr == s.layout.shareAddr.hostAddr) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    ScopedContext scope(s.context);
    if (!scope || !Release(type, addr)) {
        it->second.device = addr.deviceAddr;
        return {StatusCode::IO_ERROR, {}};
    }
    s.allocations.erase(it);
    return Status::OK();
}

Status AivRoceProvider::Init(const IoLimits& io, const ConnectionOptions& options,
                             const BufferLayout& layout)
{
    auto& s = *impl_;
    std::unique_lock life(s.lifetime);
    if (s.layout.shareAddr.hostAddr) { return {StatusCode::RESOURCE_BUSY, {}}; }
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::NOT_INITIALIZED, {}}; }
    Status result;
    try {
        result = s.Start(io, options, layout);
    } catch (const std::bad_alloc&) {
        result.code = StatusCode::RESOURCE_BUSY;
    }
    if (!result.ok() && !s.Stop()) { return {StatusCode::IO_ERROR, {}}; }
    return result;
}

Status AivRoceProviderImpl::Start(const IoLimits& io, const ConnectionOptions& config,
                                  const BufferLayout& input)
{
    if (!ValidLayout(io, config, input)) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    const auto sendBytes = input.groupCount * SGEGroup::Bytes(input.sgesPerGroup);
    const auto shareBytes =
        input.responseOffset + input.wrGroupCount * WRGroup::Bytes(input.sgesPerGroup);
    auto valid = [&](const MemAddr& addr, MemType type, std::size_t n) {
        auto it = allocations.find(addr.hostAddr);
        return it != allocations.end() && it->second.type == type && it->second.bytes >= n &&
               addr.deviceAddr && addr.deviceAddr == it->second.device;
    };
    if (!valid(input.mirrorAddr, MemType::Mirror, sendBytes) ||
        !valid(input.shareAddr, MemType::Share, shareBytes)) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    layout = input;
    options = config;
    const auto count = layout.rings.size();
    responses = std::make_unique<Response[]>(layout.wrGroupCount * layout.sgesPerGroup);
    const auto directoryBytes = sizeof(ConnectionEntry) * kMaxConnections;
    auto status = Allocate(directoryBytes, MemType::Mirror, directory);
    if (!status.ok()) { return status; }
    std::memset(directory.hostAddr, 0, directoryBytes);
    if (!CopyToDevice(directory.deviceAddr, directory.hostAddr, directoryBytes)) {
        return {StatusCode::IO_ERROR, {}};
    }
    status = Allocate(count * sizeof(AivRing), MemType::Mirror, rings);
    if (!status.ok()) { return status; }
    status = Allocate(layout.groupCount * sizeof(RingPosition), MemType::Mirror, tails);
    if (!status.ok()) { return status; }
    auto* ids = ::new (tails.hostAddr) RingPosition[layout.groupCount]{};
    for (GroupId id = 0; id < layout.groupCount; ++id) { ids[id].groupId = id; }
    auto* initial = ::new (rings.hostAddr) AivRing[count]{};
    streams.resize(count);
    if (!CreateStream(operatorStream)) { return {StatusCode::IO_ERROR, {}}; }
    for (auto& event : pendingEvents) {
        if (!CreateEvent(event.handle)) { return {StatusCode::IO_ERROR, {}}; }
    }
    for (WorkerId w = 0; w < count; ++w) {
        const auto& ring = layout.rings[w];
        auto& stream = streams[w];
        if (!CreateStream(stream.copy) || !CreateEvent(stream.copied)) {
            return {StatusCode::IO_ERROR, {}};
        }
        stream.published = hostwire::Position(ring.host->tail);
        workerToCore.push_back(w / io.workersPerCore);
        auto& dst = initial[w];
        dst.progress = *ring.host;
        dst.mappedHostHead = reinterpret_cast<uint64_t>(ring.device);
        dst.sendBuffer = reinterpret_cast<uint64_t>(layout.mirrorAddr.deviceAddr);
        dst.mappedResponses =
            reinterpret_cast<uint64_t>(layout.shareAddr.deviceAddr) + layout.responseOffset;
        dst.first = ring.firstSGEGroupId;
        dst.last = ring.lastSGEGroupId;
        dst.stride = count;
        dst.sgesPerGroup = layout.sgesPerGroup;
    }
    if (!CopyToDevice(rings.deviceAddr, rings.hostAddr, count * sizeof(AivRing))) {
        return {StatusCode::IO_ERROR, {}};
    }
    resources = {reinterpret_cast<uint64_t>(directory.deviceAddr),
                 static_cast<uint32_t>(io.workersPerCore), static_cast<uint32_t>(io.sendCores)};
    for (const auto& source : config.sources) {
        auto& port = ports.emplace_back();
        port.source = source;
        status = OpenDevice(source, config, context.device, port.device);
        if (!status.ok()) { return status; }
        status = port.device->Register(
            {kv::MemoryType::DEVICE, reinterpret_cast<uint64_t>(input.mirrorAddr.deviceAddr),
             sendBytes, context.device},
            port.send);
        if (!status.ok()) { return status; }
        // Register the mapped VA itself. It is the exact address encoded by BufferManager.
        status = port.device->Register(
            {kv::MemoryType::DEVICE, reinterpret_cast<uint64_t>(input.shareAddr.deviceAddr),
             shareBytes, context.device},
            port.replies);
        if (!status.ok()) { return status; }
    }
    running = true;
    return Status::OK();
}

bool AivRoceProviderImpl::SynchronizeAll() noexcept
{
    for (auto& stream : streams) {
        if (stream.copy && !Synchronize(stream.copy)) { return false; }
    }
    return !operatorStream || Synchronize(operatorStream);
}

bool AivRoceProviderImpl::Stop() noexcept
{
    running = false;
    wake.notify_all();
    if (!SynchronizeAll()) { return false; }
    for (auto& item : conns) {
        if (!item.second->Close()) { return false; }
    }
    conns.clear();
    responses.reset();
    for (auto& item : registrations) {
        if (!item.second->Deregister()) { return false; }
    }
    registrations.clear();
    for (auto& port : ports) {
        if ((port.send && !port.send->Deregister()) ||
            (port.replies && !port.replies->Deregister())) {
            return false;
        }
    }
    ports.clear();
    for (auto& event : pendingEvents) {
        if (!DestroyEvent(event.handle)) { return false; }
        event.pending = false;
    }
    for (auto& stream : streams) {
        if (!DestroyEvent(stream.copied) || !DestroyStream(stream.copy)) { return false; }
    }
    if (!DestroyStream(operatorStream) || !Release(MemType::Mirror, tails) ||
        !Release(MemType::Mirror, rings) || !Release(MemType::Mirror, directory)) {
        return false;
    }
    streams.clear();
    workerToCore.clear();
    layout = {};
    return true;
}

Status AivRoceProvider::Shutdown()
{
    auto& s = *impl_;
    std::unique_lock lock(s.lifetime);
    if (!s.context.handle) { return Status::OK(); }
    ScopedContext scope(s.context);
    return scope && s.Stop() ? Status::OK() : Status{StatusCode::IO_ERROR, {}};
}

bool AivRoceProviderImpl::Registration::Deregister() noexcept
{
    for (auto& r : regions) {
        if (r && !r->Deregister()) { return false; }
    }
    return true;
}

Status AivRoceProvider::RegisterRegions(Range<const MemoryRegion> input,
                                        std::vector<RegisteredMemory>& out)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    if (!s.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    std::lock_guard lock(s.memory);
    std::vector<RegisteredMemory> result;
    decltype(s.registrations) additions;
    try {
        result.reserve(input.size);
        for (std::size_t i = 0; i < input.size; ++i) {
            const auto& region = input.data[i];
            if (region.memoryType != kv::MemoryType::DEVICE ||
                (region.deviceId != -1 && region.deviceId != s.context.device)) {
                return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
            }
            if (!region.addr || !region.size || region.size - 1 > UINT64_MAX - region.addr) {
                return {StatusCode::INVALID_ARGUMENT, {}};
            }
            auto mr = std::make_shared<AivRoceProviderImpl::Registration>();
            for (auto& port : s.ports) {
                auto& reg = mr->regions.emplace_back();
                auto status = port.device->Register(region, reg);
                if (!status.ok()) { return status; }
            }
            const auto handle = nextHandle.fetch_add(1);
            mr->record = {region, handle, mr->regions.front()->rkey};
            result.push_back(mr->record);
            additions.emplace(handle, std::move(mr));
        }
        s.registrations.reserve(s.registrations.size() + input.size);
        s.registrations.merge(additions);
        out = std::move(result);
        return Status::OK();
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
}

Status AivRoceProvider::UnregisterRegions(Range<const RegisteredMemory> input)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    if (!s.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (input.size && !input.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    std::lock_guard lock(s.memory);
    for (std::size_t i = 0; i < input.size; ++i) {
        const auto& record = input.data[i];
        auto it = s.registrations.find(record.handle);
        if (it == s.registrations.end() || it->second->record.tokenId != record.tokenId) {
            return {StatusCode::BUFFER_NOT_REGISTERED, {}};
        }
        if (it->second.use_count() != 1) { return {StatusCode::RESOURCE_BUSY, {}}; }
    }
    for (std::size_t i = 0; i < input.size; ++i) {
        auto& mr = *s.registrations.at(input.data[i].handle);
        mr.retiring = true;
        if (!mr.Deregister()) { return {StatusCode::IO_ERROR, {}}; }
    }
    for (std::size_t i = 0; i < input.size; ++i) { s.registrations.erase(input.data[i].handle); }
    return Status::OK();
}
}  // namespace kvclient
