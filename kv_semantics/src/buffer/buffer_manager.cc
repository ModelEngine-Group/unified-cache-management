// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <limits>
#include <new>
#include <thread>
#include "buffer/buffer_manager_impl.h"
#include "buffer/host_wire.h"
#include "buffer/kv_codec.h"

namespace kvclient {
namespace {
using namespace hostwire;

void Pause(std::size_t& attempts)
{
    if (attempts < 256) {
        ++attempts;
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds{1});
    }
}

// Start both lifetimes in place. Zero the header and leave slots untouched until allocation.
template <typename Header>
void InitGroups(std::byte* base, std::size_t count, std::size_t capacity)
{
    for (std::size_t i = 0; i < count; ++i) {
        auto* group = base + i * Header::Bytes(capacity);
        ::new (group) Header{};
        ::new (group + sizeof(Header)) typename Header::Slot[capacity];
    }
}

GroupId NextGroup(const RingBuffer& ring)
{
    const auto tail = Position(ring.host->tail);
    return tail == ring.lastSGEGroupId ? ring.firstSGEGroupId : tail + ring.stride;
}

bool Allocated(const BufferManagerImpl& impl, WRGroupId id)
{
    return id < impl.layout.wrGroupCount &&
           (impl.wrGroupBitmap[id / 64].load(std::memory_order_acquire) &
            (std::uint64_t{1} << (id % 64)));
}

}  // namespace

BufferManager::BufferManager() : impl_(std::make_unique<BufferManagerImpl>()) {}
BufferManager::~BufferManager() { Shutdown(); }

Status BufferManagerImpl::ValidateLayout(const IoLimits& limits) const
{
    if (limits.sgesPerGroup < kMinSlotsPerGroup || limits.sgesPerGroup > kSlotsPerGroup ||
        !limits.maxInflightWqe || !limits.sendCores || !limits.workersPerCore ||
        limits.workersPerCore > kSharePrefix / sizeof(RingProgress) / limits.sendCores) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid ring, WQE or group capacity");
    }
    const auto workers = limits.workersPerCore * limits.sendCores;
    const auto active = 1 + (limits.maxInflightWqe - 1) / limits.sgesPerGroup;
    const auto maxGroups = std::min(
        {std::numeric_limits<std::size_t>::max() / SGEGroup::Bytes(limits.sgesPerGroup),
         (std::numeric_limits<std::size_t>::max() - kSharePrefix) /
             WRGroup::Bytes(limits.sgesPerGroup) / kResponseRatio,
         static_cast<std::size_t>(std::numeric_limits<WRGroupId>::max()) / kResponseRatio});
    if (active > maxGroups - workers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "group address or identifier overflow");
    }
    return Status::OK();
}

Status BufferManager::Init(const IoLimits& limits, TransportProvider& provider)
{
    auto& b = *impl_;
    auto& layout = b.layout;
    if (layout.mirrorAddr.hostAddr || layout.shareAddr.hostAddr) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    auto status = b.ValidateLayout(limits);
    if (!status.ok()) { return status; }

    b.provider = &provider;
    const auto workers = limits.sendCores * limits.workersPerCore;
    const auto active = 1 + (limits.maxInflightWqe - 1) / limits.sgesPerGroup;
    // Each ring must have a usable entry in addition to the spare that prevents
    // full/empty ambiguity. Physical capacity never grants more WQE credit.
    layout.groupCount = std::max(active, workers) + workers;
    layout.wrGroupCount = kResponseRatio * layout.groupCount;
    layout.responseOffset = kSharePrefix;
    layout.replyReady = Received;
    layout.sgesPerGroup = limits.sgesPerGroup;
    b.maxInflightWqe = limits.maxInflightWqe;
    b.availableInflightWQE.store(b.maxInflightWqe);
    try {
        b.curAllocSlot.assign(layout.groupCount, -1);
        layout.rings.resize(workers);
        const auto words = (layout.wrGroupCount + 63) / 64;
        b.wrGroupBitmap = std::make_unique<std::atomic<std::uint64_t>[]>(words);
        for (std::size_t i = 0; i < words; ++i) { b.wrGroupBitmap[i].store(0); }
        status = provider.Malloc(layout.groupCount * SGEGroup::Bytes(layout.sgesPerGroup),
                                 MemType::Mirror, layout.mirrorAddr);
        if (status.ok()) {
            status = provider.Malloc(
                layout.responseOffset + layout.wrGroupCount * WRGroup::Bytes(layout.sgesPerGroup),
                MemType::Share, layout.shareAddr);
        }
    } catch (const std::bad_alloc&) {
        status = {StatusCode::RESOURCE_BUSY, {}};
    }
    if (status.ok() &&
        (!layout.mirrorAddr.hostAddr || !layout.mirrorAddr.deviceAddr ||
         !layout.shareAddr.hostAddr || !layout.shareAddr.deviceAddr ||
         reinterpret_cast<std::uintptr_t>(layout.shareAddr.hostAddr) % alignof(RingProgress))) {
        status = Status::Error(StatusCode::INVALID_ARGUMENT, "invalid communication memory layout");
    }
    if (!status.ok()) {
        Shutdown();
        return status;
    }

    auto* mirror = static_cast<std::byte*>(layout.mirrorAddr.hostAddr);
    auto* shared = static_cast<std::byte*>(layout.shareAddr.hostAddr);
    auto* rings = ::new (shared) RingProgress[workers];
    InitGroups<SGEGroup>(mirror, layout.groupCount, layout.sgesPerGroup);
    InitGroups<WRGroup>(shared + layout.responseOffset, layout.wrGroupCount, layout.sgesPerGroup);
    auto* deviceRings = static_cast<RingProgress*>(layout.shareAddr.deviceAddr);
    for (WorkerId w = 0; w < workers; ++w) {
        const auto last = w + ((layout.groupCount - 1 - w) / workers) * workers;
        layout.rings[w] = {w, w, last, workers, rings + w, deviceRings + w};
        Advance(rings[w].head, last);
        Advance(rings[w].tail, last);
    }
    return Status::OK();
}

Status BufferManager::Shutdown()
{
    auto& b = *impl_;
    auto& layout = b.layout;
    // Keep ownership on a failed Free. In particular, Free can reject an
    // attempt to release live communication buffers before provider shutdown.
    if (layout.shareAddr.hostAddr) {
        auto status = b.provider->Free(MemType::Share, layout.shareAddr);
        if (!status.ok()) { return status; }
        layout.shareAddr = {};
    }
    if (layout.mirrorAddr.hostAddr) {
        auto status = b.provider->Free(MemType::Mirror, layout.mirrorAddr);
        if (!status.ok()) { return status; }
    }
    b.provider = nullptr;
    layout = {};
    b.curAllocSlot.clear();
    b.wrGroupBitmap.reset();
    b.availableInflightWQE.store(0);
    b.maxInflightWqe = 0;
    return Status::OK();
}

const BufferLayout& BufferManager::Layout() const { return impl_->layout; }

Status BufferManagerImpl::ReleaseSGEGroup(WorkerId worker, GroupId id)
{
    if (id >= layout.groupCount || id % layout.rings.size() != worker) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    // The preceding seal left one spare group. Even when it is the current
    // head, the consumer has already released its bytes. Fill it now and
    // defer the full-ring check until publishing the new tail.
    auto group = Sending(layout, id);
    const auto used = Read<SlotId>(group.meta, kSlots);
    std::memset(group.slots, 0, used * sizeof(SGEBuffer));
    std::memset(group.meta, 0, sizeof(group.meta));
    curAllocSlot[id] = -1;
    return Status::OK();
}

Status BufferManagerImpl::AllocateWRGroup(WRGroupId& id)
{
    const auto words = (layout.wrGroupCount + 63) / 64;
    std::size_t attempts = 0;
    for (;;) {
        for (std::size_t w = 0; w < words; ++w) {
            auto& word = wrGroupBitmap[w];
            auto seen = word.load(std::memory_order_relaxed);
            while (~seen) {
                const auto bit = __builtin_ctzll(~seen);
                const auto index = w * 64 + bit;
                if (index >= layout.wrGroupCount) { break; }
                if (word.compare_exchange_weak(seen, seen | (std::uint64_t{1} << bit),
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
                    id = static_cast<WRGroupId>(index);
                    return Status::OK();
                }
            }
        }
        Pause(attempts);
    }
}

Status BufferManager::AllocateSGEGroup(WorkerId worker, GroupId& id)
{
    auto& b = *impl_;
    const auto& layout = b.layout;
    if (worker >= layout.rings.size()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    const auto next = NextGroup(layout.rings[worker]);
    auto group = Sending(layout, next);
    if (group.meta[kSealed] == std::byte{1}) { return {StatusCode::RESOURCE_BUSY, {}}; }
    auto status = b.ReleaseSGEGroup(worker, next);
    if (!status.ok()) { return status; }
    WRGroupId wrId{};
    status = b.AllocateWRGroup(wrId);
    if (!status.ok()) { return status; }
    Write(group.meta, kWrGroup, wrId);
    auto responseAddress = reinterpret_cast<std::uintptr_t>(layout.shareAddr.deviceAddr) +
                           layout.responseOffset + wrId * WRGroup::Bytes(layout.sgesPerGroup);
    Write(group.meta, kWrAddress, responseAddress);
    Write(Receiving(layout, wrId).meta, kSendGroup, next);
    group.meta[kSealed] = std::byte{1};  // Open for this Worker.
    id = next;
    return Status::OK();
}

bool BufferManagerImpl::ConsumeInflightWQE(std::size_t count, bool& exhausted)
{
    auto available = availableInflightWQE.load();
    while (available >= count) {
        if (availableInflightWQE.compare_exchange_weak(available, available - count)) {
            exhausted = available == count;
            return true;
        }
    }
    return false;
}

Allocation BufferManager::AllocateSGEBuffer(GroupId id, Range<SlotKey> out)
{
    auto& b = *impl_;
    if (id >= b.layout.groupCount || !out.data || !out.size) {
        return {
            {StatusCode::INVALID_ARGUMENT, {}},
            0, false
        };
    }
    auto group = Sending(b.layout, id);
    if (group.meta[kSealed] != std::byte{1}) {
        return {
            {StatusCode::INVALID_ARGUMENT, {}},
            0, false
        };
    }
    const auto first = static_cast<std::size_t>(b.curAllocSlot[id] + 1);
    const auto count = std::min({b.layout.sgesPerGroup - first, out.size, b.maxInflightWqe});
    if (!count) {
        return {
            {StatusCode::RESOURCE_BUSY, {}},
            0, false
        };
    }
    bool exhausted = false;
    while (!b.ConsumeInflightWQE(count, exhausted)) {
        if (first) {
            return {
                {StatusCode::RESOURCE_BUSY, {}},
                0, true
            };
        }
        // Only an empty group may poll. Publish any pending commands before retrying.
        std::this_thread::yield();
    }

    const auto wrId = Read<WRGroupId>(group.meta, kWrGroup);
    auto responses = Receiving(b.layout, wrId);
    for (std::size_t i = 0; i < count; ++i) {
        const auto slot = static_cast<SlotId>(first + i);
        out.data[i] = {wrId, slot};
        std::memset(&group.slots[slot], 0, sizeof(SGEBuffer));
        std::memset(&responses.slots[slot], 0, sizeof(WriteRsp));
    }
    const auto end = static_cast<SlotId>(first + count);
    b.curAllocSlot[id] = static_cast<std::int32_t>(end) - 1;
    Write(group.meta, kSlots, end);
    Write(responses.meta, kSlots, end);
    return {Status::OK(), count, exhausted};
}

Status BufferManager::PayloadLimit(Command cmd, std::size_t mtuBytes, std::size_t& count) const
{
    count = Limit(cmd, mtuBytes);
    return count ? Status::OK() : Status{StatusCode::INVALID_ARGUMENT, {}};
}

void BufferManager::MarkSignaled(GroupId id, SlotId slot)
{
    auto& b = *impl_;
    if (id >= b.layout.groupCount || slot > b.curAllocSlot[id]) { return; }
    auto group = Sending(b.layout, id);
    if (group.meta[kSealed] == std::byte{1}) { group.slots[slot].meta[kSignal] = std::byte{1}; }
}

Status BufferManager::SealSGEGroup(GroupId id, SealedGroup& sealed)
{
    auto& b = *impl_;
    if (id >= b.layout.groupCount || b.curAllocSlot[id] < 0) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    auto group = Sending(b.layout, id);
    const auto count = Read<SlotId>(group.meta, kSlots);
    const auto& ring = b.layout.rings[id % b.layout.rings.size()];
    if (group.meta[kSealed] != std::byte{1} || NextGroup(ring) != id) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    for (SlotId i = 0; i < count; ++i) {
        if (group.slots[i].meta[kEncoded] == std::byte{}) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
    }
    sealed.worker_ = ring.worker;
    sealed.id_ = id;
    sealed.wrGroupId_ = Read<WRGroupId>(group.meta, kWrGroup);
    sealed.slotCount_ = count;
    auto response = Receiving(b.layout, sealed.wrGroupId_);
    group.meta[kSealed] = std::byte{2};
    // Never publish tail == head. A release from the consumer also makes
    // the spare available for the next allocation by this same Worker.
    std::size_t attempts = 0;
    while (Position(ring.host->head) == id) { Pause(attempts); }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    Write(response.meta, kSendTime, now.count());
    Publish(response.meta[kSealed], true);
    Advance(ring.host->tail, id);
    return Status::OK();
}

bool BufferManager::NextWRGroup(std::size_t scanner, std::size_t scanners, std::int64_t& cursor,
                                ResponseView& out)
{
    auto& b = *impl_;
    const auto n = b.layout.wrGroupCount;
    if (scanner >= scanners || scanner >= n) { return false; }
    const auto total = 1 + (n - 1 - scanner) / scanners;
    const auto start = cursor >= 0 && static_cast<std::uint64_t>(cursor) < n
                           ? (static_cast<std::size_t>(cursor) / scanners + 1) % total
                           : 0;
    for (std::size_t step = 0; step < total; ++step) {
        const auto id = static_cast<WRGroupId>(scanner + (start + step) % total * scanners);
        if (!Allocated(b, id)) { continue; }
        auto group = Receiving(b.layout, id);
        if (!Published(group.meta[kSealed])) { continue; }
        cursor = id;
        out.id_ = id;
        out.meta_ = group.meta;
        out.slots_ = group.slots;
        out.provider_ = b.provider;
        return true;
    }
    return false;
}

Status BufferManager::ReleaseInflightWQE(std::size_t count) noexcept
{
    auto& b = *impl_;
    auto available = b.availableInflightWQE.load(std::memory_order_relaxed);
    do {
        if (!count || count > b.maxInflightWqe - available) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
    } while (!b.availableInflightWQE.compare_exchange_weak(available, available + count));
    return Status::OK();
}

Status BufferManager::ReleaseWRGroup(WRGroupId id)
{
    auto& b = *impl_;
    if (!Allocated(b, id)) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    auto group = Receiving(b.layout, id);
    if (!Published(group.meta[kSealed])) { return {StatusCode::RESOURCE_BUSY, {}}; }
    const auto slots = Read<SlotId>(group.meta, kSlots);
    if (Read<SlotId>(group.meta, kSettled) != slots) { return {StatusCode::RESOURCE_BUSY, {}}; }
    Publish(group.meta[kSealed], false);
    std::memset(group.meta + 1, 0, sizeof(group.meta) - 1);
    std::memset(group.slots, 0, sizeof(WriteRsp) * slots);
    b.wrGroupBitmap[id / 64].fetch_and(~(std::uint64_t{1} << (id % 64)), std::memory_order_release);
    return Status::OK();
}

std::size_t ResponseView::SlotCount() const noexcept
{
    return meta_ ? Read<SlotId>(meta_, kSlots) : 0;
}

std::size_t ResponseView::ResponseCount() const noexcept
{
    return meta_ ? Read<SlotId>(meta_, kSettled) : 0;
}

TimePoint ResponseView::SendTime() const noexcept
{
    return meta_ ? TimePoint{TimePoint::duration{Read<TimePoint::rep>(meta_, kSendTime)}}
                 : TimePoint{};
}

bool ResponseView::IsProcessed(SlotId slot) const noexcept
{
    return slot < SlotCount() && (meta_[kBitmap + slot / 8] & Bit(slot)) != std::byte{};
}

std::uint8_t ResponseView::RetriesLeft(SlotId slot) const noexcept
{
    return slot < SlotCount() ? Read<std::uint8_t>(slots_[slot].meta, kRetriesLeft) : 0;
}

Status ResponseView::ReadResponse(SlotId slot, PathId& path, std::size_t& ioNum,
                                  Range<IoResult> out) const
{
    if (slot >= SlotCount()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    const auto& rsp = slots_[slot];
    path = Path(rsp.meta);
    ioNum = Read<std::uint16_t>(rsp.meta, kCount);
    if (!Published(rsp.meta[kReady])) {
        // The response scanner alone probes the device payload. A sealed group may
        // be visible before its sender has even prepared this slot.
        if (!provider_->TryConfirm(id_, slot, path)) { return {StatusCode::RESOURCE_BUSY, {}}; }
        if (!Published(rsp.meta[kReady])) { return {StatusCode::IN_PROGRESS, {}}; }
    }
    const auto command = Op(rsp.meta);
    if (command != Command::KeepAlive &&
        (!out.data || out.size < ioNum || ioNum > Limit(command, sizeof(SGEBuffer::payload)))) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (rsp.meta[kReady] == kRemoteReply) {
        Decode(rsp, out);
    } else if (command != Command::KeepAlive) {
        const auto common = Read<StatusCode>(rsp.payload, 0);
        for (std::size_t i = 0; i < ioNum; ++i) {
            auto& result = out.data[i];
            result = {};
            result.code = common == StatusCode::OK && Data(command) ? Entry(rsp, i) : common;
        }
    }
    return Status::OK();
}

void ResponseView::MarkProcessed(SlotId slot) noexcept
{
    if (slot >= SlotCount() || IsProcessed(slot) || !Published(slots_[slot].meta[kReady])) {
        return;
    }
    meta_[kBitmap + slot / 8] |= Bit(slot);
    Write(meta_, kSettled, static_cast<SlotId>(ResponseCount() + 1));
}

}  // namespace kvclient
