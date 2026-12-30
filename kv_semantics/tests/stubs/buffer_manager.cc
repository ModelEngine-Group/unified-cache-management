// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include <atomic>
#include <cstring>
#include "kvclient/wire.h"

namespace kvclient {

// One slot shared by the pipeline and response fixtures. Its only terminal result is IO_ERROR.
struct BufferManagerImpl {
    enum class Stage { Free, Open, Allocated, Encoded, Sealed };
    BufferLayout layout{};
    WRGroup response{};
    WriteRsp slot{};
    WorkerId worker{};
    std::atomic<Stage> stage{Stage::Free};
    bool exhaustOnFirst{};
    bool charged{};
};

using Stage = BufferManagerImpl::Stage;

BufferManager::BufferManager() : impl_(std::make_unique<BufferManagerImpl>()) {}
BufferManager::~BufferManager() = default;

Status BufferManager::Init(const IoLimits& limits, TransportProvider&)
{
    auto& layout = impl_->layout;
    layout.rings.resize(limits.sendCores * limits.workersPerCore);
    layout.sgesPerGroup = limits.sgesPerGroup;
    layout.groupCount = 1;
    layout.wrGroupCount = kResponseRatio;
    impl_->exhaustOnFirst = limits.maxInflightWqe == 1;
    return Status::OK();
}

Status BufferManager::Shutdown()
{
    impl_->layout = {};
    impl_->stage = Stage::Free;
    impl_->charged = false;
    return Status::OK();
}

const BufferLayout& BufferManager::Layout() const { return impl_->layout; }

Status BufferManager::AllocateSGEGroup(WorkerId worker, GroupId& id)
{
    if (worker >= impl_->layout.rings.size()) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (impl_->stage != Stage::Free) { return {StatusCode::RESOURCE_BUSY, {}}; }
    impl_->worker = worker;
    impl_->stage = Stage::Open;
    id = 0;
    return Status::OK();
}

Allocation BufferManager::AllocateSGEBuffer(GroupId id, Range<SlotKey> out)
{
    if (id || !out.data || !out.size) {
        return {
            {StatusCode::INVALID_ARGUMENT, {}},
            0, false
        };
    }
    if (impl_->stage != Stage::Open) {
        // Simulate another Worker taking the remaining WQEs after the first slot.
        return {
            {StatusCode::RESOURCE_BUSY, {}},
            0, impl_->stage == Stage::Encoded
        };
    }
    impl_->charged = true;
    impl_->stage = Stage::Allocated;
    out.data[0] = {0, 0};
    return {Status::OK(), 1, impl_->exhaustOnFirst};
}

Status BufferManager::PayloadLimit(Command command, std::size_t mtu, std::size_t& count) const
{
    const bool single = command == Command::KeepAlive || command == Command::GetCustomInfo;
    count = mtu ? (single ? 1 : 16) : 0;
    return count ? Status::OK() : Status{StatusCode::INVALID_ARGUMENT, {}};
}

Status BufferManager::Encode(GroupId id, SlotKey key, const SubBatch& batch, PathId path)
{
    if (id || key.wrGroupId || key.slotId || impl_->stage != Stage::Allocated || !batch.realIoNum) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    // Private fixture data. No device packet is produced.
    auto& response = impl_->response;
    response.meta[0] = std::byte{};
    std::memcpy(impl_->slot.meta, &path, sizeof(path));
    std::memcpy(impl_->slot.payload, &batch.realIoNum, sizeof(batch.realIoNum));
    impl_->stage = Stage::Encoded;
    return Status::OK();
}

void BufferManager::MarkSignaled(GroupId, SlotId) {}

Status BufferManager::SealSGEGroup(GroupId id, SealedGroup& out)
{
    if (id || impl_->stage != Stage::Encoded) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    out.worker_ = impl_->worker;
    out.id_ = id;
    out.wrGroupId_ = 0;
    out.slotCount_ = 1;
    impl_->stage = Stage::Sealed;
    return Status::OK();
}

bool BufferManager::NextWRGroup(std::size_t scanner, std::size_t count, std::int64_t& cursor,
                                ResponseView& view)
{
    if (scanner || !count || impl_->stage != Stage::Sealed) { return false; }
    cursor = 0;
    view.id_ = 0;
    view.meta_ = impl_->response.meta;
    view.slots_ = &impl_->slot;
    return true;
}

Status BufferManager::ReleaseInflightWQE(std::size_t count) noexcept
{
    if (count != 1 || !impl_->charged) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    impl_->charged = false;
    return Status::OK();
}

Status BufferManager::ReleaseWRGroup(WRGroupId id)
{
    if (id || impl_->stage != Stage::Sealed) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (impl_->charged || impl_->response.meta[0] == std::byte{}) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    impl_->stage = Stage::Free;
    return Status::OK();
}

std::size_t ResponseView::SlotCount() const noexcept { return meta_ ? 1 : 0; }
std::size_t ResponseView::ResponseCount() const noexcept { return IsProcessed(0) ? 1 : 0; }
TimePoint ResponseView::SendTime() const noexcept { return {}; }
std::uint8_t ResponseView::RetriesLeft(SlotId) const noexcept { return 0; }

bool ResponseView::IsProcessed(SlotId slot) const noexcept
{
    return meta_ && !slot && meta_[0] != std::byte{};
}

Status ResponseView::ReadResponse(SlotId slot, PathId& path, std::size_t& count,
                                  Range<IoResult> results) const
{
    if (!meta_ || slot) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::memcpy(&path, slots_[0].meta, sizeof(path));
    std::memcpy(&count, slots_[0].payload, sizeof(count));
    if (results.size) {
        if (!results.data || results.size < count) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        for (std::size_t i = 0; i < count; ++i) { results.data[i].code = StatusCode::IO_ERROR; }
    }
    return Status::OK();
}

void ResponseView::MarkProcessed(SlotId slot) noexcept
{
    if (meta_ && !slot) { meta_[0] = std::byte{1}; }
}

}  // namespace kvclient
