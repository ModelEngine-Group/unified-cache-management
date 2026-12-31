// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include "inflight_nodes.h"
#include "kvclient/buffer_manager.h"
#include "write_rsp_looper_impl.h"

namespace kvclient {

WriteRspLooper::WriteRspLooper(ConnectionManager& connections, BufferManager& buffers,
                               InflightNodes& nodes, TransportProvider& provider, RetryBusy retry)
    : impl_(new WriteRspLooperImpl{connections, buffers, nodes, provider, {}, {}, {}, {}})
{
    impl_->retryBusy = std::move(retry);
}

WriteRspLooper::~WriteRspLooper() { Stop(); }

Status WriteRspLooper::Start(std::size_t scanners)
{
    const auto& layout = impl_->buffers.Layout();
    if (!scanners || !layout.wrGroupCount || layout.sgesPerGroup < kMinSlotsPerGroup ||
        layout.sgesPerGroup > kSlotsPerGroup ||
        layout.wrGroupCount > impl_->bindings.max_size() / layout.sgesPerGroup) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (!impl_->scanners.empty()) { return {StatusCode::RESOURCE_BUSY, {}}; }
    impl_->stopping = false;
    try {
        impl_->bindings.resize(layout.wrGroupCount * layout.sgesPerGroup);
        impl_->curWRGroupId.assign(scanners, -1);
        impl_->signals.resize(scanners);
        impl_->scanners.reserve(scanners);
        for (std::size_t i = 0; i < scanners; ++i) {
            impl_->scanners.emplace_back(&WriteRspLooperImpl::Run, impl_.get(), i);
        }
    } catch (...) {
        Stop();
        return Status::Error(StatusCode::INTERNAL_ERROR, "cannot start response scanners");
    }
    return Status::OK();
}

Status WriteRspLooper::Stop()
{
    impl_->stopping = true;
    for (auto& signal : impl_->signals) { signal.Notify(); }
    for (auto& scanner : impl_->scanners) {
        if (scanner.joinable()) { scanner.join(); }
    }
    impl_->scanners.clear();
    impl_->signals.clear();
    impl_->bindings.clear();
    return Status::OK();
}

Status WriteRspLooper::Bind(SlotKey key, const BatchRef& batch)
{
    const auto& layout = impl_->buffers.Layout();
    if (!batch || batch->response || impl_->bindings.empty() ||
        key.wrGroupId >= layout.wrGroupCount || key.slotId >= layout.sgesPerGroup) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    // The producer owns the group until SealSGEGroup publishes it. Each group
    // has exactly one scanner, which clears its bindings before ReleaseWRGroup.
    auto& slot = impl_->bindings[key.wrGroupId * layout.sgesPerGroup + key.slotId];
    if (slot) { return {StatusCode::RESOURCE_BUSY, {}}; }
    batch->response = key;
    slot = batch;
    return Status::OK();
}

void WriteRspLooper::NotifySend(WRGroupId id)
{
    impl_->signals[id % impl_->signals.size()].Notify();
}

void WriteRspLooperImpl::Run(std::size_t scanner)
{
    auto& cursor = curWRGroupId[scanner];
    const auto count = curWRGroupId.size();
    unsigned idle = 0;
    while (!stopping.load(std::memory_order_acquire)) {
        ResponseView group;
        if (!buffers.NextWRGroup(scanner, count, cursor, group)) {
            signals[scanner].Wait();
            idle = 0;
            continue;
        }
        const auto before = group.ResponseCount();
        const auto slots = group.SlotCount();
        for (SlotId slot = 0; slot < slots; ++slot) {
            if (!group.IsProcessed(slot)) { Settle(group, slot); }
        }
        const auto settled = group.ResponseCount();
        if (settled > before) { idle = 0; }
        if (settled == slots) {
            buffers.ReleaseWRGroup(group.Id());
        } else if (settled == before) {
            // Response memory has no notification from hardware. Poll briefly
            // for fast replies, then back off for long-running or stalled IOs.
            if (idle < 128) {
                ++idle;
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }
}

Status WriteRspLooperImpl::Settle(ResponseView& view, SlotId slot)
{
    auto& batch = bindings[view.Id() * buffers.Layout().sgesPerGroup + slot];
    PathId path{};
    std::size_t ioNum{};
    Range<IoResult> results{};
    if (batch) { results = {batch->results.data(), batch->results.size()}; }
    auto status = view.ReadResponse(slot, path, ioNum, results);
    if (status.code == StatusCode::IN_PROGRESS) {
        if (std::chrono::steady_clock::now() - view.SendTime() <= std::chrono::seconds(1)) {
            return status;
        }
        // The deadline may have passed after the first probe. Check again before draining.
        status = view.ReadResponse(slot, path, ioNum, results);
        if (status.code == StatusCode::IN_PROGRESS) { return RequestTimeout(path); }
    }
    if (!status.ok()) { return status; }
    // ReleaseQPInflight can allow recovery to retire the original connection.
    // Resolve its Node before returning the final outstanding credit.
    NodeId node{};
    status = connections.GetNodeId(path.connId, node);
    if (!status.ok()) { return status; }
    // Only a whole command explicitly rejected by the device is safe to replay.
    // Keep its logical slices pending, but detach it from this physical slot.
    auto settled = std::move(batch);
    const bool retry =
        settled && retryBusy && ioNum && ioNum == settled->results.size() &&
        std::all_of(settled->results.begin(), settled->results.end(),
                    [](const IoResult& io) { return io.code == StatusCode::CQE_RESOURCE_BUSY; }) &&
        view.RetriesLeft(slot);
    if (settled && !retry) { settled->completed.store(true, std::memory_order_release); }
    status = connections.ReleaseQPInflight(path, ioNum);
    auto wqe = buffers.ReleaseInflightWQE(1);
    auto debit = inflightNodes.ReduceNodeWQE(node, 1);
    view.MarkProcessed(slot);
    // Never block this scanner on Node/QP/WQE credit or on the retry delay.
    if (retry) {
        if (status.ok() && wqe.ok() && debit.ok()) {
            retryBusy(node, settled);
        } else {
            settled->completed.store(true, std::memory_order_release);
        }
    }
    if (!status.ok()) { return status; }
    return wqe.ok() ? debit : wqe;
}

Status WriteRspLooperImpl::RequestTimeout(PathId path)
{
    ChannelState state{};
    auto status = connections.GetQPState(path, state);
    if (!status.ok() || state != ChannelState::Active) { return status; }
    status = connections.UpdateQPState(path, ChannelState::Draining);
    if (!status.ok()) { return status; }
    // Acknowledgement is not a command result. Keep the binding and all its
    // credits until normal completion or the provider's error response arrives.
    return provider.RequestQPError(path);
}

}  // namespace kvclient
