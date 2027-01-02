// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <numeric>
#include "affinity.h"
#include "buffer/host_wire.h"
#include "cpu_roce_provider_impl.h"

namespace kvclient {
namespace {
using namespace hostwire;
using namespace std::chrono_literals;

bool Covers(const MemoryRegion& region, std::uint64_t address, std::uint64_t size)
{
    return size && size <= region.size && address >= region.addr &&
           address - region.addr <= region.size - size;
}

// A registration is bound to its memory domain. The address alone is not enough
// for device memory because the same virtual address can be meaningful on a
// different accelerator. An unspecified device ID remains compatible with an
// explicitly selected one for backward-compatible callers.
bool SameMemoryDomain(const MemoryRegion& registered, const MemoryRegion& requested)
{
    return registered.memoryType == requested.memoryType &&
           (registered.deviceId < 0 || requested.deviceId < 0 ||
            registered.deviceId == requested.deviceId);
}

}  // namespace

Status CpuRoceProvider::AsyncSend(const SealedGroup& group, const MemAddr& mirror,
                                  const MemAddr& share) noexcept
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    if (!state.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    const auto& layout = state.layout;
    if (!group.SlotCount() || group.SlotCount() > layout.sgesPerGroup ||
        group.Id() >= layout.groupCount || group.ResponseGroupId() >= layout.wrGroupCount ||
        group.Id() % layout.rings.size() != group.Worker()) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    const bool invalid = mirror.hostAddr != layout.mirrorAddr.hostAddr ||
                         mirror.deviceAddr != layout.mirrorAddr.deviceAddr ||
                         share.hostAddr != layout.shareAddr.hostAddr ||
                         share.deviceAddr != layout.shareAddr.deviceAddr;
    const auto id = state.workerToSender[group.Worker()];
    auto& sender = state.senders[id];
    auto& groups = state.sendTaskQueue[id];
    {
        std::lock_guard lock(sender.lock);
        if (sender.count == groups.size()) { return {StatusCode::RESOURCE_BUSY, {}}; }
        const auto next = (sender.front + sender.count) % groups.size();
        groups[next] = group;
        sender.invalid[next] = invalid;
        ++sender.count;
    }
    return invalid ? Status{StatusCode::INVALID_ARGUMENT, {}} : Status::OK();
}

void CpuRoceProviderImpl::SenderLooper(std::size_t id)
{
    auto& sender = senders[id];
    auto& groups = sendTaskQueue[id];
    {
        std::lock_guard lock(control);
        sender.affinity = BindNuma(limits.numaNode, id);
        ++ready;
        changed.notify_all();
    }
    for (;;) {
        std::unique_lock lock(sender.lock);
        if (!sender.count) {
            if (!running) { return; }
            lock.unlock();
            std::this_thread::sleep_for(1us);
            continue;
        }
        const auto group = groups[sender.front];
        const bool invalid = sender.invalid[sender.front];
        sender.front = (sender.front + 1) % groups.size();
        --sender.count;
        lock.unlock();
        // Seal publishes tail before AsyncSend. One Worker owns the ring,
        // and its FIFO descriptor must name the next entry after head.
        const auto& ring = layout.rings[group.Worker()];
        const auto head = Position(ring.host->head);
        const auto next = head == ring.lastSGEGroupId ? ring.firstSGEGroupId : head + ring.stride;
        if (head == Position(ring.host->tail) || next != group.Id()) { continue; }
        Send(group, sender, invalid);
        // Post has consumed each command image. No NIC or sender may keep
        // a pointer into the original SGEGroup after this store.
        Advance(ring.host->head, next);
    }
}

void CpuRoceProviderImpl::Send(const SealedGroup& group, Sender& sender, bool invalid) noexcept
{
    const auto image = Sending(layout, group.Id());
    const auto replies = Receiving(layout, group.ResponseGroupId());
    std::array<SlotId, kSlotsPerGroup> slots;
    const auto key = [&](SlotId index) {
        const auto path = hostwire::Path(image.slots[index].meta);
        return (std::uint32_t{path.connId} << 8) | path.qpId;
    };
    auto end = slots.begin() + group.SlotCount();
    std::iota(slots.begin(), end, SlotId{0});
    // Reserve a contiguous packet range for each QP before reading the sealed slots in order.
    std::array<SlotId, kSlotsPerGroup> chainFor;
    std::array<SlotId, kSlotsPerGroup> prepared;
    std::sort(slots.begin(), end,
              [&](auto a, auto b) { return key(a) == key(b) ? a < b : key(a) < key(b); });
    for (auto first = slots.begin(); first != end;) {
        auto last = first + 1;
        while (last != end && key(*first) == key(*last)) { ++last; }
        const auto id = hostwire::Path(image.slots[*first].meta);
        for (auto it = first; it != last; ++it) { chainFor[*it] = sender.chains.size(); }
        sender.chains.push_back(
            {Find(id.connId), id.qpId, static_cast<std::size_t>(first - slots.begin()), 0});
        first = last;
    }
    for (SlotId i = 0; i < group.SlotCount(); ++i) {
        auto& chain = sender.chains[chainFor[i]];
        auto& connection = chain.connection;
        auto& response = replies.slots[i];
        const auto offset = group.ResponseGroupId() * layout.sgesPerGroup + i;
        if (invalid || !connection || chain.qp >= connection->paths.size() ||
            connection->node % layout.rings.size() != group.Worker()) {
            responses[offset].pinned.clear();
            Complete(response,
                     invalid ? StatusCode::INVALID_ARGUMENT : StatusCode::CONNECTION_ERROR);
            continue;
        }
        const auto& slot = image.slots[i];
        if (slot.meta[kEncoded] == kRejected) {
            responses[offset].pinned.clear();
            // BufferManager already stored the local failure in the paired response.
            Publish(response.meta[kReady], true);
            continue;
        }
        const auto bytes = SendBytes(slot);
        if (!bytes || bytes > sizeof(slot.payload) || bytes > connection->limits.mtuBytes) {
            responses[offset].pinned.clear();
            Complete(response, StatusCode::INVALID_ARGUMENT);
            continue;
        }
        const auto pos = chain.first + chain.count;
        auto& packet = sender.packets[pos];
        packet.bytes = slot.payload;
        packet.size = bytes;
        packet.signaled = slot.meta[kSignal] != std::byte{};
        prepared[pos] = i;
        ++chain.count;
    }
    // All command images precede the first doorbell. Verbs submits and rings
    // one QP per call; an SQ with insufficient space takes multiple posts.
    std::atomic_thread_fence(std::memory_order_release);
    for (const auto& chain : sender.chains) {
        if (!chain.count) { continue; }
        Submit(chain, group.ResponseGroupId(), prepared.data() + chain.first,
               sender.packets.get() + chain.first);
    }
    sender.chains.clear();
}

StatusCode CpuRoceProvider::AcquireCommandResources(PathId id, const SlotKey& slot,
                                                    const SubBatch& batch, CommandResources& keys)
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    if (!state.running) { return StatusCode::NOT_INITIALIZED; }
    auto connection = state.Find(id.connId);
    if (!connection || id.qpId >= connection->paths.size()) { return StatusCode::CONNECTION_ERROR; }
    const auto limit = connection->limits.maxIo.find(batch.request.command);
    if (batch.request.node != connection->node || limit == connection->limits.maxIo.end() ||
        batch.realIoNum > limit->second) {
        return StatusCode::INVALID_ARGUMENT;
    }
    auto& response = state.responses[slot.wrGroupId * state.layout.sgesPerGroup + slot.slotId];
    auto& token = connection->paths[id.qpId].nextToken;
    if (++token == 0) { ++token; }
    response.token = keys.token = token;
    const auto port = connection->port;
    keys.replyRkey = state.ports[port].replies->rkey;
    if (!keys.dataRkeys.size) { return StatusCode::OK; }

    // Only this Worker owns the unsealed pair. Pin the exact PD registrations before
    // returning their rkeys. Publication transfers ownership to the sender and scanner.
    auto& pinned = response.pinned;
    try {
        pinned.reserve(keys.dataRkeys.size);
    } catch (const std::bad_alloc&) {
        return StatusCode::RESOURCE_BUSY;
    }
    std::lock_guard lock(state.memory);
    for (std::size_t i = 0; i < keys.dataRkeys.size; ++i) {
        const auto& buffer = batch.io.data[i]->buffer;
        const auto mr = state.registrations.find(buffer.handle);
        if (mr == state.registrations.end() || mr->second->retiring) {
            return StatusCode::BUFFER_NOT_REGISTERED;
        }
        if (!SameMemoryDomain(mr->second->record.region, buffer.region)) {
            return StatusCode::BUFFER_NOT_SUPPORTED;
        }
        if (!Covers(mr->second->record.region, buffer.region.addr, buffer.region.size)) {
            return StatusCode::BUFFER_NOT_REGISTERED;
        }
        if (connection->maxTransfer && buffer.region.size > connection->maxTransfer) {
            return StatusCode::INVALID_ARGUMENT;
        }
        keys.dataRkeys.data[i] = mr->second->regions[port]->rkey;
        pinned.push_back(mr->second);
    }
    return StatusCode::OK;
}

void CpuRoceProviderImpl::Submit(const Chain& batch, WRGroupId group, const SlotId* entries,
                                 cpu_roce::Packet* chain) noexcept
{
    auto& connection = *batch.connection;
    auto& path = connection.paths[batch.qp];
    auto count = batch.count;
    const auto replies = Receiving(layout, group);
    while (count) {
        std::unique_lock lock(connection.lock);
        if (!running || path.state != Path::State::Active) {
            for (std::size_t i = 0; i < count; ++i) {
                responses[group * layout.sgesPerGroup + entries[i]].pinned.clear();
                Complete(replies.slots[entries[i]], StatusCode::CONNECTION_ERROR);
            }
            return;
        }
        if (path.posted - path.retired == cpu_roce::kSqDepth) {
            // CQ polling frees SQ space. The device ACK timeout does not bound local polling.
            lock.unlock();
            std::this_thread::yield();
            continue;
        }
        const auto priorUnsignaled = path.unsignaled;
        std::size_t staged = 0;
        while (count && path.posted - path.retired < cpu_roce::kSqDepth) {
            const auto slot = *entries++;
            --count;
            auto& packet = chain[staged++];
            const auto offset = group * layout.sgesPerGroup + slot;
            auto& command = responses[offset];
            packet.sequence = ++path.posted;
            command.submitted = true;
            command.sq = packet.sequence % cpu_roce::kSqDepth;
            path.sq[command.sq] = offset + 1;
            // A rejected command may have consumed the periodic signal flag.
            if (++path.unsignaled == cpu_roce::kSqDepth) { packet.signaled = true; }
            if (packet.signaled) { path.unsignaled = 0; }
        }
        if (staged) {
            const auto accepted = path.queue->Post(chain, staged);
            if (accepted < 0 || static_cast<std::size_t>(accepted) > staged) {
                ReportFault(path);
            } else if (static_cast<std::size_t>(accepted) < staged) {
                // bad_wr and its successors never reached the SQ. Keep the accepted
                // prefix intact, including its unsignaled tail, and never replay it.
                const auto prefix = static_cast<std::size_t>(accepted);
                path.unsignaled = priorUnsignaled;
                for (std::size_t i = 0; i < prefix; ++i) {
                    path.unsignaled = chain[i].signaled ? 0 : path.unsignaled + 1;
                }
                for (std::size_t i = prefix; i < staged; ++i) {
                    const auto index = path.sq[chain[i].sequence % cpu_roce::kSqDepth] - 1;
                    Finish(path, index, replies.slots[index % layout.sgesPerGroup], false);
                }
                path.posted -= staged - prefix;
            }
            chain += staged;
        }
    }
}

void CpuRoceProviderImpl::Finish(Path& path, std::size_t index, WriteRsp& slot,
                                 bool received) noexcept
{
    auto& command = responses[index];
    // A successful CQE may have retired this SQ position and allowed its reuse.
    if (path.sq[command.sq] == index + 1) { path.sq[command.sq] = 0; }
    command.pinned.clear();
    command.submitted = false;
    // Publication makes this slot immediately reusable. Never touch it again.
    if (received) {
        PublishReply(slot);
    } else {
        Complete(slot, StatusCode::CONNECTION_ERROR);
    }
}

bool CpuRoceProvider::TryConfirm(WRGroupId group, SlotId slot, PathId id) noexcept
{
    auto& state = *impl_;
    std::shared_lock life(state.lifetime);
    if (!state.running) { return true; }
    auto connection = state.Find(id.connId);
    if (!connection || id.qpId >= connection->paths.size()) { return true; }
    std::unique_lock lock(connection->lock, std::try_to_lock);
    if (!lock) { return false; }
    auto& path = connection->paths[id.qpId];
    auto& response = Receiving(state.layout, group).slots[slot];
    if (Published(response.meta[kReady])) { return true; }
    const auto index = group * state.layout.sgesPerGroup + slot;
    const auto& command = state.responses[index];
    if (!command.submitted) { return true; }
    const bool received = state.layout.replyReady(response, command.token);
    // A successful SEND with no business reply has no error CQE to wait for.
    // Only after the device drain may an unanswered slot be failed here.
    if (received || path.drained->load(std::memory_order_acquire)) {
        state.Finish(path, index, response, received);
    }
    return true;
}

std::shared_ptr<const std::atomic<bool>> CpuRoceProvider::DrainFlag(PathId id)
{
    std::shared_lock life(impl_->lifetime);
    auto connection = impl_->Find(id.connId);
    if (!connection || id.qpId >= connection->paths.size()) { return {}; }
    return connection->paths[id.qpId].drained;
}

void CpuRoceProviderImpl::ReportFault(Path& path) noexcept
{
    if (path.state != Path::State::Active) { return; }
    // Stop local posting immediately. The CM watcher excludes this path from
    // selection before RequestQPError authorizes the transition to ERR.
    path.state = Path::State::Faulted;
    path.event = path.queue->DeviceEvent();
    std::lock_guard guard(control);
    alarm = true;
    changed.notify_all();
}

void CpuRoceProviderImpl::FinishDrain(Path& path) noexcept
{
    // Only error CQEs need a writeback. Other outstanding slots are checked by
    // their regular WRGroup scanner, including accepted SENDs without a reply.
    for (std::size_t i = 0; path.errors.any() && i < cpu_roce::kSqDepth; ++i) {
        if (!path.errors.test(i)) { continue; }
        path.errors.reset(i);
        if (!path.sq[i]) { continue; }
        const auto index = path.sq[i] - 1;
        const auto group = static_cast<WRGroupId>(index / layout.sgesPerGroup);
        auto& slot = Receiving(layout, group).slots[index % layout.sgesPerGroup];
        Finish(path, index, slot, layout.replyReady(slot, responses[index].token));
    }
    path.retired = path.posted;
    path.drained->store(true, std::memory_order_release);
}

bool CpuRoceProviderImpl::Close(Path& path) noexcept
{
    if (path.state == Path::State::Closed) { return true; }
    path.state = Path::State::Closing;
    if (!path.queue->Close()) { return false; }
    path.state = Path::State::Closed;
    FinishDrain(path);
    return true;
}

bool CpuRoceProviderImpl::Poll(Path& path) noexcept
{
    using State = Path::State;
    using Type = cpu_roce::Completion::Type;
    if (path.state == State::Closed || path.state == State::Drained ||
        path.state == State::Faulted) {
        return false;
    }
    if (path.state == State::Closing) { return Close(path); }
    if (path.state == State::Requested) {
        // A broken CQ or failed transition cannot produce a reliable drain.
        // On that terminal path, retain all references until teardown succeeds.
        if (!path.queue->BeginDrain()) { return Close(path); }
        path.state = State::Draining;
    }
    cpu_roce::Completion events[16];
    const auto n = path.queue->Poll(events, std::size(events));
    if (n < 0) {
        if (path.state == State::Draining) { return Close(path); }
        ReportFault(path);
        return true;
    }
    bool drained = false;
    for (int i = 0; i < n; ++i) {
        const auto& event = events[i];
        if (event.type == Type::Drained && path.state == State::Draining) {
            drained = true;
            continue;
        }
        if (event.sequence <= path.retired || event.sequence > path.posted) {
            ReportFault(path);
            continue;
        }
        // The poll has consumed the whole batch, even after its first error.
        const auto sq = event.sequence % cpu_roce::kSqDepth;
        if (event.type == Type::Flush) {
            path.errors.set(sq);
            ReportFault(path);
        } else if (event.type == Type::Error && path.sq[sq]) {
            // Only this SEND failed. A separate QP event or a flush CQE
            // drives recovery. Do not discard other CQEs from this poll.
            const auto index = path.sq[sq] - 1;
            const auto group = static_cast<WRGroupId>(index / layout.sgesPerGroup);
            auto& slot = Receiving(layout, group).slots[index % layout.sgesPerGroup];
            Finish(path, index, slot, layout.replyReady(slot, responses[index].token));
        }
        path.retired = event.sequence;
    }
    if (drained) {
        path.state = State::Drained;
        FinishDrain(path);
    }
    // Empty polls, including those after an IO timeout, cannot prove a drain.
    return n > 0;
}

void CpuRoceProviderImpl::CQELooper(WorkerId worker)
{
    // Never allocate to poll or drain a QP. Take bounded snapshots and release
    // the registry before taking any connection lock. A concurrent erase can
    // shift a peer to an earlier chunk, which is revisited on the next pass.
    std::array<std::shared_ptr<Connection>, 32> peers;
    while (running) {
        bool progress = false;
        for (std::size_t first = 0; running; first += peers.size()) {
            std::size_t count;
            {
                std::lock_guard lock(registry);
                const auto& list = workers[worker];
                if (first >= list.size()) { break; }
                count = std::min(peers.size(), list.size() - first);
                std::copy_n(list.begin() + first, count, peers.begin());
            }
            for (std::size_t i = 0; i < count; ++i) {
                auto connection = std::move(peers[i]);
                std::lock_guard lock(connection->lock);
                for (auto& path : connection->paths) { progress |= Poll(path); }
            }
            if (count < peers.size()) { break; }
        }
        if (!progress) { std::this_thread::sleep_for(50us); }
    }
}

Status CpuRoceProvider::RequestQPError(PathId target)
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    auto connection = state.Find(target.connId);
    if (!connection || target.qpId >= connection->paths.size()) {
        return {StatusCode::NOT_FOUND, {}};
    }
    std::lock_guard lock(connection->lock);
    auto& path = connection->paths[target.qpId];
    using State = CpuRoceProviderImpl::Path::State;
    if (path.state == State::Active || path.state == State::Faulted) {
        path.state = State::Requested;
    }
    return Status::OK();
}

Status CpuRoceProvider::WaitQPEvent(QpEvent& out)
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    if (!state.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    {
        std::unique_lock lock(state.control);
        if (!state.changed.wait_for(lock, 50ms, [&] { return state.alarm; })) {
            return {StatusCode::TIMEOUT, {}};
        }
        state.alarm = false;
    }
    // Rare path. Keep the polling and post error paths free of event allocations.
    std::vector<std::shared_ptr<CpuRoceProviderImpl::Connection>> peers;
    try {
        std::lock_guard lock(state.registry);
        for (auto& entry : state.conns) { peers.push_back(entry.second); }
    } catch (const std::bad_alloc&) {
        std::lock_guard lock(state.control);
        state.alarm = true;
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    for (auto& connection : peers) {
        std::lock_guard lock(connection->lock);
        for (std::size_t i = 0; i < connection->paths.size(); ++i) {
            auto& path = connection->paths[i];
            if (!path.event) { continue; }
            const auto event = *path.event;
            path.event.reset();
            if (state.Find(connection->id) != connection) { break; }
            out = {
                {connection->id, static_cast<QpId>(i)},
                event
            };
            std::lock_guard signal(state.control);
            state.alarm = true;
            state.changed.notify_one();
            return Status::OK();
        }
    }
    return {StatusCode::TIMEOUT, {}};
}

}  // namespace kvclient
