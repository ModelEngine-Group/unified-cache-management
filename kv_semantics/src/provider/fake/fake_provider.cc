// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/fake_provider.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_map>
#include "affinity.h"
#include "buffer/kv_codec.h"
#include "buffer/kv_protocol.h"

namespace kvclient {
namespace {
using namespace hostwire;
using namespace std::chrono_literals;

constexpr std::size_t kAlignment = alignof(RingProgress);
constexpr std::size_t kMtu = 4096;
constexpr std::uint32_t kReplyKey = 1;
std::atomic<kv::MRHandle> nextRegistration{1};

struct AllocationInfo {
    MemType type;
    std::size_t bytes;
};

struct PathState {
    NodeId node;
    std::vector<bool> failed;
    std::vector<std::uint16_t> cids;
};

// Lazily allocate pages so a valid remote offset never turns a small transfer
// into a multi-gigabyte allocation. The local address always starts at byte 0.
struct Value {
    static constexpr std::size_t kPage = 4096;
    std::unordered_map<std::size_t, std::array<std::byte, kPage>> pages;
    std::size_t length{};

    StatusCode Transfer(bool write, std::size_t offset, std::byte* data, std::size_t size)
    {
        if (!write && offset + size > length) { return StatusCode::INVALID_ARGUMENT; }
        const auto end = offset + size;
        if (write) {
            // Obtain storage before changing any bytes. Allocation failure
            // leaves an existing key's visible data and length unchanged.
            for (auto page = offset / kPage; page <= (end - 1) / kPage; ++page) {
                pages.try_emplace(page);
            }
        }
        while (size) {
            const auto page = offset / kPage;
            const auto inside = offset % kPage;
            const auto n = std::min(size, kPage - inside);
            if (write) {
                std::memcpy(pages[page].data() + inside, data, n);
            } else {
                auto it = pages.find(page);
                if (it == pages.end()) {
                    std::memset(data, 0, n);
                } else {
                    std::memcpy(data, it->second.data() + inside, n);
                }
            }
            data += n;
            size -= n;
            offset += n;
        }
        if (write) { length = std::max(length, end); }
        return StatusCode::OK;
    }
};

using Key = std::tuple<NodeId, KvnsId, ResolvedKey>;

struct Submission {
    SealedGroup group;
    bool invalidAddress{};
};

struct Sender {
    std::thread thread;
    std::vector<Submission> queue;
    std::size_t front{};
    std::size_t queued{};
    Status affinity{};
};

struct Stalled {
    PathId path;
    WriteRsp* response;
};

bool Covers(const MemoryRegion& region, std::uint64_t address, std::uint64_t bytes)
{
    if (!bytes || address < region.addr || bytes > region.size) { return false; }
    return address - region.addr <= region.size - bytes;
}

}  // namespace

struct FakeProviderImpl {
    // Keep queue operations independent of slow copies. Hold memory across
    // validation and access so deregistration cannot invalidate a checked MR.
    mutable std::mutex mutex;
    std::mutex memory;
    std::mutex lifecycle;
    std::condition_variable work;
    std::condition_variable eventReady;
    std::size_t workersPerCore{};
    std::size_t ready{};
    bool running{};
    std::optional<BufferLayout> layout;
    std::size_t dataQps{};
    bool admin{};
    std::unordered_map<void*, AllocationInfo> allocations;
    std::unordered_map<ConnectionId, PathState> paths;
    std::unordered_map<kv::MRHandle, RegisteredMemory> registrations;
    std::map<Key, Value> values;

    // At most one outstanding submission can occupy a physical send group.
    // Allocate these descriptors once so AsyncSend never allocates.
    std::vector<Sender> senders;
    std::deque<QpEvent> events;
    std::vector<Stalled> stalled;
    bool needFlush{};
    FakeStats stats;
    std::size_t failConnections{};
    std::size_t busyCommands{};
    bool failNext{};
    bool stallNext{};
    std::chrono::milliseconds latency{};

    bool Broken(PathId path) const
    {
        const auto it = paths.find(path.connId);
        return it == paths.end() || path.qpId >= it->second.failed.size() ||
               it->second.failed[path.qpId];
    }

    Status SetError(PathId path, bool report)
    {
        if (!running) { return {StatusCode::NOT_INITIALIZED, {}}; }
        const auto it = paths.find(path.connId);
        if (it == paths.end() || path.qpId >= it->second.failed.size()) {
            return {StatusCode::NOT_FOUND, {}};
        }
        if (it->second.failed[path.qpId]) { return Status::OK(); }
        if (report) {
            try {
                events.push_back({path, 1});
            } catch (const std::bad_alloc&) {
                return {StatusCode::RESOURCE_BUSY, {}};
            }
            eventReady.notify_one();
        }
        it->second.failed[path.qpId] = true;
        ++stats.qpErrors;
        needFlush = true;
        work.notify_all();
        return Status::OK();
    }

    StatusCode Transfer(Command op, const Key& key, const std::byte* input)
    {
        // Batch entry DW0 is the remote offset. The rkey straddles DW7 and DW8.
        const auto registration = registrations.find(Read<std::uint32_t>(input, 31));
        const auto address = Read<std::uint64_t>(input, 20);
        const auto size = Read<std::uint32_t>(input, 28) & 0xffffffU;
        const auto offset = Read<std::uint32_t>(input, 0);
        if (registration == registrations.end() ||
            !Covers(registration->second.region, address, size)) {
            return StatusCode::BUFFER_NOT_REGISTERED;
        }
        if (size > std::numeric_limits<std::size_t>::max() - offset) {
            return StatusCode::INVALID_ARGUMENT;
        }
        auto* bytes = reinterpret_cast<std::byte*>(static_cast<std::uintptr_t>(address));
        if (op == Command::Load) {
            auto it = values.find(key);
            if (it == values.end()) { return StatusCode::ENTRY_KEY_NOT_FOUND; }
            return it->second.Transfer(false, offset, bytes, size);
        }
        try {
            return values[key].Transfer(true, offset, bytes, size);
        } catch (const std::bad_alloc&) {
            auto it = values.find(key);
            if (it != values.end() && !it->second.length) { values.erase(it); }
            return StatusCode::RESOURCE_BUSY;
        }
    }

    static void ReplyTo(const SGEBuffer& slot, WriteRsp& response, StatusCode status)
    {
        auto raw = static_cast<std::uint32_t>(status) & 0x7fffU;
        Write(Reply(response), 12, (raw << 17) | Cid(slot));
        PublishReply(response);
    }

    // Emulate the disk side of the exchange. The host scanner decodes the resulting CQE.
    void Execute(NodeId node, const SGEBuffer& slot, WriteRsp& response)
    {
        std::lock_guard<std::mutex> io(memory);
        const auto op = Op(slot.meta);
        const auto n = Read<std::uint16_t>(response.meta, kCount);
        if (!n || n > Limit(op, kMtu) || !Cid(slot) || SendBytes(slot) != SqeSize(slot) ||
            Read<std::uint64_t>(slot.payload, 12) !=
                reinterpret_cast<std::uintptr_t>(Reply(response)) ||
            Read<std::uint32_t>(slot.payload, 20) != kReplyKey) {
            return Complete(response, StatusCode::INVALID_ARGUMENT);
        }
        if (op == Command::KeepAlive) { return ReplyTo(slot, response, StatusCode::OK); }
        const auto stride = Data(op) ? kv::kBatchEntrySizeBytes : kv::kKeyEntrySizeBytes;
        if (SqeSize(slot) != kv::kSqeHeaderBytes + n * stride ||
            Read<std::uint32_t>(slot.payload, 40) != (n | (op == Command::Exist ? 1U << 16 : 0))) {
            return Complete(response, StatusCode::INVALID_ARGUMENT);
        }
        const auto ns = Read<KvnsId>(slot.payload, 4);
        const auto* input = slot.payload + kv::kSqeHeaderBytes;
        auto* results = Reply(response) + kv::kCqeHeaderBytes;
        StatusCode status = StatusCode::OK;
        std::uint32_t hits = 0;
        std::array<StatusCode, kv::kMaxBatchNumber> codes;
        bool local = false;
        for (std::size_t i = 0; i < n; ++i, input += stride) {
            const Key key{node, ns, Read<ResolvedKey>(input, Data(op) ? 4 : 0)};
            if (op == Command::Exist) {
                if (values.count(key)) {
                    results[i / 8] |= Bit(i);
                    ++hits;
                } else {
                    status = StatusCode::CQE_CHECK_RESULT_BUFFER;
                }
            } else if (op == Command::Delete) {
                values.erase(key);
            } else if (Data(op)) {
                codes[i] = Transfer(op, key, input);
                if (codes[i] == StatusCode::ENTRY_KEY_NOT_FOUND) {
                    status = StatusCode::CQE_CHECK_RESULT_BUFFER;
                    results[i / 2] |= static_cast<std::byte>(3U << (4 * (i % 2)));
                } else if (codes[i] != StatusCode::OK) {
                    local = true;
                }
            } else {
                return Complete(response, StatusCode::UNSUPPORTED);
            }
        }
        if (local) {
            // SDK-only errors such as BUFFER_NOT_REGISTERED have no disk result nibble.
            std::memset(response.payload, 0, sizeof(response.payload));
            for (std::size_t i = 0; i < n; ++i) { SetEntry(response, i, codes[i]); }
            return Complete(response, StatusCode::OK);
        }
        Write(Reply(response), 0, hits);
        ReplyTo(slot, response, status);
    }

    void FlushStalls()
    {
        auto first = std::remove_if(stalled.begin(), stalled.end(), [&](const Stalled& s) {
            if (running && !Broken(s.path)) { return false; }
            Complete(*s.response, running ? StatusCode::CONNECTION_ERROR : StatusCode::CANCELED);
            return true;
        });
        stalled.erase(first, stalled.end());
        needFlush = false;
    }

    void Process(const SGEBuffer& slot, WriteRsp& response, bool invalid,
                 std::unique_lock<std::mutex>& lock)
    {
        const auto path = Path(slot.meta);
        const bool probe = Op(slot.meta) == Command::KeepAlive;
        ++stats.commands;
        stats.ios += Read<std::uint16_t>(response.meta, kCount);
        if (probe) { ++stats.keepAlives; }
        if (slot.meta[kSignal] != std::byte{}) { ++stats.signaled; }
        StatusCode result;
        try {
            if (!running) {
                result = StatusCode::CANCELED;
            } else if (invalid) {
                result = StatusCode::INVALID_ARGUMENT;
            } else if (Broken(path)) {
                result = StatusCode::CONNECTION_ERROR;
            } else if (slot.meta[kEncoded] == kRejected) {
                result = Read<StatusCode>(response.payload, 0);
            } else if (!probe && busyCommands) {
                --busyCommands;
                return ReplyTo(slot, response, StatusCode::CQE_RESOURCE_BUSY);
            } else if (!probe && stallNext) {
                stallNext = false;
                stalled.push_back({path, &response});
                return;
            } else if (!probe && failNext) {
                failNext = false;
                result = StatusCode::IO_ERROR;
            } else {
                const auto node = paths.at(path.connId).node;
                lock.unlock();
                Execute(node, slot, response);
                lock.lock();
                return;
            }
        } catch (const std::bad_alloc&) {
            result = StatusCode::RESOURCE_BUSY;
        } catch (...) {
            result = StatusCode::INTERNAL_ERROR;
        }
        if (!lock.owns_lock()) { lock.lock(); }
        // No further access to this response after readiness becomes visible.
        Complete(response, result);
    }

    void Run(std::size_t core, std::int32_t numa)
    {
        std::unique_lock<std::mutex> lock(mutex);
        auto& sender = senders[core];
        sender.affinity = BindNuma(numa, core);
        ++ready;
        work.notify_all();
        for (;;) {
            work.wait(lock, [&] { return sender.queued || !running || needFlush; });
            if (needFlush || !running) { FlushStalls(); }
            if (!sender.queued) {
                if (!running) { return; }
                continue;
            }
            const auto item = sender.queue[sender.front];
            sender.front = (sender.front + 1) % sender.queue.size();
            --sender.queued;
            const auto& group = item.group;
            const auto image = Sending(*layout, group.Id());
            const auto wr = Receiving(*layout, group.ResponseGroupId());
            ++stats.groups;
            if (latency.count() && running) {
                // A different sender may already have flushed stalled slots
                // by the time we wake. A failed path still cancels its delay.
                work.wait_for(lock, std::chrono::milliseconds{latency}, [&] {
                    return !running || needFlush ||
                           std::any_of(
                               image.slots, image.slots + group.SlotCount(),
                               [&](const SGEBuffer& slot) { return Broken(Path(slot.meta)); });
                });
                if (needFlush) { FlushStalls(); }
            }
            for (std::size_t i = 0; i < group.SlotCount(); ++i) {
                Process(image.slots[i], wr.slots[i], item.invalidAddress, lock);
            }
            // The send image can be reused even if stalled responses still own
            // WR slots. No reference to the send image survives this release.
            Advance(layout->rings[group.Worker()].host->head, group.Id());
        }
    }
};

FakeProvider::FakeProvider() : impl_(std::make_unique<FakeProviderImpl>()) {}

FakeProvider::~FakeProvider()
{
    Shutdown();
    for (const auto& item : impl_->allocations) {
        ::operator delete(item.first, std::align_val_t{kAlignment});
    }
}

StatusCode FakeProvider::AcquireCommandResources(PathId path, const SlotKey&, const SubBatch& batch,
                                                 CommandResources& keys)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->Broken(path)) { return StatusCode::CONNECTION_ERROR; }
    auto& connection = impl_->paths.at(path.connId);
    if (connection.node != batch.request.node) { return StatusCode::INVALID_ARGUMENT; }
    auto& cid = connection.cids[path.qpId];
    if (++cid == 0) { ++cid; }
    keys.token = cid;
    keys.replyRkey = kReplyKey;
    keys.allowZeroKeys = true;
    for (std::size_t i = 0; i < keys.dataRkeys.size; ++i) {
        const auto handle = batch.io.data[i]->buffer.handle;
        keys.dataRkeys.data[i] = handle <= UINT32_MAX ? static_cast<std::uint32_t>(handle) : 0;
    }
    return StatusCode::OK;
}

Status FakeProvider::Init(const IoLimits& limits, const ConnectionOptions& options,
                          const BufferLayout& layout)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> life(f.lifecycle);
    std::unique_lock<std::mutex> lock(f.mutex);
    if (f.running) { return {StatusCode::RESOURCE_BUSY, {}}; }
    const auto mirror = f.allocations.find(layout.mirrorAddr.hostAddr);
    const auto share = f.allocations.find(layout.shareAddr.hostAddr);
    if (!options.dataQps || options.dataQps > (options.adminQp ? 255U : 256U) ||
        !options.maxInflightIo || !limits.sendCores || !limits.workersPerCore ||
        layout.rings.empty() || layout.rings.size() / limits.sendCores != limits.workersPerCore ||
        layout.rings.size() % limits.sendCores || layout.groupCount / 2 < layout.rings.size() ||
        layout.rings.size() > kSharePrefix / sizeof(RingProgress) ||
        layout.responseOffset != kSharePrefix || layout.sgesPerGroup != limits.sgesPerGroup ||
        layout.sgesPerGroup < kMinSlotsPerGroup || layout.sgesPerGroup > kSlotsPerGroup ||
        layout.mirrorAddr.hostAddr != layout.mirrorAddr.deviceAddr ||
        layout.shareAddr.hostAddr != layout.shareAddr.deviceAddr ||
        layout.wrGroupCount != kResponseRatio * layout.groupCount ||
        mirror == f.allocations.end() || mirror->second.type != MemType::Mirror ||
        layout.groupCount > mirror->second.bytes / SGEGroup::Bytes(layout.sgesPerGroup) ||
        share == f.allocations.end() || share->second.type != MemType::Share ||
        share->second.bytes < kSharePrefix ||
        layout.wrGroupCount >
            (share->second.bytes - kSharePrefix) / WRGroup::Bytes(layout.sgesPerGroup)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid fake backend configuration");
    }
    auto* first = static_cast<RingProgress*>(layout.shareAddr.hostAddr);
    for (std::size_t i = 0; i < layout.rings.size(); ++i) {
        const auto& ring = layout.rings[i];
        if (ring.worker != i || ring.host != first + i || ring.device != ring.host) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
    }
    f.dataQps = options.dataQps;
    f.admin = options.adminQp;
    f.stats = {};
    f.workersPerCore = limits.workersPerCore;
    f.ready = 0;
    f.running = true;
    Status status = Status::OK();
    try {
        f.layout.emplace(layout);
        f.senders.resize(limits.sendCores);
        for (std::size_t i = 0; i < limits.sendCores; ++i) {
            auto& sender = f.senders[i];
            std::size_t capacity = 0;
            for (WorkerId w = i * limits.workersPerCore; w < (i + 1) * limits.workersPerCore; ++w) {
                capacity += 1 + (layout.groupCount - w - 1) / layout.rings.size();
            }
            sender.queue.resize(capacity);
            sender.thread = std::thread(&FakeProviderImpl::Run, &f, i, limits.numaNode);
        }
        f.work.wait(lock, [&] { return f.ready == limits.sendCores; });
        for (const auto& sender : f.senders) {
            if (!sender.affinity.ok()) { status = sender.affinity; }
        }
    } catch (...) {
        status = {StatusCode::RESOURCE_BUSY, {}};
    }
    if (!status.ok()) {
        f.running = false;
        lock.unlock();
        f.work.notify_all();
        for (auto& sender : f.senders) {
            if (sender.thread.joinable()) { sender.thread.join(); }
        }
        lock.lock();
        f.senders.clear();
        f.layout.reset();
    }
    return status;
}

Status FakeProvider::Shutdown()
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> life(f.lifecycle);
    {
        std::lock_guard<std::mutex> lock(f.mutex);
        if (!f.running) { return Status::OK(); }
        f.running = false;
    }
    f.work.notify_all();
    f.eventReady.notify_all();
    for (auto& sender : f.senders) { sender.thread.join(); }
    std::lock_guard<std::mutex> lock(f.mutex);
    f.paths.clear();
    f.values.clear();
    f.registrations.clear();
    f.events.clear();
    f.senders.clear();
    f.layout.reset();
    return Status::OK();
}

Status FakeProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& out)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    if (!f.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (f.failConnections) {
        --f.failConnections;
        return {StatusCode::CONNECTION_ERROR, {}};
    }
    if (f.paths.count(spec.id)) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    const bool admin = spec.target == Target::M900 && f.admin;
    try {
        NegotiatedPath negotiated{};
        negotiated.mtuBytes = kMtu;
        for (auto command : {Command::Exist, Command::Load, Command::Store, Command::Delete,
                             Command::GetCustomInfo, Command::KeepAlive}) {
            negotiated.maxIo.emplace(command, Limit(command, kMtu));
        }
        negotiated.qpCount = f.dataQps + admin;
        f.paths.emplace(spec.id, PathState{spec.node, std::vector<bool>(negotiated.qpCount),
                                           std::vector<std::uint16_t>(negotiated.qpCount)});
        out = std::move(negotiated);
        ++f.stats.connectionsCreated;
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    return Status::OK();
}

Status FakeProvider::DeleteConnection(ConnectionId id)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    if (!f.paths.erase(id)) { return {StatusCode::NOT_FOUND, {}}; }
    auto removed = std::remove_if(f.events.begin(), f.events.end(),
                                  [id](const QpEvent& ev) { return ev.path.connId == id; });
    f.events.erase(removed, f.events.end());
    ++f.stats.connectionsDeleted;
    f.FlushStalls();
    return Status::OK();
}

Status FakeProvider::WaitQPEvent(QpEvent& event)
{
    auto& f = *impl_;
    std::unique_lock<std::mutex> lock(f.mutex);
    f.eventReady.wait_for(lock, 100ms, [&] { return !f.running || !f.events.empty(); });
    if (!f.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    if (f.events.empty()) { return {StatusCode::TIMEOUT, {}}; }
    event = f.events.front();
    f.events.pop_front();
    return Status::OK();
}

Status FakeProvider::RequestQPError(PathId path)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->SetError(path, false);
}

Status FakeProvider::Malloc(std::size_t bytes, MemType type, MemAddr& out)
{
    if (!bytes) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    void* data = ::operator new(bytes, std::align_val_t{kAlignment}, std::nothrow);
    if (!data) { return {StatusCode::RESOURCE_BUSY, {}}; }
    try {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->allocations.emplace(data, AllocationInfo{type, bytes});
    } catch (const std::bad_alloc&) {
        ::operator delete(data, std::align_val_t{kAlignment});
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    out = {data, data};
    return Status::OK();
}

Status FakeProvider::Free(MemType type, MemAddr& region)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    const auto it = f.allocations.find(region.hostAddr);
    if (it == f.allocations.end() || it->second.type != type ||
        region.hostAddr != region.deviceAddr) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (f.layout && (f.layout->mirrorAddr.hostAddr == region.hostAddr ||
                     f.layout->shareAddr.hostAddr == region.hostAddr)) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    f.allocations.erase(it);
    ::operator delete(region.hostAddr, std::align_val_t{kAlignment});
    region = {};
    return Status::OK();
}

Status FakeProvider::RegisterRegions(Range<const MemoryRegion> in,
                                     std::vector<RegisteredMemory>& out)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    if (!f.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    std::lock_guard<std::mutex> io(f.memory);
    if (in.size && !in.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    for (std::size_t i = 0; i < in.size; ++i) {
        const auto& region = in.data[i];
        if (region.memoryType != kv::MemoryType::HOST &&
            region.memoryType != kv::MemoryType::HOST_PINNED) {
            return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
        }
        if (!region.addr || !region.size ||
            region.addr > std::numeric_limits<std::uintptr_t>::max() - (region.size - 1)) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
    }
    std::vector<RegisteredMemory> added;
    try {
        added.reserve(in.size);
        for (std::size_t i = 0; i < in.size; ++i) {
            const auto id = nextRegistration.fetch_add(1, std::memory_order_relaxed);
            if (!id || id > UINT32_MAX) {
                for (const auto& registration : added) {
                    f.registrations.erase(registration.handle);
                }
                return {StatusCode::RESOURCE_BUSY, {}};
            }
            added.push_back({in.data[i], id, static_cast<std::uint32_t>(id)});
            f.registrations.emplace(id, added.back());
        }
    } catch (const std::bad_alloc&) {
        for (const auto& registration : added) { f.registrations.erase(registration.handle); }
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    out = std::move(added);
    return Status::OK();
}

Status FakeProvider::UnregisterRegions(Range<const RegisteredMemory> registered)
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    if (!f.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    std::lock_guard<std::mutex> io(f.memory);
    if (registered.size && !registered.data) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    for (std::size_t i = 0; i < registered.size; ++i) {
        const auto& record = registered.data[i];
        const auto it = f.registrations.find(record.handle);
        if (it == f.registrations.end() || it->second.tokenId != record.tokenId) {
            return {StatusCode::BUFFER_NOT_REGISTERED, {}};
        }
    }
    for (std::size_t i = 0; i < registered.size; ++i) {
        f.registrations.erase(registered.data[i].handle);
    }
    return Status::OK();
}

Status FakeProvider::AsyncSend(const SealedGroup& group, const MemAddr& mirror,
                               const MemAddr& share) noexcept
{
    auto& f = *impl_;
    std::lock_guard<std::mutex> lock(f.mutex);
    if (!f.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    const auto& layout = *f.layout;
    if (!group.SlotCount() || group.Id() >= layout.groupCount ||
        group.ResponseGroupId() >= layout.wrGroupCount ||
        group.Worker() != group.Id() % layout.rings.size() ||
        group.SlotCount() > layout.sgesPerGroup) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    auto& sender = f.senders[group.Worker() / f.workersPerCore];
    if (sender.queued == sender.queue.size()) { return {StatusCode::RESOURCE_BUSY, {}}; }
    const bool invalid = mirror.hostAddr != layout.mirrorAddr.hostAddr ||
                         share.hostAddr != layout.shareAddr.hostAddr ||
                         mirror.deviceAddr != layout.mirrorAddr.deviceAddr ||
                         share.deviceAddr != layout.shareAddr.deviceAddr;
    // Even a rejected address pair must produce one terminal result per slot.
    // Queue it in FIFO order so the head cannot advance past an earlier group.
    sender.queue[(sender.front + sender.queued) % sender.queue.size()] = {group, invalid};
    ++sender.queued;
    f.work.notify_all();
    return invalid ? Status{StatusCode::INVALID_ARGUMENT, {}} : Status::OK();
}

void FakeProvider::FailNextConnections(std::size_t count)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->failConnections = count;
}

void FakeProvider::StallNextCommand()
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stallNext = true;
}

void FakeProvider::FailNextCommand()
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->failNext = true;
}

void FakeProvider::BusyNextCommands(std::size_t count)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->busyCommands = count;
}

void FakeProvider::SetLatency(std::chrono::milliseconds latency)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->latency = std::max(latency, 0ms);
}

Status FakeProvider::InjectQPError(PathId path)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->SetError(path, true);
}

FakeStats FakeProvider::Stats() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

}  // namespace kvclient
