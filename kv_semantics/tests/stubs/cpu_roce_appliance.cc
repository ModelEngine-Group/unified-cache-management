// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "cpu_roce_appliance.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <endian.h>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include "../test_check.h"
#include "provider/cpu_roce/device.h"
#include "provider/cpu_roce/roce_tcp_channel.h"

namespace kvclient::cpu_roce {
namespace {

using Fault = CpuRoceAppliance::Fault;
using Peer = CpuRoceAppliance::Impl;
using roce::TcpChannel;
using Key = std::pair<std::uint32_t, BinaryKey>;

// OpenDevice has no peer argument. Bind it to this executable's one live fixture.
std::atomic<Peer*> active{nullptr};
constexpr unsigned kDeadlineMs = 5000;
constexpr unsigned kStore = 0x45, kLoad = 0x46, kDelete = 0x08, kExist = 0x0c, kProbe = 0xf4;

roce::Message ReadFrame(const TcpChannel& socket, std::uint8_t command)
{
    std::string error;
    std::array<std::uint8_t, roce::kWireMaxFrameBytes> bytes{};
    constexpr auto header = roce::kWireHeaderBytes;
    REQUIRE(socket.RecvAll(bytes.data(), header, kDeadlineMs, error).ok());
    std::uint32_t size;
    REQUIRE(roce::PeekBodyLength(bytes.data(), header, size));
    REQUIRE(size <= bytes.size() - header);
    if (size) { REQUIRE(socket.RecvAll(bytes.data() + header, size, kDeadlineMs, error).ok()); }
    roce::Message message;
    REQUIRE(roce::DecodeMessage(bytes.data(), header + size, message, error).ok());
    REQUIRE(message.cmd == command);
    return message;
}

void SetIdentity(roce::QpInfo& info, std::uint8_t host)
{
    info.mtu = 5;
    info.gid[10] = info.gid[11] = 0xff;
    info.gid[12] = 127;
    info.gid[15] = host;
}

bool Handshake(const TcpChannel& socket, bool mismatchedKey, std::uint16_t ioqDepth)
{
    std::string error;
    std::vector<std::uint8_t> frame;
    auto request = ReadFrame(socket, roce::kWireCmdCapability);
    REQUIRE(!request.capabilityReply && request.requestMajorVersion == 1);
    roce::Capabilities caps;
    caps.keyLength = mismatchedKey ? 16 : kv::kCacheKeySizeBytes;
    caps.queueNum = 8;
    caps.adminqDepth = 128;
    caps.ioqDepth = ioqDepth;
    caps.ioqKeyBatch = 256;
    caps.totalKeyBatch = 2048;
    caps.storeKeyBatch = caps.retrieveKeyBatch = 16;
    caps.deleteKeyBatch = caps.existKeyBatch = 16;
    REQUIRE(roce::EncodeCapabilityReply(caps, frame).ok());
    if (mismatchedKey) {
        // Exercise the extended capability table with an incompatible key length.
        frame[47] = 36;
        const auto crc = roce::Crc32c(frame.data() + 4, frame.size() - 4);
        for (int i = 0; i < 4; ++i) { frame[i] = crc >> (24 - 8 * i); }
    }
    REQUIRE(socket.SendAll(frame.data(), frame.size(), kDeadlineMs, error).ok());

    if (mismatchedKey) {
        // A key-size mismatch must close this session before sending any QP request.
        std::uint8_t byte;
        REQUIRE(socket.RecvAll(&byte, 1, kDeadlineMs, error).code == StatusCode::CONNECTION_ERROR);
        return false;
    }
    auto local = ReadFrame(socket, roce::kWireCmdConnectRequest).qp;
    REQUIRE(local.totalQpNum && local.totalQpNum <= caps.queueNum);
    REQUIRE(local.gid[15] == 1 && local.startPsn <= 0xffffff);
    roce::QpInfo remote;
    SetIdentity(remote, 2);
    if (local.totalQpNum > 2) { remote.mtu = 0; }  // Unspecified. Use the local MTU.
    remote.startPsn = 0x38271;
    remote.totalQpNum = std::min<unsigned>(local.totalQpNum, 2);
    for (unsigned i = 0; i < remote.totalQpNum; ++i) {
        REQUIRE(local.qpn[i] && local.qpn[i] < 0x1000);
        remote.qpn[i] = 0x1000 + local.qpn[i];
    }
    REQUIRE(roce::EncodeConnectRequest(roce::kWireCmdConnectResponse, remote, frame).ok());
    REQUIRE(socket.SendAll(frame.data(), frame.size(), kDeadlineMs, error).ok());
    ReadFrame(socket, roce::kWireCmdConnectDone);
    return true;
}

// Read even unaligned SQE fields independently of the provider's codec.
std::uint32_t Word(const std::byte* data)
{
    std::uint32_t word;
    std::memcpy(&word, data, sizeof(word));
    return le32toh(word);
}

std::uint64_t Address(const std::byte* data)
{
    return Word(data) | (std::uint64_t{Word(data + 4)} << 32);
}

}  // namespace

struct CpuRoceAppliance::Impl {
    explicit Impl(CpuRoceAppliance& fixture) : owner(fixture) {}

    CpuRoceAppliance& owner;
    std::atomic<bool> stop{false};
    std::thread listener;
    TcpChannel server;
    std::uint16_t port{};
    std::mutex mutex;
    std::map<Key, std::vector<std::byte>> objects;
    std::map<std::uint32_t, std::pair<unsigned, MemoryRegion>> regions;
    std::uint32_t nextKey{0xaabbee40};
    std::atomic<unsigned> nextQueue{1}, nextDomain{1};
    struct Pending {
        unsigned domain, qpn;
        Packet packet;
    };
    std::optional<Pending> held;
    std::array<std::byte, kMaxRequest> heldBytes{};

    void Listen(std::uint16_t ioqDepth)
    {
        std::string error;
        REQUIRE(TcpChannel::Listen("127.0.0.1", 0, 8, server, error, &port).ok());
        REQUIRE(server.Valid() && port != 0);
        listener = std::thread([this, ioqDepth] {
            std::vector<TcpChannel> sessions;
            std::string error;
            while (!stop.load()) {
                TcpChannel socket;
                const auto status = TcpChannel::Accept(server, 25, socket, error);
                if (status.code == StatusCode::TIMEOUT) { continue; }
                REQUIRE(status.ok());
                const bool done =
                    Handshake(socket, owner.mismatchedKeyOnce.exchange(false), ioqDepth);
                sessions.emplace_back(std::move(socket));
                if (done) { ++owner.handshakes; }
            }
        });
    }

    std::byte* Resolve(unsigned domain, std::uint32_t rkey, std::uint64_t address,
                       std::size_t length)
    {
        const auto it = regions.find(rkey);
        REQUIRE(it != regions.end() && it->second.first == domain);
        const auto& mr = it->second.second;
        REQUIRE(address >= mr.addr && length && length <= mr.size);
        REQUIRE(address - mr.addr <= mr.size - length);
        return reinterpret_cast<std::byte*>(address);
    }

    unsigned Transfer(unsigned domain, const Key& key, const std::byte* entry, bool store)
    {
        const auto offset = Word(entry);
        const auto length = Word(entry + 28) & 0xffffff;
        const auto rkey = (Word(entry + 32) << 8) | (Word(entry + 28) >> 24);
        REQUIRE(entry[35] == std::byte{0x40});
        auto* data = Resolve(domain, rkey, Address(entry + 20), length);
        REQUIRE(offset <= (1U << 20) && length <= (1U << 20) - offset);
        const auto end = offset + length;
        if (store) {
            auto& value = objects[key];
            if (value.size() < end) { value.resize(end); }
            std::memcpy(value.data() + offset, data, length);
            return 0;
        }
        const auto it = objects.find(key);
        if (it == objects.end()) { return 3; }
        if (end > it->second.size()) { return 4; }
        std::memcpy(data, it->second.data() + offset, length);
        return 0;
    }

    void Execute(unsigned domain, const Packet& packet, bool busy)
    {
        const auto* bytes = packet.bytes;
        REQUIRE(packet.size >= 64 && packet.size <= kMaxRequest);
        const auto op = Word(bytes) & 0xff;
        const auto cid = Word(bytes) >> 16;
        const bool data = op == kStore || op == kLoad;
        REQUIRE(data || op == kDelete || op == kExist || op == kProbe);
        REQUIRE(cid && (Word(bytes) & 0xff00) == (op == kProbe ? 0x2000U : 0x6000U));
        const auto count = Word(bytes + 40) & 0xffff;
        const auto stride = data ? 36U : 16U;
        REQUIRE((count == 0) == (op == kProbe));
        REQUIRE(count <= 16 && packet.size == 64 + stride * count);
        REQUIRE(Word(bytes + 32) == count * stride);
        REQUIRE(Word(bytes + 36) == (op == kProbe ? 0U : 0x01000000U));
        REQUIRE(Word(bytes + 40) >> 16 == unsigned(op == kExist));
        if (op == kProbe) { ++owner.probes; }
        if (count > owner.largestBatch) { owner.largestBatch = count; }

        const auto address = Address(bytes + 12);
        REQUIRE(address && address % 4 == 0);
        const auto size = data ? (count + 1) / 2 : (count + 7) / 8;
        auto* reply = Resolve(domain, Word(bytes + 20), address, 16 + size);
        auto* marker = reinterpret_cast<std::uint32_t*>(reply + 12);
        REQUIRE(__atomic_load_n(marker, __ATOMIC_ACQUIRE) == 0);
        std::array<std::byte, 8> result{};
        unsigned hits = 0;
        unsigned status = busy ? 0x731 : 0;
        for (unsigned i = 0; i < count && !busy; ++i) {
            const auto* entry = bytes + 64 + i * stride;
            Key key{Word(bytes + 4), {}};
            std::memcpy(key.second.data(), entry + (data ? 4 : 0), key.second.size());
            REQUIRE(key.second != BinaryKey{});
            if (data) {
                const auto code = Transfer(domain, key, entry, op == kStore);
                if (code) { status = 0x732; }
                result[i / 2] |= static_cast<std::byte>(code << (4 * (i % 2)));
            } else if (op == kExist) {
                if (objects.count(key)) {
                    result[i / 8] |= static_cast<std::byte>(1U << (i % 8));
                    ++hits;
                } else {
                    status = 0x732;
                }
            } else {
                objects.erase(key);
            }
        }

        // Emulate one remote WRITE. Publish the status and non-zero CID only after the
        // payload is visible. A successful command need not carry any result buffer.
        const std::uint32_t header[3] = {htole32(hits), 0, 0};
        std::memcpy(reply, header, sizeof(header));
        if (status == 0x732) { std::memcpy(reply + 16, result.data(), size); }
        __atomic_store_n(marker, htole32((status << 17) | cid), __ATOMIC_RELEASE);
        ++owner.replies;
    }
};

namespace {

struct LoopRegion final : Region {
    explicit LoopRegion(Peer& p) : peer(p) {}
    ~LoopRegion() override { Deregister(); }

    bool Deregister() noexcept override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        if (rkey) {
            if (peer.owner.failDeregisterOnce.exchange(false)) { return false; }
            REQUIRE(peer.regions.erase(rkey) == 1);
            --peer.owner.liveRegions;
            rkey = 0;
        }
        return true;
    }

    Peer& peer;
};

struct LoopQueue final : Queue {
    LoopQueue(Peer& p, unsigned pd) : peer(p), domain(pd), number(peer.nextQueue++)
    {
        ++peer.owner.liveQueues;
    }
    ~LoopQueue() override { Close(); }

    std::uint32_t Number() const noexcept override { return number; }

    Status Connect(const roce::QpInfo& local, const roce::QpInfo& remote,
                   std::size_t index) override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        REQUIRE(!connected && !closed);
        REQUIRE(index < local.totalQpNum && index < remote.totalQpNum);
        REQUIRE(local.qpn[index] == number && remote.qpn[index] == number + 0x1000);
        REQUIRE(remote.gid[15] == 2 && remote.startPsn == 0x38271);
        connected = true;
        return Status::OK();
    }

    int Post(const Packet* packets, std::size_t count) noexcept override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        REQUIRE(connected && !closed && packets && count && count <= kSqDepth);
        if (draining) { return 0; }
        auto& stats = peer.owner;
        ++stats.posts;
        if (count > stats.largestPost) { stats.largestPost = static_cast<unsigned>(count); }
        bool failChain = false;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& packet = packets[i];
            const auto cid = Word(packet.bytes) >> 16;
            if (lastCid == UINT16_MAX && cid == 1) { ++stats.cidWraps; }
            lastCid = cid;
            const auto fault = failChain ? Fault::FailedChain : stats.next.exchange(Fault::None);
            stats.lastSendBytes = static_cast<unsigned>(packet.size);
            ++stats.commands;
            if (fault == Fault::RejectPost) { return static_cast<int>(i); }
            if (fault == Fault::FailedCompletion || fault == Fault::FlushCompletion ||
                fault == Fault::FailedChain) {
                const auto type = fault == Fault::FailedCompletion ? Completion::Type::Error
                                                                   : Completion::Type::Flush;
                completions.push_back({type, packet.sequence});
                failChain = type == Completion::Type::Flush;
                continue;
            }
            if (packet.signaled) {
                completions.push_back({Completion::Type::Sent, packet.sequence});
            }
            if (fault == Fault::HoldReply) {
                REQUIRE(!peer.held);
                peer.held = Peer::Pending{domain, number, packet};
                std::memcpy(peer.heldBytes.data(), packet.bytes, packet.size);
                peer.held->packet.bytes = peer.heldBytes.data();
            } else if (fault != Fault::Stall) {
                peer.Execute(domain, packet, fault == Fault::Busy);
                if (fault == Fault::RejectTail) {
                    REQUIRE(i + 1 < count);
                    return static_cast<int>(i + 1);
                }
            }
        }
        while (stats.holdPostReturn) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        return static_cast<int>(count);
    }

    std::uint32_t DeviceEvent() const noexcept override { return event; }

    bool BeginDrain() noexcept override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        if (!connected || closed) { return false; }
        if (draining) { return true; }
        draining = true;
        if (peer.held && peer.held->qpn == number) { peer.held.reset(); }
        ++peer.owner.failedQueues;
        return true;
    }

    int Poll(Completion* out, std::size_t capacity) noexcept override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        if (closed) { return -1; }
        if (!draining &&
            (event = peer.owner.nextEvent.exchange(kNoDeviceEvent)) != kNoDeviceEvent) {
            return -1;
        }
        if (!draining && peer.owner.holdSendCompletions && !completions.empty() &&
            completions.front().type == Completion::Type::Sent) {
            return 0;
        }
        auto count = std::min(capacity, completions.size());
        unsigned errors = 0;
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = completions.front();
            completions.pop_front();
            if (out[i].type == Completion::Type::Sent) { ++peer.owner.sentCompletions; }
            if (out[i].type == Completion::Type::Error || out[i].type == Completion::Type::Flush) {
                ++errors;
            }
        }
        if (errors) {
            ++peer.owner.errorPolls;
            peer.owner.errorCompletions += errors;
        }
        // Simulate CQ drain after all CQEs, independently delaying it past the flushes.
        if (draining && !drained && count < capacity && !peer.owner.holdDrain) {
            out[count++] = {Completion::Type::Drained, 0};
            drained = true;
            ++peer.owner.drainSignals;
        }
        return static_cast<int>(count);
    }

    bool Close() noexcept override
    {
        std::lock_guard<std::mutex> guard(peer.mutex);
        if (closed) { return true; }
        closed = true;
        if (peer.held && peer.held->qpn == number) { peer.held.reset(); }
        if (draining) { --peer.owner.failedQueues; }
        --peer.owner.liveQueues;
        return true;
    }

    Peer& peer;
    const unsigned domain;
    const unsigned number;
    unsigned lastCid{};
    std::uint32_t event{kNoDeviceEvent};
    bool connected{}, draining{}, drained{}, closed{};
    std::deque<Completion> completions;
};

struct LoopDevice final : Device {
    explicit LoopDevice(Peer& p) : peer(p), domain(peer.nextDomain++) {}
    bool ReleaseSendBuffers() noexcept override
    {
        return !peer.owner.failSendReleaseOnce.exchange(false);
    }
    void Describe(roce::QpInfo& local) const noexcept override { SetIdentity(local, 1); }
    Status Register(const MemoryRegion& mr, std::unique_ptr<Region>& out) override
    {
        REQUIRE(mr.addr && mr.size &&
                (mr.memoryType == kv::MemoryType::HOST ||
                 mr.memoryType == kv::MemoryType::HOST_PINNED ||
                 mr.memoryType == kv::MemoryType::DEVICE));
        auto region = std::make_unique<LoopRegion>(peer);
        {
            std::lock_guard<std::mutex> guard(peer.mutex);
            region->rkey = peer.nextKey++;
            REQUIRE(peer.regions.emplace(region->rkey, std::make_pair(domain, mr)).second);
            ++peer.owner.liveRegions;
        }
        out = std::move(region);
        return Status::OK();
    }
    Status CreateQueue(std::unique_ptr<Queue>& queue) override
    {
        queue = std::make_unique<LoopQueue>(peer, domain);
        return Status::OK();
    }

    Peer& peer;
    const unsigned domain;
};

}  // namespace

Status OpenDevice(const SourceEndpoint& source, const ConnectionOptions&,
                  std::shared_ptr<Device>& out)
{
    REQUIRE(source.endpoint.ip == "127.0.0.1" && source.endpoint.hcaPort == 1);
    REQUIRE(source.gidIndex == 0 && source.role == SourceRole::Primary);
    auto* peer = active.load();
    REQUIRE(peer);
    out = std::make_shared<LoopDevice>(*peer);
    return Status::OK();
}

CpuRoceAppliance::CpuRoceAppliance(std::uint16_t ioqDepth) : impl_(std::make_unique<Impl>(*this))
{
    impl_->Listen(ioqDepth);
    REQUIRE(!active.exchange(impl_.get()));
}

CpuRoceAppliance::~CpuRoceAppliance()
{
    REQUIRE(active.exchange(nullptr) == impl_.get());
    impl_->stop = true;
    impl_->listener.join();
    REQUIRE(!liveQueues && !liveRegions && !impl_->held);
}

std::uint16_t CpuRoceAppliance::Port() const { return impl_->port; }

void CpuRoceAppliance::ReleaseReply()
{
    std::lock_guard<std::mutex> guard(impl_->mutex);
    REQUIRE(impl_->held);
    impl_->Execute(impl_->held->domain, impl_->held->packet, false);
    impl_->held.reset();
}

}  // namespace kvclient::cpu_roce
