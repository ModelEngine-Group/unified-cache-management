// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bitset>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include "device.h"
#include "host_memory_backend.h"
#include "kvclient/cpu_roce_provider.h"
#include "kvclient/memory_backend.h"
#include "kvclient/wire.h"
#include "roce_tcp_channel.h"

namespace kvclient {

struct CpuRoceProviderImpl {
    struct Port {
        SourceEndpoint source;
        std::shared_ptr<cpu_roce::Device> device;
        std::unique_ptr<cpu_roce::Region> replies;
    };
    struct Registration {
        RegisteredMemory record;
        std::vector<std::unique_ptr<cpu_roce::Region>> regions;
        bool retiring{};
    };
    // One entry per physical response slot, indexed by WRGroup and slot number.
    // A slot can outlive its SQ entry and is never polled by the CQ thread.
    struct Response {
        std::uint16_t token{};  // Set by the Worker before Seal, independent of the send image.
        bool submitted{};       // Protected by Connection::lock after Seal.
        std::uint8_t sq{};
        static_assert(cpu_roce::kSqDepth <= 256);
        std::vector<std::shared_ptr<Registration>> pinned;
    };
    struct Path {
        enum class State { Active, Faulted, Requested, Draining, Drained, Closing, Closed };
        std::unique_ptr<cpu_roce::Queue> queue;
        std::uint64_t posted{};
        std::uint64_t retired{};
        std::size_t unsignaled{};
        std::uint16_t nextToken{};  // Only the owning Worker allocates tokens on the QP.
        State state{State::Active};
        std::optional<std::uint32_t> event;
        // Local wr_id -> physical response index + 1. Zero denotes an already
        // answered or unused SQ entry. A reply can precede its local completion.
        std::array<std::size_t, cpu_roce::kSqDepth> sq{};
        std::bitset<cpu_roce::kSqDepth> errors;
        std::shared_ptr<std::atomic<bool>> drained{std::make_shared<std::atomic<bool>>(false)};
    };
    struct Connection {
        std::mutex lock;
        roce::TcpChannel channel;
        NodeId node{};
        ConnectionId id{};
        std::size_t port{};
        std::vector<Path> paths;
        NegotiatedPath limits;
        std::size_t maxTransfer{};
    };
    struct Chain {
        std::shared_ptr<Connection> connection;
        QpId qp;
        std::size_t first;
        std::size_t count;
    };
    struct Sender {
        std::mutex lock;
        std::size_t front{}, count{};
        std::vector<unsigned char> invalid;
        std::unique_ptr<cpu_roce::Packet[]> packets;
        std::vector<Chain> chains;
        Status affinity;
        std::thread thread;
    };
    struct Allocation {
        std::size_t bytes{};
        MemType type{};
        MemAddr address{};
        std::function<Status()> release;
    };

    // Lifetime protects the ports and layout from shutdown while the public API is in use.
    // No registry lock is held over TCP setup or an acquisition of Connection::lock.
    std::shared_mutex lifetime;
    std::unordered_map<void*, Allocation> allocations;
    MemoryBackendConfig memoryConfig{};
    std::unique_ptr<MemoryBackend> memoryBackend;
    std::vector<Port> ports;
    std::unique_ptr<Response[]> responses;
    ConnectionOptions options;
    IoLimits limits;
    BufferLayout layout;
    std::mutex registry;
    std::unordered_map<ConnectionId, std::shared_ptr<Connection>> conns;
    std::vector<std::vector<std::shared_ptr<Connection>>> workers;
    std::vector<std::thread> pollers;
    std::mutex memory;
    std::unordered_map<kv::MRHandle, std::shared_ptr<Registration>> registrations;
    std::vector<std::size_t> workerToSender;
    std::vector<std::deque<SealedGroup>> sendTaskQueue;
    std::deque<Sender> senders;
    std::mutex control;
    std::condition_variable changed;
    std::size_t ready{};
    bool alarm{};
    std::atomic<bool> running{false};

    ~CpuRoceProviderImpl();
    Status Start(const IoLimits&, const ConnectionOptions&, const BufferLayout&);
    bool Stop() noexcept;
    Status Connect(const ConnectionSpec&, Connection&);
    std::shared_ptr<Connection> Find(ConnectionId);
    // Each Worker ring is consumed by exactly one sender. CQ polls retire local SQ entries.
    void SenderLooper(std::size_t sender);
    void CQELooper(WorkerId);
    void Send(const SealedGroup&, Sender&, bool invalid) noexcept;
    void Submit(const Chain&, WRGroupId, const SlotId*, cpu_roce::Packet*) noexcept;
    void Finish(Path&, std::size_t, WriteRsp&, bool received) noexcept;
    void ReportFault(Path&) noexcept;
    void FinishDrain(Path&) noexcept;
    bool Close(Path&) noexcept;
    bool Poll(Path&) noexcept;
};

}  // namespace kvclient
