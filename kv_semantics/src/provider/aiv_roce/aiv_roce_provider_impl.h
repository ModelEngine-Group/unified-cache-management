// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>
#include "device.h"
#include "kvclient/aiv_roce_provider.h"
#include "kvclient/memory_backend.h"
#include "ascend_memory_backend.h"
#include "provider/cpu_roce/roce_tcp_channel.h"
#include "ra_path.h"
#include "runtime.h"

namespace kvclient {

struct AivRoceProviderImpl {
    struct Port {
        SourceEndpoint source;
        std::shared_ptr<aiv_roce::Device> device;
        std::unique_ptr<aiv_roce::Region> send;
        std::unique_ptr<aiv_roce::Region> replies;
    };
    struct Path {
        std::unique_ptr<aiv_roce::Queue> queue;
        std::shared_ptr<std::atomic<bool>> drained{std::make_shared<std::atomic<bool>>(false)};
        uint16_t nextToken{};
        bool notified{};
        bool draining{};
    };
    struct Connection {
        roce::TcpChannel channel;
        NodeId node{};
        ConnectionId id{};
        std::size_t port{};
        std::vector<Path> paths;
        NegotiatedPath limits;
        std::size_t maxTransfer{};
        MemAddr states{};
        MemAddr notices{};
        bool published{};
        bool Close() noexcept;
        ~Connection();
    };
    struct Registration {
        RegisteredMemory record;
        std::vector<std::unique_ptr<aiv_roce::Region>> regions;
        bool retiring{};
        bool Deregister() noexcept;
    };
    struct Response {
        std::vector<std::shared_ptr<Registration>> pinned;
        uint16_t token{};
    };
    struct Stream {
        void* copy{};
        void* copied{};
        bool pending{};
        bool failed{};
        GroupId published{};
    };
    struct Event {
        void* handle{};
        bool pending{};
    };
    struct Allocation {
        std::size_t bytes;
        MemType type;
        void* device;
    };

    // Shutdown excludes calls into ACL. The control mutex serializes launch/event
    // bookkeeping with publication and retirement of device connection entries.
    std::shared_mutex lifetime;
    std::mutex control;
    std::condition_variable wake;
    std::atomic<bool> running{};
    int deviceId{-1};
    aiv_roce::Context context;
    std::unordered_map<void*, Allocation> allocations;
    std::unique_ptr<MemoryBackend> memoryBackend;
    std::unordered_map<ConnectionId, std::shared_ptr<Connection>> conns;
    std::mutex memory;
    std::unordered_map<kv::MRHandle, std::shared_ptr<Registration>> registrations;
    std::unique_ptr<Response[]> responses;
    std::vector<Port> ports;
    ConnectionOptions options;
    std::vector<Stream> streams;
    void* operatorStream{};
    std::array<Event, 2> pendingEvents{};
    std::vector<std::size_t> workerToCore;
    BufferLayout layout;
    MemAddr directory{};
    MemAddr rings{};
    MemAddr tails{};
    DeviceResources resources{};

    Status Start(const IoLimits&, const ConnectionOptions&, const BufferLayout&);
    bool Stop() noexcept;
    Status MapCommunicationResources(Connection&);
    bool Unmap(Connection&) noexcept;
    bool CopyGroupAsync(Stream&, const SealedGroup&) noexcept;
    bool CopyTailAfterGroup(Stream&, const SealedGroup&) noexcept;
    bool LaunchKernelIfNeeded() noexcept;
    bool SynchronizeAll() noexcept;
    void Reject(const SealedGroup&, StatusCode) noexcept;
};

}  // namespace kvclient
