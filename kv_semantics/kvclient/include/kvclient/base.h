// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Shared SDK types, identifiers and instance limits for routing, dispatch and completion.

#include "kv_types.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace kvclient {

// Reuse the isolated SDK types throughout the request and result paths.
using kv::BinaryKey;
using kv::Buffer;
using kv::CacheKey;
using kv::IoContext;
using kv::KVBuffer;
using kv::MemoryRegion;
using kv::NodeEndpoint;
using kv::NodeId;
using kv::QueryMode;
using kv::RegisteredMemory;
using kv::Status;
using kv::StatusCode;
using kv::TaskId;
using kv::TaskResult;

using KvnsId = std::uint32_t;
using GlobalEpoch = std::uint32_t;
using WorkerId = std::size_t;
using ConnectionId = std::uint16_t;
// The QP index is local to a connection. Both IDs travel with each command.
using QpId = std::uint8_t;
using GroupId = std::uint64_t;  // Logical SGE group and ring index, not a wire field.
using WRGroupId = std::uint32_t;
using SlotId = std::uint16_t;
using TimePoint = std::chrono::steady_clock::time_point;
static_assert(kv::kCacheKeySizeBytes == 16 && sizeof(BinaryKey) == 16,
              "kvclient requires its isolated 16-byte SDK");
using ResolvedKey = BinaryKey;  // Same 16 bytes from CacheKey through routing and encoding.

enum class Command { Exist, Load, Store, Delete, GetCustomInfo, KeepAlive };
enum class Target { M800, M900 };
enum class SourceRole { Primary, Standby };

// One configured source address and its role when building connections to a Node.
struct SourceEndpoint {
    NodeEndpoint endpoint;
    SourceRole role;
    std::uint32_t gidIndex;
};

// The instance limits active Nodes and command WQEs independently.
struct IoLimits {
    std::size_t sendCores{1};
    std::size_t workersPerCore{2};
    std::size_t responseCores{1};
    std::size_t batchIo{16};
    std::size_t maxInflightWqe{8192};
    std::int32_t numaNode{-1};
    std::chrono::milliseconds ioSendTimeout{1000};  // No path for a send or retry.
    std::int32_t maxInflightNode{32};  // -1 disables the node limit.
    std::chrono::seconds busyDuration{1};
    // Physical slots in each send and response group, independent of IOs per command.
    std::size_t sgesPerGroup{1024};  // 32 through 1024 inclusive.
};

// Per-QP capacity, connection establishment, keepalive and recovery settings.
struct ConnectionOptions {
    std::vector<SourceEndpoint> sources;
    std::size_t dataQps{8};
    std::size_t maxInflightIo{256};
    std::uint32_t priority{3};
    std::chrono::milliseconds rdmaTimeout{1000};
    std::uint32_t rdmaRetryTime{7};
    std::uint32_t tos{104};
    std::chrono::milliseconds keepAliveTimeout{5000};
    std::chrono::milliseconds keepAliveInterval{100};
    std::vector<std::chrono::seconds> reconnectDelays{
        std::chrono::seconds{5}, std::chrono::seconds{10}, std::chrono::seconds{30}, std::chrono::seconds{60}};
    std::size_t snapshotCapacity;
    bool adminQp;  // Determined by the M900 connection configuration.
};

// Borrow the contiguous elements for the duration of a synchronous call.
template <class T> struct Range {
    T* data;
    std::size_t size;
};

}  // namespace kvclient
