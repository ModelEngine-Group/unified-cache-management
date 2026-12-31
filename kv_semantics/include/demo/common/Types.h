#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace kvclient {

using NodeId = uint64_t;
using TaskId = uint64_t;
using ConnectionId = uint16_t;
using QPId = uint32_t;
using KVNSId = uint32_t;
using Status = int32_t;

constexpr Status kOk = 0;
constexpr Status kFailed = -1;
constexpr Status kPartial = 1;
constexpr Status kSignaled = 1;

constexpr NodeId kInvalidNodeId = ~static_cast<NodeId>(0);
constexpr TaskId kInvalidTaskId = ~static_cast<TaskId>(0);
constexpr ConnectionId kInvalidConnectionId = static_cast<ConnectionId>(-1);
constexpr QPId kInvalidQPId = static_cast<QPId>(-1);

enum class NodeType : uint8_t {
    M800 = 0,
    M900 = 1,
};

enum class ConnectionRole : uint8_t {
    Master = 0,
    Slaver = 1,
};

enum class ConnectionState : uint8_t {
    Active = 0,
    Failed = 1,
    Standby = 2,
    Connecting = 3,
    Deleting = 4,
};

enum class ChannelState : uint8_t {
    Active = 0,
    Draining = 1,
    Failed = 2,
};

enum class MemType : uint8_t {
    Mirror = 0,  // host 与 device 各有一份，需要显式 memcpy
    Share = 1,   // host 与 device 共同可见，不需要显式 memcpy
};

struct MemAddr {
    void* hostAddr = nullptr;
    uint64_t deviceAddr = 0;
};

struct EndPoint {
    std::string ip;
    uint16_t port = 0;
};

struct IPConfig {
    EndPoint ep;
    ConnectionRole role = ConnectionRole::Master;
    int gidIndex = -1;
    std::string name;
};

inline int64_t nowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

inline int64_t nowUs()
{
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace kvclient
