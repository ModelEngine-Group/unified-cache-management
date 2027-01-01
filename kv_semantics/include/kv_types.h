/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kv {

using TaskId = std::uint64_t;
using MRHandle = std::uint64_t;
using NodeId = std::uint64_t;
using KvNsId = std::uint32_t;
constexpr std::size_t kCacheKeySizeBytes = 8;
using BinaryKey = std::array<std::byte, kCacheKeySizeBytes>;
// Owns either an encoded key or an engine key awaiting resolution.
class CacheKey {
public:
    CacheKey() = default;

    static CacheKey FromBytes(BinaryKey key) { return CacheKey(key); }
    static CacheKey FromString(std::string key) { return CacheKey(std::move(key)); }

    const BinaryKey* TryGetBinaryKey() const { return std::get_if<BinaryKey>(&value_); }
    const std::string* TryGetStringKey() const { return std::get_if<std::string>(&value_); }

    bool operator==(const CacheKey& other) const { return value_ == other.value_; }
    bool operator!=(const CacheKey& other) const { return !(*this == other); }

private:
    explicit CacheKey(BinaryKey key) : value_(key) {}
    explicit CacheKey(std::string key) : value_(std::move(key)) {}

    std::variant<BinaryKey, std::string> value_{BinaryKey{}};
};

// Alignment used by callers that allocate padded device buffers.
constexpr std::uint32_t kAlignmentBytes = 512;

// Legacy single-namespace clients use this id when they are adapted to the
// multi-namespace ViewUniverse contract. M800 clients must use the XXHASH32
// value derived from the Ceph pool name instead.
constexpr KvNsId kDefaultKvNsId = 0;
// Fixed seed used by every M800 component that derives KvNsId from a Ceph
// pool name. All producers must agree on this value before encoding a view.
constexpr KvNsId kKvNsIdHashSeed = 5381;

constexpr TaskId kInvalidTaskId = 0;
constexpr MRHandle kInvalidMRHandle = 0;
// Sentinel for an unspecified view epoch.
constexpr std::uint64_t kInvalidEpoch = static_cast<std::uint64_t>(-1);

enum class StatusCode {
    OK = 0,
    INVALID_ARGUMENT,
    NOT_INITIALIZED,
    TIMEOUT,
    NOT_FOUND,
    PARTIAL_FAILED,
    CONNECTION_ERROR,
    IO_ERROR,
    BUFFER_NOT_REGISTERED,
    BUFFER_NOT_SUPPORTED,
    TASK_NOT_FOUND,
    RESOURCE_BUSY,
    UNSUPPORTED,
    IN_PROGRESS,
    INTERNAL_ERROR,
    CANCELED,

    // Entry status codes keep raw entry result values in the low byte.
    ENTRY_RETRY_ADVISED = 0x0100 | 0x01,
    ENTRY_NO_RETRY_ADVISED = 0x0100 | 0x02,
    ENTRY_KEY_NOT_FOUND = 0x0100 | 0x03,
    ENTRY_DATA_NOT_EXIST = 0x0100 | 0x04,
    ENTRY_DELETE_FAILED = 0x0200 | 0x01,
    ENTRY_KEY_NOT_EXIST = 0x0300 | 0x00,
    ENTRY_KEY_EXIST = 0x0300 | 0x01,

    CQE_INVALID_COMMAND_OPCODE = 0x10000 | 0x001,
    CQE_INVALID_FIELD_IN_COMMAND = 0x10000 | 0x002,
    CQE_INTERNAL_ERROR = 0x10000 | 0x006,
    CQE_WRITE_FAULT = 0x10000 | 0x280,
    CQE_UNRECOVERED_READ_ERROR = 0x10000 | 0x281,
    CQE_KEY_NOT_EXIST = 0x10000 | 0x701,
    CQE_OUT_OF_CREATE_SIZE = 0x10000 | 0x712,
    CQE_IO_TIMEOUT = 0x10000 | 0x716,
    CQE_KEY_ALREADY_EXISTED = 0x10000 | 0x723,
    CQE_RESOURCE_BUSY = 0x10000 | 0x731,
    CQE_CHECK_RESULT_BUFFER = 0x10000 | 0x732,
};

struct Status {
    StatusCode code{StatusCode::OK};
    std::string message;

    bool ok() const noexcept { return code == StatusCode::OK; }

    static Status OK() { return {}; }
    static Status Error(StatusCode c, std::string msg) { return Status{c, std::move(msg)}; }
};

// Per-request optional work and settings.
struct IoContext {
    // Runs once on the client worker; captured resources must remain valid until completion.
    std::function<Status()> prerequisite;
    // Optional view epoch. kInvalidEpoch (the default) means "not set".
    // Reserved for now: no operation reads it yet.
    std::uint64_t epoch{kInvalidEpoch};

    bool HasEpoch() const noexcept { return epoch != kInvalidEpoch; }
};

// Matching mode for QueryAsync.
// QueryAsync currently treats EXACT as PREFIX and returns UNSUPPORTED for REVERSED
// without submitting a task.
enum class QueryMode : std::uint8_t {
    // Counts consecutive hits from the beginning of the input.
    PREFIX = 0,
    // Counts all hits, including repeated occurrences of the same key.
    EXACT = 1,
    // Counts consecutive hits from the end of the input.
    REVERSED = 2,
};

struct QueryResult {
    // One flag per key in input order. A value of 1 indicates a hit.
    // Keys skipped after a miss in PREFIX mode retain the default value of 0.
    std::vector<std::uint8_t> exists;
    // Consecutive hits from the first key in input order.
    std::uint32_t matchedKeyCount{0};
    // Logical bytes in input order. Read only for successful hits.
    // Zero for an unconfigured namespace. Empty when no sizes are configured.
    std::vector<std::size_t> valueSizes{};
};

enum class MemoryType {
    HOST = 0,
    HOST_PINNED = 1,
    DEVICE = 2,
};

struct MemoryRegion {
    MemoryType memoryType{MemoryType::HOST};
    std::uint64_t addr{0};
    std::uint64_t size{0};
    std::int32_t deviceId{-1};
    std::int32_t numaNode{-1};
};

struct Buffer {
    MemoryRegion region;
    MRHandle handle{kInvalidMRHandle};
};

struct KVBuffer {
    CacheKey key;
    Buffer buffer;
    std::uint32_t offset{0};
    // Resolved by KvClient from buffer.handle before the entry reaches the transport.
    std::optional<std::uint32_t> mrKey;
};

// Describes a registered memory region returned by registration or reused for binding.
struct RegisteredMemory {
    MemoryRegion region;
    MRHandle handle{kInvalidMRHandle};
    std::uint32_t tokenId{0};
};

struct TaskResult {
    Status status;
    std::vector<Status> entryStatus;
    std::optional<QueryResult> queryResult;
    // View epoch used by the task. Reserved for now and defaults to kInvalidEpoch.
    std::uint64_t epoch{kInvalidEpoch};
};

enum class Protocol {
    UB = 0,
    ROCE = 1,
    TCP = 2,
};

enum class TransProviderType { AICPU, FAKE, AIV, UNSUPPORTED };

struct NodeEndpoint {
    std::string ip;
    std::uint16_t port{0};
    Protocol protocol{Protocol::ROCE};
    std::int32_t numaNode{-1};
    std::string hcaName;
    std::uint8_t hcaPort{1};
    std::unordered_map<std::string, std::string> attrs;
};

struct NodeInfo {
    std::vector<NodeEndpoint> endpoints;
};

struct TransportConfig {
    // TODO: 拆分Config，按逻辑模块细化
    std::string nodeName;
    NodeId nodeId{0};
    // Local logical device ID used by the transport provider.
    std::int32_t deviceId{-1};
    std::vector<NodeEndpoint> endpoints;

    TransProviderType providerType{TransProviderType::AICPU};

    std::uint32_t qpNum{1};

    std::uint32_t maxInflightTasks{1024};
    std::uint64_t maxInflightBytes{1ULL << 30};

    std::uint64_t timeoutMs{100};
    std::uint32_t maxErrorCount{2};
    std::size_t completionPollSpinLimit{16};

    bool enableDeviceDirect{true};
    bool enableHostFallback{false};
    bool preconnect{true};
    bool bindCqPoller{true};

    // Slot sizes are caller-visible capacities; BufferManager computes the
    // aligned physical stride used for allocation and memory registration.
    std::size_t sendBufferSlotSize{4160};
    std::size_t sendBufferSlotNum{128};
    // Maximum memory required by a batch store/retrieve response flag buffer.
    std::size_t flagBufferSlotSize{71};
    std::size_t flagBufferSlotNum{4096};
    std::size_t batchLoadIoNum{110};
    std::size_t batchStoreIoNum{110};
    std::size_t deleteIoNum{254};
    std::size_t queryIoNum{256};

    // Transport attrs loaded from config, including SQE request attrs
    // (kv_ns_id, dtype, dspec, lr, sc) and send attrs (kernel_count, quiet_count).
    std::unordered_map<std::string, std::string> attrs;
};

enum class SharedProviderMode : std::uint8_t { INDEPENDENT = 0, SHARED = 1 };

enum class InferenceEngine : std::uint8_t { GENERIC = 0, VLLM_ASCEND = 1, SGLANG = 2 };

struct KeyResolutionConfig {
    InferenceEngine engine{InferenceEngine::GENERIC};
};

struct KvClientConfig {
    // Loads client configuration from a key-value file without initializing a client.
    static Status LoadFromFile(const std::string& configPath, KvClientConfig& config);

    KeyResolutionConfig keyResolution;
    std::string clientId;
    std::vector<std::string> viewServiceAddrs;

    std::vector<TransportConfig> transportConfigs;

    std::uint32_t maxInflightTasks{1024};
    std::uint64_t defaultWaitTimeoutMs{100};
    std::uint64_t timeoutMs{100};
    // Keep single-key requests on the currently supported batch IO path by default.
    bool useBatchIoForSingleKey{true};
    SharedProviderMode sharedProviderMode{SharedProviderMode::INDEPENDENT};
    std::unordered_map<std::string, std::string> attrs;
    std::unordered_map<std::string, std::size_t> namespaceValueSizes;
    bool enableOffsetMapping{false};
};

// Initialization from a default file and an override file is currently unsupported.
Status Init(const std::string& defaultConfig, const std::string& mergeConfig);

}  // namespace kv
