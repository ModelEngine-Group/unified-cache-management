// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_set>
#include "kvclient/view.h"
#include "router_impl.h"

namespace kvclient {
namespace {

// CRC32-IEEE. A prefix lets the batch affinity scorer reuse one fingerprint for all nodes.
std::uint32_t Hash(std::string_view bytes, std::uint32_t prefix = 0)
{
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < values.size(); ++i) {
            auto crc = i;
            for (int bit = 0; bit < 8; ++bit) { crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320U : 0U); }
            values[i] = crc;
        }
        return values;
    }();
    auto crc = prefix ^ 0xffffffffU;
    for (unsigned char byte : bytes) { crc = table[(crc ^ byte) & 255U] ^ (crc >> 8); }
    return crc ^ 0xffffffffU;
}

// Hash binary keys and their little-endian KVNS ID identically for every strategy.
using KeyBytes = std::array<char, sizeof(ResolvedKey) + sizeof(KvnsId)>;

KeyBytes RouteKey(const ResolvedKey& key, KvnsId id)
{
    KeyBytes bytes;
    std::memcpy(bytes.data(), key.data(), sizeof(key));
    for (std::size_t i = 0; i < sizeof(id); ++i) {
        bytes[sizeof(key) + i] = static_cast<char>(id & 0xff);
        id >>= 8;
    }
    return bytes;
}

constexpr NodeId kInvalidNodeId = std::numeric_limits<NodeId>::max();

std::vector<NodeId> NormalizeNodeIds(Range<const NodeId> nodes)
{
    std::vector<NodeId> members(nodes.data, nodes.data + nodes.size);
    std::sort(members.begin(), members.end());
    members.erase(std::unique(members.begin(), members.end()), members.end());
    if (!members.empty() && members.back() == kInvalidNodeId) { members.pop_back(); }
    return members;
}

bool IsPrime(std::size_t value)
{
    if (value < 2) { return false; }
    if (value == 2) { return true; }
    if (value % 2 == 0) { return false; }
    for (std::size_t factor = 3; factor <= value / factor; factor += 2) {
        if (value % factor == 0) { return false; }
    }
    return true;
}

std::vector<NodeId> BuildMaglev(const std::vector<NodeId>& members, std::size_t tableSize)
{
    std::vector<NodeId> table(tableSize, kInvalidNodeId);
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> skips;
    offsets.reserve(members.size());
    skips.reserve(members.size());
    for (auto nodeId : members) {
        const auto value = std::to_string(nodeId);
        offsets.push_back(Hash("maglev-offset#node-" + value) % tableSize);
        skips.push_back(Hash("maglev-skip#node-" + value) % (tableSize - 1) + 1);
    }

    // A prime table size makes every nonzero skip traverse the full table.
    std::size_t filled = 0;
    while (filled < tableSize) {
        for (std::size_t i = 0; i < members.size() && filled < tableSize; ++i) {
            auto& candidate = offsets[i];
            while (table[candidate] != kInvalidNodeId) {
                candidate = (candidate + skips[i]) % tableSize;
            }
            table[candidate] = members[i];
            candidate = (candidate + skips[i]) % tableSize;
            ++filled;
        }
    }
    return table;
}

void RouteBatchTopK(KvnsId id, Range<const ResolvedKey> keys, const std::vector<NodeId>& members,
                    std::size_t topK, std::vector<NodeId>& out)
{
    auto fingerprint = Hash("batch-topk-candidate#batch-size#" + std::to_string(keys.size));
    for (std::size_t i = 0; i < keys.size; ++i) {
        const auto key = RouteKey(keys.data[i], id);
        fingerprint = Hash("#" + std::to_string(i) + ":", fingerprint);
        fingerprint = Hash({key.data(), key.size()}, fingerprint);
    }
    std::vector<std::pair<std::uint32_t, NodeId>> scores;
    scores.reserve(members.size());
    for (auto nodeId : members) {
        scores.emplace_back(Hash("#node-" + std::to_string(nodeId), fingerprint), nodeId);
    }
    std::sort(scores.begin(), scores.end());
    const auto count = std::min(scores.size(), std::max<std::size_t>(1, topK));
    const auto prefix = Hash("batch-topk-key#");
    for (std::size_t i = 0; i < keys.size; ++i) {
        const auto key = RouteKey(keys.data[i], id);
        out[i] = scores[Hash({key.data(), key.size()}, prefix) % count].second;
    }
}

}  // namespace

Router::Router() noexcept = default;
Router::~Router() = default;

Status RouterImpl::BuildRing(KvnsId id, Range<const NodeId> nodes, std::size_t virtualNodes)
{
    Ring ring;
    if (!nodes.size || !nodes.data || !virtualNodes ||
        virtualNodes > ring.max_size() / nodes.size) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid DHT dimensions");
    }
    const auto members = NormalizeNodeIds(nodes);
    if (members.empty()) { return Status::Error(StatusCode::INVALID_ARGUMENT, "empty KVNS"); }
    const auto points = members.size() * virtualNodes;
    if (points > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "too many points for CRC32");
    }
    ring.reserve(points);
    std::unordered_set<std::uint32_t> positions;
    positions.reserve(points);
    for (auto node : members) {
        const auto suffix = "#node-" + std::to_string(node);
        for (std::size_t index = 0; index < virtualNodes; ++index) {
            const auto key = "vn-" + std::to_string(index) + suffix;
            auto position = Hash(key);
            for (std::size_t salt = 1; !positions.insert(position).second; ++salt) {
                if (salt > 4096) {
                    return Status::Error(StatusCode::INTERNAL_ERROR, "DHT ring collision");
                }
                position = Hash(key + "#" + std::to_string(salt));
            }
            ring.push_back({position, node});
        }
    }
    // Membership order must not affect ties, even across independently built snapshots.
    std::sort(ring.begin(), ring.end(), [](const VirtualNode& a, const VirtualNode& b) {
        return a.position < b.position || (a.position == b.position && a.node < b.node);
    });
    dhtViews.emplace(id, std::move(ring));
    return Status::OK();
}

NodeId RouterImpl::Locate(const Ring& ring, std::uint64_t point)
{
    auto found =
        std::lower_bound(ring.begin(), ring.end(), point,
                         [](const VirtualNode& v, std::uint64_t p) { return v.position < p; });
    return (found == ring.end() ? ring.front() : *found).node;
}

Status Router::Build(const GlobalView& view, std::size_t virtualNodes, Router& out)
{
    return BuildConfigured(view, virtualNodes, {}, out);
}

Status Router::BuildConfigured(const GlobalView& view, std::size_t virtualNodes,
                               const RouterConfig& config, Router& out)
{
    if (!virtualNodes) { return Status::Error(StatusCode::INVALID_ARGUMENT, "zero virtual nodes"); }
    if (view.kvnsViews.empty()) {
        if (view.nodeViews.empty()) { return Status::Error(StatusCode::NOT_FOUND, "empty view"); }
        return Status::Error(StatusCode::INVALID_ARGUMENT, "missing KVNS membership");
    }
    auto state = std::make_unique<RouterImpl>();
    state->config = config;
    const auto spread =
        config.type == RouterType::ContiguousBlockAffinity ? config.fullSpreadType : config.type;
    if (config.type == RouterType::ContiguousBlockAffinity && spread != RouterType::RingHash &&
        spread != RouterType::Maglev) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid full-spread strategy");
    }
    if (spread == RouterType::Maglev) {
        if (config.maglevTableSize > std::numeric_limits<std::uint32_t>::max()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "Maglev table exceeds CRC32 range");
        }
        if (!IsPrime(config.maglevTableSize)) {
            state->config.maglevTableSize = RouterConfig{}.maglevTableSize;
        }
    }
    for (const auto& [id, members] : view.kvnsViews) {
        for (auto node : members) {
            if (!view.nodeViews.count(node)) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "KVNS references an unknown node");
            }
        }
        if (members.empty()) { return Status::Error(StatusCode::INVALID_ARGUMENT, "empty KVNS"); }
        const Range<const NodeId> nodes{members.data(), members.size()};
        if (spread == RouterType::RingHash) {
            auto status = state->BuildRing(id, nodes, virtualNodes);
            if (!status.ok()) { return status; }
        } else {
            auto active = NormalizeNodeIds(nodes);
            if (active.empty()) {
                return Status::Error(StatusCode::INVALID_ARGUMENT, "empty KVNS");
            }
            if (spread == RouterType::Maglev) {
                active = BuildMaglev(active, state->config.maglevTableSize);
            }
            state->tables.emplace(id, std::move(active));
        }
    }
    out.impl_ = std::move(state);
    return Status::OK();
}

Status Router::RouteKeys(KvnsId id, Range<const ResolvedKey> keys, std::vector<NodeId>& out) const
{
    if (!impl_) { return Status::Error(StatusCode::NOT_INITIALIZED, "no snapshot router"); }
    if (keys.size && !keys.data) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "missing route keys");
    }
    const auto& config = impl_->config;
    const RouterImpl::Ring* ring = nullptr;
    const std::vector<NodeId>* table = nullptr;
    if (impl_->tables.empty()) {
        const auto found = impl_->dhtViews.find(id);
        if (found != impl_->dhtViews.end()) { ring = &found->second; }
    } else {
        const auto found = impl_->tables.find(id);
        if (found != impl_->tables.end()) { table = &found->second; }
    }
    if (!ring && !table) { return Status::Error(StatusCode::NOT_FOUND, "unknown KVNS"); }
    out.resize(keys.size);
    if (keys.size == 0) { return Status::OK(); }
    if (config.type == RouterType::BatchTopKAffinity) {
        RouteBatchTopK(id, keys, *table, config.topK, out);
        return Status::OK();
    }
    const auto block = config.type == RouterType::ContiguousBlockAffinity
                           ? std::max<std::size_t>(1, config.blockCount)
                           : 1;
    for (std::size_t begin = 0; begin < keys.size;) {
        const auto key = RouteKey(keys.data[begin], id);
        const auto point = Hash({key.data(), key.size()});
        const auto owner =
            ring ? RouterImpl::Locate(*ring, point) : (*table)[point % table->size()];
        const auto count = std::min(block, keys.size - begin);
        std::fill_n(out.begin() + begin, count, owner);
        begin += count;
    }
    return Status::OK();
}

}  // namespace kvclient
