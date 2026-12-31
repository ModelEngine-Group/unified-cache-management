// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "config.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include "key_resolver.h"
#include "kv_client_instance.h"
#include "kvclient/wire.h"
#include "parser_common.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

namespace kvclient {
namespace {

using Attrs = std::unordered_map<std::string, std::string>;

std::string Trim(std::string_view value)
{
    const auto first = value.find_first_not_of(" \r\n\t");
    if (first == std::string_view::npos) { return {}; }
    const auto last = value.find_last_not_of(" \r\n\t");
    return std::string(value.substr(first, last - first + 1));
}

std::vector<std::string> Split(std::string_view text, char separator = ',')
{
    std::vector<std::string> values;
    while (!text.empty()) {
        const auto end = text.find(separator);
        values.push_back(Trim(text.substr(0, end)));
        if (values.back().empty()) { throw std::invalid_argument("empty list element"); }
        if (end == std::string_view::npos) { break; }
        text.remove_prefix(end + 1);
        if (text.empty()) { throw std::invalid_argument("trailing list separator"); }
    }
    return values;
}

std::string Get(const Attrs& attrs, const std::string& key, std::string fallback = {})
{
    auto it = attrs.find(key);
    return it == attrs.end() ? std::move(fallback) : it->second;
}

template <typename T>
T ParseNumber(std::string_view value, const std::string& key, T low, T high)
{
    T parsed{};
    auto r = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (r.ec != std::errc{} || r.ptr != value.data() + value.size() || parsed < low ||
        parsed > high) {
        throw std::invalid_argument("invalid " + key);
    }
    return parsed;
}

template <typename T>
T Number(const Attrs& attrs, const std::string& key, T fallback, T min = 1,
         T max = std::numeric_limits<T>::max())
{
    auto it = attrs.find(key);
    return it == attrs.end() ? fallback : ParseNumber(it->second, key, min, max);
}

NodeEndpoint Endpoint(const std::string& ip, const std::string& port)
{
    if (ip.empty()) { throw std::invalid_argument("empty endpoint"); }
    NodeEndpoint ep;
    ep.ip = ip;
    ep.port = ParseNumber<std::uint16_t>(port, "port", 0, 65535);
    return ep;
}

void ReadSources(const Attrs& attrs, ConnectionOptions& options)
{
    for (const auto& value : Split(Get(attrs, "srcIpConfig"), ';')) {
        auto parts = Split(value);
        if (parts.size() != 5 || (parts[2] != "master" && parts[2] != "slaver")) {
            throw std::invalid_argument(
                "expected srcIpConfig = ip,port,master|slaver,gidIndex,rocePort");
        }
        auto ep = Endpoint(parts[0], parts[1]);
        auto gid = ParseNumber<std::uint32_t>(parts[3], "gidIndex", 0, UINT32_MAX);
        ep.hcaPort = ParseNumber<unsigned>(parts[4], "rocePort", 1, 255);
        options.sources.push_back(
            {std::move(ep), parts[2] == "master" ? SourceRole::Primary : SourceRole::Standby, gid});
    }
    if (!options.sources.empty() &&
        std::none_of(options.sources.begin(), options.sources.end(),
                     [](auto& s) { return s.role == SourceRole::Primary; })) {
        throw std::invalid_argument("at least one primary source required");
    }
}

void ReadConnections(const Attrs& a, ConnectionOptions& c)
{
    c.adminQp = Number<int>(a, "admin.qp", 0, 0, 1) != 0;
    c.dataQps = Number<std::size_t>(a, "qp.num", 8, 1, c.adminQp ? 255 : 256);
    c.maxInflightIo =
        Number<std::size_t>(a, "qp.max.inflight.io", 256, 1, SIZE_MAX / (c.dataQps + c.adminQp));
    c.priority = Number<unsigned>(a, "priority", 3, 0, 7);
    c.tos = Number<unsigned>(a, "tos", 104, 0, 255);
    c.rdmaTimeout = std::chrono::milliseconds(Number<unsigned>(a, "rdma.timeout.ms", 1000));
    c.rdmaRetryTime = Number<unsigned>(a, "rdma.retry.time", 7, 0);
    c.keepAliveTimeout = std::chrono::seconds(Number<unsigned>(a, "keepalive.timeout.s", 5, 0));
    c.keepAliveInterval =
        std::chrono::milliseconds(Number<unsigned>(a, "keepalive.interval.ms", 100));
    c.snapshotCapacity = Number<std::size_t>(a, "snapshot.capacity", 4);
    if (a.count("reconnection.interval.s")) {
        c.reconnectDelays.clear();
        for (const auto& seconds : Split(a.at("reconnection.interval.s"))) {
            c.reconnectDelays.emplace_back(
                ParseNumber<unsigned>(seconds, "reconnection.interval.s", 1, UINT32_MAX));
        }
        if (c.reconnectDelays.empty()) { throw std::invalid_argument("empty reconnect schedule"); }
    }
    ReadSources(a, c);
}

void ReadIo(const Attrs& a, IoLimits& io)
{
    io.sendCores = Number<std::size_t>(a, "io.send.core.num", 1);
    io.workersPerCore = Number<std::size_t>(a, "io.prepare.cores.per.send.core", 2);
    io.responseCores = Number<std::size_t>(a, "io.response.core.num", 1);
    io.batchIo = Number<std::size_t>(a, "batch.io.num", 16);
    io.maxInflightWqe = Number<std::size_t>(a, "max.inflight.wqe", 8192);
    io.maxInflightNode = Number<int>(a, "max.inflight.node", 32, -1);
    if (!io.maxInflightNode) { throw std::invalid_argument("invalid max.inflight.node"); }
    io.numaNode = Number<int>(a, "send.core.numa.node", -1, -1);
    io.ioSendTimeout = std::chrono::milliseconds(Number<unsigned>(a, "io.send.timeout.ms", 1000));
    io.busyDuration = std::chrono::seconds(Number<unsigned>(a, "busy.duration.s", 1, 0));
}

RouterType RoutingStrategy(std::string text, bool fullSpread)
{
    text = kv::ToLower(std::move(text));
    std::replace(text.begin(), text.end(), '-', '_');
    if (text.empty() || text == "ring_hash" || text == "ring_hash_full_spread") {
        return RouterType::RingHash;
    }
    if (text == "maglev" || text == "maglev_full_spread") { return RouterType::Maglev; }
    if (!fullSpread && text == "contiguous_block_affinity") {
        return RouterType::ContiguousBlockAffinity;
    }
    if (!fullSpread && text == "batch_topk_affinity") { return RouterType::BatchTopKAffinity; }
    throw std::invalid_argument("invalid routing strategy: " + text);
}

void ReadRouting(const Attrs& attrs, ViewConfig& view)
{
    // Direct SDK callers use unprefixed attributes. File settings also accept client.*.
    auto option = [&](const std::string& key, const char* alias) {
        return Get(attrs, key, Get(attrs, "client." + key, Get(attrs, alias)));
    };
    auto count = [&](const std::string& key, const char* alias, std::size_t fallback,
                     std::size_t min = 0) {
        auto value = option(key, alias);
        return value.empty() ? fallback : ParseNumber<std::size_t>(value, key, min, SIZE_MAX);
    };
    auto& route = view.routing;
    route.type = RoutingStrategy(
        kv::GetAttr(attrs, {"hash_table.type", "client.hash_table.type", "client.hashTable.type",
                            "client.router.type", "client.routerType"}),
        false);
    route.fullSpreadType =
        RoutingStrategy(option("contiguous_block_affinity.full_spread_type",
                               "client.hashTable.contiguousBlockAffinity.fullSpreadType"),
                        true);
    view.virtualNodes = Number<std::size_t>(
        attrs, "dht.virtual.node.num",
        count("ring_hash.virtual_node_count", "client.hashTable.ringHash.virtualNodeCount", 20, 1));
    route.maglevTableSize =
        count("maglev.table_size", "client.hashTable.maglev.tableSize", route.maglevTableSize);
    route.blockCount =
        count("contiguous_block_affinity.block_count",
              "client.hashTable.contiguousBlockAffinity.blockCount", route.blockCount);
    route.topK =
        count("batch_topk_affinity.top_k", "client.hashTable.batchTopKAffinity.topK", route.topK);
    // Validate reserved options without enabling dynamic tuning.
    for (const auto& flag :
         {option("contiguous_block_affinity.dynamic_adjust_enabled",
                 "client.hashTable.contiguousBlockAffinity.dynamicAdjustEnabled"),
          option("batch_topk_affinity.dynamic_adjust_enabled",
                 "client.hashTable.batchTopKAffinity.dynamicAdjustEnabled")}) {
        auto value = kv::ToLower(flag);
        bool ignored{};
        if (!value.empty() && !kv::TryParseConfigBool(value, ignored) && value != "yes" &&
            value != "no" && value != "on" && value != "off") {
            throw std::invalid_argument("invalid router dynamic_adjust_enabled");
        }
    }
}

void AddDestination(const kv::TransportConfig& dst, const Attrs& attrs, GlobalView& view)
{
    auto type = Get(dst.attrs, "node.type", Get(attrs, "node.type", "M800"));
    if (type != "M800" && type != "M900") { throw std::invalid_argument("unknown node.type"); }
    const auto backend = type == "M900" ? Target::M900 : Target::M800;
    auto [it, inserted] = view.nodeViews.try_emplace(dst.nodeId);
    auto& node = it->second;
    if (inserted) {
        node.nodeId = dst.nodeId;
        node.nodeType = backend;
        node.state = NodeState::Up;
    } else if (node.nodeType != backend) {
        throw std::invalid_argument("conflicting node types");
    }
    if (dst.endpoints.empty()) {
        node.endpoints.push_back(Endpoint("127.0.0.1", "0"));
    } else {
        node.endpoints.insert(node.endpoints.end(), dst.endpoints.begin(), dst.endpoints.end());
    }
    const auto namespaceText = Get(dst.attrs, "kvns", Get(attrs, "kvns"));
    // An omitted or empty namespace is the explicit default route. Keep it in
    // the static view so requests using HashNamespace("") have a destination.
    const auto namespaces =
        namespaceText.empty() ? std::vector<std::string>{""} : Split(namespaceText);
    for (const auto& name : namespaces) {
        auto& ids = view.kvnsViews[kv::HashNamespace(name)];
        if (std::find(ids.begin(), ids.end(), dst.nodeId) == ids.end()) {
            ids.push_back(dst.nodeId);
        }
    }
}

void ReadView(const kv::KvClientConfig& input, RuntimeConfig& config)
{
    const auto& a = input.attrs;
    auto& view = config.view;
    const auto role = Get(a, "role", "Master");
    if (role == "Master") {
        view.role = ViewRole::Master;
    } else if (role == "Local-Slaver") {
        view.role = ViewRole::LocalSlaver;
    } else if (role == "Remote-Slaver") {
        view.role = ViewRole::RemoteSlaver;
    } else {
        throw std::invalid_argument("unknown role");
    }
    const bool dynamic = a.count("view.file") || a.count("view.server.count") ||
                         a.count("view.server.ips") || a.count("view.server.name") ||
                         a.count("view.server.type") || !input.viewServiceAddrs.empty() ||
                         view.role != ViewRole::Master;
    view.mode = Number<int>(a, "view.mode", dynamic, 0, 1) ? ViewMode::Dynamic : ViewMode::Static;
    ReadRouting(a, view);
    // Both durations are converted to steady_clock ticks and added to now.
    const auto maxMinutes = std::chrono::duration_cast<std::chrono::minutes>(
                                (TimePoint::max() - std::chrono::steady_clock::now()) / 2)
                                .count();
    view.refreshInterval =
        std::chrono::minutes(Number<std::int64_t>(a, "refresh.interval.minute", 5, 1, maxMinutes));
    view.refreshTimeout =
        std::chrono::minutes(Number<std::int64_t>(a, "refresh.timeout.minute", 5, 1, maxMinutes));
    view.exchangeName = Get(a, "view.exchange.name");
    view.masterFile = Get(a, "view.master.file");
    if (view.mode == ViewMode::Static) {
        if (input.transportConfigs.empty()) {
            kv::TransportConfig single;
            single.nodeId = 1;
            AddDestination(single, a, view.staticView);
        }
        for (const auto& dst : input.transportConfigs) { AddDestination(dst, a, view.staticView); }
        if (view.staticView.kvnsViews.empty()) {
            throw std::invalid_argument("static view requires kvns");
        }
        return;
    }
    if (view.role != ViewRole::Master) { return; }
    const auto count = Number<std::size_t>(a, "view.server.count", 1);
    for (std::size_t i = 0; i < count; ++i) {
        auto prefix = a.count("view.server.count") ? "source." + std::to_string(i) + "." : "";
        SourceConfig src{};
        src.name = Get(a, prefix + "view.server.name", "default");
        src.id = XXH32(src.name.data(), src.name.size(), 0);
        const auto type = Get(a, prefix + "view.server.type", "CephMonitor");
        if (type != "Native" && type != "CephMonitor") {
            throw std::invalid_argument("unknown view.server.type");
        }
        src.target = type == "Native" ? Target::M900 : Target::M800;
        const auto file = Get(a, prefix + "view.file");
        auto ips = Split(Get(a, prefix + "view.server.ips"));
        if (ips.empty()) { ips = input.viewServiceAddrs; }
        if (ips.empty() && !file.empty()) { ips.push_back("127.0.0.1"); }
        for (const auto& address : ips) {
            auto ep = Endpoint(address, "0");
            if (!file.empty()) { ep.attrs.emplace("view.file", file); }
            src.seeds.push_back(std::move(ep));
        }
        view.sources.push_back(std::move(src));
    }
}

void ReadFile(const std::filesystem::path& path, kv::KvClientConfig& config, bool ipOnly)
{
    std::ifstream in(path);
    if (!in) { throw std::ios_base::failure("cannot open " + path.string()); }
    auto& a = config.attrs;
    std::string line, source, section;
    std::size_t destination = config.transportConfigs.size();
    while (std::getline(in, line)) {
        const auto text = Trim(std::string_view(line).substr(0, line.find('#')));
        if (text.empty()) { continue; }
        if (text.front() == '[' && text.back() == ']') {
            section = text.substr(1, text.size() - 2);
            source.clear();
            if (section == "Native" || section == "CephMonitor") {
                auto n = Number<std::size_t>(a, "view.server.count", 0, 0);
                source = "source." + std::to_string(n) + ".";
                a["view.server.count"] = std::to_string(n + 1);
                a[source + "view.server.type"] = section;
            }
            if (section == "DstConfig") { destination = config.transportConfigs.size(); }
            continue;
        }
        auto pos = text.find('=');
        if (pos == std::string::npos) { throw std::invalid_argument("expected key=value"); }
        const auto key = Trim(text.substr(0, pos));
        auto value = Trim(text.substr(pos + 1));
        if (key.empty() || value.empty()) {
            throw std::invalid_argument("missing config key or value");
        }
        if (key == "ip.config.path") {
            if (ipOnly) { throw std::invalid_argument("recursive ip.config.path"); }
            ReadFile(path.parent_path() / value, config, true);
        } else if (key == "srcIpConfig") {
            auto& current = a[key];
            if (!current.empty()) { current += ';'; }
            current += value;
        } else if (key == "dstIpConfig") {
            const auto fields = Split(value);
            if (fields.size() != 3) {
                throw std::invalid_argument("expected dstIpConfig = ip,port,nodeId");
            }
            kv::TransportConfig dst;
            dst.providerType = kv::TransProviderType::FAKE;
            dst.nodeId = ParseNumber<NodeId>(fields[2], "nodeId", 0, UINT64_MAX);
            dst.endpoints.push_back(Endpoint(fields[0], fields[1]));
            config.transportConfigs.push_back(std::move(dst));
        } else if ((key == "kvns" || key == "node.type") && section == "DstConfig") {
            if (destination == config.transportConfigs.size()) {
                throw std::invalid_argument("expected dstIpConfig before " + key);
            }
            for (auto i = destination; i < config.transportConfigs.size(); ++i) {
                config.transportConfigs[i].attrs[key] = value;
            }
        } else if (key == "client.max_inflight_tasks" || key == "client.maxInflightTasks") {
            // Preserve the SDK field for callers that read back the configuration.
            config.maxInflightTasks = ParseNumber<unsigned>(value, key, 0, UINT32_MAX);
        } else if (key == "wait_timeout_ms" || key == "waitTimeoutMs") {
            config.defaultWaitTimeoutMs = ParseNumber<std::uint64_t>(value, key, 1, UINT64_MAX);
            config.timeoutMs = config.defaultWaitTimeoutMs;
        } else if (key == "client.client_id" || key == "client.clientId") {
            config.clientId = value;
        } else if (key == "client.asu_shared_provider" || key == "client.asuSharedProvider") {
            config.sharedProviderMode =
                static_cast<kv::SharedProviderMode>(ParseNumber<unsigned>(value, key, 0, 1));
        } else if (key == "viewServiceAddrs" || key == "view_service_addrs") {
            config.viewServiceAddrs = Split(value);
        } else if (key == "client.enable_offset_mapping") {
            if (!kv::TryParseConfigBool(value, config.enableOffsetMapping)) {
                throw std::invalid_argument("invalid client.enable_offset_mapping");
            }
        } else if (key == "client.use_batch_io_for_single_key" ||
                   key == "client.useBatchIoForSingleKey") {
            if (!kv::TryParseConfigBool(value, config.useBatchIoForSingleKey)) {
                throw std::invalid_argument("invalid client.use_batch_io_for_single_key");
            }
        } else if (key == "client.namespace_value_sizes") {
            for (const auto& item : Split(value)) {
                auto sep = item.rfind(':');
                if (sep == 0 || sep == std::string::npos ||
                    !config.namespaceValueSizes
                         .emplace(
                             Trim(item.substr(0, sep)),
                             ParseNumber<std::size_t>(Trim(item.substr(sep + 1)), key, 1, SIZE_MAX))
                         .second) {
                    throw std::invalid_argument("invalid namespace value size");
                }
            }
        } else if (key == "inference.engine") {
            if (!kv::ParseInferenceEngine(value, config.keyResolution.engine).ok()) {
                throw std::invalid_argument("unknown inference.engine");
            }
        } else {
            if (key == "view.file" || key == "view.master.file") {
                value = (path.parent_path() / value).string();
            }
            a[source + key] = std::move(value);
        }
    }
    if (in.bad()) { throw std::ios_base::failure("failed reading " + path.string()); }
}

NodeEndpoint ReadEndpoint(const std::string& text)
{
    std::string ip, port, protocol;
    if (text.find('=') == std::string::npos) {
        const auto fields = Split(text, ':');
        if (fields.size() < 2 || fields.size() > 3) {
            throw std::invalid_argument("expected ip:port[:protocol]");
        }
        ip = fields[0];
        port = fields[1];
        if (fields.size() == 3) { protocol = fields[2]; }
    } else {
        for (const auto& field : Split(text)) {
            auto pos = field.find('=');
            if (pos == std::string::npos) { throw std::invalid_argument("invalid asu_info field"); }
            auto name = Trim(field.substr(0, pos));
            auto value = Trim(field.substr(pos + 1));
            if (name == "local.comm_id" || name == "localCommId" || name == "ip") { ip = value; }
            if (name == "port") { port = value; }
            if (name == "protocol") { protocol = value; }
        }
    }
    auto ep = Endpoint(ip, port);
    const auto type = kv::ToLower(protocol);
    if (!type.empty() && type != "roce" && type != "tcp" && type != "ub" && type != "ubg" &&
        type != "uboe") {
        throw std::invalid_argument("unknown endpoint protocol");
    }
    if (!type.empty()) { ep.protocol = kv::ParseConfigProtocol(type); }
    return ep;
}

// Flat client files list their nodes separately from their addresses. Import the initial
// endpoint list into the same static configuration as [DstConfig], without a second view server.
void ReadFlatDestinations(kv::KvClientConfig& config)
{
    auto& attrs = config.attrs;
    auto ids = kv::GetAttr(attrs, {"transport.asu_ids", "transport.asuIds", "asuIds", "asu_ids"});
    const auto path =
        kv::GetAttr(attrs, {"view.config_path", "viewConfigPath", "view_config_path"});
    if (ids.empty() && path.empty()) { return; }
    if (!config.transportConfigs.empty()) {
        throw std::invalid_argument("cannot mix dstIpConfig and flat node lists");
    }
    kv::KvClientConfig view;
    if (!path.empty()) {
        ReadFile(path, view, true);
        const auto members = kv::GetAttr(view.attrs, {"asuIds", "asu_ids"});
        if (members.empty()) { throw std::invalid_argument("view.config_path requires asuIds"); }
        if (ids.empty()) { ids = members; }
        auto listed = Split(ids);
        auto available = Split(members);
        std::sort(listed.begin(), listed.end());
        std::sort(available.begin(), available.end());
        if (listed != available) {
            throw std::invalid_argument("client and view node lists differ");
        }
    }
    if (attrs.find("kvns") == attrs.end() && !config.enableOffsetMapping) {
        // The flat format applies its explicitly sized namespaces to every listed node.
        std::string names;
        for (const auto& item : config.namespaceValueSizes) {
            if (!names.empty()) { names += ','; }
            names += item.first;
        }
        if (!names.empty()) { attrs.emplace("kvns", std::move(names)); }
    }
    for (const auto& id : Split(ids)) {
        auto& dst = config.transportConfigs.emplace_back();
        dst.nodeId = ParseNumber<NodeId>(id, "transport.asu_ids", 0, UINT64_MAX);
        dst.timeoutMs = config.timeoutMs;
        dst.providerType = kv::TransProviderType::FAKE;
        auto addresses = [&](const Attrs& fields) {
            return Get(fields, "asu_info." + id, Get(fields, "asuInfo." + id));
        };
        auto endpoints = addresses(view.attrs);
        if (endpoints.empty()) { endpoints = addresses(attrs); }
        for (const auto& address : Split(endpoints, ';')) {
            dst.endpoints.push_back(ReadEndpoint(address));
        }
    }
}

std::optional<kv::TransProviderType> ReadProvider(const Attrs& attrs)
{
    std::optional<kv::TransProviderType> provider;
    for (auto key : {"provider.type", "transport.provider_type", "transport.providerType",
                     "transport.trans_provider_type", "transport.transProviderType",
                     "transport.provider_backend", "transport.providerBackend",
                     "transport.trans_provider_backend", "transport.transProviderBackend"}) {
        auto it = attrs.find(key);
        if (it == attrs.end()) { continue; }
        const auto value = kv::ParseConfigTransProviderType(it->second);
        if (value == kv::TransProviderType::UNSUPPORTED) {
            throw std::invalid_argument("unknown provider.type");
        }
        if (provider && *provider != value) {
            throw std::invalid_argument("conflicting provider settings");
        }
        provider = value;
    }
    return provider;
}

MemoryBackendConfig ReadMemoryBackend(const Attrs& attrs, kv::TransProviderType provider)
{
    MemoryBackendConfig config;
    std::string value;
    for (auto key : {"memory.type", "memory_type", "memory.backend", "memory_backend"}) {
        auto it = attrs.find(key);
        if (it == attrs.end()) { continue; }
        auto candidate = kv::ToLower(Trim(it->second));
        std::replace(candidate.begin(), candidate.end(), '-', '_');
        if (!value.empty() && value != candidate) {
            throw std::invalid_argument("conflicting memory backend settings");
        }
        value = std::move(candidate);
    }
    if (value.empty()) {
        config.type = provider == kv::TransProviderType::AIV_ROCE ||
                              provider == kv::TransProviderType::AIV_UB ||
                              provider == kv::TransProviderType::AICPU_UB
                          ? MemoryBackendType::ASCEND
                          : MemoryBackendType::HOST;
    } else {
        if (value == "host" || value == "host_pinned") {
            config.type = MemoryBackendType::HOST;
        } else if (value == "cuda" || value == "cuda_device") {
            config.type = MemoryBackendType::CUDA;
        } else if (value == "ascend" || value == "ascend_device" || value == "npu") {
            config.type = MemoryBackendType::ASCEND;
        } else {
            throw std::invalid_argument("unknown memory.type");
        }
    }
    value.clear();
    for (auto key :
         {"memory.device.type", "memory.device_type", "ascend.device.type", "ascend.device_type"}) {
        auto it = attrs.find(key);
        if (it == attrs.end()) { continue; }
        auto candidate = kv::ToLower(Trim(it->second));
        std::replace(candidate.begin(), candidate.end(), '-', '_');
        if (!value.empty() && value != candidate) {
            throw std::invalid_argument("conflicting memory device settings");
        }
        value = std::move(candidate);
    }
    if (!value.empty()) {
        if (value == "auto" || value == "default") {
            config.ascendDevice = AscendDeviceType::AUTO;
        } else if (value == "a2" || value == "ascend_a2") {
            config.ascendDevice = AscendDeviceType::A2;
        } else if (value == "a3" || value == "ascend_a3") {
            config.ascendDevice = AscendDeviceType::A3;
        } else if (value == "a5" || value == "ascend_a5") {
            config.ascendDevice = AscendDeviceType::A5;
        } else {
            throw std::invalid_argument("unknown memory.device.type");
        }
    }
    if (config.ascendDevice != AscendDeviceType::AUTO && config.type != MemoryBackendType::ASCEND) {
        throw std::invalid_argument("memory.device.type requires memory.type=ascend");
    }
    return config;
}

}  // namespace

Status ReadSgeGroupCapacity(const kv::KvClientConfig& config, IoLimits& limits)
{
    try {
        limits.sgesPerGroup =
            Number<std::size_t>(config.attrs, "sge.group.capacity", IoLimits{}.sgesPerGroup,
                                kMinSlotsPerGroup, kSlotsPerGroup);
        return Status::OK();
    } catch (const std::invalid_argument& error) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, error.what());
    }
}

Status ParseConfig(const kv::KvClientConfig& input, RuntimeConfig& out)
{
    try {
        RuntimeConfig parsed;
        auto status = ReadSgeGroupCapacity(input, parsed.io);
        if (!status.ok()) { return status; }
        if (input.sharedProviderMode != kv::SharedProviderMode::INDEPENDENT) {
            return Status::Error(StatusCode::UNSUPPORTED, "each instance owns its provider");
        }
        const auto provider = ReadProvider(input.attrs);
        if (provider) {
            parsed.providerType = *provider;
        } else if (!input.transportConfigs.empty()) {
            const auto backend = input.transportConfigs.front().providerType;
            for (const auto& node : input.transportConfigs) {
                if (node.providerType != backend) {
                    return Status::Error(StatusCode::INVALID_ARGUMENT,
                                         "conflicting node providers");
                }
            }
            parsed.providerType = backend;
        }
        parsed.memoryBackend = ReadMemoryBackend(input.attrs, parsed.providerType);
        if (parsed.providerType == kv::TransProviderType::AIV_ROCE &&
            parsed.memoryBackend.type != MemoryBackendType::ASCEND) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "aiv_roce requires memory.type=ascend");
        }
        if (parsed.providerType == kv::TransProviderType::FAKE &&
            parsed.memoryBackend.type != MemoryBackendType::HOST) {
            return Status::Error(StatusCode::UNSUPPORTED, "selected memory backend is not enabled");
        }
        if (parsed.providerType != kv::TransProviderType::FAKE &&
            parsed.providerType != kv::TransProviderType::CPU_ROCE &&
            parsed.providerType != kv::TransProviderType::AIV_ROCE) {
            return Status::Error(StatusCode::UNSUPPORTED, "device provider is disabled");
        }
        if (parsed.providerType == kv::TransProviderType::AIV_ROCE ||
            (parsed.providerType == kv::TransProviderType::CPU_ROCE &&
             parsed.memoryBackend.type != MemoryBackendType::HOST)) {
            auto select = [&](int id) {
                if (id == -1) { return; }
                if (id < 0 || (parsed.deviceId != -1 && id != parsed.deviceId)) {
                    throw std::invalid_argument("conflicting device IDs");
                }
                parsed.deviceId = id;
            };
            select(Number<int>(input.attrs, "transport.device_id", -1, -1));
            for (const auto& node : input.transportConfigs) { select(node.deviceId); }
        }
        parsed.memoryBackend.deviceId = parsed.deviceId;
        ReadIo(input.attrs, parsed.io);
        ReadConnections(input.attrs, parsed.connection);
        ReadView(input, parsed);
        out = std::move(parsed);
        return Status::OK();
    } catch (const std::invalid_argument& error) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, error.what());
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    }
}

}  // namespace kvclient

namespace kv {

Status KvClientConfig::LoadFromFile(const std::string& file, KvClientConfig& config)
{
    try {
        KvClientConfig loaded;
        kvclient::ReadFile(file, loaded, false);
        kvclient::ReadFlatDestinations(loaded);
        kvclient::RuntimeConfig parsed;
        auto status = kvclient::ParseConfig(loaded, parsed);
        if (status.ok()) {
            loaded.attrs["provider.type"] = kvclient::ProviderName(parsed.providerType);
            for (auto& dst : loaded.transportConfigs) {
                dst.providerType = parsed.providerType;
                if (parsed.providerType == kv::TransProviderType::AIV_ROCE ||
                    (parsed.providerType == kv::TransProviderType::CPU_ROCE &&
                     parsed.memoryBackend.type != kvclient::MemoryBackendType::HOST)) {
                    dst.deviceId = parsed.deviceId;
                }
            }
            config = std::move(loaded);
        }
        return status;
    } catch (const std::invalid_argument& error) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, error.what());
    } catch (const std::ios_base::failure& error) {
        return Status::Error(StatusCode::NOT_FOUND, error.what());
    } catch (const std::exception& error) {
        return Status::Error(StatusCode::INTERNAL_ERROR, error.what());
    }
}

Status Init(const std::string&, const std::string&) { return {StatusCode::UNSUPPORTED, {}}; }

}  // namespace kv
