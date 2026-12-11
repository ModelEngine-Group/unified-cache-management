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
 * */
#include "asu_store.h"
#include <algorithm>
#include <any>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <cstdio>
#include <new>
#include "kv_client.h"
#include "kv_metrics/ucm_metrics_backend.h"
#include "detail/asu_shared_context.h"
#include "logger/logger.h"
#include "metrics_api.h"
#include "trans/event.h"
#include "ucmstore_v1.h"

namespace UC::AsuStore {

enum class TensorLayout { MLA, GQA, HMA, SGLANG_L1 };

namespace {

using AsuStatus = kv::Status;
using AsuStatusCode = kv::StatusCode;

// Observe the Store call, including validation failures before KV submission.
template <typename Call>
auto ObserveStoreCall(bool enabled, Metrics::CachedMetric& requests, Metrics::CachedMetric& errors,
                      Metrics::CachedMetric& duration, Call&& call)
{
    if (!enabled) { return call(); }
    Metrics::UpdateStats(requests, 1.0);
    const auto start = std::chrono::steady_clock::now();
    auto result = call();
    Metrics::UpdateStats(duration, std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - start)
                                       .count());
    if (!result) { Metrics::UpdateStats(errors, 1.0); }
    return result;
}

struct KVCacheRegistration {
    std::uintptr_t addr{0};
    std::size_t size{0};
};

bool HasSuffix(const std::string& value, const std::string& suffix)
{
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

TensorLayout ParseTensorLayout(const std::string& layout)
{
    if (layout == "gqa") { return TensorLayout::GQA; }
    if (layout == "hma") { return TensorLayout::HMA; }
    if (layout == "sglang_l1") { return TensorLayout::SGLANG_L1; }
    return TensorLayout::MLA;
}

std::size_t AlignUp(std::size_t value, std::size_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

std::uint64_t HashAsuKey(const Detail::BlockId& block)
{
    static Detail::BlockIdHasher hasher;
    return static_cast<std::uint64_t>(hasher(block));
}

kv::CacheKey MakeAsuKey(const Detail::BlockId& block)
{
    const auto hash = HashAsuKey(block);
    kv::BinaryKey key{};
    std::memcpy(key.data(), &hash, key.size());
    return kv::CacheKey::FromBytes(key);
}

Status ConvertStatus(const AsuStatus& status)
{
    if (status.ok()) { return Status::OK(); }

    const auto& message = status.message;
    switch (status.code) {
        case AsuStatusCode::INVALID_ARGUMENT: return Status::InvalidParam(message);
        case AsuStatusCode::NOT_FOUND:
        case AsuStatusCode::TASK_NOT_FOUND: return Status::NotFound();
        case AsuStatusCode::TIMEOUT: return Status::Timeout();
        case AsuStatusCode::BUFFER_NOT_SUPPORTED:
        case AsuStatusCode::UNSUPPORTED: return Status::Unsupported();
        case AsuStatusCode::RESOURCE_BUSY:
        case AsuStatusCode::IN_PROGRESS: return Status::Retry();
        default: return Status::Error(message);
    }
}

void LogAsuStatus(const char* operation, const AsuStatus& status)
{
    if (status.ok()) { return; }

    UC_ERROR("ASU {} failed: code={}, message={}.", operation, static_cast<int>(status.code),
             status.message);
}

const char* TransProviderBackendName(kv::TransProviderType providerType)
{
    switch (providerType) {
        case kv::TransProviderType::FAKE: return "fake";
        case kv::TransProviderType::AIV: return "aiv";
        case kv::TransProviderType::AICPU: return "aicpu";
        case kv::TransProviderType::UNSUPPORTED: return "unsupported";
    }
    return "unknown";
}

kv::TransProviderType ParseTransProviderBackend(std::string backend)
{
    std::transform(backend.begin(), backend.end(), backend.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    if (backend == "FAKE") { return kv::TransProviderType::FAKE; }
    if (backend == "AIV") { return kv::TransProviderType::AIV; }
    if (backend == "AICPU") { return kv::TransProviderType::AICPU; }
    return kv::TransProviderType::UNSUPPORTED;
}

bool TryGetStringLike(const Detail::Dictionary& inConfig, const std::string& key,
                      std::string& value)
{
    if (!inConfig.Contains(key)) { return false; }
    try {
        inConfig.Get(key, value);
        return true;
    } catch (const std::bad_any_cast&) {
    }
    try {
        bool boolValue = false;
        inConfig.Get(key, boolValue);
        value = boolValue ? "true" : "false";
        return true;
    } catch (const std::bad_any_cast&) {
    }
    try {
        ssize_t numberValue = 0;
        inConfig.GetNumber(key, numberValue);
        value = std::to_string(numberValue);
        return true;
    } catch (const std::bad_any_cast&) {
    }
    return false;
}

void ReadClientAttr(const Detail::Dictionary& inConfig, const std::string& yamlKey,
                    const std::string& attrKey, Config& config)
{
    std::string value;
    if (TryGetStringLike(inConfig, yamlKey, value)) { config.clientAttrs[attrKey] = value; }
}

}  // namespace

kv::TransportConfig BuildTransportConfig(const Config& config, std::size_t index)
{
    kv::TransportConfig transportConfig;
    transportConfig.nodeId = static_cast<kv::NodeId>(config.asuIds[index]);
    transportConfig.nodeName = config.asuNamePrefix + "-" + std::to_string(config.asuIds[index]);
    transportConfig.deviceId = config.deviceId >= 0 ? config.deviceId : 0;
    transportConfig.timeoutMs = config.waitTimeoutMs;
    transportConfig.maxErrorCount = static_cast<std::uint32_t>(config.maxErrorCount);
    transportConfig.maxInflightTasks = static_cast<std::uint32_t>(config.transportMaxInflightTasks);
    transportConfig.completionPollSpinLimit =
        static_cast<std::size_t>(config.completionPollSpinLimit);
    transportConfig.maxInflightBytes = config.maxInflightBytes;
    transportConfig.providerType = config.transProviderType;

    // Set for all backends including fake
    const auto kvNsIndex =
        !config.sharedClient && config.uniqueId.find("_fawa_wa") != std::string::npos ? 1 : 0;
    transportConfig.attrs["kv_ns_id"] = std::to_string(config.kvNsIds[kvNsIndex]);
    if (!config.localIp.empty()) { transportConfig.attrs["localIp"] = config.localIp; }
    transportConfig.attrs["sc"] = config.sc ? "true" : "false";

    if (config.transProviderType == kv::TransProviderType::AICPU) {
        transportConfig.attrs["aicpu_hcomm_protocol"] = config.aicpuHcommProtocol;
        const std::string addressPrefix =
            config.aicpuHcommProtocol == "ubg" ? "aicpu_local_eid." : "aicpu_local_ip.";
        // Keep every logical device entry: the provider may use the caller's ACL device.
        for (std::size_t device = 0; device < config.aicpuLocalAddrs.size(); ++device) {
            transportConfig.attrs[addressPrefix + std::to_string(device)] =
                config.aicpuLocalAddrs[device];
        }
        if (config.aicpuSendTimeoutMs.has_value()) {
            transportConfig.attrs["aicpu_send_timeout_ms"] =
                std::to_string(*config.aicpuSendTimeoutMs);
        }
    }

    if (!config.asuIps.empty()) {
        kv::NodeEndpoint endpoint;
        endpoint.ip = config.asuIps[index];
        endpoint.port = static_cast<std::uint16_t>(config.asuPorts[index]);
        transportConfig.endpoints.emplace_back(std::move(endpoint));
    }
    if (config.transProviderType == kv::TransProviderType::FAKE) {
        const auto fakeDeviceId = transportConfig.deviceId;
        transportConfig.attrs.try_emplace("kernel_count", "1");
        transportConfig.attrs.try_emplace("quiet_count", "1");
        transportConfig.attrs.try_emplace("dtype", "0");
        transportConfig.attrs.try_emplace("dspec", "0");
        transportConfig.attrs.try_emplace("lr", "false");
        transportConfig.attrs["fake_backend.path"] = config.fakeBackendPath;
        transportConfig.attrs["fake_backend.latency_us"] =
            std::to_string(config.fakeBackendLatencyMs * 1000);
        transportConfig.attrs["fake_backend.worker_threads"] =
            std::to_string(config.fakeBackendWorkerThreads);
        transportConfig.attrs["fake_backend.complete_immediately"] =
            config.fakeBackendCompleteImmediately ? "true" : "false";
        transportConfig.attrs["fake_backend.device_id"] = std::to_string(fakeDeviceId);
        if (transportConfig.endpoints.empty()) {
            kv::NodeEndpoint endpoint;
            endpoint.ip = "fake_backend";
            endpoint.port = 19001;
            endpoint.protocol = kv::Protocol::TCP;
            transportConfig.endpoints.emplace_back(std::move(endpoint));
        }
    }
    return transportConfig;
}

kv::KvClientConfig BuildKvClientConfig(const Config& config)
{
    kv::KvClientConfig asuConfig;
    asuConfig.clientId = config.clientId;
    asuConfig.viewServiceAddrs = config.viewServiceAddrs;
    asuConfig.maxInflightTasks = static_cast<std::uint32_t>(config.clientMaxInflightTasks);
    asuConfig.defaultWaitTimeoutMs = config.waitTimeoutMs;
    asuConfig.timeoutMs = config.waitTimeoutMs;
    asuConfig.useBatchIoForSingleKey = config.useBatchIoForSingleKey;
    asuConfig.sharedProviderMode = static_cast<kv::SharedProviderMode>(config.sharedProviderMode);
    asuConfig.attrs = config.clientAttrs;
    if (config.sharedClient) {
        asuConfig.attrs["key_resolver.binary_numeric_namespace"] = "true";
    }
    asuConfig.transportConfigs.reserve(config.asuIds.size());
    for (std::size_t i = 0; i < config.asuIds.size(); ++i) {
        asuConfig.transportConfigs.emplace_back(BuildTransportConfig(config, i));
    }
    return asuConfig;
}

struct SharedContext {
    std::shared_ptr<void> owner;
    std::unique_ptr<kv::KvClient> client;
    std::vector<kv::RegisteredMemory> regions;
    bool initialized{false};
    std::optional<AsuStatus> shutdown;
};

class AsuStore final : public StoreV1 {
public:
#ifdef ASU_BUILD_TESTS
    using ClientFactory = std::function<std::unique_ptr<kv::KvClient>(const Config&)>;

    void SetClientFactory(ClientFactory factory) { clientFactory_ = std::move(factory); }
#endif

    ~AsuStore() override
    {
        // Stop this client's writers, but retain the worker-wide metrics backend.
        // Other stores (and later recreations) may still use its cached bindings.
        if (client_) {
            auto status = client_->Shutdown();
            if (!status.ok()) { UC_ERROR("Failed to shutdown ASU client: {}.", status.message); }
        }
    }

    Status Setup(const Detail::Dictionary& inConfig) override
    {
        auto config = ParseConfig(inConfig);
        if (shared_ || (config.sharedClient && client_)) {
            return Status::InvalidParam("ASU store already has a client");
        }
        NormalizeAsuShardConfig(config);
        auto* shared = config.sharedClient ? static_cast<SharedContext*>(config.sharedContext) : nullptr;
        if (config.sharedClient) {
            if (!shared || shared->shutdown || (shared->client && !shared->initialized) ||
                config.mode != "client" || !config.configPath.empty() ||
                (!HasSuffix(config.uniqueId, "_fawa_fa") && !HasSuffix(config.uniqueId, "_fawa_wa")) ||
                !config.kvNsIdsInRange || config.kvNsIds.size() != 2 ||
                config.kvNsIds[0] == config.kvNsIds[1]) {
                return Status::InvalidParam("invalid shared FAWA ASU configuration or stopped context");
            }
            if (!config.gpuKvBufferAddrs.empty() && !config.sharedMemoryOwner) {
                return Status::InvalidParam("shared ASU device memory requires an allocation owner");
            }
        }
        const bool reuse = shared && shared->initialized;
        auto status = reuse ? CheckLayout(config) : CheckConfig(config);
        if (status.Failure()) { return status; }

        if (shared && !reuse) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
            for (std::size_t i = 0; i < config.gpuKvBufferAddrs.size(); ++i) {
                const auto begin = config.gpuKvBufferAddrs[i];
                ranges.emplace_back(begin, begin + config.gpuKvBufferSizes[i]);
            }
            std::sort(ranges.begin(), ranges.end());
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                if (ranges[i].first < ranges[i - 1].second) {
                    return Status::InvalidParam("overlapping ASU storage regions");
                }
            }
        }

        if (config.enableMetrics) {
            // The helper logs failures; continue with the available backend state.
            // Installation is best-effort and does not disable an existing backend.
            kv::metrics::EnsureUcmKvMetricsInstalled();
        }

        tensorLayout_ = ParseTensorLayout(config.tensorLayout);
        config_ = std::move(config);
        shared_ = shared;
        if (shared_) {
            kvns_ = std::to_string(config_.kvNsIds[HasSuffix(config_.uniqueId, "_fawa_wa") ? 1 : 0]);
            if (reuse) { return Status::OK(); }
            shared_->owner = std::move(config_.sharedMemoryOwner);
            shared_->client = CreateClient(config_);
        } else {
            client_ = CreateClient(config_);
        }
        auto asuConfig = BuildKvClientConfig(config_);
        auto asuStatus = config_.configPath.empty()
                             ? AsuStatus::OK()
                             : kv::KvClientConfig::LoadFromFile(config_.configPath, asuConfig);
        if (asuStatus.ok()) { asuStatus = Client()->Init(asuConfig); }
        if (!asuStatus.ok()) {
            LogAsuStatus("init", asuStatus);
            client_.reset();
            return ConvertStatus(asuStatus);
        }

        if (config_.deviceId >= 0 && !config_.gpuKvBufferAddrs.empty()) {
            std::vector<KVCacheRegistration> registrations;
            for (std::size_t index = 0; index < config_.gpuKvBufferAddrs.size(); ++index) {
                registrations.push_back(
                    {config_.gpuKvBufferAddrs[index], config_.gpuKvBufferSizes[index]});
            }
            status = RegisterKVCaches(registrations.data(), registrations.size());
            if (status.Failure()) {
                if (client_) {
                    LogAsuStatus("shutdown after registration failure", client_->Shutdown());
                    client_.reset();
                }
                return status;
            }
        }
        if (shared_) { shared_->initialized = true; }
        ShowConfig(config_);
        return Status::OK();
    }

    std::string Readme() const override { return "AsuStore"; }

    Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) override
    {
        auto result = ObserveStoreCall(
            config_.enableMetrics, NAME_TO_METRIC_ID("asu_lookup_requests_total"),
            NAME_TO_METRIC_ID("asu_lookup_errors_total"),
            NAME_TO_METRIC_ID("asu_lookup_duration_ms"), [&] { return QueryBlocks(blocks, num); });
        if (config_.enableMetrics && result) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_lookup_query_blocks_total"),
                                 static_cast<double>(num));
            Metrics::UpdateStats(
                NAME_TO_METRIC_ID("asu_lookup_hit_blocks_total"),
                static_cast<double>(std::count(result.Value().begin(), result.Value().end(), 1)));
        }
        return result;
    }

    Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) override
    {
        auto result = ObserveStoreCall(
            config_.enableMetrics, NAME_TO_METRIC_ID("asu_lookup_requests_total"),
            NAME_TO_METRIC_ID("asu_lookup_errors_total"),
            NAME_TO_METRIC_ID("asu_lookup_duration_ms"), [&] { return QueryPrefix(blocks, num); });
        if (config_.enableMetrics && result) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_lookup_prefix_query_blocks_total"),
                                 static_cast<double>(num));
            Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_lookup_prefix_hit_blocks_total"),
                                 static_cast<double>(result.Value() + 1));
        }
        return result;
    }

    Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) override
    {
        return ObserveStoreCall(
            config_.enableMetrics, NAME_TO_METRIC_ID("asu_lookup_requests_total"),
            NAME_TO_METRIC_ID("asu_lookup_errors_total"),
            NAME_TO_METRIC_ID("asu_lookup_duration_ms"), [&] { return QueryReverse(blocks, num); });
    }

private:
    Expected<ssize_t> QueryPrefix(const Detail::BlockId* blocks, size_t num)
    {
        if (num == 0) { return static_cast<ssize_t>(-1); }

        auto keys = BuildBlockKeys(blocks, num);
        kv::QueryResult queryResult;
        auto status = Query(keys, queryResult);
        if (status.code == AsuStatusCode::TIMEOUT) {
            RecordLookupTimeout();
            return static_cast<ssize_t>(-1);
        }
        if (!status.ok()) {
            LogAsuStatus("prefix query", status);
            return ConvertStatus(status);
        }
        if (queryResult.prefixHitKeys > keys.size()) {
            return Status::Error("ASU prefix hit keys out of range");
        }

        if (queryResult.prefixHitKeys == 0) { return static_cast<ssize_t>(-1); }
        return static_cast<ssize_t>(queryResult.prefixHitKeys - 1);
    }

    Expected<ssize_t> QueryReverse(const Detail::BlockId* blocks, size_t num)
    {
        if (num == 0) { return static_cast<ssize_t>(-1); }

        auto keys = BuildBlockKeys(blocks, num);
        kv::QueryResult queryResult;
        auto status = Query(keys, queryResult);
        if (status.code == AsuStatusCode::TIMEOUT) {
            RecordLookupTimeout();
            return static_cast<ssize_t>(-1);
        }
        if (!status.ok()) {
            LogAsuStatus("reverse query", status);
            return ConvertStatus(status);
        }
        if (queryResult.exists.size() != keys.size()) {
            return Status::Error("ASU query result size mismatch");
        }

        for (std::size_t index = num; index > 0; --index) {
            if (queryResult.exists[index - 1] != 0) { return static_cast<ssize_t>(index - 1); }
        }
        return static_cast<ssize_t>(-1);
    }

public:
    void Prefetch(const Detail::BlockId* blocks, size_t num) override
    {
        (void)blocks;
        (void)num;
    }

private:
    Status RegisterKVCaches(const KVCacheRegistration* registrations, std::size_t count)
    {
        if (!Client()) { return Status::Error("ASU client is not initialized"); }

        std::vector<kv::MemoryRegion> regions;
        regions.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            if (registrations[index].addr == 0 || registrations[index].size == 0) { continue; }
            kv::MemoryRegion region;
            region.memoryType = kv::MemoryType::DEVICE;
            region.addr = static_cast<std::uint64_t>(registrations[index].addr);
            region.size = static_cast<std::uint64_t>(registrations[index].size);
            region.deviceId = config_.deviceId;
            regions.emplace_back(region);
        }
        if (regions.empty()) { return Status::OK(); }

        std::vector<kv::RegisteredMemory> registeredRegions;
        auto status = Client()->RegisterRegions(regions, registeredRegions);
        if (!status.ok()) {
            LogAsuStatus("register persistent regions", status);
            return ConvertStatus(status);
        }
        if (registeredRegions.size() != regions.size()) {
            return Status::Error("ASU registered region count mismatch");
        }
        if (shared_) {
            shared_->regions = std::move(registeredRegions);
        } else {
            std::lock_guard<std::mutex> lock(persistentRegionsMu_);
            persistentRegions_ = std::move(registeredRegions);
        }
        UC_INFO("ASU registered {} persistent KV cache region(s).", regions.size());
        return Status::OK();
    }

public:
    Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) override
    {
        return ObserveStoreCall(config_.enableMetrics, NAME_TO_METRIC_ID("asu_load_requests_total"),
                                NAME_TO_METRIC_ID("asu_load_submit_errors_total"),
                                NAME_TO_METRIC_ID("asu_load_submit_duration_ms"),
                                [&] { return Submit(std::move(task), false); });
    }

    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) override
    {
        return ObserveStoreCall(config_.enableMetrics, NAME_TO_METRIC_ID("asu_dump_requests_total"),
                                NAME_TO_METRIC_ID("asu_dump_submit_errors_total"),
                                NAME_TO_METRIC_ID("asu_dump_submit_duration_ms"),
                                [&] { return Submit(std::move(task), true); });
    }

    Expected<bool> Check(Detail::TaskHandle taskId) override
    {
        return Client()->Check(static_cast<kv::TaskId>(taskId));
    }

    Status Wait(Detail::TaskHandle taskId) override
    {
        if (!config_.enableMetrics) { return WaitForTask(taskId); }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_wait_requests_total"), 1.0);
        const auto start = std::chrono::steady_clock::now();
        auto status = WaitForTask(taskId);
        Metrics::UpdateStats(
            NAME_TO_METRIC_ID("asu_wait_duration_ms"),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count());
        if (status.Failure()) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_wait_errors_total"), 1.0);
            if (status == Status::Timeout()) {
                Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_wait_timeouts_total"), 1.0);
            }
        }
        return status;
    }

private:
    Status WaitForTask(Detail::TaskHandle taskId)
    {
        kv::TaskResult result;
        auto status = Client()->Wait(static_cast<kv::TaskId>(taskId), config_.waitTimeoutMs, result);
        if (!status.ok()) {
            LogAsuStatus("wait task", status);
            return ConvertStatus(status);
        }
        return ConvertStatus(result.status);
    }

    void RecordLookupTimeout() const
    {
        if (config_.enableMetrics) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("asu_lookup_timeout_fallback_total"), 1.0);
        }
    }

    Expected<Detail::TaskHandle> Submit(Detail::TaskDesc task, bool store)
    {
        auto entries = BuildKvBuffers(task);
        if (!entries) { return entries.Error(); }
        kv::TaskId taskId = kv::kInvalidTaskId;
        std::function<kv::Status()> prerequisite;
        if (shared_ && task.prerequisiteHandle != 0) {
            return Status::InvalidParam("shared ASU requires a zero event handle");
        }
        if (store && task.prerequisiteHandle != 0) {
            prerequisite = [handle = task.prerequisiteHandle]() {
                const auto status = Trans::Event(handle).Synchronize();
                return status.Success()
                           ? kv::Status::OK()
                           : kv::Status::Error(kv::StatusCode::IO_ERROR,
                                               "prerequisite event synchronization failed");
            };
        }
        kv::IoOptions options{kvns_, std::move(prerequisite)};
        auto status = store ? Client()->StoreAsync(entries.Value(), taskId, options)
                            : Client()->LoadAsync(entries.Value(), taskId, options);
        if (!status.ok()) {
            LogAsuStatus("submit task", status);
            return ConvertStatus(status);
        }
        if (config_.enableMetrics) {
            double bytes = 0;
            for (const auto& entry : entries.Value()) { bytes += entry.buffer.region.size; }
            Metrics::UpdateStats(store ? NAME_TO_METRIC_ID("asu_dump_submitted_bytes_total")
                                       : NAME_TO_METRIC_ID("asu_load_submitted_bytes_total"),
                                 bytes);
        }
        return static_cast<Detail::TaskHandle>(taskId);
    }

    Config ParseConfig(const Detail::Dictionary& inConfig)
    {
        Config config;
        inConfig.Get("enable_metrics", config.enableMetrics);
        inConfig.Get("asu_mode", config.mode);
        inConfig.Get("asu_config_path", config.configPath);
        inConfig.Get("asu_client_id", config.clientId);
        inConfig.Get("unique_id", config.uniqueId);
        inConfig.Get("asu_shared_client", config.sharedClient);
        inConfig.Get("asu_shared_context", config.sharedContext);
        inConfig.Get("asu_shared_memory_owner", config.sharedMemoryOwner);
        inConfig.Get("asu_view_service_addrs", config.viewServiceAddrs);
        inConfig.GetNumbers("asu_ids", config.asuIds);
        inConfig.Get("asu_ips", config.asuIps);
        inConfig.GetNumbers("asu_ports", config.asuPorts);
        inConfig.Get("asu_local_ip", config.localIp);
        inConfig.Get("asu_name_prefix", config.asuNamePrefix);
        if (config.sharedClient) {
            std::vector<ssize_t> namespaceIds;
            inConfig.GetNumbers("kv_ns_ids", namespaceIds);
            for (auto id : namespaceIds) {
                config.kvNsIdsInRange &= id >= 0 && static_cast<std::uint64_t>(id) <=
                                                        std::numeric_limits<std::uint32_t>::max();
                config.kvNsIds.push_back(static_cast<std::uint32_t>(id));
            }
        } else {
            inConfig.GetNumbers("kv_ns_ids", config.kvNsIds);
        }
        inConfig.GetNumber("asu_wait_timeout_ms", config.waitTimeoutMs);
        inConfig.GetNumber("asu_query_timeout_ms", config.queryTimeoutMs);
        inConfig.GetNumber("asu_max_error_count", config.maxErrorCount);
        inConfig.GetNumber("asu_client_max_inflight_tasks", config.clientMaxInflightTasks);
        inConfig.Get("asu_use_batch_io_for_single_key", config.useBatchIoForSingleKey);
        inConfig.GetNumber("asu_transport_max_inflight_tasks", config.transportMaxInflightTasks);
        inConfig.GetNumber("asu_completion_poll_spin_limit", config.completionPollSpinLimit);
        inConfig.GetNumber("asu_max_inflight_bytes", config.maxInflightBytes);
        inConfig.GetNumbers("gpu_kv_buffer_addrs", config.gpuKvBufferAddrs);
        inConfig.GetNumbers("gpu_kv_buffer_sizes", config.gpuKvBufferSizes);
        inConfig.GetNumber("shard_size", config.shardSize);
        inConfig.GetNumber("block_size", config.blockSize);
        inConfig.GetNumber("device_id", config.deviceId);
        inConfig.Get("tensor_layout", config.tensorLayout);
        std::string providerBackend;
        if (TryGetStringLike(inConfig, "asu_trans_provider_backend", providerBackend)) {
            config.transProviderType = ParseTransProviderBackend(providerBackend);
        }
        if (config.transProviderType == kv::TransProviderType::AICPU && config.configPath.empty()) {
            inConfig.Get("asu_aicpu_hcomm_protocol", config.aicpuHcommProtocol);
            std::transform(config.aicpuHcommProtocol.begin(), config.aicpuHcommProtocol.end(),
                           config.aicpuHcommProtocol.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            inConfig.Get("asu_aicpu_local_addrs", config.aicpuLocalAddrs);
            if (inConfig.Contains("asu_aicpu_send_timeout_ms")) {
                std::uint64_t timeoutMs = 0;
                inConfig.GetNumber("asu_aicpu_send_timeout_ms", timeoutMs);
                config.aicpuSendTimeoutMs = timeoutMs;
            }
        }
        inConfig.Get("asu_fake_backend_path", config.fakeBackendPath);
        inConfig.GetNumber("asu_fake_backend_latency_ms", config.fakeBackendLatencyMs);
        inConfig.GetNumber("asu_fake_backend_worker_threads", config.fakeBackendWorkerThreads);
        inConfig.Get("asu_fake_backend_complete_immediately",
                     config.fakeBackendCompleteImmediately);
        inConfig.GetNumber("asu_shared_provider", config.sharedProviderMode);
        inConfig.Get("asu_sc", config.sc);
        ReadClientAttr(inConfig, "asu_router_type", "hash_table.type", config);
        ReadClientAttr(inConfig, "asu_ring_hash_virtual_node_count", "ring_hash.virtual_node_count",
                       config);
        ReadClientAttr(inConfig, "asu_maglev_table_size", "maglev.table_size", config);
        ReadClientAttr(inConfig, "asu_contiguous_block_affinity_block_count",
                       "contiguous_block_affinity.block_count", config);
        ReadClientAttr(inConfig, "asu_contiguous_block_affinity_full_spread_type",
                       "contiguous_block_affinity.full_spread_type", config);
        ReadClientAttr(inConfig, "asu_contiguous_block_affinity_dynamic_adjust_enabled",
                       "contiguous_block_affinity.dynamic_adjust_enabled", config);
        ReadClientAttr(inConfig, "asu_batch_topk_affinity_top_k", "batch_topk_affinity.top_k",
                       config);
        ReadClientAttr(inConfig, "asu_batch_topk_affinity_dynamic_adjust_enabled",
                       "batch_topk_affinity.dynamic_adjust_enabled", config);

        std::size_t tensorSize = 0;
        inConfig.GetNumber("tensor_size", tensorSize);
        if (tensorSize != 0) {
            if (config.shardSize != 0) {
                config.tensorSizes.assign(config.shardSize / tensorSize, tensorSize);
            }
        } else {
            inConfig.GetNumbers("tensor_size_list", config.tensorSizes);
        }
        return config;
    }

    void NormalizeAsuShardConfig(Config& config)
    {
        if (config.deviceId < 0 || config.tensorSizes.empty() || config.shardSize == 0 ||
            config.blockSize == 0) {
            return;
        }
        if (config.blockSize % config.shardSize != 0) { return; }

        const auto shardsPerBlock = config.blockSize / config.shardSize;
        std::size_t alignedShardSize = 0;
        for (auto& tensorSize : config.tensorSizes) {
            const auto alignedSize = AlignUp(tensorSize, kv::kAlignmentBytes);
            if (config.tensorLayout != "sglang_l1") { tensorSize = alignedSize; }
            alignedShardSize += alignedSize;
        }
        config.shardSize = alignedShardSize;
        config.blockSize = alignedShardSize * shardsPerBlock;
    }

    Status CheckConfig(const Config& config)
    {
        if (config.gpuKvBufferAddrs.size() != config.gpuKvBufferSizes.size()) {
            return Status::InvalidParam("GPU KV cache address/size list lengths differ");
        }
        for (std::size_t index = 0; index < config.gpuKvBufferAddrs.size(); ++index) {
            if (config.gpuKvBufferAddrs[index] == 0 || config.gpuKvBufferSizes[index] == 0 ||
                config.gpuKvBufferAddrs[index] >
                    static_cast<std::uintptr_t>(std::numeric_limits<ssize_t>::max()) ||
                config.gpuKvBufferSizes[index] >
                    static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
                return Status::InvalidParam("invalid GPU KV cache range at index({})", index);
            }
        }
        if (config.sharedProviderMode != 0 && config.sharedProviderMode != 1) {
            return Status::InvalidParam("asu_shared_provider must be 0 or 1");
        }
        if (config.mode != "client" && config.mode != "transport") {
            return Status::InvalidParam("invalid asu_mode({})", config.mode);
        }
        if (config.configPath.empty() && config.asuIds.empty()) {
            return Status::InvalidParam("invalid asu_ids");
        }
        if (std::any_of(config.asuIds.begin(), config.asuIds.end(),
                        [](ssize_t nodeId) { return nodeId < 0; })) {
            return Status::InvalidParam("asu_ids must not contain negative values");
        }
        auto sortedAsuIds = config.asuIds;
        std::sort(sortedAsuIds.begin(), sortedAsuIds.end());
        if (std::adjacent_find(sortedAsuIds.begin(), sortedAsuIds.end()) != sortedAsuIds.end()) {
            return Status::InvalidParam("asu_ids must not contain duplicate values");
        }
        if (config.mode == "transport") {
            if (config.configPath.empty() && config.asuIds.size() != 1) {
                return Status::InvalidParam("transport mode requires exactly one asu_id");
            }
            if (!config.asuIps.empty() && config.asuIps.size() != 1) {
                return Status::InvalidParam("transport mode requires at most one asu_ip");
            }
        }
        if (!config.asuIps.empty() && config.asuIps.size() != config.asuIds.size()) {
            return Status::InvalidParam("asu_ips size must match asu_ids size");
        }
        if (!config.asuIps.empty() && config.asuPorts.size() != config.asuIps.size()) {
            return Status::InvalidParam("asu_ports size must match asu_ips size");
        }
        if (std::any_of(config.asuPorts.begin(), config.asuPorts.end(), [](ssize_t port) {
                return port <= 0 ||
                       static_cast<std::uint64_t>(port) > std::numeric_limits<std::uint16_t>::max();
            })) {
            return Status::InvalidParam("asu_ports values must be in range [1, 65535]");
        }
        if (config.configPath.empty()) {
            const auto expectedKvNsCount = config.uniqueId.find("_fawa_") == std::string::npos
                                               ? std::size_t{1}
                                               : std::size_t{2};
            if (config.kvNsIds.size() != expectedKvNsCount) {
                return Status::InvalidParam("kv_ns_ids must contain exactly {} value(s)",
                                            expectedKvNsCount);
            }
        }
        if (config.transProviderType == kv::TransProviderType::UNSUPPORTED) {
            return Status::Unsupported();
        }
        if (config.transProviderType == kv::TransProviderType::AICPU && config.configPath.empty()) {
            const auto& protocol = config.aicpuHcommProtocol;
            if (protocol != "ubg" && protocol != "ubc_ctp" && protocol != "ub" &&
                protocol != "ub_ctp") {
                return Status::InvalidParam(
                    "asu_aicpu_hcomm_protocol must be ubg or ubc_ctp (ub/ub_ctp are CTP aliases)");
            }
            if (config.asuIps.empty() ||
                std::any_of(config.asuIps.begin(), config.asuIps.end(),
                            [](const std::string& address) { return address.empty(); })) {
                return Status::InvalidParam("AICPU requires a nonempty asu_ips entry for each ASU");
            }
            if (config.localIp.empty() &&
                std::all_of(config.aicpuLocalAddrs.begin(), config.aicpuLocalAddrs.end(),
                            [](const std::string& address) { return address.empty(); })) {
                return Status::InvalidParam("AICPU requires asu_aicpu_local_addrs or asu_local_ip");
            }
            if (config.aicpuSendTimeoutMs.has_value() &&
                (*config.aicpuSendTimeoutMs == 0 ||
                 *config.aicpuSendTimeoutMs > std::numeric_limits<std::uint32_t>::max())) {
                return Status::InvalidParam("asu_aicpu_send_timeout_ms must be in [1, UINT32_MAX]");
            }
        }
        if (config.transProviderType == kv::TransProviderType::FAKE && !config.configPath.empty()) {
            return Status::InvalidParam(
                "asu_trans_provider_backend=fake does not support asu_config_path");
        }
        if (config.maxErrorCount == 0 ||
            config.maxErrorCount > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidParam("asu_max_error_count must be in uint32 range and nonzero");
        }
        if (config.transProviderType == kv::TransProviderType::FAKE &&
            config.fakeBackendWorkerThreads == 0) {
            return Status::InvalidParam(
                "asu_fake_backend_worker_threads must be greater than zero");
        }
        if (config.clientMaxInflightTasks > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidParam("asu_client_max_inflight_tasks exceeds uint32 range");
        }
        if (config.transportMaxInflightTasks > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidParam("asu_transport_max_inflight_tasks exceeds uint32 range");
        }
        if (config.completionPollSpinLimit == 0 ||
            config.completionPollSpinLimit > std::numeric_limits<std::size_t>::max()) {
            return Status::InvalidParam(
                "asu_completion_poll_spin_limit must be a positive size_t value");
        }
        return CheckLayout(config);
    }

    Status CheckLayout(const Config& config)
    {
        if (!config.tensorLayout.empty() && config.tensorLayout != "mla" &&
            config.tensorLayout != "gqa" && config.tensorLayout != "hma" &&
            config.tensorLayout != "sglang_l1") {
            return Status::InvalidParam("invalid tensor_layout({})", config.tensorLayout);
        }
        if (config.waitTimeoutMs == 0) {
            return Status::InvalidParam("asu_wait_timeout_ms must be greater than zero");
        }
        if (config.queryTimeoutMs == 0) {
            return Status::InvalidParam("asu_query_timeout_ms must be greater than zero");
        }
        // Scheduler config check done
        if (config.deviceId < 0) { return Status::OK(); }

        if (config.tensorSizes.empty()) { return Status::InvalidParam("invalid tensor size"); }
        if (config.tensorLayout == "gqa" &&
            (config.tensorSizes.size() < 2 || config.tensorSizes.size() % 2 != 0)) {
            return Status::InvalidParam("invalid tensor size count({})", config.tensorSizes.size());
        }
        if (config.shardSize == 0) { return Status::InvalidParam("invalid shard size"); }
        if (config.blockSize == 0) { return Status::InvalidParam("invalid block size"); }
        if (config.blockSize > std::numeric_limits<std::uint32_t>::max()) {
            return Status::InvalidParam("block size exceeds uint32 offset range");
        }
        const auto tensorSum =
            std::accumulate(config.tensorSizes.begin(), config.tensorSizes.end(), std::size_t{0});
        if (tensorSum == 0 || tensorSum > config.shardSize) {
            return Status::InvalidParam("invalid shard size({})", config.shardSize);
        }
        if (config.blockSize % config.shardSize != 0) {
            return Status::InvalidParam("invalid block size({})", config.blockSize);
        }
        const auto shardsPerBlock = config.blockSize / config.shardSize;
        if (shardsPerBlock > 1 && config.tensorLayout == "gqa" && config.tensorSizes.size() != 2) {
            return Status::InvalidParam("invalid layerwise gqa tensor size count({})",
                                        config.tensorSizes.size());
        }
        return Status::OK();
    }

    std::unique_ptr<kv::KvClient> CreateClient(const Config& config)
    {
#ifdef ASU_BUILD_TESTS
        if (clientFactory_) { return clientFactory_(config); }
#endif
        return kv::CreateKvClient();
    }

    std::size_t ShardsPerBlock() const { return config_.blockSize / config_.shardSize; }

    std::vector<std::size_t> BuildMlaTensorOffsets(std::size_t shardIndex) const
    {
        std::vector<std::size_t> offsets(config_.tensorSizes.size());
        auto offset = shardIndex * config_.shardSize;
        for (std::size_t index = 0; index < config_.tensorSizes.size(); ++index) {
            offsets[index] = offset;
            offset += config_.tensorSizes[index];
        }
        return offsets;
    }

    std::vector<std::size_t> BuildSglangL1TensorOffsets(std::size_t shardIndex) const
    {
        std::vector<std::size_t> offsets(config_.tensorSizes.size());
        auto offset = shardIndex * config_.shardSize;
        for (std::size_t index = 0; index < config_.tensorSizes.size(); ++index) {
            offsets[index] = offset;
            offset += AlignUp(config_.tensorSizes[index], kv::kAlignmentBytes);
        }
        return offsets;
    }

    std::vector<std::size_t> BuildGqaTensorOffsets(std::size_t shardIndex) const
    {
        std::vector<std::size_t> offsets(config_.tensorSizes.size());
        const auto tensorCount = config_.tensorSizes.size();
        if (ShardsPerBlock() > 1) {  // layerwise case
            const auto numLayers = ShardsPerBlock();
            offsets[0] = shardIndex * config_.tensorSizes[0];
            offsets[1] = numLayers * config_.tensorSizes[0] + shardIndex * config_.tensorSizes[1];
            return offsets;
        }

        std::size_t keyBase = 0;  // non-layerwise case
        std::size_t keyPrefix = 0;
        std::size_t valuePrefix = 0;
        for (std::size_t index = 0; index < tensorCount; ++index) {
            if (index % 2 == 0) { keyBase += config_.tensorSizes[index]; }
        }
        for (std::size_t index = 0; index < tensorCount; ++index) {
            if (index % 2 == 0) {
                offsets[index] = keyPrefix;
                keyPrefix += config_.tensorSizes[index];
            } else {
                offsets[index] = keyBase + valuePrefix;
                valuePrefix += config_.tensorSizes[index];
            }
        }
        return offsets;
    }

    std::vector<std::size_t> BuildHmaTensorOffsets(std::size_t shardIndex) const
    {
        std::vector<std::size_t> offsets(config_.tensorSizes.size());
        auto offset = shardIndex * config_.shardSize;
        for (std::size_t index = 0; index < config_.tensorSizes.size(); ++index) {
            offsets[index] = offset;
            offset += config_.tensorSizes[index];
        }
        return offsets;
    }

    std::vector<std::size_t> BuildTensorOffsets(std::size_t shardIndex) const
    {
        switch (tensorLayout_) {
            case TensorLayout::MLA: return BuildMlaTensorOffsets(shardIndex);
            case TensorLayout::GQA: return BuildGqaTensorOffsets(shardIndex);
            case TensorLayout::HMA: return BuildHmaTensorOffsets(shardIndex);
            case TensorLayout::SGLANG_L1: return BuildSglangL1TensorOffsets(shardIndex);
        }
        throw std::logic_error("unhandled ASU tensor layout");
    }

    AsuStatus Query(const std::vector<kv::CacheKey>& keys, kv::QueryResult& result) const
    {
        kv::TaskId taskId = kv::kInvalidTaskId;
        const kv::IoOptions options{kvns_, {}};
        kv::TaskResult taskResult;
        auto status = Client()->QueryAsync(keys, taskId, options);
        if (!status.ok()) { return status; }
        status = Client()->Wait(taskId, config_.queryTimeoutMs, taskResult);
        if (taskResult.queryResult.has_value()) {
            result = std::move(*taskResult.queryResult);
        } else if (status.ok()) {
            return AsuStatus::Error(kv::StatusCode::INTERNAL_ERROR,
                                    "client query result is missing");
        }
        return status;
    }

    Expected<std::vector<uint8_t>> QueryBlocks(const Detail::BlockId* blocks, std::size_t num) const
    {
        std::vector<uint8_t> result(num, false);
        if (num == 0) { return result; }

        auto keys = BuildBlockKeys(blocks, num);
        kv::QueryResult queryResult;
        auto status = Query(keys, queryResult);
        if (status.code == AsuStatusCode::TIMEOUT) {
            RecordLookupTimeout();
            return result;
        }
        if (!status.ok()) {
            LogAsuStatus("query blocks", status);
            return ConvertStatus(status);
        }
        if (queryResult.exists.size() != keys.size()) {
            return Status::Error("ASU query result size mismatch");
        }

        for (std::size_t i = 0; i < num; ++i) { result[i] = queryResult.exists[i] != 0; }
        return result;
    }

    std::vector<kv::CacheKey> BuildBlockKeys(const Detail::BlockId* blocks, std::size_t num) const
    {
        std::vector<kv::CacheKey> keys;
        keys.reserve(num);
        for (std::size_t blockIndex = 0; blockIndex < num; ++blockIndex) {
            keys.emplace_back(MakeAsuKey(blocks[blockIndex]));
        }
        return keys;
    }

    Expected<std::vector<kv::KVBuffer>> BuildKvBuffers(const Detail::TaskDesc& task) const
    {
        std::vector<kv::KVBuffer> entries;
        entries.reserve(task.size() * config_.tensorSizes.size());

        for (const auto& shard : task) {
            if (shard.index >= ShardsPerBlock()) {
                return Status::InvalidParam("invalid shard index({})", shard.index);
            }
            if (shard.addrs.size() != config_.tensorSizes.size()) {
                return Status::InvalidParam("invalid tensor addr count({})", shard.addrs.size());
            }
            const auto tensorOffsets = BuildTensorOffsets(shard.index);
            const auto key = MakeAsuKey(shard.owner);
            for (std::size_t tensorIndex = 0; tensorIndex < shard.addrs.size(); ++tensorIndex) {
                // HLA uses null columns for cache types not owned by this group.
                // Keep the original column offsets when omitting those entries.
                if (shard.addrs[tensorIndex] == nullptr) { continue; }
                kv::KVBuffer entry;
                entry.key = key;
                entry.buffer.region.memoryType = kv::MemoryType::DEVICE;
                entry.buffer.region.addr =
                    reinterpret_cast<std::uint64_t>(shard.addrs[tensorIndex]);
                entry.buffer.region.size = config_.tensorSizes[tensorIndex];
                entry.buffer.region.deviceId = config_.deviceId;
                entry.buffer.handle = FindPersistentHandle(entry.buffer.region);
                if (entry.buffer.handle == kv::kInvalidMRHandle) {
                    return Status::Error("ASU KV buffer is outside registered persistent regions");
                }
                entry.offset = static_cast<std::uint32_t>(tensorOffsets[tensorIndex]);
                entries.emplace_back(std::move(entry));
            }
        }
        if (!task.empty() && entries.empty()) {
            return Status::InvalidParam("ASU KV task has no non-null buffers");
        }
        return entries;
    }

    void ShowConfig(const Config& config) const
    {
        UC_INFO("AsuStore.");
        UC_INFO("Set AsuStore::Mode to {}.", config.mode);
        UC_INFO("Set AsuStore::ConfigPath to {}.", config.configPath);
        UC_INFO("Set AsuStore::ClientId to {}.", config.clientId);
        UC_INFO("Set AsuStore::SharedClient to {}, nsid={}.", config.sharedClient, kvns_);
        UC_INFO("Set AsuStore::UseBatchIoForSingleKey to {}.", config.useBatchIoForSingleKey);
        UC_INFO("Set AsuStore::AsuIds to {}.", config.asuIds);
        UC_INFO("Set AsuStore::AsuIps to {}.", config.asuIps);
        UC_INFO("Set AsuStore::KvNsIds to {}.", config.kvNsIds);
        UC_INFO("Set AsuStore::ShardSize to {}.", config.shardSize);
        UC_INFO("Set AsuStore::BlockSize to {}.", config.blockSize);
        UC_INFO("Set AsuStore::TensorSizes to {}.", config.tensorSizes);
        UC_INFO("Set AsuStore::TensorLayout to {}.", config.tensorLayout);
        UC_INFO("Set AsuStore::DeviceId to {}.", config.deviceId);
        UC_INFO("Set AsuStore::TransProviderBackend to {}.",
                TransProviderBackendName(config.transProviderType));
        UC_INFO("Set AsuStore::FakeBackendPath to {}.", config.fakeBackendPath);
        UC_INFO("Set AsuStore::FakeBackendWorkerThreads to {}.", config.fakeBackendWorkerThreads);
        UC_INFO("Set AsuStore::FakeBackendCompleteImmediately to {}.",
                config.fakeBackendCompleteImmediately);
    }

    kv::MRHandle FindPersistentHandle(const kv::MemoryRegion& region) const
    {
        std::lock_guard<std::mutex> lock(persistentRegionsMu_);
        for (const auto& persistent : (shared_ ? shared_->regions : persistentRegions_)) {
            if (region.addr < persistent.region.addr || region.size > persistent.region.size) {
                continue;
            }
            const auto offset = region.addr - persistent.region.addr;
            if (offset <= persistent.region.size - region.size) { return persistent.handle; }
        }
        return kv::kInvalidMRHandle;
    }

    kv::KvClient* Client() const { return shared_ ? shared_->client.get() : client_.get(); }

    Config config_;
    TensorLayout tensorLayout_{TensorLayout::MLA};
    std::unique_ptr<kv::KvClient> client_;
    SharedContext* shared_{nullptr};
    std::string kvns_;
    mutable std::mutex persistentRegionsMu_;
    std::vector<kv::RegisteredMemory> persistentRegions_;
#ifdef ASU_BUILD_TESTS
    ClientFactory clientFactory_;
#endif
};

}  // namespace UC::AsuStore

extern "C" UC::StoreV1* MakeAsuStore() { return new UC::AsuStore::AsuStore(); }

extern "C" UCM_ASU_SHARED_EXPORT void* UcmAsuSharedCreateContext()
{
    return new (std::nothrow) UC::AsuStore::SharedContext;
}

extern "C" UCM_ASU_SHARED_EXPORT bool UcmAsuSharedCloseContext(void* context, char* error,
                                                               std::size_t capacity)
{
    auto& shared = *static_cast<UC::AsuStore::SharedContext*>(context);
    if (!shared.shutdown) {
        try {
            shared.shutdown = shared.client ? shared.client->Shutdown() : kv::Status::OK();
        } catch (const std::exception& ex) {
            shared.shutdown = kv::Status::Error(kv::StatusCode::INTERNAL_ERROR, ex.what());
        }
        if (shared.shutdown->ok()) { shared.owner.reset(); }
    }
    std::snprintf(error, capacity, "%s", shared.shutdown->message.c_str());
    return shared.shutdown->ok();
}

extern "C" UCM_ASU_SHARED_EXPORT void UcmAsuSharedDestroyContext(void* context)
{
    delete static_cast<UC::AsuStore::SharedContext*>(context);
}
