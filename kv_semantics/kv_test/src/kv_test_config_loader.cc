#include "kv_test_config_loader.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include "kv_runtime_proxy.h"
#include "kv_test_config_helpers.h"

namespace kv::bench {

namespace {

constexpr int kExitInvalidArgument = 1;
constexpr const char* kConfigPathEnvVar = "KV_TEST_CONFIG";
constexpr std::uint64_t kMaxBenchIoSizeBytes = 0xFFFFFF;

std::string Trim(const std::string& value)
{
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) { return ""; }
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::string NormalizeKey(std::string key)
{
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return key;
}

std::uint64_t ParseUint64(const std::string& value)
{
    std::size_t parsed{0};
    const auto result = std::stoull(value, &parsed, 0);
    if (parsed != value.size()) { throw std::invalid_argument("invalid unsigned integer"); }
    return result;
}

std::uint32_t ParseUint32(const std::string& value)
{
    const auto result = ParseUint64(value);
    if (result > std::numeric_limits<std::uint32_t>::max()) {
        throw std::out_of_range("uint32 overflow");
    }
    return static_cast<std::uint32_t>(result);
}

bool ParseBool(std::string value)
{
    value = NormalizeKey(value);
    if (value == "1" || value == "true") { return true; }
    if (value == "0" || value == "false") { return false; }
    throw std::invalid_argument("invalid boolean");
}

std::unordered_map<std::string, std::string> LoadKeyValueFile(const std::string& configPath,
                                                              Status& status)
{
    std::ifstream configFile{configPath};
    if (!configFile.is_open()) {
        status = Status::Error(kExitInvalidArgument,
                               "failed to open kv-test config, path=" + configPath);
        return {};
    }

    std::unordered_map<std::string, std::string> values;
    std::string line;
    while (std::getline(configFile, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') { continue; }

        const auto pos = line.find('=');
        if (pos == std::string::npos) { continue; }

        const auto key = NormalizeKey(Trim(line.substr(0, pos)));
        const auto value = Trim(line.substr(pos + 1));
        if (!key.empty()) { values[key] = value; }
    }

    status = Status::Success();
    return values;
}

bool GetStringValue(const std::unordered_map<std::string, std::string>& values,
                    const std::string& key, std::string& result)
{
    const auto iter = values.find(NormalizeKey(key));
    if (iter == values.end()) { return false; }
    result = iter->second;
    return true;
}

bool GetUint64Value(const std::unordered_map<std::string, std::string>& values,
                    const std::string& key, std::uint64_t& result)
{
    const auto iter = values.find(NormalizeKey(key));
    if (iter == values.end()) { return false; }
    result = ParseUint64(iter->second);
    return true;
}

bool GetUint32Value(const std::unordered_map<std::string, std::string>& values,
                    const std::string& key, std::uint32_t& result)
{
    const auto iter = values.find(NormalizeKey(key));
    if (iter == values.end()) { return false; }
    result = ParseUint32(iter->second);
    return true;
}

bool GetStringAny(const std::unordered_map<std::string, std::string>& values,
                  const std::vector<std::string>& keys, std::string& result)
{
    for (const auto& key : keys) {
        if (GetStringValue(values, key, result)) { return true; }
    }
    return false;
}

bool GetUint64Any(const std::unordered_map<std::string, std::string>& values,
                  const std::vector<std::string>& keys, std::uint64_t& result)
{
    for (const auto& key : keys) {
        if (GetUint64Value(values, key, result)) { return true; }
    }
    return false;
}

bool GetUint32Any(const std::unordered_map<std::string, std::string>& values,
                  const std::vector<std::string>& keys, std::uint32_t& result)
{
    for (const auto& key : keys) {
        if (GetUint32Value(values, key, result)) { return true; }
    }
    return false;
}

Status ToKvTestConfigStatus(const kv::Status& status)
{
    if (status.ok()) { return Status::Success(); }
    return Status::Error(kExitInvalidArgument,
                         "failed to load asu client config: " + status.message);
}

}  // namespace

Status KvTestConfigLoader::ResolveConfigPath(const std::string& configPath,
                                             std::string& resolvedPath) const
{
    if (!configPath.empty()) {
        resolvedPath = configPath;
        return Status::Success();
    }

    const char* envValue = std::getenv(kConfigPathEnvVar);
    if (envValue != nullptr && envValue[0] != '\0') {
        resolvedPath = envValue;
        return Status::Success();
    }

    return Status::Error(kExitInvalidArgument,
                         "missing config path: set KV_TEST_CONFIG or pass --configpath");
}

Status KvTestConfigLoader::Load(const std::string& configPath, KvTestConfig& config) const
{
    config.behavior = ToolBehaviorConfig{};
    config.hcommProtocolMapping = HcommProtocolMapping{};
    config.bench = BenchConfig{};
    config.output = OutputConfig{};
    config.fakeBackend = KvTestFakeBackendConfig{};
    config.asuRuntime = AsuRuntimeLibraryConfig{};
    config.kvns.clear();
    config.keyPrefix.clear();
    config.seed = 0;
    config.valueSize = 0;
    config.count = 0;
    config.memoryMaxBytes = kDefaultMemoryMaxBytes;

    Status status;
    auto values = LoadKeyValueFile(configPath, status);
    if (!status.Ok()) { return status; }

    try {
        GetStringAny(
            values,
            {"asu.client_library_path", "asu.client.library_path", "asu_client.library_path"},
            config.asuRuntime.clientLibraryPath);
        GetStringAny(values,
                     {"asu.transport_library_path", "asu.transport.library_path",
                      "asu_transport.library_path"},
                     config.asuRuntime.transportLibraryPath);

        status = AsuRuntimeProxy::Instance().Load(config.asuRuntime);
        if (!status.Ok()) { return status; }

        auto asuStatus =
            AsuRuntimeProxy::Instance().LoadKvClientConfig(configPath, config.asuClientConfig);
        status = ToKvTestConfigStatus(asuStatus);
        if (!status.Ok()) { return status; }

        GetStringAny(values, {"fake_backend.path", "fakebackend.path"},
                     config.fakeBackend.storePath);
        GetUint64Any(values,
                     {"fake_backend.latency_us", "fakebackend.latency_us", "fake_backend.latencyus",
                      "fakebackend.latencyus"},
                     config.fakeBackend.latencyUs);
        GetUint64Any(values, {"fake_backend.worker_threads", "fakebackend.worker_threads"},
                     config.fakeBackend.workerThreads);
        std::string completeImmediately;
        if (GetStringAny(values,
                         {"fake_backend.complete_immediately", "fakebackend.complete_immediately"},
                         completeImmediately)) {
            config.fakeBackend.completeImmediately = ParseBool(completeImmediately);
        }

        GetStringAny(values, {"kv.key_prefix"}, config.keyPrefix);

        GetUint64Any(values, {"kv.value_size"}, config.valueSize);
        GetUint64Any(values, {"kv.seed"}, config.seed);
        GetUint64Any(values, {"kv.count"}, config.count);

        GetUint64Any(values, {"limits.memory_max_bytes"}, config.memoryMaxBytes);

        GetUint64Any(values, {"bench.io_size"}, config.bench.ioSize);
        GetUint64Any(values, {"bench.io_interval_us"}, config.bench.ioIntervalUs);
        GetUint32Any(values, {"bench.concurrency"}, config.bench.concurrency);
        GetUint64Any(values, {"bench.duration_sec"}, config.bench.durationSec);
        GetUint64Any(values, {"bench.io_count"}, config.bench.ioCount);
        GetUint64Any(values, {"bench.warmup_sec"}, config.bench.warmupSec);
        GetUint32Any(values, {"bench.read_ratio"}, config.bench.readRatio);
        GetUint32Any(values, {"bench.write_ratio"}, config.bench.writeRatio);
        GetUint32Any(values, {"bench.batch_size"}, config.bench.batchSize);

        GetStringAny(values, {"output.path"}, config.output.path);
        GetUint64Any(values, {"output.realtime_file_max_bytes"},
                     config.output.realtimeFileMaxBytes);

        std::string metricsEnabled;
        if (GetStringAny(values, {"metrics.enabled"}, metricsEnabled)) {
            config.metrics.enabled = ParseBool(metricsEnabled);
        }
        GetStringAny(values, {"metrics.config_path", "metrics.definition_path"},
                     config.metrics.definitionPath);
        GetStringAny(values, {"metrics.listen_address"}, config.metrics.listenAddress);
        GetStringAny(values, {"metrics.path"}, config.metrics.path);
        GetUint32Any(values, {"metrics.aggregation_interval_ms"},
                     config.metrics.aggregationIntervalMs);
        GetUint32Any(values, {"metrics.shutdown_grace_ms"}, config.metrics.shutdownGraceMs);

        std::uint32_t metricsPort = config.metrics.port;
        if (GetUint32Any(values, {"metrics.port"}, metricsPort)) {
            if (metricsPort == 0 || metricsPort > std::numeric_limits<std::uint16_t>::max()) {
                throw std::out_of_range("metrics.port must be in [1, 65535]");
            }
            config.metrics.port = static_cast<std::uint16_t>(metricsPort);
        }
        if (config.metrics.enabled && config.metrics.listenAddress.empty()) {
            throw std::invalid_argument("metrics.listen_address must not be empty");
        }
        if (config.metrics.enabled && config.metrics.aggregationIntervalMs == 0) {
            throw std::invalid_argument("metrics.aggregation_interval_ms must be greater than 0");
        }
        if (config.metrics.enabled &&
            (config.metrics.path.empty() || config.metrics.path.front() != '/')) {
            throw std::invalid_argument("metrics.path must start with '/'");
        }
    } catch (const std::exception& e) {
        return Status::Error(kExitInvalidArgument,
                             "invalid kv-test config value in " + configPath + ": " + e.what());
    }

    return Status::Success();
}

Status KvTestConfigLoader::MergeCommandOptions(const CommandOptions& options,
                                               KvTestConfig& config) const
{
    if (options.seed != 0) { config.seed = options.seed; }
    if (options.count != 0) { config.count = options.count; }
    if (options.valueSize != 0) {
        config.valueSize = options.valueSize;
        if (options.command == CommandType::BENCH) { config.bench.ioSize = options.valueSize; }
    }
    if (options.batchSize != 0) { config.bench.batchSize = options.batchSize; }
    if (options.timeoutMs != 0) {
        config.asuClientConfig.defaultWaitTimeoutMs = options.timeoutMs;
        config.asuClientConfig.timeoutMs = options.timeoutMs;
        for (auto& transportConfig : config.asuClientConfig.transportConfigs) {
            transportConfig.timeoutMs = options.timeoutMs;
        }
    }
    if (!options.outputPath.empty()) { config.output.path = options.outputPath; }

    if (options.benchOp != BenchOpType::UNKNOWN) { config.bench.op = options.benchOp; }
    if (options.concurrency != 0) { config.bench.concurrency = options.concurrency; }
    if (options.durationSec != 0) {
        config.bench.durationSec = options.durationSec;
        config.bench.ioCount = 0;
    }
    if (options.ioCount != 0) { config.bench.ioCount = options.ioCount; }
    if (options.warmupSec != 0) { config.bench.warmupSec = options.warmupSec; }
    if (options.readRatio != 0) { config.bench.readRatio = options.readRatio; }
    if (options.writeRatio != 0) { config.bench.writeRatio = options.writeRatio; }

    const bool hasExplicitKeys = !options.keys.empty() || !options.keysFile.empty() ||
                                 options.keyStartSet || options.keyEndSet;
    if (config.count != 0 && config.keyPrefix.empty() && !hasExplicitKeys) {
        return Status::Error(kExitInvalidArgument,
                             "kv.key_prefix is required when count-based key generation is used");
    }
    if (config.count != 0 && config.valueSize == 0 && options.command != CommandType::DELETE &&
        options.command != CommandType::EXIST) {
        return Status::Error(kExitInvalidArgument,
                             "kv.value_size is required when count-based value generation is used");
    }
    if (options.command == CommandType::BENCH && config.bench.ioSize == 0) {
        config.bench.ioSize = config.valueSize;
    }
    if (options.command == CommandType::BENCH && config.bench.ioSize > kMaxBenchIoSizeBytes) {
        return Status::Error(kExitInvalidArgument,
                             "bench.io_size exceeds protocol 24-bit length limit");
    }

    if (HasFakeProvider(config) && !config.fakeBackend.completeImmediately) {
        const auto size =
            options.command == CommandType::BENCH ? config.bench.ioSize : config.valueSize;
        std::string kvns;
        for (const auto& [name, bytes] : config.asuClientConfig.namespaceValueSizes) {
            if (bytes != size) { continue; }
            // NOTE: kv-test selects a namespace by value size. Merge namespaces with the
            // same value size into a single entry in the kv-test configuration.
            if (!kvns.empty()) {
                return Status::Error(kExitInvalidArgument,
                                     "multiple namespaces match " + std::to_string(size));
            }
            kvns = name;
        }
        if (kvns.empty()) {
            return Status::Error(kExitInvalidArgument,
                                 "no matching namespace for " + std::to_string(size));
        }
        config.kvns = kvns;
    }
    return Status::Success();
}

}  // namespace kv::bench
