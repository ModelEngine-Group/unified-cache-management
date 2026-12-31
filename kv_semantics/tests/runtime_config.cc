// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <filesystem>
#include <fstream>
#include "config.h"
#include "runtime_test.h"

namespace {

using test::Slice;
using test::Wait;
namespace fs = std::filesystem;

void RoundTrip(const kv::KvClientConfig& config, const std::string& name,
               const std::string& identity = "config-test", std::size_t size = 512,
               std::uint32_t offset = 0)
{
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init(config).ok());
    std::vector<std::byte> data(2 * size);
    std::fill_n(data.begin(), size, std::byte{0x5a});
    const auto mr = test::Register(*sdk, data.data(), data.size());
    auto key = kv::CacheKey::FromString(identity);
    kv::TaskId task{};
    REQUIRE(sdk->StoreAsync(name, {Slice(mr, key, 0, size, offset)}, task).ok());
    Wait(*sdk, task);
    REQUIRE(sdk->QueryAsync(name, {key}, task).ok());
    REQUIRE(Wait(*sdk, task).queryResult->matchedKeyCount == 1);
    REQUIRE(sdk->LoadAsync(name, {Slice(mr, key, size, size, offset)}, task).ok());
    Wait(*sdk, task);
    REQUIRE(std::equal(data.begin(), data.begin() + size, data.begin() + size));
    REQUIRE(sdk->DeleteAsync(name, {key}, task).ok());
    Wait(*sdk, task);
    REQUIRE(sdk->QueryAsync(name, {key}, task).ok());
    REQUIRE(Wait(*sdk, task).queryResult->matchedKeyCount == 0);
    REQUIRE(sdk->UnregisterRegions({mr}).ok());
    REQUIRE(sdk->Shutdown().ok());
}

void Examples()
{
    kv::KvClientConfig config;
    REQUIRE(kv::KvClientConfig::LoadFromFile("examples/cpu_roce.cfg", config).ok());
    kvclient::RuntimeConfig parsed;
    REQUIRE(kvclient::ParseConfig(config, parsed).ok());
    REQUIRE(parsed.providerType == kv::TransProviderType::CPU_ROCE &&
            parsed.connection.sources.size() == 1);
    REQUIRE(config.transportConfigs.at(0).providerType == kv::TransProviderType::CPU_ROCE);
    REQUIRE(config.attrs.at("provider.type") == "cpu_roce");
    REQUIRE(parsed.connection.sources.front().gidIndex == 3);
    REQUIRE(parsed.view.staticView.nodeViews.at(1).endpoints.front().port == 8001);
    REQUIRE(kv::KvClientConfig::LoadFromFile("examples/host.cfg", config).ok());
    RoundTrip(config, "demo");
    REQUIRE(kv::KvClientConfig::LoadFromFile("examples/host-flat.conf", config).ok());
    REQUIRE(config.transportConfigs.size() == 2);
    RoundTrip(config, "demo", "example-key", 8);

    auto direct = test::Config(2, "demo");
    direct.attrs.erase("provider.type");  // The SDK transport entries explicitly select FAKE.
    direct.attrs["hash_table.type"] = "BATCH_TOPK_AFFINITY";
    direct.attrs["batch_topk_affinity.top_k"] = "2";
    REQUIRE(kvclient::ParseConfig(direct, parsed).ok());
    REQUIRE(parsed.view.routing.type == kvclient::RouterType::BatchTopKAffinity);
    REQUIRE(parsed.view.routing.topK == 2);
    RoundTrip(direct, "demo");
}

void FlatFiles(const fs::path& path)
{
    kv::KvClientConfig config;
    // Resolve the sample's view relative to the standalone working directory.
    std::ifstream source("kv_test/kv_test.conf");
    std::string line;
    std::string contents;
    while (std::getline(source, line)) {
        if (line.rfind("view.config_path=", 0) == 0) {
            line = "view.config_path=kv_test/kv_client_view.conf";
        }
        contents += line + '\n';
    }
    REQUIRE(source.eof());
    std::ofstream(path) << contents;
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).code == kv::StatusCode::UNSUPPORTED);
    const std::string backend = "transport.provider_type=AIV";
    const auto pos = contents.find(backend);
    REQUIRE(pos != std::string::npos);
    contents.replace(pos, backend.size(), "transport.provider_type=FAKE");
    std::ofstream(path) << contents;
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).ok());
    REQUIRE(config.transportConfigs.size() == 1 && config.transportConfigs[0].nodeId == 1);
    REQUIRE(config.transportConfigs[0].endpoints.at(0).port == 19001);
    kvclient::RuntimeConfig parsed;
    REQUIRE(kvclient::ParseConfig(config, parsed).ok());
    REQUIRE(parsed.view.virtualNodes == 128 && parsed.providerType == kv::TransProviderType::FAKE);
    RoundTrip(config, "tenantA_group0_pp0");

    std::ofstream(path)
        << "provider.type=aiv_roce\ntransport.provider_type=NPU-RoCE\ntransport.device_id=3\n"
           "transport.asu_ids=1\nasu_info.1=127.0.0.1:19001\nkvns=demo\n";
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).ok());
    REQUIRE(config.attrs.at("provider.type") == "aiv_roce");
    REQUIRE(config.transportConfigs.at(0).providerType == kv::TransProviderType::AIV_ROCE);
    REQUIRE(config.transportConfigs.at(0).deviceId == 3);
    REQUIRE(kvclient::ParseConfig(config, parsed).ok() && parsed.deviceId == 3);
    auto direct = config;
    direct.attrs.erase("transport.device_id");
    direct.transportConfigs.at(0).deviceId = 5;
    REQUIRE(kvclient::ParseConfig(direct, parsed).ok() && parsed.deviceId == 5);
    direct.attrs["transport.device_id"] = "4";
    REQUIRE(kvclient::ParseConfig(direct, parsed).code == kv::StatusCode::INVALID_ARGUMENT);
#ifndef KVCLIENT_ENABLE_AIV_ROCE
    REQUIRE(kv::CreateKvClient()->Init(config).code == kv::StatusCode::UNSUPPORTED);
#endif

    // The external store plugin supplies the tenant and its size in the client file.
    std::ofstream(path) << "transport.provider_type=FAKE\ntransport.asu_ids=1\n"
                           "view.config_path=kv_test/kv_client_view.conf\n"
                           "client.namespace_value_sizes=tenant:1024\nwait_timeout_ms=5000\n";
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).ok());
    RoundTrip(config, "tenant", "plugin-key", 1024);
    std::ofstream(path) << "transport.asu_ids=2\nview.config_path=kv_test/kv_client_view.conf\n"
                           "kvns=tenant\n";
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).code ==
            kv::StatusCode::INVALID_ARGUMENT);
    REQUIRE(config.transportConfigs[0].nodeId == 1);
}

void ModelFile(const fs::path& path)
{
    std::ofstream(path) << "provider.type=FAKE\nsge.group.capacity=32\nmax.inflight.wqe=32\n"
                           "wait_timeout_ms=5000\nkvns=cache_indexer_pp0\n"
                           "client.enable_offset_mapping=true\ninference.engine=sglang\n"
                           "model.name=glm-5.2\nmodel.base_kvns=cache\nmodel.block_size=64\n"
                           "model.kv_cache_dtype=fp8_e4m3\nmodel.indexer_kv_dtype=fp8_e4m3\n";
    kv::KvClientConfig config;
    REQUIRE(kv::KvClientConfig::LoadFromFile(path, config).ok());
    RoundTrip(config, "cache", "model_block_cp0_pp0_indexer", 8448, 16896);
}

}  // namespace

int main()
{
    Examples();
    auto dir = (fs::temp_directory_path() / "kvclient-config-roundtrip-XXXXXX").string();
    REQUIRE(mkdtemp(dir.data()));
    const auto path = fs::path(dir) / "client.cfg";
    FlatFiles(path);
    ModelFile(path);
    REQUIRE(fs::remove(path) && fs::remove(dir));
}
