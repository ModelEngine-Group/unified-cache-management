// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <filesystem>
#include <fstream>
#include "config.h"
#include "key_resolver.h"
#include "kv_client_instance.h"
#include "test_check.h"

using namespace kvclient;
using namespace std::chrono_literals;

namespace {

void KeyIdentity()
{
    auto generic = kv::CreateDefaultKeyResolver({});
    auto vllm = kv::CreateDefaultKeyResolver({kv::InferenceEngine::VLLM_ASCEND});
    auto sglang = kv::CreateDefaultKeyResolver({kv::InferenceEngine::SGLANG});
    kv::ResolvedCacheKey plain{}, parsed{};
    REQUIRE(generic->Resolve(CacheKey::FromString("abc"), "ns", plain).ok());
    // XXH64("abc", 5381) in the SDK's little-endian byte order.
    constexpr unsigned char golden[] = {0x1f, 0x45, 0x73, 0xc6, 0xb5, 0xc1, 0xd1, 0x19};
    static_assert(sizeof(golden) == sizeof(BinaryKey));
    for (std::size_t i = 0; i < sizeof(golden); ++i) {
        REQUIRE(plain.keyBytes[i] == std::byte{golden[i]});
    }
    REQUIRE(vllm->Resolve(CacheKey::FromString("abc@pp_rank:0@group:7"), "ns", parsed).ok());
    REQUIRE(parsed.keyBytes == plain.keyBytes &&
            parsed.gnsid == kv::HashNamespace("ns_group7_pp0"));
    auto saved = parsed;
    for (auto key : {"abc@group:x", "abc@group:0@group:1", "abc@pp_rank:4294967296"}) {
        REQUIRE(vllm->Resolve(CacheKey::FromString(key), "ns", parsed).code ==
                StatusCode::INVALID_ARGUMENT);
        REQUIRE(parsed.keyBytes == saved.keyBytes && parsed.gnsid == saved.gnsid);
    }
    REQUIRE(generic->Resolve(CacheKey::FromString("id_cp1"), "ns", plain).ok());
    REQUIRE(sglang->Resolve(CacheKey::FromString("id_cp1_pp3_kv_pool"), "ns", parsed).ok());
    REQUIRE(parsed.keyBytes == plain.keyBytes &&
            parsed.gnsid == kv::HashNamespace("ns_kv_pool_pp3"));
    for (auto key : {"x_cp0_pp1", "x_cp0_pp1_", "x_cp0_pp-1_pool"}) {
        REQUIRE(sglang->Resolve(CacheKey::FromString(key), "ns", parsed).code ==
                StatusCode::INVALID_ARGUMENT);
    }
    REQUIRE(sglang->Resolve(CacheKey::FromString("id_cp1"), "ns", parsed).ok());
    REQUIRE(parsed.keyBytes == plain.keyBytes && parsed.gnsid == plain.gnsid);
}

void LimitsAndErrors()
{
    kv::KvClientConfig input;
    RuntimeConfig out;
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.view.staticView.kvnsViews.count(kv::HashNamespace("")) == 1);
    input.attrs["kvns"] = "ns";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.providerType == kv::TransProviderType::FAKE && out.io.sgesPerGroup == 1024);
    REQUIRE(out.connection.snapshotCapacity == 4 && !out.connection.adminQp);
    REQUIRE(out.view.mode == ViewMode::Static && out.view.staticView.nodeViews.count(1));
    input.attrs.erase("kvns");
    for (auto role : {"Local-Slaver", "Remote-Slaver"}) {
        input.attrs["role"] = role;
        REQUIRE(ParseConfig(input, out).ok());
        REQUIRE(out.view.mode == ViewMode::Dynamic && out.view.sources.empty());
        REQUIRE(out.view.role == (role[0] == 'L' ? ViewRole::LocalSlaver : ViewRole::RemoteSlaver));
    }
    input.transportConfigs.resize(2);
    for (auto& node : input.transportConfigs) {
        node.nodeId = 2;
        node.providerType = kv::TransProviderType::FAKE;
    }
    input.transportConfigs[1].attrs["node.type"] = "M900";
    input.attrs.clear();
    input.attrs["kvns"] = "ns";
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    input.transportConfigs[1].attrs.clear();
    input.transportConfigs[1].providerType = kv::TransProviderType::AIV_UB;
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    input.transportConfigs[0].providerType = kv::TransProviderType::AIV_UB;
    REQUIRE(ParseConfig(input, out).code == StatusCode::UNSUPPORTED);
    input.attrs["transport.provider_type"] = "CPU-RoCE";
    REQUIRE(ParseConfig(input, out).ok() && out.providerType == kv::TransProviderType::CPU_ROCE);
    input.attrs["provider.type"] = "cpu_roce";
    REQUIRE(ParseConfig(input, out).ok() && out.providerType == kv::TransProviderType::CPU_ROCE);
    input.attrs["transport.provider_type"] = "AIV";
    input.attrs["provider.type"] = "aiv_roce";
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    input.attrs.erase("transport.provider_type");
    REQUIRE(ParseConfig(input, out).ok() && out.providerType == kv::TransProviderType::AIV_ROCE);
    input.attrs["provider.type"] = "cuda_roce";
    REQUIRE(ParseConfig(input, out).code == StatusCode::UNSUPPORTED);
    input.attrs["provider.type"] = "cpu_roce";
    input.attrs["memory.type"] = "cuda";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.memoryBackend.type == kvclient::MemoryBackendType::CUDA);
    input.attrs["memory.type"] = "ascend";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.memoryBackend.type == kvclient::MemoryBackendType::ASCEND);
    input.attrs["memory.device.type"] = "a3";
    REQUIRE(ParseConfig(input, out).ok() &&
            out.memoryBackend.ascendDevice == kvclient::AscendDeviceType::A3);
    input.attrs["memory.type"] = "invalid";
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    input.attrs.erase("memory.type");
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    input.attrs.erase("memory.device.type");
    input.attrs.erase("provider.type");
    for (auto& node : input.transportConfigs) {
        node.providerType = kv::TransProviderType::CPU_ROCE;
    }
    REQUIRE(ParseConfig(input, out).ok() && out.providerType == kv::TransProviderType::CPU_ROCE);
    input.transportConfigs.clear();
    input.attrs = {
        {"provider.type",           "CPU-RoCE"},
        {"kvns",                    "ns"      },
        {"max.inflight.node",       "-1"      },
        {"qp.num",                  "256"     },
        {"busy.duration.s",         "0"       },
        {"keepalive.timeout.s",     "0"       },
        {"sge.group.capacity",      "32"      },
        {"reconnection.interval.s", "2,3"     }
    };
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.providerType == kv::TransProviderType::CPU_ROCE && out.io.maxInflightNode == -1);
    REQUIRE(out.io.sgesPerGroup == 32);
    REQUIRE(out.io.busyDuration == 0s && out.connection.keepAliveTimeout == 0s);
    REQUIRE(out.connection.dataQps == 256 && out.connection.reconnectDelays.back() == 3s);
    input.attrs["admin.qp"] = "1";
    REQUIRE(ParseConfig(input, out).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(!out.connection.adminQp);
    input.attrs["provider.type"] = "NPU-RoCE";
    input.attrs["qp.num"] = "255";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.providerType == kv::TransProviderType::AIV_ROCE && out.connection.adminQp);
    input.attrs["memory.device.type"] = "a3";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.memoryBackend.type == kvclient::MemoryBackendType::ASCEND &&
            out.memoryBackend.ascendDevice == kvclient::AscendDeviceType::A3);
    input.attrs["memory.device.type"] = "a2";
    REQUIRE(ParseConfig(input, out).ok());
    REQUIRE(out.memoryBackend.ascendDevice == kvclient::AscendDeviceType::A2);
    input.attrs.erase("memory.device.type");

    for (const auto& entry : std::vector<std::pair<std::string, std::string>>{
             {"admin.qp",                "2"             },
             {"qp.num",                  "0"             },
             {"tos",                     "256"           },
             {"priority",                "8"             },
             {"max.inflight.node",       "0"             },
             {"max.inflight.node",       "-2"            },
             {"max.inflight.wqe",        "0"             },
             {"io.send.core.num",        "0"             },
             {"batch.io.num",            "1x"            },
             {"busy.duration.s",         "-1"            },
             {"sge.group.capacity",      "31"            },
             {"sge.group.capacity",      "1025"          },
             {"snapshot.capacity",       "0"             },
             {"provider.type",           "other"         },
             {"srcIpConfig",             "a,1,slaver,0,1"},
             {"srcIpConfig",             "a,1,master,0,0"},
             {"srcIpConfig",             "a,1,bad,0,1"   },
             {"reconnection.interval.s", "10,0"          },
             {"reconnection.interval.s", ""              },
             {"role",                    "bad"           },
             {"node.type",               "other"         },
             {"view.server.type",        "unknown"       },
             {"view.mode",               "2"             }
    }) {
        kv::KvClientConfig invalid;
        invalid.attrs["kvns"] = "ns";
        invalid.attrs.emplace(entry.first, entry.second);
        REQUIRE(ParseConfig(invalid, out).code == StatusCode::INVALID_ARGUMENT);
        REQUIRE(out.providerType == kv::TransProviderType::AIV_ROCE);
    }
    input = {};
    input.attrs["kvns"] = "ns";
    input.maxInflightTasks = 0;
    REQUIRE(ParseConfig(input, out).ok());
    input.enableOffsetMapping = true;
    REQUIRE(ParseConfig(input, out).ok());
    input.enableOffsetMapping = false;
    input.sharedProviderMode = kv::SharedProviderMode::SHARED;
    REQUIRE(ParseConfig(input, out).code == StatusCode::UNSUPPORTED);
    REQUIRE(kv::Init({}, {}).code == StatusCode::UNSUPPORTED);
}

void ConfigFiles()
{
    namespace fs = std::filesystem;
    auto dir = (fs::temp_directory_path() / "kvclient-config-XXXXXX").string();
    REQUIRE(mkdtemp(dir.data()));
    const fs::path root(dir);
    const auto file = root / "host.cfg";
    const auto ip = root / "ip.cfg";
    auto write = [](const fs::path& path, const std::string& data) {
        std::ofstream out(path);
        out << data;
        out.close();
        REQUIRE(out.good());
    };
    kv::KvClientConfig cfg;
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).code == StatusCode::NOT_FOUND);
    write(ip,
          "srcIpConfig=a,1,master,0,1\nsrcIpConfig=b,2,slaver,1,2\n"
          "[DstConfig]\ndstIpConfig=c,3,7\ndstIpConfig=d,4,7\nkvns=alpha,beta\nnode.type=M900\n");
    write(file,
          " # standalone\nip.config.path = ip.cfg\nclient.client_id = test # comment\n"
          "client.max_inflight_tasks=17\nwait_timeout_ms=300\nsge.group.capacity=33\n"
          "client.namespace_value_sizes=alpha:512,beta:1024\ninference.engine=sglang\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(cfg.clientId == "test" && cfg.maxInflightTasks == 17 &&
            cfg.defaultWaitTimeoutMs == 300);
    REQUIRE(cfg.namespaceValueSizes.at("beta") == 1024);
    REQUIRE(cfg.keyResolution.engine == kv::InferenceEngine::SGLANG);
    RuntimeConfig settings;
    REQUIRE(ParseConfig(cfg, settings).ok());
    REQUIRE(settings.io.sgesPerGroup == 33);
    const auto& sources = settings.connection.sources;
    REQUIRE(sources.size() == 2 && sources[0].role == SourceRole::Primary);
    REQUIRE(sources[1].role == SourceRole::Standby && sources[1].gidIndex == 1);
    const auto& view = settings.view.staticView;
    REQUIRE(view.nodeViews.size() == 1 && view.nodeViews.at(7).endpoints.size() == 2);
    REQUIRE(view.nodeViews.at(7).nodeType == Target::M900);
    REQUIRE(view.kvnsViews.at(kv::HashNamespace("alpha")) == std::vector<NodeId>{7});
    write(ip, "ip.config.path=host.cfg\n");
    for (auto bad :
         {"ip.config.path=ip.cfg", "bad", "a=", "[DstConfig]\nkvns=alpha", "inference.engine=other",
          "client.namespace_value_sizes=a:1,a:2", "dstIpConfig=a,1", "dstIpConfig=a,65536,1"}) {
        write(file, bad);
        REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).code == StatusCode::INVALID_ARGUMENT);
        REQUIRE(cfg.clientId == "test" && cfg.transportConfigs.size() == 2);
    }
    write(file,
          "view.master.file=master\n[CephMonitor]\nview.server.name=A\nview.file=a\n"
          "[Native]\nview.server.name=B\nview.server.ips=b,c\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(ParseConfig(cfg, settings).ok());
    REQUIRE(settings.view.mode == ViewMode::Dynamic && settings.view.masterFile == root / "master");
    const auto& dynamic = settings.view.sources;
    REQUIRE(dynamic.size() == 2 && dynamic[0].target == Target::M800 &&
            dynamic[1].target == Target::M900);
    REQUIRE(dynamic[0].seeds.at(0).attrs.at("view.file") == root / "a");
    REQUIRE(dynamic[1].seeds.size() == 2 && dynamic[0].id != dynamic[1].id);
    write(file, "kvns=ns\ninference.engine=vllm_ascend\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(cfg.keyResolution.engine == kv::InferenceEngine::VLLM_ASCEND);
    write(file, "kvns=ns\ninference.engine=generic\nclient.maxInflightTasks=0\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(cfg.keyResolution.engine == kv::InferenceEngine::GENERIC && cfg.maxInflightTasks == 0);
    write(file,
          "provider.type=FAKE\ntransport.asu_ids=5,8\nclient.namespace_value_sizes=foo:256\n"
          "asu_info.5=protocol=TCP,local.comm_id=host,port=1234;other:2345:ROCE\n"
          "client.hash_table.type=CONTIGUOUS_BLOCK_AFFINITY\n"
          "client.contiguous_block_affinity.full_spread_type=maglev\n"
          "client.contiguous_block_affinity.block_count=3\n"
          "client.maglev.table_size=97\nclient.ring_hash.virtual_node_count=8\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(ParseConfig(cfg, settings).ok());
    const auto& nodes = settings.view.staticView.nodeViews;
    REQUIRE(nodes.size() == 2 && nodes.at(5).endpoints.size() == 2);
    REQUIRE(nodes.at(5).endpoints.front().protocol == kv::Protocol::TCP);
    REQUIRE(nodes.at(5).endpoints.back().port == 2345);
    REQUIRE(settings.view.staticView.kvnsViews.at(kv::HashNamespace("foo")) ==
            std::vector<NodeId>({5, 8}));
    REQUIRE(settings.view.routing.type == RouterType::ContiguousBlockAffinity);
    REQUIRE(settings.view.routing.fullSpreadType == RouterType::Maglev);
    REQUIRE(settings.view.routing.blockCount == 3 && settings.view.routing.maglevTableSize == 97);
    REQUIRE(settings.view.virtualNodes == 8);
    write(file,
          "kvns=foo\nclient.enable_offset_mapping=true\ninference.engine=sglang\n"
          "model.base_kvns=foo\nmodel.block_size=64\n");
    REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).ok());
    REQUIRE(cfg.enableOffsetMapping && cfg.attrs.at("model.base_kvns") == "foo");
    for (auto bad : {"client.enable_offset_mapping=invalid", "client.hash_table.type=unknown",
                     "transport.asu_ids=2\nasu_info.2=a:65536", "transport.asu_ids=1,foo",
                     "client.contiguous_block_affinity.full_spread_type=BATCH_TOPK_AFFINITY",
                     "client.batch_topk_affinity.top_k=-1",
                     "provider.type=CPU-RoCE\ntransport.provider_type=FAKE"}) {
        write(file, std::string{"kvns=foo\n"} + bad);
        REQUIRE(kv::KvClientConfig::LoadFromFile(file, cfg).code == StatusCode::INVALID_ARGUMENT);
        REQUIRE(cfg.enableOffsetMapping && cfg.attrs.at("model.block_size") == "64");
    }
    REQUIRE(fs::remove(file) && fs::remove(ip) && fs::remove(root));
}
}  // namespace

int main()
{
    KeyIdentity();
    LimitsAndErrors();
    ConfigFiles();
}
