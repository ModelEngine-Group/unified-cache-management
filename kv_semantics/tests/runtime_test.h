// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <string>
#include <thread>
#include "kv_client_instance.h"
#include "kvclient/fake_provider.h"
#include "test_check.h"

namespace test {

inline kv::KvClientConfig Config(unsigned nodes = 1, const std::string& kvns = "ns")
{
    kv::KvClientConfig config;
    config.defaultWaitTimeoutMs = 5000;
    config.attrs = {
        {"provider.type",           "FAKE"},
        {"sge.group.capacity",      "32"  },
        {"max.inflight.wqe",        "32"  },
        {"batch.io.num",            "4"   },
        {"qp.num",                  "2"   },
        {"max.inflight.node",       "2"   },
        {"keepalive.timeout.s",     "0"   },
        {"reconnection.interval.s", "1"   }
    };
    if (nodes) { config.attrs["kvns"] = kvns; }
    for (unsigned i = 0; i < nodes; ++i) {
        kv::TransportConfig dst;
        dst.nodeId = i + 1;
        dst.providerType = kv::TransProviderType::FAKE;
        config.transportConfigs.push_back(dst);
    }
    return config;
}

struct Client {
    kvclient::FakeProvider* fake;
    kvclient::KvClientInstance sdk;
    Client()
        : fake(new kvclient::FakeProvider),
          sdk(std::unique_ptr<kvclient::FakeProvider>(fake), nullptr)
    {
    }
};

inline kv::TaskResult Wait(kv::KvClient& client, kv::TaskId id,
                           kv::StatusCode expected = kv::StatusCode::OK)
{
    kv::TaskResult result;
    const auto status = client.Wait(id, 0, result);
    if (status.code != expected) {
        std::fprintf(stderr, "task %llu returned %d (%s), expected %d\n",
                     static_cast<unsigned long long>(id), static_cast<int>(status.code),
                     status.message.c_str(), static_cast<int>(expected));
        for (const auto& entry : result.entryStatus) {
            if (!entry.ok()) {
                std::fprintf(stderr, "entry code %d\n", static_cast<int>(entry.code));
                break;
            }
        }
        std::abort();
    }
    REQUIRE(result.status.code == expected);
    return result;
}

template <class Predicate>
void Until(Predicate condition)
{
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    while (!condition()) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

inline kv::RegisteredMemory Register(kv::KvClient& client, void* data, std::size_t size)
{
    kv::MemoryRegion region;
    region.addr = reinterpret_cast<std::uintptr_t>(data);
    region.size = size;
    std::vector<kv::RegisteredMemory> out;
    REQUIRE(client.RegisterRegions({region}, out).ok());
    REQUIRE(out.size() == 1 && out.front().handle != kv::kInvalidMRHandle);
    return out.front();
}

inline kv::KVBuffer Slice(const kv::RegisteredMemory& mr, kv::CacheKey key, std::size_t start,
                          std::size_t length, std::uint32_t offset = 0)
{
    kv::KVBuffer b;
    b.key = std::move(key);
    b.buffer = {mr.region, mr.handle};
    b.buffer.region.addr += start;
    b.buffer.region.size = length;
    b.offset = offset;
    return b;
}

}  // namespace test
