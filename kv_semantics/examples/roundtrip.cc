// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <iostream>
#include <stdexcept>
#include "kv_client.h"

// The registered storage outlives the client even when Wait times out or throws.
int main(int argc, char** argv)
{
    auto check = [](const kv::Status& status) {
        if (!status.ok()) {
            throw std::runtime_error("status " + std::to_string(static_cast<int>(status.code)) +
                                     " " + status.message);
        }
    };
    try {
        std::array<std::uint64_t, 2> values{2026, 0};
        auto client = kv::CreateKvClient();
        kv::KvClientConfig config;
        if (argc > 1) {
            check(kv::KvClientConfig::LoadFromFile(argv[1], config));
        } else {
            config.attrs["kvns"] = "demo";
        }
        check(client->Init(config));
        kv::MemoryRegion region;
        region.addr = reinterpret_cast<std::uintptr_t>(values.data());
        region.size = sizeof(values);
        std::vector<kv::RegisteredMemory> registered;
        check(client->RegisterRegions({region}, registered));

        kv::KVBuffer entry;
        entry.key = kv::CacheKey::FromString("example-key");
        entry.buffer = {region, registered.at(0).handle};
        entry.buffer.region.size = sizeof(values[0]);
        kv::TaskId id;
        kv::TaskResult result;
        check(client->StoreAsync("demo", {entry}, id));
        check(client->Wait(id, 5000, result));
        check(client->QueryAsync("demo", {entry.key}, id));
        check(client->Wait(id, 5000, result));
        if (result.queryResult.value().matchedKeyCount != 1) {
            throw std::runtime_error("missing key");
        }
        kv::IoContext readContext;
        readContext.epoch = result.epoch;
        entry.buffer.region.addr += sizeof(values[0]);
        check(client->LoadAsync("demo", {entry}, id, readContext));
        check(client->Wait(id, 5000, result));
        if (values[0] != values[1]) { throw std::runtime_error("read mismatch"); }
        check(client->DeleteAsync("demo", {entry.key}, id));
        check(client->Wait(id, 5000, result));
        check(client->UnregisterRegions(registered));
        check(client->Shutdown());
        std::cout << "round trip OK, value=" << values[1] << ", epoch=" << readContext.epoch
                  << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "round trip failed: " << e.what() << '\n';
        return 1;
    }
}
