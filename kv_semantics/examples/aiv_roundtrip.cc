// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <acl/acl_rt.h>
#include <array>
#include <iostream>
#include <stdexcept>
#include "kv_client.h"

namespace {
constexpr std::size_t kBytes = 4096;

void Check(aclError rc, const char* api)
{
    if (rc != ACL_SUCCESS) {
        throw std::runtime_error(std::string(api) + " failed with ACL error " + std::to_string(rc));
    }
}

void Check(const kv::Status& status, const char* api)
{
    if (!status.ok()) {
        throw std::runtime_error(std::string(api) + " failed with status " +
                                 std::to_string(static_cast<int>(status.code)) + " " +
                                 status.message);
    }
}

void RoundTrip(kv::KvClient& client, void* hbm, std::int32_t device)
{
    std::array<std::uint8_t, kBytes> expected{}, actual{};
    for (std::size_t i = 0; i < kBytes; ++i) { expected[i] = static_cast<std::uint8_t>(i + 1); }
    auto* readback = static_cast<std::uint8_t*>(hbm) + kBytes;
    Check(aclrtMemcpy(hbm, kBytes, expected.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    Check(aclrtMemset(readback, kBytes, 0, kBytes), "clear read buffer");

    // The same registration covers two distinct HBM pages.
    kv::MemoryRegion region{kv::MemoryType::DEVICE, reinterpret_cast<std::uintptr_t>(hbm),
                            2 * kBytes, device};
    std::vector<kv::RegisteredMemory> registered;
    Check(client.RegisterRegions({region}, registered), "register");
    kv::KVBuffer entry;
    entry.key = kv::CacheKey::FromString("aiv-test");
    entry.buffer = {region, registered.at(0).handle};
    entry.buffer.region.size = kBytes;
    kv::TaskId id{};
    auto wait = [&](const kv::Status& submitted, const char* operation) {
        Check(submitted, operation);
        kv::TaskResult result;
        Check(client.Wait(id, 0, result), operation);
        Check(result.status, operation);
        Check(result.entryStatus.at(0), operation);
        return result;
    };
    auto query = [&](bool expectedHit) {
        auto result = wait(client.QueryAsync("demo", {entry.key}, id), "query");
        if (!result.queryResult || result.queryResult->exists.at(0) != expectedHit) {
            throw std::runtime_error(expectedHit ? "stored key missing"
                                                 : "test key already exists");
        }
        return result.epoch;
    };

    query(false);
    wait(client.StoreAsync("demo", {entry}, id), "store");
    kv::IoContext read;
    read.epoch = query(true);
    entry.buffer.region.addr = reinterpret_cast<std::uintptr_t>(readback);
    wait(client.LoadAsync("demo", {entry}, id, read), "load");
    Check(aclrtMemcpy(actual.data(), kBytes, readback, kBytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "download");
    wait(client.DeleteAsync("demo", {entry.key}, id), "delete");
    query(false);
    Check(client.UnregisterRegions(registered), "unregister");
    if (expected != actual) { throw std::runtime_error("HBM read mismatch"); }
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: kvclient_aiv_roundtrip <config>\n";
        return 1;
    }
    bool initialized = false;
    bool selected = false;
    std::int32_t device = -1;
    void* hbm{};
    std::unique_ptr<kv::KvClient> client;
    int rc = 1;
    try {
        kv::KvClientConfig config;
        Check(kv::KvClientConfig::LoadFromFile(argv[1], config), "config");
        if (config.transportConfigs.empty() ||
            config.transportConfigs.front().providerType != kv::TransProviderType::AIV_ROCE ||
            config.transportConfigs.front().deviceId < 0) {
            throw std::runtime_error("specify an aiv_roce destination and transport.device_id");
        }
        device = config.transportConfigs.front().deviceId;
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        selected = true;
        // The provider borrows the default context created by aclrtSetDevice.
        aclrtContext context{};
        Check(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
        if (!context) { throw std::runtime_error("no default context"); }
        Check(aclrtMalloc(&hbm, 2 * kBytes, ACL_MEM_TYPE_HIGH_BAND_WIDTH), "aclrtMalloc");
        client = kv::CreateKvClient();
        Check(client->Init(config), "client init");
        RoundTrip(*client, hbm, device);
        rc = 0;
    } catch (const std::exception& e) {
        std::cerr << "AIV round trip failed: " << e.what() << '\n';
    }

    // A timed-out Wait can leave DMA in progress. Drain before releasing HBM or ACL.
    if (client && !client->Shutdown().ok()) {
        std::cerr << "shutdown failed, skipping HBM and context release\n";
        return 1;
    }
    client.reset();
    if (hbm && aclrtFree(hbm) != ACL_SUCCESS) { rc = 1; }
    if (selected && aclrtResetDevice(device) != ACL_SUCCESS) { rc = 1; }
    if (initialized && aclFinalize() != ACL_SUCCESS) { rc = 1; }
    if (!rc) {
        std::cout << "AIV round trip OK, device=" << device << ", bytes=" << kBytes << '\n';
    }
    return rc;
}
