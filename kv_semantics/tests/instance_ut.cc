// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <chrono>
#include <functional>
#include <future>
#include "kv_client_instance.h"
#include "stubs/provider.h"
#include "test_check.h"

using namespace kvclient;

namespace {

struct Recorder final : test::Provider {
    unsigned starts{}, stops{}, registrations{}, removals{};
    StatusCode initResult{}, shutdownResult{};
    std::function<void()> onInit, onRegister;
    Range<const MemoryRegion> input{};
    Range<const RegisteredMemory> removed{};
    const std::vector<RegisteredMemory>* output{};

    Status Init(const IoLimits& limits, const ConnectionOptions&,
                const BufferLayout& layout) override
    {
        ++starts;
        REQUIRE(!layout.rings.empty());
        REQUIRE(layout.rings.size() == limits.workersPerCore * limits.sendCores);
        if (onInit) { onInit(); }
        return {initResult, {}};
    }
    Status Shutdown() override
    {
        ++stops;
        return {shutdownResult, {}};
    }
    Status RegisterRegions(Range<const MemoryRegion> regions,
                           std::vector<RegisteredMemory>& registered) override
    {
        if (onRegister) { onRegister(); }
        ++registrations;
        input = regions;
        output = &registered;
        return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
    }
    Status UnregisterRegions(Range<const RegisteredMemory> records) override
    {
        ++removals;
        removed = records;
        return {StatusCode::BUFFER_NOT_REGISTERED, {}};
    }
};

void RegistrationAndLifecycle()
{
    auto provider = std::make_unique<Recorder>();
    auto& calls = *provider;
    KvClientInstance client(std::move(provider), std::make_unique<LocalViewExchange>());
    std::vector<MemoryRegion> regions(2);
    std::vector<RegisteredMemory> records(3);
    REQUIRE(client.RegisterRegions(regions, records).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(client.UnregisterRegions(records).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(calls.registrations == 0 && calls.removals == 0);
    REQUIRE(client.Init({}).ok());
    REQUIRE(client.Init({}).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(calls.starts == 1);
    REQUIRE(client.RegisterRegions(regions, records).code == StatusCode::BUFFER_NOT_SUPPORTED);
    REQUIRE(calls.registrations == 1 && calls.input.data == regions.data());
    REQUIRE(calls.input.size == regions.size() && calls.output == &records);
    REQUIRE(client.UnregisterRegions(records).code == StatusCode::BUFFER_NOT_REGISTERED);
    REQUIRE(calls.removals == 1 && calls.removed.data == records.data());
    REQUIRE(calls.removed.size == records.size());
    calls.shutdownResult = StatusCode::IO_ERROR;
    REQUIRE(client.Shutdown().code == StatusCode::IO_ERROR);
    REQUIRE(client.Shutdown().ok() && calls.stops == 1);
    REQUIRE(client.UnregisterRegions(records).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(calls.removals == 1);
}

void FailedStartup()
{
    auto provider = std::make_unique<Recorder>();
    auto& calls = *provider;
    KvClientInstance client(std::move(provider), nullptr);
    calls.initResult = StatusCode::CONNECTION_ERROR;
    calls.shutdownResult = StatusCode::IO_ERROR;
    REQUIRE(client.Init({}).code == StatusCode::CONNECTION_ERROR);
    REQUIRE(client.Shutdown().ok() && calls.stops == 1);
    calls.initResult = calls.shutdownResult = StatusCode::OK;
    calls.onInit = [] { throw std::bad_alloc{}; };
    REQUIRE(client.Init({}).code == StatusCode::RESOURCE_BUSY);
    calls.onInit = [] { throw std::runtime_error("start"); };
    REQUIRE(client.Init({}).code == StatusCode::INTERNAL_ERROR);
    calls.onInit = {};
    REQUIRE(client.Init({}).ok());
    REQUIRE(client.Shutdown().ok());
    REQUIRE(calls.starts == 4 && calls.stops == 4);

    // The view stub rejects dynamic mode after the provider has started.
    kv::KvClientConfig dynamic;
    dynamic.attrs["view.mode"] = "1";
    REQUIRE(client.Init(dynamic).code == StatusCode::UNSUPPORTED);
    REQUIRE(calls.starts == 5 && calls.stops == 5);
    REQUIRE(client.Init({}).ok());
    REQUIRE(client.Shutdown().ok());
    REQUIRE(calls.starts == 6 && calls.stops == 6);
    auto sdk = kv::CreateKvClient();
    REQUIRE(sdk->Init({}).code == StatusCode::UNSUPPORTED);  // FakeProvider stub
    REQUIRE(sdk->Shutdown().ok());
}

void ShutdownWithRegistration()
{
    using namespace std::chrono_literals;
    std::promise<void> entered, resume, stopping;
    auto gate = resume.get_future();
    auto provider = std::make_unique<Recorder>();
    provider->onRegister = [&] {
        entered.set_value();
        gate.wait();
    };
    KvClientInstance client(std::move(provider), nullptr);
    REQUIRE(client.Init({}).ok());
    auto registration = std::async(std::launch::async, [&] {
        std::vector<RegisteredMemory> records;
        return client.RegisterRegions({}, records);
    });
    REQUIRE(entered.get_future().wait_for(2s) == std::future_status::ready);
    auto shutdown = std::async(std::launch::async, [&] {
        stopping.set_value();
        return client.Shutdown();
    });
    stopping.get_future().wait();
    const auto pending = shutdown.wait_for(20ms);
    resume.set_value();
    REQUIRE(pending == std::future_status::timeout);
    REQUIRE(registration.get().code == StatusCode::BUFFER_NOT_SUPPORTED);
    REQUIRE(shutdown.get().ok());
    REQUIRE(client.Init({}).ok());
    REQUIRE(client.Shutdown().ok());
}

void ConcurrentStartup()
{
    std::promise<void> entered, proceed;
    auto gate = proceed.get_future();
    auto provider = std::make_unique<Recorder>();
    provider->onInit = [&] {
        entered.set_value();
        gate.wait();
    };
    KvClientInstance client(std::move(provider), nullptr);
    auto startup = std::async(std::launch::async, [&] { return client.Init({}); });
    entered.get_future().wait();
    REQUIRE(client.Init({}).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(client.Shutdown().code == StatusCode::RESOURCE_BUSY);
    std::vector<RegisteredMemory> records;
    REQUIRE(client.RegisterRegions({}, records).code == StatusCode::NOT_INITIALIZED);
    proceed.set_value();
    REQUIRE(startup.get().ok());
    REQUIRE(client.Shutdown().ok());
}
}  // namespace

int main()
{
    RegistrationAndLifecycle();
    FailedStartup();
    ConcurrentStartup();
    ShutdownWithRegistration();
}
