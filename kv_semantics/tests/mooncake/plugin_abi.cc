// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>
#include "external_store_plugin.h"
#include "test_check.h"

namespace {

std::vector<mc_store_result> Run(const mc_store_plugin& api, void* instance,
                                 mc_store_batch_fn submit,
                                 std::initializer_list<mc_store_object> objects)
{
    void* task{};
    REQUIRE(submit(instance, objects.begin(), objects.size(), &task) == MC_STORE_OK);
    REQUIRE(task);
    std::vector<mc_store_result> results(objects.size(), {MC_STORE_INTERNAL, 0});
    REQUIRE(api.wait(instance, task, results.data(), results.size()) == MC_STORE_OK);
    return results;
}

}  // namespace

int main(int argc, char** argv)
{
    REQUIRE(argc == 2);
    const auto* table = mooncake_external_store_get_api();
    REQUIRE(table && table->create && table->destroy && table->register_memory &&
            table->unregister_memory && table->put_async && table->put_ranges_async &&
            table->get_async && table->get_ranges_async && table->exists_async &&
            table->remove_async && table->wait);
    const auto& api = *table;
    const mc_store_string tenant{"tenant", 6};
    void* instance{};
    char error[256]{};
    REQUIRE(api.create(tenant, nullptr, &instance, error, sizeof(error)) == MC_STORE_INVALID);
    REQUIRE(!instance && error[0]);
    error[0] = '\0';
    const auto opened = api.create(tenant, argv[1], &instance, error, sizeof(error));
    if (opened != MC_STORE_OK) { std::fprintf(stderr, "Plugin creation failed: %s\n", error); }
    REQUIRE(opened == MC_STORE_OK && instance);

    alignas(512) std::array<std::uint8_t, 2048> memory{};
    auto* source = memory.data();
    auto* target = source + 1024;
    std::fill_n(source, 512, 0x23);
    std::fill_n(source + 512, 512, 0x45);
    const mc_store_slice parts[] = {
        {source,       512, 0},
        {source + 512, 512, 0}
    };
    // A length-delimited key can contain NUL. Its prefix must resolve to a different object.
    const mc_store_string key{"blob\0x", 6};
    const mc_store_object put{key, parts, 2};
    const mc_store_object hit{key, nullptr, 0};
    const mc_store_object miss{
        {"blob", 4},
        nullptr, 0
    };
    REQUIRE(Run(api, instance, api.put_async, {put})[0].status == MC_STORE_INVALID);
    REQUIRE(api.register_memory(instance, source, memory.size(), MC_STORE_HOST, -1) == MC_STORE_OK);
    REQUIRE(api.register_memory(instance, source, memory.size(), MC_STORE_HOST, -1) ==
            MC_STORE_INVALID);

    // Invalid objects have no SDK entries. The remaining results must keep their input positions.
    auto results = Run(api, instance, api.put_async, {miss, put});
    REQUIRE(results[0].status == MC_STORE_INVALID && results[1].status == MC_STORE_OK);
    const mc_store_object invalid{
        {nullptr, 1},
        nullptr, 0
    };
    results = Run(api, instance, api.exists_async, {miss, hit, invalid, hit});
    REQUIRE(results[0].status == MC_STORE_MISSING && !results[0].actual_size);
    REQUIRE(results[1].status == MC_STORE_OK && results[1].actual_size == 1024);
    REQUIRE(results[2].status == MC_STORE_INVALID);
    REQUIRE(results[3].status == MC_STORE_OK && results[3].actual_size == 1024);

    // A large batch can outlive the configured SDK wait. The plugin must still drain it.
    std::vector<mc_store_object> keys(16384, hit);
    void* batch{};
    REQUIRE(api.exists_async(instance, keys.data(), keys.size(), &batch) == MC_STORE_OK && batch);
    results.resize(keys.size());
    REQUIRE(api.wait(instance, batch, results.data(), results.size()) == MC_STORE_OK);
    for (const auto& result : results) {
        REQUIRE(result.status == MC_STORE_OK && result.actual_size == 1024);
    }

    const mc_store_slice whole{target, 1024, 0};
    const mc_store_object read{key, &whole, 1};
    results = Run(api, instance, api.get_async, {read});
    REQUIRE(results[0].status == MC_STORE_OK && results[0].actual_size == 1024);
    REQUIRE(std::equal(source, source + 1024, target));

    std::fill_n(source, 512, 0x72);
    const mc_store_slice patch{source, 512, 512};
    const mc_store_object update{key, &patch, 1};
    REQUIRE(Run(api, instance, api.put_ranges_async, {update})[0].status == MC_STORE_OK);
    std::fill_n(target, 1024, 0);
    const mc_store_slice tail{target + 512, 512, 512};
    const mc_store_slice head{target, 512, 0};
    const mc_store_object readTail{key, &tail, 1};
    const mc_store_object readHead{key, &head, 1};
    results = Run(api, instance, api.get_ranges_async, {readTail, readHead});
    REQUIRE(results[0].status == MC_STORE_OK && results[0].actual_size == 512);
    REQUIRE(results[1].status == MC_STORE_OK && results[1].actual_size == 512);
    REQUIRE(std::equal(source, source + 512, target + 512));
    REQUIRE(std::all_of(target, target + 512, [](auto byte) { return byte == 0x23; }));

    void* task{};
    REQUIRE(api.exists_async(instance, &hit, 1, &task) == MC_STORE_OK && task);
    REQUIRE(api.wait(instance, task, nullptr, 0) == MC_STORE_INVALID);
    REQUIRE(Run(api, instance, api.remove_async, {hit})[0].status == MC_STORE_OK);
    REQUIRE(Run(api, instance, api.exists_async, {hit})[0].status == MC_STORE_MISSING);
    results = Run(api, instance, api.get_async, {read});
    REQUIRE(results[0].status == MC_STORE_MISSING && !results[0].actual_size);
    REQUIRE(api.unregister_memory(instance, source) == MC_STORE_OK);
    REQUIRE(Run(api, instance, api.put_async, {put})[0].status == MC_STORE_INVALID);
    REQUIRE(api.destroy(instance) == MC_STORE_OK);
}
