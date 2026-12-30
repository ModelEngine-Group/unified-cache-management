// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <vector>
#include "runtime_test.h"

namespace {

using kv::CacheKey;
using kv::StatusCode;
using test::Slice;
using test::Wait;

void TestSharedNamespace()
{
    // Only the storage namespace has a route. The two source groups share a key but
    // must retain their own logical sizes and occupy disjoint ranges in the object.
    auto config = test::Config(1, "cache_swa_pp0");
    config.enableOffsetMapping = true;
    config.keyResolution.engine = kv::InferenceEngine::VLLM_ASCEND;
    config.attrs.insert({
        {"model.name",             "deepseek-v4.1-flash"},
        {"model.base_kvns",        "cache"              },
        {"model.block_size",       "128"                },
        {"model.kv_cache_dtype",   "bf16"               },
        {"model.vllm.device_type", "a5"                 },
        {"model.mtp_layers",       "3"                  }
    });
    auto client = kv::CreateKvClient();
    REQUIRE(client->Init(config).ok());
    constexpr std::size_t slice = 69632;
    std::vector<std::byte> data(4 * slice);
    std::fill_n(data.begin(), slice, std::byte{0x12});
    std::fill_n(data.begin() + slice, slice, std::byte{0x34});
    const auto mr = test::Register(*client, data.data(), data.size());
    const auto first = CacheKey::FromString("model@group:3@pp_rank:0@block");
    const auto last = CacheKey::FromString("model@group:12@pp_rank:0@block");
    const auto miss = CacheKey::FromString("model@group:3@pp_rank:0@other");
    kv::TaskId id{};
    const auto a = Slice(mr, first, 0, slice);
    const auto b = Slice(mr, last, slice, slice);
    // The first offset would be valid in the target object but outside the source group.
    for (const auto& invalid : {Slice(mr, first, 0, slice, 4 * slice),
                                Slice(mr, first, 0, slice, 1), Slice(mr, first, 0, slice - 1)}) {
        REQUIRE(client->StoreAsync("cache", {a, invalid}, id).ok());
        Wait(*client, id, StatusCode::INVALID_ARGUMENT);
    }
    REQUIRE(client->QueryAsync("cache", {first}, id).ok());
    REQUIRE(!Wait(*client, id).queryResult->exists[0]);

    REQUIRE(client->StoreAsync("cache", {a, b}, id).ok());
    Wait(*client, id);
    REQUIRE(client->QueryAsync("cache", {last, miss, first}, id, {}, kv::QueryMode::EXACT).ok());
    const auto result = Wait(*client, id);
    REQUIRE(result.queryResult && result.queryResult->matchedKeyCount == 2);
    REQUIRE(result.queryResult->valueSizes == std::vector<std::size_t>({3 * slice, 0, 4 * slice}));
    REQUIRE(client
                ->LoadAsync("cache",
                            {Slice(mr, last, 3 * slice, slice), Slice(mr, first, 2 * slice, slice)},
                            id)
                .ok());
    Wait(*client, id);
    REQUIRE(std::equal(data.begin(), data.begin() + 2 * slice, data.begin() + 2 * slice));

    REQUIRE(client->DeleteAsync("cache", {last}, id).ok());
    Wait(*client, id);
    REQUIRE(client->QueryAsync("cache", {first, last}, id).ok());
    const auto deleted = Wait(*client, id);
    REQUIRE(deleted.queryResult->exists == std::vector<std::uint8_t>({0, 0}));
    REQUIRE(deleted.queryResult->valueSizes == std::vector<std::size_t>({0, 0}));
    REQUIRE(client->UnregisterRegions({mr}).ok());
    REQUIRE(client->Shutdown().ok());
}

}  // namespace

int main() { TestSharedNamespace(); }
