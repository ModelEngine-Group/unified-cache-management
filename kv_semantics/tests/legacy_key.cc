// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "key_resolver.h"
#define XXH_INLINE_ALL
#include "xxhash.h"

int main()
{
    static_assert(kv::kCacheKeySizeBytes == 8);
    auto resolver = kv::CreateDefaultKeyResolver({});
    const std::string key = "legacy-lookup";
    auto expected = XXH64(key.data(), key.size(), 5381);
    kv::ResolvedCacheKey out;
    if (!resolver->Resolve(kv::CacheKey::FromString(key), "ns", out).ok()) { return 1; }
    for (auto b : out.keyBytes) {
        if (b != static_cast<std::byte>(expected & 255)) { return 2; }
        expected >>= 8;
    }
    return 0;
}
