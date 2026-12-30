// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "config.h"
#include "key_resolver.h"
#include "test_check.h"

int main()
{
    kv::KvClientConfig input;
    input.attrs["sge.group.capacity"] = "32";
    input.attrs["kvns"] = "alpha";
    kvclient::RuntimeConfig settings;
    REQUIRE(kvclient::ParseConfig(input, settings).ok());
    REQUIRE(settings.io.sgesPerGroup == 32);
    kv::BinaryKey bytes{};
    bytes.back() = std::byte{0x7f};
    auto resolver = kv::CreateDefaultKeyResolver({});
    kv::ResolvedCacheKey resolved;
    REQUIRE(resolver->Resolve(kv::CacheKey::FromBytes(bytes), "alpha", resolved).ok());
    REQUIRE(resolved.keyBytes == bytes);
    REQUIRE(settings.view.staticView.kvnsViews.count(resolved.gnsid) == 1);
    input.attrs["sge.group.capacity"] = "31";
    REQUIRE(kvclient::ParseConfig(input, settings).code == kv::StatusCode::INVALID_ARGUMENT);
    REQUIRE(settings.io.sgesPerGroup == 32);
}
