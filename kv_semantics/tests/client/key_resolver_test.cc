// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "key_resolver.h"
#include <gtest/gtest.h>

namespace kv::test {

TEST(RequestKeyResolverTest, NumericBinaryNamespaceIsExplicitAndPreservesBytes)
{
    const BinaryKey bytes{std::byte{7}, std::byte{42}};
    for (const auto engine :
         {InferenceEngine::GENERIC, InferenceEngine::VLLM_ASCEND, InferenceEngine::SGLANG}) {
        const auto resolver = CreateDefaultKeyResolver({engine}, 6);
        for (const auto& [text, expected] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"0",          0         },
                 {"00015",      15        },
                 {"4294967295", UINT32_MAX},
                 {"",           6         },
                 {"tenant",     6         },
                 {"-1",         6         },
                 {"+1",         6         },
                 {" 1",         6         },
                 {"1x",         6         }
        }) {
            for (bool enabled : {false, true}) {
                RequestKeyResolver request(*resolver, text, enabled);
                for (int index = 0; index < 2; ++index) {
                    ResolvedCacheKey actual;
                    const auto status = request.Resolve(CacheKey::FromBytes(bytes), actual);
                    if (enabled && expected == 6U) {
                        EXPECT_EQ(status.code, StatusCode::INVALID_ARGUMENT);
                        continue;
                    }
                    ASSERT_TRUE(status.ok());
                    EXPECT_EQ(actual.keyBytes, bytes);
                    EXPECT_EQ(actual.gnsid, enabled ? expected : 6U);
                }
            }
        }
    }
}

TEST(RequestKeyResolverTest, OverflowIsRejectedOnlyForOptedInBinaryKeys)
{
    const auto resolver = CreateDefaultKeyResolver({}, 6);
    for (const auto* text : {"4294967296", "99999999999999999999999999999"}) {
        RequestKeyResolver legacy(*resolver, text, false);
        ResolvedCacheKey actual;
        EXPECT_TRUE(legacy.Resolve(CacheKey::FromBytes({}), actual).ok());
        EXPECT_EQ(actual.gnsid, 6U);
        RequestKeyResolver request(*resolver, text, true);
        EXPECT_TRUE(request.Resolve(CacheKey::FromString("text"), actual).ok());
        const auto unchanged = actual;
        EXPECT_EQ(request.Resolve(CacheKey::FromBytes({}), actual).code,
                  StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(actual.gnsid, unchanged.gnsid);
        EXPECT_EQ(actual.keyBytes, unchanged.keyBytes);
    }
}

TEST(RequestKeyResolverTest, MixedRepresentationsKeepStringNamespaceAndKeyHash)
{
    const auto resolver = CreateDefaultKeyResolver({InferenceEngine::VLLM_ASCEND}, 6);
    const auto text = CacheKey::FromString("model@group:2@pp_rank:1@hash");
    RequestKeyResolver request(*resolver, "00015", true);
    ResolvedCacheKey expected, actual;
    ASSERT_TRUE(resolver->Resolve(text, "00015", expected).ok());
    ASSERT_TRUE(request.Resolve(text, actual).ok());
    EXPECT_EQ(actual.gnsid, expected.gnsid);
    EXPECT_EQ(actual.keyBytes, expected.keyBytes);
    ASSERT_TRUE(request.Resolve(CacheKey::FromBytes(expected.keyBytes), actual).ok());
    EXPECT_EQ(actual.gnsid, 15U);
    EXPECT_EQ(actual.keyBytes, expected.keyBytes);
    ASSERT_TRUE(request.Resolve(text, actual).ok());
    EXPECT_EQ(actual.gnsid, expected.gnsid);
    EXPECT_EQ(actual.keyBytes, expected.keyBytes);
}

}  // namespace kv::test
