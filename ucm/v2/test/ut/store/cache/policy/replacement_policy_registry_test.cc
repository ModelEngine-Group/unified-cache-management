/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include "cache/policy/replacement_policy_registry.h"
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include "../testing_cache.h"
#include "cache/policy/replacement_policy.h"
#include "status/status.h"

namespace UC::Store {
namespace {

/** Instantiates the named registered policy; nullptr when Create fails. */
std::unique_ptr<ReplacementPolicy> CreatePolicy(const char* name)
{
    auto created = ReplacementPolicyRegistry::Instance().Create(name);
    if (!created.HasValue()) { return nullptr; }
    return std::unique_ptr<ReplacementPolicy>(*created);
}

TEST(ReplacementPolicyRegistryTest, CreateByNameInstantiatesTheNamedKind)
{
    for (const auto* name : {"lru", "fifo", "clock"}) {
        auto policy = CreatePolicy(name);
        ASSERT_TRUE(policy != nullptr) << name;
        EXPECT_TRUE(policy->OnSetup(4).Success()) << name;
    }
}

TEST(ReplacementPolicyRegistryTest, CreateReturnsAFreshInstanceEachTime)
{
    const auto first = CreatePolicy("lru");
    const auto second = CreatePolicy("lru");
    ASSERT_TRUE(first != nullptr);
    ASSERT_TRUE(second != nullptr);
    EXPECT_NE(first.get(), second.get());
}

TEST(ReplacementPolicyRegistryTest, CreateByUnknownNameAnswersNotFoundListingTheRegistered)
{
    auto created = ReplacementPolicyRegistry::Instance().Create("no-such-policy");
    ASSERT_FALSE(created.HasValue());
    EXPECT_EQ(created.Error(), Status::NotFound());
    /* The diagnosis message lists the registered names. */
    const auto message = created.Error().ToString();
    EXPECT_NE(message.find("lru"), std::string::npos);
    EXPECT_NE(message.find("fifo"), std::string::npos);
    EXPECT_NE(message.find("clock"), std::string::npos);
}

/** Registration fixture: default OnSetup answers Ok. */
class UtFirstPolicy final : public ReplacementPolicy {
public:
    Expected<std::uint32_t> SelectVictim(PinnedView /*pinned*/) override
    {
        return Status::NoSpace();
    }
};

/** Registration fixture: OnSetup answers Unsupported, telling the two
 *  factories apart through the behavior Create hands out. */
class UtSecondPolicy final : public ReplacementPolicy {
public:
    Status OnSetup(std::uint32_t /*capacity*/) override { return Status::Unsupported("replaced"); }
    Expected<std::uint32_t> SelectVictim(PinnedView /*pinned*/) override
    {
        return Status::NoSpace();
    }
};

TEST(ReplacementPolicyRegistryTest, RegisterRefusesDuplicatesAndKeepsTheEarlierEntry)
{
    const std::string fixtureName = UniqueTestName("ut-registry-fixture");
    auto& registry = ReplacementPolicyRegistry::Instance();

    ASSERT_TRUE(
        registry.Register(fixtureName, []() -> ReplacementPolicy* { return new UtFirstPolicy(); }));
    /* A later registration under the same name is refused... */
    EXPECT_FALSE(registry.Register(fixtureName,
                                   []() -> ReplacementPolicy* { return new UtSecondPolicy(); }));
    /* ...and the earlier factory stays in effect. */
    auto created = registry.Create(fixtureName);
    ASSERT_TRUE(created.HasValue()) << created.Error().ToString();
    std::unique_ptr<ReplacementPolicy> policy(*created);
    EXPECT_TRUE(policy->OnSetup(1).Success());
}

}  // namespace
}  // namespace UC::Store
