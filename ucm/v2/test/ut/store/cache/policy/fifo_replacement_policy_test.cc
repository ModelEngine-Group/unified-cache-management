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
#include <cstddef>
#include <gtest/gtest.h>
#include <initializer_list>
#include <memory>
#include <unordered_set>
#include "cache/policy/replacement_policy.h"
#include "cache/policy/replacement_policy_registry.h"
#include "status/status.h"

namespace UC::Store {
namespace {

/* The pinned representation is deliberately the caller's choice; the
 * policy only ever sees a PinnedView over it.  These tests pin via a set. */
using PinSet = std::unordered_set<std::size_t>;

PinSet Pin(std::initializer_list<std::size_t> slots) { return PinSet(slots); }

/** Instantiates the registered FIFO policy; nullptr when Create fails. */
std::unique_ptr<ReplacementPolicy> MakeFifo()
{
    auto created = ReplacementPolicyRegistry::Instance().Create("fifo");
    if (!created.HasValue()) { return nullptr; }
    return std::unique_ptr<ReplacementPolicy>(*created);
}

TEST(FifoReplacementPolicyTest, EvictsInAdmissionOrder)
{
    auto policy = MakeFifo();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    /* The first admitted slot leaves first, regardless of recency. */
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{0});
}

TEST(FifoReplacementPolicyTest, TouchDoesNotChangeTheOrder)
{
    auto policy = MakeFifo();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    /* Touching -- even the oldest slot itself -- must not protect it. */
    policy->OnTouched(0);
    policy->OnTouched(1);
    policy->OnTouched(2);
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{0});
}

TEST(FifoReplacementPolicyTest, ReleasedSlotLeavesTheQueueAndReAdmissionAppends)
{
    auto policy = MakeFifo();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    /* Releasing 1 takes it out of the queue; 0 remains the first. */
    policy->OnReleased(1);
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{0});

    /* After 0 leaves, the re-admitted slots queue up behind 2. */
    policy->OnReleased(0);
    policy->OnAdmitted(3);
    policy->OnAdmitted(1);
    victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{2});

    policy->OnReleased(2);
    victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{3});
}

TEST(FifoReplacementPolicyTest, PinnedSlotsAreSkipped)
{
    auto policy = MakeFifo();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(3).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    auto victim = policy->SelectVictim(PinnedView(Pin({0})));
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{1});

    victim = policy->SelectVictim(PinnedView(Pin({0, 1})));
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{2});
}

TEST(FifoReplacementPolicyTest, AnswersNoSpaceWhenEverythingIsPinned)
{
    auto policy = MakeFifo();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(2).Success());
    policy->OnAdmitted(0);
    policy->OnAdmitted(1);

    auto victim = policy->SelectVictim(PinnedView(Pin({0, 1})));
    ASSERT_FALSE(victim.HasValue());
    EXPECT_EQ(victim.Error(), Status::NoSpace());
}

}  // namespace
}  // namespace UC::Store
