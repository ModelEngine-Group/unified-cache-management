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

/** Instantiates the registered clock policy; nullptr when Create fails. */
std::unique_ptr<ReplacementPolicy> MakeClock()
{
    auto created = ReplacementPolicyRegistry::Instance().Create("clock");
    if (!created.HasValue()) { return nullptr; }
    return std::unique_ptr<ReplacementPolicy>(*created);
}

TEST(ClockReplacementPolicyTest, EvictsSweepingFromTheHand)
{
    auto policy = MakeClock();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    for (std::size_t slot = 0; slot < 4; ++slot) { policy->OnAdmitted(slot); }

    /* Every admitted slot starts referenced: the first sweep clears the
     * reference bits, and the hand comes back around to slot 0. */
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{0});

    /* The hand now rests on 1, already unreferenced. */
    policy->OnReleased(0);
    victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{1});
}

TEST(ClockReplacementPolicyTest, TouchedSlotEarnsASecondChance)
{
    auto policy = MakeClock();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    /* First sweep: 0 is the victim and the hand ends on 1. */
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{0});
    policy->OnReleased(0);

    /* Touching 1 earns it a second chance: its bit is cleared, but 2 --
     * already unreferenced -- is picked first. */
    policy->OnTouched(1);
    victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{2});
    policy->OnReleased(2);

    /* The protection lasted one sweep: 1 is the next victim. */
    victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{1});
}

TEST(ClockReplacementPolicyTest, NeverAdmittedSlotsAreSkipped)
{
    auto policy = MakeClock();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(4).Success());
    policy->OnAdmitted(2);

    /* Slots 0, 1 and 3 hold nothing: the hand passes over them and picks
     * 2 on its second visit, after its reference bit is cleared. */
    auto victim = policy->SelectVictim(PinnedView());
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{2});
}

TEST(ClockReplacementPolicyTest, PinnedSlotsAreSkipped)
{
    auto policy = MakeClock();
    ASSERT_TRUE(policy != nullptr);
    ASSERT_TRUE(policy->OnSetup(3).Success());
    for (std::size_t slot = 0; slot < 3; ++slot) { policy->OnAdmitted(slot); }

    /* Pinning 0 keeps its reference bit: the sweep clears 1's and 2's and
     * settles on 1. */
    auto victim = policy->SelectVictim(PinnedView(Pin({0})));
    ASSERT_TRUE(victim.HasValue());
    EXPECT_EQ(*victim, std::size_t{1});
}

TEST(ClockReplacementPolicyTest, AnswersNoSpaceWhenEverythingIsPinned)
{
    auto policy = MakeClock();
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
