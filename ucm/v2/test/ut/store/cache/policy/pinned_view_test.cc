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
#include <unordered_map>
#include <unordered_set>
#include "cache/policy/replacement_policy.h"

namespace UC::Store {
namespace {

TEST(PinnedViewTest, DefaultViewPinsNothing)
{
    const PinnedView pinned;
    for (std::size_t slot = 0; slot < 8; ++slot) { EXPECT_FALSE(pinned.Contains(slot)) << slot; }
}

TEST(PinnedViewTest, WrapsAnUnorderedMapOfRefcounts)
{
    const std::unordered_map<std::size_t, std::size_t> pins{
        {0, 1},
        {3, 2}
    };
    const PinnedView pinned(pins);
    EXPECT_TRUE(pinned.Contains(0));
    EXPECT_TRUE(pinned.Contains(3));
    EXPECT_FALSE(pinned.Contains(1));
    EXPECT_FALSE(pinned.Contains(2));
}

TEST(PinnedViewTest, WrapsAnUnorderedSetOfSlots)
{
    const std::unordered_set<std::size_t> pins{5};
    const PinnedView pinned(pins);
    EXPECT_TRUE(pinned.Contains(5));
    EXPECT_FALSE(pinned.Contains(4));
    EXPECT_FALSE(pinned.Contains(6));
}

}  // namespace
}  // namespace UC::Store
