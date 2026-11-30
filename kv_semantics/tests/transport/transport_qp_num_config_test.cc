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
#include <cstdint>
#include <gtest/gtest.h>
#include "parser_common.h"

namespace kv::test {
namespace {

TEST(TransportQpNumConfigTest, SetsTheQueuePairCountFromEitherKeySpelling)
{
    TransportConfig config;

    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qp_num", "3"));
    EXPECT_EQ(config.qpNum, 3U);

    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qpNum", "5"));
    EXPECT_EQ(config.qpNum, 5U);
}

TEST(TransportQpNumConfigTest, KeepsTheConfiguredValueForZero)
{
    TransportConfig config;
    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qp_num", "3"));

    // Zero means "keep what is already configured", the same way the store key
    // reads it, so a zero in a configuration file cannot turn every attach into
    // a rejected connection.
    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qp_num", "0"));
    EXPECT_EQ(config.qpNum, 3U);
}

TEST(TransportQpNumConfigTest, KeepsTheConfiguredValueForAValueThatDoesNotFitIn32Bits)
{
    TransportConfig config;
    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qp_num", "3"));

    // 4294967297 would narrow to 1 and quietly build a one queue pair link.
    ASSERT_TRUE(ApplyTransportQpNumConfigField(config, "qp_num", "4294967297"));
    EXPECT_EQ(config.qpNum, 3U);
}

TEST(TransportQpNumConfigTest, IgnoresOtherTransportKeys)
{
    TransportConfig config;
    const auto original = config.qpNum;

    EXPECT_FALSE(ApplyTransportQpNumConfigField(config, "batch_store_io_num", "3"));
    EXPECT_EQ(config.qpNum, original);
}

}  // namespace
}  // namespace kv::test
