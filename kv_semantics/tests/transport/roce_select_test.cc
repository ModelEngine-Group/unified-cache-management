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

#include "roce/roce_select.h"
#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "roce/roce_route.h"

namespace kv::test {
namespace {

using roce::DescribeCandidates;
using roce::IsIpv4Literal;
using roce::PeerCandidate;
using roce::ResolveRouteSourceIpv4;
using roce::SelectPeerCandidate;

std::vector<PeerCandidate> TwoAdapters()
{
    return {
        PeerCandidate{"mlx5_0", 1, 3, "10.0.0.1"},
        PeerCandidate{"mlx5_1", 1, 5, "10.0.1.1"},
    };
}

TEST(RoceSelectTest, SelectsTheOnlyCandidate)
{
    const std::vector<PeerCandidate> candidates{
        PeerCandidate{"mlx5_0", 1, 3, "10.0.0.1"}
    };
    PeerCandidate chosen;
    std::string error;
    ASSERT_TRUE(roce::SelectPeerCandidate(candidates, "", 0, -1, "", chosen, error).ok()) << error;
    EXPECT_EQ("mlx5_0", chosen.device);
    EXPECT_EQ(1U, chosen.port);
    EXPECT_EQ(3U, chosen.gidIndex);
}

TEST(RoceSelectTest, MatchesTheLocalAddressTheRoutePicked)
{
    PeerCandidate chosen;
    std::string error;
    ASSERT_TRUE(roce::SelectPeerCandidate(TwoAdapters(), "", 0, -1, "10.0.1.1", chosen, error).ok())
        << error;
    EXPECT_EQ("mlx5_1", chosen.device);
    EXPECT_EQ(5U, chosen.gidIndex);
    EXPECT_EQ("10.0.1.1", chosen.address);
}

TEST(RoceSelectTest, FiltersByAdapterAndPort)
{
    std::vector<PeerCandidate> candidates = TwoAdapters();
    candidates.emplace_back(PeerCandidate{"mlx5_0", 2, 7, "10.0.2.1"});

    PeerCandidate chosen;
    std::string error;
    ASSERT_TRUE(roce::SelectPeerCandidate(candidates, "mlx5_0", 2, -1, "", chosen, error).ok())
        << error;
    EXPECT_EQ("mlx5_0", chosen.device);
    EXPECT_EQ(2U, chosen.port);
    EXPECT_EQ(7U, chosen.gidIndex);
}

TEST(RoceSelectTest, ReportsTheCandidatesItCouldNotMatch)
{
    PeerCandidate chosen;
    std::string error;
    const Status status =
        roce::SelectPeerCandidate(TwoAdapters(), "", 0, -1, "192.0.2.1", chosen, error);
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code);
    EXPECT_NE(std::string::npos, error.find("192.0.2.1"));
    EXPECT_NE(std::string::npos, error.find("mlx5_0/1@3 (10.0.0.1)"));
    EXPECT_NE(std::string::npos, error.find("mlx5_1/1@5 (10.0.1.1)"));
}

TEST(RoceSelectTest, RejectsAmbiguityInsteadOfGuessing)
{
    PeerCandidate chosen;
    std::string error;
    const Status status = roce::SelectPeerCandidate(TwoAdapters(), "", 0, -1, "", chosen, error);
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code);
    EXPECT_NE(std::string::npos, error.find("asu_roce_gid_index"));
}

TEST(RoceSelectTest, KeepsTheGidIndexTheOperatorConfigured)
{
    PeerCandidate chosen;
    std::string error;
    ASSERT_TRUE(roce::SelectPeerCandidate(TwoAdapters(), "", 0, 5, "", chosen, error).ok())
        << error;
    EXPECT_EQ("mlx5_1", chosen.device);
    EXPECT_EQ(5U, chosen.gidIndex);
}

TEST(RoceSelectTest, ReportsAGidIndexNoCandidateCarries)
{
    PeerCandidate chosen;
    std::string error;
    const Status status = roce::SelectPeerCandidate(TwoAdapters(), "", 0, 7, "", chosen, error);
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code);
    EXPECT_NE(std::string::npos, error.find("gid_index 7"));
    EXPECT_NE(std::string::npos, error.find("mlx5_0/1@3 (10.0.0.1)"));
}

TEST(RoceSelectTest, RejectsAnEmptyCandidateList)
{
    PeerCandidate chosen;
    std::string error;
    const Status status =
        roce::SelectPeerCandidate(std::vector<PeerCandidate>(), "", 0, -1, "", chosen, error);
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code);
    EXPECT_NE(std::string::npos, error.find("available: none"));
}

TEST(RoceSelectTest, DescribesCandidatesForDiagnostics)
{
    EXPECT_EQ("none", DescribeCandidates({}));
    EXPECT_EQ("mlx5_0/1@3 (10.0.0.1), mlx5_1/1@5 (10.0.1.1)", DescribeCandidates(TwoAdapters()));
}

TEST(RoceRouteTest, AcceptsOnlyIpv4Literals)
{
    EXPECT_TRUE(IsIpv4Literal("10.0.0.1"));
    EXPECT_TRUE(IsIpv4Literal("127.0.0.1"));
    EXPECT_FALSE(IsIpv4Literal(""));
    EXPECT_FALSE(IsIpv4Literal("store.example.com"));
    EXPECT_FALSE(IsIpv4Literal("::1"));
    EXPECT_FALSE(IsIpv4Literal("10.0.0"));
}

TEST(RoceSelectTest, ResolvesThePeerOfTheLinkBeingCreated)
{
    EXPECT_EQ("10.0.0.9", roce::SelectResolutionTarget("10.0.0.9", {"10.0.0.1"}));
}

TEST(RoceSelectTest, FallsBackToTheFirstConfiguredEndpoint)
{
    EXPECT_EQ("10.0.0.2", roce::SelectResolutionTarget("", {"", "10.0.0.2", "10.0.0.3"}));
}

TEST(RoceSelectTest, HasNoTargetWithoutAPeerOrAnEndpoint)
{
    EXPECT_TRUE(roce::SelectResolutionTarget("", {}).empty());
}

TEST(RoceSelectTest, IgnoresEmptyEndpoints)
{
    EXPECT_TRUE(roce::SelectResolutionTarget("", {"", ""}).empty());
}

TEST(RoceRouteTest, LoopbackRoutesToLoopback)
{
    std::string source;
    std::string error;
    ASSERT_TRUE(ResolveRouteSourceIpv4("127.0.0.1", 19001, source, error).ok()) << error;
    EXPECT_EQ("127.0.0.1", source);
}

TEST(RoceRouteTest, RejectsANonIpv4Peer)
{
    std::string source;
    std::string error;
    const Status status = ResolveRouteSourceIpv4("store.local", 19001, source, error);
    EXPECT_EQ(StatusCode::INVALID_ARGUMENT, status.code);
    EXPECT_TRUE(source.empty());
    EXPECT_NE(std::string::npos, error.find("not an IPv4 address"));
}

}  // namespace
}  // namespace kv::test
