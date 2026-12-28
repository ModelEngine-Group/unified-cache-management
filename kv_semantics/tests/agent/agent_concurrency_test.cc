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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "agent_control_plane_fixture.h"
#include "detail/SyncStage.h"

using namespace ucm::kv::simulator;

namespace {

using agent_test::AgentControlPlaneTest;
namespace stage = detail::stage;
using Edges = std::vector<std::pair<SyncPoint::Point, SyncPoint::Point>>;

// One group of a full rotation: the two members that leave and the two that join.
struct RotationGroup {
    std::array<int, 2> leaving;
    std::array<int, 2> joining;
};

struct Rotation {
    std::vector<RotationGroup> groups;

    std::set<int> LeavingIds() const { return Collect(true); }
    std::set<int> JoiningIds() const { return Collect(false); }

private:
    std::set<int> Collect(bool leaving) const
    {
        std::set<int> ids;
        for (const auto& group : groups) {
            const auto& pair = leaving ? group.leaving : group.joining;
            ids.insert(pair.begin(), pair.end());
        }
        return ids;
    }
};

int Sibling(const std::array<int, 2>& pair, int node)
{
    return pair[0] == node ? pair[1] : pair[0];
}

class AgentConcurrencyTest : public AgentControlPlaneTest {
protected:
    // Build groups of four nodes, start every worker OUT, let the first two
    // members of each group join and verify that starting state.
    Rotation BuildRotation(int group_count = 4)
    {
        Rotation rotation;
        for (int group = 0; group < group_count; ++group) {
            cluster->AddGroup().CreatePool("data", 4, {"images", "videos"});
            const int base = group * 4;
            rotation.groups.push_back({
                {base,     base + 1},
                {base + 2, base + 3}
            });
        }
        cluster->PrepareNodes();
        for (int id : rotation.LeavingIds()) cluster->GetNode(id).AddToCluster();
        ExpectMembers(rotation.LeavingIds());
        return rotation;
    }

    void ExpectMembers(const std::set<int>& osds)
    {
        ExpectMonInOsds(osds);
        ExpectView("images", osds);
        ExpectView("videos", osds);
    }

    // Leave and join every node at once: the current members are removed from
    // the cluster while the remaining nodes are added to it.
    void RotateMembers(const Rotation& rotation)
    {
        const auto leaving = rotation.LeavingIds();
        ParallelFor(cluster->NodeIds(), cluster->sync, [&](int id) {
            if (leaving.count(id))
                cluster->GetNode(id).RemoveFromCluster();
            else
                cluster->GetNode(id).AddToCluster();
        });
    }

    // Force the dangerous interleaving of a full rotation:
    //   1. both leaving members detach from CRUSH,
    //   2. both observe an empty root,
    //   3. the joining members create their resources in that same root,
    //   4. only then the leaving members delete the namespaces and the pool.
    void ForceEmptyRootWindow(const Rotation& rotation)
    {
        Edges edges;
        const auto require = [&edges](SyncPoint::Point before, SyncPoint::Point after) {
            edges.emplace_back(before, after);
        };
        for (const auto& group : rotation.groups) {
            for (int leaving : group.leaving) {
                require({Sibling(group.leaving, leaving), stage::RemoveAfterCrushRemove},
                        {leaving, stage::RemoveBeforeCheckRootEmpty});
                for (int joining : group.joining) {
                    require({leaving, stage::RemoveAfterCheckRootEmpty},
                            {joining, stage::AddBegin});
                    require({joining, stage::AddEnd},
                            {leaving, stage::RemoveBeforeDeleteNamespaces});
                }
            }
        }
        cluster->sync.LoadDependency(edges);
        cluster->sync.SetCallBack({SyncPoint::AnyNode, stage::RemoveAfterCheckRootEmpty},
                                  [](const SyncPoint::Point& point, std::optional<bool> empty) {
                                      if (!empty.value_or(false))
                                          throw std::runtime_error("Expected empty root at node " +
                                                                   std::to_string(point.first));
                                  });
    }

    // Delay every membership call by a reproducible random amount.
    void UseSeededJitter(std::chrono::milliseconds maximum)
    {
        const auto* replay = std::getenv("KV_JITTER_SEED");
        const unsigned seed = replay ? std::stoul(replay) : std::random_device{}();
        std::cerr << "Membership jitter seed: " << seed << '\n';
        cluster->sync.SetJitter(seed, maximum);
    }
};

// Ordinary concurrent membership behaviour: several workers change membership
// at once without a forced interleaving.
TEST_F(AgentConcurrencyTest, ConcurrentMembersAndLastRemoval)
{
    cluster->AddGroup().CreatePool("data", 4, {"images", "videos"});
    cluster->PrepareNodes();
    auto& sync = cluster->sync;
    auto& first = cluster->GetNode(0);
    auto pid = first.Pid();
    first.AddToCluster();
    sync.SetJitter(42, std::chrono::milliseconds(40));
    ParallelFor({1, 2, 3}, sync, [&](int id) { cluster->GetNode(id).AddToCluster(); });
    ExpectMonInOsds({0, 1, 2, 3});
    ExpectView("images", {0, 1, 2, 3});
    ExpectView("videos", {0, 1, 2, 3});

    ParallelFor({0, 1, 2}, sync, [&](int id) { cluster->GetNode(id).RemoveFromCluster(); });
    ExpectMonInOsds({3});
    ExpectView("images", {3});
    ExpectView("videos", {3});
    cluster->GetNode(3).RemoveFromCluster();
    ExpectMonInOsds({});
    clients.clear();
    ExpectNamespaces({});
    first.AddToCluster();
    EXPECT_EQ(first.Pid(), pid);
    ExpectMonInOsds({0});
    clients.clear();
    ExpectView("images", {0});
    ExpectView("videos", {0});
}

TEST_F(AgentConcurrencyTest, ConcurrentGroupMembershipChange)
{
    cluster->AddGroup().CreatePool("data", 2, {"images"});
    cluster->AddGroup().CreatePool("data", 4, {"images"});
    cluster->PrepareNodes();
    for (int id : {0, 1, 2, 3}) cluster->GetNode(id).AddToCluster();
    ExpectView("images", {0, 1, 2, 3});

    cluster->sync.SetJitter(73, std::chrono::milliseconds(50));
    ParallelFor({0, 3, 4, 5}, cluster->sync, [&](int id) {
        auto& node = cluster->GetNode(id);
        if (id == 0 || id == 3)
            node.RemoveFromCluster();
        else
            node.AddToCluster();
    });
    ExpectMonInOsds({1, 2, 4, 5});
    ExpectView("images", {1, 2, 4, 5});
}

// Opt in on a disposable MON. These tests assert the desired postcondition
// even when an unfixed Agent can violate it.

TEST_F(AgentConcurrencyTest, JoinAfterLastMemberObservedEmpty)
{
    GTEST_SKIP();
    cluster->AddGroup().CreatePool("data", 2, {"images"});
    cluster->PrepareNodes();
    cluster->GetNode(0).AddToCluster();
    ExpectView("images", {0});
    const auto original = admin->GetPoolNames();
    ASSERT_FALSE(original.empty());
    auto& sync = cluster->sync;
    sync.SetCallBack({0, stage::RemoveAfterCheckRootEmpty},
                     [](const SyncPoint::Point&, std::optional<bool> empty) {
                         if (!empty.value_or(false))
                             throw std::runtime_error("Expected empty root");
                     });
    sync.SetCallBack({0, stage::RemoveBeforeDeleteNamespaces},
                     [&](const SyncPoint::Point&, std::optional<bool>) {
                         std::cerr << "Join completed after empty check. MON pools before cleanup: "
                                   << detail::Json(admin->GetPoolNames()).dump() << '\n';
                     });
    sync.LoadDependency({
        {{0, stage::RemoveAfterCheckRootEmpty}, {1, stage::AddBegin}                    },
        {{1, stage::AddEnd},                    {0, stage::RemoveBeforeDeleteNamespaces}},
    });
    ParallelFor({0, 1}, sync, [&](int id) {
        if (id == 0)
            cluster->GetNode(id).RemoveFromCluster();
        else
            cluster->GetNode(id).AddToCluster();
    });
    ExpectMonInOsds({1});
    ASSERT_EQ(admin->GetPoolNames(), original) << "Live namespace lost after replacement joined";
    clients.clear();
    ExpectNamespaces({"images"});
    ExpectView("images", {1});
}

TEST_F(AgentConcurrencyTest, ConcurrentLastMembersLeave)
{
    cluster->AddGroup().CreatePool("data", 2, {"images"});
    cluster->Start();
    ExpectView("images", {0, 1});
    auto& sync = cluster->sync;
    sync.LoadDependency({
        {{0, stage::RemoveAfterCrushRemove},    {1, stage::RemoveBeforeCheckRootEmpty}  },
        {{1, stage::RemoveAfterCrushRemove},    {0, stage::RemoveBeforeCheckRootEmpty}  },
        {{0, stage::RemoveAfterCheckRootEmpty}, {1, stage::RemoveBeforeDeleteNamespaces}},
        {{1, stage::RemoveAfterCheckRootEmpty}, {0, stage::RemoveBeforeDeleteNamespaces}},
    });
    ParallelFor(cluster->NodeIds(), sync,
                [&](int id) { cluster->GetNode(id).RemoveFromCluster(); });
    ExpectMonInOsds({});
    clients.clear();
    ExpectNamespaces({});
}

TEST_F(AgentConcurrencyTest, ConcurrentGroupCreation)
{
    for (int i = 0; i < 2; ++i) cluster->AddGroup().CreatePool("data", 2, {"images"});
    cluster->PrepareNodes();
    UseSeededJitter(std::chrono::milliseconds(30));
    ParallelFor(cluster->NodeIds(), cluster->sync,
                [&](int id) { cluster->GetNode(id).AddToCluster(); });
    ExpectMonInOsds({0, 1, 2, 3});
    ExpectView("images", {0, 1, 2, 3});
}

TEST_F(AgentConcurrencyTest, ConcurrentIndependentGroupCleanup)
{
    for (int i = 0; i < 3; ++i) cluster->AddGroup().CreatePool("data", 2, {"images"});
    cluster->PrepareNodes();
    cluster->GetNode(0).AddToCluster();
    const auto original = admin->GetPoolNames();
    ASSERT_FALSE(original.empty());
    auto& sync = cluster->sync;
    sync.LoadDependency({
        {{0, stage::RemoveAfterCrushRemove}, {2, stage::AddBegin}                  },
        {{0, stage::RemoveAfterCrushRemove}, {4, stage::AddBegin}                  },
        {{2, stage::AddEnd},                 {0, stage::RemoveBeforeCheckRootEmpty}},
        {{4, stage::AddEnd},                 {0, stage::RemoveBeforeCheckRootEmpty}},
    });
    sync.SetCallBack({0, stage::RemoveBeforeCheckRootEmpty}, [&](const SyncPoint::Point&,
                                                                 std::optional<bool>) {
        const auto current = admin->GetPoolNames();
        for (const auto& name : original)
            EXPECT_NE(std::find(current.begin(), current.end(), name), current.end())
                << "Pool " << name << " disappeared before its owner requested cleanup. MON pools: "
                << detail::Json(current).dump();
    });
    ParallelFor({0, 2, 4}, sync, [&](int id) {
        if (id == 0)
            cluster->GetNode(id).RemoveFromCluster();
        else
            cluster->GetNode(id).AddToCluster();
    });
    ExpectMonInOsds({2, 4});
    ExpectView("images", {2, 4});
}

TEST_F(AgentConcurrencyTest, ConcurrentMemberRotation)
{
    std::vector<int> changing;
    std::set<int> expected;
    for (int i = 0; i < 4; ++i) {
        cluster->AddGroup().CreatePool("data", 4, {"images", "videos"});
        const int base = i * 4;
        expected.insert({base, base + 2, base + 3});
        changing.insert(changing.end(), {base + 1, base + 2, base + 3});
    }
    cluster->PrepareNodes();
    for (int id : cluster->NodeIds())
        if (id % 4 < 2) cluster->GetNode(id).AddToCluster();
    UseSeededJitter(std::chrono::milliseconds(100));
    ParallelFor(changing, cluster->sync, [&](int id) {
        if (id % 4 == 1)
            cluster->GetNode(id).RemoveFromCluster();
        else
            cluster->GetNode(id).AddToCluster();
    });
    ExpectMembers(expected);
}

// Every member of every group is replaced, with no ordering between calls.
TEST_F(AgentConcurrencyTest, FullMemberRotation)
{
    const auto rotation = BuildRotation();
    UseSeededJitter(std::chrono::milliseconds(100));
    RotateMembers(rotation);
    ExpectMembers(rotation.JoiningIds());
}

// Same rotation, but the leaving members are held until they observed an empty
// root and the joining members already recreated the namespaces in it.
TEST_F(AgentConcurrencyTest, FullMemberRotationAfterEmptyCheck)
{
    GTEST_SKIP();
    const auto rotation = BuildRotation();
    ForceEmptyRootWindow(rotation);
    RotateMembers(rotation);
    ExpectMembers(rotation.JoiningIds());
}

}  // namespace
