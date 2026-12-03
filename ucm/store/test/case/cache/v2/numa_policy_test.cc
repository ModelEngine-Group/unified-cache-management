/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "cache/v2/numa/numa_policy.h"
#include <cerrno>
#include <gtest/gtest.h>
#include <limits>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
#include "ipc/mem_fd.h"

namespace UC::Cache2::Numa {
namespace {

class ThreadPolicyTest : public ::testing::Test {
protected:
    // The kernel rejects a userspace mask larger than one 4KiB page.
    static constexpr size_t kMaskBits = 32768;
    int originalMode_{};
    std::vector<unsigned long> originalMask_ =
        std::vector<unsigned long>(kMaskBits / (sizeof(unsigned long) * 8), 0);
    Plan plan_;

    void SetUp() override
    {
        if (::syscall(SYS_get_mempolicy, &originalMode_, originalMask_.data(), kMaskBits, nullptr,
                      0UL) != 0) {
            if (errno == EPERM) { GTEST_SKIP() << "NUMA policy syscalls are restricted"; }
            FAIL() << "get_mempolicy failed: errno=" << errno;
        }
        auto plan = Resolve(std::nullopt, 0);
        ASSERT_TRUE(plan) << plan.Error().ToString();
        plan_ = plan.Value();
    }

    void ExpectPolicy(int expectedMode, const std::vector<unsigned long>& expectedMask)
    {
        int mode = -1;
        std::vector<unsigned long> mask(kMaskBits / (sizeof(unsigned long) * 8), 0);
        ASSERT_EQ(0, ::syscall(SYS_get_mempolicy, &mode, mask.data(), kMaskBits, nullptr, 0UL));
        EXPECT_EQ(expectedMode, mode);
        EXPECT_EQ(expectedMask, mask);
    }
};

TEST_F(ThreadPolicyTest, ExplicitRestorePreservesOriginalPolicy)
{
    ScopedThreadPolicy policy;
    auto status = policy.Bind(plan_);
    ASSERT_TRUE(status.Success()) << status.ToString();
    std::vector<unsigned long> mask(originalMask_.size(), 0);
    mask[plan_.node / (sizeof(unsigned long) * 8)] = 1UL
                                                     << (plan_.node % (sizeof(unsigned long) * 8));
    ExpectPolicy(MPOL_BIND | MPOL_F_STATIC_NODES, mask);
    EXPECT_TRUE(policy.Bind(plan_).Failure());
    ASSERT_TRUE(policy.Restore().Success());
    ExpectPolicy(originalMode_, originalMask_);
    EXPECT_TRUE(policy.Restore().Success());
}

TEST_F(ThreadPolicyTest, ScopedExitRestoresNonDefaultPolicy)
{
    ScopedThreadPolicy outer;
    ASSERT_TRUE(outer.Bind(plan_).Success());
    int boundMode = -1;
    std::vector<unsigned long> boundMask(originalMask_.size(), 0);
    ASSERT_EQ(0,
              ::syscall(SYS_get_mempolicy, &boundMode, boundMask.data(), kMaskBits, nullptr, 0UL));
    {
        ScopedThreadPolicy inner;
        ASSERT_TRUE(inner.Bind(plan_).Success());
    }
    ExpectPolicy(boundMode, boundMask);
    ASSERT_TRUE(outer.Restore().Success());
    ExpectPolicy(originalMode_, originalMask_);
}

TEST_F(ThreadPolicyTest, PreallocationFailureRestoresOriginalPolicy)
{
    const auto pageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const int fd = ::memfd_create("ucm_policy_failure", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    ASSERT_GE(fd, 0);
    MemFd mem;
    ASSERT_TRUE(mem.Adopt(fd, pageSize * 2).Success());
    ASSERT_EQ(0, ::ftruncate(fd, static_cast<off_t>(pageSize)));
    ASSERT_EQ(0, ::fcntl(fd, F_ADD_SEALS, F_SEAL_GROW));
    ScopedThreadPolicy policy;
    ASSERT_TRUE(policy.Bind(plan_).Success());
    EXPECT_TRUE(mem.Preallocate().Failure());
    ASSERT_TRUE(policy.Restore().Success());
    ExpectPolicy(originalMode_, originalMask_);
}

TEST_F(ThreadPolicyTest, InvalidBindingLeavesPolicyUnchanged)
{
    ScopedThreadPolicy policy;
    EXPECT_TRUE(policy.Bind(Plan{}).Failure());
    ExpectPolicy(originalMode_, originalMask_);
}

TEST_F(ThreadPolicyTest, PreferredMemfdPolicyLeavesThreadPolicyUnchanged)
{
    const auto pageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    MemFd mem;
    ASSERT_TRUE(mem.Create("ucm_preferred_policy", pageSize).Success());
    const auto status =
        ApplyPolicyBeforeTouch(mem.Addr(), pageSize, plan_, MemoryPolicy::Preferred);
    ASSERT_TRUE(status.Success()) << status.ToString();

    int mappingMode = -1;
    std::vector<unsigned long> mappingMask(originalMask_.size(), 0);
    ASSERT_EQ(0, ::syscall(SYS_get_mempolicy, &mappingMode, mappingMask.data(), kMaskBits,
                           mem.Addr(), static_cast<unsigned long>(MPOL_F_ADDR)));
    EXPECT_EQ(MPOL_PREFERRED | MPOL_F_STATIC_NODES, mappingMode);
    std::vector<unsigned long> expectedMask(mappingMask.size(), 0);
    expectedMask[plan_.node / (sizeof(unsigned long) * 8)] =
        1UL << (plan_.node % (sizeof(unsigned long) * 8));
    EXPECT_EQ(expectedMask, mappingMask);
    ExpectPolicy(originalMode_, originalMask_);
}

TEST(NumaPolicyTest, UsesRoundRobinWhenAffinityIsUnavailable)
{
    auto roundRobin = Resolve(std::nullopt, 0);
    ASSERT_TRUE(roundRobin) << roundRobin.Error().ToString();
    auto affinity = Resolve(roundRobin.Value().node, 0);
    ASSERT_TRUE(affinity) << affinity.Error().ToString();
    EXPECT_EQ(Placement::Affinity, affinity.Value().placement);
    EXPECT_EQ(roundRobin.Value().node, affinity.Value().node);

    constexpr int32_t unavailable = std::numeric_limits<int32_t>::max();
    auto fallback = Resolve(unavailable, 0);
    ASSERT_TRUE(fallback) << fallback.Error().ToString();
    EXPECT_EQ(Placement::RoundRobin, fallback.Value().placement);
    EXPECT_EQ(roundRobin.Value().node, fallback.Value().node);
    EXPECT_FALSE(Resolve(unavailable, std::nullopt));
    EXPECT_FALSE(Resolve(-1, 0));
}

TEST(NumaPolicyTest, SpreadsSixteenDevicesRoundRobinAcrossFourAndEightNodes)
{
    for (size_t rank = 0; rank < 16; ++rank) {
        auto index4 = RoundRobinIndex(rank, 4);
        ASSERT_TRUE(index4) << index4.Error().ToString();
        EXPECT_EQ(rank % 4, index4.Value()) << "rank=" << rank;

        auto index8 = RoundRobinIndex(rank, 8);
        ASSERT_TRUE(index8) << index8.Error().ToString();
        EXPECT_EQ(rank % 8, index8.Value()) << "rank=" << rank;
    }
}

TEST(NumaPolicyTest, SpreadsDp8Tp2AcrossAllNodesWithoutRankCount)
{
    constexpr size_t dpSize = 8;
    constexpr size_t tpSize = 2;
    constexpr size_t nodeCount = 4;
    std::vector<size_t> nodeLoads(nodeCount, 0);

    for (size_t dpRank = 0; dpRank < dpSize; ++dpRank) {
        size_t firstNode = nodeCount;
        for (size_t tpRank = 0; tpRank < tpSize; ++tpRank) {
            const size_t deviceId = dpRank * tpSize + tpRank;
            auto index = RoundRobinIndex(deviceId, nodeCount);
            ASSERT_TRUE(index) << "dp=" << dpRank << " tp=" << tpRank << " "
                               << index.Error().ToString();
            if (tpRank == 0) {
                firstNode = index.Value();
            } else {
                EXPECT_NE(firstNode, index.Value()) << "dp=" << dpRank;
            }
            ++nodeLoads[index.Value()];
        }
    }
    EXPECT_EQ(nodeLoads, (std::vector<size_t>{4, 4, 4, 4}));
}

TEST(NumaPolicyTest, RejectsZeroNodeCount)
{
    EXPECT_FALSE(RoundRobinIndex(0, 0));
    EXPECT_FALSE(RoundRobinIndex(15, 0));
}

}  // namespace
}  // namespace UC::Cache2::Numa
