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
/* memfd_create, accept4, pipe2: the forged-handshake cases need them too. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#include "cache/cache_region.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <linux/memfd.h>
#include <linux/mempolicy.h>
#include <memory>
#include <optional>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include "cache/cache_buffer.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/* The seams the implementation exposes: private bootstrap deadlines. */
class CacheRegionTestPeer {
public:
    static void SetConnectTimeout(CacheRegion& region, std::chrono::milliseconds timeout)
    {
        region.connectTimeout_ = timeout;
    }

    static void SetTouchTimeout(CacheRegion& region, std::chrono::milliseconds timeout)
    {
        region.touchTimeout_ = timeout;
    }

    static void SetHandshakeTimeout(CacheRegion& region, std::chrono::milliseconds timeout)
    {
        region.handshakeTimeout_ = timeout;
    }
};

namespace {

using UC::Status;

constexpr std::size_t kPageSize = 4096;

std::string UniqueTestId()
{
    static std::atomic<std::uint64_t> counter{0};
    return "ut." + std::to_string(::getpid()) + "." + std::to_string(counter.fetch_add(1));
}

std::size_t CountOpenFds()
{
    std::size_t count = 0;
    for (int fd = 3; fd < 1024; ++fd) {
        char path[32];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        char target[64];
        if (::readlink(path, target, sizeof(target) - 1) > 0) { ++count; }
    }
    return count;
}

bool AllPagesResident(void* map, std::size_t len)
{
    const std::size_t pages = (len + kPageSize - 1) / kPageSize;
    std::vector<unsigned char> vec(pages);
    if (::mincore(map, len, vec.data()) != 0) { return false; }
    for (std::size_t p = 0; p < pages; ++p) {
        if ((vec[p] & 1) == 0) { return false; }
    }
    return true;
}

/* The mbind family is denied by common container seccomp profiles, so the
 * interleave is observable only where the call survives. */
bool NumaPolicyAvailable()
{
    void* page =
        ::mmap(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) { return false; }
    unsigned long oneNode[16] = {};
    oneNode[0] = 1;
    const long bound = ::syscall(SYS_mbind, page, kPageSize, MPOL_INTERLEAVE, oneNode, 1024, 0);
    ::munmap(page, kPageSize);
    return bound == 0;
}

/* numa_maps shows one line per mapping: the first field is its base
 * address, the rest carries the policy the kernel recorded for it. */
bool InterleavePolicyOn(void* address)
{
    std::ifstream maps("/proc/self/numa_maps");
    char wanted[32];
    std::snprintf(wanted, sizeof(wanted), "%lx", reinterpret_cast<std::uintptr_t>(address));
    std::string line;
    while (std::getline(maps, line)) {
        const std::size_t space = line.find(' ');
        if (space == std::string::npos || line.compare(0, space, wanted) != 0) { continue; }
        return line.find("interleave:") != std::string::npos;
    }
    return false;
}

sockaddr_un MakeDomainAddress(const std::string& uniqueId, socklen_t& addrLen)
{
    const std::string name = "ucm." + uniqueId + ".region";
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, name.data(), name.size());
    addrLen = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size());
    return addr;
}

/* A bare listener on the domain name: the stand-in for a winner whose
 * handshake the test itself scripts. */
std::int32_t BindRawListener(const std::string& uniqueId)
{
    socklen_t addrLen = 0;
    const sockaddr_un addr = MakeDomainAddress(uniqueId, addrLen);
    const std::int32_t fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { return -1; }
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), addrLen) != 0 ||
        ::listen(fd, 16) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

std::int32_t ConnectRaw(const std::string& uniqueId)
{
    socklen_t addrLen = 0;
    const sockaddr_un addr = MakeDomainAddress(uniqueId, addrLen);
    const std::int32_t fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { return -1; }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), addrLen) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

void SendRawHandshake(std::int32_t conn, const std::vector<std::int32_t>& fds)
{
    char byte = 'X';
    iovec iov{};
    iov.iov_base = &byte;
    iov.iov_len = 1;
    alignas(cmsghdr) std::array<char, CMSG_SPACE(3 * sizeof(std::int32_t))> control{};

    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    if (!fds.empty()) {
        cmsghdr* cmsg = reinterpret_cast<cmsghdr*>(control.data());
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(fds.size() * sizeof(std::int32_t));
        std::memcpy(CMSG_DATA(cmsg), fds.data(), fds.size() * sizeof(std::int32_t));
        msg.msg_control = control.data();
        msg.msg_controllen = cmsg->cmsg_len;
    }
    (void)!::sendmsg(conn, &msg, MSG_NOSIGNAL);
}

std::int32_t MakeRawMemfd(const char* name, std::size_t size)
{
    const std::int32_t fd = ::memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) { return -1; }
    if (::ftruncate(fd, static_cast<off_t>(size)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

void CloseAll(std::vector<std::int32_t>& fds)
{
    for (const std::int32_t fd : fds) {
        if (fd >= 0) { ::close(fd); }
    }
    fds.clear();
}

/* Runs one join against a scripted winner: binds the name with a raw
 * listener, accepts the joining region, and sends whatever the case wants. */
Status RunForgedDomain(const std::string& uniqueId, std::size_t metaSize, std::size_t dataSize,
                       bool forceHugePage, bool sendByte, const std::vector<std::int32_t>& fds)
{
    const std::int32_t listener = BindRawListener(uniqueId);
    if (listener < 0) { return Status::General("test: could not bind the raw listener"); }

    CacheRegion region;
    Status setup = region.Setup(uniqueId, 1, metaSize, dataSize, forceHugePage);
    if (setup.Failure()) { ::close(listener); }
    if (setup.Failure()) { return setup; }
    std::promise<Status> done;
    std::thread attacher([&region, &done]() mutable { done.set_value(region.Attach()); });

    const std::int32_t conn = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    if (conn >= 0) {
        if (sendByte) { SendRawHandshake(conn, fds); }
        ::close(conn);
    }
    ::close(listener);
    const Status st = done.get_future().get();
    attacher.join();
    return st;
}

struct HugetlbInfo {
    std::size_t totalPages = 0;
    std::size_t pageBytes = 0;
    bool overcommit = false;
};

HugetlbInfo ReadHugetlbInfo()
{
    HugetlbInfo info;
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        std::size_t value = 0;
        std::string rest;
        while (meminfo >> key >> value) {
            if (key == "HugePages_Total:") { info.totalPages = value; }
            if (key == "Hugepagesize:") { info.pageBytes = value * 1024; }
            std::getline(meminfo, rest);
        }
    }
    {
        std::ifstream over("/proc/sys/vm/nr_overcommit_hugepages");
        std::size_t value = 0;
        if (over >> value) { info.overcommit = value > 0; }
    }
    return info;
}

BlockId KeyOf(uint64_t seed)
{
    BlockId key;
    std::memcpy(key.bytes.data(), &seed, sizeof(seed));
    const uint64_t mirror = ~seed;
    std::memcpy(key.bytes.data() + sizeof(seed), &mirror, sizeof(mirror));
    return key;
}

TEST(CacheRegionTest, SetupRejectsInvalidParameters)
{
    CacheRegion region;
    EXPECT_EQ(region.Create(), Status::InvalidParam()); /* before any Setup */
    EXPECT_EQ(region.Attach(), Status::InvalidParam());

    const std::string id = UniqueTestId();
    EXPECT_EQ(region.Setup("", 2, 4096, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup(std::string(97, 'a'), 2, 4096, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup("bad/slash", 2, 4096, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup("bad space", 2, 4096, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup(id, 0, 4096, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup(id, 2, 0, 4096, false), Status::InvalidParam());
    EXPECT_EQ(region.Setup(id, 2, 4096, 0, false), Status::InvalidParam());

    /* the boundaries themselves are fine: 96 bytes of the allowed alphabet */
    EXPECT_EQ(region.Setup(std::string(96, 'a'), 2, 4096, 4096, false), Status::Ok());
    EXPECT_EQ(region.Setup(id, 2, 4096, 4096, false), Status::InvalidParam()); /* second Setup */
}

TEST(CacheRegionTest, AccessorsReportInactiveBeforeBootstrap)
{
    CacheRegion region;
    EXPECT_FALSE(region.Creator());
    EXPECT_EQ(region.MetaRegion(), nullptr);
    EXPECT_EQ(region.DataRegion(), nullptr);
    EXPECT_EQ(region.MetaSize(), std::size_t{0});
    EXPECT_EQ(region.DataSize(), std::size_t{0});
}

TEST(CacheRegionTest, RaceYieldsExactlyOneCreatorAndSharedRegions)
{
    constexpr std::size_t kSharers = 4; /* 3 racing creators + 1 late attacher */
    constexpr std::size_t kMeta = 64 * 1024;
    constexpr std::size_t kData = 2 * 1024 * 1024;
    const std::string id = UniqueTestId();
    const std::size_t fdBaseline = CountOpenFds();

    std::vector<std::unique_ptr<CacheRegion>> regions(kSharers);
    for (auto& region : regions) {
        region = std::make_unique<CacheRegion>();
        ASSERT_EQ(region->Setup(id, kSharers, kMeta, kData, false), Status::Ok());
    }

    std::vector<Status> outcomes(kSharers, Status::Ok());
    std::vector<std::chrono::milliseconds> elapsed(kSharers);
    std::atomic<int> creators{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    std::vector<std::thread> threads;
    for (std::size_t i = 0; i + 1 < kSharers; ++i) { /* the workers race first */
        threads.emplace_back([&, i]() {
            ++ready;
            while (!go.load()) { std::this_thread::yield(); }
            const auto t0 = std::chrono::steady_clock::now();
            outcomes[i] = regions[i]->Create();
            elapsed[i] = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0);
            if (outcomes[i].Failure()) { return; }
            if (regions[i]->Creator()) { ++creators; }
        });
    }
    threads.emplace_back([&]() { /* the attacher starts last */
                                 std::this_thread::sleep_for(std::chrono::milliseconds{150});
                                 outcomes[kSharers - 1] = regions[kSharers - 1]->Attach();
    });
    while (ready.load() < static_cast<int>(kSharers) - 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    go.store(true);
    for (auto& thread : threads) { thread.join(); }

    for (std::size_t i = 0; i < kSharers; ++i) {
        EXPECT_EQ(outcomes[i], Status::Ok()) << "sharer " << i << ": " << outcomes[i].ToString();
    }
    EXPECT_EQ(creators.load(), 1);
    EXPECT_FALSE(regions[kSharers - 1]->Creator()); /* the attacher never allocates */

    const CacheRegion* winner = nullptr;
    for (const auto& region : regions) {
        if (region->Creator()) { winner = region.get(); }
        ASSERT_NE(region->MetaRegion(), nullptr);
        ASSERT_NE(region->DataRegion(), nullptr);
        EXPECT_EQ(region->MetaSize(), kMeta);
        EXPECT_EQ(region->DataSize(), kData);
    }
    ASSERT_NE(winner, nullptr);
    /* every worker settles far inside the connect deadline */
    for (std::size_t i = 0; i + 1 < kSharers; ++i) {
        EXPECT_LT(elapsed[i], std::chrono::milliseconds{2000}) << "worker " << i << " blocked";
    }

    /* every sharer writes through its own mapping, everyone reads everyone */
    for (std::size_t i = 0; i < kSharers; ++i) {
        auto* meta = static_cast<unsigned char*>(regions[i]->MetaRegion());
        auto* data = static_cast<unsigned char*>(regions[i]->DataRegion());
        meta[i * kPageSize] = static_cast<unsigned char>(0x60 + i);
        data[i * kPageSize] = static_cast<unsigned char>(0x30 + i);
    }
    for (std::size_t i = 0; i < kSharers; ++i) {
        const auto* meta = static_cast<const unsigned char*>(regions[i]->MetaRegion());
        const auto* data = static_cast<const unsigned char*>(regions[i]->DataRegion());
        for (std::size_t j = 0; j < kSharers; ++j) {
            EXPECT_EQ(meta[j * kPageSize], 0x60 + j) << "meta alias broken at " << j;
            EXPECT_EQ(data[j * kPageSize], 0x30 + j) << "data alias broken at " << j;
        }
    }

    /* the first touch made every page of the winner resident */
    EXPECT_TRUE(AllPagesResident(winner->MetaRegion(), winner->MetaSize()));
    EXPECT_TRUE(AllPagesResident(winner->DataRegion(), winner->DataSize()));

    regions.clear();
    EXPECT_EQ(CountOpenFds(), fdBaseline); /* no descriptor survived the teardown */
}

TEST(CacheRegionTest, BootstrapHappensOncePerInstance)
{
    const std::string id = UniqueTestId();
    CacheRegion winner;
    ASSERT_EQ(winner.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(winner.Create(), Status::Ok());

    CacheRegion loser;
    ASSERT_EQ(loser.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(loser.Create(), Status::Ok()); /* EADDRINUSE: falls back to the join */
    EXPECT_FALSE(loser.Creator());

    EXPECT_EQ(winner.Create(), Status::InvalidParam());
    EXPECT_EQ(winner.Attach(), Status::InvalidParam());
    EXPECT_EQ(winner.Setup(id, 2, 4096, 8192, false), Status::InvalidParam());
    EXPECT_EQ(loser.Create(), Status::InvalidParam());
    EXPECT_EQ(loser.Attach(), Status::InvalidParam());
    EXPECT_EQ(loser.Setup(id, 2, 4096, 8192, false), Status::InvalidParam());
}

TEST(CacheRegionTest, SoloDomainNeedsNoPeers)
{
    const std::string id = UniqueTestId();
    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 1, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(region.Create(), Status::Ok());
    EXPECT_TRUE(region.Creator());

    auto* data = static_cast<unsigned char*>(region.DataRegion());
    data[0] = 0x7E;
    EXPECT_EQ(data[0], 0x7E);

    /* the quota is zero: the listener closed by itself, so a late joiner
     * finds no name and times out */
    std::this_thread::sleep_for(std::chrono::milliseconds{300});
    CacheRegion late;
    ASSERT_EQ(late.Setup(id, 1, 4096, 8192, false), Status::Ok());
    CacheRegionTestPeer::SetConnectTimeout(late, std::chrono::milliseconds{300});
    EXPECT_EQ(late.Attach(), Status::Timeout());
}

TEST(CacheRegionTest, FirstTouchSpreadsOverTheAllowedNodes)
{
    if (!NumaPolicyAvailable()) { GTEST_SKIP() << "the NUMA policy syscalls are denied (seccomp)"; }

    const std::string id = UniqueTestId();
    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 1, 4096, 2 * kPageSize, false), Status::Ok());
    ASSERT_EQ(region.Create(), Status::Ok());

    /* Create returns only after the interleave is on record */
    EXPECT_TRUE(InterleavePolicyOn(region.MetaRegion()));
    EXPECT_TRUE(InterleavePolicyOn(region.DataRegion()));
}

TEST(CacheRegionTest, WritesAfterCreateSurviveFirstTouch)
{
    const std::string id = UniqueTestId();
    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 1, kPageSize, 2 * kPageSize, false), Status::Ok());
    ASSERT_EQ(region.Create(), Status::Ok());

    auto* meta = static_cast<unsigned char*>(region.MetaRegion());
    auto* data = static_cast<unsigned char*>(region.DataRegion());
    meta[0] = 0xA5;
    data[0] = 0x5A;
    data[kPageSize] = 0xC3;
    /* the first touch finished inside Create; the sleep gives a stray
     * zeroing pass time to clobber the pattern if one existed */
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    EXPECT_EQ(meta[0], 0xA5);
    EXPECT_EQ(data[0], 0x5A);
    EXPECT_EQ(data[kPageSize], 0xC3);
}

TEST(CacheRegionTest, AttachTimesOutWhenNobodyHoldsTheName)
{
    const std::string id = UniqueTestId();
    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 2, 4096, 4096, false), Status::Ok());
    CacheRegionTestPeer::SetConnectTimeout(region, std::chrono::milliseconds{400});

    const auto t0 = std::chrono::steady_clock::now();
    const Status st = region.Attach();
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0);

    EXPECT_EQ(st, Status::Timeout());
    EXPECT_GE(elapsed, std::chrono::milliseconds{150}); /* it retried, not failed fast */
    EXPECT_LT(elapsed, std::chrono::milliseconds{5000});
}

TEST(CacheRegionTest, CreateTimesOutWhenFirstTouchExceedsDeadline)
{
    const std::string id = UniqueTestId();
    const std::size_t fdBaseline = CountOpenFds();

    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 2, 4096, 16 * 1024 * 1024, false), Status::Ok());
    CacheRegionTestPeer::SetTouchTimeout(region, std::chrono::milliseconds{0});

    EXPECT_EQ(region.Create(), Status::Timeout());
    EXPECT_FALSE(region.Creator());
    EXPECT_EQ(region.MetaRegion(), nullptr);
    EXPECT_EQ(region.DataRegion(), nullptr);
    EXPECT_EQ(CountOpenFds(), fdBaseline);

    /* Unwinding left the instance in the post-Setup state and released the domain name. */
    CacheRegionTestPeer::SetTouchTimeout(region, std::chrono::milliseconds{30000});
    EXPECT_EQ(region.Create(), Status::Ok());
    EXPECT_TRUE(region.Creator());
}

TEST(CacheRegionTest, AttachTimesOutWhenHandshakeStalls)
{
    const std::string id = UniqueTestId();
    const std::size_t fdBaseline = CountOpenFds();
    const std::int32_t listener = BindRawListener(id);
    ASSERT_GE(listener, 0);

    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 2, 4096, 8192, false), Status::Ok());
    CacheRegionTestPeer::SetHandshakeTimeout(region, std::chrono::milliseconds{300});

    std::promise<Status> done;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread attacher([&region, &done]() mutable { done.set_value(region.Attach()); });

    const std::int32_t conn = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    ASSERT_GE(conn, 0);
    /* Keep conn open without sending the handshake byte to simulate a stalled creator. */
    const Status st = done.get_future().get();
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0);
    attacher.join();
    ::close(conn);
    ::close(listener);

    EXPECT_EQ(st, Status::Timeout());
    EXPECT_GE(elapsed, std::chrono::milliseconds{150});
    EXPECT_LT(elapsed, std::chrono::milliseconds{5000});
    EXPECT_EQ(region.MetaRegion(), nullptr);
    EXPECT_EQ(region.DataRegion(), nullptr);
    EXPECT_EQ(CountOpenFds(), fdBaseline);
}

TEST(CacheRegionTest, AttachRetriesAfterAFailedJoin)
{
    const std::string id = UniqueTestId();
    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 2, 4096, 8192, false), Status::Ok());
    CacheRegionTestPeer::SetConnectTimeout(region, std::chrono::milliseconds{300});
    EXPECT_EQ(region.Attach(), Status::Timeout()); /* nobody held the name yet */

    CacheRegion winner;
    ASSERT_EQ(winner.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(winner.Create(), Status::Ok());

    EXPECT_EQ(region.Attach(), Status::Ok()); /* the post-Setup state allows a retry */
    EXPECT_FALSE(region.Creator());
    auto* data = static_cast<unsigned char*>(region.DataRegion());
    data[0] = 0x11;
    EXPECT_EQ(static_cast<unsigned char*>(winner.DataRegion())[0], 0x11);
}

TEST(CacheRegionTest, DeadWinnerIsHealedByTheLoserRetrying)
{
    const std::string id = UniqueTestId();
    const std::int32_t listener = BindRawListener(id); /* a fake winner holding the name */
    ASSERT_GE(listener, 0);

    CacheRegion region;
    ASSERT_EQ(region.Setup(id, 2, 4096, 8192, false), Status::Ok());
    std::promise<Status> done;
    std::thread attacher([&region, &done]() mutable { done.set_value(region.Attach()); });

    const std::int32_t conn = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    ASSERT_GE(conn, 0);
    ::close(conn); /* the fake winner dies mid-handshake */
    ::close(listener);

    EXPECT_EQ(done.get_future().get(), Status::General()); /* end-of-stream, not a timeout */
    attacher.join();

    /* the name vanished with the fake winner: the loser's retry wins it */
    EXPECT_EQ(region.Create(), Status::Ok());
    EXPECT_TRUE(region.Creator());
}

TEST(CacheRegionTest, LateJoinerIsRejectedAfterTheQuotaCloses)
{
    const std::string id = UniqueTestId();
    CacheRegion winner;
    ASSERT_EQ(winner.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(winner.Create(), Status::Ok());

    CacheRegion peer;
    ASSERT_EQ(peer.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(peer.Attach(), Status::Ok()); /* the quota of one is complete */

    std::this_thread::sleep_for(std::chrono::milliseconds{300}); /* the listener is closed */
    CacheRegion late;
    ASSERT_EQ(late.Setup(id, 2, 4096, 8192, false), Status::Ok());
    CacheRegionTestPeer::SetConnectTimeout(late, std::chrono::milliseconds{300});
    EXPECT_EQ(late.Attach(), Status::Timeout());
}

TEST(CacheRegionTest, AttachRejectsForgedHandshakes)
{
    constexpr std::size_t kMeta = 8192;
    constexpr std::size_t kData = 32 * 1024;

    { /* control: a correct pair joins through the scripted winner */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.meta", kMeta),
                                      MakeRawMemfd("forge.data", kData)};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Ok());
        CloseAll(fds);
    }
    { /* one byte, zero descriptors */
        const std::string id = UniqueTestId();
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, {});
        EXPECT_EQ(st, Status::Unhealthy());
    }
    { /* one descriptor */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.meta", kMeta)};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* three descriptors */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.a", kMeta),
                                      MakeRawMemfd("forge.b", kData),
                                      MakeRawMemfd("forge.c", 4096)};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* correct count, wrong meta size */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.meta", 2 * kMeta),
                                      MakeRawMemfd("forge.data", kData)};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* correct count, wrong data size */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.meta", kMeta),
                                      MakeRawMemfd("forge.data", kData - kPageSize)};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* pipes instead of regular files */
        const std::string id = UniqueTestId();
        std::int32_t pipeFds[2] = {-1, -1};
        ASSERT_EQ(::pipe2(pipeFds, O_CLOEXEC), 0);
        std::vector<std::int32_t> fds{pipeFds[0], pipeFds[1]};
        const Status st = RunForgedDomain(id, kMeta, kData, false, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* huge expected, normal pages delivered */
        const std::string id = UniqueTestId();
        std::vector<std::int32_t> fds{MakeRawMemfd("forge.meta", kMeta),
                                      MakeRawMemfd("forge.data", kData)};
        const Status st = RunForgedDomain(id, kMeta, kData, true, true, fds);
        EXPECT_EQ(st, Status::Unhealthy());
        CloseAll(fds);
    }
    { /* the "winner" closes before saying anything */
        const std::string id = UniqueTestId();
        const Status st = RunForgedDomain(id, kMeta, kData, false, false, {});
        EXPECT_EQ(st, Status::General());
    }
}

TEST(CacheRegionTest, HalfDeadConnectionDoesNotBlockTheService)
{
    const std::string id = UniqueTestId();
    CacheRegion winner;
    ASSERT_EQ(winner.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(winner.Create(), Status::Ok());

    { /* a stray peer connects and vanishes before the handshake */
        const std::int32_t stray = ConnectRaw(id);
        ASSERT_GE(stray, 0);
        ::close(stray);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{300});

    CacheRegion peer;
    ASSERT_EQ(peer.Setup(id, 2, 4096, 8192, false), Status::Ok());
    EXPECT_EQ(peer.Attach(), Status::Ok()); /* the real peer is served regardless */
    auto* data = static_cast<unsigned char*>(winner.DataRegion());
    data[0] = 0x3C;
    EXPECT_EQ(static_cast<unsigned char*>(peer.DataRegion())[0], 0x3C);
}

TEST(CacheRegionTest, DestroyWhileServingIsBoundedAndClean)
{
    constexpr std::size_t kData = 256 * 1024 * 1024; /* its touch pass takes real time */
    const std::string id = UniqueTestId();
    const std::size_t fdBaseline = CountOpenFds();

    const auto t0 = std::chrono::steady_clock::now();
    {
        CacheRegion region;
        ASSERT_EQ(region.Setup(id, 4, 4096, kData, false), Status::Ok());
        ASSERT_EQ(region.Create(), Status::Ok()); /* nobody joins */
    } /* the destructor joins a serve thread mid-wait */
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0);

    EXPECT_LT(elapsed, std::chrono::milliseconds{2000});
    EXPECT_EQ(CountOpenFds(), fdBaseline);
}

TEST(CacheRegionTest, ServingSurvivesMoves)
{
    const std::string id = UniqueTestId();
    CacheRegion first;
    ASSERT_EQ(first.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(first.Create(), Status::Ok());

    CacheRegion moved(std::move(first)); /* the serve thread travels with it */
    CacheRegion peer;
    ASSERT_EQ(peer.Setup(id, 2, 4096, 8192, false), Status::Ok());
    ASSERT_EQ(peer.Attach(), Status::Ok());
    EXPECT_TRUE(moved.Creator());
    EXPECT_FALSE(peer.Creator());

    auto* data = static_cast<unsigned char*>(moved.DataRegion());
    data[0] = 0x5A;
    EXPECT_EQ(static_cast<unsigned char*>(peer.DataRegion())[0], 0x5A);

    CacheRegion assigned; /* the move-assign path unwinds nothing but still travels */
    assigned = std::move(moved);
    EXPECT_TRUE(assigned.Creator());
    EXPECT_EQ(static_cast<unsigned char*>(assigned.DataRegion())[0], 0x5A);
    static_cast<unsigned char*>(assigned.DataRegion())[1] = 0xA5;
    EXPECT_EQ(static_cast<unsigned char*>(peer.DataRegion())[1], 0xA5);
}

TEST(CacheRegionTest, ForcedHugeDataRegionFollowsThePool)
{
    const HugetlbInfo info = ReadHugetlbInfo();
    if (info.totalPages == 0 || info.pageBytes == 0) { GTEST_SKIP() << "no hugetlb pool"; }

    const std::size_t pages = std::min<std::size_t>(info.totalPages, 2);
    const std::size_t dataSize = pages * info.pageBytes - info.pageBytes / 2; /* rounds up */
    const std::string id = UniqueTestId();

    CacheRegion winner;
    ASSERT_EQ(winner.Setup(id, 2, 4096, dataSize, true), Status::Ok());
    ASSERT_EQ(winner.Create(), Status::Ok());
    EXPECT_EQ(winner.DataSize(), pages * info.pageBytes);

    CacheRegion peer;
    ASSERT_EQ(peer.Setup(id, 2, 4096, dataSize, true), Status::Ok());
    ASSERT_EQ(peer.Attach(), Status::Ok());
    EXPECT_EQ(peer.DataSize(), winner.DataSize());

    auto* writing = static_cast<unsigned char*>(winner.DataRegion());
    auto* reading = static_cast<unsigned char*>(peer.DataRegion());
    writing[0] = 0xAB;
    reading[pages > 1 ? info.pageBytes : dataSize - 1] = 0xCD; /* a page beyond the first */
    EXPECT_EQ(reading[0], 0xAB);
    EXPECT_EQ(writing[pages > 1 ? info.pageBytes : dataSize - 1], 0xCD);

    /* one fault per huge page leaves every small page of it resident */
    EXPECT_TRUE(AllPagesResident(winner.DataRegion(), winner.DataSize()));
    EXPECT_TRUE(AllPagesResident(winner.MetaRegion(), winner.MetaSize()));
}

TEST(CacheRegionTest, ForcedHugeFailsHardWithoutPool)
{
    const HugetlbInfo info = ReadHugetlbInfo();
    if (info.totalPages != 0) { GTEST_SKIP() << "a pool exists; the hard-fail branch needs none"; }

    CacheRegion region;
    ASSERT_EQ(region.Setup(UniqueTestId(), 1, 4096, 2 * 1024 * 1024, true), Status::Ok());
    EXPECT_EQ(region.Create(), Status::OsApiError()); /* hugetlb never falls back */
}

TEST(CacheRegionTest, ForcedHugeFailsHardWhenPoolExhausted)
{
    const HugetlbInfo info = ReadHugetlbInfo();
    if (info.totalPages == 0 || info.pageBytes == 0) { GTEST_SKIP() << "no hugetlb pool"; }
    if (info.overcommit) { GTEST_SKIP() << "overcommitted pools may fault instead"; }

    const std::size_t dataSize = (info.totalPages + 1) * info.pageBytes; /* beyond the pool */
    CacheRegion region;
    ASSERT_EQ(region.Setup(UniqueTestId(), 1, 4096, dataSize, true), Status::Ok());
    EXPECT_EQ(region.Create(), Status::OsApiError()); /* the reservation cannot be honored */
}

TEST(CacheRegionTest, CacheBufferAcceptanceAcrossRegionSharers)
{
    constexpr uint32_t kSlots = 8;
    constexpr std::size_t kSlotSize = 256;
    const std::size_t metaSize = CacheBuffer::RequiredMetaSize(kSlots);
    const std::size_t dataSize = CacheBuffer::RequiredDataSize(kSlots, kSlotSize);
    const std::string id = UniqueTestId();
    const std::size_t fdBaseline = CountOpenFds();

    { /* the regions and the buffer views all leave before the fd audit */
        CacheRegion workerA;
        CacheRegion workerB;
        CacheRegion scheduler;
        ASSERT_EQ(workerA.Setup(id, 3, metaSize, dataSize, false), Status::Ok());
        ASSERT_EQ(workerB.Setup(id, 3, metaSize, dataSize, false), Status::Ok());
        ASSERT_EQ(scheduler.Setup(id, 3, metaSize, dataSize, false), Status::Ok());

        Status outcomeA = Status::General(); /* overwritten by the threads */
        Status outcomeB = Status::General();
        Status outcomeS = Status::General();
        std::thread threadA([&]() { outcomeA = workerA.Create(); });
        std::thread threadB([&]() { outcomeB = workerB.Create(); });
        std::this_thread::sleep_for(std::chrono::milliseconds{100});
        std::thread threadS([&]() { outcomeS = scheduler.Attach(); });
        threadA.join();
        threadB.join();
        threadS.join();

        ASSERT_EQ(outcomeA, Status::Ok());
        ASSERT_EQ(outcomeB, Status::Ok());
        ASSERT_EQ(outcomeS, Status::Ok());
        EXPECT_NE(workerA.Creator(), workerB.Creator()); /* the race had exactly one winner */
        EXPECT_FALSE(scheduler.Creator());

        /* the workers open the pool while the magic is still absent; their Open
         * parks until the initializing Create publishes */
        std::optional<Expected<CacheBuffer>> viewA;
        std::optional<Expected<CacheBuffer>> viewB;
        std::thread openA([&]() {
            viewA.emplace(CacheBuffer::Open(workerA.MetaRegion(), workerA.DataRegion()));
        });
        std::thread openB([&]() {
            viewB.emplace(CacheBuffer::Open(workerB.MetaRegion(), workerB.DataRegion()));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds{100});
        auto created =
            CacheBuffer::Create(scheduler.MetaRegion(), scheduler.DataRegion(), kSlots, kSlotSize);
        openA.join();
        openB.join();

        ASSERT_TRUE(created.HasValue());
        ASSERT_TRUE(viewA.has_value() && viewA->HasValue());
        ASSERT_TRUE(viewB.has_value() && viewB->HasValue());
        CacheBuffer& pool = *created;

        const BlockId key = KeyOf(1);
        const std::vector<std::byte> pattern = [&]() {
            std::vector<std::byte> bytes(kSlotSize);
            uint64_t word = 0xc0ffee11b0a7ba5eull;
            for (std::size_t off = 0; off + sizeof(word) <= bytes.size(); off += sizeof(word)) {
                std::memcpy(bytes.data() + off, &word, sizeof(word));
            }
            return bytes;
        }();

        ASSERT_TRUE(pool.PrepareLoad(key).Success());
        auto acquired = (*viewA)->AcquireLoad(key);
        ASSERT_TRUE(acquired.HasValue());
        CacheBuffer::LoadHandle owner = *acquired;
        ASSERT_TRUE(owner.Owner());
        std::memcpy(owner.Data(), pattern.data(), kSlotSize);
        owner.MarkReady();
        ASSERT_TRUE(pool.FinishLoad(key, true).Success());
        EXPECT_TRUE(pool.Exist(key));

        auto reading = (*viewB)->AcquireLoad(key);
        ASSERT_TRUE(reading.HasValue());
        EXPECT_EQ(std::memcmp(reading->Data(), pattern.data(), kSlotSize), 0);
    }

    EXPECT_EQ(CountOpenFds(), fdBaseline); /* nothing survived the teardown */
}

TEST(CacheRegionTest, DomainJoinsAcrossForkedProcesses)
{
    constexpr std::size_t kMeta = 8192;
    constexpr std::size_t kData = 64 * 1024;
    constexpr int kChildren = 2; /* the parent joins as the third sharer */
    const std::string id = UniqueTestId();

    std::int32_t notify[2] = {-1, -1};
    std::int32_t go[2] = {-1, -1};
    ASSERT_EQ(::pipe(notify), 0);
    ASSERT_EQ(::pipe(go), 0);

    std::vector<pid_t> children;
    for (int i = 0; i < kChildren && ::fflush(nullptr) == 0; ++i) {
        const pid_t pid = ::fork();
        if (pid < 0) { break; }
        if (pid == 0) {
            ::close(notify[0]);
            ::close(go[1]);
            CacheRegion region;
            const bool joined =
                region.Setup(id, kChildren + 1, kMeta, kData, false) == Status::Ok() &&
                region.Create() == Status::Ok();
            /* the loser's Create returns Ok as well: only Creator() tells
             * the race outcome apart from the fallback join */
            const char flag = (joined && region.Creator()) ? 1 : 0;
            (void)!::write(notify[1], &flag, 1);
            char goByte = 0;
            (void)!::read(go[0], &goByte, 1); /* park until the parent has written */
            const auto* meta = static_cast<const unsigned char*>(region.MetaRegion());
            const auto* data = static_cast<const unsigned char*>(region.DataRegion());
            const bool seen = meta != nullptr && data != nullptr && meta[0] == 0xA1 &&
                              data[0] == 0xB2 && data[kData - 1] == 0xB3;
            ::_exit(joined && seen ? 0 : 1);
        }
        children.push_back(pid);
    }
    ::close(notify[1]);
    ::close(go[0]);
    ASSERT_EQ(children.size(), std::size_t{kChildren}) << "fork failed";

    CacheRegion region;
    ASSERT_EQ(region.Setup(id, kChildren + 1, kMeta, kData, false), Status::Ok());
    ASSERT_EQ(region.Attach(), Status::Ok());
    EXPECT_FALSE(region.Creator());

    int creators = 0;
    for (std::size_t i = 0; i < children.size(); ++i) {
        char flag = 0;
        ASSERT_EQ(::read(notify[0], &flag, 1), 1);
        creators += flag;
    }
    EXPECT_EQ(creators, 1); /* the children's race had exactly one winner */

    auto* meta = static_cast<unsigned char*>(region.MetaRegion());
    auto* data = static_cast<unsigned char*>(region.DataRegion());
    meta[0] = 0xA1;
    data[0] = 0xB2;
    data[kData - 1] = 0xB3;

    for (std::size_t i = 0; i < children.size(); ++i) {
        const char goByte = 1;
        ASSERT_EQ(::write(go[1], &goByte, 1), 1);
    }
    for (const pid_t pid : children) {
        int status = 0;
        ASSERT_EQ(::waitpid(pid, &status, 0), pid);
        EXPECT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0); /* the child saw the parent's writes */
    }
    ::close(notify[0]);
    ::close(go[1]);
}

}  // namespace
}  // namespace UC::Store
