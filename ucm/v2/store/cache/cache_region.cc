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
/* Must precede every include: memfd_create, MFD_HUGETLB, F_ADD_SEALS, accept4,
 * MADV_HUGEPAGE all live behind _GNU_SOURCE. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#include "cache_region.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <linux/memfd.h>
#include <linux/mempolicy.h>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include "logger.h"

namespace UC::Store {
namespace {

constexpr std::size_t kMaxUniqueIdLen = 96;  // keeps the derived names inside their budgets
constexpr std::chrono::milliseconds kConnectTimeout{30000};
constexpr std::chrono::milliseconds kTouchTimeout{300000};
constexpr std::chrono::milliseconds kHandshakeTimeout{300000};
constexpr std::chrono::milliseconds kConnectRetryInterval{200};
constexpr std::chrono::milliseconds kServePollSlice{100};  // stop-flag check rhythm, not a deadline
constexpr std::size_t kListenBacklogSlack = 8;
constexpr std::size_t kHandshakeFds = 2;
constexpr std::size_t kMaxHandshakeFds = 4;  // room to report a wrong count instead of truncation
constexpr std::size_t kControlBufferSize = CMSG_SPACE(kMaxHandshakeFds * sizeof(std::int32_t));
constexpr char kHandshakeByte = 'R';  // dummy payload: separates delivery from EOF
constexpr std::size_t kNodeWordBits = sizeof(unsigned long) * 8;
constexpr std::size_t kNodeMaskBits = 1024;  // the kernel's node-index ceiling
constexpr std::size_t kNodeMaskWords = kNodeMaskBits / kNodeWordBits;
using NodeMask = std::array<unsigned long, kNodeMaskWords>;

std::size_t PageSize() noexcept { return static_cast<std::size_t>(::sysconf(_SC_PAGESIZE)); }

constexpr std::size_t RoundUp(std::size_t value, std::size_t unit) noexcept
{
    return ((value + unit - 1) / unit) * unit;
}

constexpr bool IsUniqueIdChar(char c) noexcept
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '_' || c == '-';
}

std::string AbstractName(const std::string& uniqueId) { return "ucm." + uniqueId + ".region"; }

/** @brief Name of one region memfd, visible in /proc/self/fd. */
std::string MemfdName(const std::string& uniqueId, const char* region)
{
    return AbstractName(uniqueId) + '.' + region;
}

/**
 * @brief Builds the abstract-namespace address of the domain.
 * @note  The addrlen is part of the abstract name: binding, connecting, and
 *        falling back from a lost race all pass this exact length, never
 *        sizeof(sockaddr_un), or they would name a different socket.
 */
Status MakeAbstractAddress(const std::string& uniqueId, sockaddr_un& addr, socklen_t& addrLen)
{
    const std::string name = AbstractName(uniqueId);
    const std::size_t total = 1 + name.size();  // leading NUL switches to the abstract namespace
    if (uniqueId.empty() || total > sizeof(sockaddr_un::sun_path)) {
        return Status::InvalidParam("abstract name '{}' does not fit sun_path", name);
    }
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, name.data(), name.size());
    addrLen = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + total);
    return Status::Ok();
}

/**
 * @brief One owned descriptor: closed on scope exit until released.
 */
struct FdGuard {
    std::int32_t fd = -1;

    FdGuard() noexcept = default;
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;

    ~FdGuard()
    {
        if (fd >= 0) { ::close(fd); }
    }

    /** @brief Keeps the descriptor and drops the cleanup duty. */
    std::int32_t Release() noexcept { return std::exchange(fd, -1); }
};

/**
 * @brief Creates one region file: a memfd, sized, sealed against growing and
 *        shrinking.
 * @param[out] fdOut         The descriptor, set only on success: every
 *                           failure closes the half-built file inside.
 * @param[out] mapSizeOut    The size to map: the requested size, rounded up
 *                           to the huge page size on a force-huge region.
 * @param[out] blockSizeOut  The file's block size (the huge page size on a
 *                           hugetlb file, the page size otherwise).
 * @note  A force-huge region never falls back to normal pages: every
 *        failure of the hugetlb path is a hard error here.
 * @note  Seals freeze the size only; writable shared mappings must stay
 *        allowed, so F_SEAL_WRITE never enters the mask.
 */
Status CreateSealedMemfd(const std::string& name, bool hugePages, std::size_t size,
                         std::int32_t& fdOut, std::size_t& mapSizeOut, std::size_t& blockSizeOut)
{
    unsigned int flags = MFD_CLOEXEC | MFD_ALLOW_SEALING;
    if (hugePages) { flags |= MFD_HUGETLB | MFD_HUGE_2MB; }

    FdGuard file;
    file.fd = ::memfd_create(name.c_str(), flags);
    if (file.fd < 0) {
        return Status::OsApiError("memfd_create '{}' failed: {}", name, std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(file.fd, &st) != 0) {
        return Status::OsApiError("fstat of memfd '{}' failed: {}", name, std::strerror(errno));
    }
    const std::size_t requested =
        hugePages ? RoundUp(size, static_cast<std::size_t>(st.st_blksize)) : size;
    if (::ftruncate(file.fd, static_cast<off_t>(requested)) != 0) {
        return Status::OsApiError("ftruncate of memfd '{}' to {} bytes failed: {}", name, requested,
                                  std::strerror(errno));
    }

    /* Confirm what the kernel kept before freezing it: the joining sharers
     * validate the received file against this exact size. */
    struct stat sized{};
    if (::fstat(file.fd, &sized) != 0) {
        return Status::OsApiError("fstat of memfd '{}' failed: {}", name, std::strerror(errno));
    }
    mapSizeOut = static_cast<std::size_t>(sized.st_size);
    blockSizeOut = static_cast<std::size_t>(sized.st_blksize);
    const std::size_t expected = hugePages ? RoundUp(size, blockSizeOut) : size;
    if (mapSizeOut != expected) {
        return Status::OsApiError("memfd '{}' holds {} bytes instead of the expected {}", name,
                                  mapSizeOut, expected);
    }

    if (::fcntl(file.fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK) != 0) {
        return Status::OsApiError("sealing of memfd '{}' failed: {}", name, std::strerror(errno));
    }
    fdOut = file.Release();
    return Status::Ok();
}

/** @brief Maps one region shared read-write; sets mapOut only on success. */
Status MapRegion(std::int32_t fd, std::size_t len, void*& mapOut)
{
    void* p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        return Status::OsApiError("mmap of {} bytes failed: {}", len, std::strerror(errno));
    }
    mapOut = p;
    return Status::Ok();
}

/** @brief Asks for transparent huge pages; opportunistic, never fatal. */
void AdviseHugePage(void* map, std::size_t len)
{
    if (::madvise(map, len, MADV_HUGEPAGE) != 0) {
        UC_WARN("CacheRegion: MADV_HUGEPAGE failed ({}); continuing with normal pages",
                std::strerror(errno));
    }
}

/**
 * @brief Working set of a bootstrap with cleanup: every resource the
 *        allocation or the join path opens, in one place.
 * @note  Each step stores what it acquired into the guard and simply
 *       returns on failure -- the destructor releases what was stored;
 *       Release keeps it once it belongs to the members or the thread.
 * @note  The listener is only opened by the allocation path; a join
 *       leaves it untouched.
 */
struct RegionGuard {
    std::int32_t listenerFd = -1;
    std::int32_t metaFd = -1;
    std::int32_t dataFd = -1;
    void* metaMap = nullptr;
    void* dataMap = nullptr;
    std::size_t metaLen = 0;
    std::size_t dataLen = 0;

    RegionGuard() noexcept = default;
    RegionGuard(const RegionGuard&) = delete;
    RegionGuard& operator=(const RegionGuard&) = delete;

    ~RegionGuard()
    {
        if (metaMap != nullptr) { ::munmap(metaMap, metaLen); }
        if (dataMap != nullptr) { ::munmap(dataMap, dataLen); }
        if (metaFd >= 0) { ::close(metaFd); }
        if (dataFd >= 0) { ::close(dataFd); }
        if (listenerFd >= 0) { ::close(listenerFd); }
    }

    /** @brief Drops the cleanup duty without touching anything held. */
    void Release() noexcept
    {
        listenerFd = -1;
        metaFd = -1;
        dataFd = -1;
        metaMap = nullptr;
        dataMap = nullptr;
        metaLen = 0;
        dataLen = 0;
    }
};

/**
 * @brief Advises both regions: always the meta region, the data region
 *        only when it is not a hugetlb mapping -- madvise would only
 *        reject that one.
 */
void AdviseTransparentHuge(const RegionGuard& regions, bool dataOnHugetlb)
{
    AdviseHugePage(regions.metaMap, regions.metaLen);
    if (!dataOnHugetlb) { AdviseHugePage(regions.dataMap, regions.dataLen); }
}

/**
 * @brief Parses a kernel node list ("0", "0-3", "0-1,5") into a mask.
 * @note  The format of Mems_allowed_list: inclusive ranges and single
 *       nodes, comma-separated, no padding.
 */
Expected<NodeMask> ParseNodeList(const std::string& text)
{
    NodeMask nodes{};
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    std::size_t ranges = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::uint32_t lo = 0;
        auto loHit = std::from_chars(begin + pos, end, lo);
        if (loHit.ec != std::errc{} || loHit.ptr == begin + pos) {
            return Status::General("'{}' is not a kernel node list", text);
        }
        pos = static_cast<std::size_t>(loHit.ptr - begin);
        std::uint32_t hi = lo;
        if (pos < text.size() && text[pos] == '-') {
            ++pos;
            auto hiHit = std::from_chars(begin + pos, end, hi);
            if (hiHit.ec != std::errc{} || hiHit.ptr == begin + pos) {
                return Status::General("'{}' is not a kernel node list", text);
            }
            pos = static_cast<std::size_t>(hiHit.ptr - begin);
        }
        if (lo > hi || hi >= kNodeMaskBits) {
            return Status::General("'{}' is not a kernel node list", text);
        }
        for (std::uint32_t node = lo; node <= hi; ++node) {
            nodes[node / kNodeWordBits] |= 1UL << (node % kNodeWordBits);
        }
        ++ranges;
        if (pos < text.size()) {
            if (text[pos] != ',') {
                return Status::General("'{}' is not a kernel node list", text);
            }
            ++pos;
        }
    }
    if (ranges == 0) { return Status::General("the node list is empty"); }
    return nodes;
}

/**
 * @brief Asks the kernel for the nodes this process may allocate from.
 * @note  The answer is the Mems_allowed_list line of /proc/self/status:
 *       the allocator's own view, already reduced by every cpuset
 *       restriction. The mempolicy syscall reporting the same set is
 *       denied by common container seccomp profiles; the file is
 *       readable everywhere.
 */
Expected<NodeMask> GetAllowedNodes()
{
    static constexpr char kSelfStatusPath[] = "/proc/self/status";
    FdGuard status;
    status.fd = ::open(kSelfStatusPath, O_RDONLY | O_CLOEXEC);
    if (status.fd < 0) {
        return Status::OsApiError("opening {} failed: {}", kSelfStatusPath, std::strerror(errno));
    }
    std::string text;
    char chunk[4096];
    for (;;) {
        const ssize_t got = ::read(status.fd, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR) { continue; }
            return Status::OsApiError("reading {} failed: {}", kSelfStatusPath,
                                      std::strerror(errno));
        }
        if (got == 0) { break; }
        text.append(chunk, static_cast<std::size_t>(got));
    }

    static constexpr char kField[] = "Mems_allowed_list:";
    const std::size_t field = text.find(kField);
    if (field == std::string::npos) {
        return Status::General("{} holds no Mems_allowed_list", kSelfStatusPath);
    }
    const std::size_t eol = text.find('\n', field);
    const std::size_t stop = eol == std::string::npos ? text.size() : eol;
    const std::size_t value = text.find_first_not_of(" \t", field + sizeof(kField) - 1);
    if (value == std::string::npos || value >= stop) {
        return Status::General("{} holds an empty Mems_allowed_list", kSelfStatusPath);
    }
    return ParseNodeList(text.substr(value, stop - value));
}

/**
 * @brief First-touch pass over one region: one zero write per page, bounded by
 *        a shared deadline and abort flag.
 * @note  A fresh mapping reads as zeros, so the write keeps the content and
 *       only forces the fault; running it before Create returns is what
 *       keeps that premise true against the caller's own writes.
 * @return True if every page was touched before the deadline, false on timeout.
 */
bool TouchRegion(volatile char* base, std::size_t len, std::size_t stride,
                 std::chrono::steady_clock::time_point deadline,
                 std::atomic<bool>& timedOut) noexcept
{
    constexpr std::size_t kTouchCheckInterval = 1024;
    std::size_t touched = 0;
    for (std::size_t off = 0; off < len; off += stride) {
        if ((touched % kTouchCheckInterval) == 0) {
            if (timedOut.load(std::memory_order_relaxed)) { return false; }
            if (std::chrono::steady_clock::now() >= deadline) {
                timedOut.store(true, std::memory_order_relaxed);
                return false;
            }
        }
        base[off] = 0;
        ++touched;
    }
    return !timedOut.load(std::memory_order_relaxed);
}

bool TouchRegionParallel(volatile char* base, std::size_t len, std::size_t stride,
                         std::chrono::steady_clock::time_point deadline,
                         std::atomic<bool>& timedOut)
{
    constexpr std::size_t kMinTouchPages = 2048;
    constexpr std::size_t kTouchPagesPerLane = 1024;
    constexpr std::size_t kMaxTouchLanes = 8;
    constexpr std::size_t kTouchChunkAlign = 2 * 1024 * 1024;
    const std::size_t pages = len / stride;
    if (pages < kMinTouchPages) { return TouchRegion(base, len, stride, deadline, timedOut); }
    std::size_t lanes = std::min(pages / kTouchPagesPerLane, kMaxTouchLanes);
    if (const unsigned carrying = std::thread::hardware_concurrency(); carrying != 0) {
        lanes = std::min<std::size_t>(lanes, carrying);
    }
    if (lanes < 2) { return TouchRegion(base, len, stride, deadline, timedOut); }
    // The chunks stay on huge-page boundaries, equal in span, with only
    // the remainder riding the last lane -- the caller's own share.
    const std::size_t quantum = std::max(stride, kTouchChunkAlign);
    const std::size_t chunk = std::max(quantum, len / lanes / quantum * quantum);
    std::thread workforce[kMaxTouchLanes];
    std::size_t spawned = 0;
    std::size_t lane = 0;
    for (; lane + 1 < lanes; ++lane) {  // the last lane is the caller's
        if (timedOut.load(std::memory_order_relaxed)) { break; }
        const std::size_t off = lane * chunk;
        if (off >= len) { break; }
        try {
            std::thread started(TouchRegion, base + off, std::min(chunk, len - off), stride,
                                deadline, std::ref(timedOut));
            workforce[spawned++] = std::move(started);
        } catch (...) {
            break;  // the caller walks the lanes that never started
        }
    }
    for (; lane < lanes; ++lane) {
        if (timedOut.load(std::memory_order_relaxed)) { break; }
        const std::size_t off = lane * chunk;
        if (off < len) {
            TouchRegion(base + off, std::min(chunk, len - off), stride, deadline, timedOut);
        }
    }
    for (std::size_t touched = 0; touched < spawned; ++touched) { workforce[touched].join(); }
    return !timedOut.load(std::memory_order_relaxed);
}

/**
 * @brief Sends the handshake: one byte carrying both region descriptors.
 * @note  One byte, never zero: a zero-length message is indistinguishable
 *       from end-of-stream on the receiver's side.
 */
Status SendHandshake(std::int32_t conn, std::int32_t metaFd, std::int32_t dataFd)
{
    const char byte = kHandshakeByte;
    iovec iov{};
    iov.iov_base = const_cast<char*>(&byte);
    iov.iov_len = 1;
    alignas(cmsghdr) std::array<char, CMSG_SPACE(kHandshakeFds * sizeof(std::int32_t))> control{};

    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    cmsghdr* cmsg = reinterpret_cast<cmsghdr*>(control.data());
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(kHandshakeFds * sizeof(std::int32_t));
    const std::int32_t fds[kHandshakeFds] = {metaFd, dataFd};
    std::memcpy(CMSG_DATA(cmsg), fds, sizeof(fds));
    msg.msg_control = control.data();
    msg.msg_controllen = cmsg->cmsg_len;  // exactly the written chain, no trailing zeros

    ssize_t sent = 0;
    do {
        sent = ::sendmsg(conn, &msg, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent < 0) {
        return Status::OsApiError("handshake sendmsg failed: {}", std::strerror(errno));
    }
    if (sent != 1) { return Status::General("handshake sent {} of 1 bytes", sent); }
    return Status::Ok();
}

/**
 * @brief Collects the descriptors of one recvmsg; every collected descriptor
 *        is an owned duplicate. Descriptors beyond the array capacity are
 *        closed right away.
 */
void CollectHandshakeFds(msghdr& msg, std::array<std::int32_t, kMaxHandshakeFds>& fds,
                         std::size_t& count)
{
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) { continue; }
        const std::size_t inCmsg = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(std::int32_t);
        const auto* data = reinterpret_cast<const std::int32_t*>(CMSG_DATA(cmsg));
        for (std::size_t i = 0; i < inCmsg; ++i) {
            if (count < fds.size()) {
                fds[count] = data[i];
                ++count;
            } else {
                ::close(data[i]);
            }
        }
    }
}

/**
 * @brief Waits until the handshake socket is readable or closed, bounded by timeout.
 */
Status WaitHandshakeReadable(std::int32_t conn, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return Status::Timeout(
                "handshake recvmsg timed out after {} ms; the creator may be out of host memory, "
                "try reducing cache_buffer_capacity_gb (recommended <= 160 / local_dp_size)",
                timeout.count());
        }
        const auto leftMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int pollMs = static_cast<int>(std::min<std::chrono::milliseconds::rep>(
            std::max<std::chrono::milliseconds::rep>(leftMs, 1), std::numeric_limits<int>::max()));
        pollfd pfd{};
        pfd.fd = conn;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, pollMs);
        if (ready > 0) { return Status::Ok(); }
        if (ready == 0) { continue; }
        if (errno == EINTR) { continue; }
        return Status::OsApiError("handshake poll failed: {}", std::strerror(errno));
    }
}

/**
 * @brief Receives the handshake: exactly one byte carrying exactly the two
 *        region descriptors.
 * @note  Descriptors may legally ride a zero-length message, so they are
 *       collected on every non-error path before the message itself is
 *       judged; every rejection path closes what arrived.
 */
Status ReceiveHandshake(std::int32_t conn, std::chrono::milliseconds timeout,
                        std::int32_t& metaFdOut, std::int32_t& dataFdOut)
{
    if (Status st = WaitHandshakeReadable(conn, timeout); st.Failure()) { return st; }

    char byte = 0;
    iovec iov{};
    iov.iov_base = &byte;
    iov.iov_len = 1;
    alignas(cmsghdr) std::array<char, kControlBufferSize> control{};

    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.data();
    msg.msg_controllen = control.size();

    ssize_t got = 0;
    do {
        got = ::recvmsg(conn, &msg, MSG_CMSG_CLOEXEC);
    } while (got < 0 && errno == EINTR);
    if (got < 0) {
        return Status::OsApiError("handshake recvmsg failed: {}", std::strerror(errno));
    }

    std::array<std::int32_t, kMaxHandshakeFds> fds{};
    std::size_t count = 0;
    CollectHandshakeFds(msg, fds, count);
    const auto closeAll = [&fds, count]() {
        for (std::size_t i = 0; i < count; ++i) { ::close(fds[i]); }
    };
    if (got == 0) {
        closeAll();
        return Status::General("the peer closed the connection during the handshake");
    }
    if (got != 1) {
        closeAll();
        return Status::Unhealthy("handshake delivered {} bytes instead of 1", got);
    }
    if ((msg.msg_flags & MSG_CTRUNC) != 0) {
        closeAll();
        return Status::InvalidParam(
            "handshake carries more ancillary data than the protocol allows");
    }
    if (count != kHandshakeFds) {
        closeAll();
        return Status::Unhealthy("handshake delivered {} descriptors instead of {}", count,
                                 kHandshakeFds);
    }
    metaFdOut = fds[0];
    dataFdOut = fds[1];
    return Status::Ok();
}

/**
 * @brief Everything one bootstrap allocates, held by value and split across
 *        two phases: Create interleaves and first-touches the mappings in
 *        the foreground; the serve thread -- which never touches the
 *        CacheRegion object, so the object may move while the thread runs
 *        -- hands the descriptors to the peers. The listener is owned by
 *        the thread alone; the two region descriptors are borrowed
 *        read-only, their ownership stays with the object.
 */
struct ServeCtx {
    std::int32_t listenerFd = -1;
    std::int32_t metaFd = -1;
    std::int32_t dataFd = -1;
    void* metaMap = nullptr;
    std::size_t metaLen = 0;
    std::size_t metaStride = 0;
    void* dataMap = nullptr;
    std::size_t dataLen = 0;
    std::size_t dataStride = 0;
    std::size_t remaining = 0;  // sharers still to serve
    std::string uniqueId;       // domain identity for the log messages
    std::shared_ptr<std::atomic_bool> stop;
};

/**
 * @brief Spreads both mappings over the allowed NUMA nodes before their
 *        first touch: an interleave policy takes each fault to the next
 *        node in turn, so no single node hosts the whole region.
 * @note  Opportunistic: a denial -- common container seccomp profiles
 *       reject the call -- only loses the spreading; the mappings fault
 *       in on the default policy instead.
 */
void AdviseInterleave(const ServeCtx& ctx)
{
    auto nodes = GetAllowedNodes();
    if (!nodes) {
        UC_WARN("CacheRegion '{}': no NUMA node list ({}); continuing with the default placement",
                ctx.uniqueId, nodes.Error().ToString());
        return;
    }
    if (::syscall(SYS_mbind, ctx.metaMap, ctx.metaLen, MPOL_INTERLEAVE, nodes.Value().data(),
                  kNodeMaskBits, 0) != 0) {
        UC_WARN(
            "CacheRegion '{}': interleaving the meta region failed ({}); continuing with the "
            "default placement",
            ctx.uniqueId, std::strerror(errno));
        return;  // the same denial would only repeat for the data region
    }
    if (::syscall(SYS_mbind, ctx.dataMap, ctx.dataLen, MPOL_INTERLEAVE, nodes.Value().data(),
                  kNodeMaskBits, 0) != 0) {
        UC_WARN(
            "CacheRegion '{}': interleaving the data region failed ({}); continuing with the "
            "default placement",
            ctx.uniqueId, std::strerror(errno));
    }
}

/**
 * @brief First-touches both mappings of the ctx, the meta region first.
 * @note  Create runs this before spawning the serve thread: every page
 *       faults exactly once, on this process, before any descriptor
 *       leaves it.
 */
Status TouchPages(const ServeCtx& ctx, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::atomic<bool> timedOut{false};
    if (!TouchRegionParallel(static_cast<volatile char*>(ctx.metaMap), ctx.metaLen, ctx.metaStride,
                             deadline, timedOut) ||
        !TouchRegionParallel(static_cast<volatile char*>(ctx.dataMap), ctx.dataLen, ctx.dataStride,
                             deadline, timedOut)) {
        return Status::Timeout(
            "CacheRegion '{}': touching pages ({} bytes) timed out after {} ms; host memory may "
            "be insufficient, try reducing cache_buffer_capacity_gb (recommended <= 160 / "
            "local_dp_size)",
            ctx.uniqueId, ctx.metaLen + ctx.dataLen, timeout.count());
    }
    return Status::Ok();
}

/**
 * @brief Body of the winner's background thread: serve the remaining
 *        sharers, then exit.
 * @note  A failed handshake is logged and not counted; the thread keeps
 *       waiting for the real peers.
 */
void ServeLoop(ServeCtx ctx)
{
    while (!ctx.stop->load() && ctx.remaining > 0) {
        pollfd pfd{};
        pfd.fd = ctx.listenerFd;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, static_cast<int>(kServePollSlice.count()));
        if (ready < 0) {
            if (errno == EINTR) { continue; }
            UC_ERROR("CacheRegion '{}': poll on the listener failed: {}", ctx.uniqueId,
                     std::strerror(errno));
            break;
        }
        if (ready == 0) { continue; }

        const std::int32_t conn = ::accept4(ctx.listenerFd, nullptr, nullptr, SOCK_CLOEXEC);
        if (conn < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK ||
                errno == ECONNABORTED) {
                continue;
            }
            UC_ERROR("CacheRegion '{}': accept failed: {}", ctx.uniqueId, std::strerror(errno));
            break;  // the listener is unusable: stop serving
        }
        const Status st = SendHandshake(conn, ctx.metaFd, ctx.dataFd);
        if (st.Failure()) {
            UC_ERROR("CacheRegion '{}': handshake with a peer failed: {}", ctx.uniqueId,
                     st.ToString());
        } else {
            --ctx.remaining;
        }
        ::close(conn);
    }
    ::close(ctx.listenerFd);  // also releases the abstract name
}

/**
 * @brief Validates one received descriptor against the Setup parameters.
 * @param[out] mapSizeOut  The file size, the length to map.
 * @note  Regular file; exact size on a normal region; block size beyond the
 *       page size plus the size rounded up to it on a force-huge region.
 */
Status ValidateRegion(std::int32_t fd, const char* region, bool expectHuge,
                      std::size_t expectedSize, std::size_t& mapSizeOut)
{
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        return Status::OsApiError("fstat of the {} region failed: {}", region,
                                  std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        return Status::Unhealthy("the {} region is not a regular file", region);
    }
    const std::size_t blockSize = static_cast<std::size_t>(st.st_blksize);
    const std::size_t size = static_cast<std::size_t>(st.st_size);
    if (expectHuge) {
        if (blockSize <= PageSize()) {
            return Status::Unhealthy("the {} region is not on huge pages (block size {})", region,
                                     blockSize);
        }
        const std::size_t expected = RoundUp(expectedSize, blockSize);
        if (size != expected) {
            return Status::Unhealthy("the {} region holds {} bytes instead of the expected {}",
                                     region, size, expected);
        }
    } else if (size != expectedSize) {
        return Status::Unhealthy("the {} region holds {} bytes instead of the expected {}", region,
                                 size, expectedSize);
    }
    mapSizeOut = size;
    return Status::Ok();
}

/**
 * @brief Connects to the domain listener, retrying until the deadline.
 * @note  The name may appear slightly before the winner reaches listen,
 *       and a dead winner makes it vanish again: ENOENT, ECONNREFUSED,
 *       and EINTR all mean "try again"; every other failure is final.
 * @return The connected descriptor, or the failure that ended the wait.
 */
Expected<std::int32_t> ConnectWithRetry(const sockaddr_un& addr, socklen_t addrLen,
                                        const std::chrono::milliseconds& timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        const std::int32_t fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) {
            return Status::OsApiError("socket creation failed: {}", std::strerror(errno));
        }
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), addrLen) == 0) { return fd; }
        const int err = errno;  // captured before close can clobber it
        ::close(fd);
        if (err != ENOENT && err != ECONNREFUSED && err != EINTR) {
            return Status::OsApiError("connect to the domain failed: {}", std::strerror(err));
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return Status::Timeout("connect to the domain timed out after {} ms", timeout.count());
        }
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        std::this_thread::sleep_for(std::min(kConnectRetryInterval, left));
    }
}

/**
 * @brief Joins the domain: connect with retry, handshake, validate both
 *        descriptors, map both regions.
 * @note  The winner's first touch precedes its first handshake, so a joined
 *       mapping arrives fully populated; the recvmsg simply waits for it.
 */
Status AttachDomain(const std::string& uniqueId, std::size_t metaSize, std::size_t dataSize,
                    bool forceHugePage, const std::chrono::milliseconds& connectTimeout,
                    const std::chrono::milliseconds& handshakeTimeout, RegionGuard& regions)
{
    sockaddr_un addr{};
    socklen_t addrLen = 0;
    if (Status st = MakeAbstractAddress(uniqueId, addr, addrLen); st.Failure()) { return st; }

    auto conn = ConnectWithRetry(addr, addrLen, connectTimeout);
    if (!conn) { return conn.Error(); }

    Status st = ReceiveHandshake(conn.Value(), handshakeTimeout, regions.metaFd, regions.dataFd);
    ::close(conn.Value());  // the handshake is the only traffic of a join
    if (st.Failure()) { return st; }

    st = ValidateRegion(regions.metaFd, "meta", false, metaSize, regions.metaLen);
    if (st.Failure()) { return st; }
    st = ValidateRegion(regions.dataFd, "data", forceHugePage, dataSize, regions.dataLen);
    if (st.Failure()) { return st; }

    st = MapRegion(regions.metaFd, regions.metaLen, regions.metaMap);
    if (st.Failure()) { return st; }
    st = MapRegion(regions.dataFd, regions.dataLen, regions.dataMap);
    if (st.Failure()) { return st; }

    AdviseTransparentHuge(regions, forceHugePage);
    return Status::Ok();
}

}  // namespace

CacheRegion::~CacheRegion() { Unwind(); }

/** @brief Delegates to the default state, then reuses the move assignment:
 *        one member-transfer implementation for both forms. */
CacheRegion::CacheRegion(CacheRegion&& other) noexcept : CacheRegion() { *this = std::move(other); }

CacheRegion& CacheRegion::operator=(CacheRegion&& other) noexcept
{
    if (this != &other) {
        Unwind();
        phase_ = other.phase_;
        creator_ = other.creator_;
        forceHugePage_ = other.forceHugePage_;
        nSharer_ = other.nSharer_;
        uniqueId_ = std::move(other.uniqueId_);
        metaSize_ = other.metaSize_;
        dataSize_ = other.dataSize_;
        mapMetaSize_ = other.mapMetaSize_;
        mapDataSize_ = other.mapDataSize_;
        connectTimeout_ = other.connectTimeout_;
        touchTimeout_ = other.touchTimeout_;
        handshakeTimeout_ = other.handshakeTimeout_;
        metaFd_ = std::exchange(other.metaFd_, -1);
        dataFd_ = std::exchange(other.dataFd_, -1);
        metaMap_ = std::exchange(other.metaMap_, nullptr);
        dataMap_ = std::exchange(other.dataMap_, nullptr);
        serveThread_ = std::move(other.serveThread_);
        serveStop_ = std::move(other.serveStop_);
        other.phase_ = Phase::kEmpty;
        other.creator_ = false;
        other.forceHugePage_ = false;
        other.nSharer_ = 0;
        other.metaSize_ = 0;
        other.dataSize_ = 0;
        other.mapMetaSize_ = 0;
        other.mapDataSize_ = 0;
        other.connectTimeout_ = {};
        other.touchTimeout_ = {};
        other.handshakeTimeout_ = {};
    }
    return *this;
}

Status CacheRegion::Setup(const std::string& uniqueId, std::size_t nSharer, std::size_t metaSize,
                          std::size_t dataSize, bool forceHugePage)
{
    if (phase_ != Phase::kEmpty) {
        return Status::InvalidParam("CacheRegion::Setup: the instance is already set up");
    }
    if (uniqueId.empty() || uniqueId.size() > kMaxUniqueIdLen) {
        return Status::InvalidParam("CacheRegion::Setup: uniqueId must hold 1..{} bytes",
                                    kMaxUniqueIdLen);
    }
    for (const char c : uniqueId) {
        if (!IsUniqueIdChar(c)) {
            return Status::InvalidParam(
                "CacheRegion::Setup: uniqueId character '{}' is not allowed", c);
        }
    }
    if (nSharer == 0 || metaSize == 0 || dataSize == 0) {
        return Status::InvalidParam(
            "CacheRegion::Setup: nSharer, metaSize, and dataSize must be positive");
    }

    uniqueId_ = uniqueId;
    nSharer_ = nSharer;
    metaSize_ = metaSize;
    dataSize_ = dataSize;
    forceHugePage_ = forceHugePage;
    connectTimeout_ = kConnectTimeout;
    touchTimeout_ = kTouchTimeout;
    handshakeTimeout_ = kHandshakeTimeout;
    creator_ = false;
    phase_ = Phase::kReady;
    return Status::Ok();
}

bool CacheRegion::Creator() const noexcept { return creator_; }

Status CacheRegion::Create()
{
    if (phase_ != Phase::kReady) {
        return Status::InvalidParam("CacheRegion::Create: Setup must precede the bootstrap");
    }

    sockaddr_un addr{};
    socklen_t addrLen = 0;
    if (Status st = MakeAbstractAddress(uniqueId_, addr, addrLen); st.Failure()) { return st; }

    /* Race for the abstract name: keeping the bound socket wins here;
     * EADDRINUSE means another caller kept it first. */
    RegionGuard regions;
    regions.listenerFd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (regions.listenerFd < 0) {
        return Status::OsApiError("socket creation failed: {}", std::strerror(errno));
    }
    if (::bind(regions.listenerFd, reinterpret_cast<const sockaddr*>(&addr), addrLen) != 0) {
        if (errno == EADDRINUSE) { return Attach(); }
        return Status::OsApiError("bind of the abstract name failed: {}", std::strerror(errno));
    }
    if (::listen(regions.listenerFd, static_cast<int>(nSharer_ + kListenBacklogSlack)) != 0) {
        return Status::OsApiError("listen on the abstract name failed: {}", std::strerror(errno));
    }

    std::size_t metaBlk = 0;
    std::size_t dataBlk = 0;
    if (Status st = CreateSealedMemfd(MemfdName(uniqueId_, "meta"), false, metaSize_,
                                      regions.metaFd, regions.metaLen, metaBlk);
        st.Failure()) {
        return st;
    }
    if (Status st = CreateSealedMemfd(MemfdName(uniqueId_, "data"), forceHugePage_, dataSize_,
                                      regions.dataFd, regions.dataLen, dataBlk);
        st.Failure()) {
        return st;
    }

    if (Status st = MapRegion(regions.metaFd, regions.metaLen, regions.metaMap); st.Failure()) {
        return st;
    }
    if (Status st = MapRegion(regions.dataFd, regions.dataLen, regions.dataMap); st.Failure()) {
        return st;
    }

    AdviseTransparentHuge(regions, forceHugePage_);

    auto stop = std::make_shared<std::atomic_bool>(false);
    ServeCtx ctx;
    ctx.listenerFd = regions.listenerFd;
    ctx.metaFd = regions.metaFd;
    ctx.dataFd = regions.dataFd;
    ctx.metaMap = regions.metaMap;
    ctx.metaLen = regions.metaLen;
    ctx.metaStride = PageSize();
    ctx.dataMap = regions.dataMap;
    ctx.dataLen = regions.dataLen;
    ctx.dataStride = forceHugePage_ ? dataBlk : PageSize();
    ctx.remaining = nSharer_ - 1;
    ctx.uniqueId = uniqueId_;
    ctx.stop = stop;

    AdviseInterleave(ctx);
    if (Status st = TouchPages(ctx, touchTimeout_); st.Failure()) { return st; }

    try {
        serveThread_ = std::thread(ServeLoop, std::move(ctx));
    } catch (const std::system_error& e) {
        return Status::OsApiError("spawning the serve thread failed: {}", e.what());
    }

    metaFd_ = regions.metaFd;
    dataFd_ = regions.dataFd;
    metaMap_ = regions.metaMap;
    dataMap_ = regions.dataMap;
    mapMetaSize_ = regions.metaLen;
    mapDataSize_ = regions.dataLen;
    serveStop_ = std::move(stop);
    regions.Release();  // the thread owns the listener; the members own the rest
    creator_ = true;
    phase_ = Phase::kActive;
    return Status::Ok();
}

Status CacheRegion::Attach()
{
    if (phase_ != Phase::kReady) {
        return Status::InvalidParam("CacheRegion::Attach: Setup must precede the bootstrap");
    }

    RegionGuard regions;
    Status st = AttachDomain(uniqueId_, metaSize_, dataSize_, forceHugePage_, connectTimeout_,
                             handshakeTimeout_, regions);
    if (st.Failure()) { return st; }

    metaFd_ = regions.metaFd;
    dataFd_ = regions.dataFd;
    metaMap_ = regions.metaMap;
    dataMap_ = regions.dataMap;
    mapMetaSize_ = regions.metaLen;
    mapDataSize_ = regions.dataLen;
    regions.Release();
    creator_ = false;
    phase_ = Phase::kActive;
    return Status::Ok();
}

void* CacheRegion::MetaRegion() const noexcept { return metaMap_; }

void* CacheRegion::DataRegion() const noexcept { return dataMap_; }

std::size_t CacheRegion::MetaSize() const noexcept { return mapMetaSize_; }

std::size_t CacheRegion::DataSize() const noexcept { return mapDataSize_; }

void CacheRegion::Unwind() noexcept
{
    if (serveStop_ != nullptr) { serveStop_->store(true); }
    if (serveThread_.joinable()) {
        serveThread_.join();  // bounded by one poll slice or one touch check interval
    }
    serveStop_.reset();
    if (metaMap_ != nullptr) {
        ::munmap(metaMap_, mapMetaSize_);
        metaMap_ = nullptr;
    }
    if (dataMap_ != nullptr) {
        ::munmap(dataMap_, mapDataSize_);
        dataMap_ = nullptr;
    }
    mapMetaSize_ = 0;
    mapDataSize_ = 0;
    if (metaFd_ >= 0) {
        ::close(metaFd_);
        metaFd_ = -1;
    }
    if (dataFd_ >= 0) {
        ::close(dataFd_);
        dataFd_ = -1;
    }
    creator_ = false;
    if (phase_ != Phase::kEmpty) {
        phase_ = Phase::kReady;  // the post-Setup state: a retry needs no new Setup
    }
}

}  // namespace UC::Store
