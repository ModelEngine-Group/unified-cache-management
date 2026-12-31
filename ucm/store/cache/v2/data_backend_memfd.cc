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
#include "data_backend_memfd.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <linux/magic.h>
#include <linux/memfd.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#include <utility>
#include "logger/logger.h"
#include "numa/numa_policy.h"
#include "trans/buffer.h"
#include "trans/device.h"

namespace UC::Cache2 {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kConnectBackoff = std::chrono::milliseconds(10);

/* Upper bound on a single receive wait, so a huge setup budget cannot overflow
 * the millisecond count handed to the socket. */
constexpr int64_t kMaxReceiveMs = 3600 * 1000;
constexpr size_t kHugeTlb2MBytes = 2ULL << 20;
constexpr size_t kHugeTlb1GBytes = 1ULL << 30;

#ifndef MFD_HUGETLB
#define MFD_HUGETLB 0x0004U
#endif
#ifndef MFD_HUGE_SHIFT
#define MFD_HUGE_SHIFT 26
#endif
#ifndef MFD_HUGE_2MB
#define MFD_HUGE_2MB (21U << MFD_HUGE_SHIFT)
#endif
#ifndef MFD_HUGE_1GB
#define MFD_HUGE_1GB (30U << MFD_HUGE_SHIFT)
#endif
/* Deterministic across processes, unlike std::hash. */
uint64_t HashName(const std::string& name)
{
    uint64_t hash = 14695981039346656037ULL;
    for (char c : name) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    /* kInvalid is the unpublished marker in CtrlLayout::RankDataDesc. */
    if (hash == std::numeric_limits<uint64_t>::max()) { --hash; }
    return hash;
}

}  // namespace

MemfdDataBackend::MemfdDataBackend(const std::string& domainId) : domainId_(domainId) {}

MemfdDataBackend::~MemfdDataBackend() { Reset(); }

const char* MemfdDataBackend::PageBackingName(PageBacking backing)
{
    switch (backing) {
        case PageBacking::Base: return "base";
        case PageBacking::HugeTlb2M: return "hugetlb-2m";
        case PageBacking::HugeTlb1G: return "hugetlb-1g";
    }
    return "unknown";
}

size_t MemfdDataBackend::PageSizeOf(PageBacking backing, size_t systemPageSize)
{
    switch (backing) {
        case PageBacking::Base: return systemPageSize;
        case PageBacking::HugeTlb2M: return kHugeTlb2MBytes;
        case PageBacking::HugeTlb1G: return kHugeTlb1GBytes;
    }
    return 0;
}

Status MemfdDataBackend::Setup(const BackendOptions& options)
{
    if (options.rankCount == 0 || options.rankBytes == 0) {
        return Status::InvalidParam("invalid memfd geometry: ranks={} bytes={}", options.rankCount,
                                    options.rankBytes);
    }
    const long pageSize = ::sysconf(_SC_PAGESIZE);
    if (pageSize <= 0) { return Status::Error("sysconf(_SC_PAGESIZE) failed"); }
    systemPageSize_ = static_cast<size_t>(pageSize);
    tryHugeTlb1G_ = options.rankBytes >= kHugeTlb1GBytes;
    const size_t allocationAlignment = systemPageSize_;
    if (options.rankBytes > std::numeric_limits<size_t>::max() - (allocationAlignment - 1)) {
        return Status::InvalidParam("memfd rank bytes overflow while aligning: bytes={} page={}",
                                    options.rankBytes, allocationAlignment);
    }
    rankStride_ =
        (options.rankBytes + allocationAlignment - 1) / allocationAlignment * allocationAlignment;
    segments_ = std::vector<Segment>(options.rankCount);
    deviceId_ = options.deviceId;
    registrationHint_ = options.registrationHint;
    requireHostDeviceAddress_ = options.requireHostDeviceAddress;
    localPlacement_ = options.localPlacement;
    deadline_ = options.deadline;
    UC_INFO(
        "memfd setup: device={} ranks={} rank_bytes={} base_stride={} host_device={} "
        "page_policy=hugetlb-auto first_attempt={} alignment_bytes={}",
        deviceId_, options.rankCount, options.rankBytes, rankStride_, requireHostDeviceAddress_,
        tryHugeTlb1G_ ? "hugetlb-1g" : "hugetlb-2m", allocationAlignment);
    return Status::OK();
}

Status MemfdDataBackend::BindLocal(size_t rank)
{
    if (rank >= segments_.size()) { return Status::InvalidParam("rank({}) out of range", rank); }
    auto status = CreateLocalSegment(rank);
    if (status.Failure()) { return status; }
    status = RegisterSegment(rank);
    if (status.Failure()) { return status; }
    ownerRank_ = rank;
    status = StartFdServer();
    if (status.Failure()) { return status; }
    UC_INFO("memfd local segment: owner={} device={} name={} bytes={} host_device={}", rank,
            deviceId_, SegmentName(rank), segments_[rank].mem->Size(), requireHostDeviceAddress_);
    return Status::OK();
}

Status MemfdDataBackend::ExportLocal(uint64_t* handle)
{
    if (ownerRank_ >= segments_.size() || !segments_[ownerRank_].owner) {
        return Status::Error("memfd backend has no local segment bound");
    }
    /* A process-local fd cannot be published; peers fetch the real descriptor
     * over the socket instead, and this token only identifies the segment. */
    *handle = HashName(SocketName(ownerRank_));
    return Status::OK();
}

Status MemfdDataBackend::ImportPeer(size_t rank, uint64_t handle)
{
    if (rank >= segments_.size()) { return Status::InvalidParam("rank({}) out of range", rank); }
    const auto name = SocketName(rank);
    if (handle != HashName(name)) {
        return Status::InvalidParam("peer handle({}) does not match socket name of rank({})",
                                    handle, rank);
    }
    FdSocket peer;
    for (;;) {
        auto status = peer.Connect(name);
        if (status.Success()) { break; }
        if (Clock::now() >= deadline_) {
            UC_ERROR("memfd fd connect timed out: owner={} device={} rank={} name={}", ownerRank_,
                     deviceId_, rank, name);
            return Status::Timeout();
        }
        std::this_thread::sleep_for(kConnectBackoff);
    }
    int32_t fd = -1;
    /* Wait for readability under whatever is left of the setup budget, then take
     * the descriptor: RecvFd itself blocks, and a peer that connected but never
     * sent would otherwise hang Setup with no way out. A spent budget still gets
     * one immediate check, so a fast peer is not lost to scheduling. */
    const auto remainingMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - Clock::now()).count();
    const auto bounded = std::clamp<int64_t>(remainingMs, 0, kMaxReceiveMs);
    pollfd ready{peer.NativeHandle(), POLLIN, 0};
    if (::poll(&ready, 1, static_cast<int>(bounded)) <= 0) {
        UC_ERROR("memfd fd receive timed out: owner={} device={} rank={} name={}", ownerRank_,
                 deviceId_, rank, name);
        return Status::Timeout();
    }
    auto status = peer.RecvFd(fd);
    if (status.Failure()) {
        UC_ERROR("memfd fd receive failed: owner={} device={} rank={} name={} status={}",
                 ownerRank_, deviceId_, rank, name, status);
        return status;
    }
    struct stat info{};
    const bool statFailed = ::fstat(fd, &info) != 0;
    if (statFailed || info.st_size < 0 || static_cast<size_t>(info.st_size) < rankStride_) {
        ::close(fd);
        return Status::InvalidParam("peer fd of rank({}) is shorter than rank bytes({})", rank,
                                    rankStride_);
    }
    auto actualPageBacking = PageBackingOf(fd);
    if (!actualPageBacking) {
        ::close(fd);
        return actualPageBacking.Error();
    }
    /* Peers can fall back independently; map the owner's actual fd length. */
    auto mem = std::make_unique<MemFd>();
    status = mem->Adopt(fd, static_cast<size_t>(info.st_size));
    if (status.Failure()) { return status; }
    auto& segment = segments_[rank];
    segment.mem = std::move(mem);
    segment.pageBacking = actualPageBacking.Value();
    segment.touchPageSize = PageSizeOf(segment.pageBacking, systemPageSize_);
    /* The owner already placed and touched this segment. Platforms that need
     * host registration apply it in this process's device context here. */
    status = RegisterSegment(rank);
    if (status.Failure()) { return status; }
    UC_INFO("memfd peer segment: owner={} device={} rank={} bytes={} page_backing={}", ownerRank_,
            deviceId_, rank, segment.mem->Size(), PageBackingName(segment.pageBacking));
    return Status::OK();
}

void MemfdDataBackend::FinalizeSetup()
{
    /* Every peer has fetched the local fd, so the socket can go: closing the
     * listener releases the abstract name. Mappings (and any registrations)
     * stay. */
    StopFdServer();
}

void* MemfdDataBackend::HostAddrOf(size_t rank) const
{
    if (rank >= segments_.size() || segments_[rank].mem == nullptr) { return nullptr; }
    return segments_[rank].mem->Addr();
}

void* MemfdDataBackend::DeviceAddrOf(size_t rank) const
{
    (void)rank;
    /* Every memfd segment is host-accessible, so there is no device-only address. */
    return nullptr;
}

void* MemfdDataBackend::HostMappedDeviceAddrOf(size_t rank) const
{
    return rank < segments_.size() ? segments_[rank].deviceAddr : nullptr;
}

void MemfdDataBackend::Reset()
{
    StopFdServer();
    for (auto& segment : segments_) {
        if (segment.registered && segment.mem != nullptr) {
            Trans::Buffer::UnregisterHostBuffer(segment.mem->Addr());
        }
        segment = Segment{};
    }
    segments_.clear();
    rankStride_ = 0;
    systemPageSize_ = 0;
    tryHugeTlb1G_ = false;
}

Status MemfdDataBackend::CreateLocalSegment(size_t rank)
{
    const auto name = SegmentName(rank);
    std::unique_ptr<MemFd> mem;
    bool canRetry = true;
    PageBacking actualPageBacking = PageBacking::Base;
    auto create = [&](PageBacking backing) {
        auto candidate = std::make_unique<MemFd>();
        const auto pageSize = PageSizeOf(backing, systemPageSize_);
        if (rankStride_ > std::numeric_limits<size_t>::max() - (pageSize - 1)) {
            return Status::InvalidParam(
                "memfd rank bytes overflow while aligning: bytes={} page={}", rankStride_,
                pageSize);
        }
        const auto bytes = (rankStride_ + pageSize - 1) / pageSize * pageSize;
        uint32_t additionalFlags = 0;
        if (backing == PageBacking::HugeTlb1G) {
            additionalFlags = MFD_HUGETLB | MFD_HUGE_1GB;
        } else if (backing == PageBacking::HugeTlb2M) {
            additionalFlags = MFD_HUGETLB | MFD_HUGE_2MB;
        }
        auto status = candidate->Create(name, bytes, additionalFlags);
        if (status.Failure()) { return status; }
        auto detected = PageBackingOf(candidate->Fd());
        if (!detected) { return detected.Error(); }
        if (detected.Value() != backing) {
            return Status::Error(fmt::format("memfd page backing mismatch: expected={} actual={}",
                                             PageBackingName(backing),
                                             PageBackingName(detected.Value())));
        }
        // mmap only reserves HugeTLB pages globally. Allocate them under the
        // final NUMA policy before accepting this candidate, without SIGBUS.
        status = PrepareLocalMemory(*candidate, backing, canRetry);
        if (status.Failure()) { return status; }
        actualPageBacking = detected.Value();
        mem = std::move(candidate);
        return Status::OK();
    };

    auto firstAttempt = tryHugeTlb1G_ ? PageBacking::HugeTlb1G : PageBacking::HugeTlb2M;
    auto status = create(firstAttempt);
    if (!canRetry) { return status; }
    if (status.Failure() && firstAttempt == PageBacking::HugeTlb1G) {
        UC_WARN(
            "memfd 1GiB HugeTLB setup failed, falling back to 2MiB HugeTLB: owner={} "
            "device={} name={} bytes={} status={}",
            rank, deviceId_, name, rankStride_, status);
        status = create(PageBacking::HugeTlb2M);
        if (!canRetry) { return status; }
    }
    if (status.Failure()) {
        UC_WARN(
            "memfd 2MiB HugeTLB setup failed, falling back to base pages: owner={} device={} "
            "name={} bytes={} status={}",
            rank, deviceId_, name, rankStride_, status);
        status = create(PageBacking::Base);
        // Preserve the old ordinary-memfd policy: no application THP advice.
    }
    if (status.Failure()) {
        UC_ERROR("memfd create failed: owner={} device={} name={} bytes={} status={}", rank,
                 deviceId_, name, rankStride_, status);
        return {status.Underlying(), fmt::format("memfd create failed: name={} bytes={} status={}",
                                                 name, rankStride_, status)};
    }
    auto& segment = segments_[rank];
    segment.mem = std::move(mem);
    segment.pageBacking = actualPageBacking;
    segment.touchPageSize = PageSizeOf(actualPageBacking, systemPageSize_);
    segment.owner = true;
    UC_INFO(
        "memfd page backing ready: owner={} device={} actual={} page_bytes={} pages={} bytes={} "
        "thp_advice=none",
        rank, deviceId_, PageBackingName(actualPageBacking), segment.touchPageSize,
        segment.mem->Size() / segment.touchPageSize, segment.mem->Size());
    return Status::OK();
}

Status MemfdDataBackend::PrepareLocalMemory(MemFd& mem, PageBacking backing, bool& canRetry)
{
    const auto bytes = mem.Size();
    /* Try placement before first touch on platforms that use NUMA binding.
     * Restricted containers may reject mbind; keep the inherited memory policy
     * in that case. Touching still precedes registration, which pins the pages. */
    if (localPlacement_.node >= 0) {
        // Ordinary pages may use other allowed nodes when the preferred node is full.
        const auto policy =
            backing == PageBacking::Base ? Numa::MemoryPolicy::Preferred : Numa::MemoryPolicy::Bind;
        auto bindStatus = Numa::ApplyPolicyBeforeTouch(mem.Addr(), bytes, localPlacement_, policy);
        if (bindStatus.Failure()) {
            if (backing != PageBacking::Base) { return bindStatus; }
            UC_WARN(
                "memfd NUMA bind failed, continuing with kernel policy: device={} "
                "node={} status={}",
                deviceId_, localPlacement_.node, bindStatus);
        }
    }
    if (backing != PageBacking::Base) {
        if (localPlacement_.node < 0) { return mem.Preallocate(); }
        // fallocate instantiates HugeTLB backing under the calling thread's
        // policy. mbind alone only controls faults through the real VMA.
        Numa::ScopedThreadPolicy policy;
        auto status = policy.Bind(localPlacement_);
        if (status.Failure()) { return status; }
        status = mem.Preallocate();
        const auto restored = policy.Restore();
        if (restored.Failure()) {
            // Never continue fallback with a modified caller policy.
            canRetry = false;
            return restored;
        }
        return status;
    }
    // Keep the existing ordinary-page first-touch policy, with no THP advice.
    auto* base = static_cast<std::byte*>(mem.Addr());
    for (size_t offset = 0; offset < bytes; offset += systemPageSize_) {
        base[offset] = std::byte{0};
    }
    return Status::OK();
}

Expected<MemfdDataBackend::PageBacking> MemfdDataBackend::PageBackingOf(int32_t fd) const
{
    struct statfs fileSystem{};
    if (::fstatfs(fd, &fileSystem) != 0) {
        const auto error = errno;
        return Status::OsApiError(
            fmt::format("fstatfs memfd failed: errno={} ({})", error, std::strerror(error)));
    }
    const bool hugeTlbFs = static_cast<unsigned long>(fileSystem.f_type) ==
                           static_cast<unsigned long>(HUGETLBFS_MAGIC);
    if (!hugeTlbFs) { return PageBacking::Base; }
    const auto blockSize = static_cast<size_t>(fileSystem.f_bsize);
    if (blockSize == kHugeTlb1GBytes) { return PageBacking::HugeTlb1G; }
    if (blockSize == kHugeTlb2MBytes) { return PageBacking::HugeTlb2M; }
    return Status::Error(
        fmt::format("memfd has unsupported HugeTLB backing: fs_magic=0x{:x} block_bytes={}",
                    static_cast<uint64_t>(fileSystem.f_type), fileSystem.f_bsize));
}

Status MemfdDataBackend::RegisterSegment(size_t rank)
{
    auto& segment = segments_[rank];
    /* Registration acts on the process's current device context, which nothing
     * else here establishes; without it a standalone store could register the
     * segment against the wrong device, or get an unusable SDMA alias. */
    Trans::Device device;
    auto status = device.Setup(deviceId_);
    if (status.Failure()) {
        UC_ERROR("memfd device setup failed: device={} status={}", deviceId_, status);
        return status;
    }
    /* Only the device-visible alias is SDMA-specific, so it is fetched on
     * demand and stays nullptr otherwise. */
    void* deviceAddr = nullptr;
    void** aliasOut = requireHostDeviceAddress_ ? &deviceAddr : nullptr;
    status = Trans::Buffer::RegisterHostBuffer(segment.mem->Addr(), segment.mem->Size(), aliasOut);
    if (status.Failure()) {
        UC_ERROR(
            "memfd host register failed: device={} local_rank={} segment={} "
            "segment_rank={} bytes={} status={}. In the UCM config, try reducing "
            "cache_rank_capacity_gb.{} Alternatively, reserve HugeTLB pages "
            "before restarting the service.",
            deviceId_, segment.owner ? rank : ownerRank_, segment.owner ? "local" : "peer", rank,
            segment.mem->Size(), status, registrationHint_);
        return status;
    }
    segment.deviceAddr = deviceAddr;
    segment.registered = true;
    return Status::OK();
}

Status MemfdDataBackend::StartFdServer()
{
    const auto name = SocketName(ownerRank_);
    auto status = fdServer_.Listen(name);
    if (status.Failure()) {
        UC_ERROR("memfd fd socket listen failed: owner={} device={} name={} status={}", ownerRank_,
                 deviceId_, name, status);
        return status;
    }
    const size_t peers = segments_.empty() ? 0 : segments_.size() - 1;
    fdThread_ = std::thread([this, peers] { AcceptLoop(peers); });
    return Status::OK();
}

void MemfdDataBackend::AcceptLoop(size_t peerCount)
{
    const auto& local = segments_[ownerRank_];
    const int32_t fd = local.mem == nullptr ? -1 : local.mem->Fd();
    for (size_t sent = 0; sent < peerCount; ++sent) {
        if (fdServer_.AcceptAndSend(fd).Failure()) { break; }
    }
    fdServer_.Close();
}

void MemfdDataBackend::StopFdServer()
{
    fdServer_.Close();
    if (fdThread_.joinable()) { fdThread_.join(); }
}

std::string MemfdDataBackend::SegmentName(size_t rank) const
{
    return "ucm_cache2_" + domainId_ + "_data_" + std::to_string(rank);
}

std::string MemfdDataBackend::SocketName(size_t rank) const
{
    return "ucm_cache2_" + domainId_ + "_fd_" + std::to_string(rank);
}

}  // namespace UC::Cache2
