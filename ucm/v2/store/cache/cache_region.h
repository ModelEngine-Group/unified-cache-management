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
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include "status/status.h"

namespace UC::Store {

/**
 * @brief Cross-process shared memory of one cache domain: the two
 *        anonymous memory files (memfd) that hold the meta region and
 *        the data region.
 *
 * The regions are allocated once per domain and shared by every process
 * of the domain through the same file descriptors. Allocation goes
 * through memfd_create(2); distribution hands duplicated descriptors to
 * the peers over a Unix-domain socket in the abstract namespace via
 * SCM_RIGHTS. A memfd is anonymous and the abstract name vanishes with
 * its socket, so the strategy leaves no filesystem artifact: the
 * abstract name -- derived from uniqueId -- is the only rendezvous.
 *
 * Domain protocol: the domain holds nSharer processes in total, and each
 * process calls exactly one of Create and Attach, exactly once, with
 * identical Setup parameters. Create races for the abstract name against
 * concurrent Create calls: exactly one caller wins, allocates both
 * regions, and serves the other nSharer - 1 sharers; every loser falls
 * back to the attach path inside its own call, and Attach is its direct
 * entry. The winner closes its listener after the last handshake and
 * releases the name -- late joiners are not supported.
 *
 * The winner's Create first-touches every page of both mappings before
 * returning -- the caller's writes begin only once every page is in
 * place -- and hands the peers to a background thread that exits once
 * nSharer - 1 handshakes completed. Peer identity is never verified;
 * every connection is assumed to come from inside a trusted domain.
 *
 * @note Threading contract: the public methods are not thread-safe; the
 *       caller serializes them. The background thread is joined before
 *       the mappings are released.
 */
class CacheRegion {
public:
    CacheRegion() noexcept = default;

    /** @brief Releases the mappings, the descriptors, and the background
     *         thread of a won Create. */
    ~CacheRegion();

    CacheRegion(CacheRegion&& other) noexcept;
    CacheRegion& operator=(CacheRegion&& other) noexcept;
    CacheRegion(const CacheRegion&) = delete;
    CacheRegion& operator=(const CacheRegion&) = delete;

    /**
     * @brief Records the domain identity and the region shape; performs
     *        no syscall.
     *
     * @param uniqueId     Identifier of the domain; derives the abstract
     *                     socket name and the memfd names. Non-empty, at
     *                     most 96 bytes of [A-Za-z0-9._-].
     * @param nSharer      Total number of processes sharing the domain,
     *                     including this one; the winner serves the other
     *                     nSharer - 1.
     * @param metaSize     Meta-region size in bytes.
     * @param dataSize     Data-region size in bytes.
     * @param forceHugePage Whether the data region must sit on hugetlb
     *                      pages.
     * @return Status of the recording.
     * @note Every process of the domain must call Setup with identical
     *       parameters; a joining process validates the received regions
     *       against them.
     * @note Fails on a second Setup; the sizes and nSharer must be
     *       positive.
     */
    Status Setup(const std::string& uniqueId, std::size_t nSharer, std::size_t metaSize,
                 std::size_t dataSize, bool forceHugePage);

    /**
     * @brief Tells whether this instance won the name grab and allocated
     *        the region.
     * @return The race outcome of the last successful Create; false for
     *         an attached instance and before any bootstrap.
     * @note Reports the memory allocator of the last bootstrap.
     */
    bool Creator() const noexcept;

    /**
     * @brief Grabs the domain name: the winner allocates the region, a
     *        loser falls back to the attach path.
     *
     * @return Status of the bootstrap.
     * @note Races for the abstract name against concurrent Create calls:
     *       exactly one caller wins.
     * @note Winner: creates both memfds, seals their sizes, maps them,
     *       interleaves and first-touches every page of both mappings,
     *       then spawns the serve thread and returns; the thread serves
     *       the peers and closes the listener once nSharer - 1
     *       handshakes completed.
     * @note Loser: the name is already held (EADDRINUSE) and the call
     *       falls back to the attach path.
     * @note forceHugePage=true makes the data memfd hugetlb-backed and
     *       every failure of that a hard error (no fallback); the meta
     *       region is always normal pages with opportunistic transparent
     *       huge pages.
     * @note The first-touch pass writes one zero per page, so every page
     *       is resident -- and spread over the allowed NUMA nodes where
     *       the policy call survives -- before any descriptor leaves the
     *       process; no bulk memset is performed. Exceeding the internal
     *       first-touch deadline aborts the pass and yields Timeout.
     * @note A handshake failure is logged and not counted; the thread
     *       keeps waiting until its quota completes.
     * @note A failed call unwinds everything it opened and leaves the
     *       instance in the post-Setup state, ready to retry.
     */
    Status Create();

    /**
     * @brief Joins the domain without racing for the name.
     *
     * @return Status of the join.
     * @note Direct entry to the join path; a losing Create call ends up
     *       here as well.
     * @note The connect is retried until an internal deadline; a name
     *       nobody holds yields Timeout at the deadline.
     * @note Handshake: one byte carrying the two descriptors over
     *       SCM_RIGHTS, bounded by an internal handshake deadline (yielding
     *       Timeout if the creator stalls). Fewer or more descriptors yield
     *       Unhealthy; a peer closed mid-handshake yields General.
     * @note Both descriptors are validated before mapping (regular file;
     *       meta size exact; data size exact, or rounded up to the huge
     *       page size when force-huge); a mismatch yields Unhealthy.
     * @note A failed call unwinds everything it received and leaves the
     *       instance in the post-Setup state, ready to retry.
     */
    Status Attach();

    /**
     * @brief Base of the meta region; nullptr before a successful Create
     *        or Attach.
     * @note Page-aligned by mmap.
     */
    void* MetaRegion() const noexcept;

    /**
     * @brief Base of the data region; nullptr before a successful Create
     *        or Attach.
     */
    void* DataRegion() const noexcept;

    /** @brief Mapped length of the meta region; 0 before activation. */
    std::size_t MetaSize() const noexcept;

    /**
     * @brief Mapped length of the data region; 0 before activation.
     * @note May exceed the Setup dataSize by the hugetlb rounding when
     *       the data region sits on huge pages.
     */
    std::size_t DataSize() const noexcept;

private:
    friend class CacheRegionTestPeer;

    enum class Phase : std::uint8_t { kEmpty, kReady, kActive };

    /* Stops and joins the background thread, then releases every
     * resource the bootstrap opened; returns the instance to the
     * post-Setup state. */
    void Unwind() noexcept;

    Phase phase_ = Phase::kEmpty;
    bool creator_ = false;  // race outcome of the last Create
    bool forceHugePage_ = false;
    std::size_t nSharer_ = 0;
    std::string uniqueId_;
    std::size_t metaSize_ = 0;                      // Setup value (validation expectation)
    std::size_t dataSize_ = 0;                      // Setup value, unrounded
    std::size_t mapMetaSize_ = 0;                   // mapped meta length; 0 before activation
    std::size_t mapDataSize_ = 0;                   // mapped data length; 0 before activation
    std::chrono::milliseconds connectTimeout_{};    // attach deadline; .cc constant by default
    std::chrono::milliseconds touchTimeout_{};      // first-touch deadline; .cc constant by default
    std::chrono::milliseconds handshakeTimeout_{};  // recvmsg deadline; .cc constant by default
    std::int32_t metaFd_ = -1;                      // owned while active
    std::int32_t dataFd_ = -1;
    void* metaMap_ = nullptr;
    void* dataMap_ = nullptr;
    std::thread serveThread_;                      // winner's distribution thread
    std::shared_ptr<std::atomic_bool> serveStop_;  // its stop signal
};

}  // namespace UC::Store
