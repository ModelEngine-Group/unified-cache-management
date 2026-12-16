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
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>
#include "policy/replacement_policy.h"
#include "status/status.h"
#include "type/block.h"

namespace UC::Store {

/**
 * @brief Metadata manager over a shared pool of a fixed number of
 *        fixed-size block slots.
 *
 * CacheStore builds its Store capabilities on this pool. The pool state
 * splits into two independent channels:
 *   - metadata channel: slot lifecycle, key index, replacement decisions;
 *     transitioned solely by the Scheduler process, the single writer of
 *     this channel;
 *   - fill notification channel: per-slot readiness of the ongoing fill;
 *     flipped by the filling Worker of a read window or a writing Worker
 *     of a write window, and polled by the Workers waiting on the same
 *     read window; it never changes metadata visibility.
 * Both channels are driven by the same fill outcome, so they stay
 * consistent without observing each other. Beside them sits a per-slot
 * offload single-flight bit, claimed by a draining Worker and released
 * by the Scheduler.
 *
 * The calling process splits the interface into two planes:
 *   - metadata plane (Scheduler process): Exist, Touch, PrepareLoad,
 *     FinishLoad, PrepareDump, FinishDump, ReleaseDrain, QuarantineCount;
 *   - data plane (Worker process): AcquireLoad, AcquireDump, ClaimDrain
 *     and the Handles the acquires return.
 * An instance opened with a ReplacementPolicy makes eviction decisions;
 * a policy-less instance returns an error whenever it would have to evict.
 *
 * A load reservation freed without its fill published is withheld from
 * reallocation for one isolation window instead of rejoining the free
 * list at once. A withheld slot's shared state is that of a free one:
 * only this view holds it back.
 */
class CacheBuffer {
public:
    /**
     * @brief State of the slot's ongoing reservation round, as observed
     *        through a Handle.
     */
    enum class HandleState {
        Pending, /* fill in progress; no outcome yet */
        Ready,   /* data in place; Data() may be read */
        Failed,  /* fill abandoned; the outcome is final */
    };

    /**
     * @brief Data-plane view of one slot's fill: the endpoints of the
     *        slot's fill notification channel.
     *
     * A Handle is passive: copying or destroying it has no side effect,
     * and it grants no eviction protection -- the slot it points to is
     * vouched for by the read window (PrepareLoad..FinishLoad) the
     * acquiring Worker operates in.
     */
    class LoadHandle {
    public:
        /**
         * @brief Reads the state of the slot's ongoing fill round.
         *
         * @return The fill state at the moment of the call.
         * @note Waiters poll this single call. Ready and Failed are
         *       final: on Ready, Data() may be read; on Failed, the
         *       waiter abandons this Handle and consults the metadata
         *       plane for the block again.
         */
        HandleState GetState() const;
        /**
         * @brief Checks whether this Handle carries the fill obligation
         *        of the slot (the single-flight winner).
         */
        bool Owner() const;
        /**
         * @brief Returns the address of the slot's data area.
         * @note Read the memory only after GetState() reports
         *       HandleState::Ready.
         */
        void* Data() const;
        /**
         * @brief Publishes the ongoing fill: the slot's data is in place.
         * @note Owner-only; flips the notification once.
         * @note Informs the waiters on this slot only.
         */
        void MarkReady();
        /**
         * @brief Abandons the ongoing fill: the data of this round is not
         *        to be consumed.
         * @note Owner-only; flips the notification once; the waiters
         *       observe HandleState::Failed.
         */
        void MarkFailed();

    private:
        enum class Role : uint8_t { Reader, Waiter, Owner };

        LoadHandle(CacheBuffer* buffer, uint32_t slot, Role role, uint32_t round);

        friend class CacheBuffer;
        CacheBuffer* buffer_;
        uint32_t slot_;
        uint32_t round_;  // reservation round this Handle was minted for
        Role role_;
    };

    /**
     * @brief Data-plane view of one slot inside a write window: the
     *        writing endpoint of the slot's fill notification channel.
     *
     * A Handle is passive: copying or destroying it has no side effect,
     * and it grants no eviction protection -- the slot it points to is
     * vouched for by the write window (PrepareDump..FinishDump) the
     * acquiring Worker operates in.
     */
    class DumpHandle {
    public:
        /**
         * @brief Returns the address of the slot's data area.
         * @note The memory may be written until this Handle's window
         *       concludes; a write window has no readers.
         */
        void* Data() const;
        /**
         * @brief Publishes this Handle's written bytes: this writer's
         *        portion of the slot's data is in place.
         * @note Flips the notification of this Handle's round at most
         *       once; concluding again in the same round is the round's
         *       idempotent no-op. Every writer of the window concludes
         *       its own bytes, and whichever lands last publishes them
         *       all.
         * @note A dump round never enters HandleState::Failed -- a
         *       writer that fails simply never concludes, and the next
         *       reservation resets the word.
         */
        void Conclude();

    private:
        DumpHandle(CacheBuffer* buffer, uint32_t slot, uint32_t round);

        friend class CacheBuffer;
        CacheBuffer* buffer_;
        uint32_t slot_;
        uint32_t round_;  // reservation round this Handle was minted for
    };

    /** @brief Meta-region size required by a pool of nSlot slots. */
    static std::size_t RequiredMetaSize(uint32_t nSlot);
    /** @brief Data-region size required by a pool of nSlot slots of
     *         slotSize bytes each. */
    static std::size_t RequiredDataSize(uint32_t nSlot, std::size_t slotSize);
    /**
     * @brief Initializes a fresh pool in the given regions.
     *
     * @return The initialized instance, or a status.
     * @note The caller owns both regions and guarantees that each covers
     *       the corresponding Required*Size for these nSlot and slotSize.
     * @note Fails without modifying the regions when the meta region is
     *       already initialized: an initialized pool is never
     *       re-initialized.
     * @note The returned instance holds no replacement policy and cannot
     *       evict; an instance that must evict is obtained from Open with
     *       a policy.
     */
    static Expected<CacheBuffer> Create(void* meta, void* data, uint32_t nSlot,
                                        std::size_t slotSize);
    /**
     * @brief Attaches to an initialized pool without a replacement policy.
     *
     * @return The attached instance, or a status.
     * @note Fails when the meta region is not initialized; never modifies
     *       the shared state.
     * @note The caller guarantees the data region covers the size
     *       recorded in the meta region.
     * @note This instance returns an error whenever it would have to
     *       evict.
     */
    static Expected<CacheBuffer> Open(void* meta, void* data);
    /**
     * @brief Attaches to an initialized pool with the policy deciding
     *        replacements.
     *
     * @return The attached instance, or a status.
     * @note Fails when the meta region is not initialized; never modifies
     *       the shared state.
     * @note The caller guarantees the data region covers the size
     *       recorded in the meta region.
     * @note The policy must outlive this instance.
     * @note The isolation window of a freed load reservation, in ms;
     *       0 keeps the immediate recycling.
     */
    static Expected<CacheBuffer> Open(void* meta, void* data, ReplacementPolicy* policy,
                                      std::uint64_t isolationMs);

    /**
     * @brief Checks whether the block is visible in this pool.
     * @note True if and only if the block is present with published
     *       content; a block whose slot is being filled -- newly reserved
     *       or reserved for overwrite -- is not visible.
     */
    bool Exist(const BlockId& key);
    /**
     * @brief Checks whether the block is known to this pool in any form.
     * @note True for a visible block and for one inside an open window
     *       alike.
     */
    bool Present(const BlockId& key);
    /**
     * @brief Refreshes the recency of the block for replacement
     *        decisions.
     * @note Best-effort hint that may be ignored; does not change the
     *       visibility or readability of the block.
     */
    void Touch(const BlockId& key);

    /**
     * @brief Counts the slots withheld from reallocation.
     */
    std::size_t QuarantineCount() const;

    /**
     * @brief Opens a read window on the block.
     *
     * @return Status of the preparation.
     * @note Reserved for the metadata plane.
     * @note After Ok, the block's slot is eviction-protected until the
     *       paired FinishLoad.
     * @note A visible block is pinned in place; a block being filled by
     *       another window is joined -- its ongoing fill is shared, not
     *       repeated; a missing block reserves a free slot, evicting an
     *       unpinned visible block when the pool is full (an error when
     *       no victim is available or this instance holds no policy).
     * @note An error is returned when the block is inside a write window
     *       (PrepareDump..FinishDump): a read never overlaps a write.
     * @note A block reserved by this call is invisible to Exist until its
     *       fill is concluded, and its slot's fill notification is reset,
     *       so a stale notification from the slot's previous use is never
     *       observed.
     * @note A victim that ceases to be evictable while being claimed
     *       yields Retry; the call may be retried unchanged.
     */
    Status PrepareLoad(const BlockId& key);
    /**
     * @brief Concludes the read window opened by PrepareLoad.
     *
     * @param success Whether the window succeeded.
     * @return Status of the conclusion.
     * @note Paired one-to-one with PrepareLoad: called exactly once after
     *       it returns Ok; the eviction protection ends with this call.
     * @note The window that reserved the block publishes it with
     *       success=true (visible to Exist once the fill notification
     *       is concluded by the filling Worker -- a success claim
     *       without it frees the reservation instead) and releases its
     *       reservation with success=false (the pool is left as if the
     *       window never happened); a joined window only drops its pin.
     * @note The Scheduler concludes the window with success=false in
     *       response to the fill failure reported by the Worker
     *       (MarkFailed): a fill that times out is marked by the Worker
     *       itself; the Scheduler never times a window out on its own.
     */
    Status FinishLoad(const BlockId& key, bool success);

    /**
     * @brief Opens a write window on the block.
     *
     * @return Status of the preparation.
     * @note Reserved for the metadata plane.
     * @note After Ok, the block's slot is eviction-protected until the
     *       paired FinishDump, and the written data does not become
     *       visible early.
     * @note A new block reserves a free slot and stays invisible to Exist
     *       until the window concludes; an existing block is reserved for
     *       overwrite and is invisible to Exist for the duration of the
     *       window.
     * @note Eviction applies as in PrepareLoad.
     * @note DuplicateKey is returned when the block is inside a read
     *       window or a write window: a write never overlaps a read,
     *       nor another write. The code is reserved for these window
     *       conflicts alone.
     * @note A slot entering the reserved state has its fill notification
     *       reset.
     */
    Status PrepareDump(const BlockId& key);
    /**
     * @brief Concludes the write window opened by PrepareDump.
     *
     * @param success Whether the write succeeded.
     * @return Status of the conclusion.
     * @note Paired one-to-one with PrepareDump: called exactly once after
     *       it returns Ok; the eviction protection ends with this call.
     * @note With success=true, the block becomes visible to Exist with
     *       the content written by this window once the fill
     *       notification is concluded by the writing Worker; a success
     *       claim without it frees the reservation instead.
     * @note With success=false, the block is invisible to Exist from this
     *       point on regardless of its prior visibility: a newly written
     *       block stays invisible and an overwritten block is invalidated;
     *       the pool never presents the content of this write.
     */
    Status FinishDump(const BlockId& key, bool success);

    /**
     * @brief Acquires the block's slot for the read half of the data
     *        plane.
     *
     * @return On success, a LoadHandle; on failure, a status.
     * @note Reserved for the data plane.
     * @note A visible block yields a reading Handle already in
     *       HandleState::Ready; a block being filled by a read window is
     *       handed to its first acquirer, which wins the single flight
     *       and the fill obligation with it, while later acquirers
     *       receive waiting Handles that poll GetState(); any other
     *       block -- absent or held by a write window -- yields NotFound.
     */
    Expected<LoadHandle> AcquireLoad(const BlockId& key);

    /**
     * @brief Acquires the block's slot for the write half of the data
     *        plane.
     *
     * @return On success, a DumpHandle; on failure, a status.
     * @note Reserved for the data plane.
     * @note A block inside a write window yields its own writing Handle:
     *       the window admits any number of concurrent writers -- no
     *       single flight, no claim, each writer concludes its own bytes
     *       with Conclude. Any other block -- absent or published --
     *       yields NotFound.
     */
    Expected<DumpHandle> AcquireDump(const BlockId& key);

    /**
     * @brief Enters the block's drain single flight.
     *
     * @return True when this caller is the flight's sole drainer.
     * @note Reserved for the data plane.
     * @note Only a visible block can be claimed; the flight stays open
     *       until ReleaseDrain.
     */
    bool ClaimDrain(const BlockId& key);
    /**
     * @brief Ends the drain single flight of the block.
     * @note Reserved for the metadata plane.
     * @note An absent block is a no-op.
     */
    void ReleaseDrain(const BlockId& key);

    CacheBuffer(CacheBuffer&&) = default;
    CacheBuffer& operator=(CacheBuffer&&) = default;

private:
    CacheBuffer() = default;
    CacheBuffer(const CacheBuffer&) = delete;
    CacheBuffer& operator=(const CacheBuffer&) = delete;

    static Expected<CacheBuffer> Attach(void* meta, void* data, ReplacementPolicy* policy,
                                        std::uint64_t isolationMs);

    Status AllocateSlot(uint32_t* slot);
    bool PopFree(uint32_t* slot);
    void PushFree(uint32_t slot);
    bool PopQuarantine(uint32_t* slot);
    Status ReserveNew(const BlockId& key, uint8_t kind);
    void Pin(uint32_t slot, uint8_t kind);
    bool FillReady(uint32_t slot);
    void PublishReservation(uint32_t slot);
    Status FreeReservation(uint32_t slot, bool poison);
    Status Rebuild();
    Status MaybeRebuild();

    struct PinEntry {  // open-window count and the kind of the slot's reservation
        uint32_t count;
        uint8_t kind;
    };

    void* meta_ = nullptr;
    void* data_ = nullptr;
    uint32_t nSlot_ = 0;
    uint32_t slotSize_ = 0;
    uint32_t nBucket_ = 0;
    ReplacementPolicy* policy_ = nullptr;
    std::atomic<uint64_t>* epoch_ = nullptr;
    std::atomic<uint64_t>* buckets_ = nullptr;
    void* slots_ = nullptr;  // SlotEntry base; the layout type is .cc-private
    uint32_t tombDebt_ = 0;
    // Slots withheld after a failed fill; a fixed window keeps the queue
    // ordered by expiry, so the front is always the earliest deadline.
    std::deque<std::pair<uint32_t, std::chrono::steady_clock::time_point>> quarantine_;
    std::uint64_t isolationMs_ = 0;  // withholding window in ms
    std::unordered_map<uint32_t, PinEntry> pins_;
    std::vector<uint32_t> freeSlots_;
    uint32_t freeHead_ = 0;
    uint32_t freeTail_ = 0;
};

}  // namespace UC::Store
