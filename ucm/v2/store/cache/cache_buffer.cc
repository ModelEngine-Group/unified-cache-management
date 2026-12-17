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
#include "cache_buffer.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include "logger.h"

namespace UC::Store {
namespace {

constexpr std::size_t kSlotLine = 64;  // cache line: one SlotEntry per line
constexpr uint32_t kMinPoolSlots = 1;
constexpr uint32_t kMaxPoolSlots = 1u << 30;  // keeps the bucket count inside uint32_t
constexpr uint64_t kMagicInitializing = 0x6d616769632d696eull;
constexpr uint64_t kMagicPublished = 0x6d616769632d6f6bull;

constexpr uint64_t kBucketEmpty = 0;
constexpr uint64_t kBucketTombstone = ~uint64_t{0};

constexpr uint32_t kLcFree = 0;
constexpr uint32_t kLcLoadReserved = 1;
constexpr uint32_t kLcDumpReserved = 2;
constexpr uint32_t kLcReady = 3;

constexpr uint8_t kKindNone = 0;
constexpr uint8_t kKindLoad = 1;
constexpr uint8_t kKindDump = 2;

// Attach waits for an in-progress Create to publish; generous enough to cover
// the full meta-region initialization plus mapping-layer page work.
constexpr std::chrono::milliseconds kAttachTimeout{30000};
constexpr std::chrono::microseconds kAttachPollInterval{200};
constexpr int kMaxEvictAttempts = 8;
// A probe that hits an empty cell inside an in-flight rebuild waits the
// rebuild out at this interval for as long as it takes -- a healthy pass is
// seconds, so a backoff streak that reaches the heartbeat means the rebuild
// is stuck, and the heartbeat makes the hung waiter visible.
constexpr std::chrono::microseconds kFindRetryInterval{200};
constexpr int kFindStuckLogEvery = 50000;  // 10s of backoff per heartbeat

// Fixed-content hash of a BlockId. Same mix as the std::hash<BlockId>
// specialization, written out here: the pool layout must stay stable across
// binaries and std::hash does not.
uint64_t HashOf(const BlockId& key) noexcept
{
    constexpr uint64_t kHashMult1 = 0xa0761d6478bd642full;
    constexpr uint64_t kHashMult2 = 0xe7037ed1a0b428dbull;
    uint64_t lo = 0;
    uint64_t hi = 0;
    std::memcpy(&lo, key.bytes.data(), 8);
    std::memcpy(&hi, key.bytes.data() + 8, 8);
    const unsigned __int128 product =
        static_cast<unsigned __int128>(lo ^ kHashMult1) * (hi ^ kHashMult2);
    return static_cast<uint64_t>(product >> 64) ^ static_cast<uint64_t>(product) ^
           0x9e3779b97f4a7c15ull;
}

uint32_t TagOf(uint64_t hash) noexcept { return static_cast<uint32_t>(hash >> 32); }
uint32_t HomeOf(uint64_t hash, uint32_t nBucket) noexcept
{
    return static_cast<uint32_t>(hash) & (nBucket - 1);
}
uint64_t PackBucket(uint32_t tag, uint32_t slot) noexcept
{
    return (uint64_t{tag} << 32) | (uint64_t{slot} + 1);
}
uint32_t TagOfBucket(uint64_t v) noexcept { return static_cast<uint32_t>(v >> 32); }
uint32_t SlotOfBucket(uint64_t v) noexcept { return static_cast<uint32_t>(v) - 1; }

// The notification word packs the reservation round, the single-flight
// claim, and the HandleState bits: a Handle flips only its own round's
// word, so a stale Handle can never corrupt the next reservation on the
// slot. The claim rides in the same word, so claiming the fill validates
// the round in one atomic step. The claim belongs to the read column
// alone: a write window keeps it at zero, because its exclusion is the
// window itself. The round wraps after 2^29 reservations of one slot.
uint32_t PackNotify(uint32_t round, uint32_t claim, uint32_t state) noexcept
{
    return (round << 3) | (claim << 2) | state;
}
uint32_t NotifyState(uint32_t v) noexcept { return v & 3; }
uint32_t NotifyRound(uint32_t v) noexcept { return v >> 3; }

uint32_t NextPow2(uint64_t v) noexcept
{
    uint64_t p = 1;
    while (p < v) { p <<= 1; }
    return static_cast<uint32_t>(p);
}
bool IsPow2(uint32_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

// ---- shared-memory layout ----

// magic: 0 = empty (never initialized), kMagicInitializing = a Create claimed
// the region and is filling it in, kMagicPublished = the pool is ready; the
// published store happens last, so an attached Open never sees a half-filled
// region.
struct alignas(kSlotLine) Header {
    std::atomic<uint64_t> magic;
    std::atomic<uint64_t> epoch;  // even = quiescent, odd = index rebuild in flight
    uint32_t nSlot;
    uint32_t slotSize;
    uint32_t nBucket;
    uint32_t reserved_;
};

// One slot per cache line: lifecycle is written by the Scheduler alone, while
// notify is flipped by the window's Workers and drain is claimed by an
// offloading Worker and released by the Scheduler; co-located fields never
// cross slots, so no line is shared between writers.
struct alignas(kSlotLine) SlotEntry {
    BlockId key;                      // identity of the block held by the slot
    std::atomic<uint32_t> lifecycle;  // kLcFree / kLcLoadReserved / kLcDumpReserved / kLcReady
    std::atomic<uint32_t> notify;     // PackNotify: round over claim over HandleState
    std::atomic<uint32_t> drain;      // offload single flight: 1 while claimed
};

static_assert(sizeof(Header) == kSlotLine);
static_assert(alignof(Header) == kSlotLine);
static_assert(sizeof(SlotEntry) == kSlotLine);
static_assert(alignof(SlotEntry) == kSlotLine);
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
// Lock-free atomics are placement-safe on every supported platform; the
// standard does not bless shared-memory atomics, so the layout relies on the
// build targets upholding it.

std::size_t SlotsOffset(uint32_t nBucket) noexcept
{
    // Buckets follow the header and slots follow the buckets, each rounded up
    // to the cache-line alignment the entries require.
    const std::size_t end = sizeof(Header) + std::size_t(nBucket) * sizeof(uint64_t);
    return (end + kSlotLine - 1) / kSlotLine * kSlotLine;
}

Header* HeaderOf(void* meta) noexcept { return static_cast<Header*>(meta); }

std::atomic<uint64_t>* BucketsOf(void* meta) noexcept
{
    return reinterpret_cast<std::atomic<uint64_t>*>(static_cast<char*>(meta) + sizeof(Header));
}

SlotEntry* SlotsOf(void* meta, uint32_t nBucket) noexcept
{
    return reinterpret_cast<SlotEntry*>(static_cast<char*>(meta) + SlotsOffset(nBucket));
}

struct Found {
    uint32_t slot;
    uint32_t lifecycle;
};

// Probes the open-addressed index for key. The tag is a 32-bit prefilter; the
// slot's full 16-byte BlockId is the authority, which also absorbs every ABA
// (slot reuse, tombstone races). Readers run without any cross-process lock: a
// key inside a window keeps its bucket valid until the window closes, and each
// bucket is a single atomic word, so no read can tear.
//
// An empty cell proves absence only on a quiescent table, so the epoch
// brackets the probe: a miss that overlaps a rebuild waits the rebuild out,
// for as long as it takes -- a wait that outlasts any healthy pass logs a
// heartbeat, so a stuck rebuild stays visible. A hit needs no epoch check --
// slot validation is the authority and entry identity survives a rebuild.
// The opening flip is acquire-ordered ahead of the wipe, so on real hardware
// a wiped cell implies the odd epoch and the wipe is never mistaken for
// absence; staleness the memory model still allows can at worst surface a
// transient miss, never a wrong hit.
bool FindSlot(const BlockId& key, const std::atomic<uint64_t>& epoch,
              std::atomic<uint64_t>* buckets, const void* slots, uint32_t nBucket,
              Found* out) noexcept
{
    const uint64_t hash = HashOf(key);
    const uint32_t tag = TagOf(hash);
    auto* entries = static_cast<const SlotEntry*>(slots);
    for (uint64_t waits = 0;;) {
        const uint64_t before = epoch.load(std::memory_order_acquire);
        uint32_t pos = HomeOf(hash, nBucket);
        for (uint32_t steps = 0; steps < nBucket; ++steps) {
            const uint64_t v = buckets[pos].load(std::memory_order_acquire);
            if (v == kBucketEmpty) { break; }
            if (v != kBucketTombstone && TagOfBucket(v) == tag) {
                const uint32_t slot = SlotOfBucket(v);
                const SlotEntry* entry = &entries[slot];
                const uint32_t lc = entry->lifecycle.load(std::memory_order_acquire);
                if (lc != kLcFree && entry->key == key) {
                    out->slot = slot;
                    out->lifecycle = lc;
                    return true;
                }
            }
            pos = (pos + 1) & (nBucket - 1);
        }
        const uint64_t after = epoch.load(std::memory_order_acquire);
        if (before == after && (before & 1) == 0) { return false; }
        if ((after & 1) != 0) {
            if (++waits % kFindStuckLogEvery == 0) {
                const auto waited =
                    std::chrono::duration_cast<std::chrono::seconds>(waits * kFindRetryInterval)
                        .count();
                UC_WARN_UNLIMITED("cache buffer: index rebuild in flight {}s (epoch {}), key {}",
                                  waited, after, key.ToString());
            }
            std::this_thread::sleep_for(kFindRetryInterval);
        }
    }
}

// Scheduler-only writers (insert and erase); they probe with relaxed loads on
// their own writes and publish with release for the readers. An insert
// landing on a tombstone reuses it; debt (when non-null) tracks the live
// tombstone count for the rebuild trigger. The probe is bounded: occupancy
// (occupied <= nSlot < nBucket) guarantees a usable cell, and a full walk
// means the invariant is broken -- the insert fails loudly instead of
// spinning.
bool InsertBucket(const BlockId& key, uint32_t slot, std::atomic<uint64_t>* buckets,
                  uint32_t nBucket, uint32_t* debt) noexcept
{
    const uint64_t hash = HashOf(key);
    const uint32_t tag = TagOf(hash);
    uint32_t pos = HomeOf(hash, nBucket);
    for (uint32_t steps = 0; steps < nBucket; ++steps) {
        const uint64_t v = buckets[pos].load(std::memory_order_relaxed);
        if (v == kBucketEmpty || v == kBucketTombstone) {
            buckets[pos].store(PackBucket(tag, slot), std::memory_order_release);
            if (v == kBucketTombstone && debt != nullptr) { --*debt; }
            return true;
        }
        pos = (pos + 1) & (nBucket - 1);
    }
    return false;
}

void EraseBucket(uint32_t slot, std::atomic<uint64_t>* buckets, const void* slots, uint32_t nBucket,
                 uint32_t* debt) noexcept
{
    auto* entries = static_cast<const SlotEntry*>(slots);
    uint32_t pos = HomeOf(HashOf(entries[slot].key), nBucket);
    for (uint32_t steps = 0; steps < nBucket; ++steps) {
        const uint64_t v = buckets[pos].load(std::memory_order_relaxed);
        if (v == kBucketEmpty) { return; }
        if (v != kBucketTombstone && SlotOfBucket(v) == slot) {
            buckets[pos].store(kBucketTombstone, std::memory_order_release);
            if (debt != nullptr) { ++*debt; }
            return;
        }
        pos = (pos + 1) & (nBucket - 1);
    }
}

}  // namespace

// Common attach path of both Open overloads: wait for the publish, validate
// the header, then rebuild the process-local view without touching the shared
// state.
Expected<CacheBuffer> CacheBuffer::Attach(void* meta, void* data, ReplacementPolicy* policy,
                                          std::uint64_t isolationMs)
{
    if (meta == nullptr || data == nullptr) {
        return Status::InvalidParam("cache buffer: null region");
    }
    if (reinterpret_cast<std::uintptr_t>(meta) % alignof(Header) != 0) {
        return Status::InvalidParam("cache buffer: meta region must be {}-byte aligned",
                                    alignof(Header));
    }
    auto* header = HeaderOf(meta);
    const auto deadline = std::chrono::steady_clock::now() + kAttachTimeout;
    for (;;) {
        if (header->magic.load(std::memory_order_acquire) == kMagicPublished) { break; }
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::Timeout("cache buffer: pool not published within the attach timeout");
        }
        std::this_thread::sleep_for(kAttachPollInterval);
    }

    const uint32_t nSlot = header->nSlot;
    const uint32_t slotSize = header->slotSize;
    const uint32_t nBucket = header->nBucket;
    if (nSlot < kMinPoolSlots || nSlot > kMaxPoolSlots || slotSize == 0 || !IsPow2(nBucket) ||
        NextPow2(uint64_t{2} * nSlot) != nBucket) {
        return Status::Unhealthy("cache buffer: malformed pool header");
    }

    CacheBuffer buf;
    buf.meta_ = meta;
    buf.data_ = data;
    buf.nSlot_ = nSlot;
    buf.slotSize_ = slotSize;
    buf.nBucket_ = nBucket;
    buf.buckets_ = BucketsOf(meta);
    buf.slots_ = SlotsOf(meta, nBucket);
    buf.epoch_ = &header->epoch;
    buf.isolationMs_ = isolationMs;
    if (policy != nullptr) {
        if (auto st = policy->OnSetup(nSlot); st.Failure()) { return st; }
        buf.policy_ = policy;
    }
    // The attached view adopts the shared table as it is and mirrors its
    // tombstone load into the local debt, so the counter always tracks the
    // table it sees; under a live Scheduler the count is approximate and
    // only ever read by the (read-only) attaching side.
    for (uint32_t b = 0; b < nBucket; ++b) {
        if (buf.buckets_[b].load(std::memory_order_relaxed) == kBucketTombstone) {
            ++buf.tombDebt_;
        }
    }
    // Rebuild the local view: free slots feed the local free list, ready slots
    // feed the policy. Reserved slots are orphaned windows of a dead
    // Scheduler; they stay untouched -- the pool recovers them only through
    // a fresh Create.
    auto* const entries = static_cast<SlotEntry*>(buf.slots_);
    buf.freeSlots_.resize(nSlot + 1);
    for (uint32_t slot = 0; slot < nSlot; ++slot) {
        const uint32_t lc = entries[slot].lifecycle.load(std::memory_order_acquire);
        if (lc == kLcFree) {
            buf.PushFree(slot);
        } else if (lc == kLcReady && policy != nullptr) {
            policy->OnAdmitted(slot);
        }
    }
    return buf;
}

std::size_t CacheBuffer::RequiredMetaSize(uint32_t nSlot)
{
    // Out-of-range pools have no layout; 0 is the rejection the mapping layer
    // sees, instead of a silently undersized region.
    if (nSlot < kMinPoolSlots || nSlot > kMaxPoolSlots) { return 0; }
    const uint32_t nBucket = NextPow2(uint64_t{2} * nSlot);
    return SlotsOffset(nBucket) + std::size_t(nSlot) * sizeof(SlotEntry);
}

std::size_t CacheBuffer::RequiredDataSize(uint32_t nSlot, std::size_t slotSize)
{
    return std::size_t(nSlot) * slotSize;
}

Expected<CacheBuffer> CacheBuffer::Create(void* meta, void* data, uint32_t nSlot,
                                          std::size_t slotSize)
{
    if (meta == nullptr || data == nullptr || nSlot < kMinPoolSlots || nSlot > kMaxPoolSlots ||
        slotSize == 0 || slotSize > UINT32_MAX) {
        return Status::InvalidParam("cache buffer: invalid create arguments");
    }
    if (reinterpret_cast<std::uintptr_t>(meta) % alignof(Header) != 0) {
        return Status::InvalidParam("cache buffer: meta region must be {}-byte aligned",
                                    alignof(Header));
    }
    auto* header = HeaderOf(meta);
    const uint32_t nBucket = NextPow2(uint64_t{2} * nSlot);

    // Reject a live pool, then claim the region against a racing duplicate
    // Create. Empty (zero) and first-touched garbage pages are both valid
    // starting points: the initialization below covers them in full.
    const uint64_t current = header->magic.load(std::memory_order_acquire);
    if (current == kMagicPublished || current == kMagicInitializing) {
        return Status::InvalidParam("cache buffer: meta region already initialized");
    }
    uint64_t expected = current;
    if (!header->magic.compare_exchange_strong(expected, kMagicInitializing,
                                               std::memory_order_acq_rel)) {
        return Status::InvalidParam("cache buffer: meta region already initialized");
    }

    const std::size_t metaSize = RequiredMetaSize(nSlot);
    std::memset(static_cast<char*>(meta) + sizeof(Header), 0, metaSize - sizeof(Header));
    header->nSlot = nSlot;
    header->slotSize = static_cast<uint32_t>(slotSize);
    header->nBucket = nBucket;
    header->reserved_ = 0;
    header->epoch.store(0, std::memory_order_relaxed);
    header->magic.store(kMagicPublished, std::memory_order_release);

    CacheBuffer buf;
    buf.meta_ = meta;
    buf.data_ = data;
    buf.nSlot_ = nSlot;
    buf.slotSize_ = static_cast<uint32_t>(slotSize);
    buf.nBucket_ = nBucket;
    buf.buckets_ = BucketsOf(meta);
    buf.slots_ = SlotsOf(meta, nBucket);
    buf.epoch_ = &header->epoch;
    buf.freeSlots_.resize(nSlot + 1);
    for (uint32_t slot = 0; slot < nSlot; ++slot) { buf.PushFree(slot); }
    return buf;
}

Expected<CacheBuffer> CacheBuffer::Open(void* meta, void* data)
{
    return Attach(meta, data, nullptr, 0);
}

Expected<CacheBuffer> CacheBuffer::Open(void* meta, void* data, ReplacementPolicy* policy,
                                        std::uint64_t isolationMs)
{
    return Attach(meta, data, policy, isolationMs);
}

bool CacheBuffer::Exist(const BlockId& key)
{
    Found found;
    return FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found) &&
           found.lifecycle == kLcReady;
}

bool CacheBuffer::Present(const BlockId& key)
{
    Found found;
    return FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found);
}

void CacheBuffer::Touch(const BlockId& key)
{
    if (policy_ == nullptr) { return; }
    Found found;
    if (FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found) && found.lifecycle == kLcReady) {
        policy_->OnTouched(found.slot);
    }
}

std::size_t CacheBuffer::QuarantineCount() const { return quarantine_.size(); }

Status CacheBuffer::PrepareLoad(const BlockId& key)
{
    Found found;
    if (FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found)) {
        if (found.lifecycle == kLcReady) {
            Pin(found.slot, kKindNone);
            return Status::Ok();
        }
        // The remaining hit is the slot's reservation: FindSlot reports
        // a hit only for non-free slots, so it is kLcLoadReserved or
        // kLcDumpReserved. A load joins the reservation only when the
        // reservation is a load; a write window's is rejected below.
        auto pin = pins_.find(found.slot);
        if (pin == pins_.end() || pin->second.kind != kKindLoad) {
            return Status::InvalidParam("cache buffer: load on a block inside a write window");
        }
        ++pin->second.count;  // joins the ongoing fill
        return Status::Ok();
    }
    return ReserveNew(key, kKindLoad);
}

Status CacheBuffer::FinishLoad(const BlockId& key, bool success)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found)) {
        return Status::InvalidParam("cache buffer: FinishLoad outside a load window");
    }
    const uint32_t slot = found.slot;
    if (found.lifecycle == kLcReady) {
        // A read window on a published block, or a joined window closing
        // after its fill concluded: closing it only drops the pin.
        auto pin = pins_.find(slot);
        if (pin == pins_.end()) {
            return Status::InvalidParam("cache buffer: FinishLoad outside a load window");
        }
        if (--pin->second.count == 0) { pins_.erase(pin); }
        return Status::Ok();
    }
    auto pin = pins_.find(slot);
    if (pin == pins_.end() || pin->second.kind != kKindLoad) {
        return Status::InvalidParam("cache buffer: FinishLoad outside a load window");
    }
    if (--pin->second.count == 0) {
        // The last open window on the slot concludes the reservation: the
        // reservation stays in place while any joined window is still open,
        // so a slot is never torn down under an open window.
        pins_.erase(pin);
        // The fill's own verdict: a success claim without the
        // notification's Ready frees the reservation.
        if (success && FillReady(slot)) {
            PublishReservation(slot);
            return Status::Ok();
        }
        return FreeReservation(slot, true);
    }
    return Status::Ok();
}

Status CacheBuffer::PrepareDump(const BlockId& key)
{
    Found found;
    if (FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found)) {
        if (found.lifecycle == kLcDumpReserved) {
            return Status::DuplicateKey("cache buffer: dump on a block inside another window");
        }
        if (found.lifecycle == kLcLoadReserved || pins_.find(found.slot) != pins_.end()) {
            return Status::DuplicateKey("cache buffer: dump on a block inside a read window");
        }
        auto* entry = &static_cast<SlotEntry*>(slots_)[found.slot];
        if (policy_ != nullptr) { policy_->OnReleased(found.slot); }  // leaves the policy view
        const uint32_t round = NotifyRound(entry->notify.load(std::memory_order_relaxed)) + 1;
        entry->notify.store(PackNotify(round, 0, static_cast<uint32_t>(HandleState::Pending)),
                            std::memory_order_relaxed);
        entry->lifecycle.store(kLcDumpReserved, std::memory_order_release);
        Pin(found.slot, kKindDump);
        return Status::Ok();
    }
    return ReserveNew(key, kKindDump);
}

Status CacheBuffer::FinishDump(const BlockId& key, bool success)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found) ||
        found.lifecycle != kLcDumpReserved) {
        return Status::InvalidParam("cache buffer: FinishDump outside a dump window");
    }
    const uint32_t slot = found.slot;
    auto pin = pins_.find(slot);
    if (pin == pins_.end() || pin->second.kind != kKindDump) {
        return Status::InvalidParam("cache buffer: FinishDump outside a dump window");
    }
    // A write window is never joined, so its finish is always the last open
    // window on the slot.
    if (--pin->second.count == 0) {
        pins_.erase(pin);
        // Same guard as FinishLoad's: a success claim without the
        // notification's Ready frees the reservation.
        if (success && FillReady(slot)) {
            PublishReservation(slot);
            return Status::Ok();
        }
        return FreeReservation(slot, false);
    }
    return Status::Ok();
}

Expected<CacheBuffer::LoadHandle> CacheBuffer::AcquireLoad(const BlockId& key)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found)) {
        return Status::NotFound("cache buffer: block absent");
    }
    if (found.lifecycle == kLcReady) {
        return LoadHandle{this, found.slot, LoadHandle::Role::Reader, 0};
    }
    // A write window's reservation reads as absence: its content is
    // nobody's to read until the window publishes.
    if (found.lifecycle != kLcLoadReserved) {
        return Status::NotFound("cache buffer: block absent");
    }
    auto* entry = &static_cast<SlotEntry*>(slots_)[found.slot];
    // The CAS claims the single flight and validates the round in one
    // atomic step; a lost CAS means the fill is already claimed: the
    // acquirer waits on the same round.
    const uint32_t round = NotifyRound(entry->notify.load(std::memory_order_acquire));
    uint32_t expected = PackNotify(round, 0, static_cast<uint32_t>(HandleState::Pending));
    if (entry->notify.compare_exchange_strong(
            expected, PackNotify(round, 1, static_cast<uint32_t>(HandleState::Pending)),
            std::memory_order_acq_rel)) {
        return LoadHandle{this, found.slot, LoadHandle::Role::Owner, round};
    }
    return LoadHandle{this, found.slot, LoadHandle::Role::Waiter, round};
}

Expected<CacheBuffer::DumpHandle> CacheBuffer::AcquireDump(const BlockId& key)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found) ||
        found.lifecycle != kLcDumpReserved) {
        return Status::NotFound("cache buffer: block absent");
    }
    auto* entry = &static_cast<SlotEntry*>(slots_)[found.slot];
    const uint32_t round = NotifyRound(entry->notify.load(std::memory_order_acquire));
    return DumpHandle{this, found.slot, round};
}

bool CacheBuffer::ClaimDrain(const BlockId& key)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found) ||
        found.lifecycle != kLcReady) {
        return false;
    }
    auto* entry = &static_cast<SlotEntry*>(slots_)[found.slot];
    uint32_t expected = 0;
    return entry->drain.compare_exchange_strong(expected, 1, std::memory_order_acq_rel);
}

void CacheBuffer::ReleaseDrain(const BlockId& key)
{
    Found found;
    if (!FindSlot(key, *epoch_, buckets_, slots_, nBucket_, &found)) { return; }
    static_cast<SlotEntry*>(slots_)[found.slot].drain.store(0, std::memory_order_release);
}

bool CacheBuffer::PopFree(uint32_t* slot)
{
    if (freeHead_ == freeTail_) { return false; }
    *slot = freeSlots_[freeHead_];
    if (++freeHead_ == freeSlots_.size()) { freeHead_ = 0; }
    return true;
}

void CacheBuffer::PushFree(uint32_t slot)
{
    freeSlots_[freeTail_] = slot;
    if (++freeTail_ == freeSlots_.size()) { freeTail_ = 0; }
}

// The front is the earliest deadline, so one check answers the whole queue.
bool CacheBuffer::PopQuarantine(uint32_t* slot)
{
    if (quarantine_.empty()) { return false; }
    if (std::chrono::steady_clock::now() < quarantine_.front().second) { return false; }
    *slot = quarantine_.front().first;
    quarantine_.pop_front();
    return true;
}

Status CacheBuffer::AllocateSlot(uint32_t* slot)
{
    if (PopFree(slot)) { return Status::Ok(); }
    // The free list is drained: one withheld slot is handed out directly.
    if (PopQuarantine(slot)) { return Status::Ok(); }
    if (policy_ == nullptr) {
        return Status::NoSpace("cache buffer: no free slot and no replacement policy");
    }
    auto* const entries = static_cast<SlotEntry*>(slots_);
    for (int attempt = 0; attempt < kMaxEvictAttempts; ++attempt) {
        auto victim = policy_->SelectVictim(PinnedView{pins_});
        if (!victim) { return victim.Error(); }
        const uint32_t candidate = victim.Value();
        const uint32_t lc = entries[candidate].lifecycle.load(std::memory_order_acquire);
        if (lc != kLcReady || pins_.find(candidate) != pins_.end()) {
            continue;  // the policy view went stale; retry with the next victim
        }
        EraseBucket(candidate, buckets_, slots_, nBucket_, &tombDebt_);
        entries[candidate].lifecycle.store(kLcFree, std::memory_order_release);
        policy_->OnReleased(candidate);
        *slot = candidate;
        return Status::Ok();
    }
    return Status::Retry("cache buffer: no evictable victim settled");
}

Status CacheBuffer::ReserveNew(const BlockId& key, uint8_t kind)
{
    auto* entries = static_cast<SlotEntry*>(slots_);
    uint32_t slot = 0;
    if (auto st = AllocateSlot(&slot); st.Failure()) { return st; }
    auto* entry = &entries[slot];
    entry->key = key;
    const uint32_t round = NotifyRound(entry->notify.load(std::memory_order_relaxed)) + 1;
    entry->notify.store(PackNotify(round, 0, static_cast<uint32_t>(HandleState::Pending)),
                        std::memory_order_relaxed);
    // A stale claim from the slot's previous life must not survive the reuse.
    entry->drain.store(0, std::memory_order_relaxed);
    entry->lifecycle.store(kind == kKindLoad ? kLcLoadReserved : kLcDumpReserved,
                           std::memory_order_release);
    if (!InsertBucket(key, slot, buckets_, nBucket_, &tombDebt_)) {
        // Unreachable while the occupancy invariant holds; surfaced loudly
        // instead of leaving a reserved slot with no index entry.
        entry->lifecycle.store(kLcFree, std::memory_order_release);
        PushFree(slot);
        return Status::Unhealthy("cache buffer: index insert failed");
    }
    Pin(slot, kind);
    return MaybeRebuild();
}

void CacheBuffer::Pin(uint32_t slot, uint8_t kind)
{
    auto pin = pins_.try_emplace(slot, PinEntry{0u, kind}).first;
    ++pin->second.count;
}

bool CacheBuffer::FillReady(uint32_t slot)
{
    auto* entry = &static_cast<SlotEntry*>(slots_)[slot];
    return NotifyState(entry->notify.load(std::memory_order_acquire)) ==
           static_cast<uint32_t>(HandleState::Ready);
}

void CacheBuffer::PublishReservation(uint32_t slot)
{
    auto* entry = &static_cast<SlotEntry*>(slots_)[slot];
    // Acquire the fill notification before publishing: the acquire pairs
    // the round's concluding flip -- MarkReady or Conclude -- so a Reader
    // that acquires the lifecycle below also observes every write that
    // flip released; the publication chain closes inside this class.
    (void)entry->notify.load(std::memory_order_acquire);
    entry->lifecycle.store(kLcReady, std::memory_order_release);
    if (policy_ != nullptr) { policy_->OnAdmitted(slot); }
}

Status CacheBuffer::FreeReservation(uint32_t slot, bool poison)
{
    auto* entries = static_cast<SlotEntry*>(slots_);
    EraseBucket(slot, buckets_, slots_, nBucket_, &tombDebt_);
    entries[slot].lifecycle.store(kLcFree, std::memory_order_release);
    if (poison && isolationMs_ > 0) {
        // The failed fill may still be landing in the slot.
        quarantine_.emplace_back(
            slot, std::chrono::steady_clock::now() + std::chrono::milliseconds(isolationMs_));
    } else {
        PushFree(slot);
    }
    return MaybeRebuild();
}

// Rewrites the whole index in place: mark the table in flux, wipe every cell,
// reinsert each non-free slot, then publish the quiescent epoch. The
// tombstone debt resets with the table. Readers ride this out through the
// epoch retry of FindSlot; hits keep working throughout because slot-level
// validation is the authority.
Status CacheBuffer::Rebuild()
{
    auto* entries = static_cast<SlotEntry*>(slots_);
    // acq_rel keeps the wipe below ordered after the flip: a wiped cell
    // implies the odd epoch to every observer.
    epoch_->fetch_add(1, std::memory_order_acq_rel);  // odd: table in flux
    for (uint32_t b = 0; b < nBucket_; ++b) {
        buckets_[b].store(kBucketEmpty, std::memory_order_relaxed);
    }
    bool placed = true;
    for (uint32_t slot = 0; slot < nSlot_; ++slot) {
        if (entries[slot].lifecycle.load(std::memory_order_relaxed) == kLcFree) { continue; }
        if (!InsertBucket(entries[slot].key, slot, buckets_, nBucket_, nullptr)) { placed = false; }
    }
    epoch_->fetch_add(1, std::memory_order_release);  // even: quiescent again
    tombDebt_ = 0;
    if (!placed) { return Status::Unhealthy("cache buffer: rebuild could not place a live slot"); }
    return Status::Ok();
}

// Tombstones accrue one per eviction and only a landing insert reuses one, so
// a churning pool would drain its empty cells and stretch every miss probe
// toward a full-table walk. The debt threshold bounds the dead fraction to an
// eighth of the table; the rebuild cost amortizes to a few cell writes per
// eviction.
Status CacheBuffer::MaybeRebuild()
{
    const uint32_t threshold = nBucket_ / 8 != 0 ? nBucket_ / 8 : 1;
    if (tombDebt_ < threshold) { return Status::Ok(); }
    return Rebuild();
}

CacheBuffer::LoadHandle::LoadHandle(CacheBuffer* buffer, uint32_t slot, Role role, uint32_t round)
    : buffer_(buffer), slot_(slot), round_(round), role_(role)
{
}

CacheBuffer::HandleState CacheBuffer::LoadHandle::GetState() const
{
    if (role_ == Role::Reader) { return HandleState::Ready; }
    auto* entry = &static_cast<const SlotEntry*>(buffer_->slots_)[slot_];
    const uint32_t v = entry->notify.load(std::memory_order_acquire);
    if (NotifyRound(v) != round_) {
        // This Handle's round is over: its window was concluded elsewhere.
        return HandleState::Failed;
    }
    return static_cast<HandleState>(NotifyState(v));
}

bool CacheBuffer::LoadHandle::Owner() const { return role_ == Role::Owner; }

void* CacheBuffer::LoadHandle::Data() const
{
    return static_cast<char*>(buffer_->data_) + std::size_t(slot_) * buffer_->slotSize_;
}

void CacheBuffer::LoadHandle::MarkReady()
{
    if (role_ != Role::Owner) { return; }
    auto* entry = &static_cast<SlotEntry*>(buffer_->slots_)[slot_];
    uint32_t expected = PackNotify(round_, 1, static_cast<uint32_t>(HandleState::Pending));
    entry->notify.compare_exchange_strong(
        expected, PackNotify(round_, 1, static_cast<uint32_t>(HandleState::Ready)),
        std::memory_order_acq_rel);
}

void CacheBuffer::LoadHandle::MarkFailed()
{
    if (role_ != Role::Owner) { return; }
    auto* entry = &static_cast<SlotEntry*>(buffer_->slots_)[slot_];
    uint32_t expected = PackNotify(round_, 1, static_cast<uint32_t>(HandleState::Pending));
    entry->notify.compare_exchange_strong(
        expected, PackNotify(round_, 1, static_cast<uint32_t>(HandleState::Failed)),
        std::memory_order_acq_rel);
}

CacheBuffer::DumpHandle::DumpHandle(CacheBuffer* buffer, uint32_t slot, uint32_t round)
    : buffer_(buffer), slot_(slot), round_(round)
{
}

void* CacheBuffer::DumpHandle::Data() const
{
    return static_cast<char*>(buffer_->data_) + std::size_t(slot_) * buffer_->slotSize_;
}

void CacheBuffer::DumpHandle::Conclude()
{
    auto* entry = &static_cast<SlotEntry*>(buffer_->slots_)[slot_];
    // The round guard: the loop touches the word only while it belongs
    // to this Handle's round, so a stale writer can never flip the next
    // reservation's word.
    uint32_t v = entry->notify.load(std::memory_order_relaxed);
    while (NotifyRound(v) == round_) {
        // The release publishes this writer's own bytes; the acquire
        // admits the bytes of the writer concluded before this one, so
        // whichever Conclude lands last publishes them all.
        if (entry->notify.compare_exchange_weak(
                v, PackNotify(round_, 0, static_cast<uint32_t>(HandleState::Ready)),
                std::memory_order_acq_rel)) {
            return;
        }
    }
}

}  // namespace UC::Store
