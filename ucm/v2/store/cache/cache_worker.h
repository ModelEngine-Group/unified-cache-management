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

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "cache_config.h"
#include "memory/dma/dma_engine.h"
#include "store.h"

namespace UC::Store {

/**
 * @brief Data-plane core of CacheStore: the cache's presence in a worker
 *        process.
 *
 * Holds the policyless CacheBuffer the worker attached with and serves
 * the data plane over two direction-scoped engines. The dump half is a
 * thin adapter over the D2H engine; the load half runs behind a
 * single-threaded reactor: owned misses are fetched from the store below
 * in batches, hits and joined fills are relayed straight from
 * their slots, and every block's settlement converges into its job's
 * one report. Internal to CacheStore -- not exported, not instantiated
 * outside the shell.
 * @note Access discipline mirrors the engine's: the public methods require
 *       serialized access -- any number of caller threads, one call at a
 *       time.
 * @note Destruction requires every accepted job to have been reported and
 *       consumed; destroying with jobs in flight is a caller discipline
 *       violation.
 */
class CacheWorker {
public:
    using RelayEngineFactory = std::function<Expected<std::unique_ptr<Transfer::DmaEngine>>()>;

    /**
     * @brief Adopts the attached buffer and the assembly configuration.
     * @note Move-only members; never throws.
     */
    CacheWorker(CacheBuffer&& buffer, CacheConfig cfg) noexcept;

    /**
     * @brief Joins the reactor thread after its stop is signalled.
     */
    ~CacheWorker();

    /**
     * @brief Adopts the dump engine, wires the load reactor's relay engine
     *        factory, and binds both halves to the pool's data region.
     *
     * @param dumpEngine   A D2H-scoped engine: the dump half's staging
     *                     adapter, owned and driven on the caller thread.
     * @param relayFactory Creates the H2D-scoped relay engine inside the
     *                     reactor thread so its construction, setup, use,
     *                     and destruction stay on that single thread.
     * @param hostBase     Base address of the pool's data region.
     * @param hostLength   Total length, in bytes, of the data region.
     * @return Status of the setup.
     * @note Called exactly once, by the shell's bootstrap, before any
     *       data-plane call; a successful setup also starts the load
     *       half's reactor thread.
     */
    Status Setup(std::unique_ptr<Transfer::DmaEngine> dumpEngine,
                 RelayEngineFactory relayFactory, void* hostBase,
                 std::size_t hostLength);

    /**
     * @brief Submits an asynchronous write job: the payloads are staged
     *        into the pool's slots.
     *
     * @note Every block must sit inside a write window opened with
     *       PrepareDump: a block without one is rejected with
     *       InvalidParam. A window admits many concurrent writers: each
     *       job stages its own offsets and concludes its own bytes, and
     *       the window is concluded once every job of the window has
     *       reported.
     * @note An accepted job's completion is reported exactly once, via
     *       GetFinished or Wait; a non-Ok return means the job was not
     *       accepted and no completion event will follow.
     * @note The memory pointed to by the payloads must remain valid until
     *       the completion event is reported.
     */
    Status Dump(std::size_t jobId, JobDescriptor job);

    /**
     * @brief Submits an asynchronous read job: the blocks are delivered
     *        to their payloads' device destinations.
     *
     * @note Every block must sit inside a read window opened with
     *       PrepareLoad: a block absent from the pool is rejected
     *       with InvalidParam. A hit is relayed straight from its slot;
     *       a block another window is filling is joined -- its delivery
     *       waits for the shared fill; a miss this worker wins the fill
     *       of is fetched from the store below first, which demands one
     *       to be configured -- otherwise Unsupported.
     * @note An accepted job's completion is reported exactly once, via
     *       GetFinished or Wait; a non-Ok return means the job was not
     *       accepted and no completion event will follow.
     * @note The memory pointed to by the payloads must remain valid until
     *       the completion event is reported.
     */
    Status Load(std::size_t jobId, JobDescriptor job);

    /**
     * @brief Submits an asynchronous staging job: the blocks are fetched
     *        from the store below into their pool slots, with no device
     *        delivery.
     *
     * @note Every block must sit inside a read window opened with
     *       PreparePrefetch: a block absent from the pool is rejected
     *       with InvalidParam.
     * @note A block whose fill this worker wins is fetched in a lower
     *       batch like Load's; a block another window is already
     *       filling, or whose slot already holds the content, settles
     *       on the spot.
     * @note An accepted job's completion is reported exactly once, via
     *       GetFinished or Wait; a non-Ok return means the job was not
     *       accepted and no completion event will follow.
     */
    Status Prefetch(std::size_t jobId, std::vector<BlockId> blockIds);

    /**
     * @brief Submits an asynchronous drain job: the blocks are written
     *        from their pool slots into the store below, with no device
     *        source.
     *
     * @note Every block must sit inside a demotion window opened with
     *       PrepareOffload: an offload leg is a published block -- one
     *       absent from the pool or still filling is rejected whole.
     * @note Each block is drained once across every worker: a job left
     *       with no block to drain completes on the spot. The drain
     *       never touches the slot's content: the block stays servable
     *       here.
     * @note An accepted job's completion is reported exactly once, via
     *       GetFinished or Wait; a non-Ok return means the job was not
     *       accepted and no completion event will follow.
     */
    Status Offload(std::size_t jobId, std::vector<BlockId> blockIds);

    /**
     * @brief Fetches the jobs completed since the last call, load
     *        completions before dump completions.
     *
     * @return One pair per completed job: its id and whether it
     *         succeeded.
     * @note The written slots are concluded as the dump completions are
     *       taken: a slot's notification flips when its job's completion
     *       leaves this store, never before the dump engine settled the
     *       copy.
     * @note A load job succeeds when every one of its blocks was
     *       delivered; the false half carries no failure detail on this
     *       channel -- Wait reports it.
     */
    std::vector<std::pair<std::size_t, bool>> GetFinished();

    /**
     * @brief Blocks until the given job completes, then consumes it.
     *
     * @return Status::Ok() on success; the engine's failure status, with
     *         its detail, for a dump job; the load half's synthesized
     *         Unhealthy, naming the first failed leg, for a load job.
     * @note Waiting on an id that is not in flight (unknown or already
     *       consumed) yields InvalidParam.
     */
    Status Wait(std::size_t jobId);

private:
    /* One accepted dump job: the acquired slots, concluded when the job's
     * completion is reported. An empty list is the empty job -- complete
     * by construction, never submitted to the engine. */
    struct DumpJob {
        std::vector<CacheBuffer::DumpHandle> handles;
    };

    /* One block of a load job: the slot view the caller's AcquireLoad won,
     * plus the block's device delivery plan. The class picks the leg: a
     * Reader is relayed from its slot as-is, an Owner fetches from the
     * store below before its relay, a Waiter joins another window's fill
     * and waits for its notification, an Offloader drains its slot into
     * the store below with no relay at all. */
    struct LoadBlock {
        enum class Class { Reader, Owner, Waiter, Offloader };
        CacheBuffer::LoadHandle handle;
        BlockId key;
        BlockPayload delivery;
        Class cls;
        bool settled{false};        /* the block's outcome is in */
        bool relaySubmitted{false}; /* the relay engine holds it */
    };

    /* One accepted load job, the reactor's private half. remaining counts
     * the blocks whose outcome is not in; when it reaches zero the
     * reactor holds no reference to the job any more and the report
     * sits in the done queue. */
    struct LoadRecord {
        std::size_t jobId{0};
        std::string description;        /* forwarded to the lower batches */
        std::uintptr_t prerequisite{0}; /* forwarded to every relay submission */
        std::vector<LoadBlock> blocks;
        std::size_t remaining{0};
        std::size_t waiters{0}; /* waiter-class blocks still inside the poll set */
        bool allOk{true};
        std::string failure; /* the first failed block's leg, for the report */
    };

    /* The caller's view of a load job: filled from the done queue when
     * the reactor reports the job converged. */
    struct LoadShell {
        bool complete{false};
        Status status{Status::Ok()};
    };

    /* A lower-tier batch in flight, by the nested id it was submitted
     * under. */
    struct LowerRecord {
        std::size_t jobId;
        std::vector<std::size_t> blocks; /* indexes into the job's blocks */
    };

    /* One relay submission in flight, by its nested id. */
    struct RelayRecord {
        std::size_t jobId;
        std::size_t block;
    };

    /* The reactor's converged report for one load job. */
    struct DoneEntry {
        std::size_t jobId;
        Status status{Status::Ok()};
    };

    /* Rejects a descriptor whose shape would corrupt the pool or the
     * engine's submission: payload and block count mismatches, unequal
     * segment columns, a segment overflowing its block, a block appearing
     * twice. */
    Status Validate(const JobDescriptor& job) const;

    /* Rejects a key array with a block appearing twice: two legs would
     * race into one slot. */
    Status ValidateKeys(const std::vector<BlockId>& blockIds) const;

    /* The classified legs of one read-shaped submission, in the worker's
     * fair rotation order, with the class counts. */
    struct Acquisition {
        std::vector<LoadBlock> blocks;
        std::size_t owner{0};
        std::size_t waiter{0};
        std::size_t reader{0};
    };

    /* The single-flight classification pass shared by the read-shaped
     * jobs: each key is acquired through the buffer, the winner of each
     * fill recorded, and the fills claimed before a refusal abandoned
     * with MarkFailed. An empty payloads array leaves every block
     * without a delivery plan; the descriptor's other fields stay
     * untouched for the caller. */
    Expected<Acquisition> AcquireReads(JobDescriptor&& job);

    /* The load half's single driver: creates, sets up, uses, and destroys the
     * relay engine on this thread, submits queued jobs, polls the two machines
     * it owns, and spins while any leg is in flight -- an idle reactor is the
     * only thing that sleeps. */
    void ReactorLoop(RelayEngineFactory relayFactory,
                     Transfer::DmaEngine::InitParam relayParam,
                     std::promise<Status> started);
    void DrainSubmits(Transfer::DmaEngine& relayEngine);
    void StartJob(std::unique_ptr<LoadRecord> record, Transfer::DmaEngine& relayEngine);
    void SubmitLowerBatch(LoadRecord* record, const std::vector<std::size_t>& owned,
                          std::size_t begin, std::size_t end);
    void SubmitDumpBatch(LoadRecord* record, const std::vector<std::size_t>& drains,
                         std::size_t begin, std::size_t end);
    void Relay(LoadRecord* record, std::size_t block, Transfer::DmaEngine& relayEngine);
    void PollLower(Transfer::DmaEngine& relayEngine);
    void PollRelay(Transfer::DmaEngine& relayEngine);
    bool PollWaiters(Transfer::DmaEngine& relayEngine);
    void Settle(LoadRecord* record, std::size_t block, bool ok, const char* leg,
                std::string_view detail = {});
    void SweepRecords();
    std::vector<DoneEntry> TakeDone();
    void HarvestLoads(std::vector<DoneEntry> done);

    CacheConfig cfg_;  // the engines' and the lower batches' derivation source
    CacheBuffer buffer_;
    std::unique_ptr<Transfer::DmaEngine> dumpEngine_;
    std::unordered_map<std::size_t, DumpJob> dumpJobs_;    // accepted, not yet reported
    std::unordered_map<std::size_t, LoadShell> loadJobs_;  // the caller's view, same space
    std::unordered_map<std::size_t, std::unique_ptr<LoadRecord>> records_;  // reactor-private
    std::unordered_map<std::size_t, LowerRecord> lowerInFlight_;  // nested ids of the lower leg
    std::unordered_map<std::size_t, RelayRecord> relayInFlight_;  // nested ids of the relay leg
    std::size_t lowerNextId_{0};  // the lower store's id space, driven by this reactor alone
    std::size_t relayNextId_{0};  // the relay engine's id space, driven by this reactor alone
    std::deque<std::unique_ptr<LoadRecord>> submit_;  // caller to reactor
    std::vector<DoneEntry> done_;                     // reactor to caller
    std::mutex mutex_;               /* the two queues alone; each side's tables stay lock-free */
    std::condition_variable cv_;     /* wakes an idle reactor */
    std::condition_variable doneCv_; /* wakes the callers waiting on a report */
    bool stop_{false};               /* under mutex_ */
    std::thread reactor_;
};

}  // namespace UC::Store
