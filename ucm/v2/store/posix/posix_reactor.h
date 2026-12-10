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

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include "file/io/io_engine.h"
#include "posix_config.h"
#include "posix_router.h"
#include "status/status.h"
#include "store.h"

namespace UC::Store {

/**
 * @brief Asynchronous block-file IO machine: accepts Load and Dump jobs,
 *        executes them on an IoEngine and reports their outcomes.
 *
 * IO is pass-through: the payloads are host memory, with no staging or copy,
 * and must remain valid until the job's completion is reported. A dump
 * writes the blocks' active files, carrying exactly the extent the payload
 * covered -- a partial payload leaves a short file; a load reads the blocks'
 * stable files. Each payload rides whole; the configured chunk budget cuts
 * it into pieces of at most that many bytes.
 *
 * @note Threading contract: the public methods require serialized access --
 *       any number of caller threads, one call at a time.
 * @note Destruction requires every accepted job to have been reported and
 *       consumed.
 * @note An open that outruns the configured operation timeout settles its
 *       block with Timeout; the lane's late success owes nothing but its
 *       fd's close. A timeout of zero disables the watch.
 */
class PosixReactor {
public:
    /**
     * @brief Adopts the router's operations seam it serves and the assembly
     *        configuration.
     * @note The router must outlive this machine; never throws.
     */
    PosixReactor(PosixRouter::Ops ops, PosixConfig cfg) noexcept;
    ~PosixReactor();

    /**
     * @brief Assembles the engine and starts the open workforce and the
     *        reactor thread.
     *
     * @return Status of the assembly; a failed Setup leaves the machine
     *         without a thread and may be retried.
     */
    Status Setup();

    /**
     * @brief Submits an asynchronous read job into the blocks' stable files.
     */
    Status Load(std::size_t jobId, JobDescriptor job);
    /**
     * @brief Submits an asynchronous write job into the blocks' active files.
     *
     * @note Concurrent writers of the same content-addressed block converge,
     *       offset by offset.
     */
    Status Dump(std::size_t jobId, JobDescriptor job);
    /**
     * @brief Fetches the jobs completed since the last call, in settle
     *        order, consuming their events.
     *
     * @return One pair per completed job: its id and whether it succeeded.
     */
    std::vector<std::pair<std::size_t, bool>> GetFinished();
    /**
     * @brief Blocks until the given job completes, then consumes it.
     *
     * @return Status::Ok() when the job succeeded; its first failed block's
     *         status otherwise.
     * @note Waiting on an id that is not in flight (unknown or already
     *       consumed) yields InvalidParam.
     */
    Status Wait(std::size_t jobId);

private:
    /* One block's execution state: fd of -1 means closed; pending is the
     * fd's lease to the engine; settled flips exactly once, with the
     * outcome. */
    struct BlockState {
        BlockId key;
        std::int32_t fd{-1};
        bool settled{false};
        std::size_t pending{0};     /* engine-held chunks -- the fd's lease */
        Status fault{Status::Ok()}; /* the verdict for the drain: the block's first failure */
    };

    /* One piece of one payload segment, at its offset in the block's file. */
    struct IoSpan {
        void* address{nullptr};
        std::size_t length{0};
        std::size_t offset{0};
    };

    /* Segment pieces bundled by the byte budget: a submission unit, not a
     * contiguous file range. */
    struct IoChunk {
        std::vector<IoSpan> spans;
    };

    /* One accepted job, the reactor's private half: remaining counts the
     * blocks whose outcome is not in; zero moves the report to done_. */
    struct JobRecord {
        std::size_t jobId{0};
        bool write{false};
        JobDescriptor job;
        std::vector<BlockState> blocks;
        std::vector<std::vector<IoChunk>> chunks; /* each payload's cuts, fixed at acceptance */
        std::size_t remaining{0};
        Status failure{Status::Ok()}; /* the job's report: the first failed block's status */
        /* One deadline for the job's opens: stamped at the enqueue, not
         * the lane's pickup; max means none. */
        std::chrono::steady_clock::time_point openDeadline{};
        /* Dispatched opens not yet resolved (resolved: the outcome
         * crossed, or the deadline fired); the deadline watch reads this
         * count instead of scanning the blocks. */
        std::size_t awaitingOpens{0};
    };

    /* The caller's view of a job, filled from the done queue. */
    struct JobShell {
        bool complete{false};
        Status status{Status::Ok()};
    };

    /* One engine submission in flight, by its nested id. */
    struct IoInFlight {
        std::size_t jobId; /* into records_ */
        std::size_t block; /* the block's index into the record */
    };

    /* One open handed to the workforce; the record stays alive until the
     * block's open settles. */
    struct OpenTask {
        std::shared_ptr<JobRecord> record;
        std::size_t block; /* the block's index into the record */
    };

    /* An fd the reactor gave up: a lane closes it. */
    struct CloseTask {
        std::int32_t fd{-1};
    };

    using LaneTask = std::variant<OpenTask, CloseTask>;

    /* The open's verdict: a success carries the fd for the reactor to
     * adopt, a failure settles the block with the status. The record
     * rides along: an outcome may cross back after its deadline settled
     * the block and swept the job. */
    struct OpenOutcome {
        std::shared_ptr<JobRecord> record;
        std::size_t block;
        std::int32_t fd{-1};
        Status status{Status::Ok()};
    };

    Status Validate(const JobDescriptor& job) const;
    /* The shared acceptance of Load and Dump. */
    Status Submit(std::size_t jobId, JobDescriptor job, bool write);

    /* The single driver: starts queued jobs, harvests opens, polls the engine. */
    void ReactorLoop();
    void DrainSubmits();
    /* Emplaces the record and scatters the job's blocks to the open workforce. */
    void StartJob(std::unique_ptr<JobRecord> record);
    /* The open workforce's loop. */
    void OpenLaneLoop();
    OpenOutcome OpenBlock(const OpenTask& task);
    /* Fires the open deadlines that ran out and returns the earliest
     * live one: the idle sleep's waking clock. */
    std::chrono::steady_clock::time_point PollDeadlines();
    /* Hands an fd's closing to the workforce: a hung close must not sit
     * on the reactor thread. */
    void EnqueueClose(std::int32_t fd);
    /* Submits the block's pre-cut chunks to the engine; a refusal cancels
     * the already accepted ones and becomes the block's verdict. */
    void SubmitBlock(JobRecord* record, std::size_t block);
    /* Harvests the open outcomes: an opened block submits its chunks, a
     * failed one settles the block with its status. */
    void PollOpens();
    /* Harvests the engine's reports; a block's verdict passes when its last
     * chunk comes home. */
    void PollIo();
    /* Settles the block with its outcome. */
    void SettleBlock(JobRecord* record, std::size_t block, Status status);
    void SweepRecords();
    /* Stops, joins and clears the workforce. */
    void StopLanes();
    std::vector<std::pair<std::size_t, Status>> TakeDone();
    void Harvest(std::vector<std::pair<std::size_t, Status>> done);
    /* Cuts a payload into pieces of at most chunkBytes; a budget of zero
     * keeps the payload whole. */
    static std::vector<IoChunk> CutPayload(const BlockPayload& payload, std::size_t chunkBytes);

    PosixRouter::Ops ops_;  // declared first: the bound router outlives this machine
    PosixConfig cfg_;
    std::unique_ptr<Transfer::IoEngine> io_;
    std::unordered_map<std::size_t, JobShell> jobs_;  // caller's view, same id space
    std::unordered_map<std::size_t, std::shared_ptr<JobRecord>> records_;  // reactor-private
    std::unordered_map<std::size_t, IoInFlight> ioInFlight_;  // nested ids of the engine
    std::size_t ioNextId_{0};  // the engine's id space, driven by this reactor alone
    std::deque<std::unique_ptr<JobRecord>> submit_;     // caller to reactor
    std::deque<LaneTask> openPending_;                  // reactor to the lanes
    std::deque<OpenOutcome> openDone_;                  // the open lanes to the reactor
    std::vector<std::pair<std::size_t, Status>> done_;  // reactor to caller
    std::mutex mutex_;           /* the crossing queues alone; each side's tables stay lock-free */
    std::condition_variable cv_; /* wakes an idle reactor */
    std::condition_variable openCv_;      /* wakes an idle open lane */
    std::condition_variable doneCv_;      /* wakes the callers waiting on a report */
    bool stop_{false};                    /* under mutex_ */
    bool handoffClosed_{false};           /* under mutex_: the hand-off to the lanes is over */
    std::vector<std::thread> openLanes_;  // the open workforce
    std::thread reactor_;
};

}  // namespace UC::Store
