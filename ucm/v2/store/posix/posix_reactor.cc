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
#include "posix_reactor.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <system_error>
#include <unistd.h>
#include <unordered_set>
#include "file/io/io_engine_registry.h"
#include "posix_metrics.h"

namespace UC::Store {

PosixReactor::PosixReactor(const PosixBackend& backend, PosixConfig cfg) noexcept
    : backend_{backend}, cfg_{std::move(cfg)}
{
}

PosixReactor::~PosixReactor()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    doneCv_.notify_all();
    openCv_.notify_all();
    // The lanes join first: they cross every outcome before they leave, so
    // the reactor drains to the last settle under the same stop.
    for (std::thread& lane : openLanes_) {
        if (lane.joinable()) { lane.join(); }
    }
    if (reactor_.joinable()) { reactor_.join(); }
    assert(jobs_.empty() && records_.empty() && ioInFlight_.empty());
    assert(submit_.empty() && done_.empty());
    assert(openPending_.empty() && openDone_.empty());
}

Status PosixReactor::Setup()
{
    auto created = Transfer::IoEngineRegistry::Instance().Create(cfg_.ioEngine);
    if (!created) { return created.Error(); }
    std::unique_ptr<Transfer::IoEngine> engine{created.Value()};
    if (Status st = engine->Setup(Transfer::IoEngine::InitParam{cfg_.ioDepth, cfg_.ioTimeoutMs});
        st.Failure()) {
        return st;
    }
    // The engine must be in place before the threads exist: the reactor
    // dereferences it from its first pass.
    io_ = std::move(engine);
    // The workforce must be in place before the reactor thread too: the
    // first job's blocks reach the queue on the reactor's first pass.
    openLanes_.reserve(cfg_.openThreads);
    try {
        for (std::size_t lane = 0; lane < cfg_.openThreads; ++lane) {
            openLanes_.emplace_back(&PosixReactor::OpenLaneLoop, this);
        }
    } catch (const std::system_error& error) {
        StopLanes();
        io_.reset();
        return Status::OsApiError("posix reactor: spawning the open workforce failed: {}",
                                  error.what());
    }
    try {
        reactor_ = std::thread(&PosixReactor::ReactorLoop, this);
    } catch (const std::system_error& error) {
        StopLanes();
        io_.reset();
        return Status::OsApiError("posix reactor: spawning the reactor failed: {}", error.what());
    }
    return Status::Ok();
}

void PosixReactor::StopLanes()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    openCv_.notify_all();
    for (std::thread& lane : openLanes_) {
        if (lane.joinable()) { lane.join(); }
    }
    openLanes_.clear();
    // No lane survives to observe the flag; a retry starts with it clear.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = false;
    }
}

Status PosixReactor::Load(std::size_t jobId, JobDescriptor job)
{
    return Submit(jobId, std::move(job), false);
}

Status PosixReactor::Dump(std::size_t jobId, JobDescriptor job)
{
    return Submit(jobId, std::move(job), true);
}

std::vector<std::pair<std::size_t, bool>> PosixReactor::GetFinished()
{
    Harvest(TakeDone());
    std::vector<std::pair<std::size_t, bool>> finished;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        if (it->second.complete) {
            finished.emplace_back(it->first, it->second.status.Success());
            it = jobs_.erase(it);
        } else {
            ++it;
        }
    }
    return finished;
}

Status PosixReactor::Wait(std::size_t jobId)
{
    const auto it = jobs_.find(jobId);
    if (it == jobs_.end()) {
        return Status::InvalidParam("posix reactor: job {} is not in flight", jobId);
    }
    // The drain takes every pending report: other jobs' completions land in
    // their shells as it passes by.
    while (!it->second.complete) {
        std::unique_lock<std::mutex> lock(mutex_);
        doneCv_.wait(lock, [&] { return !done_.empty() || stop_; });
        const bool stopped = stop_;
        lock.unlock();
        Harvest(TakeDone());
        if (it->second.complete) { break; }
        if (stopped) {
            // A stop with this job unsettled is a caller discipline
            // violation -- the wait fails instead of hanging the destructor.
            jobs_.erase(it);
            return Status::InvalidParam(
                "posix reactor: job {} was still in flight when the reactor stopped", jobId);
        }
    }
    const Status status = std::move(it->second.status);
    jobs_.erase(it);
    return status;
}

Status PosixReactor::Validate(const JobDescriptor& job) const
{
    if (job.payloads.size() != job.blockIds.size()) {
        return Status::InvalidParam("posix reactor: {} payloads for {} blocks", job.payloads.size(),
                                    job.blockIds.size());
    }
    // A block appearing twice would race two executions into one file.
    if (job.blockIds.size() >= 2) {
        std::unordered_set<BlockId> seen;
        seen.reserve(job.blockIds.size());
        for (const BlockId& key : job.blockIds) {
            if (!seen.insert(key).second) {
                return Status::InvalidParam("posix reactor: a block appears twice in one job");
            }
        }
    }
    for (const BlockPayload& payload : job.payloads) {
        const std::size_t n = payload.pointers.size();
        if (n == 0 || payload.sizes.size() != n || payload.offsets.size() != n) {
            return Status::InvalidParam(
                "posix reactor: a payload's pointers, sizes and offsets must be non-empty and of "
                "equal length");
        }
        for (std::size_t k = 0; k < n; ++k) {
            if (payload.pointers[k] == nullptr || payload.sizes[k] == 0) {
                return Status::InvalidParam(
                    "posix reactor: a payload segment must have an address and a length");
            }
            if (payload.sizes[k] > cfg_.blockSize ||
                payload.offsets[k] > cfg_.blockSize - payload.sizes[k]) {
                return Status::InvalidParam("posix reactor: a payload segment overflows its block");
            }
        }
    }
    return Status::Ok();
}

Status PosixReactor::Submit(std::size_t jobId, JobDescriptor job, bool write)
{
    if (Status st = Validate(job); st.Failure()) { return st; }
    if (jobs_.count(jobId) != 0) {
        return Status::DuplicateKey("posix reactor: job {} is already in flight", jobId);
    }
    if (job.blockIds.empty()) {
        // The empty job never leaves this thread.
        jobs_.emplace(jobId, JobShell{true, Status::Ok()});
        return Status::Ok();
    }
    auto record = std::make_unique<JobRecord>();
    record->jobId = jobId;
    record->write = write;
    record->job = std::move(job);
    record->blocks.reserve(record->job.blockIds.size());
    for (const BlockId& key : record->job.blockIds) { record->blocks.push_back(BlockState{key}); }
    // The cut is fixed here, once; the reactor never re-derives it.
    record->chunks.reserve(record->job.payloads.size());
    for (const BlockPayload& payload : record->job.payloads) {
        record->chunks.push_back(CutPayload(payload, cfg_.ioChunkBytes));
    }
    record->remaining = record->blocks.size();
    jobs_.emplace(jobId, JobShell{});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        submit_.push_back(std::move(record));
    }
    cv_.notify_one();  // the reactor alone sleeps on this condvar
    return Status::Ok();
}

void PosixReactor::ReactorLoop()
{
    for (;;) {
        DrainSubmits();
        PollOpens();
        if (!ioInFlight_.empty()) { PollIo(); }
        SweepRecords();
        // A completion is picked up on the next pass, not on a clock tick.
        if (!ioInFlight_.empty()) {
            std::this_thread::yield();
            continue;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        // An open outcome wakes the pass the way a submit does; the lanes
        // working in the meantime are no reason to spin.
        cv_.wait(lock, [&] { return stop_ || !submit_.empty() || !openDone_.empty(); });
        if (stop_ && submit_.empty() && openPending_.empty() && openDone_.empty()) { return; }
    }
}

void PosixReactor::DrainSubmits()
{
    std::deque<std::unique_ptr<JobRecord>> incoming;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        incoming.swap(submit_);
    }
    for (std::unique_ptr<JobRecord>& record : incoming) { StartJob(std::move(record)); }
}

void PosixReactor::StartJob(std::unique_ptr<JobRecord> job)
{
    const std::size_t jobId = job->jobId;
    JobRecord* const record = job.get();
    records_.emplace(jobId, std::move(job));
    std::size_t backlog = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t i = 0; i < record->blocks.size(); ++i) {
            openPending_.push_back(OpenTask{record, i});
        }
        backlog = openPending_.size();
    }
    // Every lane is a candidate for the scatter: one handover, as many
    // lanes as the job has blocks for.
    openCv_.notify_all();
    // Metric writes stay off the mutex the lanes feed on.
    PosixMetrics::ReportOpenPending(backlog);
    PosixMetrics::ReportOpenBatch(record->blocks.size());
}

void PosixReactor::OpenLaneLoop()
{
    for (;;) {
        OpenTask task{};
        {
            std::unique_lock<std::mutex> lock(mutex_);
            openCv_.wait(lock, [&] { return stop_ || !openPending_.empty(); });
            // A stopping lane works its backlog dry before it leaves: every
            // open hangs on a job that owes a report.
            if (stop_ && openPending_.empty()) { return; }
            task = openPending_.front();
            openPending_.pop_front();
        }
        const OpenOutcome outcome = OpenBlock(task);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            openDone_.push_back(outcome);
        }
        cv_.notify_one();
    }
}

PosixReactor::OpenOutcome PosixReactor::OpenBlock(const OpenTask& task)
{
    BlockState& state = task.record->blocks[task.block];
    // The state is the lane's for the task's duration: the reactor reads it
    // only once the outcome crosses back.
    const Expected<std::int32_t> opened = backend_.Open(state.key, task.record->write);
    if (!opened) { return OpenOutcome{task.record, task.block, opened.Error()}; }
    state.fd = opened.Value();
    return OpenOutcome{task.record, task.block, Status::Ok()};
}

void PosixReactor::PollOpens()
{
    std::deque<OpenOutcome> outcomes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        outcomes.swap(openDone_);
    }
    for (const OpenOutcome& outcome : outcomes) {
        // An unsettled block keeps its record alive.
        if (outcome.status.Failure()) {
            SettleBlock(outcome.record, outcome.block, outcome.status);
            continue;
        }
        SubmitBlock(outcome.record, outcome.block);
    }
}

void PosixReactor::SubmitBlock(JobRecord* record, std::size_t block)
{
    BlockState& state = record->blocks[block];
    assert(state.pending == 0);             // a block enters submission drained
    const std::size_t firstId = ioNextId_;  // this block's ids run from here
    for (const IoChunk& chunk : record->chunks[block]) {
        Transfer::IoEngine::IoJob io;
        io.fileHandles.reserve(chunk.spans.size());
        io.offsets.reserve(chunk.spans.size());
        io.lengths.reserve(chunk.spans.size());
        io.addresses.reserve(chunk.spans.size());
        for (const IoSpan& span : chunk.spans) {
            io.fileHandles.push_back(state.fd);
            io.offsets.push_back(span.offset);
            io.lengths.push_back(span.length);
            io.addresses.push_back(span.address);
        }
        const std::size_t id = ioNextId_++;
        Status s = record->write ? io_->SubmitWriteV(id, io) : io_->SubmitReadV(id, io);
        if (s.Failure()) {
            // The engine is refusing work -- queue pressure, not a storage
            // verdict. The verdict being decided, the accepted run is
            // cancelled: the drain reports the refusal.
            if (state.fault.Success()) { state.fault = std::move(s); }
            for (auto accepted = firstId; accepted < id; ++accepted) { io_->Cancel(accepted); }
            break;
        }
        state.pending++;
        ioInFlight_.emplace(id, IoInFlight{record->jobId, block});
    }
    if (state.pending == 0) { SettleBlock(record, block, state.fault); }
}

void PosixReactor::PollIo()
{
    const auto finished = io_->GetFinished();
    if (!finished.HasValue()) { return; }
    for (const auto& entry : finished.Value()) {
        const auto it = ioInFlight_.find(entry.first);
        assert(it != ioInFlight_.end());  // the engine's id space is this reactor's own
        const IoInFlight inFlight = it->second;
        ioInFlight_.erase(it);
        const auto recordIt = records_.find(inFlight.jobId);
        assert(recordIt != records_.end());  // an unsettled block keeps its record alive
        JobRecord* const record = recordIt->second.get();
        BlockState& state = record->blocks[inFlight.block];
        assert(state.pending > 0);  // every in-flight id owes the block exactly one chunk
        state.pending--;
        if (entry.second.Failure() && state.fault.Success()) { state.fault = entry.second; }
        if (state.pending > 0) { continue; }
        SettleBlock(record, inFlight.block, state.fault);
    }
}

void PosixReactor::SettleBlock(JobRecord* record, std::size_t block, Status status)
{
    BlockState& state = record->blocks[block];
    if (state.settled) { return; }
    state.settled = true;
    assert(state.pending == 0);  // the fd is nobody's once the engine returned its chunks
    CloseBlock(state);
    if (status.Failure() && record->failure.Success()) { record->failure = std::move(status); }
    // The record itself is not erased here: the loops calling into this may
    // still hold its pointer -- the quiescent sweep takes it.
    if (--record->remaining == 0) {
        PosixMetrics::ReportJobOk(record->failure.Success() ? 1.0 : 0.0);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_.emplace_back(record->jobId, std::move(record->failure));
        }
        // The waiting callers wake to drain the report; the reactor's own
        // sleep rides the other condvar.
        doneCv_.notify_all();
    }
}

void PosixReactor::SweepRecords()
{
    for (auto it = records_.begin(); it != records_.end();) {
        it = it->second->remaining == 0 ? records_.erase(it) : std::next(it);
    }
}

std::vector<std::pair<std::size_t, Status>> PosixReactor::TakeDone()
{
    std::vector<std::pair<std::size_t, Status>> done;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        done.swap(done_);
    }
    return done;
}

void PosixReactor::Harvest(std::vector<std::pair<std::size_t, Status>> done)
{
    for (auto& entry : done) {
        const auto it = jobs_.find(entry.first);
        assert(it != jobs_.end());  // a shell lives from acceptance to consumption
        it->second.complete = true;
        it->second.status = std::move(entry.second);
    }
}

void PosixReactor::CloseBlock(BlockState& state)
{
    if (state.fd >= 0) {
        ::close(state.fd);
        state.fd = -1;
    }
}

std::vector<PosixReactor::IoChunk> PosixReactor::CutPayload(const BlockPayload& payload,
                                                            std::size_t chunkBytes)
{
    // A whole number of megabytes keeps every piece a multiple of the
    // direct-IO alignment O_DIRECT demands.
    const std::size_t budget = chunkBytes == 0 ? std::size_t(-1) : chunkBytes;
    std::vector<IoChunk> chunks;
    IoChunk current;
    std::size_t spent = 0;  // bytes the piece being filled already carries
    const auto flush = [&]() {
        if (!current.spans.empty()) {
            chunks.push_back(std::move(current));
            current = IoChunk{};
            spent = 0;
        }
    };
    for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
        std::byte* span = static_cast<std::byte*>(payload.pointers[k]);
        std::size_t length = payload.sizes[k];
        std::size_t offset = payload.offsets[k];
        while (length > 0) {
            const std::size_t take = std::min(length, budget - spent);
            current.spans.push_back(IoSpan{span, take, offset});
            span += take;
            offset += take;
            length -= take;
            spent += take;
            if (spent == budget) { flush(); }
        }
    }
    flush();  // the tail piece rides short
    return chunks;
}

}  // namespace UC::Store
