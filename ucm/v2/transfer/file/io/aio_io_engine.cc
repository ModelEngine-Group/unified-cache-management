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
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <linux/aio_abi.h>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <system_error>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include "fmt/format.h"
#include "io_engine.h"
#include "io_engine_registry.h"

namespace UC::Transfer {
namespace {

inline int32_t AioSetup(int32_t nEvents, aio_context_t* pCtx)
{
    return syscall(SYS_io_setup, nEvents, pCtx);
}

inline int32_t AioGetEvents(aio_context_t ctx, int64_t minNr, int64_t maxNr, io_event* events,
                            timespec* timeout)
{
    return syscall(SYS_io_getevents, ctx, minNr, maxNr, events, timeout);
}

inline int32_t AioSubmit(aio_context_t ctx, int64_t nr, iocb** ios)
{
    return syscall(SYS_io_submit, ctx, nr, ios);
}

inline int32_t AioDestroy(aio_context_t ctx) { return syscall(SYS_io_destroy, ctx); }

inline void AioPrepareRead(struct iocb* iocb, int32_t fd, void* buf, size_t count, size_t offset)
{
    memset(iocb, 0, sizeof(*iocb));
    iocb->aio_fildes = fd;
    iocb->aio_lio_opcode = 0; /* IO_CMD_PREAD */
    iocb->aio_reqprio = 0;
    iocb->aio_buf = reinterpret_cast<uintptr_t>(buf);
    iocb->aio_nbytes = count;
    iocb->aio_offset = offset;
}

inline void AioPrepareWrite(struct iocb* iocb, int32_t fd, void* buf, size_t count, size_t offset)
{
    memset(iocb, 0, sizeof(*iocb));
    iocb->aio_fildes = fd;
    iocb->aio_lio_opcode = 1; /* IO_CMD_PWRITE */
    iocb->aio_reqprio = 0;
    iocb->aio_buf = reinterpret_cast<uintptr_t>(buf);
    iocb->aio_nbytes = count;
    iocb->aio_offset = offset;
}

inline void AioSetEventFd(struct iocb* iocb, int32_t eventfd)
{
    iocb->aio_flags |= (1 << 0) /* IOCB_FLAG_RESFD */;
    iocb->aio_resfd = eventfd;
}

/**
 * @brief Kicks the completion loop by signaling the eventfd.
 *
 * An interrupted kick must be retried: losing it while nothing is in flight
 * would leave the completion loop blocked in epoll forever (no completion
 * and no submit would ever signal again).
 */
inline void AioKickEventFd(int32_t eventfd)
{
    uint64_t wake = 1;
    while (::write(eventfd, &wake, sizeof(wake)) < 0 && errno == EINTR) {}
}

/** Batch bound of the completion thread's reaping and topping-up syscalls. */
constexpr std::size_t kBatchSize = 64;

constexpr std::chrono::steady_clock::time_point kNoDeadline =
    std::chrono::steady_clock::time_point::max();

/** @brief epoll wait in ms until the deadline, rounded up; -1 without one. */
int32_t EpollTimeout(std::chrono::steady_clock::time_point deadline)
{
    if (deadline == kNoDeadline) { return -1; }
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now()) +
                      std::chrono::milliseconds(1);
    return static_cast<int32_t>(
        std::clamp<std::int64_t>(left.count(), 0, std::numeric_limits<int32_t>::max()));
}

/**
 * @brief IoEngine over one Linux asynchronous I/O context (io_setup /
 *        io_submit / io_getevents): a submitted job is split into
 *        per-segment pread/pwrite requests that the kernel executes
 *        concurrently, bounded by the context's ring capacity
 *        (InitParam::ioDepth, the maximum number of in-flight kernel
 *        requests). Excess segments wait in the engine's pending queue and
 *        enter the ring as completions free it, so Submit neither blocks
 *        nor fails on capacity.
 *
 * A single completion thread owns the context: every request carries
 * IOCB_FLAG_RESFD, so the kernel signals the engine's eventfd on each
 * completion; the thread blocks in epoll on that eventfd (submissions kick
 * the same eventfd, the nearest deadline bounds the wait), reaps
 * everything completed with io_getevents, and tops the ring up from the
 * pending queue.
 *
 * Segment errors (bad descriptor, I/O failure, short transfer) are not
 * diagnosed at submission: Submit* validates only the job shape and the
 * jobId lifecycle, and execution failures surface through the job's
 * completion event (GetFinished's and Wait's verdict; the first failure
 * detail is retained). The first failing segment cancels the job's queued
 * segments -- they never enter the kernel -- while its
 * in-flight requests cannot be cancelled and settle the job once they
 * complete.
 *
 * Deadlines: each job carries an effective timeout (IoJob::timeoutMs
 * falling back to InitParam::timeoutMs); the completion thread, GetFinished
 * and Wait fail jobs past their deadline with a Status::Timeout verdict
 * through the same path as Cancel.
 * A cancelled job's queued requests leave the pending queue without
 * entering the kernel; the in-flight ones cannot be stopped and hold
 * their ring slots until they complete, their late results dropped.
 * Buffers of cancelled or timed-out jobs must stay valid until process
 * exit.
 *
 * Job lifecycle: a successful submit enters jobId into the in-flight table,
 * and its completion is reported exactly once, via GetFinished or Wait;
 * consumption frees the id for reuse and removes the settled entry on the
 * spot, so no completion state outlives its report -- Wait-only callers
 * cannot accumulate settled entries. Completions are reported
 * first-settled-first. The entry's memory, though, stays pinned until its
 * last in-flight request is reaped: late completion events point into it.
 *
 * Thread contract: callers serialize the control plane (Setup / Submit* /
 * GetFinished / Wait); Cancel may be called from any thread. Job buffers
 * are kept alive until completion -- until process exit for cancelled or
 * timed-out jobs, whose in-flight kernel requests cannot be interrupted.
 * Setup is called at most once. The engine must be drained before
 * destruction; the destructor is a drain-and-join safety net regardless.
 */
class AioIoEngine : public IoEngine {
public:
    ~AioIoEngine() override;

    Status Setup(const InitParam& param) override;
    Status SubmitReadV(std::size_t jobId, const IoJob& job) override;
    Status SubmitWriteV(std::size_t jobId, const IoJob& job) override;
    Expected<std::vector<std::pair<std::size_t, Status>>> GetFinished() override;
    Status Wait(std::size_t jobId) override;
    void Cancel(std::size_t jobId) override;

private:
    /**
     * One queued kernel request; the iocb's aio_data points back here, so a
     * completion maps to its job. Segments are immutable once the job is
     * submitted (their addresses must stay stable while the request flies).
     */
    struct JobEntry;

    struct Segment {
        struct iocb iocb;
        JobEntry* job;
    };

    struct JobEntry {
        std::size_t jobId = 0;
        bool write = false;
        std::vector<Segment> segments; /* immutable once the job is submitted */
        std::size_t remaining = 0;     /* segments not finished yet */
        Status fault{Status::Ok()};    /* first failure's verdict; Ok == success once settled */
        bool settled = false;          /* completion published; flips exactly once */
        bool hasDeadline = false;
        std::uint64_t timeoutMs = 0; /* effective timeout, ms */
        std::chrono::steady_clock::time_point deadline{};
    };

    struct Task {
        std::shared_ptr<JobEntry> job;
        std::size_t segmentIndex;
    };

    /* control-plane helpers */
    Status Submit(std::size_t jobId, const IoJob& job, bool write);
    /** @brief Cancels entry if its deadline has passed. Caller holds mutex_. */
    bool CancelExpiredLocked(JobEntry* entry, std::size_t jobId,
                             std::chrono::steady_clock::time_point now);
    bool CancelLocked(JobEntry* entry, Status verdict);
    /** @return Ok, or the shape violation; a rejected jobId stays free. */
    static Status ValidateJobShape(std::size_t jobId, const IoJob& job);
    /** @brief Builds the job's table entry with its per-segment kernel requests. */
    std::shared_ptr<JobEntry> PrepareJobEntry(std::size_t jobId, const IoJob& job, bool write);
    /** @return Ok with both fds, or an error having rolled both back. */
    Status CreateCompletionChannel(int32_t* eventfd, int32_t* epollFd);

    /* completion-thread helpers */
    void CompletionLoop();
    void ReapCompletions(io_event* events, timespec* timeout);
    /** @brief Cancels the overdue jobs, notifying waiters.
     * @return The nearest pending deadline, or kNoDeadline when none carries one. */
    std::chrono::steady_clock::time_point ScanDeadlines();
    /** @return Empty on a full transfer; the failure detail otherwise. */
    static std::string DescribeResult(const io_event& event);
    void CompleteBatch(io_event* events, std::size_t count);
    /** @return True once stopping and fully drained: the completion loop exits. */
    bool TopUpRing(iocb** requests);
    void FailFrontSegment(int32_t reason);
    /** @brief Records entry's first failure and cancels its queued segments. Caller holds mutex_.
     */
    void FailJobLocked(JobEntry* entry, const std::string& error);
    /** @brief Counts one finished segment down, reporting the settled job. Caller holds mutex_. */
    bool SettleSegmentLocked(JobEntry* entry);

    void Stop();

    std::mutex mutex_;               /* guards every field below except worker_ */
    std::condition_variable cvDone_; /* wakes Wait() on settled jobs */
    std::deque<Task> pending_;       /* queued (unstarted) segments in submission order */
    /**
     * Settled-unconsumed {jobId, verdict} completions in settle order; one
     * element per jobs_ entry, so a jobId appears at most once here -- both
     * consumption paths remove their element.
     */
    std::deque<std::pair<std::size_t, Status>> doneOrder_;
    std::unordered_map<std::size_t, std::shared_ptr<JobEntry>> jobs_; /* in flight + settled */
    /* pins an entry while its requests are in the kernel: each completion
     * event hands one of these addresses back, even after consumption */
    std::unordered_map<Segment*, std::shared_ptr<JobEntry>> pinned_;
    std::thread worker_; /* the completion thread; not touched by anyone but Setup/Stop */
    aio_context_t ctx_ = 0;
    int32_t eventfd_ = -1;
    int32_t epollFd_ = -1;
    std::size_t ringCapacity_ = 0;      /* == InitParam::ioDepth; bounds inFlight_ */
    std::size_t inFlight_ = 0;          /* submitted and not yet reaped == ring occupancy */
    std::uint64_t engineTimeoutMs_ = 0; /* default for jobs without their own timeout */
    bool pendingDirty_ = false;         /* a cancelled job's queued tasks await the purge */
    bool stopping_ = false;
};

AioIoEngine::~AioIoEngine() { Stop(); }

Status AioIoEngine::Setup(const InitParam& param)
{
    if (param.ioDepth == 0) { return Status::InvalidParam("io depth must be greater than 0"); }
    if (param.ioDepth > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        return Status::InvalidParam("io depth must not exceed {}",
                                    std::numeric_limits<int32_t>::max());
    }
    aio_context_t ctx = 0;
    if (AioSetup(static_cast<int32_t>(param.ioDepth), &ctx) < 0) {
        return Status::OsApiError("io_setup(depth={}) failed: {}", param.ioDepth,
                                  std::strerror(errno));
    }
    int32_t eventfd = -1;
    int32_t epollFd = -1;
    const Status channel = CreateCompletionChannel(&eventfd, &epollFd);
    if (!channel.Success()) {
        AioDestroy(ctx);
        return channel;
    }
    /* members are published before the completion thread starts reading them */
    ctx_ = ctx;
    eventfd_ = eventfd;
    epollFd_ = epollFd;
    ringCapacity_ = param.ioDepth;
    engineTimeoutMs_ = param.timeoutMs;
    try {
        worker_ = std::thread([this] { CompletionLoop(); });
    } catch (const std::system_error& error) {
        ctx_ = 0;
        eventfd_ = -1;
        epollFd_ = -1;
        ringCapacity_ = 0;
        engineTimeoutMs_ = 0;
        AioDestroy(ctx);
        ::close(eventfd);
        ::close(epollFd);
        return Status::OsApiError("spawning io completion worker failed: {}", error.what());
    }
    return Status::Ok();
}

Status AioIoEngine::CreateCompletionChannel(int32_t* eventfd, int32_t* epollFd)
{
    *eventfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (*eventfd < 0) { return Status::OsApiError("eventfd() failed: {}", std::strerror(errno)); }
    *epollFd = ::epoll_create1(EPOLL_CLOEXEC);
    if (*epollFd < 0) {
        const int32_t reason = errno;
        ::close(*eventfd);
        return Status::OsApiError("epoll_create1() failed: {}", std::strerror(reason));
    }
    epoll_event event{};
    event.events = EPOLLIN;
    event.data.fd = *eventfd;
    if (::epoll_ctl(*epollFd, EPOLL_CTL_ADD, *eventfd, &event) < 0) {
        const int32_t reason = errno;
        ::close(*epollFd);
        ::close(*eventfd);
        return Status::OsApiError("epoll_ctl(add) failed: {}", std::strerror(reason));
    }
    return Status::Ok();
}

Status AioIoEngine::SubmitReadV(std::size_t jobId, const IoJob& job)
{
    return Submit(jobId, job, false);
}

Status AioIoEngine::SubmitWriteV(std::size_t jobId, const IoJob& job)
{
    return Submit(jobId, job, true);
}

Expected<std::vector<std::pair<std::size_t, Status>>> AioIoEngine::GetFinished()
{
    std::vector<std::pair<std::size_t, Status>> finished;
    bool woken = false;
    const auto now = std::chrono::steady_clock::now();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [id, entry] : jobs_) {
            woken = CancelExpiredLocked(entry.get(), id, now) || woken;
        }
        finished.reserve(doneOrder_.size());
        while (!doneOrder_.empty()) {
            finished.push_back(std::move(doneOrder_.front()));
            doneOrder_.pop_front();
            jobs_.erase(finished.back().first);
        }
    }
    if (woken) { cvDone_.notify_all(); }
    return finished;
}

Status AioIoEngine::Wait(std::size_t jobId)
{
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = jobs_.find(jobId);
    if (it == jobs_.end()) { return Status::InvalidParam("job {} is not in flight", jobId); }
    const std::shared_ptr<JobEntry> entry = it->second;
    /* the completion thread scans the table too; this waits for its own */
    while (!entry->settled) {
        if (!entry->hasDeadline) {
            cvDone_.wait(lock, [&entry] { return entry->settled; });
            continue;
        }
        cvDone_.wait_until(lock, entry->deadline, [&entry] { return entry->settled; });
        if (entry->settled) { break; }
        if (CancelExpiredLocked(entry.get(), jobId, std::chrono::steady_clock::now())) {
            cvDone_.notify_all();
        }
    }
    jobs_.erase(jobId);
    const auto completion = std::find_if(doneOrder_.begin(), doneOrder_.end(),
                                         [jobId](const std::pair<std::size_t, Status>& candidate) {
                                             return candidate.first == jobId;
                                         });
    if (completion != doneOrder_.end()) { doneOrder_.erase(completion); }
    return entry->fault;
}

void AioIoEngine::Cancel(std::size_t jobId)
{
    bool woken = false;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = jobs_.find(jobId);
        if (it == jobs_.end() || it->second->settled) { return; }
        woken = CancelLocked(it->second.get(), Status::OsApiError("job {} cancelled", jobId));
    }
    if (woken) { cvDone_.notify_all(); }
}

bool AioIoEngine::CancelExpiredLocked(JobEntry* entry, std::size_t jobId,
                                      std::chrono::steady_clock::time_point now)
{
    if (entry->settled || !entry->hasDeadline || now < entry->deadline) { return false; }
    return CancelLocked(entry,
                        Status::Timeout("job {} timed out after {} ms", jobId, entry->timeoutMs));
}

Status AioIoEngine::Submit(std::size_t jobId, const IoJob& job, bool write)
{
    const Status valid = ValidateJobShape(jobId, job);
    if (!valid.Success()) { return valid; }

    const std::shared_ptr<JobEntry> entry = PrepareJobEntry(jobId, job, write);

    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (jobs_.find(jobId) != jobs_.end()) {
            return Status::DuplicateKey("job {} is already in flight", jobId);
        }
        jobs_.emplace(jobId, entry);
        std::size_t queued = 0;
        try {
            for (; queued < entry->segments.size(); ++queued) {
                pending_.push_back(Task{entry, queued});
            }
        } catch (const std::bad_alloc&) {
            /**
             * A segment task left unqueued would keep the job unsettled forever
             * (and its id permanently taken), so undo the partial registration.
             * */
            for (std::size_t i = 0; i < queued; ++i) { pending_.pop_back(); }
            jobs_.erase(jobId);
            return Status::OutOfMemory("enqueueing segment tasks of job {} failed", jobId);
        }
    }
    AioKickEventFd(eventfd_); /* kick the completion loop */
    return Status::Ok();
}

Status AioIoEngine::ValidateJobShape(std::size_t jobId, const IoJob& job)
{
    const std::size_t segmentCount = job.fileHandles.size();
    if (segmentCount == 0 || job.offsets.size() != segmentCount ||
        job.lengths.size() != segmentCount || job.addresses.size() != segmentCount) {
        return Status::InvalidParam(
            "job {} column vectors must be non-empty and of equal length ({} segments)", jobId,
            segmentCount);
    }
    for (std::size_t i = 0; i < segmentCount; ++i) {
        if (job.addresses[i] == nullptr) {
            return Status::InvalidParam("job {} segment {} has a null address", jobId, i);
        }
        if (job.lengths[i] == 0) {
            return Status::InvalidParam("job {} segment {} has zero length", jobId, i);
        }
    }
    return Status::Ok();
}

std::shared_ptr<AioIoEngine::JobEntry> AioIoEngine::PrepareJobEntry(std::size_t jobId,
                                                                    const IoJob& job, bool write)
{
    auto entry = std::make_shared<JobEntry>();
    entry->jobId = jobId;
    entry->write = write;
    entry->remaining = job.fileHandles.size();
    entry->timeoutMs = job.timeoutMs != 0 ? job.timeoutMs : engineTimeoutMs_;
    entry->hasDeadline = entry->timeoutMs != 0 && entry->timeoutMs != UINT64_MAX;
    if (entry->hasDeadline) {
        entry->deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(entry->timeoutMs);
    }
    entry->segments.resize(job.fileHandles.size());
    for (std::size_t i = 0; i < entry->segments.size(); ++i) {
        Segment& segment = entry->segments[i];
        segment.job = entry.get();
        if (write) {
            AioPrepareWrite(&segment.iocb, job.fileHandles[i], job.addresses[i], job.lengths[i],
                            job.offsets[i]);
        } else {
            AioPrepareRead(&segment.iocb, job.fileHandles[i], job.addresses[i], job.lengths[i],
                           job.offsets[i]);
        }
        AioSetEventFd(&segment.iocb, eventfd_);
        segment.iocb.aio_data = reinterpret_cast<uintptr_t>(&segment);
    }
    return entry;
}

bool AioIoEngine::CancelLocked(JobEntry* entry, Status verdict)
{
    if (entry->settled) { return false; }
    entry->settled = true;
    if (entry->fault.Success()) { entry->fault = std::move(verdict); }
    /* in-flight requests cannot be stopped; queued ones leave with the next top-up */
    pendingDirty_ = true;
    doneOrder_.emplace_back(entry->jobId, entry->fault);
    return true;
}

std::chrono::steady_clock::time_point AioIoEngine::ScanDeadlines()
{
    auto nearest = kNoDeadline;
    bool woken = false;
    const auto now = std::chrono::steady_clock::now();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [id, entry] : jobs_) {
            if (entry->settled || !entry->hasDeadline) { continue; }
            if (now < entry->deadline) {
                nearest = std::min(nearest, entry->deadline);
                continue;
            }
            woken = CancelExpiredLocked(entry.get(), id, now) || woken;
        }
    }
    if (woken) { cvDone_.notify_all(); }
    return nearest;
}

void AioIoEngine::CompletionLoop()
{
    struct io_event events[kBatchSize];
    struct iocb* requests[kBatchSize];
    timespec zeroTimeout{0, 0};
    auto nearest = kNoDeadline;

    for (;;) {
        /* block until a completion, a submit kick, the nearest deadline, or
         * the stop wakes the eventfd */
        epoll_event wake{};
        int32_t woken = 0;
        do {
            woken = ::epoll_wait(epollFd_, &wake, 1, EpollTimeout(nearest));
        } while (woken < 0 && errno == EINTR);
        if (woken < 0) { return; } /* the epoll fd is gone: destruction in progress */
        uint64_t signals = 0;
        /* clears the counter; EINTR must be retried or the wake is lost */
        while (::read(eventfd_, &signals, sizeof(signals)) < 0 && errno == EINTR) {}

        ReapCompletions(events, &zeroTimeout);
        nearest = ScanDeadlines();
        if (TopUpRing(requests)) { return; } /* stopping and fully drained */
    }
}

void AioIoEngine::ReapCompletions(io_event* events, timespec* timeout)
{
    for (;;) {
        const int32_t reaped =
            AioGetEvents(ctx_, 0, static_cast<int64_t>(kBatchSize), events, timeout);
        if (reaped < 0) {
            if (errno == EINTR) { continue; }
            break; /* reap errors are impossible with a valid context */
        }
        if (reaped == 0) { break; }
        CompleteBatch(events, static_cast<std::size_t>(reaped));
    }
}

std::string AioIoEngine::DescribeResult(const io_event& event)
{
    Segment* const segment = reinterpret_cast<Segment*>(event.data);
    const long moved = static_cast<long>(event.res);
    const long wanted = static_cast<long>(segment->iocb.aio_nbytes);
    if (moved == wanted) { return {}; }
    if (moved < 0) {
        return fmt::format("{}(fd={}, offset={}, length={}) failed: {}",
                           segment->job->write ? "pwrite" : "pread",
                           static_cast<int32_t>(segment->iocb.aio_fildes), segment->iocb.aio_offset,
                           segment->iocb.aio_nbytes, std::strerror(-moved));
    }
    return fmt::format("{}(fd={}, offset={}, length={}) stopped after {} bytes at end of file",
                       segment->job->write ? "pwrite" : "pread",
                       static_cast<int32_t>(segment->iocb.aio_fildes), segment->iocb.aio_offset,
                       segment->iocb.aio_nbytes, moved);
}

void AioIoEngine::CompleteBatch(io_event* events, std::size_t count)
{
    std::array<std::string, kBatchSize> failures;
    for (std::size_t i = 0; i < count; ++i) { failures[i] = DescribeResult(events[i]); }

    bool reported = false;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t i = 0; i < count; ++i) {
            Segment* const segment = reinterpret_cast<Segment*>(events[i].data);
            --inFlight_; /* counts abandoned requests too: they hold ring slots */
            if (!failures[i].empty()) { FailJobLocked(segment->job, failures[i]); }
            reported = SettleSegmentLocked(segment->job) || reported;
            pinned_.erase(segment); /* unpin last: the pin may be the entry's only owner */
        }
    }
    if (reported) { cvDone_.notify_all(); }
}

bool AioIoEngine::TopUpRing(iocb** requests)
{
    for (;;) {
        std::size_t batch = 0;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            /* the purge precedes the drained verdict -- the pass consuming
             * the stop kick must not sleep on a queue it just emptied */
            if (pendingDirty_) {
                pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                              [](const Task& task) { return task.job->settled; }),
                               pending_.end());
                pendingDirty_ = false;
            }
            if (stopping_ && pending_.empty()) { return true; } /* stopping and fully drained */
            batch = std::min(std::min(pending_.size(), ringCapacity_ - inFlight_), kBatchSize);
            if (batch == 0) { break; } /* ring full: the next completion re-kicks */
            for (std::size_t i = 0; i < batch; ++i) {
                requests[i] = &pending_[i].job->segments[pending_[i].segmentIndex].iocb;
            }
        }
        const int32_t submitted = AioSubmit(ctx_, static_cast<int64_t>(batch), requests);
        if (submitted >= 0) {
            if (submitted == 0) { break; }
            const std::lock_guard<std::mutex> lock(mutex_);
            /* pins first: the erase below may drop the entry's last reference */
            for (auto i = 0; i < submitted; ++i) {
                pinned_.try_emplace(&pending_[i].job->segments[pending_[i].segmentIndex],
                                    pending_[i].job);
            }
            inFlight_ += static_cast<std::size_t>(submitted);
            pending_.erase(pending_.begin(),
                           pending_.begin() + static_cast<std::ptrdiff_t>(submitted));
            continue;
        }
        const int32_t reason = errno;
        /**
         * Interrupted before submitting anything: retry in place instead of
         * waiting for a wake -- with nothing in flight no completion ever
         * signals, so the loop (and Wait) would block forever.
         * */
        if (reason == EINTR) { continue; }
        if (reason == EAGAIN) { break; } /* ring full: the next completion re-kicks */
        /**
         * Linux io_submit validates the first unsubmitted iocb synchronously
         * and fails on per-segment errors such as EBADF, EINVAL (e.g. O_DIRECT
         * misalignment), or EFAULT. Fail only the front segment's job so
         * unrelated queued jobs behind it still run.
         * */
        FailFrontSegment(reason);
        continue;
    }
    return false;
}

void AioIoEngine::FailFrontSegment(int32_t reason)
{
    bool reported = false;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (pending_.empty()) { return; }
        const Task failed = std::move(pending_.front());
        pending_.pop_front();
        JobEntry* const entry = failed.job.get();
        const Segment& seg = entry->segments[failed.segmentIndex];
        const std::string error = fmt::format(
            "{}(fd={}, offset={}, length={}) failed: {}", entry->write ? "pwrite" : "pread",
            static_cast<int32_t>(seg.iocb.aio_fildes), seg.iocb.aio_offset, seg.iocb.aio_nbytes,
            std::strerror(reason));
        FailJobLocked(entry, error);
        reported = SettleSegmentLocked(entry);
    }
    if (reported) { cvDone_.notify_all(); }
}

void AioIoEngine::FailJobLocked(JobEntry* entry, const std::string& error)
{
    if (entry->fault.Failure()) { return; }
    entry->fault = Status::OsApiError("{}", error);
    /**
     * First failure cancels the job's queued (unstarted) segments: each
     * cancelled segment settles one remaining unit here, so the countdown
     * reaches zero exactly when the last in-flight request (kernel I/O
     * cannot be interrupted) finishes. Popped tasks are never cancelled.
     * */
    const auto newEnd =
        std::remove_if(pending_.begin(), pending_.end(),
                       [entry](const Task& candidate) { return candidate.job.get() == entry; });
    entry->remaining -= static_cast<std::size_t>(std::distance(newEnd, pending_.end()));
    pending_.erase(newEnd, pending_.end());
}

bool AioIoEngine::SettleSegmentLocked(JobEntry* entry)
{
    if (entry->settled) { return false; } /* abandoned: late results are dropped */
    if (--entry->remaining != 0) { return false; }
    entry->settled = true;
    doneOrder_.emplace_back(entry->jobId, entry->fault);
    return true;
}

void AioIoEngine::Stop()
{
    if (worker_.joinable()) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        AioKickEventFd(eventfd_);
        worker_.join();
    }
    if (ctx_ != 0) { AioDestroy(ctx_); } /* cancels whatever is still in flight */
    if (eventfd_ >= 0) { ::close(eventfd_); }
    if (epollFd_ >= 0) { ::close(epollFd_); }
}

UC_TRANSFER_REGISTER_IO_ENGINE(AioIoEngine, IoEngineKind::Aio);

}  // namespace
}  // namespace UC::Transfer
