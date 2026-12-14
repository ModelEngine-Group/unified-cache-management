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
#include "cache_worker.h"
#include <cassert>
#include <system_error>
#include <unordered_set>
#include "cache_metrics.h"

namespace UC::Store {
namespace {

std::size_t RotationOffset(std::size_t n, std::size_t nWorker, std::size_t workerIndex) noexcept
{
    if (nWorker <= 1 || n <= 1) { return 0; }
    return (workerIndex % nWorker) * n / nWorker;
}

void ReportAcquisition(bool prefetch, std::size_t owner, std::size_t waiter, std::size_t reader)
{
    if (prefetch) {
        CacheMetrics::ReportPrefetchBlocksOwner(owner);
        CacheMetrics::ReportPrefetchBlocksWaiter(waiter);
        CacheMetrics::ReportPrefetchBlocksReader(reader);
    } else {
        CacheMetrics::ReportLoadBlocksOwner(owner);
        CacheMetrics::ReportLoadBlocksWaiter(waiter);
        CacheMetrics::ReportLoadBlocksReader(reader);
    }
}

}  // namespace

CacheWorker::CacheWorker(CacheBuffer&& buffer, CacheConfig cfg) noexcept
    : cfg_{std::move(cfg)}, buffer_{std::move(buffer)}
{
}

CacheWorker::~CacheWorker()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    doneCv_.notify_all();
    if (reactor_.joinable()) { reactor_.join(); }
    assert(dumpJobs_.empty() && loadJobs_.empty() && records_.empty());
    assert(lowerInFlight_.empty() && relayInFlight_.empty() && done_.empty());
}

Status CacheWorker::Setup(std::unique_ptr<Transfer::DmaEngine> dumpEngine,
                          RelayEngineFactory relayFactory, void* hostBase,
                          std::size_t hostLength)
{
    // The same param on both engines, each scoped to its own half:
    // neither ever sees the other's in-flight ids.
    Transfer::DmaEngine::InitParam dumpParam{};
    dumpParam.deviceId = cfg_.deviceId;
    dumpParam.maxLength = cfg_.blockSize;
    dumpParam.hostBase = hostBase;
    dumpParam.hostLength = hostLength;
    dumpParam.nStream = cfg_.nDmaStream;
    dumpParam.scope = Transfer::DmaEngine::Scope::D2H;
    Transfer::DmaEngine::InitParam relayParam = dumpParam;
    relayParam.scope = Transfer::DmaEngine::Scope::H2D;
    if (Status st = dumpEngine->Setup(dumpParam); st.Failure()) { return st; }

    // Create, set up, and destroy the relay engine on the reactor thread so its
    // device, context, streams, and events stay single-threaded end to end.
    std::promise<Status> started;
    std::future<Status> ready = started.get_future();
    try {
        reactor_ = std::thread(&CacheWorker::ReactorLoop, this, std::move(relayFactory), relayParam,
                               std::move(started));
    } catch (const std::system_error& error) {
        return Status::OsApiError("cache worker: spawning the load reactor failed: {}",
                                  error.what());
    }
    if (Status st = ready.get(); st.Failure()) {
        reactor_.join();
        return st;
    }
    dumpEngine_ = std::move(dumpEngine);
    return Status::Ok();
}

Status CacheWorker::ValidateKeys(const std::vector<BlockId>& blockIds) const
{
    if (blockIds.size() < 2) { return Status::Ok(); }
    std::unordered_set<BlockId> seen;
    seen.reserve(blockIds.size());
    for (const BlockId& key : blockIds) {
        if (!seen.insert(key).second) {
            return Status::InvalidParam("cache worker: a block appears twice in one job");
        }
    }
    return Status::Ok();
}

Status CacheWorker::Validate(const JobDescriptor& job) const
{
    if (job.payloads.size() != job.blockIds.size()) {
        return Status::InvalidParam("cache worker: {} payloads for {} blocks", job.payloads.size(),
                                    job.blockIds.size());
    }
    if (Status st = ValidateKeys(job.blockIds); st.Failure()) { return st; }
    for (const BlockPayload& payload : job.payloads) {
        const std::size_t n = payload.pointers.size();
        if (n == 0 || payload.sizes.size() != n || payload.offsets.size() != n) {
            return Status::InvalidParam(
                "cache worker: a payload's pointers, sizes and offsets must be non-empty and of "
                "equal length");
        }
        // Each segment must fit its block -- a longer one breaks the
        // maxLength declared to the engine, one past the end writes into
        // the neighbouring slot; the layout inside is the caller's own.
        for (std::size_t k = 0; k < n; ++k) {
            if (payload.sizes[k] > cfg_.blockSize ||
                payload.offsets[k] > cfg_.blockSize - payload.sizes[k]) {
                return Status::InvalidParam("cache worker: a payload segment overflows its block");
            }
        }
    }
    return Status::Ok();
}

Status CacheWorker::Dump(std::size_t jobId, JobDescriptor job)
{
    if (Status st = Validate(job); st.Failure()) { return st; }
    if (dumpJobs_.count(jobId) != 0 || loadJobs_.count(jobId) != 0) {
        return Status::DuplicateKey("cache worker: job {} is already in flight", jobId);
    }

    std::vector<CacheBuffer::DumpHandle> handles;
    handles.reserve(job.blockIds.size());
    for (const BlockId& key : job.blockIds) {
        auto acquired = buffer_.AcquireDump(key);
        if (!acquired) {
            // A rejected job leaves nothing for the window to clean up.
            return Status::InvalidParam("cache worker: a block is not inside a write window");
        }
        handles.push_back(std::move(acquired.Value()));
    }
    if (handles.empty()) {
        // The empty job never touches the engine.
        dumpJobs_.emplace(jobId, DumpJob{});
        return Status::Ok();
    }

    // One submission carries the whole job: the write is all-or-nothing
    // at the job level anyway -- a failed window is concluded false for
    // every block of the job.
    Transfer::DmaEngine::DmaJob dma;
    dma.prerequisite = job.prerequisiteHandle;
    std::size_t segments = 0;
    for (const BlockPayload& payload : job.payloads) { segments += payload.pointers.size(); }
    dma.sources.reserve(segments);
    dma.destinations.reserve(segments);
    dma.sizes.reserve(segments);
    dma.nSegmentPerGroup.reserve(job.blockIds.size());
    for (std::size_t i = 0; i < job.blockIds.size(); ++i) {
        const BlockPayload& payload = job.payloads[i];
        std::uint8_t* const slot = static_cast<std::uint8_t*>(handles[i].Data());
        for (std::size_t k = 0; k < payload.pointers.size(); ++k) {
            dma.sources.push_back(payload.pointers[k]);
            dma.destinations.push_back(slot + payload.offsets[k]);
            dma.sizes.push_back(payload.sizes[k]);
        }
        dma.nSegmentPerGroup.push_back(payload.pointers.size());
    }
    if (Status st = dumpEngine_->SubmitD2HBatch(jobId, dma); st.Failure()) { return st; }
    dumpJobs_.emplace(jobId, DumpJob{std::move(handles)});
    return Status::Ok();
}

Expected<CacheWorker::Acquisition> CacheWorker::AcquireReads(JobDescriptor&& job)
{
    const std::size_t n = job.blockIds.size();
    const bool staging = job.payloads.empty();
    Acquisition acq;
    acq.blocks.reserve(n);
    const std::size_t offset = RotationOffset(n, cfg_.nWorker, cfg_.workerIndex);
    for (std::size_t step = 0; step < n; ++step) {
        const std::size_t i = (offset + step) % n;
        auto acquired = buffer_.AcquireLoad(job.blockIds[i]);
        if (!acquired) {
            // The fills claimed so far are abandoned -- their slots'
            // waiters must see the abandonment.
            for (LoadBlock& block : acq.blocks) {
                if (block.cls == LoadBlock::Class::Owner) { block.handle.MarkFailed(); }
            }
            return Status::InvalidParam("cache worker: a block is not inside a read window");
        }
        CacheBuffer::LoadHandle handle = std::move(acquired.Value());
        const LoadBlock::Class cls =
            handle.Owner()
                ? LoadBlock::Class::Owner
                : (handle.GetState() == CacheBuffer::HandleState::Ready ? LoadBlock::Class::Reader
                                                                        : LoadBlock::Class::Waiter);
        if (cls == LoadBlock::Class::Owner) { ++acq.owner; }
        if (cls == LoadBlock::Class::Waiter) { ++acq.waiter; }
        if (cls == LoadBlock::Class::Reader) { ++acq.reader; }
        LoadBlock block{std::move(handle), job.blockIds[i], BlockPayload{}, cls};
        if (!staging) { block.delivery = std::move(job.payloads[i]); }
        acq.blocks.push_back(std::move(block));
    }
    return acq;
}

Status CacheWorker::Load(std::size_t jobId, JobDescriptor job)
{
    if (Status st = Validate(job); st.Failure()) { return st; }
    if (loadJobs_.count(jobId) != 0 || dumpJobs_.count(jobId) != 0) {
        return Status::DuplicateKey("cache worker: job {} is already in flight", jobId);
    }

    auto acquired = AcquireReads(std::move(job));
    if (!acquired) { return acquired.Error(); }
    Acquisition acq = std::move(acquired.Value());
    if (acq.owner > 0 && cfg_.lowerStore == nullptr) {
        for (LoadBlock& block : acq.blocks) {
            if (block.cls == LoadBlock::Class::Owner) { block.handle.MarkFailed(); }
        }
        return Status::Unsupported("cache worker: an owned fill needs the store below");
    }
    if (acq.blocks.empty()) {
        // The empty job never leaves this thread.
        loadJobs_.emplace(jobId, LoadShell{true, Status::Ok()});
        return Status::Ok();
    }

    ReportAcquisition(false, acq.owner, acq.waiter, acq.reader);

    auto record = std::make_unique<LoadRecord>();
    record->jobId = jobId;
    record->description = std::move(job.description);
    record->prerequisite = job.prerequisiteHandle;
    record->blocks = std::move(acq.blocks);
    record->remaining = record->blocks.size();
    loadJobs_.emplace(jobId, LoadShell{});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        submit_.push_back(std::move(record));
    }
    cv_.notify_one();  // the reactor alone sleeps on this condvar
    return Status::Ok();
}

Status CacheWorker::Prefetch(std::size_t jobId, std::vector<BlockId> blockIds)
{
    if (Status st = ValidateKeys(blockIds); st.Failure()) { return st; }
    if (loadJobs_.count(jobId) != 0 || dumpJobs_.count(jobId) != 0) {
        return Status::DuplicateKey("cache worker: job {} is already in flight", jobId);
    }

    JobDescriptor view;
    view.blockIds = std::move(blockIds);
    auto acquired = AcquireReads(std::move(view));
    if (!acquired) { return acquired.Error(); }
    Acquisition acq = std::move(acquired.Value());

    // The legs this worker does not own carry no work: the owning
    // window's fill lands in the reserved slot on its own.
    std::vector<LoadBlock> owned;
    owned.reserve(acq.blocks.size());
    for (LoadBlock& block : acq.blocks) {
        if (block.cls == LoadBlock::Class::Owner) { owned.push_back(std::move(block)); }
    }
    if (owned.empty()) {
        // The job with nothing to fetch never leaves this thread.
        loadJobs_.emplace(jobId, LoadShell{true, Status::Ok()});
        return Status::Ok();
    }
    if (cfg_.lowerStore == nullptr) {
        for (LoadBlock& block : owned) { block.handle.MarkFailed(); }
        return Status::Unsupported("cache worker: an owned fill needs the store below");
    }

    ReportAcquisition(true, acq.owner, acq.waiter, acq.reader);

    auto record = std::make_unique<LoadRecord>();
    record->jobId = jobId;
    record->blocks = std::move(owned);
    record->remaining = record->blocks.size();
    loadJobs_.emplace(jobId, LoadShell{});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        submit_.push_back(std::move(record));
    }
    cv_.notify_one();  // the reactor alone sleeps on this condvar
    return Status::Ok();
}

Status CacheWorker::Offload(std::size_t jobId, std::vector<BlockId> blockIds)
{
    if (Status st = ValidateKeys(blockIds); st.Failure()) { return st; }
    if (loadJobs_.count(jobId) != 0 || dumpJobs_.count(jobId) != 0) {
        return Status::DuplicateKey("cache worker: job {} is already in flight", jobId);
    }

    JobDescriptor view;
    view.blockIds = std::move(blockIds);
    auto acquired = AcquireReads(std::move(view));
    if (!acquired) { return acquired.Error(); }
    Acquisition acq = std::move(acquired.Value());
    if (acq.owner != 0 || acq.waiter != 0) {
        // Only a published block has whole content to drain; the claims
        // go back abandoned.
        for (LoadBlock& block : acq.blocks) {
            if (block.cls == LoadBlock::Class::Owner) { block.handle.MarkFailed(); }
        }
        return Status::InvalidParam("cache worker: an offload block is not published");
    }
    if (acq.blocks.empty()) {
        // The job with nothing to drain never leaves this thread.
        loadJobs_.emplace(jobId, LoadShell{true, Status::Ok()});
        return Status::Ok();
    }
    if (cfg_.lowerStore == nullptr) {
        return Status::Unsupported("cache worker: a drain needs the store below");
    }

    // One drainer per block across every worker.
    std::vector<LoadBlock> drains;
    drains.reserve(acq.blocks.size());
    for (LoadBlock& block : acq.blocks) {
        if (buffer_.ClaimDrain(block.key)) { drains.push_back(std::move(block)); }
    }
    if (drains.empty()) {
        loadJobs_.emplace(jobId, LoadShell{true, Status::Ok()});
        return Status::Ok();
    }

    CacheMetrics::ReportOffloadBlocks(drains.size());

    auto record = std::make_unique<LoadRecord>();
    record->jobId = jobId;
    for (LoadBlock& block : drains) { block.cls = LoadBlock::Class::Offloader; }
    record->blocks = std::move(drains);
    record->remaining = record->blocks.size();
    loadJobs_.emplace(jobId, LoadShell{});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        submit_.push_back(std::move(record));
    }
    cv_.notify_one();  // the reactor alone sleeps on this condvar
    return Status::Ok();
}

std::vector<std::pair<std::size_t, bool>> CacheWorker::GetFinished()
{
    HarvestLoads(TakeDone());
    std::vector<std::pair<std::size_t, bool>> finished;
    for (auto it = loadJobs_.begin(); it != loadJobs_.end();) {
        if (it->second.complete) {
            finished.emplace_back(it->first, it->second.status.Success());
            it = loadJobs_.erase(it);
        } else {
            ++it;
        }
    }
    auto reported = dumpEngine_->GetFinished();
    if (reported.HasValue()) {
        for (const auto& entry : reported.Value()) {
            const auto it = dumpJobs_.find(entry.first);
            assert(it != dumpJobs_.end());  // the dump engine's ids are this worker's own
            // Only the success leg concludes: the failure leg's slots are
            // released by the metadata plane's false conclusion.
            if (entry.second) {
                for (CacheBuffer::DumpHandle& handle : it->second.handles) { handle.Conclude(); }
            }
            finished.push_back(entry);
            dumpJobs_.erase(it);
        }
    }
    // The empty jobs never touched the engine; they surface here.
    for (auto it = dumpJobs_.begin(); it != dumpJobs_.end();) {
        if (it->second.handles.empty()) {
            finished.emplace_back(it->first, true);
            it = dumpJobs_.erase(it);
        } else {
            ++it;
        }
    }
    return finished;
}

Status CacheWorker::Wait(std::size_t jobId)
{
    const auto loadIt = loadJobs_.find(jobId);
    if (loadIt != loadJobs_.end()) {
        // The drain takes every pending report: other jobs' completions
        // land in their shells as it passes by.
        while (!loadIt->second.complete) {
            std::unique_lock<std::mutex> lock(mutex_);
            doneCv_.wait(lock, [&] { return !done_.empty() || stop_; });
            lock.unlock();
            HarvestLoads(TakeDone());
        }
        const Status status = std::move(loadIt->second.status);
        loadJobs_.erase(loadIt);
        return status;
    }
    const auto it = dumpJobs_.find(jobId);
    if (it == dumpJobs_.end()) {
        return Status::InvalidParam("cache worker: job {} is not in flight", jobId);
    }
    if (it->second.handles.empty()) {
        dumpJobs_.erase(it);
        return Status::Ok();
    }
    const Status st = dumpEngine_->Wait(jobId);
    if (st.Success()) {
        for (CacheBuffer::DumpHandle& handle : it->second.handles) { handle.Conclude(); }
    }
    dumpJobs_.erase(it);
    return st;
}

void CacheWorker::ReactorLoop(RelayEngineFactory relayFactory,
                              Transfer::DmaEngine::InitParam relayParam,
                              std::promise<Status> started)
{
    auto created = relayFactory();
    if (!created) {
        started.set_value(created.Error());
        return;
    }
    std::unique_ptr<Transfer::DmaEngine> relayEngine = std::move(created.Value());
    if (const Status st = relayEngine->Setup(relayParam); st.Failure()) {
        started.set_value(st);
        return;
    }
    started.set_value(Status::Ok());
    for (;;) {
        DrainSubmits(*relayEngine);
        if (!lowerInFlight_.empty()) { PollLower(*relayEngine); }
        if (!relayInFlight_.empty()) { PollRelay(*relayEngine); }
        const bool waiters = PollWaiters(*relayEngine);
        SweepRecords();
        // A completion is picked up on the next pass, not on a clock tick.
        if (!lowerInFlight_.empty() || !relayInFlight_.empty() || waiters) {
            std::this_thread::yield();
            continue;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !submit_.empty(); });
        if (stop_ && submit_.empty()) { break; }
    }
}

void CacheWorker::DrainSubmits(Transfer::DmaEngine& relayEngine)
{
    std::deque<std::unique_ptr<LoadRecord>> incoming;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        incoming.swap(submit_);
    }
    for (std::unique_ptr<LoadRecord>& record : incoming) {
        StartJob(std::move(record), relayEngine);
    }
}

void CacheWorker::StartJob(std::unique_ptr<LoadRecord> job, Transfer::DmaEngine& relayEngine)
{
    const std::size_t jobId = job->jobId;
    LoadRecord* const record = job.get();
    records_.emplace(jobId, std::move(job));
    std::vector<std::size_t> owned;
    std::vector<std::size_t> drains;
    for (std::size_t i = 0; i < record->blocks.size(); ++i) {
        switch (record->blocks[i].cls) {
            case LoadBlock::Class::Reader: {
                Relay(record, i, relayEngine);
                break;
            }
            case LoadBlock::Class::Owner: {
                owned.push_back(i);
                break;
            }
            case LoadBlock::Class::Waiter: {
                ++record->waiters;
                break;
            }
            case LoadBlock::Class::Offloader: {
                drains.push_back(i);
                break;
            }
        }
    }
    for (std::size_t begin = 0; begin < owned.size(); begin += cfg_.tierBatchSize) {
        std::size_t end = begin + cfg_.tierBatchSize;
        if (end > owned.size()) { end = owned.size(); }
        SubmitLowerBatch(record, owned, begin, end);
    }
    for (std::size_t begin = 0; begin < drains.size(); begin += cfg_.tierBatchSize) {
        std::size_t end = begin + cfg_.tierBatchSize;
        if (end > drains.size()) { end = drains.size(); }
        SubmitDumpBatch(record, drains, begin, end);
    }
}

void CacheWorker::SubmitLowerBatch(LoadRecord* record, const std::vector<std::size_t>& owned,
                                   std::size_t begin, std::size_t end)
{
    Store* const lower = cfg_.lowerStore;
    // The batch's destinations are the slots themselves, each pinned by
    // its block's read window.
    JobDescriptor view;
    view.description = record->description;
    for (std::size_t i = begin; i < end; ++i) {
        const std::size_t blockIdx = owned[i];
        const LoadBlock& block = record->blocks[blockIdx];
        std::uint8_t* const slot = static_cast<std::uint8_t*>(block.handle.Data());
        view.blockIds.push_back(block.key);
        view.payloads.push_back(BlockPayload{{slot}, {cfg_.blockSize}, {0}});
    }
    const std::size_t lowerId = lowerNextId_++;
    if (Status st = lower->Load(lowerId, std::move(view)); st.Failure()) {
        // The submission was refused: the fill is abandoned and the job's
        // report carries the refusal.
        for (std::size_t i = begin; i < end; ++i) {
            record->blocks[owned[i]].handle.MarkFailed();
            Settle(record, owned[i], false, "lower submission", st.ToString());
        }
        return;
    }
    lowerInFlight_.emplace(
        lowerId, LowerRecord{record->jobId,
                             std::vector<std::size_t>(owned.begin() + begin, owned.begin() + end)});
}

void CacheWorker::SubmitDumpBatch(LoadRecord* record, const std::vector<std::size_t>& drains,
                                  std::size_t begin, std::size_t end)
{
    Store* const lower = cfg_.lowerStore;
    // The batch's sources are the slots themselves, each pinned by its
    // block's demotion window.
    JobDescriptor view;
    view.description = record->description;
    for (std::size_t i = begin; i < end; ++i) {
        const std::size_t blockIdx = drains[i];
        const LoadBlock& block = record->blocks[blockIdx];
        std::uint8_t* const slot = static_cast<std::uint8_t*>(block.handle.Data());
        view.blockIds.push_back(block.key);
        view.payloads.push_back(BlockPayload{{slot}, {cfg_.blockSize}, {0}});
    }
    const std::size_t lowerId = lowerNextId_++;
    if (Status st = lower->Dump(lowerId, std::move(view)); st.Failure()) {
        // The submission was refused: the job's report carries the
        // refusal.
        for (std::size_t i = begin; i < end; ++i) {
            Settle(record, drains[i], false, "lower submission", st.ToString());
        }
        return;
    }
    lowerInFlight_.emplace(
        lowerId, LowerRecord{record->jobId, std::vector<std::size_t>(drains.begin() + begin,
                                                                     drains.begin() + end)});
}

void CacheWorker::Relay(LoadRecord* record, std::size_t blockIdx, Transfer::DmaEngine& relayEngine)
{
    const LoadBlock& block = record->blocks[blockIdx];
    if (block.delivery.pointers.empty()) {
        // A staging block's destination is the slot itself: the fill's
        // conclusion is its whole outcome.
        Settle(record, blockIdx, true, "relay copy");
        return;
    }
    Transfer::DmaEngine::DmaJob relay;
    relay.prerequisite = record->prerequisite;
    const std::size_t segments = block.delivery.pointers.size();
    relay.sources.reserve(segments);
    relay.destinations.reserve(segments);
    relay.sizes.reserve(segments);
    std::uint8_t* const slot = static_cast<std::uint8_t*>(block.handle.Data());
    for (std::size_t k = 0; k < block.delivery.pointers.size(); ++k) {
        relay.sources.push_back(slot + block.delivery.offsets[k]);
        relay.destinations.push_back(block.delivery.pointers[k]);
        relay.sizes.push_back(block.delivery.sizes[k]);
    }
    const std::size_t relayId = relayNextId_++;
    if (Status st = relayEngine.SubmitH2DBatch(relayId, relay); st.Failure()) {
        Settle(record, blockIdx, false, "relay submission", st.ToString());
        return;
    }
    if (block.cls == LoadBlock::Class::Waiter) { --record->waiters; }
    record->blocks[blockIdx].relaySubmitted = true;
    relayInFlight_.emplace(relayId, RelayRecord{record->jobId, blockIdx});
}

void CacheWorker::PollLower(Transfer::DmaEngine& relayEngine)
{
    Store* const lower = cfg_.lowerStore;
    const std::vector<std::pair<std::size_t, bool>> finished = lower->GetFinished();
    for (const auto& entry : finished) {
        const auto it = lowerInFlight_.find(entry.first);
        assert(it != lowerInFlight_.end());  // the lower's id space is this reactor's own
        LowerRecord batch = std::move(it->second);
        lowerInFlight_.erase(it);
        const auto recordIt = records_.find(batch.jobId);
        assert(recordIt != records_.end());  // an unsettled block keeps its record alive
        LoadRecord* const record = recordIt->second.get();
        for (const std::size_t blockIdx : batch.blocks) {
            LoadBlock& block = record->blocks[blockIdx];
            if (block.cls == LoadBlock::Class::Offloader) {
                // A drain leg ends with the drain: the slot's
                // notification round is not its own.
                Settle(record, blockIdx, entry.second, "lower drain");
            } else if (entry.second) {
                // The fill landed: the notification flips as this reactor
                // takes the completion, and the relay reads the slot
                // from here on.
                block.handle.MarkReady();
                Relay(record, blockIdx, relayEngine);
            } else {
                block.handle.MarkFailed();
                Settle(record, blockIdx, false, "lower fill");
            }
        }
    }
}

void CacheWorker::PollRelay(Transfer::DmaEngine& relayEngine)
{
    const auto finished = relayEngine.GetFinished();
    if (!finished.HasValue()) { return; }
    for (const auto& entry : finished.Value()) {
        const auto it = relayInFlight_.find(entry.first);
        assert(it != relayInFlight_.end());  // the relay's id space is this reactor's own
        const RelayRecord relay = it->second;
        relayInFlight_.erase(it);
        const auto recordIt = records_.find(relay.jobId);
        assert(recordIt != records_.end());  // an unsettled block keeps its record alive
        Settle(recordIt->second.get(), relay.block, entry.second, "relay copy");
    }
}

bool CacheWorker::PollWaiters(Transfer::DmaEngine& relayEngine)
{
    // The returned flag is the reactor's keep-spinning condition; the
    // per-record waiter count skips waiter-free jobs, dropping as a
    // block leaves the poll set.
    bool pending = false;
    for (auto& entry : records_) {
        LoadRecord* const record = entry.second.get();
        if (record->waiters == 0) { continue; }
        for (std::size_t i = 0; i < record->blocks.size(); ++i) {
            LoadBlock& block = record->blocks[i];
            if (block.cls != LoadBlock::Class::Waiter || block.settled || block.relaySubmitted) {
                continue;
            }
            const auto state = block.handle.GetState();
            if (state == CacheBuffer::HandleState::Ready) {
                Relay(record, i, relayEngine);  // a submission rejection settles the block inside
            } else if (state == CacheBuffer::HandleState::Failed) {
                // The joined fill was abandoned by its owner.
                Settle(record, i, false, "joined fill");
            }
        }
        pending = pending || record->waiters > 0;
    }
    return pending;
}

void CacheWorker::Settle(LoadRecord* record, std::size_t blockIdx, bool ok, const char* leg,
                         std::string_view detail)
{
    const LoadBlock& block = record->blocks[blockIdx];
    // A waiter leaves the poll set exactly once: with the relay
    // submission if it got that far, here otherwise.
    if (block.cls == LoadBlock::Class::Waiter && !block.relaySubmitted) { --record->waiters; }
    record->blocks[blockIdx].settled = true;
    if (!ok) {
        record->allOk = false;
        if (record->failure.empty()) {
            record->failure = detail.empty()
                                  ? fmt::format("block {} failed on its {}", blockIdx, leg)
                                  : fmt::format("block {} failed on its {} ({})", blockIdx, leg,
                                                detail);
        }
    }
    // The record itself is not erased here: the loops calling into
    // this may still hold its pointer -- the quiescent sweep takes it.
    if (--record->remaining == 0) {
        const Status status = record->allOk
                                  ? Status::Ok()
                                  : Status::Unhealthy("cache worker: load job {} failed: {}",
                                                      record->jobId, record->failure);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_.push_back(DoneEntry{record->jobId, std::move(status)});
        }
        // The waiting callers wake to drain the report; the reactor's
        // own sleep rides the other condvar.
        doneCv_.notify_all();
    }
}

void CacheWorker::SweepRecords()
{
    for (auto it = records_.begin(); it != records_.end();) {
        if (it->second->remaining == 0) {
            it = records_.erase(it);
        } else {
            ++it;
        }
    }
}

std::vector<CacheWorker::DoneEntry> CacheWorker::TakeDone()
{
    std::vector<DoneEntry> done;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        done.swap(done_);
    }
    return done;
}

void CacheWorker::HarvestLoads(std::vector<DoneEntry> done)
{
    for (DoneEntry& entry : done) {
        const auto it = loadJobs_.find(entry.jobId);
        assert(it != loadJobs_.end());  // a shell lives from acceptance to consumption
        it->second.complete = true;
        it->second.status = std::move(entry.status);
    }
}

}  // namespace UC::Store
