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
#include <cstring>
#include <future>
#include <memory>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "copy_stream.h"
#include "ctrl_layout.h"
#include "global_config.h"
#include "logger/logger.h"
#include "metrics_api.h"
#include "status/status.h"
#include "template/spsc_ring_queue.h"
#include "thread/cpu_affinity.h"
#include "time/now_time.h"
#include "trans_task.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

/**
 * @brief Load pipeline: host cache buffer (filled from backend) -> device.
 *
 * Two-stage design on SPSC queues (single producer: TransManager dispatch):
 *  - dispatcher_: pop task -> pin buffer slots (cache hits skip the backend)
 *    -> submit backend loads for cold owned slots -> push shard tasks in a
 *    rank-interleaved order -> prealloc follow-up shard slots.
 *  - transfer_: per shard, wait until the slot is ready (backend wait for
 *    owned slots, state polling for others). HBM then does an H2D scatter;
 *    only the last shard of that task carries the waiter and performs the
 *    single stream synchronize covering all pending H2D copies. DDR skips the
 *    device copy: Load memcpy's the whole shard, LoadOnToken splices the
 *    selected tensor ranges into the caller buffer.
 */
template <typename BufferT = Buffer, typename StreamT = CopyStream>
class LoadQ {
    using TaskPair = std::pair<TaskPtr, WaiterPtr>;
    using Handle = typename BufferT::Handle;
    using SlotState = CtrlLayout::SlotMeta::State;
    struct ShardTask {
        TaskPtr task;
        Detail::Shard* shard{nullptr};
        size_t filterIndex{0};
        std::optional<Handle> bufferHandle;
        Detail::TaskHandle backendTaskHandle{0};
        WaiterPtr waiter;
        bool fromCache{false};
        bool firstShard{false};
        double enqueueTp{0};
    };

    alignas(64) std::atomic_bool stopDispatch_{false};
    alignas(64) std::atomic_bool stopTransfer_{false};
    TaskIdSet* failureSet_{nullptr};
    BufferT* buffer_{nullptr};
    StoreV1* backend_{nullptr};
    int32_t deviceId_{-1};
    size_t streamNumber_{1};
    bool sdmaDirect_{false};
    bool ioAggregation_{false};
    bool useGdr_{false};
    bool loadBackendOnly_{false};
    size_t localRankSize_{1};
    size_t nShardPerBlock_{0};
    size_t shardSize_{0};
    size_t timeoutMs_{0};
    std::vector<size_t> tensorSizes_{};
    std::vector<ssize_t> cpuAffinityCores_{};
    SpscRingQueue<TaskPair> waiting_{};
    SpscRingQueue<ShardTask> running_{};
    std::thread dispatcher_{};
    std::thread transfer_{};
    std::vector<ShardTask> holder_{};

public:
    LoadQ() = default;
    ~LoadQ() { Close(); }
    LoadQ(const LoadQ&) = delete;
    LoadQ& operator=(const LoadQ&) = delete;

    Status Setup(const Config& config, TaskIdSet* failureSet, BufferT* buffer)
    {
        failureSet_ = failureSet;
        buffer_ = buffer;
        backend_ = config.storeBackend;
        deviceId_ = config.deviceId;
        streamNumber_ = config.EffectiveStreamNumber();
        sdmaDirect_ = config.sdmaDirect;
        ioAggregation_ = config.ioAggregation;
        useGdr_ = config.useGdr;
        loadBackendOnly_ = config.loadBackendOnly;
        localRankSize_ = config.localRankSize;
        nShardPerBlock_ = config.blockSize / config.shardSize;
        shardSize_ = config.shardSize;
        timeoutMs_ = config.timeoutMs;
        tensorSizes_ = config.tensorSizes;
        cpuAffinityCores_ = config.cpuAffinityCores;
        waiting_.Setup(config.waitingQueueDepth);
        running_.Setup(config.runningQueueDepth);
        dispatcher_ = std::thread{&LoadQ::DispatchStage, this};
        std::promise<Status> started;
        auto fut = started.get_future();
        transfer_ = std::thread{&LoadQ::TransferStage, this, std::ref(started)};
        return fut.get();
    }
    void Submit(TaskPtr task, WaiterPtr waiter)
    {
        waiter->Up();
        if (waiting_.TryPush({task, waiter})) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_enqueue_total"), 1.0);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_bytes_total"),
                                 static_cast<double>(shardSize_ * task->desc.size()));
            return;
        }
        UC_ERROR("Waiting queue full, submit load task({}) failed.", task->id);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_full_total"), 1.0);
        RecordFailedShards(task->desc.size());
        failureSet_->Insert(task->id);
        waiter->Done();
    }
    void Close()
    {
        if (stopDispatch_.exchange(true)) { return; }
        if (dispatcher_.joinable()) { dispatcher_.join(); }
        DrainWaiting();
        stopTransfer_.store(true, std::memory_order_release);
        if (transfer_.joinable()) { transfer_.join(); }
        DrainRunning();
    }

private:
    void DispatchStage()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_disp");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load dispatch thread name.", nameStatus);
        }
        BindCpuAffinity();
        waiting_.ConsumerLoop(stopDispatch_, &LoadQ::DispatchOneTask, this);
    }
    void DispatchOneTask(TaskPair&& pair)
    {
        auto& [task, waiter] = pair;
        auto queueWaitMs = (NowTime::Now() - waiter->startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_wait_duration_ms"), queueWaitMs);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_waiting_dequeue_total"), 1.0);
        if (failureSet_->Contains(task->id)) {
            waiter->Done();
            return;
        }
        DispatchShards(task, waiter);
    }
    void DispatchShards(const TaskPtr& task, const WaiterPtr& waiter)
    {
        const auto startTp = NowTime::Now();
        const auto nShard = task->desc.size();
        if (task->type == Task::Type::LOAD_ON_TOKEN) {
            auto s = ValidateTokenFilter(task);
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("LoadOnToken task({}) invalid filter: {}.", task->id, s);
                RecordFailedShards(nShard);
                task->Fail(s);
                FailTask(task, waiter);
                return;
            }
        }
        std::vector<size_t> indexes(nShard);
        const bool distribute = task->desc.distributeBackendLoad;
        auto loadId = Detail::LoadId{};
        if (loadBackendOnly_) {
            loadId = task->loadId;
            if (loadId == Detail::LoadId{}) {
                if (distribute && localRankSize_ > 1) {
                    RecordFailedShards(nShard);
                    AbortDispatchedTask(
                        task, waiter, 0,
                        Status::InvalidParam("distributed backend-only load needs a load ID"));
                    return;
                }
                // Native calls without a scheduler use a rank-local ID. Bytes 6–7 are zero,
                // so these IDs cannot collide with the connector's UUIDv4 IDs.
                std::memcpy(loadId.data(), &deviceId_, sizeof(deviceId_));
                std::memcpy(loadId.data() + 8, &task->id, sizeof(task->id));
            }
        }
        if (distribute) {
            indexes = RearrangeIndex(nShard, deviceId_, localRankSize_);
        } else {
            std::iota(indexes.begin(), indexes.end(), 0);
        }
        size_t backendSubmitCount = 0;
        size_t waitShardCount = 0;
        for (size_t i = 0; i < nShard; ++i) {
            const auto originalIndex = indexes[i];
            auto& shard = task->desc[originalIndex];
            const auto remaining = RemainingTimeout(waiter);
            ShardTask shardTask;
            const auto preferredRank = distribute ? originalIndex % localRankSize_ : kInvalid;
            auto handleRes =
                buffer_->Get(shard.owner, shard.index, true, preferredRank, remaining, loadId);
            if (!handleRes) [[unlikely]] {
                UC_ERROR(
                    "Failed({}) to acquire cache buffer slot for load task({}) shard({}, "
                    "offset={}).",
                    handleRes.Error(), task->id, originalIndex, shard.index);
                RecordLoadSourceShards(i, waitShardCount);
                RecordFailedShards(nShard - i);
                AbortDispatchedTask(task, waiter, i, handleRes.Error());
                return;
            }
            auto handle = std::move(handleRes).Value();
            const bool ready = handle.GetState() == SlotState::Ready;
            shardTask.fromCache = ready && !loadBackendOnly_;
            if (!ready) { ++waitShardCount; }
            if (handle.Owner() && !ready) {
                auto res = SubmitBackendLoad(task, shard, handle);
                if (!res) [[unlikely]] {
                    handle.MarkFailed();
                    RecordLoadSourceShards(i + 1, waitShardCount);
                    RecordFailedShards(nShard - i);
                    AbortDispatchedTask(task, waiter, i, res.Error());
                    return;
                }
                shardTask.backendTaskHandle = res.Value();
                ++backendSubmitCount;
            }
            shardTask.task = task;
            shardTask.shard = &shard;
            if (task->type == Task::Type::LOAD_ON_TOKEN) { shardTask.filterIndex = originalIndex; }
            shardTask.bufferHandle = std::move(handle);
            shardTask.waiter = (i + 1 < nShard) ? nullptr : waiter;
            shardTask.firstShard = i == 0;
            shardTask.enqueueTp = NowTime::Now();
            running_.Push(std::move(shardTask));
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"), 1.0);
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_submit_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_shards_total"),
                             static_cast<double>(backendSubmitCount));
        RecordLoadSourceShards(nShard, waitShardCount);
        // Layerwise preallocation needs an ID that the next native task also carries.
        if (!loadBackendOnly_ || task->loadId != Detail::LoadId{}) {
            PreallocNextShards(task, indexes, loadId);
        }
    }
    Expected<Detail::TaskHandle> SubmitBackendLoad(const TaskPtr& task, const Detail::Shard& shard,
                                                   Handle& handle)
    {
        if (!handle.HostAccessible()) {
            UC_ERROR("Load task({}) shard miss on host-inaccessible slot.", task->id);
            return Status::Error("load on host-inaccessible slot");
        }
        if (backend_ == nullptr) {
            UC_ERROR("Load task({}) shard miss without backend.", task->id);
            return Status::Error("load without backend");
        }
        Detail::TaskDesc backendTask;
        backendTask.brief = "Backend2Cache";
        backendTask.push_back(Detail::Shard{shard.owner, shard.index, {handle.Data()}});
        auto res = backend_->Load(std::move(backendTask));
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit load task({}) to backend.", res.Error(), task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_submit_errors_total"), 1.0);
        }
        return res;
    }
    void PreallocNextShards(const TaskPtr& task, const std::vector<size_t>& indexes,
                            const Detail::LoadId& loadId)
    {
        const auto startTp = NowTime::Now();
        for (const auto i : indexes) {
            auto& shard = task->desc[i];
            if (shard.index + 1 != nShardPerBlock_) {
                const auto preferredRank =
                    task->desc.distributeBackendLoad ? i % localRankSize_ : kInvalid;
                buffer_->Prealloc(shard.owner, shard.index + 1, true, preferredRank, loadId);
            }
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_prealloc_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
    }
    static std::vector<size_t> RearrangeIndex(size_t n, size_t iProc, size_t nProc)
    {
        std::vector<size_t> order;
        order.reserve(n);
        for (size_t r = 0; r < nProc; ++r) {
            size_t slice = (iProc + r) % nProc;
            for (size_t j = 0;; ++j) {
                size_t i = slice + j * nProc;
                if (i >= n) { break; }
                order.push_back(i);
            }
        }
        return order;
    }
    void TransferStage(std::promise<Status>& started)
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_h2d");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load h2d thread name.", nameStatus);
        }
        StreamT stream;
        auto s = Status::OK();
        if (ioAggregation_) {
            s = stream.SetupIoAggregation(deviceId_, useGdr_);
        } else if (sdmaDirect_) {
            s = stream.SetupSdmaDirect(deviceId_, streamNumber_, useGdr_);
        } else {
            s = stream.Setup(deviceId_, streamNumber_, useGdr_);
        }
        started.set_value(s);
        if (s.Failure()) [[unlikely]] { return; }
        BindCpuAffinity();
        running_.ConsumerLoop(stopTransfer_, &LoadQ::TransferOneTask, this, stream);
        (void)stopTransfer_.load(std::memory_order_acquire);
        ShardTask remaining;
        while (running_.TryPop(remaining)) {
            failureSet_->Insert(remaining.task->id);
            TransferOneTask(stream, std::move(remaining));
        }
        ReleaseHolder(stream);
    }
    Status ValidateTokenFilter(const TaskPtr& task) const
    {
        const auto nShard = task->desc.size();
        if (task->filter.size() != nShard) {
            return Status::InvalidParam("filter size({}) != shards({})", task->filter.size(),
                                        nShard);
        }
        for (size_t i = 0; i < nShard; ++i) {
            const auto& tokenFilter = task->filter[i];
            if (tokenFilter.ranges.size() != tensorSizes_.size()) {
                return Status::InvalidParam("shard({}) tensor filter size({}) != tensorSizes({})",
                                            task->desc[i].index, tokenFilter.ranges.size(),
                                            tensorSizes_.size());
            }
            for (size_t t = 0; t < tokenFilter.ranges.size(); ++t) {
                const auto tensorSize = tensorSizes_[t];
                for (const auto& range : tokenFilter.ranges[t]) {
                    if (range.length == 0) {
                        return Status::InvalidParam("shard({}) tensor({}) has empty token range",
                                                    task->desc[i].index, t);
                    }
                    if (range.offset >= tensorSize || range.length > tensorSize - range.offset) {
                        return Status::InvalidParam(
                            "shard({}) tensor({}) range({},{}) exceeds size({})",
                            task->desc[i].index, t, range.offset, range.length, tensorSize);
                    }
                }
            }
        }
        return Status::OK();
    }
    void TransferOneTask(StreamT& stream, ShardTask&& task)
    {
        const auto runningQueueWaitMs = (NowTime::Now() - task.enqueueTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_running_queue_wait_ms"),
                             runningQueueWaitMs);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_dequeue_total"), 1.0);
        if (task.task->desc.memoryType == Detail::TaskDesc::MemoryType::DDR) {
            TransferDdr(std::move(task));
            return;
        }
        if (failureSet_->Contains(task.task->id)) {
            DiscardFailedShard(task);
            FinishShard(stream, std::move(task), Status::Error());
            return;
        }
        auto s = WaitShardReady(task);
        if (s.Success() && task.firstShard && task.task->desc.prerequisiteHandle != 0) {
            // CopyStream applies the dependency to every rotating copy stream.
            s = stream.WaitEvent(Trans::Event{task.task->desc.prerequisiteHandle});
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait prerequisite event for load task({}).", s,
                         task.task->id);
            }
        }
        if (s.Success()) { s = ScatterShard(stream, task); }
        if (s.Failure()) [[unlikely]] {
            RecordShardResults(holder_, &task, false);
            FinishShard(stream, std::move(task), s);
            return;
        }
        if (!task.waiter) {
            holder_.push_back(std::move(task));
            return;
        }
        s = SynchronizeH2d(stream, task);
        RecordShardResults(holder_, &task, s.Success());
        holder_.clear();
        FinishShard(stream, std::move(task), s);
    }
    void TransferDdr(ShardTask&& task)
    {
        if (failureSet_->Contains(task.task->id)) {
            DiscardFailedShard(task);
            FinishDdrShard(std::move(task), Status::Error());
            return;
        }
        auto s = WaitShardReady(task);
        if (s.Success()) { s = CopyDdrShard(task); }
        RecordShardResults({}, &task, s.Success());
        FinishDdrShard(std::move(task), s);
    }
    Status CopyDdrShard(ShardTask& task)
    {
        if (!task.bufferHandle->HostAccessible()) {
            UC_ERROR("DDR load task({}) shard is not host-accessible.", task.task->id);
            return Status::Error("ddr load on host-inaccessible slot");
        }
        auto* src = task.bufferHandle->Data();
        auto* dst = task.shard->addrs.empty() ? nullptr : task.shard->addrs.front();
        if (src == nullptr || dst == nullptr || task.shard->addrs.size() != 1) [[unlikely]] {
            UC_ERROR("DDR load shard({}) requires one host address.", task.shard->index);
            return Status::InvalidParam();
        }
        if (task.task->type == Task::Type::LOAD_ON_TOKEN) {
            return SpliceTokenRanges(src, static_cast<std::byte*>(dst), task);
        }
        std::memcpy(dst, src, shardSize_);
        return Status::OK();
    }
    Status SpliceTokenRanges(void* src, std::byte* dst, const ShardTask& task) const
    {
        const auto& tokenFilter = task.task->filter[task.filterIndex];
        auto* bytes = static_cast<const std::byte*>(src);
        size_t tensorBase = 0;
        for (size_t t = 0; t < tokenFilter.ranges.size(); ++t) {
            for (const auto& range : tokenFilter.ranges[t]) {
                std::memcpy(dst + range.dstOffset, bytes + tensorBase + range.offset, range.length);
            }
            tensorBase += tensorSizes_[t];
        }
        return Status::OK();
    }
    void FinishDdrShard(ShardTask&& task, const Status& s)
    {
        if (s.Failure()) [[unlikely]] {
            task.task->Fail(s);
            failureSet_->Insert(task.task->id);
        }
        if (task.waiter) { task.waiter->Done(); }
    }
    void DiscardFailedShard(ShardTask& task)
    {
        size_t failedShards = holder_.size();
        if (task.bufferHandle.has_value()) {
            if (task.bufferHandle->GetState() != SlotState::Ready) {
                task.bufferHandle->MarkFailed();
            }
            ++failedShards;
        }
        if (failedShards > 0) { RecordFailedShards(failedShards); }
    }
    Status WaitShardReady(ShardTask& task)
    {
        if (task.backendTaskHandle != 0) {
            const auto waitStartTp = NowTime::Now();
            auto s = backend_->Wait(task.backendTaskHandle);
            const auto backendWaitMs = (NowTime::Now() - waitStartTp) * 1e3;
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_backend_wait_ms"), backendWaitMs);
            task.task->totalBackendWaitMs += backendWaitMs;
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait backend({}) for load task({}).", s,
                         task.backendTaskHandle, task.task->id);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_wait_errors_total"),
                                     1.0);
                task.bufferHandle->MarkFailed();
                return s;
            }
            task.bufferHandle->MarkReady();
            return Status::OK();
        }
        const auto readyWaitStartTp = NowTime::Now();
        const bool limitPeerWait = loadBackendOnly_ && timeoutMs_ != 0;
        const auto peerWaitSeconds =
            std::chrono::duration<double>(std::chrono::milliseconds(timeoutMs_)).count();
        auto s = Status::OK();
        for (;;) {
            auto state = task.bufferHandle->GetState();
            if (state == SlotState::Ready) { break; }
            if (state == SlotState::Failed || failureSet_->Contains(task.task->id)) {
                s = Status::Error();
                break;
            }
            if (limitPeerWait && NowTime::Now() - readyWaitStartTp >= peerWaitSeconds) {
                UC_ERROR("Timed out after {}ms waiting for peer to fill load task({}) shard({}).",
                         timeoutMs_, task.task->id, task.shard->index);
                s = Status::Timeout();
                break;
            }
            std::this_thread::yield();
        }
        const auto readyWaitMs = (NowTime::Now() - readyWaitStartTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_ready_wait_ms"), readyWaitMs);
        task.task->totalReadyWaitMs += readyWaitMs;
        return s;
    }
    Status ScatterShard(StreamT& stream, ShardTask& task)
    {
        const auto startTp = NowTime::Now();
        /* SDMA Direct feeds device descriptors, so the host side has to be the
         * device-visible alias rather than the CPU address. */
        void* hostSrc =
            sdmaDirect_ ? task.bufferHandle->HostMappedData() : task.bufferHandle->Data();
        auto s =
            task.bufferHandle->HostAccessible()
                ? stream.HostToDeviceScatterAsync(hostSrc, task.shard->addrs.data(), tensorSizes_)
                : stream.DeviceToDeviceScatterAsync(task.bufferHandle->DeviceData(),
                                                    task.shard->addrs.data(), tensorSizes_);
        const auto h2dSubmitMs = (NowTime::Now() - startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_submit_ms"), h2dSubmitMs);
        task.task->totalH2dSubmitMs += h2dSubmitMs;
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to copy shard for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    Status SynchronizeH2d(StreamT& stream, const ShardTask& task)
    {
        const auto startTp = NowTime::Now();
        auto s = stream.Synchronize();
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_sync_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to sync stream for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    void FinishShard(StreamT& stream, ShardTask&& task, const Status& s)
    {
        if (s.Failure()) [[unlikely]] {
            task.task->Fail(s);
            failureSet_->Insert(task.task->id);
            ReleaseHolder(stream);
        }
        if (task.waiter) { task.waiter->Done(); }
    }
    void ReleaseHolder(StreamT& stream)
    {
        if (holder_.empty()) { return; }
        stream.Synchronize();
        holder_.clear();
    }
    void RecordShardResults(const std::vector<ShardTask>& tasks, const ShardTask* extra,
                            bool success) const
    {
        size_t cache = 0;
        size_t posix = 0;
        for (auto& t : tasks) { t.fromCache ? ++cache : ++posix; }
        if (extra != nullptr) { extra->fromCache ? ++cache : ++posix; }
        if (!success) {
            RecordFailedShards(cache + posix);
            return;
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_success_shards_total"),
                             static_cast<double>(cache));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_posix_load_success_shards_total"),
                             static_cast<double>(posix));
    }
    void RecordLoadSourceShards(size_t total, size_t wait) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_shards_total"),
                             static_cast<double>(total));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_wait_shards_total"),
                             static_cast<double>(wait));
    }
    void RecordFailedShards(size_t count) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_failed_shards_total"),
                             static_cast<double>(count));
    }
    std::optional<std::chrono::milliseconds> RemainingTimeout(const WaiterPtr& waiter) const
    {
        if (timeoutMs_ == 0) { return std::nullopt; }
        const auto elapsed = std::chrono::duration<double>(NowTime::Now() - waiter->startTp);
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
        const auto budget = std::chrono::milliseconds(timeoutMs_);
        if (elapsedMs >= budget) { return std::chrono::milliseconds{0}; }
        return budget - elapsedMs;
    }
    void AbortDispatchedTask(const TaskPtr& task, const WaiterPtr& waiter, size_t dispatched,
                             const Status& status)
    {
        task->Fail(status);
        failureSet_->Insert(task->id);
        if (dispatched == 0) {
            waiter->Done();
            return;
        }
        // Push a task with waiter to cleanup related resources in TransferOneTask
        ShardTask abortTask;
        abortTask.task = task;
        abortTask.waiter = waiter;
        abortTask.enqueueTp = NowTime::Now();
        running_.Push(std::move(abortTask));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_running_enqueue_total"), 1.0);
    }
    void FailTask(const TaskPtr& task, const WaiterPtr& waiter)
    {
        failureSet_->Insert(task->id);
        waiter->Done();
    }
    void DrainWaiting()
    {
        TaskPair pair;
        while (waiting_.TryPop(pair)) {
            UC_WARN("Cache2 load task({}) discarded on close.", pair.first->id);
            failureSet_->Insert(pair.first->id);
            pair.second->Done();
        }
    }
    void BindCpuAffinity() const
    {
        if (cpuAffinityCores_.empty()) { return; }
        auto s = CpuAffinity::SetCpuAffinity4CurrentThread(cpuAffinityCores_);
        if (s.Failure()) { UC_WARN("Failed({}) to set cache load affinity.", s); }
    }
    void DrainRunning()
    {
        ShardTask shardTask;
        while (running_.TryPop(shardTask)) {
            UC_WARN("Cache2 load task({}) shard discarded on close.", shardTask.task->id);
            failureSet_->Insert(shardTask.task->id);
            if (shardTask.waiter) { shardTask.waiter->Done(); }
        }
    }
};

}  // namespace UC::Cache2
