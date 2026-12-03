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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "copy_stream.h"
#include "delete_lifecycle.h"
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
 * @brief Dump pipeline: device KV shards -> host cache buffer -> backend store.
 *
 * Two-stage design on SPSC queues (single producer: TransManager dispatch):
 *  - dispatcher_: pop task -> wait prerequisite event -> pin buffer slots ->
 *    D2H gather -> mark slots ready -> submit to backend -> signal waiter.
 *    A task is complete for the caller once its data is in the cache buffer
 *    and the backend write has been submitted.
 *  - dumper_: wait for each backend write, then release the pinned slots.
 * Shards whose slot is owned by a concurrent task are skipped (dedup).
 */
template <typename BufferT = Buffer, typename StreamT = CopyStream>
class DumpQ {
    using TaskPair = std::pair<TaskPtr, WaiterPtr>;
    using Handle = typename BufferT::Handle;
    using SlotState = CtrlLayout::SlotMeta::State;
    struct DumpCtx {
        Detail::TaskHandle taskHandle{};
        Detail::TaskHandle backendTaskHandle{};
        std::vector<Handle> bufferHandles{};
        std::vector<Detail::BlockId> blockIds{};
    };

    alignas(64) std::atomic_bool stop_{false};
    TaskIdSet* failureSet_{nullptr};
    BufferT* buffer_{nullptr};
    StoreV1* backend_{nullptr};
    DumpLifecycle* lifecycle_{nullptr};
    int32_t deviceId_{-1};
    size_t streamNumber_{1};
    bool sdmaDirect_{false};
    bool ioAggregation_{false};
    bool useGdr_{false};
    std::vector<size_t> tensorSizes_{};
    size_t shardBytes_{0};
    size_t timeoutMs_{0};
    std::vector<ssize_t> cpuAffinityCores_{};
    SpscRingQueue<TaskPair> waiting_{};
    SpscRingQueue<DumpCtx> dumping_{};
    std::thread dispatcher_{};
    std::thread dumper_{};

public:
    DumpQ() = default;
    ~DumpQ() { Close(); }
    DumpQ(const DumpQ&) = delete;
    DumpQ& operator=(const DumpQ&) = delete;

    Status Setup(const Config& config, TaskIdSet* failureSet, BufferT* buffer,
                 DumpLifecycle* lifecycle = nullptr)
    {
        failureSet_ = failureSet;
        buffer_ = buffer;
        lifecycle_ = lifecycle;
        backend_ = config.storeBackend;
        deviceId_ = config.deviceId;
        streamNumber_ = config.EffectiveStreamNumber();
        sdmaDirect_ = config.sdmaDirect;
        ioAggregation_ = config.ioAggregation;
        useGdr_ = config.useGdr;
        tensorSizes_ = config.tensorSizes;
        shardBytes_ = config.shardSize;
        timeoutMs_ = config.timeoutMs;
        cpuAffinityCores_ = config.cpuAffinityCores;
        waiting_.Setup(config.waitingQueueDepth);
        if (backend_ != nullptr) {
            dumping_.Setup(config.runningQueueDepth);
            dumper_ = std::thread{&DumpQ::BackendWaitStage, this};
        }
        std::promise<Status> started;
        auto fut = started.get_future();
        dispatcher_ = std::thread{&DumpQ::DispatchStage, this, std::ref(started)};
        return fut.get();
    }
    void Submit(TaskPtr task, WaiterPtr waiter)
    {
        waiter->Up();
        /* Count before the task is visible. Otherwise the consumer can finish
         * and settle before this thread records the dump, leaving inflight stuck. */
        const auto taskId = task->id;
        const auto shardCount = task->desc.size();
        auto blockIds = UniqueOwners(task);
        NoteDumpReserved(blockIds);
        if (waiting_.TryPush({task, waiter})) {
            NoteDumpPublished(blockIds);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_waiting_enqueue_total"), 1.0);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_waiting_bytes_total"),
                                 static_cast<double>(shardBytes_ * shardCount));
            return;
        }
        NoteDumpWithdrawn(blockIds);
        UC_ERROR("Waiting queue full, submit dump task({}) failed.", taskId);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_queue_full_total"), 1.0);
        failureSet_->Insert(taskId);
        waiter->Done();
    }
    void Close()
    {
        if (stop_.exchange(true)) { return; }
        if (dispatcher_.joinable()) { dispatcher_.join(); }
        DrainWaiting();
        if (dumper_.joinable()) { dumper_.join(); }
        DrainDumping();
    }

private:
    void DispatchStage(std::promise<Status>& started)
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_dump_d2h");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set dump d2h thread name.", nameStatus);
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
        waiting_.ConsumerLoop(stop_, &DumpQ::DispatchOneTask, this, stream);
    }
    void DispatchOneTask(StreamT& stream, TaskPair&& pair)
    {
        auto& [task, waiter] = pair;
        auto queueWaitMs = (NowTime::Now() - waiter->startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_queue_wait_duration_ms"), queueWaitMs);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_waiting_dequeue_total"), 1.0);
        if (!failureSet_->Contains(task->id)) {
            auto s = DumpOneTask(stream, task, waiter);
            if (s.Failure()) [[unlikely]] {
                task->Fail(s);
                failureSet_->Insert(task->id);
            }
        } else {
            NoteDumpSettled(UniqueOwners(task));
        }
        waiter->Done();
    }
    static std::vector<Detail::BlockId> UniqueOwners(const TaskPtr& task)
    {
        std::vector<Detail::BlockId> blockIds;
        for (const auto& shard : task->desc) {
            if (std::find(blockIds.begin(), blockIds.end(), shard.owner) == blockIds.end()) {
                blockIds.push_back(shard.owner);
            }
        }
        return blockIds;
    }
    void NoteDumpReserved(const std::vector<Detail::BlockId>& blockIds)
    {
        if (lifecycle_ == nullptr) { return; }
        for (const auto& blockId : blockIds) { lifecycle_->OnDumpReserved(blockId); }
    }
    void NoteDumpPublished(const std::vector<Detail::BlockId>& blockIds)
    {
        if (lifecycle_ == nullptr) { return; }
        for (const auto& blockId : blockIds) { lifecycle_->OnDumpPublished(blockId); }
    }
    void NoteDumpWithdrawn(const std::vector<Detail::BlockId>& blockIds)
    {
        if (lifecycle_ == nullptr) { return; }
        for (const auto& blockId : blockIds) { lifecycle_->OnDumpWithdrawn(blockId); }
    }
    void NoteDumpSettled(const std::vector<Detail::BlockId>& blockIds)
    {
        if (lifecycle_ == nullptr) { return; }
        for (const auto& blockId : blockIds) { lifecycle_->OnDumpSettled(blockId); }
    }
    Status DumpOneTask(StreamT& stream, const TaskPtr& task, const WaiterPtr& waiter)
    {
        auto blockIds = UniqueOwners(task);
        auto handedToBackend = false;
        struct SettleUnlessHanded {
            DumpQ* self;
            std::vector<Detail::BlockId> blockIds;
            bool* handed{nullptr};
            ~SettleUnlessHanded()
            {
                if (handed != nullptr && !*handed) { self->NoteDumpSettled(blockIds); }
            }
        } settle{this, blockIds, &handedToBackend};

        auto s = WaitPrerequisite(stream, task);
        if (s.Failure()) [[unlikely]] { return s; }
        DumpCtx ctx;
        ctx.taskHandle = task->id;
        ctx.bufferHandles.reserve(task->desc.size());
        ctx.blockIds = blockIds;
        Detail::TaskDesc backendDesc;
        backendDesc.brief = "Cache2Backend";
        size_t copiedShards = 0;
        s = GatherShards(stream, task, waiter, ctx, backendDesc, copiedShards);
        if (s.Failure()) [[unlikely]] { return s; }
        if (ctx.bufferHandles.empty()) { return Status::OK(); }
        s = CompleteD2h(stream, task, ctx, copiedShards);
        if (s.Failure()) [[unlikely]] { return s; }
        if (backend_ == nullptr || backendDesc.empty()) { return Status::OK(); }
        /* Set this before the backend queue can run, so the wait thread and
         * this guard do not both settle the same dump. */
        handedToBackend = true;
        s = SubmitBackendDump(task, ctx, std::move(backendDesc));
        if (s.Failure()) { handedToBackend = false; }
        return s;
    }
    Status WaitPrerequisite(StreamT& stream, const TaskPtr& task)
    {
        if (task->desc.prerequisiteHandle == 0) { return Status::OK(); }
        auto s = stream.WaitEvent(Trans::Event{task->desc.prerequisiteHandle});
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to wait prerequisite event for dump task({}).", s, task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_d2h_errors_total"), 1.0);
        }
        return s;
    }
    Status GatherShards(StreamT& stream, const TaskPtr& task, const WaiterPtr& waiter, DumpCtx& ctx,
                        Detail::TaskDesc& backendDesc, size_t& copiedShards)
    {
        const auto startTp = NowTime::Now();
        if (backend_ != nullptr) { backendDesc.reserve(task->desc.size()); }
        for (auto& shard : task->desc) {
            const auto remaining = RemainingTimeout(waiter);
            auto handleRes = buffer_->Get(shard.owner, shard.index, false, kInvalid, remaining);
            if (!handleRes) [[unlikely]] {
                UC_ERROR("Failed({}) to acquire cache buffer slot for dump task({}) shard({}).",
                         handleRes.Error(), task->id, shard.index);
                if (copiedShards > 0) { stream.Synchronize(); }
                FailOwnedHandles(ctx);
                return handleRes.Error();
            }
            auto handle = std::move(handleRes).Value();
            if (!handle.Owner()) { continue; }
            ctx.bufferHandles.push_back(std::move(handle));
            auto& pinned = ctx.bufferHandles.back();
            const auto hostAccessible = pinned.HostAccessible();
            if (pinned.GetState() != SlotState::Ready) {
                /* SDMA Direct feeds device descriptors, so the host side has to
                 * be the device-visible alias rather than the CPU address. */
                void* hostDst = sdmaDirect_ ? pinned.HostMappedData() : pinned.Data();
                auto s =
                    hostAccessible
                        ? stream.DeviceToHostGatherAsync(shard.addrs.data(), hostDst, tensorSizes_)
                        : stream.DeviceToDeviceGatherAsync(shard.addrs.data(), pinned.DeviceData(),
                                                           tensorSizes_);
                if (s.Failure()) [[unlikely]] {
                    UC_ERROR("Failed({}) to copy shard for dump task({}).", s, task->id);
                    Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_d2h_errors_total"), 1.0);
                    if (copiedShards > 0) { stream.Synchronize(); }
                    FailOwnedHandles(ctx);
                    return s;
                }
                ++copiedShards;
            }
            if (backend_ != nullptr && hostAccessible) {
                backendDesc.push_back(Detail::Shard{shard.owner, shard.index, {pinned.Data()}});
            }
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_mkbuf_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        return Status::OK();
    }
    Status CompleteD2h(StreamT& stream, const TaskPtr& task, DumpCtx& ctx, size_t copiedShards)
    {
        if (copiedShards > 0) {
            const auto startTp = NowTime::Now();
            auto s = stream.Synchronize();
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to sync stream for dump task({}).", s, task->id);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_d2h_errors_total"), 1.0);
                FailOwnedHandles(ctx);
                return s;
            }
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_d2h_duration_ms"),
                                 (NowTime::Now() - startTp) * 1e3);
        }
        for (auto& handle : ctx.bufferHandles) { handle.MarkReady(); }
        return Status::OK();
    }
    Status SubmitBackendDump(const TaskPtr& task, DumpCtx& ctx, Detail::TaskDesc&& backendDesc)
    {
        const auto startTp = NowTime::Now();
        const auto nBackendShards = backendDesc.size();
        auto res = backend_->Dump(std::move(backendDesc));
        if (!res) [[unlikely]] {
            auto error = res.Error();
            if (error != Status::StoreUnhealthy()) {
                UC_ERROR("Failed({}) to submit dump task({}) to backend.", error, task->id);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_dump_submit_errors_total"),
                                     1.0);
            }
            return error;
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_backend_shards_total"),
                             static_cast<double>(nBackendShards));
        ctx.backendTaskHandle = res.Value();
        dumping_.Push(std::move(ctx));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_backend_wait_enqueue_total"), 1.0);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_backend_submit_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        return Status::OK();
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
    void FailOwnedHandles(DumpCtx& ctx)
    {
        for (auto& handle : ctx.bufferHandles) { handle.MarkFailed(); }
    }
    void BackendWaitStage()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_dump_wait");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set dump wait thread name.", nameStatus);
        }
        BindCpuAffinity();
        dumping_.ConsumerLoop(stop_, [this](DumpCtx&& ctx) {
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_backend_wait_dequeue_total"), 1.0);
            if (ctx.backendTaskHandle != 0) {
                const auto startTp = NowTime::Now();
                auto s = backend_->Wait(ctx.backendTaskHandle);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dump_backend_wait_duration_ms"),
                                     (NowTime::Now() - startTp) * 1e3);
                if (s.Failure()) [[unlikely]] {
                    if (s != Status::StoreUnhealthy()) {
                        UC_ERROR("Failed({}) to wait backend({}) for dump task({}).", s,
                                 ctx.backendTaskHandle, ctx.taskHandle);
                    }
                    Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_dump_wait_errors_total"),
                                         1.0);
                }
            }
            NoteDumpSettled(ctx.blockIds);
        });
    }
    void DrainWaiting()
    {
        TaskPair pair;
        while (waiting_.TryPop(pair)) {
            UC_WARN("Cache2 dump task({}) discarded on close.", pair.first->id);
            failureSet_->Insert(pair.first->id);
            NoteDumpSettled(UniqueOwners(pair.first));
            pair.second->Done();
        }
    }
    void BindCpuAffinity() const
    {
        if (cpuAffinityCores_.empty()) { return; }
        auto s = CpuAffinity::SetCpuAffinity4CurrentThread(cpuAffinityCores_);
        if (s.Failure()) { UC_WARN("Failed({}) to set cache dump affinity.", s); }
    }
    void DrainDumping()
    {
        if (backend_ == nullptr) { return; }
        DumpCtx ctx;
        while (dumping_.TryPop(ctx)) {
            if (ctx.backendTaskHandle != 0) {
                auto s = backend_->Wait(ctx.backendTaskHandle);
                if (s.Failure()) [[unlikely]] {
                    UC_ERROR("Failed({}) to wait backend({}) for dump task({}).", s,
                             ctx.backendTaskHandle, ctx.taskHandle);
                }
            }
            NoteDumpSettled(ctx.blockIds);
        }
    }
};

}  // namespace UC::Cache2
