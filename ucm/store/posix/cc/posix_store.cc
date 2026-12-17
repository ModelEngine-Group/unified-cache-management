/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <cstdint>
#include <fmt/ranges.h>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include "logger/logger.h"
#include "metrics_api.h"
#include "posix_file.h"
#include "space_manager.h"
#include "trans_manager.h"
#include "ucmstore_v1.h"

namespace UC::PosixStore {

class PosixStore : public StoreV1 {
    struct StagedBlock {
        uint64_t generation;
        uint64_t quarantineEpoch{0};
        std::unordered_set<size_t> submitted{};
        size_t outstanding{0};
        bool failed{false};
        bool finalizing{false};
    };
    std::mutex stagedMutex_;
    std::unordered_map<Detail::BlockId, StagedBlock, Detail::BlockIdHasher> stagedBlocks_;
    std::unordered_map<Detail::TaskHandle, std::vector<Detail::BlockId>> stagedTasks_;
    size_t shardsPerBlock_{0};
    SpaceManager spaceMgr_;
    TransManager transMgr_;
    bool transEnable_{false};

public:
    Status Setup(const Detail::Dictionary& inConfig) override
    {
        auto config = ParseConfig(inConfig);
        auto s = CheckConfig(config);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed to check config params: {}.", s);
            return s;
        }
        s = spaceMgr_.Setup(config);
        if (s.Failure()) [[unlikely]] { return s; }
        transEnable_ = config.deviceId >= 0;
        if (transEnable_) {
            shardsPerBlock_ = config.blockSize / config.shardSize;
            s = transMgr_.Setup(config, spaceMgr_.GetLayout(), spaceMgr_.GetBackendManager());
            if (s.Failure()) [[unlikely]] { return s; }
        }
        ShowConfig(config);
        UC_INFO("Set PosixStore::BackendIoTimeout to {}ms across {} backends.",
                spaceMgr_.GetBackendManager()->IoTimeoutMs(),
                spaceMgr_.GetBackendManager()->BackendCount());
        return Status::OK();
    }
    std::string Readme() const override { return "PosixStore"; }
    bool SupportsStagedDump() const override
    {
        return spaceMgr_.GetBackendManager()->BackendCount() == 1;
    }
    Detail::ReadView GetReadView(const Detail::BlockId& key) const override
    {
        return spaceMgr_.GetLayout()->GetReadView(
            spaceMgr_.GetBackendManager()->Backends().front(), key);
    }
    Status QuarantineBlock(const Detail::BlockId& key, uint64_t epoch) override
    {
        return spaceMgr_.GetLayout()->QuarantineBlock(
            spaceMgr_.GetBackendManager()->Backends().front(), key, epoch);
    }
    Status FinishStagedDump(const Detail::BlockId& key, uint64_t generation, bool commit) override
    {
        if (!SupportsStagedDump() || generation == 0) { return Status::Unsupported(); }
        uint64_t quarantineEpoch = 0;
        {
            std::lock_guard lock{stagedMutex_};
            const auto found = stagedBlocks_.find(key);
            if (found != stagedBlocks_.end()) {
                auto& block = found->second;
                if (block.generation != generation || block.outstanding || block.finalizing) {
                    return Status::InvalidParam("staged dump still active");
                }
                if (commit && (block.failed || block.submitted.size() != shardsPerBlock_)) {
                    return Status::InvalidParam("staged dump is incomplete");
                }
                block.finalizing = true;
                quarantineEpoch = block.quarantineEpoch;
            } else if (commit) {
                return Status::NotFound();
            }
        }
        const auto& backends = spaceMgr_.GetBackendManager()->Backends();
        const auto status = spaceMgr_.GetLayout()->FinishStagedFile(
            backends.front(), key, generation, commit, quarantineEpoch);
        if (status.Failure()) {
            UC_ERROR("Failed({}) to finalize staged dump generation({}), commit={}.", status,
                     generation, commit);
        }
        std::lock_guard lock{stagedMutex_};
        const auto found = stagedBlocks_.find(key);
        if (found != stagedBlocks_.end() && found->second.generation == generation) {
            stagedBlocks_.erase(found);
        }
        return status;
    }
    Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.Lookup(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        size_t hitCount = 0;
        for (const auto hit : res.Value()) { hitCount += static_cast<size_t>(hit != 0); }
        RecordLookupHits(hitCount);
        return res;
    }
    Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.LookupOnPrefix(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        RecordLookupHits(static_cast<size_t>(res.Value() + 1));
        return res;
    }
    Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.LookupOnReverse(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        RecordLookupHits(res.Value() >= 0 ? 1 : 0);
        return res;
    }
    void Prefetch(const Detail::BlockId* blocks, size_t num) override
    {
        spaceMgr_.Prefetch(blocks, num);
    }
    Status CheckHealth() override { return spaceMgr_.GetBackendManager()->CheckHealth(); }
    bool IsHealthy() const override
    {
        return spaceMgr_.GetBackendManager()->CheckHealth().Success();
    }
    void SetLookupEnabled(bool enabled) override
    {
        spaceMgr_.GetBackendManager()->SetLookupEnabled(enabled);
    }
    Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) override
    {
        if (!transEnable_) { return Status::Error("transfer is not enable"); }
        auto res = transMgr_.Submit({TransTask::Type::LOAD, std::move(task)});
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit load task({}).", res.Error(), task.brief);
        }
        return res;
    }
    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) override
    {
        if (!transEnable_) { return Status::Error("transfer is not enable"); }
        if (!task.empty() && task.front().generation != 0) {
            return SubmitStaged(std::move(task));
        }
        auto res = transMgr_.Submit({TransTask::Type::DUMP, std::move(task)});
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit dump task({}).", res.Error(), task.brief);
        }
        return res;
    }
    Expected<bool> Check(Detail::TaskHandle taskId) override
    {
        auto res = transMgr_.Check(taskId);
        if (!res) [[unlikely]] { UC_ERROR("Failed({}) to check task({}).", res.Error(), taskId); }
        return res;
    }
    Status Wait(Detail::TaskHandle taskId) override
    {
        auto s = transMgr_.Wait(taskId);
        {
            std::lock_guard lock{stagedMutex_};
            const auto found = stagedTasks_.find(taskId);
            if (found != stagedTasks_.end()) {
                CompleteStaged(found->second, s.Success());
                stagedTasks_.erase(found);
            }
        }
        if (s.Failure() && s != Status::StoreUnhealthy()) [[unlikely]] {
            UC_ERROR("Failed({}) to wait task({}).", s, taskId);
        }
        return s;
    }

private:
    Expected<Detail::TaskHandle> SubmitStaged(Detail::TaskDesc task)
    {
        if (!SupportsStagedDump()) { return Status::Unsupported(); }
        std::vector<Detail::BlockId> keys;
        keys.reserve(task.size());
        std::vector<uint64_t> epochs;
        epochs.reserve(task.size());
        const auto& backend = spaceMgr_.GetBackendManager()->Backends().front();
        for (const auto& shard : task) {
            epochs.push_back(spaceMgr_.GetLayout()->QuarantineEpoch(backend, shard.owner));
        }
        {
            std::lock_guard lock{stagedMutex_};
            for (size_t i = 0; i < task.size(); ++i) {
                const auto& shard = task[i];
                auto& block =
                    stagedBlocks_.try_emplace(shard.owner, StagedBlock{shard.generation, epochs[i]})
                        .first->second;
                if (shard.generation != block.generation || epochs[i] != block.quarantineEpoch ||
                    block.finalizing ||
                    shard.index >= shardsPerBlock_ || !block.submitted.insert(shard.index).second) {
                    CompleteStaged(keys, false);
                    return Status::InvalidParam("conflicting staged dump shard");
                }
                ++block.outstanding;
                keys.push_back(shard.owner);
            }
        }
        auto result = transMgr_.Submit({TransTask::Type::DUMP, std::move(task)});
        std::lock_guard lock{stagedMutex_};
        if (result) {
            stagedTasks_.emplace(result.Value(), std::move(keys));
        } else {
            CompleteStaged(keys, false);
        }
        return result;
    }

    void CompleteStaged(const std::vector<Detail::BlockId>& keys, bool success)
    {
        for (const auto& key : keys) {
            auto& block = stagedBlocks_.at(key);
            --block.outstanding;
            block.failed |= !success;
        }
    }

    static void RecordLookupQueries(size_t count)
    {
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("posix_lookup_query_blocks_total"),
                                 static_cast<double>(count));
    }

    static void RecordLookupHits(size_t hitCount)
    {
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("posix_lookup_hit_blocks_total"),
                                 static_cast<double>(hitCount));
    }

    Config ParseConfig(const Detail::Dictionary& inConfig)
    {
        Config config;
        inConfig.Get("storage_backends", config.storageBackends);
        inConfig.Get("store_health", config.backendHealth);
        inConfig.GetNumber("device_id", config.deviceId);
        inConfig.GetNumber("tensor_size", config.tensorSize);
        inConfig.GetNumber("shard_size", config.shardSize);
        inConfig.GetNumber("block_size", config.blockSize);
        inConfig.Get("posix_io_engine", config.ioEngine);
        inConfig.Get("io_direct", config.ioDirect);
        inConfig.GetNumber("posix_aio_queue_depth", config.aioQueueDepth);
        inConfig.GetNumber("posix_load_handle_cache_size", config.loadHandleCacheSize);
        inConfig.Get("posix_shared_quarantine", config.sharedQuarantine);
        inConfig.Get("cpu_affinity_cores", config.cpuAffinityCores);
        inConfig.GetNumber("posix_data_trans_concurrency", config.dataTransConcurrency);
        inConfig.GetNumber("posix_lookup_concurrency", config.lookupConcurrency);
        inConfig.GetNumber("posix_open_concurrency", config.openConcurrency);
        inConfig.GetNumber("posix_commit_concurrency", config.commitConcurrency);
        inConfig.GetNumber("timeout_ms", config.timeoutMs);
        inConfig.GetNumber("data_dir_shard_bytes", config.dataDirShardBytes);
        inConfig.Get("posix_hotness_enable", config.posixHotnessEnable);
        inConfig.GetNumber("posix_hotness_concurrency", config.posixHotnessConcurrency);
        inConfig.Get("posix_gc_enable", config.posixGcEnable);
        inConfig.Get("posix_gc_recycle_percent", config.posixGcRecyclePercent);
        inConfig.Get("posix_gc_precise_mode", config.posixGcPreciseMode);
        inConfig.Get("posix_gc_candidate_extra_percent", config.posixGcCandidateExtraPercent);
        inConfig.GetNumber("posix_gc_concurrency", config.posixGcConcurrency);
        inConfig.GetNumber("posix_gc_check_interval_sec", config.posixGcCheckIntervalSec);
        inConfig.GetNumber("posix_capacity_gb", config.posixCapacityGb);
        inConfig.Get("posix_gc_trigger_threshold_ratio", config.posixGcTriggerThresholdRatio);
        inConfig.GetNumber("posix_gc_max_recycle_count_per_shard",
                           config.posixGcMaxRecycleCountPerShard);
        inConfig.Get("posix_gc_shard_sample_ratio", config.posixGcShardSampleRatio);
        inConfig.GetNumber("posix_gc_task_timeout_ms", config.posixGcTaskTimeoutMs);
        inConfig.Get("posix_gc_cross_instance_lock", config.posixGcCrossInstanceLock);
        inConfig.GetNumber("posix_gc_heartbeat_interval_sec", config.posixGcHeartbeatIntervalSec);
        inConfig.GetNumber("posix_gc_stale_threshold_sec", config.posixGcStaleThresholdSec);
        DeriveGcLeaseTimings(config);
        return config;
    }
    static void DeriveGcLeaseTimings(Config& config)
    {
        constexpr size_t kMinStaleSec = 60;
        const auto interval = config.posixGcCheckIntervalSec;
        if (config.posixGcHeartbeatIntervalSec == 0) {
            config.posixGcHeartbeatIntervalSec = std::max<size_t>(1, interval / 4);
        }
        if (config.posixGcStaleThresholdSec == 0) {
            config.posixGcStaleThresholdSec = std::max(interval * 2, kMinStaleSec);
        }
    }
    Status CheckConfig(const Config& config)
    {
        if (config.storageBackends.empty()) {
            return Status::InvalidParam("invalid storage backends");
        }
        if (config.sharedQuarantine && config.storageBackends.size() != 1) {
            return Status::InvalidParam("shared quarantine requires one Posix backend");
        }
        if (config.deviceId < -1) {
            return Status::InvalidParam("invalid device({})", config.deviceId);
        }
        if (config.lookupConcurrency == 0) {
            return Status::InvalidParam("invalid lookup concurrency({})", config.lookupConcurrency);
        }
        // Read as signed, so a negative value is rejected here instead of wrapping to a huge
        // thread count.
        if (config.posixHotnessConcurrency <= 0) {
            return Status::InvalidParam("invalid hotness concurrency({})",
                                        config.posixHotnessConcurrency);
        }
        if (config.dataDirShardBytes > 5) {
            return Status::InvalidParam("invalid shard bytes({})", config.dataDirShardBytes);
        }
        for (const auto core : config.cpuAffinityCores) {
            if (core < 0 || core >= CPU_SETSIZE) {
                return Status::InvalidParam("invalid cpu core({})", core);
            }
        }
        if (config.posixGcEnable && config.posixCapacityGb > 0) {
            if (config.posixGcRecyclePercent <= 0 || config.posixGcRecyclePercent > 1.0) {
                return Status::InvalidParam("invalid gc recycle percent({})",
                                            config.posixGcRecyclePercent);
            }
            if (config.posixGcPreciseMode) {
                if (config.posixGcCandidateExtraPercent <= 0 ||
                    config.posixGcCandidateExtraPercent >= 1.0) {
                    return Status::InvalidParam("invalid gc candidate extra percent({})",
                                                config.posixGcCandidateExtraPercent);
                }
                if (config.posixGcRecyclePercent + config.posixGcCandidateExtraPercent > 1.0) {
                    return Status::InvalidParam(
                        "gc recycle percent({}) plus candidate extra percent({}) must not exceed "
                        "1.0",
                        config.posixGcRecyclePercent, config.posixGcCandidateExtraPercent);
                }
            }
            if (config.posixGcConcurrency == 0) {
                return Status::InvalidParam("invalid gc concurrency({})",
                                            config.posixGcConcurrency);
            }
            if (config.posixGcCheckIntervalSec == 0) {
                return Status::InvalidParam("invalid gc check interval({})",
                                            config.posixGcCheckIntervalSec);
            }
            if (config.posixGcTriggerThresholdRatio <= 0 ||
                config.posixGcTriggerThresholdRatio > 1.0) {
                return Status::InvalidParam("invalid gc trigger threshold ratio({})",
                                            config.posixGcTriggerThresholdRatio);
            }
            if (config.posixGcMaxRecycleCountPerShard == 0) {
                return Status::InvalidParam("invalid gc max recycle count per shard({})",
                                            config.posixGcMaxRecycleCountPerShard);
            }
            if (config.posixGcShardSampleRatio <= 0 || config.posixGcShardSampleRatio > 1.0) {
                return Status::InvalidParam("invalid gc shard sample ratio({})",
                                            config.posixGcShardSampleRatio);
            }
            constexpr size_t kMinGcTaskTimeoutMs = 1000;
            if (config.posixGcTaskTimeoutMs != 0 &&
                config.posixGcTaskTimeoutMs < kMinGcTaskTimeoutMs) {
                return Status::InvalidParam(
                    "invalid gc task timeout({}ms), use 0 to disable or at least {}ms",
                    config.posixGcTaskTimeoutMs, kMinGcTaskTimeoutMs);
            }
            if (config.posixGcCrossInstanceLock) {
                if (config.posixGcStaleThresholdSec <= config.posixGcHeartbeatIntervalSec) {
                    return Status::InvalidParam(
                        "gc stale threshold({}s) must exceed heartbeat interval({}s)",
                        config.posixGcStaleThresholdSec, config.posixGcHeartbeatIntervalSec);
                }
            }
        }
        if (config.deviceId == -1) { return Status::OK(); }
        if (config.tensorSize == 0 || config.shardSize < config.tensorSize ||
            config.blockSize < config.shardSize || config.shardSize % config.tensorSize != 0 ||
            config.blockSize % config.shardSize != 0) {
            return Status::InvalidParam("invalid size({},{},{})", config.tensorSize,
                                        config.shardSize, config.blockSize);
        }
        if (config.ioEngine == "aio") {
            if (config.openConcurrency == 0 || config.commitConcurrency == 0) {
                return Status::InvalidParam("invalid aio concurrency({},{})",
                                            config.openConcurrency, config.commitConcurrency);
            }
        } else if (config.ioEngine == "psync") {
            if (config.dataTransConcurrency == 0) {
                return Status::InvalidParam("invalid psync concurrency({})",
                                            config.dataTransConcurrency);
            }
        } else {
            return Status::InvalidParam("invalid io engine({})", config.ioEngine);
        }
        return Status::OK();
    }
    void ShowConfig(const Config& config)
    {
        constexpr const char* ns = "PosixStore";
        std::string buildType = UCM_BUILD_TYPE;
        if (buildType.empty()) { buildType = "Release"; }
        UC_INFO("{}-{}({}).", ns, UCM_COMMIT_ID, buildType);
        UC_INFO("Set {}::StorageBackends to {}.", ns, config.storageBackends);
        UC_INFO("Set {}::BackendHealth to interval={}ms, timeout={}ms, window={}, threshold={}.",
                ns, config.backendHealth.healthCheckInterval.count(),
                config.backendHealth.healthCheckTimeout.count(),
                config.backendHealth.healthWindowSize, config.backendHealth.failureThreshold);
        UC_INFO("Set {}::DeviceId to {}.", ns, config.deviceId);
        UC_INFO("Set {}::TensorSize to {}.", ns, config.tensorSize);
        UC_INFO("Set {}::ShardSize to {}.", ns, config.shardSize);
        UC_INFO("Set {}::BlockSize to {}.", ns, config.blockSize);
        UC_INFO("Set {}::IoEngine to {}.", ns, config.ioEngine);
        UC_INFO("Set {}::IoDirect to {}.", ns, config.ioDirect);
        UC_INFO("Set {}::CpuAffinityCores to {}.", ns, config.cpuAffinityCores);
        UC_INFO("Set {}::DataTransConcurrency to {}.", ns, config.dataTransConcurrency);
        UC_INFO("Set {}::LookupConcurrency to {}.", ns, config.lookupConcurrency);
        UC_INFO("Set {}::OpenConcurrency to {}.", ns, config.openConcurrency);
        UC_INFO("Set {}::CommitConcurrency to {}.", ns, config.commitConcurrency);
        UC_INFO("Set {}::TimeoutMs to {}.", ns, config.timeoutMs);
        UC_INFO("Set {}::DataDirShardBytes to {}.", ns, config.dataDirShardBytes);
        UC_INFO("Set {}::HotnessTrackerEnable to {}.", ns,
                config.deviceId == -1 || config.posixHotnessEnable);
        UC_INFO("Set {}::HotnessConcurrency to {}.", ns, config.posixHotnessConcurrency);
        if (config.posixGcEnable) {
            UC_INFO("Set {}::PosixGcHeartbeatIntervalSec to {}.", ns,
                    config.posixGcHeartbeatIntervalSec);
            UC_INFO("Set {}::PosixGcStaleThresholdSec to {}.", ns, config.posixGcStaleThresholdSec);
        }
        if (config.posixGcEnable && config.posixCapacityGb > 0) {
            UC_INFO("Set {}::PosixGcEnable to {}.", ns, config.posixGcEnable);
            UC_INFO("Set {}::PosixCapacityGb to {}.", ns, config.posixCapacityGb);
            UC_INFO("Set {}::PosixGcRecyclePercent to {}.", ns, config.posixGcRecyclePercent);
            UC_INFO("Set {}::PosixGcPreciseMode to {}.", ns, config.posixGcPreciseMode);
            if (config.posixGcPreciseMode) {
                UC_INFO("Set {}::PosixGcCandidateExtraPercent to {}.", ns,
                        config.posixGcCandidateExtraPercent);
            }
            UC_INFO("Set {}::PosixGcConcurrency to {}.", ns, config.posixGcConcurrency);
            UC_INFO("Set {}::PosixGcCheckIntervalSec to {}.", ns, config.posixGcCheckIntervalSec);
            UC_INFO("Set {}::PosixGcTriggerThresholdRatio to {}.", ns,
                    config.posixGcTriggerThresholdRatio);
            UC_INFO("Set {}::PosixGcMaxRecycleCountPerShard to {}.", ns,
                    config.posixGcMaxRecycleCountPerShard);
            UC_INFO("Set {}::PosixGcShardSampleRatio to {}.", ns, config.posixGcShardSampleRatio);
            UC_INFO("Set {}::PosixGcTaskTimeoutMs to {}.", ns, config.posixGcTaskTimeoutMs);
            UC_INFO("Set {}::PosixGcCrossInstanceLock to {}.", ns, config.posixGcCrossInstanceLock);
        }
    }
};

}  // namespace UC::PosixStore

extern "C" UC::StoreV1* MakePosixStore() { return new UC::PosixStore::PosixStore(); }
