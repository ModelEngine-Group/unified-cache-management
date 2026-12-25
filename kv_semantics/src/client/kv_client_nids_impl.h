/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "key_resolver.h"
#include "kv_client.h"
#include "kv_types.h"
#include "nids/nids_library.h"
#include "spsc_ring_queue.h"

namespace kv {

// KvClient implementation backed by librdma.so loaded through dlopen.
//
// The NIDS ABI owns no context handle, so all instances in one process share a
// single global context (see nids::NidsContext). Each instance keeps its own
// task table and memory-region view. Submission runs on a dedicated worker to
// keep SubmitAsync non-blocking; Wait blocks on the ABI wait call, whose timeout
// is enforced inside librdma. The three consumer loops bind the configured
// device on their own threads; callers whose threads enter the library
// themselves (wait/check/register/destroy) own that binding for their threads.
class KvClientNidsImpl final : public KvClient {
public:
    KvClientNidsImpl();
    ~KvClientNidsImpl() override;

    Status Init(const KvClientConfig& config) override;
    Status Shutdown() override;

    Status QueryAsync(std::string kvns, const std::vector<CacheKey>& keys, TaskId& taskId,
                      const IoContext& options = {},
                      QueryMode queryMode = QueryMode::PREFIX) override;
    Status LoadAsync(std::string kvns, const std::vector<KVBuffer>& entries, TaskId& taskId,
                     const IoContext& options = {}) override;
    Status LoadAsyncWithConsistence(std::string kvns, const std::vector<KVBuffer>& entries,
                                    TaskId& taskId, const IoContext& options = {}) override;
    Status StoreAsync(std::string kvns, const std::vector<KVBuffer>& entries, TaskId& taskId,
                      const IoContext& options = {}) override;
    Status DeleteAsync(std::string kvns, const std::vector<CacheKey>& keys, TaskId& taskId,
                       const IoContext& options = {}) override;

    // Probes nids_kv_check for submitted tasks; never consumes the task.
    bool Check(TaskId taskId) override;
    Status Wait(TaskId taskId, std::uint64_t timeoutMs, TaskResult& result) override;
    Status GetFinished(const std::vector<TaskId>& taskIds,
                       std::vector<TaskResult>& results) override;

    Status RegisterRegions(const std::vector<MemoryRegion>& regions,
                           std::vector<RegisteredMemory>& registeredRegions) override;
    Status UnregisterRegions(const std::vector<RegisteredMemory>& registeredRegions) override;

private:
    enum class OpType : std::uint8_t { QUERY = 0, LOAD = 1, STORE = 2, DELETE = 3 };

    // One validated IO entry, already translated into NIDS arguments.
    struct Entry {
        std::uint64_t handle{0};
        std::uint64_t keyLow{0};
        std::uint64_t mrOffset{0};
        std::uint64_t storageOffset{0};
        std::uint32_t blockLength{0};
    };

    // One client request; it maps to at most one ABI task.
    struct Task {
        TaskId taskId{kInvalidTaskId};
        OpType opType{OpType::LOAD};
        std::uint32_t kvnsid{0};
        // QUERY with QueryMode::PREFIX: report the longest existing key prefix
        // (nids_kv_exist_prefix) instead of per-key flags.
        bool usePrefixExist{false};
        // LOAD 且为强一致读时置 true；决定 worker 选择哪个 ABI。
        bool integrityCheck{false};
        std::function<Status()> prerequisite;
        std::vector<Entry> entries;
        std::vector<std::uint64_t> keys;
        std::vector<Status> entryStatus;
        // The client submits one ABI task per request; batching inside the library
        // is its business, and the request size is capped by maxIoCount_.
        std::uint64_t nidsTaskId{kInvalidTaskId};
        Status dispatchStatus{Status::OK()};
        Status resultStatus{Status::OK()};
        std::optional<QueryResult> queryResult;
        bool claimed{false};
        bool submitted{false};
        bool completed{false};
        // Set when Wait gave up on the submission phase; the worker then drops the
        // task before touching the library instead of submitting it for nobody.
        bool abandoned{false};
        // Metrics timestamps: API entry, enqueue, worker pickup and completion.
        std::chrono::steady_clock::time_point submittedAt{};
        std::chrono::steady_clock::time_point enqueuedAt{};
        std::chrono::steady_clock::time_point processingStartedAt{};
        std::atomic_bool completionRecorded{false};
        // True when the task failed before any IO, so Wait returns the original
        // status instead of a synthesized PARTIAL_FAILED.
        bool directStatus{false};
        std::mutex mutex;
        std::condition_variable cv;
    };
    using TaskPtr = std::shared_ptr<Task>;

    // An ABI task its caller no longer waits for; the reaper consumes it so the
    // library slot is released promptly instead of at nids_kv_destroy.
    struct ReapRequest {
        std::uint64_t nidsTaskId{kInvalidTaskId};
        std::uint32_t count{0};
    };

    struct Region {
        std::uint64_t baseAddr{0};
        std::uint64_t size{0};
        std::uint32_t tokenId{0};
    };

    // Releases one activeWaiter slot when a library call returns, waking Shutdown.
    class WaiterScope {
    public:
        WaiterScope(std::mutex& mutex, std::condition_variable& cv, std::size_t& count)
            : mutex_(mutex), cv_(cv), count_(count)
        {
        }
        ~WaiterScope();
        WaiterScope(const WaiterScope&) = delete;
        WaiterScope& operator=(const WaiterScope&) = delete;

    private:
        std::mutex& mutex_;
        std::condition_variable& cv_;
        std::size_t& count_;
    };

    Status SubmitKeys(OpType opType, const std::string& kvns, const std::vector<CacheKey>& keys,
                      TaskId& taskId, const IoContext& options, QueryMode queryMode);
    Status SubmitEntries(OpType opType, const std::string& kvns,
                         const std::vector<KVBuffer>& entries, TaskId& taskId,
                         const IoContext& options, bool integrityCheck);
    // Resolves the request namespace; empty kvns falls back to the configured id.
    std::uint32_t ResolveKvnsid(const std::string& kvns) const;
    // Rejects requests above maxIoCount_; the client never splits a request.
    Status CheckIoCount(std::size_t count, const char* opName) const;
    // Translates one buffer into NIDS arguments, validating the registered region.
    Status BuildEntry(const KVBuffer& buffer, std::uint64_t keyLow, Entry& entry) const;
    Status Enqueue(const TaskPtr& task);

    void WorkerLoop();
    // Runs the synchronous exist/delete calls, keeping them off the submission path.
    void ControlLoop();
    // Consumes ABI tasks whose caller gave up, so NIDS resources are freed promptly
    // instead of lingering until nids_kv_destroy.
    void ReaperLoop();
    void Reap(const ReapRequest& request);
    void EnqueueReap(std::uint64_t nidsTaskId, std::uint32_t count);
    // Returns whether the op is a synchronous control call (query/delete).
    static bool IsControlOp(OpType opType);
    void ProcessTask(const TaskPtr& task);
    void ProcessKeyTask(const TaskPtr& task);
    void ProcessEntryTask(const TaskPtr& task);
    // Runs the per-request prerequisite once; returns its status or INTERNAL_ERROR.
    Status RunPrerequisite(const TaskPtr& task) const;
    // Completes the task without IO, statuses set to the failure.
    void CompleteWithError(const TaskPtr& task, const Status& status);

    TaskPtr FindTask(TaskId taskId) const;
    void RemoveTask(TaskId taskId);
    // True once Wait abandoned the task during the submission phase.
    bool IsAbandoned(const TaskPtr& task) const;
    // kv_client_* metrics: the same names the ASU backend publishes, so dashboards
    // keep working when the backend is switched.
    void RecordSubmitMetrics(OpType opType, std::size_t entryCount, const Status& status) const;
    void RecordWaitMetrics(const Status& status, const Status& resultStatus) const;
    void RecordCompletionMetrics(const TaskPtr& task) const;
    Status BuildResult(const TaskPtr& task, TaskResult& result) const;
    // Blocks on nids_kv_wait for the task's ABI task and writes entry statuses back.
    Status WaitTask(const TaskPtr& task, Status& resultStatus);

    Status NotInitialized() const;

    std::atomic_bool initialized_{false};
    KvClientConfig config_;
    nids::NidsApi api_{};
    std::unique_ptr<KeyResolver> keyResolver_;
    std::uint32_t configuredNamespaceId_{0};
    // Device id the consumer loops bind at thread start (nids.device_id fallback chain; -1 skips).
    std::int32_t loopDeviceId_{-1};
    // Upper bound on IOs per request (nids.max_io_count, default 4096).
    std::size_t maxIoCount_{4096};
    // How long Shutdown waits for callers stuck inside nids_kv_wait.
    std::uint64_t shutdownWaiterTimeoutMs_{5000};

    // producerMu_ serializes submission with the shutdown boundary.
    std::mutex producerMu_;
    std::condition_variable workerCv_;
    SpscRingQueue<TaskPtr> taskQueue_;
    std::atomic_bool stopWorker_{true};
    std::thread worker_;
    // query/delete are synchronous ABI calls, so they get their own consumer and
    // queue; a slow control call then cannot delay an IO submission behind it.
    std::condition_variable controlCv_;
    SpscRingQueue<TaskPtr> controlQueue_;
    std::thread controlWorker_;
    // Abandoned-but-submitted ABI tasks are waited here, off both submission threads.
    std::condition_variable reapCv_;
    SpscRingQueue<ReapRequest> reapQueue_;
    std::thread reapWorker_;
    std::atomic_bool stopReaper_{true};

    mutable std::mutex tasksMu_;
    std::unordered_map<TaskId, TaskPtr> tasks_;

    // waitersMu_ counts threads inside a library call (Wait probes and Check) so
    // Shutdown never destroys the process-wide context underneath them.
    std::mutex waitersMu_;
    std::condition_variable waitersCv_;
    std::size_t activeWaiters_{0};
    bool acceptingWaiters_{false};

    mutable std::mutex regionMu_;
    std::unordered_map<MRHandle, Region> regions_;

    // Per-namespace block sizes from config.namespaceValueSizes, keyed by kvns id; used to
    // fill QueryResult::valueSizes for query requests.
    std::unordered_map<std::uint32_t, std::size_t> valueSizesByKvnsid_;
};

}  // namespace kv
