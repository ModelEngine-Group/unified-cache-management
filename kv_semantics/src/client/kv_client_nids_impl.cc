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
#include "kv_client_nids_impl.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include "device.h"
#include "kv_metrics/metrics.h"
#include "logger.h"
#include "parser_common.h"
#include "status_utils.h"

namespace kv {

namespace {

// Only the HBM base address is aligned. The registered extent is the allocation's exact size.
constexpr std::uint64_t kRegionAddressAlignment = 512;
constexpr const char* kRequestCanceled = "nids request canceled after a failure";
// Default cap on IOs per request; the client never splits a request itself.
constexpr std::size_t kDefaultMaxIoCount = 4096;
// How long Shutdown waits for callers blocked inside nids_kv_wait to return.
constexpr std::uint64_t kDefaultShutdownWaiterTimeoutMs = 5000;
// Upper bound for the client-side submission wait; only guards against clock
// overflow when a caller passes an absurd timeout.
constexpr std::uint64_t kMaxSubmissionWaitMs = 60 * 60 * 1000;
// Usable slots in the reap queue; abandoned tasks are rare, and an overflow only
// defers the wait to nids_kv_destroy.
constexpr std::size_t kReapQueueCapacity = 64;

// ACL 的当前设备是按线程绑定的。NIDS 的 worker/control/reaper 线程必须各自
// 绑定一次；device_id<0 时沿用当前线程设备，没有则回退到 0（与 librdma 在
// 调用方没有 ACL 上下文时的默认设备一致）。
void BindLoopThreadDevice(runtime::Device& device, std::int32_t configuredDeviceId,
                          const char* loopName)
{
    std::int32_t deviceId = configuredDeviceId;
    if (deviceId < 0) {
        const auto initStatus = device.Init();
        if (!initStatus.ok()) {
            throw std::runtime_error(std::string(loopName) +
                                     " cannot initialize ACL: " + initStatus.message);
        }
        deviceId = device.CurrentDeviceId();
        if (deviceId < 0) { deviceId = 0; }
    }
    const auto status = device.Setup(deviceId);
    if (!status.ok()) {
        throw std::runtime_error(std::string(loopName) + " cannot bind device " +
                                 std::to_string(deviceId) + ": " + status.message);
    }
}

std::uint64_t KeyLow(const BinaryKey& key)
{
    std::uint64_t value = 0;
    for (std::size_t index = 0; index < key.size(); ++index) {
        value |= static_cast<std::uint64_t>(key[index]) << (8 * index);
    }
    return value;
}

bool ParseInt32(const std::string& text, std::int32_t& value)
{
    try {
        std::size_t consumed{0};
        const auto parsed = std::stoll(text, &consumed, 0);
        if (consumed != text.size() || parsed < std::numeric_limits<std::int32_t>::min() ||
            parsed > std::numeric_limits<std::int32_t>::max()) {
            return false;
        }
        value = static_cast<std::int32_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

KvClientNidsImpl::KvClientNidsImpl() = default;
KvClientNidsImpl::~KvClientNidsImpl() { (void)Shutdown(); }

Status KvClientNidsImpl::NotInitialized() const
{
    return Status::Error(StatusCode::NOT_INITIALIZED, "nids client is not initialized");
}

Status KvClientNidsImpl::Init(const KvClientConfig& config)
{
    if (initialized_.load()) {
        return Status::Error(StatusCode::RESOURCE_BUSY, "nids client has already been initialized");
    }
    if (config.transportConfigs.size() > 1) {
        KV_WARN("NIDS ignores {} transport configs; routing comes from the endpoint config file",
                config.transportConfigs.size());
    }

    const auto& attrs = config.attrs;
    const auto mainConfigPath = GetAttr(attrs, {"nids.main_config_path", "nids_main_config_path"});
    if (mainConfigPath.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "nids.main_config_path is required by the NIDS backend");
    }
    const auto endpointConfigPath =
        GetAttr(attrs, {"nids.endpoint_config_path", "nids_endpoint_config_path"});
    const auto agentConfigPath =
        GetAttr(attrs, {"nids.agent_config_path", "nids_agent_config_path"});
    const auto libraryPath = GetAttr(attrs, {"nids.library_path", "nids_library_path"});

    std::int32_t deviceId = -1;
    const auto deviceAttr = GetAttr(attrs, {"nids.device_id", "nids_device_id"});
    if (!deviceAttr.empty()) {
        if (!ParseInt32(deviceAttr, deviceId)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid nids.device_id='" + deviceAttr + "'");
        }
    } else if (!config.transportConfigs.empty()) {
        deviceId = config.transportConfigs.front().deviceId;
    }

    std::size_t maxIoCount = kDefaultMaxIoCount;
    const auto ioCountAttr = GetAttr(attrs, {"nids.max_io_count", "nids_max_io_count"});
    if (!ioCountAttr.empty()) {
        const auto parsed = ParseConfigUint64(ioCountAttr, 0);
        if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid nids.max_io_count='" + ioCountAttr + "', expected 1.." +
                                     std::to_string(std::numeric_limits<std::uint32_t>::max()));
        }
        maxIoCount = static_cast<std::size_t>(parsed);
    }

    std::uint64_t shutdownWaiterTimeoutMs = kDefaultShutdownWaiterTimeoutMs;
    const auto shutdownWaiterAttr =
        GetAttr(attrs, {"nids.shutdown_waiter_timeout_ms", "nids_shutdown_waiter_timeout_ms"});
    if (!shutdownWaiterAttr.empty()) {
        const auto parsed = ParseConfigUint64(shutdownWaiterAttr, 0);
        if (parsed == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid nids.shutdown_waiter_timeout_ms='" + shutdownWaiterAttr +
                                     "', expected a positive number of milliseconds");
        }
        shutdownWaiterTimeoutMs = parsed;
    }

    std::uint32_t configuredNamespaceId = 0;
    const auto nsAttr = GetAttr(attrs, {"nids.kv_ns_id", "nids_kv_ns_id"});
    if (!nsAttr.empty()) {
        configuredNamespaceId = ParseConfigUint32(nsAttr, 0);
    } else if (!config.transportConfigs.empty()) {
        const auto& transportAttrs = config.transportConfigs.front().attrs;
        auto iter = transportAttrs.find("kv_ns_id");
        if (iter != transportAttrs.end()) {
            configuredNamespaceId = ParseConfigUint32(iter->second, 0);
        }
    }

    // Everything that can fail is validated before the process-wide context is
    // acquired, so a rejected configuration cannot leave a stray reference.
    NidsKvInitConfig initConfig{};
    initConfig.struct_size = static_cast<std::uint32_t>(sizeof(NidsKvInitConfig));
    initConfig.version = NID_KV_ABI_VERSION;
    initConfig.main_config_path = mainConfigPath.c_str();
    initConfig.endpoint_config_path =
        endpointConfigPath.empty() ? nullptr : endpointConfigPath.c_str();
    initConfig.agent_config_path = agentConfigPath.empty() ? nullptr : agentConfigPath.c_str();
    initConfig.device_id = deviceId;

    const auto configKey = mainConfigPath + "|" + endpointConfigPath + "|" + agentConfigPath + "|" +
                           std::to_string(deviceId);
    auto& context = nids::NidsContext::Instance();
    auto status = context.Acquire(libraryPath, initConfig, configKey);
    if (!status.ok()) { return status; }
    api_ = context.api();

    keyResolver_ = CreateDefaultKeyResolver(config.keyResolution, configuredNamespaceId);
    configuredNamespaceId_ = configuredNamespaceId;
    loopDeviceId_ = deviceId;
    maxIoCount_ = maxIoCount;
    shutdownWaiterTimeoutMs_ = shutdownWaiterTimeoutMs;

    valueSizesByKvnsid_.clear();
    for (const auto& [namespaceName, bytes] : config.namespaceValueSizes) {
        const auto [iter, inserted] =
            valueSizesByKvnsid_.emplace(HashNamespace(namespaceName), bytes);
        if (!inserted && iter->second != bytes) {
            (void)context.Release();
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "namespace hash collision with conflicting sizes: " + namespaceName);
        }
    }

    config_ = config;
    const auto queueDepth =
        std::max<std::size_t>(2, static_cast<std::size_t>(config.maxInflightTasks));
    taskQueue_.Setup(queueDepth + 1);
    controlQueue_.Setup(queueDepth + 1);
    reapQueue_.Setup(kReapQueueCapacity + 1);
    stopWorker_.store(false, std::memory_order_release);
    stopReaper_.store(false, std::memory_order_release);
    worker_ = std::thread(&KvClientNidsImpl::WorkerLoop, this);
    controlWorker_ = std::thread(&KvClientNidsImpl::ControlLoop, this);
    reapWorker_ = std::thread(&KvClientNidsImpl::ReaperLoop, this);
    {
        std::lock_guard<std::mutex> lock{waitersMu_};
        acceptingWaiters_ = true;
    }
    initialized_.store(true);

    KV_INFO(
        "KVClient[NIDS] initialized: client_id={}, library={}, main_config={}, device_id={}, "
        "max_io_count={}, client_wait_timeout_ms={} (unused: librdma times the wait)",
        config_.clientId, context.loadedPath(), mainConfigPath, deviceId, maxIoCount,
        config.defaultWaitTimeoutMs);
    return Status::OK();
}

Status KvClientNidsImpl::Shutdown()
{
    if (!initialized_.load()) { return Status::OK(); }
    initialized_.store(false);
    {
        std::lock_guard<std::mutex> lock{waitersMu_};
        acceptingWaiters_ = false;
    }
    {
        std::lock_guard<std::mutex> lock{producerMu_};
        stopWorker_.store(true, std::memory_order_release);
    }
    workerCv_.notify_all();
    controlCv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
    if (controlWorker_.joinable()) { controlWorker_.join(); }

    TaskPtr pending;
    while (taskQueue_.TryPop(pending)) {}
    while (controlQueue_.TryPop(pending)) {}

    // Stop the reaper before the library context goes away; anything still queued is
    // consumed by the loop's drain path.
    {
        std::lock_guard<std::mutex> lock{producerMu_};
        stopReaper_.store(true, std::memory_order_release);
    }
    reapCv_.notify_all();
    if (reapWorker_.joinable()) { reapWorker_.join(); }
    {
        // Tasks left in the table may still be waited on by a caller: complete them
        // instead of dropping the entry, otherwise that Wait would block forever.
        std::vector<TaskPtr> outstanding;
        {
            std::lock_guard<std::mutex> lock{tasksMu_};
            outstanding.reserve(tasks_.size());
            for (const auto& item : tasks_) { outstanding.emplace_back(item.second); }
            tasks_.clear();
        }
        const auto canceled = Status::Error(StatusCode::CANCELED, "nids client was shut down");
        for (const auto& task : outstanding) {
            {
                std::lock_guard<std::mutex> lock{task->mutex};
                std::fill(task->entryStatus.begin(), task->entryStatus.end(), canceled);
                task->resultStatus = canceled;
                task->submitted = true;
                task->completed = true;
            }
            task->cv.notify_all();
        }
    }
    {
        // A caller blocked inside nids_kv_wait still uses the global context, so
        // destroying it here would free state underneath that call. Waiters are
        // counted; when they do not drain in time the context is left alive on
        // purpose, because leaking it is safer than a use-after-free.
        std::unique_lock<std::mutex> lock{waitersMu_};
        if (activeWaiters_ != 0) {
            const bool drained = waitersCv_.wait_for(
                lock,
                std::chrono::milliseconds{static_cast<std::int64_t>(shutdownWaiterTimeoutMs_)},
                [this] { return activeWaiters_ == 0; });
            if (!drained) {
                KV_ERROR(
                    "NIDS shutdown left the library context alive: {} caller(s) still inside "
                    "nids_kv_wait after {} ms",
                    activeWaiters_, shutdownWaiterTimeoutMs_);
                lock.unlock();
                std::lock_guard<std::mutex> regionLock{regionMu_};
                regions_.clear();
                return Status::Error(
                    StatusCode::RESOURCE_BUSY,
                    "nids shutdown skipped nids_kv_destroy because callers are still waiting");
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock{regionMu_};
        regions_.clear();
    }
    // keyResolver_ stays alive until the destructor: a submitter that raced past
    // the initialized check may still be inside Resolve.

    // Registered regions have no per-region release in this ABI; destroying the
    // last context reference reclaims them together with any unreaped tasks.
    return nids::NidsContext::Instance().Release();
}

KvClientNidsImpl::WaiterScope::~WaiterScope()
{
    {
        std::lock_guard<std::mutex> lock{mutex_};
        --count_;
        if (count_ != 0) { return; }
    }
    cv_.notify_all();
}

std::uint32_t KvClientNidsImpl::ResolveKvnsid(const std::string& kvns) const
{
    if (kvns.empty()) { return configuredNamespaceId_; }
    return HashNamespace(kvns);
}

Status KvClientNidsImpl::CheckIoCount(std::size_t count, const char* opName) const
{
    // The client never splits a request: batching belongs to the library, and the
    // caller is expected to keep one submission within the configured cap.
    if (count <= maxIoCount_) { return Status::OK(); }
    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         std::string{opName} + " received " + std::to_string(count) +
                             " IOs, above nids.max_io_count=" + std::to_string(maxIoCount_) +
                             "; the client does not split requests, submit smaller batches");
}

Status KvClientNidsImpl::BuildEntry(const KVBuffer& buffer, std::uint64_t keyLow,
                                    Entry& entry) const
{
    const auto& region = buffer.buffer.region;
    if (region.size == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "entry region size must be nonzero");
    }
    // Block length passes through as-is: the 512 multiple is the library's own
    // contract, not a client-side one, so no client change is needed when the
    // library relaxes it.
    if (region.size > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "entry region size exceeds the uint32 block length");
    }

    Region registered;
    {
        std::lock_guard<std::mutex> lock{regionMu_};
        const auto iter = regions_.find(buffer.buffer.handle);
        if (iter == regions_.end()) {
            return Status::Error(StatusCode::BUFFER_NOT_REGISTERED,
                                 "buffer handle " + std::to_string(buffer.buffer.handle) +
                                     " is not registered with the nids client");
        }
        registered = iter->second;
    }

    if (region.addr < registered.baseAddr || region.addr - registered.baseAddr > registered.size) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "entry address precedes or exceeds its registered region");
    }
    const auto mrOffset = region.addr - registered.baseAddr;
    if (region.size > registered.size - mrOffset) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "entry exceeds its registered region: mr_offset=" +
                                 std::to_string(mrOffset) + " size=" + std::to_string(region.size) +
                                 " region_size=" + std::to_string(registered.size));
    }

    entry.handle = buffer.buffer.handle;
    entry.keyLow = keyLow;
    entry.mrOffset = mrOffset;
    entry.storageOffset = buffer.offset;
    entry.blockLength = static_cast<std::uint32_t>(region.size);
    return Status::OK();
}

Status KvClientNidsImpl::SubmitEntries(OpType opType, const std::string& kvns,
                                       const std::vector<KVBuffer>& entries, TaskId& taskId,
                                       const IoContext& options, bool integrityCheck)
{
    taskId = kInvalidTaskId;
    if (!initialized_.load()) { return NotInitialized(); }
    const auto countStatus = CheckIoCount(entries.size(), "load/store");
    if (!countStatus.ok()) { return countStatus; }

    auto task = std::make_shared<Task>();
    task->opType = opType;
    task->integrityCheck = integrityCheck;
    task->submittedAt = std::chrono::steady_clock::now();
    task->kvnsid = ResolveKvnsid(kvns);
    task->prerequisite = options.prerequisite;
    task->entries.reserve(entries.size());
    for (const auto& buffer : entries) {
        ResolvedCacheKey resolved;
        auto status = keyResolver_->Resolve(buffer.key, kvns, resolved);
        if (!status.ok()) { return status; }
        Entry entry;
        status = BuildEntry(buffer, KeyLow(resolved.keyBytes), entry);
        if (!status.ok()) { return status; }
        task->entries.emplace_back(entry);
    }
    task->entryStatus.assign(task->entries.size(), Status::OK());
    task->taskId = nids::NidsContext::Instance().NextTaskId();

    const auto status = Enqueue(task);
    RecordSubmitMetrics(opType, entries.size(), status);
    if (!status.ok()) { return status; }
    taskId = task->taskId;
    return Status::OK();
}

Status KvClientNidsImpl::SubmitKeys(OpType opType, const std::string& kvns,
                                    const std::vector<CacheKey>& keys, TaskId& taskId,
                                    const IoContext& options, QueryMode queryMode)
{
    taskId = kInvalidTaskId;
    if (!initialized_.load()) { return NotInitialized(); }
    const auto countStatus = CheckIoCount(keys.size(), "query/delete");
    if (!countStatus.ok()) { return countStatus; }
    // existPrefix is an optional library symbol; reject prefix queries up front so a
    // request can never enqueue into a worker that would have to fail without a code.
    if (opType == OpType::QUERY && queryMode == QueryMode::PREFIX && api_.existPrefix == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "prefix exist is requested but the loaded library does not export "
                             "nids_kv_exist_prefix");
    }
    // NIDS exposes no reversed query ABI; reject it up front instead of silently
    // degrading to a per-key exact query.
    if (opType == OpType::QUERY && queryMode == QueryMode::REVERSED) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "reversed query mode is not supported by the NIDS backend");
    }

    auto task = std::make_shared<Task>();
    task->opType = opType;
    task->usePrefixExist = opType == OpType::QUERY && queryMode == QueryMode::PREFIX;
    task->submittedAt = std::chrono::steady_clock::now();
    task->kvnsid = ResolveKvnsid(kvns);
    task->prerequisite = options.prerequisite;
    task->keys.reserve(keys.size());
    for (const auto& key : keys) {
        ResolvedCacheKey resolved;
        auto status = keyResolver_->Resolve(key, kvns, resolved);
        if (!status.ok()) { return status; }
        task->keys.emplace_back(KeyLow(resolved.keyBytes));
    }
    task->entryStatus.assign(task->keys.size(), Status::OK());
    task->taskId = nids::NidsContext::Instance().NextTaskId();

    const auto status = Enqueue(task);
    RecordSubmitMetrics(opType, keys.size(), status);
    if (!status.ok()) { return status; }
    taskId = task->taskId;
    return Status::OK();
}

bool KvClientNidsImpl::IsControlOp(OpType opType)
{
    return opType == OpType::QUERY || opType == OpType::DELETE;
}

Status KvClientNidsImpl::Enqueue(const TaskPtr& task)
{
    {
        std::lock_guard<std::mutex> lock{tasksMu_};
        tasks_.emplace(task->taskId, task);
    }
    {
        std::lock_guard<std::mutex> lock{producerMu_};
        if (stopWorker_.load(std::memory_order_acquire)) {
            RemoveTask(task->taskId);
            return NotInitialized();
        }
        const bool control = IsControlOp(task->opType);
        auto& queue = control ? controlQueue_ : taskQueue_;
        // Stamped before TryPush: the consumer may read it as soon as the release
        // store inside the queue lands.
        task->enqueuedAt = std::chrono::steady_clock::now();
        if (!queue.TryPush(TaskPtr{task})) {
            RemoveTask(task->taskId);
            return Status::Error(StatusCode::RESOURCE_BUSY, "nids client task queue is full");
        }
        if (control) {
            controlCv_.notify_one();
        } else {
            workerCv_.notify_one();
        }
    }
    if (metrics::IsEnabled()) {
        metrics::UpdateStats(
            KV_METRIC("kv_client_task_enqueue_duration_seconds"),
            std::chrono::duration<double>(task->enqueuedAt - task->submittedAt).count());
    }
    return Status::OK();
}

Status KvClientNidsImpl::QueryAsync(std::string kvns, const std::vector<CacheKey>& keys,
                                    TaskId& taskId, const IoContext& options, QueryMode queryMode)
{
    return SubmitKeys(OpType::QUERY, kvns, keys, taskId, options, queryMode);
}

Status KvClientNidsImpl::DeleteAsync(std::string kvns, const std::vector<CacheKey>& keys,
                                     TaskId& taskId, const IoContext& options)
{
    return SubmitKeys(OpType::DELETE, kvns, keys, taskId, options, QueryMode::EXACT);
}

Status KvClientNidsImpl::LoadAsync(std::string kvns, const std::vector<KVBuffer>& entries,
                                   TaskId& taskId, const IoContext& options)
{
    return SubmitEntries(OpType::LOAD, kvns, entries, taskId, options, false);
}

Status KvClientNidsImpl::LoadAsyncWithConsistence(std::string kvns,
                                                  const std::vector<KVBuffer>& entries,
                                                  TaskId& taskId, const IoContext& options)
{
    taskId = kInvalidTaskId;
    if (api_.getBatchIntegrity == nullptr) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "strong-consistency read is requested but the loaded librdma does not export "
            "nids_kv_get_batch_integrity");
    }
    return SubmitEntries(OpType::LOAD, kvns, entries, taskId, options, true);
}

Status KvClientNidsImpl::StoreAsync(std::string kvns, const std::vector<KVBuffer>& entries,
                                    TaskId& taskId, const IoContext& options)
{
    return SubmitEntries(OpType::STORE, kvns, entries, taskId, options, false);
}

void KvClientNidsImpl::WorkerLoop()
{
    runtime::Device device;
    BindLoopThreadDevice(device, loopDeviceId_, "NIDS worker loop");
    auto handler = [this](TaskPtr task) {
        if (task != nullptr) { ProcessTask(task); }
    };
    taskQueue_.ConsumerLoop(stopWorker_, producerMu_, workerCv_, handler);
    TaskPtr task;
    while (taskQueue_.TryPop(task)) {
        if (task != nullptr) { ProcessTask(task); }
    }
}

void KvClientNidsImpl::ControlLoop()
{
    // exist/delete are synchronous ABI calls; running them here keeps a slow control
    // call from holding up the put_batch/get_batch submissions on the other thread.
    runtime::Device device;
    BindLoopThreadDevice(device, loopDeviceId_, "NIDS control loop");
    auto handler = [this](TaskPtr task) {
        if (task != nullptr) { ProcessTask(task); }
    };
    controlQueue_.ConsumerLoop(stopWorker_, producerMu_, controlCv_, handler);
    TaskPtr task;
    while (controlQueue_.TryPop(task)) {
        if (task != nullptr) { ProcessTask(task); }
    }
}

void KvClientNidsImpl::ReaperLoop()
{
    // Waiting an abandoned task returns its stripe to the library; doing it here keeps
    // both submission threads clean. The loop drains leftovers after stop is set, so
    // nothing queued is postponed to shutdown.
    runtime::Device device;
    BindLoopThreadDevice(device, loopDeviceId_, "NIDS reap loop");
    auto handler = [this](ReapRequest request) { Reap(request); };
    reapQueue_.ConsumerLoop(stopReaper_, producerMu_, reapCv_, handler);
    ReapRequest pending;
    while (reapQueue_.TryPop(pending)) { Reap(pending); }
}

void KvClientNidsImpl::Reap(const ReapRequest& request)
{
    if (request.nidsTaskId == kInvalidTaskId || request.count == 0) { return; }
    std::vector<std::uint8_t> statuses(request.count, 0);
    std::uint32_t outCount = 0;
    const auto code =
        api_.wait(request.nidsTaskId, NID_KV_WAIT_BLOCK, statuses.data(), request.count, &outCount);
    if (code != NIDS_KV_SUCCESS) {
        KV_DEBUG("reaping abandoned nids task {} failed: {}", request.nidsTaskId,
                 nids::NidsContext::Instance().ErrorString(code));
    }
}

void KvClientNidsImpl::EnqueueReap(std::uint64_t nidsTaskId, std::uint32_t count)
{
    if (nidsTaskId == kInvalidTaskId || count == 0) { return; }
    {
        std::lock_guard<std::mutex> lock{producerMu_};
        // Once the reaper is stopping, nids_kv_destroy reclaims whatever is left.
        if (stopReaper_.load(std::memory_order_acquire)) { return; }
        if (!reapQueue_.TryPush(ReapRequest{nidsTaskId, count})) {
            KV_WARN("NIDS reap queue is full; nids task {} waits until shutdown", nidsTaskId);
            return;
        }
    }
    reapCv_.notify_one();
}

void KvClientNidsImpl::ProcessTask(const TaskPtr& task)
{
    task->processingStartedAt = std::chrono::steady_clock::now();
    if (metrics::IsEnabled()) {
        metrics::UpdateStats(
            KV_METRIC("kv_client_task_queue_duration_seconds"),
            std::chrono::duration<double>(task->processingStartedAt - task->enqueuedAt).count());
    }
    // Wait gave up on this task: skip the prerequisite and the library call entirely.
    if (IsAbandoned(task)) { return; }
    const auto prerequisiteStatus = RunPrerequisite(task);
    if (!prerequisiteStatus.ok()) {
        CompleteWithError(task, prerequisiteStatus);
        return;
    }
    if (IsControlOp(task->opType)) {
        ProcessKeyTask(task);
    } else {
        ProcessEntryTask(task);
    }
}

Status KvClientNidsImpl::RunPrerequisite(const TaskPtr& task) const
{
    if (!task->prerequisite) { return Status::OK(); }
    try {
        return task->prerequisite();
    } catch (const std::exception& error) {
        return Status::Error(StatusCode::INTERNAL_ERROR, error.what());
    } catch (...) {
        return Status::Error(StatusCode::INTERNAL_ERROR, "prerequisite callback threw");
    }
}

void KvClientNidsImpl::CompleteWithError(const TaskPtr& task, const Status& status)
{
    {
        std::lock_guard<std::mutex> lock{task->mutex};
        std::fill(task->entryStatus.begin(), task->entryStatus.end(), status);
        task->resultStatus = status;
        task->directStatus = true;
        task->submitted = true;
        task->completed = true;
    }
    task->cv.notify_all();
    KV_ERROR("ASU nids task failed without IO: client_task_id={} code={} message={}", task->taskId,
             static_cast<int>(status.code), status.message);
}

void KvClientNidsImpl::ProcessKeyTask(const TaskPtr& task)
{
    const std::size_t total = task->keys.size();
    const bool isQuery = task->opType == OpType::QUERY;
    std::vector<Status> statuses(total, Status::OK());
    QueryResult queryResult;
    // 前缀查询不展开位图：后端只返回前缀长度，不伪造逐 key 结果
    if (isQuery && !task->usePrefixExist) { queryResult.exists.assign(total, 0); }
    Status resultStatus = Status::OK();

    if (total != 0) {
        const auto count = static_cast<std::uint32_t>(total);
        std::vector<NidsKvBlockKey> blockKeys(total);
        std::vector<std::uint8_t> flags(total, 0);
        for (std::size_t index = 0; index < total; ++index) {
            blockKeys[index].key_low = task->keys[index];
            blockKeys[index].key_high = 0;
        }
        // The prerequisite may have taken a while; drop the task if Wait gave up.
        if (IsAbandoned(task)) { return; }

        std::int32_t code = NIDS_KV_SUCCESS;
        std::uint32_t deletedCount = 0;
        // API 名进错误消息：prefix 模式失败时按 nids_kv_exist_prefix 报，便于对端定位
        const char* queryApiName = "nids_kv_exist";
        const auto sendStartedAt = std::chrono::steady_clock::now();
        if (metrics::IsEnabled()) {
            metrics::UpdateStats(
                KV_METRIC("kv_client_task_process_duration_seconds"),
                std::chrono::duration<double>(sendStartedAt - task->processingStartedAt).count());
        }
        if (isQuery) {
            if (task->usePrefixExist) {
                queryApiName = "nids_kv_exist_prefix";
                std::uint64_t hitCount = 0;
                code = api_.existPrefix(task->kvnsid, blockKeys.data(), count, &hitCount);
                if (code == NIDS_KV_SUCCESS) {
                    // The backend reports only the prefix length; pass it straight through
                    // without expanding a per-key bitmap (nothing downstream consumes one).
                    // Out-of-range lengths surface as invalid at the consumers, not clamped
                    // here.
                    queryResult.matchedKeyCount = static_cast<std::uint32_t>(hitCount);
                }
            } else {
                code = api_.exist(task->kvnsid, blockKeys.data(), count, flags.data());
            }
        } else {
            code = api_.remove(task->kvnsid, blockKeys.data(), count, flags.data(), &deletedCount);
        }
        if (metrics::IsEnabled()) {
            metrics::UpdateStats(
                KV_METRIC("kv_client_task_send_duration_seconds"),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - sendStartedAt)
                    .count());
        }
        if (code != NIDS_KV_SUCCESS) {
            resultStatus =
                Status::Error(nids::MapNidsError(code),
                              std::string(isQuery ? queryApiName : "nids_kv_delete") +
                                  " failed: " + nids::NidsContext::Instance().ErrorString(code) +
                                  ", entries=" + std::to_string(count) +
                                  " kvnsid=" + std::to_string(task->kvnsid));
            statuses[0] = resultStatus;
            for (std::size_t index = 1; index < total; ++index) {
                statuses[index] = Status::Error(StatusCode::CANCELED, kRequestCanceled);
            }
        } else if (!isQuery || !task->usePrefixExist) {
            // 只折精确查询与删除；前缀查询成功路径无逐 key 结果可折，statuses 维持构造占位
            for (std::size_t index = 0; index < total; ++index) {
                if (isQuery) {
                    queryResult.exists[index] = flags[index] == 0 ? 0 : 1;
                    statuses[index] =
                        flags[index] == 0
                            ? Status::Error(StatusCode::ENTRY_KEY_NOT_EXIST, "key not exist")
                            : Status::Error(StatusCode::ENTRY_KEY_EXIST, "key exist");
                } else {
                    statuses[index] =
                        flags[index] == 0
                            ? Status::Error(StatusCode::ENTRY_DELETE_FAILED, "delete failed")
                            : Status::OK();
                    if (!statuses[index].ok() && resultStatus.ok()) {
                        // A delete that left keys behind is a partial failure, matching
                        // how a rejected entry surfaces on the ASU transport path.
                        resultStatus = Status::Error(StatusCode::PARTIAL_FAILED,
                                                     "one or more nids deletes failed");
                    }
                }
            }
        }
    }

    if (isQuery) {
        if (!task->usePrefixExist) {
            // Exact mode counts leading hits from the bitmap; the prefix path assigned
            // matchedKeyCount straight from the backend-reported length above.
            queryResult.matchedKeyCount = 0;
            for (const auto exists : queryResult.exists) {
                if (exists == 0) { break; }
                ++queryResult.matchedKeyCount;
            }
        }
        queryResult.valueSizes.clear();
        if (!valueSizesByKvnsid_.empty()) {
            queryResult.valueSizes.reserve(total);
            for (std::size_t index = 0; index < total; ++index) {
                const auto iter = valueSizesByKvnsid_.find(task->kvnsid);
                queryResult.valueSizes.emplace_back(
                    iter == valueSizesByKvnsid_.end() ? 0 : iter->second);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock{task->mutex};
        task->entryStatus = std::move(statuses);
        if (isQuery) { task->queryResult = std::move(queryResult); }
        task->resultStatus = resultStatus;
        task->submitted = true;
        task->completed = true;
    }
    task->cv.notify_all();

    if (!resultStatus.ok()) {
        KV_ERROR("ASU nids key task failed: client_task_id={} op={} code={} message={}",
                 task->taskId, isQuery ? "query" : "delete", static_cast<int>(resultStatus.code),
                 resultStatus.message);
    }
}

void KvClientNidsImpl::ProcessEntryTask(const TaskPtr& task)
{
    const std::size_t total = task->entries.size();
    Status failure = Status::OK();

    if (total != 0) {
        const auto count = static_cast<std::uint32_t>(total);
        std::vector<std::uint64_t> handles(total);
        std::vector<NidsKvBlockKey> blockKeys(total);
        std::vector<std::uint64_t> mrOffsets(total);
        std::vector<std::uint64_t> storageOffsets(total);
        std::vector<std::uint64_t> blockLengths(total);
        for (std::size_t index = 0; index < total; ++index) {
            const auto& entry = task->entries[index];
            handles[index] = entry.handle;
            blockKeys[index].key_low = entry.keyLow;
            blockKeys[index].key_high = 0;
            mrOffsets[index] = entry.mrOffset;
            storageOffsets[index] = entry.storageOffset;
            blockLengths[index] = entry.blockLength;
        }
        // The prerequisite may have taken a while; drop the task if Wait gave up.
        if (IsAbandoned(task)) { return; }

        const auto nidsTaskId = nids::NidsContext::Instance().NextTaskId();
        const auto sendStartedAt = std::chrono::steady_clock::now();
        if (metrics::IsEnabled()) {
            metrics::UpdateStats(
                KV_METRIC("kv_client_task_process_duration_seconds"),
                std::chrono::duration<double>(sendStartedAt - task->processingStartedAt).count());
        }
        const auto getFn = task->integrityCheck ? api_.getBatchIntegrity : api_.getBatch;
        const auto code =
            task->opType == OpType::LOAD
                ? getFn(nidsTaskId, task->kvnsid, handles.data(), blockKeys.data(),
                        mrOffsets.data(), storageOffsets.data(), blockLengths.data(), count)
                : api_.putBatch(nidsTaskId, task->kvnsid, handles.data(), blockKeys.data(),
                                mrOffsets.data(), storageOffsets.data(), blockLengths.data(),
                                count);
        if (metrics::IsEnabled()) {
            metrics::UpdateStats(
                KV_METRIC("kv_client_task_send_duration_seconds"),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - sendStartedAt)
                    .count());
        }
        if (code == NIDS_KV_SUCCESS) {
            bool abandonedDuringSubmit = false;
            {
                std::lock_guard<std::mutex> lock{task->mutex};
                // Publish the ID and submitted flag together so Wait cannot time out
                // after we have assigned it responsibility for consuming the ABI task.
                if (task->abandoned) {
                    abandonedDuringSubmit = true;
                } else {
                    task->nidsTaskId = nidsTaskId;
                    task->submitted = true;
                }
            }
            if (abandonedDuringSubmit) {
                EnqueueReap(nidsTaskId, count);
            } else {
                task->cv.notify_all();
            }
            return;
        }
        failure = Status::Error(
            nids::MapNidsError(code),
            std::string(
                task->opType == OpType::LOAD
                    ? (task->integrityCheck ? "nids_kv_get_batch_integrity" : "nids_kv_get_batch")
                    : "nids_kv_put_batch") +
                " failed: " + nids::NidsContext::Instance().ErrorString(code) +
                ", entries=" + std::to_string(count) + " kvnsid=" + std::to_string(task->kvnsid));
    }

    {
        std::lock_guard<std::mutex> lock{task->mutex};
        if (!failure.ok()) {
            task->dispatchStatus = failure;
            task->resultStatus = failure;
            task->entryStatus[0] = failure;
            for (std::size_t index = 1; index < total; ++index) {
                task->entryStatus[index] = Status::Error(StatusCode::CANCELED, kRequestCanceled);
            }
        }
        task->submitted = true;
        // Empty batches and failed submissions have no ABI task to wait for.
        task->completed = true;
    }
    task->cv.notify_all();

    if (!failure.ok()) {
        KV_ERROR("ASU nids submit failed: client_task_id={} op={} code={} message={}", task->taskId,
                 task->opType == OpType::LOAD ? "load" : "store", static_cast<int>(failure.code),
                 failure.message);
    }
}

bool KvClientNidsImpl::Check(TaskId taskId)
{
    auto task = FindTask(taskId);
    if (!task) { return true; }

    bool submitted = false;
    std::uint64_t nidsTaskId = kInvalidTaskId;
    {
        std::lock_guard<std::mutex> lock{task->mutex};
        // A finished control task, or a task Wait already drained, is complete.
        if (task->completed) { return true; }
        submitted = task->submitted;
        nidsTaskId = task->nidsTaskId;
    }
    // Still queued on the client worker: nothing has reached the library yet.
    if (!submitted || nidsTaskId == kInvalidTaskId) { return false; }

    {
        // Probes touch the process-wide context too, so share the waiter count that
        // keeps Shutdown from destroying it mid-call.
        std::lock_guard<std::mutex> lock{waitersMu_};
        if (!acceptingWaiters_) { return true; }
        ++activeWaiters_;
    }
    WaiterScope waiterScope{waitersMu_, waitersCv_, activeWaiters_};

    std::uint8_t completed = 0;
    if (api_.check(nidsTaskId, &completed) != NIDS_KV_SUCCESS) {
        // Check is advisory: fall back to "looks complete" so the caller moves on to
        // Wait, which surfaces the real error and consumes the task.
        KV_DEBUG("nids_kv_check failed for nids_task_id={}", nidsTaskId);
        return true;
    }
    return completed != 0;
}

Status KvClientNidsImpl::Wait(TaskId taskId, std::uint64_t timeoutMs, TaskResult& result)
{
    auto task = FindTask(taskId);
    if (!task) {
        const auto status = Status::Error(StatusCode::TASK_NOT_FOUND, "nids task not found");
        RecordWaitMetrics(status, result.status);
        return status;
    }
    {
        // Registering as a waiter before touching the ABI lets Shutdown wait for
        // callers that are (or are about to be) blocked inside nids_kv_wait.
        std::lock_guard<std::mutex> lock{waitersMu_};
        if (!acceptingWaiters_) {
            const auto status = Status::Error(StatusCode::CANCELED, "nids client is shutting down");
            RecordWaitMetrics(status, result.status);
            return status;
        }
        ++activeWaiters_;
    }
    WaiterScope waiterScope{waitersMu_, waitersCv_, activeWaiters_};
    {
        std::lock_guard<std::mutex> lock{task->mutex};
        if (task->claimed) {
            const auto status =
                Status::Error(StatusCode::TASK_NOT_FOUND, "nids task is already being waited on");
            RecordWaitMetrics(status, result.status);
            return status;
        }
        task->claimed = true;
    }

    // The submission phase runs on a client thread, so it does need a deadline of its
    // own: a stuck prerequisite, a flow-control stall or a starved thread must not
    // leave the caller blocked forever. The IO wait that follows is timed by the
    // operator instead (see the note further down).
    const auto requestedMs = timeoutMs == 0 ? config_.defaultWaitTimeoutMs : timeoutMs;
    const auto waitMs =
        std::min<std::uint64_t>(std::max<std::uint64_t>(1, requestedMs), kMaxSubmissionWaitMs);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds{static_cast<std::int64_t>(waitMs)};

    bool completed = false;
    bool submissionTimedOut = false;
    {
        std::unique_lock<std::mutex> lock{task->mutex};
        task->cv.wait_until(lock, deadline, [&task] { return task->submitted || task->completed; });
        completed = task->completed;
        if (!completed && !task->submitted) {
            // Nothing was submitted within the budget: tell the worker to drop the task
            // and answer the caller with TIMEOUT instead of waiting forever.
            const auto timeoutStatus =
                Status::Error(StatusCode::TIMEOUT, "nids task submission timed out after " +
                                                       std::to_string(waitMs) + " ms");
            task->abandoned = true;
            task->completed = true;
            task->resultStatus = timeoutStatus;
            std::fill(task->entryStatus.begin(), task->entryStatus.end(), timeoutStatus);
            completed = true;
            submissionTimedOut = true;
        }
    }
    if (submissionTimedOut && metrics::IsEnabled()) {
        // Separate from wait_errors_total: this one means the IO never happened at all.
        metrics::UpdateStats(KV_METRIC("kv_client_submission_timeout_total"), 1.0);
    }

    if (!completed) {
        Status resultStatus = Status::OK();
        (void)WaitTask(task, resultStatus);
        std::lock_guard<std::mutex> lock{task->mutex};
        task->completed = true;
        if (!submissionTimedOut) { RecordCompletionMetrics(task); }
    }

    // The IO wait itself is timed by the NIDS operator: it returns promptly and reports
    // its own timeout, so neither timeoutMs nor AsuStore's asu_*_timeout gate that call.
    // A library timeout still surfaces as StatusCode::TIMEOUT through WaitTask, which
    // keeps the store's timeout fallback working on the operator's clock.
    const auto status = BuildResult(task, result);
    RemoveTask(taskId);
    RecordWaitMetrics(status, result.status);
    return status;
}

Status KvClientNidsImpl::GetFinished(const std::vector<TaskId>& taskIds,
                                     std::vector<TaskResult>& results)
{
    results.clear();
    results.reserve(taskIds.size());
    for (auto taskId : taskIds) {
        auto& result = results.emplace_back();
        if (!Check(taskId)) {
            result.status.code = StatusCode::IN_PROGRESS;
        } else if (auto status = Wait(taskId, 0, result); !status.ok()) {
            result.status = status;
        }
    }
    return Status::OK();
}

Status KvClientNidsImpl::WaitTask(const TaskPtr& task, Status& resultStatus)
{
    std::uint64_t nidsTaskId = kInvalidTaskId;
    std::size_t count = 0;
    {
        std::lock_guard<std::mutex> lock{task->mutex};
        nidsTaskId = task->nidsTaskId;
        count = task->entries.size();
    }
    if (nidsTaskId == kInvalidTaskId || count == 0) { return Status::OK(); }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INTERNAL_ERROR, "nids task size exceeds uint32");
    }

    std::vector<std::uint8_t> entryStatuses(count, 0);
    std::uint32_t outCount = 0;
    auto code = api_.wait(nidsTaskId, NID_KV_WAIT_BLOCK, entryStatuses.data(),
                          static_cast<std::uint32_t>(count), &outCount);
    if (code == NIDS_KV_ERR_BUFFER_TOO_SMALL && outCount > count) {
        entryStatuses.assign(outCount, 0);
        const auto capacity = static_cast<std::uint32_t>(entryStatuses.size());
        outCount = 0;
        code = api_.wait(nidsTaskId, NID_KV_WAIT_BLOCK, entryStatuses.data(), capacity, &outCount);
    }
    // A partial failure still carries the per-entry statuses in entryStatuses.
    // Keep them so "key/data missing" can be distinguished from a transport
    // error and surfaced as a cache miss instead of an opaque PARTIAL_FAILED.
    const bool partialWithStatuses = code == NIDS_KV_ERR_PARTIAL_FAILURE && outCount >= count;
    if (code != NIDS_KV_SUCCESS && !partialWithStatuses) {
        auto status = Status::Error(
            nids::MapNidsError(code),
            "nids_kv_wait failed: " + nids::NidsContext::Instance().ErrorString(code) +
                ", client_task_id=" + std::to_string(task->taskId) + ", nids_task_id=" +
                std::to_string(nidsTaskId) + ", entries=" + std::to_string(count));
        std::lock_guard<std::mutex> lock{task->mutex};
        if (resultStatus.ok()) {
            resultStatus = status;
            task->resultStatus = status;
        }
        for (std::size_t index = 0; index < count; ++index) {
            task->entryStatus[index] =
                index == 0 ? status : Status::Error(StatusCode::CANCELED, kRequestCanceled);
        }
        KV_ERROR("ASU nids wait failed: client_task_id={} code={} message={}", task->taskId,
                 static_cast<int>(status.code), status.message);
        return status;
    }

    std::vector<Status> mapped(count);
    bool anyEntryFailed = false;
    bool allEntryFailuresAreMissing = true;
    for (std::size_t index = 0; index < count; ++index) {
        if (index >= outCount) {
            mapped[index] = Status::Error(
                StatusCode::IO_ERROR, "nids_kv_wait returned fewer entry statuses than submitted");
            anyEntryFailed = true;
            allEntryFailuresAreMissing = false;
            continue;
        }
        mapped[index] = nids::MakeEntryStatus(api_, entryStatuses[index]);
        if (!mapped[index].ok()) {
            anyEntryFailed = true;
            const auto entryCode = mapped[index].code;
            if (entryCode != StatusCode::ENTRY_KEY_NOT_FOUND &&
                entryCode != StatusCode::ENTRY_DATA_NOT_EXIST) {
                allEntryFailuresAreMissing = false;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock{task->mutex};
        // Mirror the ASU path: a batch carrying per-entry failures completes as
        // PARTIAL_FAILED even though the wait call itself succeeded.
        if (anyEntryFailed && task->resultStatus.ok()) {
            if (task->opType == OpType::LOAD && allEntryFailuresAreMissing) {
                // Every failed entry was "key/data not found": this is a cache
                // miss, not a transport error. Surface NOT_FOUND and mark it
                // direct so BuildResult does not flatten it into PARTIAL_FAILED;
                // the store layer can then invalidate the block and let the
                // caller recompute it.
                task->resultStatus =
                    Status::Error(StatusCode::NOT_FOUND, "one or more nids entries are missing");
                task->directStatus = true;
            } else {
                task->resultStatus =
                    Status::Error(StatusCode::PARTIAL_FAILED, "one or more nids entries failed");
            }
        }
        for (std::size_t index = 0; index < count; ++index) {
            task->entryStatus[index] = std::move(mapped[index]);
        }
    }
    return Status::OK();
}

Status KvClientNidsImpl::BuildResult(const TaskPtr& task, TaskResult& result) const
{
    std::lock_guard<std::mutex> lock{task->mutex};
    result = TaskResult{};
    result.entryStatus = task->entryStatus;
    if (task->opType == OpType::QUERY && task->queryResult.has_value()) {
        result.queryResult = task->queryResult;
    }
    if (!task->completed) {
        result.status = Status::Error(StatusCode::IN_PROGRESS, "nids task in progress");
        return result.status;
    }
    if (task->resultStatus.ok()) {
        result.status = Status::OK();
    } else if (task->directStatus || task->resultStatus.code == StatusCode::TIMEOUT) {
        // Preserve the original code: a pre-dispatch failure or a library timeout
        // must not be flattened into PARTIAL_FAILED.
        result.status = task->resultStatus;
    } else {
        result.status =
            Status::Error(StatusCode::PARTIAL_FAILED,
                          "nids client task partially failed: " + task->resultStatus.message);
    }
    return result.status;
}

KvClientNidsImpl::TaskPtr KvClientNidsImpl::FindTask(TaskId taskId) const
{
    std::lock_guard<std::mutex> lock{tasksMu_};
    const auto iter = tasks_.find(taskId);
    if (iter == tasks_.end()) { return nullptr; }
    return iter->second;
}

bool KvClientNidsImpl::IsAbandoned(const TaskPtr& task) const
{
    if (!task) { return false; }
    std::lock_guard<std::mutex> lock{task->mutex};
    return task->abandoned;
}

void KvClientNidsImpl::RecordSubmitMetrics(OpType opType, std::size_t entryCount,
                                           const Status& status) const
{
    if (!metrics::IsEnabled()) { return; }
    metrics::CachedMetric* requests = nullptr;
    metrics::CachedMetric* entries = nullptr;
    metrics::CachedMetric* errors = nullptr;
    switch (opType) {
        case OpType::QUERY:
            requests = &KV_METRIC("kv_client_query_requests_total");
            entries = &KV_METRIC("kv_client_query_entries_total");
            errors = &KV_METRIC("kv_client_query_errors_total");
            break;
        case OpType::LOAD:
            requests = &KV_METRIC("kv_client_load_requests_total");
            entries = &KV_METRIC("kv_client_load_entries_total");
            errors = &KV_METRIC("kv_client_load_errors_total");
            break;
        case OpType::STORE:
            requests = &KV_METRIC("kv_client_store_requests_total");
            entries = &KV_METRIC("kv_client_store_entries_total");
            errors = &KV_METRIC("kv_client_store_errors_total");
            break;
        case OpType::DELETE:
            requests = &KV_METRIC("kv_client_delete_requests_total");
            entries = &KV_METRIC("kv_client_delete_entries_total");
            errors = &KV_METRIC("kv_client_delete_errors_total");
            break;
        default: return;
    }
    metrics::MetricUpdate updates[] = {
        {requests, 1.0                            },
        {entries,  static_cast<double>(entryCount)},
        {errors,   1.0                            },
    };
    metrics::UpdateStats(updates, status.ok() ? std::size(updates) - 1 : std::size(updates));
}

void KvClientNidsImpl::RecordWaitMetrics(const Status& status, const Status& resultStatus) const
{
    if (!metrics::IsEnabled()) { return; }
    metrics::MetricUpdate updates[] = {
        {&KV_METRIC("kv_client_wait_requests_total"), 1.0},
        {&KV_METRIC("kv_client_wait_errors_total"),   1.0},
    };
    const bool success = status.ok() && resultStatus.ok();
    metrics::UpdateStats(updates, success ? std::size(updates) - 1 : std::size(updates));
}

void KvClientNidsImpl::RecordCompletionMetrics(const TaskPtr& task) const
{
    if (!task || !metrics::IsEnabled()) { return; }
    if (task->completionRecorded.exchange(true, std::memory_order_acq_rel)) { return; }
    if (task->submittedAt == std::chrono::steady_clock::time_point{}) { return; }
    metrics::UpdateStats(
        KV_METRIC("kv_client_task_e2e_duration_seconds"),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - task->submittedAt)
            .count());
}

void KvClientNidsImpl::RemoveTask(TaskId taskId)
{
    std::lock_guard<std::mutex> lock{tasksMu_};
    tasks_.erase(taskId);
}

Status KvClientNidsImpl::RegisterRegions(const std::vector<MemoryRegion>& regions,
                                         std::vector<RegisteredMemory>& registeredRegions)
{
    registeredRegions.clear();
    if (!initialized_.load()) { return NotInitialized(); }
    if (regions.empty()) { return Status::OK(); }
    if (regions.size() > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "too many memory regions");
    }

    std::vector<NidsKvRegion> nidsRegions(regions.size());
    for (std::size_t index = 0; index < regions.size(); ++index) {
        const auto& region = regions[index];
        if (region.memoryType != MemoryType::DEVICE) {
            return Status::Error(
                StatusCode::BUFFER_NOT_SUPPORTED,
                "nids accepts device (HBM) regions only, region " + std::to_string(index) +
                    " memoryType=" + std::to_string(static_cast<int>(region.memoryType)));
        }
        if (region.addr == 0 || region.size == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "region " + std::to_string(index) + " has a zero address or size");
        }
        if (region.addr % kRegionAddressAlignment != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "region " + std::to_string(index) + " address must be " +
                                     std::to_string(kRegionAddressAlignment) + "-byte aligned");
        }
        nidsRegions[index].addr = region.addr;
        nidsRegions[index].size = region.size;
        nidsRegions[index].memory_type = NID_KV_MEM_DEVICE;
        nidsRegions[index].device_id =
            region.deviceId < 0 ? 0U : static_cast<std::uint32_t>(region.deviceId);
        nidsRegions[index].numa_node = region.numaNode;
        nidsRegions[index].reserved = 0;
    }

    std::vector<NidsKvRegisteredRegion> nidsRegistered(regions.size());
    std::uint32_t outCount = 0;
    const auto code = api_.registerRegions(
        nidsRegions.data(), static_cast<std::uint32_t>(nidsRegions.size()), nidsRegistered.data(),
        static_cast<std::uint32_t>(nidsRegistered.size()), &outCount);
    if (code != NIDS_KV_SUCCESS) {
        return Status::Error(
            nids::MapNidsError(code),
            "nids_kv_register_regions failed: " + nids::NidsContext::Instance().ErrorString(code) +
                ", regions=" + std::to_string(regions.size()));
    }
    if (outCount != regions.size()) {
        return Status::Error(StatusCode::INTERNAL_ERROR,
                             "nids_kv_register_regions returned " + std::to_string(outCount) +
                                 " handles for " + std::to_string(regions.size()) + " regions");
    }
    for (std::size_t index = 0; index < regions.size(); ++index) {
        if (nidsRegistered[index].handle == 0) {
            return Status::Error(StatusCode::INTERNAL_ERROR,
                                 "nids_kv_register_regions returned a zero handle");
        }
        if (nidsRegistered[index].registered_addr != regions[index].addr) {
            return Status::Error(StatusCode::INTERNAL_ERROR,
                                 "nids_kv_register_regions rewrote the registered address for "
                                 "region " +
                                     std::to_string(index) + ", the ABI forbids address backfill");
        }
    }

    {
        std::lock_guard<std::mutex> lock{regionMu_};
        for (std::size_t index = 0; index < regions.size(); ++index) {
            Region region;
            region.baseAddr = regions[index].addr;
            region.size = regions[index].size;
            region.tokenId = nidsRegistered[index].token_id;
            const auto [iter, inserted] = regions_.emplace(nidsRegistered[index].handle, region);
            if (!inserted) {
                KV_WARN("NIDS returned a duplicate region handle {}", nidsRegistered[index].handle);
                iter->second = region;
            }
        }
    }

    registeredRegions.reserve(regions.size());
    for (std::size_t index = 0; index < regions.size(); ++index) {
        registeredRegions.emplace_back(RegisteredMemory{
            regions[index], nidsRegistered[index].handle, nidsRegistered[index].token_id});
    }
    KV_INFO("NIDS registered {} memory regions", regions.size());
    return Status::OK();
}

Status KvClientNidsImpl::UnregisterRegions(const std::vector<RegisteredMemory>& registeredRegions)
{
    // A shut-down client already released every region with nids_kv_destroy, so this
    // is a no-op rather than an error: teardown paths call it unconditionally.
    if (!initialized_.load()) { return Status::OK(); }
    std::size_t retired = 0;
    {
        std::lock_guard<std::mutex> lock{regionMu_};
        for (const auto& region : registeredRegions) {
            const auto handle = region.handle;
            if (handle == kInvalidMRHandle) { continue; }
            retired += regions_.erase(handle);
        }
    }
    if (retired != 0) {
        // The ABI has no per-MR release: retire the handle so later IO fails fast
        // with BUFFER_NOT_REGISTERED, and let nids_kv_destroy reclaim the MR.
        KV_DEBUG("NIDS retired {} memory regions; nids_kv_destroy releases them", retired);
    }
    return Status::OK();
}

std::unique_ptr<KvClient> CreateKvClientNids() { return std::make_unique<KvClientNidsImpl>(); }

}  // namespace kv
