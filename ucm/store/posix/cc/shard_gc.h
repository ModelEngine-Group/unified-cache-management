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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_SHARD_GC_H
#define UNIFIEDCACHE_POSIX_STORE_CC_SHARD_GC_H

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include "gc_lease.h"
#include "global_config.h"
#include "space_layout.h"
#include "status/status.h"
#include "thread/latch.h"
#include "thread/thread_pool.h"

namespace UC::PosixStore {

// Result of one GC shard task. The task owns it, so a worker that returns after its task timed
// out writes here instead of into the GC round, which may already have ended.
struct ShardTaskResult {
    std::atomic<bool> finished{false};
    bool scanned{false};
    size_t files{0};
    bool limited{false};
    // Victims kept because their mtime changed after they were picked.
    size_t changed{0};
    // Victims deleted by this task.
    size_t removed{0};
    std::vector<FileInfo> candidates;
    std::mutex attemptMutex;
    std::optional<BackendManager::BackendAttempt> attempt;
};

struct ShardTaskContext {
    enum class Type { GC, SAMPLE, COLLECT, DELETE };
    Type type;
    std::string shard;
    std::shared_ptr<Latch> waiter;
    std::shared_ptr<ShardTaskResult> result;
    std::shared_ptr<const std::vector<FileInfo>> victims;
};

class ShardGarbageCollector {
public:
    ShardGarbageCollector() = default;
    ShardGarbageCollector(const ShardGarbageCollector&) = delete;
    ShardGarbageCollector& operator=(const ShardGarbageCollector&) = delete;
    ~ShardGarbageCollector();
    Status Setup(const SpaceLayout* layout, const BackendManager* backendMgr, const Config& config);

private:
    Status ValidateAndInitCapacity();
    bool Execute();
    bool ExecutePrecise();
    std::tuple<bool, size_t, size_t> ShouldTrigger();
    void RunGcCycle();
    std::vector<std::shared_ptr<ShardTaskResult>> RunShardTasks(
        std::vector<ShardTaskContext> tasks);
    void ProcessTask(ShardTaskContext& ctx);
    // Returns how many files were removed and how many were kept because their mtime changed.
    std::pair<size_t, size_t> RemoveFiles(const std::vector<FileInfo>& files,
                                          const std::string& backend,
                                          const ShardTaskResult& result);
    // Logs the files kept because their mtime changed, and adds the removed files to
    // cycleRemoved_.
    void ReportRemoved(const std::vector<std::shared_ptr<ShardTaskResult>>& results);
    void OnTaskTimeout(const ShardTaskContext& ctx, ssize_t tid);
    void GCCheckLoop();
    void StopBackgroundCheck();
    const SpaceLayout* layout_{nullptr};
    const BackendManager* backendMgr_{nullptr};
    Config config_;
    size_t maxFileCount_{0};
    size_t capacityBytes_{0};
    ThreadPool<ShardTaskContext> gcPool_;
    std::thread gcCheckWorker_;
    std::mutex gcCheckMtx_;
    std::condition_variable gcCheckCv_;
    std::atomic<bool> stop_{false};
    // Files removed in the running GC cycle. Only the GC check thread touches it.
    size_t cycleRemoved_{0};
    // Files removed in the latest finished check interval, read by the process-wide report.
    std::atomic<size_t> lastIntervalRemoved_{0};
    GcLease lease_;
    bool leaseEnable_{false};
};

}  // namespace UC::PosixStore

#endif
