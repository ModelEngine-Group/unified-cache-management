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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_HOTNESS_TRACKER_H
#define UNIFIEDCACHE_POSIX_STORE_CC_HOTNESS_TRACKER_H

#include <atomic>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>
#include "backend_manager.h"
#include "thread/thread_pool.h"
#include "type/types.h"

namespace UC::PosixStore {

class HotnessTracker {
public:
    HotnessTracker() = default;
    HotnessTracker(const HotnessTracker&) = delete;
    HotnessTracker& operator=(const HotnessTracker&) = delete;
    ~HotnessTracker();
    Status Setup(const SpaceLayout* layout, const BackendManager* backendMgr, size_t concurrency);
    void Touch(const Detail::BlockId& blockId);

private:
    struct Batch {
        BackendManager::BackendAttempt attempt;
        std::vector<Detail::BlockId> blocks;
    };

    using BlockSet = std::unordered_set<Detail::BlockId, Detail::BlockIdHasher>;

    void DispatchLoop();
    void PushBatches(const BackendManager::BackendAttempt& attempt,
                     std::vector<Detail::BlockId>& blocks);
    void ReportBacklog(size_t dropped, size_t deduped);
    void TouchBatch(const Batch& batch);
    const SpaceLayout* layout_{nullptr};
    const BackendManager* backendMgr_{nullptr};
    size_t nWorker_{1};
    // Blocks touched since the dispatcher last took them. A set, so a repeat of a block that is
    // already waiting here is dropped at the source.
    BlockSet produceQueue_;
    std::mutex queueMtx_;
    // Blocks in produceQueue_ plus blocks in batches whose worker has not returned yet, including
    // workers the pool detached on timeout.
    std::atomic<size_t> pendingBlocks_{0};
    std::atomic<size_t> droppedBlocks_{0};
    // Touches merged into a block already in produceQueue_, since the last report.
    std::atomic<size_t> dedupedBlocks_{0};
    std::atomic<bool> stop_{false};
    ThreadPool<Batch> utimeSrv_;
    std::thread dispatcher_;
};

}  // namespace UC::PosixStore

#endif
