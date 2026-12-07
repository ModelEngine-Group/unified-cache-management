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

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include "delete_lifecycle.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

class Buffer;

/* Queues block removal. DRAM is unpublished and the backend delete is only
 * issued after dumps that were already running have settled. A dump submitted
 * after the removal request cancels it. */
class DeleteCoordinator : public DumpLifecycle {
    struct State {
        uint64_t serial{0};
        uint64_t baseline{0};
        size_t inflight{0};
        bool pending{false};
        bool issued{false};
    };

    Buffer* buffer_{nullptr};
    StoreV1* backend_{nullptr};
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Detail::BlockId> queue_;
    std::unordered_map<Detail::BlockId, State, Detail::BlockIdHasher> states_;
    bool stop_{false};
    std::thread worker_;

public:
    DeleteCoordinator() = default;
    ~DeleteCoordinator() override { Stop(); }
    DeleteCoordinator(const DeleteCoordinator&) = delete;
    DeleteCoordinator& operator=(const DeleteCoordinator&) = delete;

    void Start(Buffer* buffer, StoreV1* backend);
    void Stop();
    void Delete(const Detail::BlockId* blocks, size_t num);
    void Cancel(const Detail::BlockId* blocks, size_t num);
    void OnDumpReserved(const Detail::BlockId& blockId) override;
    void OnDumpPublished(const Detail::BlockId& blockId) override;
    void OnDumpWithdrawn(const Detail::BlockId& blockId) override;
    void OnDumpSettled(const Detail::BlockId& blockId) override;

private:
    void Loop();
    void ForgetIfIdle(const Detail::BlockId& blockId);
};

}  // namespace UC::Cache2
