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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_BLOCK_DELETER_H
#define UNIFIEDCACHE_POSIX_STORE_CC_BLOCK_DELETER_H

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "backend_manager.h"
#include "space_layout.h"

namespace UC::PosixStore {

/* Fire-and-forget removal of archived block files. Unlink runs on one thread
 * and is retried until it succeeds or Cancel drops the block. */
class BlockDeleter {
    struct State {
        uint64_t ticket{0};
        bool pending{false};
    };
    struct Item {
        Detail::BlockId blockId{};
        uint64_t ticket{0};
    };

    const SpaceLayout* layout_{nullptr};
    std::vector<std::string> backends_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::unordered_map<Detail::BlockId, State, Detail::BlockIdHasher> states_;
    bool stop_{false};
    std::thread worker_;

public:
    BlockDeleter() = default;
    ~BlockDeleter() { Stop(); }
    BlockDeleter(const BlockDeleter&) = delete;
    BlockDeleter& operator=(const BlockDeleter&) = delete;

    void Start(const SpaceLayout* layout, const BackendManager* backends);
    void Stop();
    void Delete(const Detail::BlockId* blocks, size_t num);
    void Cancel(const Detail::BlockId* blocks, size_t num);

private:
    void Loop();
    bool RemoveIfCurrent(const Detail::BlockId& blockId, uint64_t ticket);
};

}  // namespace UC::PosixStore

#endif
