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
#include "block_deleter.h"
#include <chrono>
#include "logger/logger.h"
#include "thread/cpu_affinity.h"

namespace UC::PosixStore {

namespace {
constexpr auto kRetryDelay = std::chrono::milliseconds{20};
}

void BlockDeleter::Start(const SpaceLayout* layout, const BackendManager* backends)
{
    Stop();
    layout_ = layout;
    backends_.clear();
    if (backends != nullptr) { backends_ = backends->Backends(); }
    stop_ = false;
    worker_ = std::thread{&BlockDeleter::Loop, this};
}

void BlockDeleter::Stop()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.clear();
    states_.clear();
}

void BlockDeleter::Delete(const Detail::BlockId* blocks, size_t num)
{
    if (blocks == nullptr || num == 0 || !worker_.joinable()) { return; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < num; ++i) {
            auto& state = states_[blocks[i]];
            if (state.pending) { continue; }
            ++state.ticket;
            state.pending = true;
            queue_.push_back(Item{blocks[i], state.ticket});
        }
    }
    cv_.notify_all();
}

void BlockDeleter::Cancel(const Detail::BlockId* blocks, size_t num)
{
    if (blocks == nullptr || num == 0) { return; }
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < num; ++i) {
        auto it = states_.find(blocks[i]);
        if (it == states_.end()) { continue; }
        ++it->second.ticket;
        it->second.pending = false;
    }
}

void BlockDeleter::Loop()
{
    auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_blk_del");
    if (nameStatus.Failure()) {
        UC_WARN("Failed({}) to set block deleter thread name.", nameStatus);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
        if (queue_.empty()) {
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            continue;
        }
        auto item = queue_.front();
        queue_.pop_front();
        auto it = states_.find(item.blockId);
        if (it == states_.end() || !it->second.pending || it->second.ticket != item.ticket) {
            continue;
        }
        lock.unlock();
        const auto removed = RemoveIfCurrent(item.blockId, item.ticket);
        lock.lock();
        if (stop_) { break; }
        it = states_.find(item.blockId);
        if (it == states_.end() || it->second.ticket != item.ticket || !it->second.pending) {
            continue;
        }
        if (removed) {
            it->second.pending = false;
            continue;
        }
        queue_.push_back(item);
        cv_.wait_for(lock, kRetryDelay, [this] { return stop_; });
    }
}

bool BlockDeleter::RemoveIfCurrent(const Detail::BlockId& blockId, uint64_t ticket)
{
    if (layout_ == nullptr) { return false; }
    auto current = false;
    auto ok = true;
    layout_->WithFileLock(blockId, [&] {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = states_.find(blockId);
            current = it != states_.end() && it->second.pending && it->second.ticket == ticket;
        }
        if (!current) { return; }
        for (const auto& backend : backends_) {
            auto status = layout_->RemoveFile(backend, blockId);
            if (status.Failure()) {
                UC_WARN("Failed({}) to delete block file, will retry.", status);
                ok = false;
            }
        }
    });
    if (!current) { return true; }
    return ok;
}

}  // namespace UC::PosixStore
