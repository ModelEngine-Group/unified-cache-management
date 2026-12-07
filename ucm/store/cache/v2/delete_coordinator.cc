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
#include "delete_coordinator.h"
#include <chrono>
#include "cache_buffer.h"
#include "logger/logger.h"
#include "thread/cpu_affinity.h"

namespace UC::Cache2 {

namespace {
constexpr auto kRetryDelay = std::chrono::milliseconds{20};
}

void DeleteCoordinator::Start(Buffer* buffer, StoreV1* backend)
{
    Stop();
    buffer_ = buffer;
    backend_ = backend;
    stop_ = false;
    worker_ = std::thread{&DeleteCoordinator::Loop, this};
}

void DeleteCoordinator::Stop()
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

void DeleteCoordinator::Delete(const Detail::BlockId* blocks, size_t num)
{
    if (blocks == nullptr || num == 0 || !worker_.joinable()) { return; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < num; ++i) {
            auto& state = states_[blocks[i]];
            if (state.pending) { continue; }
            state.pending = true;
            state.baseline = state.serial;
            queue_.push_back(blocks[i]);
        }
    }
    cv_.notify_all();
}

void DeleteCoordinator::Cancel(const Detail::BlockId* blocks, size_t num)
{
    if (blocks == nullptr || num == 0) { return; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < num; ++i) {
            auto it = states_.find(blocks[i]);
            if (it == states_.end()) { continue; }
            it->second.pending = false;
            it->second.issued = false;
            if (it->second.inflight == 0) { states_.erase(it); }
        }
    }
    if (backend_ != nullptr) { backend_->CancelDelete(blocks, num); }
}

void DeleteCoordinator::OnDumpReserved(const Detail::BlockId& blockId)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto& state = states_[blockId];
    ++state.inflight;
    ++state.serial;
}

void DeleteCoordinator::OnDumpPublished(const Detail::BlockId& blockId)
{
    auto cancel = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = states_.find(blockId);
        if (it == states_.end()) { return; }
        /* A dump that is actually queued after Delete was asked for is the copy
         * to keep. Reservation alone must not cancel: the queue may still reject it. */
        if (it->second.serial > it->second.baseline &&
            (it->second.pending || it->second.issued)) {
            it->second.pending = false;
            it->second.issued = false;
            cancel = true;
        }
    }
    if (cancel && backend_ != nullptr) { backend_->CancelDelete(&blockId, 1); }
    cv_.notify_all();
}

void DeleteCoordinator::OnDumpWithdrawn(const Detail::BlockId& blockId)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = states_.find(blockId);
        if (it == states_.end()) { return; }
        if (it->second.inflight > 0) { --it->second.inflight; }
        if (it->second.serial > 0) { --it->second.serial; }
        ForgetIfIdle(blockId);
    }
    cv_.notify_all();
}

void DeleteCoordinator::OnDumpSettled(const Detail::BlockId& blockId)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = states_.find(blockId);
        if (it == states_.end()) { return; }
        if (it->second.inflight > 0) { --it->second.inflight; }
        ForgetIfIdle(blockId);
    }
    cv_.notify_all();
}

void DeleteCoordinator::ForgetIfIdle(const Detail::BlockId& blockId)
{
    auto it = states_.find(blockId);
    if (it == states_.end()) { return; }
    if (it->second.inflight == 0 && !it->second.pending && !it->second.issued) {
        states_.erase(it);
    }
}

void DeleteCoordinator::Loop()
{
    auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_cache_del");
    if (nameStatus.Failure()) {
        UC_WARN("Failed({}) to set cache deleter thread name.", nameStatus);
    }
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
        if (queue_.empty()) {
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            continue;
        }
        auto blockId = queue_.front();
        queue_.pop_front();
        auto it = states_.find(blockId);
        if (it == states_.end() || !it->second.pending) {
            ForgetIfIdle(blockId);
            continue;
        }
        if (it->second.inflight > 0) {
            queue_.push_back(blockId);
            cv_.wait_for(lock, kRetryDelay, [this, blockId] {
                if (stop_) { return true; }
                auto pending = states_.find(blockId);
                return pending == states_.end() || pending->second.inflight == 0 ||
                       !pending->second.pending;
            });
            continue;
        }
        it->second.pending = false;
        it->second.issued = true;
        it->second.baseline = it->second.serial;
        lock.unlock();
        if (buffer_ != nullptr) { buffer_->Invalidate(blockId); }
        if (backend_ != nullptr) { backend_->Delete(&blockId, 1); }
        lock.lock();
        if (stop_) { break; }
        it = states_.find(blockId);
        /* Delete() only enqueues. A dump or cancel that landed during that call
         * may have missed the backend item, so drop it again. */
        if ((it == states_.end() || !it->second.issued) && backend_ != nullptr) {
            lock.unlock();
            backend_->CancelDelete(&blockId, 1);
            lock.lock();
        }
    }
}

}  // namespace UC::Cache2
