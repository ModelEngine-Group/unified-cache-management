// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "aiv_runtime.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include "provider/aiv_roce/runtime.h"

namespace kvclient::aiv_roce {
namespace {

constexpr auto kAlignment = std::align_val_t{4096};
thread_local void* current{};
std::atomic<std::size_t> failCopy{}, failAllocate{};

bool Trigger(std::atomic<std::size_t>& countdown) noexcept
{
    auto n = countdown.load();
    while (n && !countdown.compare_exchange_weak(n, n - 1)) {}
    return n == 1;
}

// A wait on another stream captures the latest record at submission time. Subsequent
// re-records and destruction of the event handle do not change that dependency.
struct Event {
    std::mutex mutex;
    std::shared_future<bool> record;

    std::shared_future<bool> Snapshot()
    {
        std::lock_guard lock(mutex);
        return record;
    }
};

struct Stream {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::function<void()>> queue;
    bool stopping{};
    bool healthy{true};  // Only accessed by this stream's worker.
    std::thread worker{[this] { Run(); }};

    ~Stream()
    {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_one();
        worker.join();
    }

    void Push(std::function<void()> fn)
    {
        {
            std::lock_guard lock(mutex);
            queue.push_back(std::move(fn));
        }
        ready.notify_one();
    }

    std::shared_future<bool> Marker()
    {
        auto done = std::make_shared<std::promise<bool>>();
        auto result = done->get_future().share();
        Push([this, done] { done->set_value(healthy); });
        return result;
    }

    void Run()
    {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [this] { return stopping || !queue.empty(); });
                if (queue.empty()) { return; }
                fn = std::move(queue.front());
                queue.pop_front();
            }
            try {
                fn();
            } catch (...) {
                healthy = false;
            }
        }
    }
};

}  // namespace

namespace test {

void Enqueue(void* stream, std::function<void()> fn)
{
    if (!stream || !fn) { throw std::invalid_argument("invalid mock stream or operation"); }
    auto* s = static_cast<Stream*>(stream);
    s->Push([s, fn = std::move(fn)] {
        if (s->healthy) { fn(); }
    });
}

void FailCopyAsyncOn(std::size_t nth) noexcept { failCopy = nth; }
void FailAllocateOn(std::size_t nth) noexcept { failAllocate = nth; }

}  // namespace test

Status OpenContext(int device, Context& out)
{
    if (device < -1) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (out.handle) { return {StatusCode::RESOURCE_BUSY, {}}; }
    if (device == -1) { device = current ? *static_cast<int*>(current) : 0; }
    if (current && *static_cast<int*>(current) == device) {
        out = {current, device, false};
    } else {
        auto* token = new (std::nothrow) int(device);
        if (!token) { return {StatusCode::RESOURCE_BUSY, {}}; }
        out = {token, device, true};
    }
    return Status::OK();
}

bool CloseContext(Context& context) noexcept
{
    if (context.owned) { delete static_cast<int*>(context.handle); }
    context = {};
    return true;
}

ScopedContext::ScopedContext(const Context& context) noexcept
    : previous_(current),
      changed_(context.handle && context.handle != current),
      ok_(context.handle != nullptr)
{
    if (changed_) { current = context.handle; }
}

ScopedContext::~ScopedContext()
{
    if (changed_) { current = previous_; }
}

Status Allocate(std::size_t bytes, MemType type, MemAddr& out)
{
    if (!bytes || (type != MemType::Share && type != MemType::Mirror)) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (Trigger(failAllocate)) { return {StatusCode::RESOURCE_BUSY, {}}; }
    auto* host = ::operator new(bytes, kAlignment, std::nothrow);
    if (!host) { return {StatusCode::RESOURCE_BUSY, {}}; }
    auto* device = type == MemType::Share ? host : ::operator new(bytes, kAlignment, std::nothrow);
    if (!device) {
        ::operator delete(host, kAlignment);
        return {StatusCode::RESOURCE_BUSY, {}};
    }
    out = {host, device};
    return Status::OK();
}

bool Release(MemType type, MemAddr& addr) noexcept
{
    if (type != MemType::Share && type != MemType::Mirror) { return false; }
    if (addr.hostAddr && (addr.hostAddr == addr.deviceAddr) != (type == MemType::Share)) {
        return false;
    }
    if (type == MemType::Mirror) { ::operator delete(addr.deviceAddr, kAlignment); }
    ::operator delete(addr.hostAddr, kAlignment);
    addr = {};
    return true;
}

bool CopyToDevice(void* dst, const void* src, std::size_t bytes) noexcept
{
    if (!dst || !src || !bytes) { return false; }
    std::memcpy(dst, src, bytes);
    return true;
}

bool CopyAsync(void* stream, void* dst, const void* src, std::size_t bytes) noexcept
{
    if (Trigger(failCopy) || !stream || !dst || !src || !bytes ||
        reinterpret_cast<std::uintptr_t>(dst) % 64 || reinterpret_cast<std::uintptr_t>(src) % 64) {
        return false;
    }
    try {
        // Read the source on execution to exercise the caller's buffer lifetime.
        test::Enqueue(stream, [=] { std::memcpy(dst, src, bytes); });
        return true;
    } catch (...) {
        return false;
    }
}

bool CreateStream(void*& stream) noexcept
{
    if (stream) { return false; }
    try {
        stream = new Stream;
        return true;
    } catch (...) {
        return false;
    }
}

bool Synchronize(void* stream) noexcept
{
    try {
        return stream && static_cast<Stream*>(stream)->Marker().get();
    } catch (...) {
        return false;
    }
}

bool DestroyStream(void*& stream) noexcept
{
    delete static_cast<Stream*>(stream);
    stream = nullptr;
    return true;
}

bool CreateEvent(void*& event) noexcept
{
    if (event) { return false; }
    event = new (std::nothrow) Event;
    return event != nullptr;
}

bool RecordEvent(void* event, void* stream) noexcept
{
    if (!event || !stream) { return false; }
    try {
        auto* e = static_cast<Event*>(event);
        std::lock_guard lock(e->mutex);
        e->record = static_cast<Stream*>(stream)->Marker();
        return true;
    } catch (...) {
        return false;
    }
}

bool WaitEvent(void* stream, void* event) noexcept
{
    if (!stream || !event) { return false; }
    try {
        auto record = static_cast<Event*>(event)->Snapshot();
        if (record.valid()) {
            auto* s = static_cast<Stream*>(stream);
            s->Push([record, s] {
                if (!record.get()) { s->healthy = false; }
            });
        }
        return true;
    } catch (...) {
        return false;
    }
}

EventState QueryEvent(void* event) noexcept
{
    if (!event) { return EventState::Failed; }
    try {
        auto record = static_cast<Event*>(event)->Snapshot();
        if (!record.valid()) { return EventState::Complete; }
        if (record.wait_for(std::chrono::seconds{0}) != std::future_status::ready) {
            return EventState::Pending;
        }
        return record.get() ? EventState::Complete : EventState::Failed;
    } catch (...) {
        return EventState::Failed;
    }
}

bool DestroyEvent(void*& event) noexcept
{
    delete static_cast<Event*>(event);
    event = nullptr;
    return true;
}

}  // namespace kvclient::aiv_roce
