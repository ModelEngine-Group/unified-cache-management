// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/transport_provider.h"

namespace kvclient::aiv_roce {

// The lifetime of a context spans BufferManager's first allocation through its
// final Free. Callers may enter from a Worker or the connection watcher.
struct Context {
    void* handle{};
    int device{-1};
    bool owned{};
};
Status OpenContext(int device, Context&);  // -1 selects the caller's current device.
bool CloseContext(Context&) noexcept;
class ScopedContext {
public:
    explicit ScopedContext(const Context&) noexcept;
    ~ScopedContext();
    explicit operator bool() const noexcept { return ok_; }
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;

private:
    void* previous_{};
    bool changed_{};
    bool ok_{};
};

Status Allocate(std::size_t bytes, MemType, MemAddr&);
bool Release(MemType, MemAddr&) noexcept;
bool CopyToDevice(void* dst, const void* src, std::size_t bytes) noexcept;
bool CopyAsync(void* stream, void* dst, const void* src, std::size_t bytes) noexcept;
bool CreateStream(void*& stream) noexcept;
bool Synchronize(void* stream) noexcept;
bool DestroyStream(void*& stream) noexcept;
bool CreateEvent(void*& event) noexcept;
bool RecordEvent(void* event, void* stream) noexcept;
bool WaitEvent(void* stream, void* event) noexcept;
enum class EventState { Pending, Complete, Failed };
EventState QueryEvent(void* event) noexcept;
bool DestroyEvent(void*& event) noexcept;
}  // namespace kvclient::aiv_roce
