// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <acl/acl_rt.h>
#include <cstring>
#include <limits>
#include <string>
#include "runtime.h"

namespace kvclient::aiv_roce {
namespace {

constexpr std::size_t kPage = 4096;
constexpr std::size_t kCopyAlignment = 64;

Status Failure(const char* api, aclError error)
{
    return Status::Error(StatusCode::INTERNAL_ERROR,
                         std::string(api) + " failed with ACL error " + std::to_string(error));
}

// A thread entering the runtime for the first time may have no current context.
aclError Current(void*& handle) noexcept
{
    handle = nullptr;
    auto rc = aclrtGetCurrentContext(&handle);
    if (rc == ACL_ERROR_RT_CONTEXT_NULL) {
        handle = nullptr;
        return ACL_SUCCESS;
    }
    return rc;
}

// aclrtMallocHost provides 64-byte alignment. Offset registrations need a page boundary.
// The extra page leaves room for the original allocation pointer outside the mapped range.
void* ShareStart(void* base) noexcept
{
    auto* start =
        static_cast<std::byte*>(base) + kPage - (reinterpret_cast<std::uintptr_t>(base) % kPage);
    std::memcpy(start - sizeof(base), &base, sizeof(base));
    return start;
}

}  // namespace

Status OpenContext(int device, Context& out)
{
    if (device < -1) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (out.handle) { return {StatusCode::RESOURCE_BUSY, {}}; }
    void* previous{};
    auto rc = Current(previous);
    if (rc != ACL_SUCCESS) { return Failure("aclrtGetCurrentContext", rc); }
    if (previous) {
        std::int32_t current{};
        rc = aclrtGetDevice(&current);
        if (rc != ACL_SUCCESS) { return Failure("aclrtGetDevice", rc); }
        if (device == -1 || device == current) {
            out = {previous, current, false};
            return Status::OK();
        }
    }
    if (device == -1) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "no current Ascend device");
    }

    // An explicit context avoids taking ownership of a caller's default device context.
    void* created{};
    rc = aclrtCreateContext(&created, device);
    if (rc != ACL_SUCCESS) { return Failure("aclrtCreateContext", rc); }
    out = {created, device, true};
    if (previous && (rc = aclrtSetCurrentContext(previous)) != ACL_SUCCESS) {
        CloseContext(out);
        return Failure("aclrtSetCurrentContext", rc);
    }
    return Status::OK();
}

bool CloseContext(Context& context) noexcept
{
    if (context.owned && aclrtDestroyContext(context.handle) != ACL_SUCCESS) { return false; }
    context = {};
    return true;
}

ScopedContext::ScopedContext(const Context& context) noexcept
{
    if (!context.handle || Current(previous_) != ACL_SUCCESS) { return; }
    if (previous_ != context.handle) {
        if (aclrtSetCurrentContext(context.handle) != ACL_SUCCESS) { return; }
        // ACL cannot bind a null context. Previously unbound workers keep this binding.
        changed_ = previous_ != nullptr;
    }
    ok_ = true;
}

ScopedContext::~ScopedContext()
{
    if (changed_) { (void)aclrtSetCurrentContext(previous_); }
}

Status Allocate(std::size_t bytes, MemType type, MemAddr& out)
{
    if (!bytes || (type != MemType::Mirror && type != MemType::Share) ||
        (type == MemType::Share && bytes > std::numeric_limits<std::size_t>::max() - kPage)) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    void* host{};
    auto rc = aclrtMallocHost(&host, type == MemType::Share ? bytes + kPage : bytes);
    if (rc != ACL_SUCCESS) { return Failure("aclrtMallocHost", rc); }

    void* device{};
    if (type == MemType::Share) {
        host = ShareStart(host);
        rc = aclrtHostRegister(host, bytes, ACL_HOST_REGISTER_MAPPED, &device);
    } else {
        rc = aclrtMalloc(&device, bytes, ACL_MEM_TYPE_HIGH_BAND_WIDTH);
    }
    if (rc != ACL_SUCCESS) {
        // If freeing the pinned host allocation also fails, the owner can retry Release.
        out = {host, nullptr};
        Release(type, out);
        return Failure(type == MemType::Share ? "aclrtHostRegister" : "aclrtMalloc", rc);
    }
    out = {host, device};
    return Status::OK();
}

bool Release(MemType type, MemAddr& addr) noexcept
{
    if (type != MemType::Mirror && type != MemType::Share) { return false; }
    if (addr.deviceAddr) {
        auto rc = type == MemType::Share ? aclrtHostUnregister(addr.hostAddr)
                                         : aclrtFree(addr.deviceAddr);
        if (rc != ACL_SUCCESS) { return false; }
        addr.deviceAddr = nullptr;
    }
    if (addr.hostAddr) {
        auto* base = addr.hostAddr;
        if (type == MemType::Share) {
            std::memcpy(&base, static_cast<std::byte*>(addr.hostAddr) - sizeof(base), sizeof(base));
        }
        if (aclrtFreeHost(base) != ACL_SUCCESS) { return false; }
        addr.hostAddr = nullptr;
    }
    return true;
}

bool CopyToDevice(void* dst, const void* src, std::size_t bytes) noexcept
{
    return dst && src && bytes &&
           aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

bool CopyAsync(void* stream, void* dst, const void* src, std::size_t bytes) noexcept
{
    return stream && dst && src && bytes &&
           reinterpret_cast<std::uintptr_t>(dst) % kCopyAlignment == 0 &&
           reinterpret_cast<std::uintptr_t>(src) % kCopyAlignment == 0 &&
           aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) ==
               ACL_SUCCESS;
}

bool CreateStream(void*& stream) noexcept
{
    return !stream && aclrtCreateStream(&stream) == ACL_SUCCESS;
}

bool Synchronize(void* stream) noexcept
{
    return stream && aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool DestroyStream(void*& stream) noexcept
{
    if (stream && aclrtDestroyStream(stream) != ACL_SUCCESS) { return false; }
    stream = nullptr;
    return true;
}

bool CreateEvent(void*& event) noexcept
{
    return !event && aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC) == ACL_SUCCESS;
}

bool RecordEvent(void* event, void* stream) noexcept
{
    return event && stream && aclrtRecordEvent(event, stream) == ACL_SUCCESS;
}

bool WaitEvent(void* stream, void* event) noexcept
{
    return stream && event && aclrtStreamWaitEvent(stream, event) == ACL_SUCCESS;
}

EventState QueryEvent(void* event) noexcept
{
    aclrtEventRecordedStatus status{};
    if (!event || aclrtQueryEventStatus(event, &status) != ACL_SUCCESS) {
        return EventState::Failed;
    }
    switch (status) {
        case ACL_EVENT_RECORDED_STATUS_NOT_READY: return EventState::Pending;
        case ACL_EVENT_RECORDED_STATUS_COMPLETE: return EventState::Complete;
        default: return EventState::Failed;
    }
}

bool DestroyEvent(void*& event) noexcept
{
    if (event && aclrtDestroyEvent(event) != ACL_SUCCESS) { return false; }
    event = nullptr;
    return true;
}

}  // namespace kvclient::aiv_roce
