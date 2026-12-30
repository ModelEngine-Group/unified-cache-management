// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Slot metadata and publication shared by BufferManager and the transport backends.
#include <algorithm>
#include <cstring>
#include "kvclient/dispatch.h"
#include "kvclient/wire.h"

namespace kvclient::hostwire {

// The send and response headers share path and operation. Bytes 4..5 hold
// the send length on SGEBuffer and the number of IOs on WriteRsp.
inline constexpr std::size_t kConnection = 0;
inline constexpr std::size_t kQp = 2;
inline constexpr std::size_t kCommand = 3;
inline constexpr std::size_t kSendBytes = 4;
inline constexpr std::size_t kCount = 4;
inline constexpr std::size_t kSignal = 6;
inline constexpr std::size_t kEncoded = 7;
inline constexpr std::size_t kReady = 6;  // WriteRsp only.

// Byte 7 is host-owned on WriteRsp.
inline constexpr std::size_t kRetriesLeft = 7;

inline constexpr std::byte kRejected{2};  // Allocated but cannot be posted.
inline constexpr std::byte kRemoteReply{2};  // Confirmed, unmodified device reply.

inline void PublishReply(WriteRsp& slot) noexcept
{ __atomic_store_n(&slot.meta[kReady], kRemoteReply, __ATOMIC_RELEASE); }

inline constexpr std::size_t kSharePrefix = 4096;

// Group metadata. The release publication byte in a WRGroup protects the
// immutable slot count, paths, send time and response bindings.
inline constexpr std::size_t kSealed = 0;
inline constexpr std::size_t kSlots = 2;
inline constexpr std::size_t kSettled = 4;     // WRGroup
inline constexpr std::size_t kSendTime = 8;    // WRGroup
inline constexpr std::size_t kSendGroup = 16;  // WRGroup
inline constexpr std::size_t kBitmap = 24;     // WRGroup
inline constexpr std::size_t kWrGroup = 4;     // SGEGroup
inline constexpr std::size_t kWrAddress = 8;   // SGEGroup
static_assert(kBitmap + kSlotsPerGroup / 8 <= sizeof(WRGroup::meta));
static_assert(sizeof(SGEBuffer::payload) <= UINT16_MAX);

template <typename T>
inline T Read(const std::byte* src, std::size_t offset) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    T value;
    std::memcpy(&value, src + offset, sizeof(value));
    return value;
}

template <typename T>
inline void Write(std::byte* dst, std::size_t offset, T value) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(dst + offset, &value, sizeof(value));
}

// The image is shared with the consumer. C++17 has no atomic_ref, so use
// compiler atomics on the publication bytes and the aligned ring positions.
inline bool Published(const std::byte& flag) noexcept
{
    return __atomic_load_n(&flag, __ATOMIC_ACQUIRE) != std::byte{};
}
inline void Publish(std::byte& flag, bool ready) noexcept
{
    __atomic_store_n(&flag, static_cast<std::byte>(ready), __ATOMIC_RELEASE);
}
inline GroupId Position(const RingPosition& slot) noexcept
{
    return __atomic_load_n(&slot.groupId, __ATOMIC_ACQUIRE);
}
inline void Advance(RingPosition& slot, GroupId id) noexcept
{
    __atomic_store_n(&slot.groupId, id, __ATOMIC_RELEASE);
}
// Only host views have pointers. The shared image stores the header and slots inline.
template <typename Header>
struct GroupView {
    decltype(Header::meta)& meta;
    typename Header::Slot* slots;
};

template <typename Header>
inline GroupView<Header> GroupAt(std::byte* base, std::size_t id, std::size_t capacity) noexcept
{
    auto* group = base + id * Header::Bytes(capacity);
    return {reinterpret_cast<Header*>(group)->meta,
            reinterpret_cast<typename Header::Slot*>(group + sizeof(Header))};
}

inline GroupView<SGEGroup> Sending(const BufferLayout& layout, GroupId id) noexcept
{
    auto* base = static_cast<std::byte*>(layout.mirrorAddr.hostAddr);
    return GroupAt<SGEGroup>(base, id, layout.sgesPerGroup);
}
inline GroupView<WRGroup> Receiving(const BufferLayout& layout, WRGroupId id) noexcept
{
    auto* base = static_cast<std::byte*>(layout.shareAddr.hostAddr) + layout.responseOffset;
    return GroupAt<WRGroup>(base, id, layout.sgesPerGroup);
}
inline PathId Path(const std::byte* header) noexcept
{
    return {Read<ConnectionId>(header, kConnection), Read<QpId>(header, kQp)};
}
inline std::byte Bit(std::size_t i) noexcept { return static_cast<std::byte>(1U << (i % 8)); }
inline std::uint16_t SendBytes(const SGEBuffer& slot) noexcept
{ return Read<std::uint16_t>(slot.meta, kSendBytes); }
inline void Complete(WriteRsp& rsp, StatusCode code) noexcept
{
    Write(rsp.payload, 0, static_cast<std::uint32_t>(code));
    Publish(rsp.meta[kReady], true);
}

}  // namespace kvclient::hostwire
