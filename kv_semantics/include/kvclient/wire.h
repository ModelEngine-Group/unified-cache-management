// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Host and device share these layouts for send slots, response slots and ring progress.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace kvclient {

// Raw transfer images only. No STL, atomics, bit fields, pointers or assumed field offsets.
// The 71-byte response is byte-addressed. It must not be read as aligned uint32_t words.
// Bounds on the physical slot count of both groups in a pair.
inline constexpr std::size_t kMinSlotsPerGroup = 32;
inline constexpr std::size_t kSlotsPerGroup = 1024;
inline constexpr std::size_t kResponseRatio = 4;
// Send metadata carries the connection, QP, byte length and signal flag.
struct SGEBuffer {
    std::byte meta[8];
    alignas(std::uint32_t) std::byte payload[4160];  // Packed KV SQE and inline entries.
};
// One response. The metadata identifies the original path and IO count for settlement.
struct WriteRsp {
    std::byte meta[9];
    std::byte payload[71];
};
// Each group image contains a header followed by capacity contiguous slots.
// Use Bytes(capacity) as the group stride. sizeof only covers the header.
struct SGEGroup {
    using Slot = SGEBuffer;
    std::byte meta[256];  // Valid slot range and paired response group.

    static constexpr std::size_t Bytes(std::size_t capacity) noexcept
    {
        return sizeof(SGEGroup) + capacity * sizeof(Slot);
    }
};
struct WRGroup {
    using Slot = WriteRsp;
    std::byte meta[256];  // Send time, valid and settled counts, and response bitmap.

    static constexpr std::size_t Bytes(std::size_t capacity) noexcept
    {
        return sizeof(WRGroup) + capacity * sizeof(Slot);
    }
};
// Each progress field occupies its own cache line.
struct alignas(64) RingPosition {
    std::uint64_t groupId;
};
// The consumer advances head. The producer publishes tail after filling a group.
struct RingProgress {
    RingPosition head;  // Last safe to reuse.
    RingPosition tail;  // Last published. Same value as head denotes empty.
};
static_assert(sizeof(SGEBuffer) == 4168 && offsetof(SGEBuffer, payload) == 8);
static_assert(sizeof(WriteRsp) == 80 && offsetof(WriteRsp, payload) == 9);
static_assert(sizeof(SGEGroup) == 256 && SGEGroup::Bytes(kSlotsPerGroup) == 4268288);
static_assert(sizeof(WRGroup) == 256 && WRGroup::Bytes(kSlotsPerGroup) == 82176);
static_assert(offsetof(RingPosition, groupId) == 0 && sizeof(RingPosition::groupId) == 8);
static_assert(alignof(RingProgress) == 64 && sizeof(RingProgress) == 128);
static_assert(offsetof(RingProgress, tail) == 64 && sizeof(RingPosition) == 64);
static_assert(std::is_trivially_copyable_v<SGEGroup> && std::is_trivially_copyable_v<WRGroup>);

}  // namespace kvclient
