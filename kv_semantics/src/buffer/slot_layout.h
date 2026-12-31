// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#if !defined(KVCLIENT_AIV_DEVICE) && !defined(__CCE_AICORE__)
#include "kvclient/wire.h"
#endif
namespace kvclient::hostwire {
inline constexpr std::size_t kConnection = 0;
inline constexpr std::size_t kQp = 2;
inline constexpr std::size_t kCommand = 3;
inline constexpr std::size_t kSendBytes = 4;
inline constexpr std::size_t kCount = 4;
inline constexpr std::size_t kSignal = 6;
inline constexpr std::size_t kEncoded = 7;
inline constexpr std::size_t kReady = 6;
inline constexpr std::size_t kRetriesLeft = 7;
inline constexpr std::uint8_t kRejectedValue = 2;
inline constexpr std::size_t kSharePrefix = 4096;
inline constexpr std::size_t kSealed = 0;
inline constexpr std::size_t kSlots = 2;
inline constexpr std::size_t kSettled = 4;
inline constexpr std::size_t kSendTime = 8;
inline constexpr std::size_t kSendGroup = 16;
inline constexpr std::size_t kBitmap = 24;
inline constexpr std::size_t kWrGroup = 4;
inline constexpr std::size_t kWrAddress = 8;
#if !defined(KVCLIENT_AIV_DEVICE) && !defined(__CCE_AICORE__)
static_assert(kBitmap + kvclient::kSlotsPerGroup / 8 <= sizeof(kvclient::WRGroup::meta));
static_assert(sizeof(kvclient::SGEBuffer::payload) <= UINT16_MAX);
#endif
}  // namespace kvclient::hostwire
