// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "buffer/host_wire.h"

namespace kvclient::hostwire {

inline Command Op(const std::byte* header) noexcept
{
    return static_cast<Command>(Read<std::uint8_t>(header, kCommand));
}
inline bool Data(Command command) noexcept
{
    return command == Command::Load || command == Command::Store;
}

std::size_t Limit(Command, std::size_t mtu) noexcept;
bool Received(const WriteRsp&, std::uint16_t cid) noexcept;

// The simulated peer reads the packed request and writes the paired response.
std::byte* Reply(WriteRsp&) noexcept;
std::uint16_t Cid(const SGEBuffer&) noexcept;
std::size_t SqeSize(const SGEBuffer&) noexcept;
void SetEntry(WriteRsp&, std::size_t index, StatusCode) noexcept;
StatusCode Entry(const WriteRsp&, std::size_t index) noexcept;

StatusCode Encode(const SubBatch&, std::uintptr_t replyAddress, const CommandResources&,
                  SGEBuffer&) noexcept;

// Only read a confirmed CQE. The input image remains valid through settlement.
StatusCode Decode(const WriteRsp&, Range<IoResult>) noexcept;

}  // namespace kvclient::hostwire
