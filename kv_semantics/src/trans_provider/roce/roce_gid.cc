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
#include "roce_gid.h"
#include <arpa/inet.h>
#include <cstring>

namespace kv {
namespace roce {
namespace {

// The twelve byte prefix of an IPv4 mapped IPv6 address: ten zero bytes and the
// 0xffff marker.
constexpr std::uint8_t kIpv4MappedPrefix[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};

constexpr std::size_t kGidBytes = 16;

}  // namespace

bool IsZeroGid(const std::uint8_t* gid)
{
    for (std::size_t index = 0; index < kGidBytes; ++index) {
        if (gid[index] != 0U) { return false; }
    }
    return true;
}

bool IsIpv4MappedGid(const std::uint8_t* gid)
{
    if (std::memcmp(gid, kIpv4MappedPrefix, sizeof(kIpv4MappedPrefix)) != 0) { return false; }
    // ::ffff:0.0.0.0 is the prefix itself and carries no address.
    const std::uint8_t* address = gid + 12;
    return address[0] != 0U || address[1] != 0U || address[2] != 0U || address[3] != 0U;
}

std::string Ipv4Text(const std::uint8_t* gid)
{
    if (!IsIpv4MappedGid(gid)) { return std::string(); }
    char text[INET_ADDRSTRLEN] = {0};
    if (inet_ntop(AF_INET, gid + 12, text, sizeof(text)) == nullptr) { return std::string(); }
    return std::string(text);
}

std::string GidText(const std::uint8_t* gid)
{
    char text[INET6_ADDRSTRLEN] = {0};
    if (inet_ntop(AF_INET6, gid, text, sizeof(text)) == nullptr) { return std::string(); }
    return std::string(text);
}

GidKind ClassifyGid(const std::uint8_t* gid)
{
    if (IsIpv4MappedGid(gid)) { return GidKind::RoceV2; }
    return GidKind::RoceV1;
}

}  // namespace roce
}  // namespace kv
