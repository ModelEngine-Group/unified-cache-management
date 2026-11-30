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
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace kv {
namespace roce {

// A RoCEv2 GID is an IPv4 address mapped into IPv6 as ::ffff:a.b.c.d; a RoCEv1
// GID is a plain link local IPv6 address.  Classifying them is what lets the
// provider pick a port and a GID from a store address instead of asking the
// operator for a table index.
enum class GidKind {
    RoceV2,
    RoceV1,
};

bool IsZeroGid(const std::uint8_t* gid);

bool IsIpv4MappedGid(const std::uint8_t* gid);

// "a.b.c.d" for a RoCEv2 GID, empty for anything else.
std::string Ipv4Text(const std::uint8_t* gid);

// The full IPv6 text of the GID, used in diagnostics.
std::string GidText(const std::uint8_t* gid);

GidKind ClassifyGid(const std::uint8_t* gid);

}  // namespace roce
}  // namespace kv
