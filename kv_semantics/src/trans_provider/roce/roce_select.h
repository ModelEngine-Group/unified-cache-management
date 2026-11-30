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

#include <cstdint>
#include <string>
#include <vector>
#include "kv_types.h"

namespace kv {
namespace roce {

// One (adapter, port, GID) triple that could carry a link to a store.  Only
// RoCEv2 GIDs are listed, because they are the ones that can be matched against
// an IPv4 store address.
struct PeerCandidate {
    std::string device;
    std::uint32_t port{1};
    std::uint32_t gidIndex{0};
    std::string address;
};

// "mlx5_0/1@3 (10.0.0.1), mlx5_1/1@5 (10.0.1.1)".
std::string DescribeCandidates(const std::vector<PeerCandidate>& candidates);

// Picks the candidate a link to localAddress should use.
//
//   requestedDevice   empty means any adapter
//   requestedPort     0 means any port
//   requestedGidIndex the GID table index the operator pinned, -1 means any
//   localAddress      the address the kernel would source from, empty when the
//                     peer address is not an IPv4 one
//
// An address match wins; without one a single candidate is accepted, and more
// than one is reported as ambiguous instead of guessed, because picking the
// wrong adapter shows up much later as an unreachable queue pair.
Status SelectPeerCandidate(const std::vector<PeerCandidate>& candidates,
                           const std::string& requestedDevice, std::uint32_t requestedPort,
                           int requestedGidIndex, const std::string& localAddress,
                           PeerCandidate& chosen, std::string& error);

// Picks the address whose route decides the adapter and the GID.  A link being
// created knows its peer, so that address wins; a provider that only registers
// memory has no link and uses the first store endpoint it was configured with.
// An empty result means no store address is known, and the match then falls back
// to the configured local address.
std::string SelectResolutionTarget(const std::string& remoteIp,
                                   const std::vector<std::string>& endpoints);

}  // namespace roce
}  // namespace kv
