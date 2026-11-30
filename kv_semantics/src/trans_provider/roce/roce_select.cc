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
#include "roce_select.h"

namespace kv {
namespace roce {
namespace {

Status Fail(StatusCode code, const std::string& message) { return Status::Error(code, message); }

std::vector<PeerCandidate> FilterCandidates(const std::vector<PeerCandidate>& candidates,
                                            const std::string& requestedDevice,
                                            std::uint32_t requestedPort, int requestedGidIndex)
{
    std::vector<PeerCandidate> filtered;
    filtered.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        if (!requestedDevice.empty() && candidate.device != requestedDevice) { continue; }
        if (requestedPort != 0 && candidate.port != requestedPort) { continue; }
        if (requestedGidIndex >= 0 &&
            candidate.gidIndex != static_cast<std::uint32_t>(requestedGidIndex)) {
            continue;
        }
        filtered.push_back(candidate);
    }
    return filtered;
}

// Spells out the filters that were applied, so a failure names the setting to
// look at instead of blaming the address the operator cannot change.
std::string DescribeFilters(const std::string& requestedDevice, std::uint32_t requestedPort,
                            int requestedGidIndex)
{
    std::string text =
        "adapter '" + (requestedDevice.empty() ? std::string("any") : requestedDevice) +
        "', port " + (requestedPort == 0 ? std::string("any") : std::to_string(requestedPort));
    if (requestedGidIndex >= 0) { text += ", gid_index " + std::to_string(requestedGidIndex); }
    return text;
}

}  // namespace

std::string DescribeCandidates(const std::vector<PeerCandidate>& candidates)
{
    if (candidates.empty()) { return "none"; }
    std::string text;
    for (const auto& candidate : candidates) {
        if (!text.empty()) { text += ", "; }
        text += candidate.device + "/" + std::to_string(candidate.port) + "@" +
                std::to_string(candidate.gidIndex);
        if (!candidate.address.empty()) { text += " (" + candidate.address + ")"; }
    }
    return text;
}

Status SelectPeerCandidate(const std::vector<PeerCandidate>& candidates,
                           const std::string& requestedDevice, std::uint32_t requestedPort,
                           int requestedGidIndex, const std::string& localAddress,
                           PeerCandidate& chosen, std::string& error)
{
    error.clear();
    const std::vector<PeerCandidate> filtered =
        FilterCandidates(candidates, requestedDevice, requestedPort, requestedGidIndex);
    if (filtered.empty()) {
        error = "no RoCEv2 GID with an IPv4 address matches " +
                DescribeFilters(requestedDevice, requestedPort, requestedGidIndex) +
                "; available: " + DescribeCandidates(candidates);
        return Fail(StatusCode::INVALID_ARGUMENT, error);
    }

    if (!localAddress.empty()) {
        for (const auto& candidate : filtered) {
            if (candidate.address == localAddress) {
                chosen = candidate;
                return Status::OK();
            }
        }
        error = "no RoCEv2 GID carries the local address " + localAddress +
                "; available: " + DescribeCandidates(filtered);
        return Fail(StatusCode::INVALID_ARGUMENT, error);
    }

    if (filtered.size() == 1U) {
        chosen = filtered.front();
        return Status::OK();
    }

    // Without an address to match on, guessing among several adapters or ports
    // would only surface much later as a queue pair that cannot reach the store.
    error = "several RoCEv2 GIDs could reach the store (" + DescribeCandidates(filtered) +
            "); set asu_roce_hca_name (and asu_roce_hca_port or asu_roce_gid_index) to "
            "pick one, or use an IPv4 store address so the route can choose";
    return Fail(StatusCode::INVALID_ARGUMENT, error);
}

std::string SelectResolutionTarget(const std::string& remoteIp,
                                   const std::vector<std::string>& endpoints)
{
    if (!remoteIp.empty()) { return remoteIp; }
    for (const std::string& endpoint : endpoints) {
        if (!endpoint.empty()) { return endpoint; }
    }
    return std::string();
}

}  // namespace roce
}  // namespace kv
