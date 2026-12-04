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

#include "metrics/rdma_traffic.h"
#include <filesystem>
#include <fstream>

namespace {

// port_xmit_data / port_rcv_data 计数单位为 4 字节块（内核 RDMA 计数器口径）
constexpr std::uint64_t kCounterUnitBytes = 4;

bool ReadCounterFile(const std::string &path, std::uint64_t &bytes)
{
    std::ifstream in(path);
    if (!in.is_open()) { return false; }
    std::uint64_t raw = 0;
    if (!(in >> raw)) { return false; }
    bytes = raw * kCounterUnitBytes;
    return true;
}

}  // namespace

std::string RdmaTrafficSource::DetectDevice(const std::string &root)
{
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(root, ec)) {
        if (entry.is_directory(ec)) { return entry.path().filename().string(); }
    }
    return {};
}

RdmaTrafficSource::RdmaTrafficSource(const std::string &device, int port, std::string *err,
                                     const std::string &root)
{
    device_ = device.empty() ? DetectDevice(root) : device;
    if (device_.empty()) {
        if (err != nullptr) { *err = "no RDMA device found under " + root; }
        return;
    }
    counterDir_ = root + "/" + device_ + "/ports/" + std::to_string(port) + "/counters";
    std::uint64_t xmit = 0;
    std::uint64_t rcv = 0;
    // 构造自检走底层读（ReadCounters 依赖 valid_，此处尚未置位）
    if (!ReadCounterFile(counterDir_ + "/port_xmit_data", xmit) ||
        !ReadCounterFile(counterDir_ + "/port_rcv_data", rcv)) {
        if (err != nullptr) { *err = "cannot read RDMA counters under " + counterDir_; }
        return;
    }
    valid_ = true;
}

bool RdmaTrafficSource::ReadCounters(std::uint64_t &xmitBytes, std::uint64_t &rcvBytes) const
{
    if (!valid_) { return false; }
    return ReadCounterFile(counterDir_ + "/port_xmit_data", xmitBytes) &&
           ReadCounterFile(counterDir_ + "/port_rcv_data", rcvBytes);
}
