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

#include "KVNetworkFault.h"
#include <arpa/inet.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace ucm::kv::simulator {

std::string KVNetworkFault::RunNft(const std::string& command) const
{
    detail::Process nft(directory.path, "nft", {"nft", "-j", command}, 1);
    try {
        return nft.output(5);
    } catch (...) {
        std::ifstream log(directory.path / "nft.log");
        std::cerr << "nft failed: " << command << std::endl;
        if (log.peek() != EOF) std::cerr << log.rdbuf();
        throw;
    }
}

KVNetworkFault::KVNetworkFault(const KVNode& node, Mode mode)
    : table("kv_fault_" + std::to_string(getpid()) + "_" + std::to_string(node.Id()))
{
    auto monitor_ip = std::getenv("KV_MON_IP");
    in_addr monitor_address{};
    if (!monitor_ip || inet_pton(AF_INET, monitor_ip, &monitor_address) != 1 ||
        (ntohl(monitor_address.s_addr) >> 24) != 127)
        throw std::invalid_argument("Expected a loopback KV_MON_IP");

    // Submit one transaction. Local traffic in both directions traverses OUTPUT.
    const auto chain = "ip " + table + " isolate";
    const auto rule = "add rule " + chain + " ip saddr ";
    std::string action =
        mode == Mode::kTcpReset ? " counter reject with tcp reset" : " counter drop";
    auto commands = "create table ip " + table + "; add chain " + chain +
                    " { type filter hook output priority 0; policy accept; }; " + rule + node.Ip() +
                    " ip daddr " + monitor_ip + " tcp dport { 3300, 6789 }" + action;
    if (mode == Mode::kBidirectionalDrop)
        commands += "; " + rule + monitor_ip + " ip daddr " + node.Ip() +
                    " tcp sport { 3300, 6789 }" + action;
    RunNft(commands);
}

bool KVNetworkFault::HasMatchedPackets() const
{
    auto result = detail::Json::parse(RunNft("list chain ip " + table + " isolate"));
    for (auto& item : result.at("nftables")) {
        if (!item.contains("rule")) continue;
        for (auto& expression : item.at("rule").at("expr"))
            if (expression.contains("counter") &&
                expression.at("counter").at("packets").get<uint64_t>() > 0)
                return true;
    }
    return false;
}

void KVNetworkFault::Restore()
{
    if (table.empty()) return;
    RunNft("delete table ip " + table);
    table.clear();
}

KVNetworkFault::~KVNetworkFault()
{
    try {
        Restore();
    } catch (const std::exception& error) {
        std::cerr << "Failed to remove " << table << ": " << error.what() << std::endl;
    }
}

}  // namespace ucm::kv::simulator
