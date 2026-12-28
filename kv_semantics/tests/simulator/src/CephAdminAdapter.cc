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

#include "detail/CephAdminAdapter.h"
#include <cstdlib>
#include "detail/Process.h"

namespace ucm::kv::simulator::detail {
namespace {
std::string required(const char* name)
{
    auto value = std::getenv(name);
    if (!value || !*value)
        throw std::runtime_error(
            "Missing test environment. Launch via scripts/ceph/run-with-ceph-mon.sh");
    return value;
}

}  // namespace
CephAdminAdapter::CephAdminAdapter(const fs::path& path, double commandTimeout,
                                   double shutdownTimeout)
    : root(path),
      commandTimeout(commandTimeout),
      shutdownTimeout(shutdownTimeout),
      hostAddress(required("KV_MON_HOST")),
      helper(required("KV_MON_HELPER"))
{
    required("CEPH_CONF");
}

std::string CephAdminAdapter::Execute(std::string_view action,
                                      const std::vector<std::string>& args) const
{
    std::vector<std::string> cmd{"sh", helper, std::string(action)};
    cmd.insert(cmd.end(), args.begin(), args.end());
    try {
        Process child(root, "ceph-admin", std::move(cmd), shutdownTimeout);
        return child.output(commandTimeout);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(action) + ": " + e.what());
    }
}

std::string CephAdminAdapter::GetClientKey() const { return Execute("client"); }
std::string CephAdminAdapter::CreateOsd(int id, std::string_view uuid) const
{
    return Execute("identity", {std::to_string(id), std::string(uuid)});
}

void CephAdminAdapter::MarkIn(int id) const { Execute("in", {std::to_string(id)}); }

std::vector<std::string> CephAdminAdapter::GetPoolNames() const
{
    auto dump = Json::parse(Execute("dump"));
    std::vector<std::string> names;
    for (const auto& pool : dump.at("pools"))
        names.push_back(pool.at("pool_name").get<std::string>());
    return names;
}

std::vector<OsdStatus> CephAdminAdapter::GetOsdStatus() const
{
    std::vector<OsdStatus> result;
    auto dump = Json::parse(Execute("dump"));
    for (auto& row : dump.at("osds")) {
        std::vector<std::string> addresses;
        if (row.contains("public_addr") && row["public_addr"].is_string())
            addresses.push_back(row["public_addr"]);
        if (row.contains("public_addrs"))
            for (auto& v : row["public_addrs"]["addrvec"]) addresses.push_back(v.at("addr"));
        result.push_back(
            {row.at("osd").get<int>(), row.at("up") == 1, row.at("in") == 1, std::move(addresses)});
    }
    return result;
}

}  // namespace ucm::kv::simulator::detail
