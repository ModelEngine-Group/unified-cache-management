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

#include "KVCluster.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <set>
#include "detail/AgentCommand.h"
#include "detail/CephAdminAdapter.h"
#include "detail/Process.h"

namespace ucm::kv::simulator {
namespace {
uint32_t ParseLoopbackAddress(const std::string& ip)
{
    in_addr addr{};
    if (inet_pton(AF_INET, ip.c_str(), &addr) != 1 || (ntohl(addr.s_addr) >> 24) != 127)
        throw std::invalid_argument("A loopback IPv4 address is required");
    return ntohl(addr.s_addr);
}

}  // namespace
KVCluster::KVCluster(KVClusterConfig options) : config(std::move(options))
{
    ParseLoopbackAddress(config.first_node_ip);
    if (config.port <= 0 || config.port > 65535 || !config.heartbeat_interval)
        throw std::invalid_argument("Invalid port or heartbeat");
    for (double seconds :
         {config.command_timeout, config.startup_timeout, config.request_timeout,
          config.shutdown_timeout, config.convergence_timeout, config.poll_interval})
        if (!std::isfinite(seconds) || seconds < 0.001 || seconds > 86400)
            throw std::invalid_argument("Invalid timeout");
    config.agent_library = std::filesystem::canonical(config.agent_library);
    directory = std::make_unique<detail::Directory>();
}

KVCluster::~KVCluster() = default;

detail::CephAdminAdapter& KVCluster::Admin()
{
    if (!admin)
        admin = std::make_unique<detail::CephAdminAdapter>(directory->path, config.command_timeout,
                                                           config.shutdown_timeout);
    return *admin;
}

KVNode& KVCluster::AddNode()
{
    auto base = ParseLoopbackAddress(config.first_node_ip);
    if (base + nextNode >= 0x7fffffff) throw std::out_of_range("Loopback range exhausted");
    in_addr addr{htonl(base + nextNode)};
    char ip[INET_ADDRSTRLEN];
    if (!inet_ntop(AF_INET, &addr, ip, sizeof ip)) throw std::runtime_error("Invalid node IP");
    auto node = std::unique_ptr<KVNode>(new KVNode(*this, nextNode, ip));
    auto& result = *nodes.emplace(nextNode, std::move(node)).first->second;
    ++nextNode;
    return result;
}

std::vector<int> KVCluster::NodeIds() const
{
    std::vector<int> ids;
    for (const auto& entry : nodes) ids.push_back(entry.first);
    return ids;
}

void KVCluster::RemoveNode(int id)
{
    for (const auto& group : groups)
        for (const auto& [pool, spec] : group->pools)
            if (std::find(spec.node_ids.begin(), spec.node_ids.end(), id) != spec.node_ids.end())
                throw std::logic_error("Delete the pool before removing a member");
    auto& node = GetNode(id);
    if (node.IsRunning())
        node.MarkOut();
    else if (!node.key.empty())
        throw std::logic_error("Restart registered node before removal");
    nodes.erase(id);
}

// Allocate identities and fork workers before concurrent membership calls.
void KVCluster::PrepareNodes()
{
    for (auto& [id, node] : nodes)
        if (!node->IsRunning()) node->StartWorker(false);
}

void KVCluster::Start()
{
    std::vector<KVNode*> started;
    try {
        for (auto& [id, node] : nodes) {
            if (node->IsRunning()) continue;
            node->Start();
            started.push_back(node.get());
        }
        for (auto& group : groups) group->Activate();
    } catch (...) {
        for (auto* node : started) node->Stop();
        throw;
    }
}

void KVCluster::Stop()
{
    for (auto& [id, node] : nodes) node->Stop();
}
detail::Process& KVCluster::Manager() const
{
    for (auto& [id, node] : nodes)
        if (node->IsRunning()) return node->Worker();
    throw std::logic_error("No running Agent");
}
namespace {
std::string CheckedName(std::string_view value)
{
    if (value.empty() || value.size() > UINT32_MAX || value.find('\0') != value.npos)
        throw std::invalid_argument("Invalid resource name");
    return std::string(value);
}

}  // namespace

void KVCluster::PoolCommand(std::string_view action, std::string_view pool,
                            const std::vector<int>& ids)
{
    if (ids.empty() || std::set<int>(ids.begin(), ids.end()).size() != ids.size())
        throw std::invalid_argument("Expected distinct node IDs");
    for (int id : ids) GetNode(id);
    detail::Json request;
    request[detail::cmd::Op] = std::string(action);
    request["pool"] = CheckedName(pool);
    request["ids"] = ids;
    Manager().call(request, config.request_timeout);
}

void KVCluster::NamespaceCommand(std::string_view action, std::string_view pool,
                                 std::string_view ns)
{
    detail::Json request;
    request[detail::cmd::Op] = std::string(action);
    request["pool"] = CheckedName(pool);
    request["ns"] = CheckedName(ns);
    Manager().call(request, config.request_timeout);
}

KVGroup& KVCluster::AddGroup()
{
    groups.push_back(std::unique_ptr<KVGroup>(new KVGroup(*this, groups.size())));
    return *groups.back();
}

void KVGroup::CreatePool(std::string_view pool_name, int node_count,
                         const std::vector<std::string>& namespaces)
{
    const auto pool_key = CheckedName(pool_name);
    if (node_count <= 0 || pools.count(pool_key))
        throw std::invalid_argument("Invalid pool size or duplicate pool");
    Pool pool;
    for (const auto& ns : namespaces) {
        if (!pool.namespaces.insert(CheckedName(ns)).second)
            throw std::invalid_argument("Duplicate namespace");
        for (const auto& [other, spec] : pools)
            if (spec.namespaces.count(ns))
                throw std::invalid_argument("Namespace already in group");
    }
    for (const auto& group : cluster.groups) {
        auto matching_pool = group->pools.find(pool_key);
        if (matching_pool != group->pools.end() &&
            matching_pool->second.namespaces != pool.namespaces)
            throw std::invalid_argument("Same pool name requires matching namespaces");
    }

    // Allocate members exclusively to this pool, before any live MON operations.
    try {
        pool.node_ids.reserve(node_count);
        for (int i = 0; i < node_count; ++i) {
            auto& node = cluster.AddNode();
            pool.node_ids.push_back(node.Id());
            node.pool = prefix + pool_key;
            node.namespaces = namespaces;
        }
        pools.emplace(pool_key, std::move(pool));
    } catch (...) {
        for (int id : pool.node_ids) cluster.nodes.erase(id);
        throw;
    }
}

void KVGroup::Activate()
{
    for (auto& [pool_key, pool] : pools) {
        if (pool.active) continue;
        // MON has one global root name space. Keep KVNS names unchanged for the client.
        auto root = prefix + pool_key;
        cluster.PoolCommand(detail::cmd::CreatePool, root, pool.node_ids);
        for (const auto& ns : pool.namespaces)
            cluster.NamespaceCommand(detail::cmd::CreateNamespace, root, ns);
        pool.active = true;
    }
}

void KVGroup::DeletePool(std::string_view pool_name)
{
    const auto pool_key = CheckedName(pool_name);
    auto& pool = pools.at(pool_key);
    if (pool.active) {
        for (const auto& ns : pool.namespaces)
            cluster.NamespaceCommand(detail::cmd::DeleteNamespace, prefix + pool_key, ns);
        cluster.PoolCommand(detail::cmd::DeletePool, prefix + pool_key, pool.node_ids);
    }
    auto node_ids = std::move(pool.node_ids);
    pools.erase(pool_key);
    for (int id : node_ids) cluster.RemoveNode(id);
}

}  // namespace ucm::kv::simulator
