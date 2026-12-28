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
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include "KVNode.h"
#include "SyncPoint.h"

namespace ucm::kv::simulator {
namespace detail {
class CephAdminAdapter;
struct Directory;

template <class Predicate>
void WaitFor(double poll, double timeout, const std::string& label, Predicate ready)
{
    using namespace std::chrono;
    auto end = steady_clock::now() + duration<double>(timeout);
    while (!ready()) {
        if (steady_clock::now() >= end) throw std::runtime_error("Timed out waiting for " + label);
        std::this_thread::sleep_for(duration<double>(poll));
    }
}

}  // namespace detail

struct KVClusterConfig {
    std::filesystem::path agent_library;
    std::string first_node_ip = "127.20.1.11";
    int port = 6800;
    // All intervals and timeouts are in seconds.
    unsigned heartbeat_interval = 2;
    double command_timeout = 20;
    double startup_timeout = 60;
    double request_timeout = 60;
    double shutdown_timeout = 5;
    double convergence_timeout = 120;
    double poll_interval = 0.4;
};

class KVGroup {
public:
    KVGroup(const KVGroup&) = delete;
    KVGroup& operator=(const KVGroup&) = delete;

    void CreatePool(std::string_view name, int node_count,
                    const std::vector<std::string>& namespaces);
    void DeletePool(std::string_view name);

private:
    friend class KVCluster;
    KVGroup(KVCluster& owner, size_t index)
        : cluster(owner), prefix("g" + std::to_string(index) + "-")
    {
    }

    struct Pool {
        std::set<std::string> namespaces;
        std::vector<int> node_ids;
        bool active = false;
    };

    void Activate();

    KVCluster& cluster;
    std::string prefix;
    std::map<std::string, Pool> pools;
};

class KVCluster {
public:
    explicit KVCluster(KVClusterConfig config);
    ~KVCluster();
    KVCluster(const KVCluster&) = delete;
    KVCluster& operator=(const KVCluster&) = delete;

    KVNode& AddNode();
    KVNode& GetNode(int id) { return *nodes.at(id); }
    void RemoveNode(int id);
    std::vector<int> NodeIds() const;
    size_t Size() const { return nodes.size(); }
    void Start();
    void PrepareNodes();
    SyncPoint sync;
    void Stop();

    KVGroup& AddGroup();

private:
    friend class KVGroup;
    friend class KVNode;
    detail::CephAdminAdapter& Admin();
    detail::Process& Manager() const;
    void PoolCommand(std::string_view action, std::string_view pool, const std::vector<int>& ids);
    void NamespaceCommand(std::string_view action, std::string_view pool, std::string_view ns);
    KVClusterConfig config;
    std::unique_ptr<detail::Directory> directory;
    std::unique_ptr<detail::CephAdminAdapter> admin;
    std::map<int, std::unique_ptr<KVNode>> nodes;
    std::vector<std::unique_ptr<KVGroup>> groups;
    int nextNode = 0;
};

}  // namespace ucm::kv::simulator
