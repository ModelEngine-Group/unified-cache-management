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

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <gtest/gtest.h>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "KVCluster.h"
#include "detail/CephAdminAdapter.h"
#include "detail/Process.h"

namespace agent_test {
using namespace ucm::kv::simulator;

class AgentControlPlaneTest : public testing::Test {
protected:
    KVClusterConfig config;
    detail::Directory directory;
    std::unique_ptr<KVCluster> cluster;
    std::unique_ptr<detail::CephAdminAdapter> admin;
    std::vector<std::unique_ptr<detail::Process>> clients;
    int report_timeout = 30;
    std::string last_view;

    void TearDown() override
    {
        if (!HasFailure() || !admin) return;
        for (int id : cluster->NodeIds())
            std::cerr << "osd." << id << " pid=" << cluster->GetNode(id).Pid() << '\n';
        std::cerr << "Last client observation: " << last_view << '\n';
        for (auto& client : clients)
            std::cerr << "Client pid=" << client->pid() << " running=" << client->running() << '\n';
        try {
            for (const auto& row : admin->GetOsdStatus()) {
                std::cerr << "osd." << row.id << (row.up ? " UP" : " DOWN")
                          << (row.in ? " IN" : " OUT") << '\n';
            }
        } catch (const std::exception& e) {
            std::cerr << "MON diagnostics unavailable: " << e.what() << '\n';
        }
    }

    void SetUp() override
    {
        const auto* library_path = std::getenv("KV_AGENT_LIBRARY");
        ASSERT_NE(library_path, nullptr);
        config.agent_library = std::filesystem::canonical(library_path);
        if (const auto* timeout = std::getenv("KV_REPORT_TIMEOUT"))
            report_timeout = std::stoi(timeout);
        config.convergence_timeout = report_timeout + 30;
        cluster = std::make_unique<KVCluster>(config);
        admin = std::make_unique<detail::CephAdminAdapter>(directory.path, config.command_timeout,
                                                           config.shutdown_timeout);
    }

    enum class ViewFilter { kIn, kUpIn };

    struct ExpectedView {
        ExpectedView(std::initializer_list<int> node_ids) : members(node_ids) {}
        ExpectedView(std::set<int> node_ids) : members(std::move(node_ids)) {}

        std::set<int> members;
        std::set<int> down = {};
    };

    int StartClient()
    {
        const auto label = "client-" + std::to_string(clients.size());
        std::vector<std::string> args{(detail::resources() / "kv-client-agent-worker").string(),
                                      config.agent_library.string()};
        auto client = std::make_unique<detail::Process>(directory.path, label, args,
                                                        config.shutdown_timeout, true);
        detail::Json init;
        init["host"] = admin->GetMonHost();
        init["key"] = admin->GetClientKey();
        init["refresh"] = 1;
        init["fetch"] = 2;
        client->call(init, config.request_timeout);
        // An uninitialized OSDMap also looks like an empty namespace list.
        detail::Json query;
        query["epoch"] = true;
        detail::WaitFor(config.poll_interval, config.convergence_timeout, "first OSDMap", [&] {
            return client->call(query, config.request_timeout).get<uint64_t>() > 0;
        });
        clients.push_back(std::move(client));
        return clients.back()->pid();
    }

    // Poll all observers in one pass, with one shared convergence deadline.
    template <typename Predicate>
    void ExpectClients(const detail::Json& query, const std::string& label, Predicate matches)
    {
        if (clients.empty()) StartClient();
        detail::WaitFor(config.poll_interval, config.convergence_timeout, label, [&] {
            for (auto& client : clients) {
                const auto result = client->call(query, config.request_timeout);
                last_view =
                    label + " pid=" + std::to_string(client->pid()) + " actual=" + result.dump();
                if (!matches(result)) return false;
            }
            return true;
        });
    }

    void ExpectNamespaces(const std::set<std::string>& expected)
    {
        detail::Json query;
        query["listNamespaces"] = true;
        ExpectClients(query, "namespaces " + detail::Json(expected).dump(),
                      [&](const detail::Json& names) {
                          return names.size() == expected.size() &&
                                 names.get<std::set<std::string>>() == expected;
                      });
    }

    bool MatchesView(const detail::Json& view, const ExpectedView& expected) const
    {
        if (view.size() != expected.members.size()) return false;
        for (int node_id : expected.members) {
            const auto key = std::to_string(node_id);
            if (!view.contains(key)) return false;

            const auto& member = view.at(key);
            const bool expected_up = expected.down.count(node_id) == 0;
            if (member.at("up") != expected_up || member.at("in") != true) return false;

            const auto& addresses = member.at("addresses");
            const auto& node_ip = cluster->GetNode(node_id).Ip();
            if (std::find(addresses.begin(), addresses.end(), node_ip) == addresses.end())
                return false;
        }
        return true;
    }

    void ExpectView(const std::string& namespace_name, const ExpectedView& expected,
                    ViewFilter filter = ViewFilter::kIn)
    {
        detail::Json query;
        query["ns"] = namespace_name;
        query["upOnly"] = filter == ViewFilter::kUpIn;
        const auto label = namespace_name + (filter == ViewFilter::kIn ? " IN " : " UP+IN ") +
                           detail::Json(expected.members).dump() +
                           " down=" + detail::Json(expected.down).dump();
        ExpectClients(query, label, [&](const auto& view) { return MatchesView(view, expected); });
    }

    KVNode& StartSharedPool()
    {
        cluster->AddGroup().CreatePool("data", 2, {"shared"});
        cluster->AddGroup().CreatePool("data", 2, {"shared"});
        cluster->Start();
        ExpectView("shared", {0, 1, 2, 3});
        return cluster->GetNode(0);
    }

    void ExpectMonInOsds(const std::set<int>& osds)
    {
        detail::WaitFor(config.poll_interval, config.convergence_timeout,
                        "MON IN " + detail::Json(osds).dump(), [&] {
                            std::set<int> actual;
                            for (const auto& row : admin->GetOsdStatus())
                                if (row.in) actual.insert(row.id);
                            return actual == osds;
                        });
    }
};

}  // namespace agent_test
