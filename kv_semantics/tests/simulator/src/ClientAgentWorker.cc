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

#include "KVClientAgentABI.h"
#include "detail/AgentWorker.h"

namespace {
void client(int fd, const Json& msg)
{
    if (API(kv_client_agent_get_abi_version)() != KV_CLIENT_AGENT_ABI_VERSION)
        throw std::runtime_error("Client ABI mismatch");
    kv_client_agent_config cfg{text(msg, "host"),
                               "client.admin",
                               text(msg, "key"),
                               ".",
                               msg.at("refresh").get<int>(),
                               msg.at("fetch").get<int>()};
    auto destroy = API(kv_client_agent_destroy);
    std::unique_ptr<kv_client_agent_handle, decltype(destroy)> agent(API(kv_client_agent_create)(),
                                                                     destroy);
    if (!agent) throw std::runtime_error("Cannot create Client Agent");
    auto release = API(kv_client_agent_free_node_views);
    check(API(kv_client_agent_init)(agent.get(), &cfg, KV_CLIENT_AGENT_ABI_VERSION, sizeof cfg));
    check(API(kv_client_agent_start)(agent.get()));
    serve(fd, [&](const Json& request) {
        if (request.value("epoch", false)) {
            uint64_t epoch = 0;
            check(API(kv_client_agent_get_epoch)(agent.get(), &epoch));
            return Json(epoch);
        }
        if (request.value("listNamespaces", false)) {
            const char** names = nullptr;
            size_t count = 0;
            check(API(kv_client_agent_get_all_ns_name)(agent.get(), &names, &count));
            auto freeNames = [&](auto ptr) {
                API(kv_client_agent_free_ns_names)(agent.get(), ptr, count);
            };
            std::unique_ptr<const char*, decltype(freeNames)> guard(names, freeNames);
            Json result = Json::array();
            for (size_t i = 0; i < count; ++i) result.push_back(names[i]);
            return result;
        }
        kv_client_agent_node_view* rows = nullptr;
        size_t count = 0;
        if (request.value("upOnly", false))
            check(API(kv_client_agent_get_view_by_ns)(agent.get(), text(request, "ns"), 1, 1, &rows,
                                                      &count));
        else
            check(
                API(kv_client_agent_get_in_by_ns)(agent.get(), text(request, "ns"), &rows, &count));
        auto freeRows = [&](auto ptr) { release(agent.get(), ptr, count); };
        std::unique_ptr<kv_client_agent_node_view, decltype(freeRows)> guard(rows, freeRows);
        Json view = Json::object();
        for (size_t i = 0; i < count; i++) {
            auto& row = rows[i];
            auto id = std::to_string(row.osd_id);
            if (view.contains(id)) throw std::runtime_error("Duplicate OSD in view");
            std::vector<std::string> ips;
            for (size_t j = 0; j < row.addr_count; j++) ips.emplace_back(row.addrs[j]);
            view[id] = {
                {"up",        bool(row.up)},
                {"in",        bool(row.in)},
                {"addresses", ips         }
            };
        }
        return view;
    });
    check(API(kv_client_agent_stop)(agent.get()));
}

}  // namespace
int main(int argc, char** argv) { return runWorker(argc, argv, client); }
