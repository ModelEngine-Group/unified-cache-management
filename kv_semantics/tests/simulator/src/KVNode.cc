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

#include "KVNode.h"
#include <csignal>
#include <fstream>
#include <utility>
#include <vector>
#include "KVCluster.h"
#include "detail/AgentCommand.h"
#include "detail/CephAdminAdapter.h"
#include "detail/Process.h"
#include "detail/SyncStage.h"

namespace ucm::kv::simulator {
namespace {
std::string uuid()
{
    std::string value;
    if (!(std::ifstream("/proc/sys/kernel/random/uuid") >> value))
        throw std::runtime_error("UUID unavailable");
    return value;
}

bool IsReady(const std::vector<detail::OsdStatus>& rows, int id, std::string_view endpoint,
             bool require_in)
{
    for (const auto& row : rows) {
        if (row.id != id) continue;
        if (!row.up || (require_in && !row.in)) return false;
        for (std::string_view addr : row.addresses) {
            if (addr.substr(0, 3) == "v1:" || addr.substr(0, 3) == "v2:") addr.remove_prefix(3);
            if (addr.substr(0, addr.find('/')) == endpoint) return true;
        }
    }
    return false;
}

}  // namespace
KVNode::KVNode(KVCluster& owner, int id, std::string address)
    : cluster(owner), id(id), ip(std::move(address))
{
}

KVNode::~KVNode() = default;
bool KVNode::IsRunning() const { return worker && worker->running(); }
int KVNode::Pid() const { return IsRunning() ? worker->pid() : -1; }
detail::Process& KVNode::Worker()
{
    if (!IsRunning()) throw std::logic_error("Node is not running");
    return *worker;
}

void KVNode::Start() { StartWorker(true); }

void KVNode::StartWorker(bool markIn)
{
    if (IsRunning()) return;
    const auto& config = cluster.config;
    auto& admin = cluster.Admin();
    auto endpoint = ip + ":" + std::to_string(config.port);
    auto label = "node-" + std::to_string(id);
    if (key.empty()) {
        uid = uuid();
        key = admin.CreateOsd(id, uid);
    }
    std::vector<std::string> argv{(detail::resources() / "kv-osd-agent-worker").string(),
                                  config.agent_library.string()};
    auto child = std::make_unique<detail::Process>(cluster.directory->path, label, argv,
                                                   config.shutdown_timeout, true);
    detail::Json init = {
        {"id",        id                       },
        {"uuid",      uid                      },
        {"key",       key                      },
        {"host",      admin.GetMonHost()       },
        {"address",   endpoint                 },
        {"heartbeat", config.heartbeat_interval}
    };
    child->call(init, config.request_timeout);

    auto wait_for_registration = [&](bool require_in) {
        detail::WaitFor(config.poll_interval, config.startup_timeout,
                        label + (require_in ? " IN" : " UP"), [&] {
                            if (!child->running()) throw std::runtime_error(label + " exited");
                            return IsReady(admin.GetOsdStatus(), id, endpoint, require_in);
                        });
    };
    wait_for_registration(false);
    if (markIn) {
        admin.MarkIn(id);
        wait_for_registration(true);
    } else {
        child->call(
            {
                {detail::cmd::Op, detail::cmd::MarkOut}
        },
            config.request_timeout);
    }
    worker = std::move(child);
}

void KVNode::AddToCluster()
{
    namespace cmd = detail::cmd;
    namespace stage = detail::stage;
    if (pool.empty()) throw std::logic_error("Node has no configured pool");
    auto& agent = Worker();
    auto timeout = cluster.config.request_timeout;
    auto& sync = cluster.sync;
    sync.Process(id, stage::AddBegin);
    agent.call(
        {
            {cmd::Op, cmd::CreatePool},
            {"pool",  pool           },
            {"ids",   {id}           }
    },
        timeout);
    sync.Process(id, stage::AddAfterCreateRoot);
    for (const auto& ns : namespaces)
        agent.call(
            {
                {cmd::Op, cmd::CreateNamespace},
                {"pool",  pool                },
                {"ns",    ns                  }
        },
            timeout);
    sync.Process(id, stage::AddAfterCreateNamespaces);
    MarkIn();
    sync.Process(id, stage::AddEnd);
}

void KVNode::RemoveFromCluster()
{
    namespace cmd = detail::cmd;
    namespace stage = detail::stage;
    if (pool.empty()) throw std::logic_error("Node has no configured pool");
    auto& agent = Worker();
    auto timeout = cluster.config.request_timeout;
    auto& sync = cluster.sync;
    sync.Process(id, stage::RemoveBegin);
    Command(cmd::CrushRemove);
    sync.Process(id, stage::RemoveAfterCrushRemove);
    sync.Process(id, stage::RemoveBeforeCheckRootEmpty);
    bool empty = agent
                     .call(
                         {
                             {cmd::Op, cmd::CheckRootEmpty},
                             {"pool",  pool               }
    },
                         timeout)
                     .get<bool>();
    sync.Process(id, stage::RemoveAfterCheckRootEmpty, empty);
    if (empty) {
        sync.Process(id, stage::RemoveBeforeDeleteNamespaces);
        for (const auto& ns : namespaces)
            agent.call(
                {
                    {cmd::Op, cmd::DeleteNamespace},
                    {"pool",  pool                },
                    {"ns",    ns                  }
            },
                timeout);
        sync.Process(id, stage::RemoveAfterDeleteNamespaces);
        // Already detached. Never issue another global OSD removal during root cleanup.
        agent.call(
            {
                {cmd::Op, cmd::DeletePool      },
                {"pool",  pool                 },
                {"ids",   detail::Json::array()}
        },
            timeout);
    }
    sync.Process(id, stage::RemoveBeforeMarkOut);
    MarkOut();
    sync.Process(id, stage::RemoveEnd);
}

void KVNode::Stop() { worker.reset(); }
void KVNode::Restart()
{
    Stop();
    Start();
}

void KVNode::Suspend() { Worker().Signal(SIGSTOP); }
void KVNode::Resume() { Worker().Signal(SIGCONT); }
void KVNode::Kill()
{
    Worker().Signal(SIGKILL);
    worker.reset();
}

void KVNode::Command(std::string_view op)
{
    detail::Json request;
    request[detail::cmd::Op] = std::string(op);
    Worker().call(request, cluster.config.request_timeout);
}

void KVNode::StopHeartbeat() { Command(detail::cmd::StopHeartbeat); }
void KVNode::StartHeartbeat() { Command(detail::cmd::StartHeartbeat); }
void KVNode::MarkIn() { cluster.Admin().MarkIn(id); }
void KVNode::MarkOut() { Command(detail::cmd::MarkOut); }
}  // namespace ucm::kv::simulator
